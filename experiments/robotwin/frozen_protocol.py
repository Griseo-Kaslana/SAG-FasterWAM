"""Shared checks and observation scheduling for fixed-seed evaluations."""


def prepare_rollout_config(config: dict) -> dict:
    """Frozen workers do not own an ffmpeg recorder, even if upstream enables it."""
    config = dict(config)
    config["eval_mode"] = True
    config["eval_video_log"] = False
    config.pop("eval_video_save_dir", None)
    return config


def prime_rollout_state(environment, task_name: str) -> None:
    """Refresh scene-dependent success state after every successful setup_demo.

    These assignments normally happen at the start of RoboTwin's play_once().
    Frozen evaluation skips that expert rollout and reuses the environment
    object, so attributes from the previous episode must always be overwritten.
    """
    if task_name in ("place_object_scale", "put_object_cabinet"):
        from envs.utils.action import ArmTag

        environment.arm_tag = ArmTag(
            "right" if environment.object.get_pose().p[0] > 0 else "left"
        )
        if task_name == "put_object_cabinet":
            environment.origin_z = environment.object.get_pose().p[2]
    elif task_name == "open_laptop":
        from envs.utils.action import ArmTag
        from envs.utils.transforms import get_face_prod

        face_prod = get_face_prod(environment.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
        environment.arm_tag = ArmTag("left" if face_prod > 0 else "right")


def validate_seed_list(frozen: dict, config: dict) -> None:
    for stored, configured in (("task_name", "task_name"), ("task_config", "task_config"),
                               ("instruction_type", "instruction_type"), ("seed_arg", "seed")):
        if frozen.get(stored) != config.get(configured):
            raise ValueError(
                f"Seed list {stored}={frozen.get(stored)!r} does not match "
                f"evaluation {configured}={config.get(configured)!r}."
            )


def skip_intermediate_observations(config: dict) -> bool:
    value = config.get("skip_get_obs_within_replan", False)
    if isinstance(value, bool):
        return value
    value = str(value).lower()
    if value in {"true", "1"}:
        return True
    if value in {"false", "0"}:
        return False
    raise ValueError("skip_get_obs_within_replan must be true or false")


def rollout_observation(environment, *, needs_action: bool, skip_intermediate: bool):
    if needs_action or not skip_intermediate:
        return environment.get_obs()
    return None
