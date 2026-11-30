"""Save a RoboTwin episode's initial model input without loading policy weights."""

from pathlib import Path


def save_initial_observation(environment, *, task_name, user_config, raw_seed,
                             instruction, output_path, dataset_stats_path):
    import numpy as np
    import torch
    from hydra.utils import instantiate

    from experiments.robotwin.frozen_protocol import prime_rollout_state
    from experiments.robotwin.fasterwam_policy.deploy_policy import (
        _compose_sim_cfg, build_robotwin_image_tensor, normalize_robotwin_state,
    )
    from fasterwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
    from fasterwam.utils.latency_samples import save_latency_samples

    cfg = _compose_sim_cfg(user_config.get("sim_cfg_path"), user_config.get("sim_cfg_name"),
                           user_config.get("sim_task"))
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(dataset_stats_path)))

    prime_rollout_state(environment, task_name)
    environment.set_instruction(instruction=instruction)
    observation = environment.get_obs()
    image = build_robotwin_image_tensor(observation, device="cpu", dtype=torch.bfloat16)[0]
    state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
    proprio = normalize_robotwin_state(processor, state)[0]
    save_latency_samples(Path(output_path), samples=[dict(image=image, proprio=proprio)], metadata=dict(
        benchmark="robotwin", task_name=task_name, task_config=user_config["task_config"],
        raw_seed=int(raw_seed), seed_arg=int(user_config["seed"]),
        instruction_type=user_config["instruction_type"], task_description=instruction,
        episode_index=0, replan_idx=0, input_shape=list(image.shape), proprio_dim=int(proprio.shape[0]),
        preprocessing="robotwin_policy_initial_observation_v1", model_dtype="torch.bfloat16",
    ))
