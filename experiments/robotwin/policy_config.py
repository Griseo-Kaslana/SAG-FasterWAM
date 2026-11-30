"""Shared RoboTwin policy configuration, without model or simulator imports."""

import ast
from pathlib import Path
from typing import Any, Optional

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _is_none_like(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"", "none", "null"}
    return False


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y"}:
            return True
        if lowered in {"0", "false", "no", "n"}:
            return False
    raise ValueError(f"Cannot parse bool value: {value}")


def _parse_optional_int(value: Any) -> Optional[int]:
    if _is_none_like(value):
        return None
    return int(value)


def _parse_optional_float(value: Any) -> Optional[float]:
    if _is_none_like(value):
        return None
    return float(value)


def compose_sim_config(sim_cfg_path=None, sim_cfg_name=None, sim_task=None, *, configs_root=None):
    configs_root = (PROJECT_ROOT / "configs" if configs_root is None else Path(configs_root)).resolve()
    if not _is_none_like(sim_cfg_path):
        path = Path(str(sim_cfg_path)).expanduser().resolve()
        try:
            config_name = path.relative_to(configs_root).as_posix()
        except ValueError as error:
            raise ValueError(f"`sim_cfg_path` must be under {configs_root}, got: {path}") from error
    else:
        config_name = "sim_robotwin.yaml" if _is_none_like(sim_cfg_name) else str(sim_cfg_name)
    overrides = [] if _is_none_like(sim_task) else [f"task={sim_task}"]
    # A legacy Hydra entrypoint may already be active. Preserve its context.
    global_hydra = GlobalHydra.instance()
    previous = global_hydra.hydra
    global_hydra.clear()
    try:
        with initialize_config_dir(version_base="1.3", config_dir=str(configs_root)):
            return compose(config_name=config_name, overrides=overrides)
    finally:
        # initialize_config_dir restores the singleton itself on exit.
        global_hydra = GlobalHydra.instance()
        global_hydra.clear()
        if previous is not None:
            global_hydra.initialize(previous)


def apply_model_overrides(usr_args, cfg):
    """Preserve the upstream RoboTwin model overrides for load and resume."""
    for key in ("video_kv_fusion", "video_kv_fusion_init"):
        if key in usr_args:
            cfg.model[key] = usr_args[key]
    field = "mot_action_video_attention_layers"
    value = usr_args.get(field)
    if _is_none_like(value):
        return
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"`{field}` must be a Python-style list of integers, got: {value!r}") from exc
    if isinstance(value, tuple):
        value = list(value)
    if not isinstance(value, list):
        raise ValueError(f"`{field}` must be a list of integers, got {type(value)}.")
    if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
        raise ValueError(f"`{field}` must contain only integers, got {value!r}.")
    cfg.model[field] = value


def resolve_policy_options(usr_args, cfg):
    """Apply the same YAML/CLI precedence for inference and resume checks."""
    device = str(usr_args.get("device") or cfg.EVALUATION.get("device") or "cuda")
    mixed_precision = str(usr_args.get("mixed_precision") or cfg.get("mixed_precision", "bf16"))
    action_horizon = _parse_optional_int(usr_args.get("action_horizon"))
    if action_horizon is None:
        eval_horizon = _parse_optional_int(cfg.EVALUATION.get("action_horizon"))
        action_horizon = eval_horizon if eval_horizon is not None else int(cfg.data.train.num_frames) - 1
    if action_horizon <= 0:
        raise ValueError(f"`action_horizon` must be positive, got {action_horizon}")

    replan_steps = _parse_optional_int(usr_args.get("replan_steps"))
    if replan_steps is None:
        replan_steps = int(cfg.EVALUATION.get("replan_steps", 28))

    num_inference_steps = _parse_optional_int(usr_args.get("num_inference_steps"))
    if num_inference_steps is None:
        num_inference_steps = int(cfg.EVALUATION.get("num_inference_steps", cfg.eval_num_inference_steps))

    sigma_shift = _parse_optional_float(usr_args.get("sigma_shift"))
    if sigma_shift is None:
        sigma_shift = _parse_optional_float(cfg.EVALUATION.get("sigma_shift"))

    seed = _parse_optional_int(usr_args.get("seed"))
    text_cfg_scale = float(usr_args.get("text_cfg_scale", cfg.EVALUATION.get("text_cfg_scale", 1.0)))
    negative_prompt = str(usr_args.get("negative_prompt", cfg.EVALUATION.get("negative_prompt", "")))
    rand_device = str(usr_args.get("rand_device", cfg.EVALUATION.get("rand_device", "cpu")))
    tiled = _parse_bool(usr_args.get("tiled", cfg.EVALUATION.get("tiled", False)))
    timing_enabled = _parse_bool(
        usr_args.get("timing_enabled", cfg.EVALUATION.get("timing_enabled", False))
    )
    action_infer_mode = str(
        usr_args.get("action_infer_mode", cfg.EVALUATION.get("action_infer_mode", "base"))
    )
    sag_residual_threshold = float(
        usr_args.get(
            "sag_residual_threshold",
            cfg.EVALUATION.get("sag_residual_threshold", 0.1),
        )
    )
    sag_residual_window_size = int(
        usr_args.get(
            "sag_residual_window_size",
            cfg.EVALUATION.get("sag_residual_window_size", 8),
        )
    )
    sag_coupling_lambda = float(
        usr_args.get("sag_coupling_lambda", cfg.EVALUATION.get("sag_coupling_lambda", 0.0))
    )
    sag_coupling_window_size = int(
        usr_args.get("sag_coupling_window_size", cfg.EVALUATION.get("sag_coupling_window_size", 2))
    )
    sag_coupling_draft_mode = str(
        usr_args.get("sag_coupling_draft_mode", cfg.EVALUATION.get("sag_coupling_draft_mode", "frozen_velocity"))
    )
    sag_coupling_reuse_rejected_clean_action = _parse_bool(
        usr_args.get(
            "sag_coupling_reuse_rejected_clean_action",
            cfg.EVALUATION.get("sag_coupling_reuse_rejected_clean_action", False),
        )
    )
    _lam_last_raw = usr_args.get(
        "sag_coupling_lambda_last_step",
        cfg.EVALUATION.get("sag_coupling_lambda_last_step", None),
    )
    sag_coupling_lambda_last_step = None if _is_none_like(_lam_last_raw) else float(_lam_last_raw)

    return dict(
        sag_residual_disable_residual_screen=_parse_bool(usr_args.get(
            "sag_residual_disable_residual_screen", cfg.EVALUATION.get("sag_residual_disable_residual_screen", False))),
        sag_residual_disable_euler_correction=_parse_bool(usr_args.get(
            "sag_residual_disable_euler_correction", cfg.EVALUATION.get("sag_residual_disable_euler_correction", False))),
        device=device,
        mixed_precision=mixed_precision,
        action_horizon=action_horizon,
        replan_steps=replan_steps,
        num_inference_steps=num_inference_steps,
        sigma_shift=sigma_shift,
        seed=seed,
        text_cfg_scale=text_cfg_scale,
        negative_prompt=negative_prompt,
        rand_device=rand_device,
        tiled=tiled,
        timing_enabled=timing_enabled,
        num_video_frames=(int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1,
        action_infer_mode=action_infer_mode,
        sag_residual_threshold=sag_residual_threshold,
        sag_residual_window_size=sag_residual_window_size,
        sag_coupling_lambda=sag_coupling_lambda,
        sag_coupling_window_size=sag_coupling_window_size,
        sag_coupling_draft_mode=sag_coupling_draft_mode,
        sag_coupling_reuse_rejected_clean_action=sag_coupling_reuse_rejected_clean_action,
        sag_coupling_lambda_last_step=sag_coupling_lambda_last_step,
    )
