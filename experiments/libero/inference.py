"""LIBERO policy inference and preprocessing, without simulator imports."""
from __future__ import annotations

from contextlib import nullcontext
import inspect
import logging
from pathlib import Path
from typing import Any, Optional, TYPE_CHECKING

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from PIL import Image

from experiments.evaluation_identity import find_dataset_stats_path
from experiments.libero.libero_utils import get_libero_image, invert_gripper_action, quat2axisangle
from fasterwam.prompts import DEFAULT_PROMPT
from fasterwam.utils.latency import LatencyRecorder
from fasterwam.utils.action_inference import action_inference_method, normalize_action_mode

if TYPE_CHECKING:
    from fasterwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor

for _name, _resolver in {
    "eval": eval,
    "max": lambda x: max(x),
    "split": lambda s, idx: s.split("/")[int(idx)],
}.items():
    if not OmegaConf.has_resolver(_name):
        OmegaConf.register_new_resolver(_name, _resolver)

def _normalize_action_infer_mode(action_infer_mode: Any) -> str:
    return normalize_action_mode(action_infer_mode)


def _normalize_mixed_precision(mixed_precision: str) -> str:
    key = str(mixed_precision).strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision: {mixed_precision}. "
            "Expected one of: ['no', 'fp16', 'bf16']."
        )
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16


def _resolve_eval_device(cfg: DictConfig) -> str:
    eval_device = cfg.EVALUATION.get("device")
    if eval_device is not None:
        return str(eval_device)
    return "cuda" if torch.cuda.is_available() else "cpu"


def _completion_fence(device: str):
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        return lambda: torch.cuda.synchronize(device=device)
    return lambda: None


def _cuda_event_factory(device: str):
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        return lambda: torch.cuda.Event(enable_timing=True)
    return None


def _resolve_dataset_stats_path(cfg: DictConfig) -> Path:
    path = find_dataset_stats_path(cfg.ckpt, cfg.EVALUATION.get("dataset_stats_path"))
    if path is not None:
        return path

    msg = (
        "Failed to locate dataset_stats.json. Tried explicit "
        "EVALUATION.dataset_stats_path and checkpoint parent directories. "
        "Please pass EVALUATION.dataset_stats_path=/path/to/dataset_stats.json."
    )
    raise FileNotFoundError(msg)


def _load_model_checkpoint(model: torch.nn.Module, ckpt: str) -> None:
    model.load_checkpoint(ckpt)
    logging.info("Loaded checkpoint via model.load_checkpoint: %s", ckpt)


def _center_crop_resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    pil_image = Image.fromarray(image)
    src_w, src_h = pil_image.size
    scale = max(width / src_w, height / src_h)
    resized = pil_image.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
    rw, rh = resized.size
    left = max((rw - width) // 2, 0)
    top = max((rh - height) // 2, 0)
    cropped = resized.crop((left, top, left + width, top + height))
    return np.asarray(cropped, dtype=np.uint8)


def _normalize_proprio(
    proprio: np.ndarray,
    processor: FastWAMProcessor,
) -> torch.Tensor:
    state_meta = processor.shape_meta["state"]
    if len(state_meta) != 1:
        raise ValueError(
            "LIBERO eval currently expects a single merged state key in shape_meta['state']."
        )
    state_key = state_meta[0]["key"]

    state_batch = {"state": {state_key: torch.as_tensor(proprio, dtype=torch.float32).unsqueeze(0)}}
    state_batch = processor.action_state_transform(state_batch)
    state_batch = processor.normalizer.forward(state_batch)
    return state_batch["state"][state_key]


def _obs_to_model_input(
    obs: dict,
    cfg: DictConfig,
    processor: FastWAMProcessor,
    width: int,
    height: int,
    device: str,
    dtype: torch.dtype,
):
    imgs = get_libero_image(obs)
    image_meta = processor.shape_meta["images"]
    if len(image_meta) < int(processor.num_output_cameras):
        raise ValueError(
            f"shape_meta.images has {len(image_meta)} entries, "
            f"but num_output_cameras={processor.num_output_cameras}."
        )

    def _meta_to_hw(meta: dict, camera_idx: int) -> tuple[int, int]:
        shape = meta["shape"]
        if len(shape) != 3:
            raise ValueError(f"shape_meta.images[{camera_idx}].shape must be [C,H,W], got {shape}")
        return int(shape[1]), int(shape[2])

    concatenation = cfg.data.train.get("concat_multi_camera", "horizontal")
    num_cameras = processor.num_output_cameras
    if num_cameras == 1:
        primary_h, primary_w = _meta_to_hw(image_meta[0], camera_idx=0)
        rgb = _center_crop_resize(imgs["image"], width=primary_w, height=primary_h)
    elif num_cameras == 2:
        primary_h, primary_w = _meta_to_hw(image_meta[0], camera_idx=0)
        wrist_h, wrist_w = _meta_to_hw(image_meta[1], camera_idx=1)
        primary = _center_crop_resize(imgs["image"], width=primary_w, height=primary_h)
        wrist = _center_crop_resize(imgs["wrist_image"], width=wrist_w, height=wrist_h)
        if concatenation == "horizontal":
            rgb = np.concatenate([primary, wrist], axis=1)
        elif concatenation == "vertical":
            rgb = np.concatenate([primary, wrist], axis=0)
        else:
            raise ValueError(f"Invalid concat_multi_camera: {concatenation}")
    else:
        raise ValueError(f"LIBERO eval currently supports num_output_cameras in [1, 2], got {num_cameras}.")

    actual_h, actual_w = int(rgb.shape[0]), int(rgb.shape[1])
    expected_h, expected_w = int(height), int(width)
    image_shapes = [meta["shape"] for meta in image_meta]
    assert actual_h == expected_h and actual_w == expected_w, (
        "Input image size mismatch after per-camera resize + concat: "
        f"got (H,W)=({actual_h},{actual_w}), expected (H,W)=({expected_h},{expected_w}) "
        f"from data.train.video_size={[expected_h, expected_w]}; "
        f"shape_meta.images={image_shapes}, concat_multi_camera={concatenation}."
    )

    x = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
    x = x * (2.0 / 255.0) - 1.0

    proprio = _normalize_proprio(_extract_sim_state(obs), processor)

    return x, proprio, imgs


def _extract_sim_state(obs: dict) -> np.ndarray:
    """Build simulator state from current observation.

    This is used as proprio input for model inference.
    """
    state = np.concatenate(
        (
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        )
    ).astype(np.float32)
    return state


def _denormalize_action(action: torch.Tensor, processor: FastWAMProcessor) -> np.ndarray:
    if action.ndim == 2:
        action = action.unsqueeze(0)
    if action.ndim != 3:
        raise ValueError(f"Expected action tensor [B, T, D], got {tuple(action.shape)}")

    action_meta = processor.shape_meta["action"]
    if len(action_meta) != 1:
        raise ValueError(
            "LIBERO eval currently expects a single merged action key in shape_meta['action']."
        )

    action_key = action_meta[0]["key"]
    normalizer = processor.normalizer.normalizers["action"][action_key]
    action = action.to(dtype=torch.float32, device="cpu")
    denorm = normalizer.backward(action)
    return denorm.numpy()


def _get_num_video_frames(cfg: DictConfig) -> int:
    return (int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1


def _validate_visualize_future_video_cfg(cfg: DictConfig) -> None:
    if not bool(cfg.EVALUATION.get("visualize_future_video", False)):
        return

    action_conditioned = cfg.model.video_dit_config.get("action_conditioned", None)
    if action_conditioned is not False:
        raise ValueError(
            "EVALUATION.visualize_future_video=true requires "
            "model.video_dit_config.action_conditioned=false."
        )


def _select_predicted_future_frames(pred_video: list[Image.Image], cfg: DictConfig) -> list[Image.Image]:
    if len(pred_video) == 0:
        raise ValueError("`infer_joint` returned an empty predicted video.")

    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    action_video_freq_ratio = int(cfg.data.train.action_video_freq_ratio)
    num_future_frames = replan_steps // action_video_freq_ratio
    keep_frames = 1 + num_future_frames
    return list(pred_video[:keep_frames])


def _predict_action_chunk(
    obs: dict,
    task_description: str,
    model: torch.nn.Module,
    processor: FastWAMProcessor,
    cfg: DictConfig,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
    latency_metadata: Optional[dict[str, Any]] = None,
    cached_context: Optional[torch.Tensor] = None,
    cached_context_mask: Optional[torch.Tensor] = None,
    sag_coupling_process_noise_seed: Optional[int] = None,
    sag_coupling_acceptance_seed: Optional[int] = None,
) -> tuple[
    np.ndarray,
    dict,
    Optional[list[Image.Image]],
    Optional[dict[str, Any]],
    Optional[dict[str, Any]],
    Optional[dict[str, Any]],
]:
    num_inference_steps_cfg = cfg.EVALUATION.get("num_inference_steps", None)
    if num_inference_steps_cfg is None:
        num_inference_steps = int(cfg.get("eval_num_inference_steps", 20))
    else:
        num_inference_steps = int(num_inference_steps_cfg)
    prompt = DEFAULT_PROMPT.format(task=task_description)

    latency_enabled = bool(cfg.EVALUATION.get("latency_profile", False))
    recorder = LatencyRecorder(
        completion_callback=_completion_fence(model_device),
        event_factory=_cuda_event_factory(model_device),
    ) if latency_enabled else None
    if recorder is not None:
        recorder.set_metadata(**(latency_metadata or {}))

    image, proprio, imgs = _obs_to_model_input(
        obs,
        cfg=cfg,
        processor=processor,
        width=input_w,
        height=input_h,
        device=model_device,
        dtype=model.torch_dtype,
    )

    infer_kwargs = {
        "prompt": prompt,
        "input_image": image,
        "action_horizon": action_horizon,
        "negative_prompt": str(cfg.EVALUATION.get("negative_prompt", "")),
        "text_cfg_scale": float(cfg.EVALUATION.get("text_cfg_scale", 1.0)),
        "num_inference_steps": num_inference_steps,
        "proprio": proprio,
        "sigma_shift": (
            None
            if cfg.EVALUATION.get("sigma_shift") is None
            else float(cfg.EVALUATION.get("sigma_shift"))
        ),
        "seed": None if cfg.get("seed") is None else int(cfg.seed),
        "rand_device": str(cfg.EVALUATION.get("rand_device", "cpu")),
        "tiled": bool(cfg.EVALUATION.get("tiled", False)),
    }
    if cached_context is not None or cached_context_mask is not None:
        if cached_context is None or cached_context_mask is None:
            raise ValueError("cached_context and cached_context_mask must be provided together.")
        infer_kwargs["prompt"] = None
        infer_kwargs["context"] = cached_context
        infer_kwargs["context_mask"] = cached_context_mask
    visualize_future_video = bool(cfg.EVALUATION.get("visualize_future_video", False))
    mode = _normalize_action_infer_mode(cfg.EVALUATION.get("action_infer_mode", "base"))
    infer_method = model.infer_joint if visualize_future_video else action_inference_method(model, mode)
    predicted_future_frames = None
    if visualize_future_video:
        infer_kwargs["num_video_frames"] = _get_num_video_frames(cfg)
    elif "num_video_frames" in inspect.signature(infer_method).parameters:
        infer_kwargs["num_video_frames"] = _get_num_video_frames(cfg)

    compile_action_infer = bool(cfg.EVALUATION.get("compile_action_infer", False))
    if not visualize_future_video and "action_infer_mode" in inspect.signature(infer_method).parameters:
        infer_kwargs["action_infer_mode"] = _normalize_action_infer_mode(
            cfg.EVALUATION.get("action_infer_mode", "base")
        )
    if not visualize_future_video and "sag_residual_threshold" in inspect.signature(infer_method).parameters:
        infer_kwargs["sag_residual_threshold"] = float(
            cfg.EVALUATION.get("sag_residual_threshold", 0.0)
        )
    if not visualize_future_video and "sag_residual_window_size" in inspect.signature(infer_method).parameters:
        infer_kwargs["sag_residual_window_size"] = int(
            cfg.EVALUATION.get("sag_residual_window_size", 2)
        )
    if not visualize_future_video and "sag_coupling_lambda" in inspect.signature(infer_method).parameters:
        infer_kwargs["sag_coupling_lambda"] = float(
            cfg.EVALUATION.get("sag_coupling_lambda", 0.0)
        )
    if not visualize_future_video and "sag_coupling_lambda_last_step" in inspect.signature(infer_method).parameters:
        last_step_lambda = cfg.EVALUATION.get("sag_coupling_lambda_last_step")
        infer_kwargs["sag_coupling_lambda_last_step"] = (
            None if last_step_lambda is None else float(last_step_lambda)
        )
    if not visualize_future_video and "sag_coupling_window_size" in inspect.signature(infer_method).parameters:
        infer_kwargs["sag_coupling_window_size"] = int(
            cfg.EVALUATION.get("sag_coupling_window_size", 2)
        )
    if not visualize_future_video and "sag_coupling_draft_mode" in inspect.signature(infer_method).parameters:
        infer_kwargs["sag_coupling_draft_mode"] = str(
            cfg.EVALUATION.get("sag_coupling_draft_mode", "frozen_velocity")
        )
    if (
        not visualize_future_video
        and "sag_coupling_reuse_rejected_clean_action" in inspect.signature(infer_method).parameters
    ):
        infer_kwargs["sag_coupling_reuse_rejected_clean_action"] = bool(
            cfg.EVALUATION.get("sag_coupling_reuse_rejected_clean_action", False)
        )
    if (
        not visualize_future_video
        and sag_coupling_process_noise_seed is not None
        and "sag_coupling_process_noise_seed" in inspect.signature(infer_method).parameters
    ):
        infer_kwargs["sag_coupling_process_noise_seed"] = int(sag_coupling_process_noise_seed)
    if (
        not visualize_future_video
        and sag_coupling_acceptance_seed is not None
        and "sag_coupling_acceptance_seed" in inspect.signature(infer_method).parameters
    ):
        infer_kwargs["sag_coupling_acceptance_seed"] = int(sag_coupling_acceptance_seed)
    if recorder is not None and "code_latency_recorder" in inspect.signature(infer_method).parameters:
        infer_kwargs["code_latency_recorder"] = recorder
    if recorder is not None and "stage_span" in inspect.signature(infer_method).parameters:
        infer_kwargs["stage_span"] = recorder.completed_span
    for key in ("sag_residual_disable_residual_screen", "sag_residual_disable_euler_correction"):
        if not visualize_future_video and key in inspect.signature(infer_method).parameters:
            infer_kwargs[key] = bool(cfg.EVALUATION.get(key, False))
    if compile_action_infer and (
        "compile_action_infer" not in inspect.signature(infer_method).parameters
    ):
        raise ValueError(
            f"{type(model).__name__}.{infer_method.__name__} does not support `compile_action_infer`."
        )
    if "compile_action_infer" in inspect.signature(infer_method).parameters:
        infer_kwargs["compile_action_infer"] = compile_action_infer

    latency_span = recorder.completed_span if recorder is not None else lambda _name: nullcontext()
    with torch.no_grad():
        if visualize_future_video:
            pred = infer_method(**infer_kwargs)
            predicted_future_frames = _select_predicted_future_frames(pred["video"], cfg)
        else:
            with latency_span("model_infer_action"):
                pred = infer_method(**infer_kwargs)

    action = _denormalize_action(pred["action"], processor)[0]
    action[..., -1] = action[..., -1] * 2 - 1
    action = invert_gripper_action(action)
    if bool(cfg.EVALUATION.get("binarize_gripper", False)):
        action[..., -1] = np.sign(action[..., -1])

    latency_record = recorder.finalize() if recorder is not None else None
    sag_residual_stats = pred.get("sag_residual_stats")
    sag_coupling_stats = pred.get("sag_coupling_stats")
    if latency_record is not None and sag_residual_stats is not None:
        latency_record["sag_residual_stats"] = sag_residual_stats
    if latency_record is not None and sag_coupling_stats is not None:
        latency_record["sag_coupling_stats"] = sag_coupling_stats
    return action, imgs, predicted_future_frames, latency_record, sag_residual_stats, sag_coupling_stats
