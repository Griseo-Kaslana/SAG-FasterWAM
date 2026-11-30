from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from tqdm import tqdm

# try:
#     import rootutils

#     rootutils.setup_root(__file__, indicator=".python-version", pythonpath=True)
# except ModuleNotFoundError:
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from experiments.libero.libero_utils import (
    LIBERO_ENV_RESOLUTION,
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    invert_gripper_action,
    quat2axisangle,
    save_prediction_video,
    save_rollout_video,
)
from experiments.libero.libero_backends import (
    get_libero_plus_env,
    load_task_initial_states,
    resolve_libero_backend,
)
from experiments.libero.worker_pool import pop_task, write_worker_status
from experiments.libero.evaluation_results import EvaluationIdentity, result_file, validate_run_identity
from experiments.libero.latency_report import write_latency_readme as _write_latency_readme
from fasterwam.utils.latency import LatencyRecorder, append_jsonl_record, summarize_latency_records
from fasterwam.utils.pytorch_utils import set_global_seed
from fasterwam.utils.sag_residual_statistics import (
    build_sag_residual_episode_curve,
    summarize_sag_residual_records,
)
from fasterwam.utils.sag_coupling_statistics import (
    build_sag_coupling_episode_curve,
    summarize_sag_coupling_records,
)
from fasterwam.utils.sag_coupling_randomness import derive_sag_coupling_replan_seeds
from fasterwam.prompts import DEFAULT_PROMPT
from libero.libero import benchmark, get_libero_path
from experiments.libero.action_ensembler import ActionEnsembler
from experiments.libero.libero_rpc import RemoteLiberoPolicy

from experiments.libero.inference import (
    _normalize_action_infer_mode,
    _normalize_mixed_precision,
    _mixed_precision_to_model_dtype,
    _resolve_eval_device,
    _completion_fence,
    _cuda_event_factory,
    _resolve_dataset_stats_path,
    _load_model_checkpoint,
    _center_crop_resize,
    _normalize_proprio,
    _obs_to_model_input,
    _extract_sim_state,
    _denormalize_action,
    _get_num_video_frames,
    _validate_visualize_future_video_cfg,
    _select_predicted_future_frames,
    _predict_action_chunk,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


_SAG_COUPLING_MODES = frozenset(
    {
        "sag_coupling_serial",
        "sag_coupling",
    }
)


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _get_future_frame_capture_steps(cfg: DictConfig) -> list[int]:
    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    action_video_freq_ratio = int(cfg.data.train.action_video_freq_ratio)
    num_future_frames = replan_steps // action_video_freq_ratio
    return [step_idx * action_video_freq_ratio for step_idx in range(num_future_frames + 1)]


def _frame_to_rgb_array(frame: Any) -> np.ndarray:
    if isinstance(frame, dict):
        images = []
        for value in frame.values():
            value_array = np.array(value) if isinstance(value, Image.Image) else np.array(value, copy=True)
            images.append(value_array)
        return np.concatenate(images, axis=1)
    if isinstance(frame, Image.Image):
        return np.array(frame.convert("RGB"))
    return np.array(frame, copy=True)


def _compute_clip_mean_psnr(
    gt_frames: list[Any],
    pred_frames: list[Any],
    eps: float = 1e-8,
) -> Optional[float]:
    if len(gt_frames) == 0 or len(pred_frames) == 0:
        return None
    assert len(gt_frames) == len(pred_frames), (
        "GT/pred frame count mismatch for PSNR: "
        f"len(gt_frames)={len(gt_frames)} len(pred_frames)={len(pred_frames)}. "
        "This indicates temporal misalignment in future-video capture."
    )
    num_frames = len(gt_frames)

    frame_psnr_values = []
    for gt_frame, pred_frame in zip(gt_frames[:num_frames], pred_frames[:num_frames]):
        gt_image = _frame_to_rgb_array(gt_frame)
        pred_image = _frame_to_rgb_array(pred_frame)
        target_h, target_w = pred_image.shape[:2]
        if gt_image.shape[:2] != (target_h, target_w):
            gt_image = np.array(
                Image.fromarray(gt_image).resize((target_w, target_h), resample=Image.BILINEAR)
            )

        gt_f32 = gt_image.astype(np.float32)
        pred_f32 = pred_image.astype(np.float32)
        mse = float(np.mean((pred_f32 - gt_f32) ** 2))
        psnr = 10.0 * np.log10((255.0 * 255.0) / max(mse, eps))
        frame_psnr_values.append(float(psnr))

    if len(frame_psnr_values) == 0:
        return None
    return float(np.mean(frame_psnr_values))


def _get_max_steps(task_suite_name: str) -> int:
    suite_steps = {
        "libero_spatial": 400,
        "libero_object": 400,
        "libero_goal": 400,
        "libero_10": 700,
        "libero_90": 700,
    }
    if task_suite_name not in suite_steps:
        raise ValueError(f"Unknown task suite: {task_suite_name}")
    return suite_steps[task_suite_name]


def _resolve_sag_residual_artifact_mode(cfg: DictConfig) -> str:
    mode = str(cfg.EVALUATION.get("sag_residual_artifacts", "full")).strip().lower()
    if mode not in {"full", "summary"}:
        raise ValueError(
            f"Unsupported sag_residual_artifacts mode: {mode!r}. Expected 'full' or 'summary'."
        )
    return mode


def _resolve_sag_coupling_artifact_mode(cfg: DictConfig) -> str:
    mode = str(cfg.EVALUATION.get("sag_coupling_artifacts", "full")).strip().lower()
    if mode not in {"full", "summary"}:
        raise ValueError(
            f"Unsupported sag_coupling_artifacts mode: {mode!r}. Expected 'full' or 'summary'."
        )
    return mode


def run_single_episode(
    env,
    initial_state,
    task_description: str,
    model: torch.nn.Module,
    processor: FastWAMProcessor,
    cfg: DictConfig,
    episode_idx: int,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
    cached_context: Optional[torch.Tensor] = None,
    cached_context_mask: Optional[torch.Tensor] = None,
    sag_residual_output_path: Optional[Path] = None,
    sag_coupling_output_path: Optional[Path] = None,
) -> tuple[
    bool,
    list,
    list[dict[str, Any]],
    Optional[float],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    max_steps = _get_max_steps(cfg.EVALUATION.task_suite_name)
    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    num_steps_wait = int(cfg.EVALUATION.get("num_steps_wait", 5))
    use_action_ensembler = bool(cfg.EVALUATION.get("use_action_ensembler", False))
    visualize_future_video = bool(cfg.EVALUATION.get("visualize_future_video", False))
    capture_steps = set(_get_future_frame_capture_steps(cfg)[1:])

    env.reset()
    obs = env.set_init_state(initial_state)
    if use_action_ensembler:
        ensembler = ActionEnsembler()
        ensembler.reset()

    replay_images = []
    predicted_future_video_clips: list[dict[str, Any]] = []
    episode_future_clip_psnr: list[float] = []
    pending_actions: list[list[float]] = []
    current_predicted_future_clip: Optional[dict[str, Any]] = None
    current_replan_step = 0
    current_replan_idx = -1
    policy_replan_idx = 0
    current_latency_record: Optional[dict[str, Any]] = None
    latency_records: list[dict[str, Any]] = []
    sag_residual_records: list[dict[str, Any]] = []
    sag_coupling_records: list[dict[str, Any]] = []
    latency_enabled = bool(cfg.EVALUATION.get("latency_profile", False))
    latency_output_path: Optional[Path] = None
    latency_warmup_replans = int(cfg.EVALUATION.get("latency_warmup_replans", 5))
    latency_measure_replans = int(cfg.EVALUATION.get("latency_measure_replans", 10))
    if latency_enabled:
        latency_dir_value = cfg.EVALUATION.get("latency_output_dir")
        latency_dir = (
            Path(os.path.expanduser(os.path.expandvars(str(latency_dir_value))))
            if latency_dir_value
            else Path(str(cfg.EVALUATION.output_dir)) / "latency"
        )
        latency_dir.mkdir(parents=True, exist_ok=True)
        latency_output_path = latency_dir / (
            f"gpu{cfg.gpu_id}_{cfg.EVALUATION.task_suite_name}_task{cfg.EVALUATION.task_id}_replans.jsonl"
        )

    t = 0
    done = False
    pbar = tqdm(total=max_steps + num_steps_wait, desc=f"Episode {episode_idx + 1}")
    while t < max_steps + num_steps_wait:
        pbar.update(1)
        if t < num_steps_wait:
            obs, _, done, _ = env.step(get_libero_dummy_action())
            t += 1
            continue

        if len(pending_actions) == 0:
            action_infer_mode = _normalize_action_infer_mode(
                cfg.EVALUATION.get("action_infer_mode", "idm")
            )
            sag_coupling_mode = action_infer_mode in _SAG_COUPLING_MODES
            updated_replan_streams = bool(
                cfg.EVALUATION.get("sag_coupling_replan_random_streams", False)
            )
            if updated_replan_streams and sag_coupling_mode and cfg.get("seed") is None:
                raise ValueError(
                    "`sag_coupling_replan_random_streams=true` requires a non-null top-level `seed`."
                )
            sag_coupling_replan_seeds = (
                derive_sag_coupling_replan_seeds(
                    total_seed=int(cfg.seed),
                    task_suite=str(cfg.EVALUATION.task_suite_name),
                    task_id=int(cfg.EVALUATION.task_id),
                    episode_idx=episode_idx,
                    replan_idx=policy_replan_idx,
                )
                if updated_replan_streams and sag_coupling_mode
                else None
            )
            sag_coupling_acceptance_seed = (
                None
                if action_infer_mode == "sag_coupling_serial"
                or sag_coupling_replan_seeds is None
                else sag_coupling_replan_seeds.acceptance_seed
            )
            (
                action_chunk,
                imgs,
                predicted_future_frames,
                current_latency_record,
                sag_residual_stats,
                sag_coupling_stats,
            ) = (model.predict_action_chunk if isinstance(model, RemoteLiberoPolicy) else _predict_action_chunk)(
                obs=obs,
                task_description=task_description,
                model=model,
                processor=processor,
                cfg=cfg,
                action_horizon=action_horizon,
                input_w=input_w,
                input_h=input_h,
                model_device=model_device,
                cached_context=cached_context,
                cached_context_mask=cached_context_mask,
                sag_coupling_process_noise_seed=(
                    None
                    if sag_coupling_replan_seeds is None
                    else sag_coupling_replan_seeds.process_noise_seed
                ),
                sag_coupling_acceptance_seed=sag_coupling_acceptance_seed,
                latency_metadata={
                    "task_suite": str(cfg.EVALUATION.task_suite_name),
                    "task_id": int(cfg.EVALUATION.task_id),
                    "episode_idx": episode_idx,
                    "replan_idx": policy_replan_idx,
                    "is_cold": policy_replan_idx < int(cfg.EVALUATION.get("latency_warmup_replans", 5)),
                    "num_inference_steps": int(cfg.EVALUATION.get("num_inference_steps")),
                    "action_horizon": action_horizon,
                    "replan_steps": replan_steps,
                    "latency_warmup_replans": int(cfg.EVALUATION.get("latency_warmup_replans", 5)),
                    "compile_action_infer": bool(cfg.EVALUATION.get("compile_action_infer", False)),
                    "timing_protocol": "synchronized_model_api_wallclock_v1",
                    "model_seed": None if cfg.get("seed") is None else int(cfg.seed),
                    "input_seed": int(cfg.EVALUATION.get("latency_input_seed", 0)),
                    "model_dtype": str(model.torch_dtype),
                    "device": str(model_device),
                    "device_name": (
                        torch.cuda.get_device_name(model_device)
                        if torch.cuda.is_available() and str(model_device).startswith("cuda")
                        else str(model_device)
                    ),
                    "input_shape": [1, 3, input_h, input_w],
                    "text_cache": cached_context is not None,
                },
            )
            if sag_residual_stats is not None:
                sag_residual_record = {
                    "task_suite": str(cfg.EVALUATION.task_suite_name),
                    "task_id": int(cfg.EVALUATION.task_id),
                    "episode_idx": episode_idx,
                    "replan_idx": policy_replan_idx,
                    "sag_residual_stats": sag_residual_stats,
                }
                if sag_residual_output_path is not None:
                    append_jsonl_record(sag_residual_output_path, sag_residual_record)
                sag_residual_records.append(sag_residual_record)
            if sag_coupling_stats is not None:
                sag_coupling_record = {
                    "task_suite": str(cfg.EVALUATION.task_suite_name),
                    "task_id": int(cfg.EVALUATION.task_id),
                    "episode_idx": episode_idx,
                    "replan_idx": policy_replan_idx,
                    "sag_coupling_stats": sag_coupling_stats,
                    "randomness_policy": (
                        "replan_stream_update_v1"
                        if sag_coupling_replan_seeds is not None
                        else "replan_stream_reset"
                    ),
                    "process_noise_seed": (
                        None
                        if sag_coupling_replan_seeds is None
                        else sag_coupling_replan_seeds.process_noise_seed
                    ),
                    "acceptance_seed": sag_coupling_acceptance_seed,
                }
                if sag_coupling_output_path is not None:
                    append_jsonl_record(sag_coupling_output_path, sag_coupling_record)
                sag_coupling_records.append(sag_coupling_record)
            policy_replan_idx += 1
            if predicted_future_frames is not None:
                current_replan_idx += 1
                current_predicted_future_clip = {
                    "replan_idx": current_replan_idx,
                    "gt_frames": [imgs.copy()],
                    "pred_frames": predicted_future_frames,
                }
            else:
                current_predicted_future_clip = None
            current_replan_step = 0
            if use_action_ensembler:
                ensembler.add_actions(action_chunk, t)
                pending_actions = [ensembler.get_action(ts).tolist() for ts in range(t, t + replan_steps)]
            else:
                pending_actions = action_chunk[:replan_steps].tolist()
            replay_images.append(imgs.copy())
        else:
            imgs = get_libero_image(obs)
            replay_images.append(imgs.copy())

        obs, _, done, _ = env.step(pending_actions.pop(0))
        if visualize_future_video and current_predicted_future_clip is not None:
            current_replan_step += 1
            if current_replan_step in capture_steps:
                current_predicted_future_clip["gt_frames"].append(get_libero_image(obs))
            if done or len(pending_actions) == 0:
                expected_frame_count = 1 + sum(
                    1 for capture_step in capture_steps if capture_step <= current_replan_step
                )
                gt_len = len(current_predicted_future_clip["gt_frames"])
                pred_len = len(current_predicted_future_clip["pred_frames"])
                assert gt_len == expected_frame_count, (
                    "GT future frames do not match expected capture count: "
                    f"gt_len={gt_len} expected={expected_frame_count} "
                    f"episode={episode_idx} replan={current_predicted_future_clip['replan_idx']} "
                    f"current_replan_step={current_replan_step} capture_steps={sorted(capture_steps)}."
                )
                assert pred_len >= expected_frame_count, (
                    "Predicted future frames shorter than expected capture count: "
                    f"pred_len={pred_len} expected={expected_frame_count} "
                    f"episode={episode_idx} replan={current_predicted_future_clip['replan_idx']}."
                )
                if pred_len != expected_frame_count:
                    logging.info(
                        "Align predicted clip length to executed steps: "
                        "episode=%s replan=%s done=%s expected=%s pred_full=%s",
                        episode_idx,
                        current_predicted_future_clip["replan_idx"],
                        done,
                        expected_frame_count,
                        pred_len,
                    )
                current_predicted_future_clip["pred_frames"] = current_predicted_future_clip["pred_frames"][
                    :expected_frame_count
                ]
                assert len(current_predicted_future_clip["gt_frames"]) == len(
                    current_predicted_future_clip["pred_frames"]
                ), (
                    "GT/pred frame count mismatch after alignment: "
                    f"len(gt_frames)={len(current_predicted_future_clip['gt_frames'])} "
                    f"len(pred_frames)={len(current_predicted_future_clip['pred_frames'])} "
                    f"episode={episode_idx} replan={current_predicted_future_clip['replan_idx']}."
                )
                clip_psnr = _compute_clip_mean_psnr(
                    current_predicted_future_clip["gt_frames"],
                    current_predicted_future_clip["pred_frames"],
                )
                if clip_psnr is not None:
                    episode_future_clip_psnr.append(clip_psnr)
                predicted_future_video_clips.append(current_predicted_future_clip)
                current_predicted_future_clip = None
        if current_latency_record is not None and (done or len(pending_actions) == 0):
            if latency_output_path is not None:
                append_jsonl_record(latency_output_path, current_latency_record)
            latency_records.append(current_latency_record)
            current_latency_record = None
        if (
            latency_enabled
            and len(pending_actions) == 0
            and policy_replan_idx >= latency_warmup_replans + latency_measure_replans
        ):
            break
        if done:
            break
        t += 1
    pbar.close()

    episode_mean_psnr = (
        float(np.mean(episode_future_clip_psnr)) if len(episode_future_clip_psnr) > 0 else None
    )
    return (
        bool(done),
        replay_images,
        predicted_future_video_clips,
        episode_mean_psnr,
        latency_records,
        sag_residual_records,
        sag_coupling_records,
    )


def run_single_task(
    task,
    initial_states,
    model: torch.nn.Module,
    processor: FastWAMProcessor,
    cfg: DictConfig,
    video_dir: Path,
    predicted_video_dir: Path,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
    env_factory: Callable = get_libero_env,
) -> dict:
    env_seed = (
        int(cfg.EVALUATION.get("latency_input_seed", 0))
        if bool(cfg.EVALUATION.get("latency_profile", False))
        else cfg.get("seed")
    )
    env, task_description = env_factory(task, LIBERO_ENV_RESOLUTION, env_seed)
    visualize_future_video = bool(cfg.EVALUATION.get("visualize_future_video", False))
    save_videos = bool(cfg.EVALUATION.get("save_videos", False))
    results = {
        "successes": 0,
        "failure_episodes": [],
        "success_episodes": [],
        "task_description": task_description,
    }
    if visualize_future_video:
        results["episode_future_video_psnr"] = []
        results["future_video_psnr_mean"] = None
    all_latency_records: list[dict[str, Any]] = []
    all_sag_residual_records: list[dict[str, Any]] = []
    all_sag_coupling_records: list[dict[str, Any]] = []
    sag_residual_output_path: Optional[Path] = None
    sag_coupling_output_path: Optional[Path] = None
    sag_residual_artifact_mode = _resolve_sag_residual_artifact_mode(cfg)
    sag_coupling_artifact_mode = _resolve_sag_coupling_artifact_mode(cfg)
    if (
        _normalize_action_infer_mode(cfg.EVALUATION.get("action_infer_mode", "idm")) == "sag_residual"
        and sag_residual_artifact_mode == "full"
    ):
        sag_residual_dir = Path(str(cfg.EVALUATION.output_dir)) / "sag_residual"
        sag_residual_dir.mkdir(parents=True, exist_ok=True)
        sag_residual_output_path = sag_residual_dir / (
            f"gpu{cfg.gpu_id}_{cfg.EVALUATION.task_suite_name}_task{cfg.EVALUATION.task_id}_replans.jsonl"
        )
    if (
        _normalize_action_infer_mode(cfg.EVALUATION.get("action_infer_mode", "idm"))
        in _SAG_COUPLING_MODES
        and sag_coupling_artifact_mode == "full"
    ):
        sag_coupling_dir = Path(str(cfg.EVALUATION.output_dir)) / "sag_coupling"
        sag_coupling_dir.mkdir(parents=True, exist_ok=True)
        sag_coupling_output_path = sag_coupling_dir / (
            f"gpu{cfg.gpu_id}_{cfg.EVALUATION.task_suite_name}_task{cfg.EVALUATION.task_id}_replans.jsonl"
        )
    cached_context: Optional[torch.Tensor] = None
    cached_context_mask: Optional[torch.Tensor] = None
    if bool(cfg.EVALUATION.get("latency_profile", False)):
        # Prepare language embeddings before timing model API calls.
        cached_context, cached_context_mask = model.encode_prompt(
            DEFAULT_PROMPT.format(task=task_description)
        )

    for trial_idx in range(int(cfg.EVALUATION.num_trials)):
        (
            success,
            replay_images,
            predicted_future_video_clips,
            episode_mean_psnr,
            episode_latency_records,
            episode_sag_residual_records,
            episode_sag_coupling_records,
        ) = run_single_episode(
            env=env,
            initial_state=initial_states[trial_idx],
            task_description=task_description,
            model=model,
            processor=processor,
            cfg=cfg,
            episode_idx=trial_idx,
            action_horizon=action_horizon,
            input_w=input_w,
            input_h=input_h,
            model_device=model_device,
            cached_context=cached_context,
            cached_context_mask=cached_context_mask,
            sag_residual_output_path=sag_residual_output_path,
            sag_coupling_output_path=sag_coupling_output_path,
        )
        all_latency_records.extend(episode_latency_records)
        all_sag_residual_records.extend(episode_sag_residual_records)
        all_sag_coupling_records.extend(episode_sag_coupling_records)
        if success:
            results["successes"] += 1
            results["success_episodes"].append(trial_idx)
        else:
            results["failure_episodes"].append(trial_idx)
        if visualize_future_video:
            results["episode_future_video_psnr"].append(episode_mean_psnr)

        if save_videos:
            save_rollout_video(
                video_dir,
                replay_images,
                f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
                success=success,
                task_description=task_description,
            )
        if visualize_future_video:
            if len(predicted_future_video_clips) == 0:
                logging.warning(
                    "No predicted future frames collected for task %s trial %s.",
                    cfg.EVALUATION.task_id,
                    trial_idx,
                )
            else:
                all_gt_frames = []
                all_pred_frames = []
                for clip in predicted_future_video_clips:
                    all_gt_frames.extend(clip["gt_frames"])
                    all_pred_frames.extend(clip["pred_frames"])
                    if save_videos:
                        save_prediction_video(
                            predicted_video_dir,
                            clip["gt_frames"],
                            clip["pred_frames"],
                            f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
                            clip["replan_idx"],
                            success=success,
                            task_description=task_description,
                        )
                if save_videos:
                    save_prediction_video(
                        predicted_video_dir,
                        all_gt_frames,
                        all_pred_frames,
                        f"task{cfg.EVALUATION.task_id}_trial{trial_idx}",
                        "all",
                        success=success,
                        task_description=task_description,
                    )

    if all_latency_records:
        latency_dir_value = cfg.EVALUATION.get("latency_output_dir")
        latency_dir = (
            Path(os.path.expanduser(os.path.expandvars(str(latency_dir_value))))
            if latency_dir_value
            else Path(str(cfg.EVALUATION.output_dir)) / "latency"
        )
        latency_dir.mkdir(parents=True, exist_ok=True)
        latency_summary = summarize_latency_records(all_latency_records)
        summary_path = latency_dir / f"gpu{cfg.gpu_id}_{cfg.EVALUATION.task_suite_name}_task{cfg.EVALUATION.task_id}_summary.json"
        summary_path.write_text(
            json.dumps(latency_summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        _write_latency_readme(
            latency_dir / "README.md",
            latency_summary,
            {
                "task_suite": str(cfg.EVALUATION.task_suite_name),
                "task_id": int(cfg.EVALUATION.task_id),
                "checkpoint": str(cfg.ckpt),
                "device_name": (
                    torch.cuda.get_device_name(model_device)
                    if torch.cuda.is_available() and str(model_device).startswith("cuda")
                    else str(model_device)
                ),
                "model_dtype": str(model.torch_dtype),
                "input_height": input_h,
                "input_width": input_w,
                "action_horizon": action_horizon,
                "num_inference_steps": int(cfg.EVALUATION.get("num_inference_steps")),
                "warmup_replans": int(cfg.EVALUATION.get("latency_warmup_replans")),
                "measure_replans": int(cfg.EVALUATION.get("latency_measure_replans")),
                "timing_protocol": "synchronized_model_api_wallclock_v1",
                "model_seed": None if cfg.get("seed") is None else int(cfg.seed),
                "input_seed": int(cfg.EVALUATION.get("latency_input_seed", 0)),
                "text_cache": bool(cached_context is not None),
            },
        )
        results["latency_record_count"] = len(all_latency_records)
        results["latency_summary_path"] = str(summary_path)

    sag_residual_statistics = summarize_sag_residual_records(all_sag_residual_records)
    if sag_residual_statistics is not None:
        results["sag_residual_statistics"] = sag_residual_statistics
        if sag_residual_output_path is not None:
            results["sag_residual_replans_path"] = str(sag_residual_output_path)
            results["sag_residual_representative_curve"] = build_sag_residual_episode_curve(
                all_sag_residual_records,
                output_dir=sag_residual_output_path.parent,
                task_id=int(cfg.EVALUATION.task_id),
            )

    sag_coupling_statistics = summarize_sag_coupling_records(all_sag_coupling_records)
    if sag_coupling_statistics is not None:
        results["sag_coupling_statistics"] = sag_coupling_statistics
        if sag_coupling_output_path is not None:
            results["sag_coupling_replans_path"] = str(sag_coupling_output_path)
            results["sag_coupling_representative_curve"] = build_sag_coupling_episode_curve(
                all_sag_coupling_records,
                output_dir=sag_coupling_output_path.parent,
                task_id=int(cfg.EVALUATION.task_id),
            )

    close_fn = getattr(env, "close", None)
    if close_fn is not None:
        close_fn()

    if visualize_future_video:
        valid_episode_psnr = [x for x in results["episode_future_video_psnr"] if x is not None]
        if len(valid_episode_psnr) > 0:
            results["future_video_psnr_mean"] = float(np.mean(valid_episode_psnr))
    return results


def _required_worker_path(name: str) -> Path:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        raise ValueError(f"{name} must be set in worker mode.")
    return Path(os.path.expanduser(os.path.expandvars(value))).resolve()


def _result_file(output_root: Path, suite_name: str, task_id: int, identity=None) -> Path | None:
    if identity is not None:
        return result_file(output_root, suite_name, task_id, identity)
    matches = sorted((output_root / suite_name).glob(f"gpu*_task{task_id}_results.json"))
    return matches[0] if matches else None


def _run_task_to_file(
    *,
    cfg: DictConfig,
    suite_name: str,
    task_id: int,
    model: torch.nn.Module,
    processor: FastWAMProcessor,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
    output_root: Path,
    worker_id: str | None,
) -> tuple[Path, dict]:
    identity = (EvaluationIdentity.from_config(cfg)
                if cfg.EVALUATION.get("libero_backend", "standard") == "standard" else None)
    if identity is not None:
        validate_run_identity(output_root, identity)
        existing = _result_file(output_root, suite_name, task_id, identity)
        if existing is not None:
            return existing, json.loads(existing.read_text(encoding="utf-8"))
    task_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    task_cfg.EVALUATION.task_suite_name = suite_name
    task_cfg.EVALUATION.task_id = int(task_id)

    task_suite = benchmark.get_benchmark_dict()[suite_name]()
    task = task_suite.get_task(task_id)
    libero_backend = resolve_libero_backend(
        str(task_cfg.EVALUATION.get("libero_backend", "standard"))
    )
    initial_states = load_task_initial_states(libero_backend, task_suite, task, task_id)
    while len(initial_states) < int(task_cfg.EVALUATION.num_trials):
        initial_states.extend(
            initial_states[: int(task_cfg.EVALUATION.num_trials) - len(initial_states)]
        )

    video_dir = output_root / suite_name / "videos"
    if bool(task_cfg.EVALUATION.get("save_videos", False)):
        video_dir.mkdir(parents=True, exist_ok=True)
    predicted_video_dir = output_root / suite_name / "predicted_videos"
    if (
        bool(task_cfg.EVALUATION.get("visualize_future_video", False))
        and bool(task_cfg.EVALUATION.get("save_videos", False))
    ):
        predicted_video_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    results = {
        "task_suite": suite_name,
        "task_id": task_id,
        "task_id_is_zero_based": True,
        "task_name": task.name,
        "libero_backend": libero_backend,
        "task_description": None,
        "successes": 0,
        "total_episodes": int(task_cfg.EVALUATION.num_trials),
        "gpu_id": int(task_cfg.gpu_id),
        "success_episodes": [],
        "failure_episodes": [],
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration": 0,
    }
    if worker_id is not None:
        results["worker_id"] = worker_id
    results.update(
        run_single_task(
            task=task,
            initial_states=initial_states,
            model=model,
            processor=processor,
            cfg=task_cfg,
            video_dir=video_dir,
            predicted_video_dir=predicted_video_dir,
            action_horizon=action_horizon,
            input_w=input_w,
            input_h=input_h,
            model_device=model_device,
            env_factory=get_libero_plus_env if libero_backend == "plus" else get_libero_env,
        )
    )
    results["duration"] = time.time() - start_time
    if identity is not None:
        results["evaluation_run_fingerprint"] = identity.metadata()

    result_dir = output_root / suite_name
    result_dir.mkdir(parents=True, exist_ok=True)
    output_file = result_dir / f"gpu{task_cfg.gpu_id}_task{task_id}_results.json"
    temp_output_file = result_dir / f".{output_file.name}.{os.getpid()}.tmp"
    temp_output_file.write_text(
        json.dumps(results, indent=4, cls=NumpyEncoder),
        encoding="utf-8",
    )
    os.replace(temp_output_file, output_file)
    return output_file, results


def _run_worker_loop(
    *,
    cfg: DictConfig,
    model: torch.nn.Module,
    processor: FastWAMProcessor,
    action_horizon: int,
    input_w: int,
    input_h: int,
    model_device: str,
    output_root: Path,
) -> None:
    pending_file = _required_worker_path("LIBERO_WORKER_PENDING_FILE")
    lock_file = _required_worker_path("LIBERO_WORKER_LOCK_FILE")
    status_dir = _required_worker_path("LIBERO_WORKER_STATUS_DIR")
    failed_file = _required_worker_path("LIBERO_WORKER_FAILED_FILE")
    stop_file = _required_worker_path("LIBERO_WORKER_STOP_FILE")
    worker_id = os.environ.get("LIBERO_WORKER_ID", str(cfg.gpu_id))
    identity = (EvaluationIdentity.from_config(cfg)
                if cfg.EVALUATION.get("libero_backend", "standard") == "standard" else None)

    write_worker_status(status_dir, worker_id, "idle", "model loaded")
    completed = 0
    skipped = 0
    while not stop_file.exists():
        task = pop_task(pending_file, lock_file, status_dir, worker_id)
        if task is None:
            time.sleep(0.2)
            continue

        suite_name, task_id = task
        try:
            if _result_file(output_root, suite_name, task_id, identity) is not None:
                skipped += 1
                continue
            output_file, _ = _run_task_to_file(
                cfg=cfg,
                suite_name=suite_name,
                task_id=task_id,
                model=model,
                processor=processor,
                action_horizon=action_horizon,
                input_w=input_w,
                input_h=input_h,
                model_device=model_device,
                output_root=output_root,
                worker_id=worker_id,
            )
            completed += 1
            print(f"worker {worker_id} completed {suite_name},{task_id}: {output_file}")
        except Exception as exc:
            with failed_file.open("a", encoding="utf-8") as f:
                f.write(
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')},{suite_name},{task_id},"
                    f"gpu={cfg.gpu_id},error={exc!r}\n"
                )
            write_worker_status(
                status_dir,
                worker_id,
                "failed",
                f"{suite_name},{task_id}: {exc!r}",
            )
            raise

    write_worker_status(
        status_dir,
        worker_id,
        "done",
        f"completed={completed} skipped={skipped}",
    )
    print(f"worker {worker_id} done: completed={completed} skipped={skipped}")


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero.yaml")
def eval_single_process(cfg: DictConfig):
    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)

    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must not be None.")
    if cfg.EVALUATION.get("libero_backend", "standard") == "standard":
        output_root = Path(os.path.expandvars(str(cfg.EVALUATION.output_dir))).expanduser().resolve()
        identity = EvaluationIdentity.from_config(cfg)
        validate_run_identity(output_root, identity)
        if os.environ.get("LIBERO_WORKER_MODE") != "1":
            existing = _result_file(output_root, str(cfg.EVALUATION.task_suite_name),
                                    int(cfg.EVALUATION.task_id), identity)
            if existing is not None:
                return json.loads(existing.read_text(encoding="utf-8"))
    _validate_visualize_future_video_cfg(cfg)

    env_num = int(cfg.EVALUATION.get("env_num", 1))
    if env_num != 1:
        raise ValueError(
            "Only env_num=1 is supported in eval_libero_single.py. "
            "Use run_libero_manager.py for multi-GPU task parallelism."
        )

    remote = "LIBERO_MODEL_SERVER_PORT" in os.environ
    if remote and bool(cfg.EVALUATION.get("latency_profile", False)):
        raise ValueError("Server-client LIBERO does not support latency_profile.")
    model_device = "cpu" if remote else _resolve_eval_device(cfg)
    model_dtype = _mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
    if remote:
        model = RemoteLiberoPolicy(torch_dtype=model_dtype)
    else:
        model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)
        _load_model_checkpoint(model, str(cfg.ckpt))
        model = model.to(model_device).eval()

    processor = None
    if not remote:
        from fasterwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

        dataset_stats_path = _resolve_dataset_stats_path(cfg)
        dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
        processor = instantiate(cfg.data.train.processor).eval()
        processor.set_normalizer_from_stats(dataset_stats)
        logging.info("Using dataset stats: %s", dataset_stats_path)

    action_horizon_cfg = cfg.EVALUATION.get("action_horizon", None)
    if action_horizon_cfg is None:
        action_horizon = int(cfg.data.train.num_frames) - 1
    else:
        action_horizon = int(action_horizon_cfg)
    if action_horizon <= 0:
        raise ValueError(f"EVALUATION.action_horizon must be positive, got {action_horizon}")

    video_size = cfg.data.train.get("video_size", [224, 224])
    if len(video_size) != 2:
        raise ValueError(f"data.train.video_size must be [H, W], got {video_size}")
    input_h = int(video_size[0])
    input_w = int(video_size[1])
    output_root = Path(
        os.path.expanduser(os.path.expandvars(str(cfg.EVALUATION.output_dir)))
    ).resolve()
    if os.environ.get("LIBERO_WORKER_MODE") == "1":
        _run_worker_loop(
            cfg=cfg,
            model=model,
            processor=processor,
            action_horizon=action_horizon,
            input_w=input_w,
            input_h=input_h,
            model_device=model_device,
            output_root=output_root,
        )
        return None

    _, results = _run_task_to_file(
        cfg=cfg,
        suite_name=str(cfg.EVALUATION.task_suite_name),
        task_id=int(cfg.EVALUATION.task_id),
        model=model,
        processor=processor,
        action_horizon=action_horizon,
        input_w=input_w,
        input_h=input_h,
        model_device=model_device,
        output_root=output_root,
        worker_id=None,
    )

    print(
        f"Task {cfg.EVALUATION.task_id} completed: "
        f"{results['successes']}/{cfg.EVALUATION.num_trials} successes"
    )
    if results.get("future_video_psnr_mean") is not None:
        print(f"Task {cfg.EVALUATION.task_id} future-video PSNR mean: {results['future_video_psnr_mean']:.4f}")
    print(f"Time taken: {results['duration']:.2f} seconds")
    return results


if __name__ == "__main__":
    eval_single_process()
