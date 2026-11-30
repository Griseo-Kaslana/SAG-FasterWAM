import logging
import os
import sys
import time
import inspect
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fasterwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fasterwam.prompts import DEFAULT_PROMPT
from fasterwam.utils.action_inference import action_inference_method, normalize_action_mode
from fasterwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

from experiments.robotwin.policy_config import (
    _is_none_like, apply_model_overrides, compose_sim_config, resolve_policy_options,
)

logger = logging.getLogger(__name__)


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


def _compose_sim_cfg(sim_cfg_path, sim_cfg_name, sim_task):
    return compose_sim_config(sim_cfg_path, sim_cfg_name, sim_task,
                              configs_root=PROJECT_ROOT / "configs")


def _resolve_dataset_stats_path(dataset_stats_path: Optional[str]) -> Path:
    if _is_none_like(dataset_stats_path):
        raise FileNotFoundError(
            "`dataset_stats_path` is required. "
            "Please pass it from eval entrypoint overrides."
        )
    resolved = Path(str(dataset_stats_path)).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Dataset stats path not found: {resolved}")
    return resolved


def _resize_rgb(image: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    pil_image = Image.fromarray(image.astype(np.uint8), mode="RGB")
    resized = pil_image.resize(size_wh, resample=Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def normalize_robotwin_state(processor, state: np.ndarray) -> torch.Tensor:
    state_meta = processor.shape_meta["state"]
    if len(state_meta) != 1:
        raise ValueError("Expected exactly one merged state key in shape_meta['state'].")
    state_key = state_meta[0]["key"]
    state_batch = {"state": {state_key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)}}
    state_batch = processor.action_state_transform(state_batch)
    state_batch = processor.normalizer.forward(state_batch)
    return state_batch["state"][state_key]


def build_robotwin_image_tensor(observation: Dict[str, Any], *, device, dtype) -> torch.Tensor:
    obs_data = observation["observation"]
    head = _resize_rgb(obs_data["head_camera"]["rgb"], (320, 256))
    left = _resize_rgb(obs_data["left_camera"]["rgb"], (160, 128))
    right = _resize_rgb(obs_data["right_camera"]["rgb"], (160, 128))
    bottom = np.concatenate([left, right], axis=1)
    image = np.concatenate([head, bottom], axis=0)  # [384, 320, 3]
    image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
    return image_tensor * (2.0 / 255.0) - 1.0


class WorldActionRobotWinPolicy:
    def __init__(
        self,
        model_cfg: DictConfig,
        processor_cfg: DictConfig,
        checkpoint_path: str,
        dataset_stats_path: Path,
        device: str,
        model_dtype: torch.dtype,
        action_horizon: int,
        replan_steps: int,
        num_inference_steps: int,
        sigma_shift: Optional[float],
        seed: Optional[int],
        text_cfg_scale: float,
        negative_prompt: str,
        rand_device: str,
        tiled: bool,
        timing_enabled: bool,
        num_video_frames: int,
        action_infer_mode: str = "base",
        sag_residual_threshold: float = 0.1,
        sag_residual_window_size: int = 8,
        sag_coupling_lambda: float = 0.0,
        sag_coupling_window_size: int = 2,
        sag_coupling_draft_mode: str = "frozen_velocity",
        sag_coupling_reuse_rejected_clean_action: bool = False,
        sag_coupling_lambda_last_step: Optional[float] = None,
        sag_residual_disable_residual_screen: bool = False,
        sag_residual_disable_euler_correction: bool = False,
    ) -> None:
        model_cfg_copy = OmegaConf.create(OmegaConf.to_container(model_cfg, resolve=True))
        model_cfg_copy.load_text_encoder = True

        self.model = instantiate(model_cfg_copy, model_dtype=model_dtype, device=device)
        self.model.load_checkpoint(checkpoint_path)
        self.model = self.model.to(device).eval()

        self.processor: FastWAMProcessor = instantiate(processor_cfg).eval()
        dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
        self.processor.set_normalizer_from_stats(dataset_stats)

        self.action_horizon = int(action_horizon)
        self.replan_steps = int(max(1, min(replan_steps, action_horizon)))
        self.num_inference_steps = int(num_inference_steps)
        self.sigma_shift = sigma_shift
        self.seed = seed
        self.text_cfg_scale = float(text_cfg_scale)
        self.negative_prompt = str(negative_prompt)
        self.rand_device = str(rand_device)
        self.tiled = bool(tiled)
        self.timing_enabled = bool(timing_enabled)
        self._num_video_frames = int(num_video_frames)
        self.action_infer_mode = normalize_action_mode(action_infer_mode)
        self._action_infer_fn = action_inference_method(self.model, self.action_infer_mode)
        self.sag_residual_disable_residual_screen = bool(sag_residual_disable_residual_screen)
        self.sag_residual_disable_euler_correction = bool(sag_residual_disable_euler_correction)
        self.sag_residual_threshold = float(sag_residual_threshold)
        self.sag_residual_window_size = int(sag_residual_window_size)
        self.sag_coupling_lambda = float(sag_coupling_lambda)
        self.sag_coupling_window_size = int(sag_coupling_window_size)
        self.sag_coupling_draft_mode = str(sag_coupling_draft_mode)
        self.sag_coupling_reuse_rejected_clean_action = bool(sag_coupling_reuse_rejected_clean_action)
        self.sag_coupling_lambda_last_step = (
            None
            if sag_coupling_lambda_last_step is None
            else float(sag_coupling_lambda_last_step)
        )
        self._last_infer_stats: Optional[Dict[str, Any]] = None

        self.pending_actions: deque[np.ndarray] = deque()
        self.episode_count = 0
        self.step_count = 0
        self._timing_rollout = {"infer_s": 0.0, "sim_s": 0.0}

        logger.info(
            "Initialized WorldActionRobotWinPolicy | ckpt=%s | stats=%s | horizon=%d | replan=%d",
            checkpoint_path,
            dataset_stats_path,
            self.action_horizon,
            self.replan_steps,
        )

    def _normalize_state(self, state: np.ndarray) -> torch.Tensor:
        return normalize_robotwin_state(self.processor, state)

    def _denormalize_action(self, action: torch.Tensor) -> np.ndarray:
        if action.ndim == 2:
            action = action.unsqueeze(0)
        if action.ndim != 3:
            raise ValueError(f"Expected action tensor [B,T,D], got {tuple(action.shape)}")

        action_meta = self.processor.shape_meta["action"]
        if len(action_meta) != 1:
            raise ValueError("Expected exactly one merged action key in shape_meta['action'].")

        action_key = action_meta[0]["key"]
        normalizer = self.processor.normalizer.normalizers["action"][action_key]
        denorm = normalizer.backward(action.to(dtype=torch.float32, device="cpu"))
        return denorm.numpy()

    def _build_robotwin_image_tensor(self, observation: Dict[str, Any]) -> torch.Tensor:
        return build_robotwin_image_tensor(observation, device=self.model.device, dtype=self.model.torch_dtype)

    def _infer_action_chunk(self, observation: Dict[str, Any], instruction: str) -> np.ndarray:
        image_tensor = self._build_robotwin_image_tensor(observation)
        state_vector = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        proprio = self._normalize_state(state_vector)

        prompt = DEFAULT_PROMPT.format(task=instruction)
        infer_kwargs = {
            "prompt": prompt,
            "input_image": image_tensor,
            "action_horizon": self.action_horizon,
            "proprio": proprio,
            "negative_prompt": self.negative_prompt,
            "text_cfg_scale": self.text_cfg_scale,
            "num_inference_steps": self.num_inference_steps,
            "sigma_shift": self.sigma_shift,
            "seed": self.seed,
            "rand_device": self.rand_device,
            "tiled": self.tiled,
        }
        infer_parameters = inspect.signature(self._action_infer_fn).parameters
        for key in ("sag_residual_disable_residual_screen", "sag_residual_disable_euler_correction"):
            if key in infer_parameters:
                infer_kwargs[key] = getattr(self, key)
        if "action_infer_mode" in infer_parameters:
            infer_kwargs["action_infer_mode"] = self.action_infer_mode
        if "sag_residual_threshold" in infer_parameters:
            infer_kwargs["sag_residual_threshold"] = self.sag_residual_threshold
        if "sag_residual_window_size" in infer_parameters:
            infer_kwargs["sag_residual_window_size"] = self.sag_residual_window_size
        if "sag_coupling_lambda" in infer_parameters:
            infer_kwargs["sag_coupling_lambda"] = self.sag_coupling_lambda
        if "sag_coupling_window_size" in infer_parameters:
            infer_kwargs["sag_coupling_window_size"] = self.sag_coupling_window_size
        if "sag_coupling_draft_mode" in infer_parameters:
            infer_kwargs["sag_coupling_draft_mode"] = self.sag_coupling_draft_mode
        if "sag_coupling_reuse_rejected_clean_action" in infer_parameters:
            infer_kwargs["sag_coupling_reuse_rejected_clean_action"] = (
                self.sag_coupling_reuse_rejected_clean_action
            )
        if "sag_coupling_lambda_last_step" in infer_parameters and self.sag_coupling_lambda_last_step is not None:
            infer_kwargs["sag_coupling_lambda_last_step"] = self.sag_coupling_lambda_last_step
        if "num_video_frames" in infer_parameters:
            infer_kwargs["num_video_frames"] = int(self._num_video_frames)
        infer_t0 = time.perf_counter() if self.timing_enabled else 0.0
        with torch.no_grad():
            pred = self._action_infer_fn(**infer_kwargs)
        if self.timing_enabled:
            self._timing_rollout["infer_s"] += time.perf_counter() - infer_t0

        action_tensor = pred["action"]  # [T, D]
        self._last_infer_stats = pred.get("sag_coupling_stats", pred.get("sag_residual_stats"))
        action_chunk = self._denormalize_action(action_tensor)[0]  # [T, D]
        return action_chunk

    def _fill_action_queue(self, observation: Dict[str, Any], instruction: str) -> None:
        action_chunk = self._infer_action_chunk(observation=observation, instruction=instruction)
        n_exec = min(self.replan_steps, action_chunk.shape[0])
        for i in range(n_exec):
            self.pending_actions.append(np.asarray(action_chunk[i], dtype=np.float32))

    def should_request_observation(self) -> bool:
        return not self.pending_actions

    def step(self, task_env, observation: Optional[Dict[str, Any]]) -> None:
        if not self.pending_actions:
            if observation is None:
                raise ValueError(
                    "Observation is required when action queue is empty "
                    "(replan step for fasterwam)."
                )
            instruction = task_env.get_instruction()
            self._fill_action_queue(observation=observation, instruction=instruction)

        if not self.pending_actions:
            logger.warning("No action generated; skip current eval step.")
            return

        action = self.pending_actions.popleft()
        sim_t0 = time.perf_counter() if self.timing_enabled else 0.0
        task_env.take_action(action, action_type="qpos")
        if self.timing_enabled:
            self._timing_rollout["sim_s"] += time.perf_counter() - sim_t0
        self.step_count += 1

    def reset_timing_rollout(self) -> None:
        self._timing_rollout["infer_s"] = 0.0
        self._timing_rollout["sim_s"] = 0.0

    def get_timing_rollout(self) -> Dict[str, float]:
        return {
            "infer_s": float(self._timing_rollout["infer_s"]),
            "sim_s": float(self._timing_rollout["sim_s"]),
        }

    def reset(self) -> None:
        self.pending_actions.clear()
        self.episode_count += 1
        self.step_count = 0
        self.reset_timing_rollout()


def encode_obs(observation: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return observation


def get_model(usr_args: Dict[str, Any]):
    sim_cfg_path = usr_args.get("sim_cfg_path")
    sim_cfg_name = usr_args.get("sim_cfg_name")
    sim_task = usr_args.get("sim_task")
    cfg = _compose_sim_cfg(
        sim_cfg_path=sim_cfg_path,
        sim_cfg_name=sim_cfg_name,
        sim_task=sim_task,
    )

    checkpoint_path = usr_args.get("ckpt_setting")
    if _is_none_like(checkpoint_path):
        raise ValueError("`ckpt_setting` is required and must be a valid checkpoint path.")

    apply_model_overrides(usr_args, cfg)
    options = resolve_policy_options(usr_args, cfg)
    device = options.pop("device")
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA is unavailable; fallback device to cpu.")
        device = "cpu"
    model_dtype = _mixed_precision_to_model_dtype(options.pop("mixed_precision"))
    dataset_stats_path = _resolve_dataset_stats_path(usr_args.get("dataset_stats_path"))
    policy = WorldActionRobotWinPolicy(
        model_cfg=cfg.model,
        processor_cfg=cfg.data.train.processor,
        checkpoint_path=str(checkpoint_path),
        dataset_stats_path=dataset_stats_path,
        device=device,
        model_dtype=model_dtype,
        **options,
    )
    return policy


def eval(TASK_ENV, model, observation: Optional[Dict[str, Any]]):
    obs = encode_obs(observation)
    model.step(TASK_ENV, obs)


def reset_model(model):
    model.reset()
