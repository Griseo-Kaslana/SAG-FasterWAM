"""Benchmark FasterWAM VAE, Visual, Action, and Overall latency from saved inputs.

Port of the FastWAM fixed-input latency protocol
(`cuda_event_paired_stages_v3`) for the FasterWAM `one_pass_future_cache`
inference path:

- Loads the real checkpoint and a captured fixed-input artifact (no simulator).
- Text encoding is performed once before timing and cached.
- Overall: prepared GPU image + proprio + cached text -> model inference
  entry -> raw CPU [action_horizon, action_dim] float32 action.
- Action (auxiliary): prepared visual K/V cache -> raw CPU action.
- VAE / Visual are paired stage diagnostics from the same timed calls.
- CUDA Events with pre/post ``torch.cuda.synchronize()``; eager only.

Use scripts/run_latency_evaluation.py to capture inputs and run this benchmark
with the paper settings:

    python scripts/run_latency_evaluation.py capture --benchmark libero
    python scripts/run_latency_evaluation.py run --benchmark libero

SAG-Coupling uses eight streams per LIBERO / LIBERO-Plus observation and one
per RoboTwin observation. Base and SAG-Residual use one stream.
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, Callable

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fasterwam.prompts import DEFAULT_PROMPT
from fasterwam.utils.cuda_latency_benchmark import (
    CudaBenchmarkResult,
    run_cuda_paired_benchmark,
)
from fasterwam.utils.latency_samples import LatencySampleArtifact, load_latency_samples
from fasterwam.utils.pytorch_utils import set_global_seed
from fasterwam.utils.sag_coupling_randomness import derive_sag_coupling_replan_seeds


def _benchmark_config(cfg: DictConfig) -> DictConfig:
    return OmegaConf.merge(
        {
            "sample_path": None,
            "benchmark": None,
            "output_path": "./latency_benchmark/fasterwam_latency.json",
            "warmup": 5,
            "iterations": 10,
            "model_seed": 42,
            "action_horizon": None,
            "num_inference_steps": None,
            "sample_index": 0,
            "action_infer_mode": "base",
            "sag_residual_threshold": 0.0,
            "sag_residual_window_size": 2,
            "sag_residual_disable_residual_screen": False,
            "sag_residual_disable_euler_correction": False,
            "sag_coupling_lambda": 0.10,
            "sag_coupling_window_size": 4,
            "sag_coupling_draft_mode": "frozen_clean_action",
            "sag_coupling_reuse_rejected_clean_action": True,
            "sag_coupling_lambda_last_step": None,
            # When supplied, each index maps to an episode index in the SAG-Coupling
            # replan-stream derivation; `model_seed` still controls the initial
            # action latent for every measured call. For Coupling, an omitted value
            # means the paper protocol's eight streams (0--7). Base and Residual
            # keep a single stream because they do not use replan randomness.
            "sag_coupling_replan_stream_indices": None,
            "sag_coupling_replan_total_seed": None,
            "sag_coupling_replan_idx": 0,
            # When set, load the cached T5 embedding for the task instruction
            # from this directory instead of running the text encoder.
            "text_embed_cache_dir": None,
        },
        cfg.get("LATENCY_BENCHMARK", {}),
    )


@dataclass(frozen=True)
class SAGCouplingReplanBenchmarkStream:
    # Explicit SAG-Coupling streams for one fixed initial action latent.
    stream_index: int | None
    process_noise_seed: int | None
    acceptance_seed: int | None


def _resolve_sag_coupling_replan_streams(
    benchmark_cfg: DictConfig,
    artifact_metadata: dict[str, object],
) -> tuple[SAGCouplingReplanBenchmarkStream, ...]:
    action_infer_mode = str(benchmark_cfg.action_infer_mode).strip().lower()
    raw_indices = benchmark_cfg.get("sag_coupling_replan_stream_indices")
    if raw_indices is None:
        if (action_infer_mode != "sag_coupling" or artifact_metadata.get("benchmark") == "robotwin"
                or benchmark_cfg.get("benchmark") == "robotwin"):
            return (SAGCouplingReplanBenchmarkStream(None, None, None),)
        raw_indices = tuple(range(8))

    if action_infer_mode not in {
        "sag_coupling",
        "sag_coupling_serial",
    }:
        raise ValueError(
            "`sag_coupling_replan_stream_indices` requires a SAG-Coupling action inference mode."
        )

    stream_indices = tuple(int(index) for index in raw_indices)
    if not stream_indices:
        raise ValueError("`sag_coupling_replan_stream_indices` must not be empty.")
    if any(index < 0 for index in stream_indices):
        raise ValueError("`sag_coupling_replan_stream_indices` must be non-negative.")
    if len(set(stream_indices)) != len(stream_indices):
        raise ValueError("`sag_coupling_replan_stream_indices` must not contain duplicates.")

    task_suite = artifact_metadata.get("task_suite")
    task_id = artifact_metadata.get("task_id")
    if not isinstance(task_suite, str) or not task_suite:
        raise ValueError("saved latency input is missing string `task_suite` metadata.")
    if not isinstance(task_id, int):
        raise ValueError("saved latency input is missing integer `task_id` metadata.")

    total_seed = (
        int(benchmark_cfg.model_seed)
        if benchmark_cfg.get("sag_coupling_replan_total_seed") is None
        else int(benchmark_cfg.sag_coupling_replan_total_seed)
    )
    replan_idx = int(benchmark_cfg.get("sag_coupling_replan_idx", 0))
    if replan_idx < 0:
        raise ValueError("`sag_coupling_replan_idx` must be non-negative.")

    streams = []
    for stream_index in stream_indices:
        seeds = derive_sag_coupling_replan_seeds(
            total_seed=total_seed,
            task_suite=task_suite,
            task_id=task_id,
            episode_idx=stream_index,
            replan_idx=replan_idx,
        )
        streams.append(
            SAGCouplingReplanBenchmarkStream(
                stream_index=stream_index,
                process_noise_seed=seeds.process_noise_seed,
                acceptance_seed=seeds.acceptance_seed,
            )
        )
    return tuple(streams)


def _resolve_cuda_device(device_spec: str) -> torch.device:
    """Resolve an unindexed CUDA setting within this process's visible GPUs."""
    device = torch.device(device_spec)
    if device.type != "cuda":
        raise ValueError(f"EVALUATION.device must be CUDA, got {device}")
    if device.index is None:
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return device


def _serialize_result(result: CudaBenchmarkResult) -> dict[str, object]:
    def stats(samples_ms: tuple[float, ...]) -> dict[str, object]:
        return {
            "samples_ms": list(samples_ms),
            "mean_ms": float(fmean(samples_ms)),
            "std_ms": float(stdev(samples_ms)) if len(samples_ms) > 1 else 0.0,
        }

    return {
        "warmup_count": result.warmup_count,
        "count": len(result.cuda_event_samples_ms),
        "cuda_event_ms": stats(result.cuda_event_samples_ms),
        "host_synchronized_ms": stats(result.host_synchronized_samples_ms),
    }


def _serialize_stage_samples(
    samples_ms: tuple[float, ...],
    *,
    warmup_count: int,
) -> dict[str, object]:
    return {
        "warmup_count": warmup_count,
        "count": len(samples_ms),
        "cuda_event_ms": {
            "samples_ms": list(samples_ms),
            "mean_ms": float(fmean(samples_ms)),
            "std_ms": float(stdev(samples_ms)) if len(samples_ms) > 1 else 0.0,
        },
    }


def _prepare_gpu_samples(
    artifact: LatencySampleArtifact,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> list[dict[str, torch.Tensor]]:
    return [
        {
            "image": sample["image"].unsqueeze(0).to(device=device, dtype=dtype),
            "proprio": sample["proprio"].unsqueeze(0).to(device=device, dtype=dtype),
        }
        for sample in artifact.samples
    ]


@hydra.main(config_path="../configs", config_name="sim_libero.yaml", version_base="1.3")
def main(cfg: DictConfig) -> None:
    benchmark_cfg = _benchmark_config(cfg)
    if benchmark_cfg.sample_path is None:
        raise ValueError("LATENCY_BENCHMARK.sample_path must point to a captured .pt artifact.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for CUDA Event latency measurement.")

    device = _resolve_cuda_device(str(cfg.EVALUATION.device))
    torch.cuda.set_device(device)
    set_global_seed(int(benchmark_cfg.model_seed), get_worker_init_fn=False)
    model_dtype = {
        "no": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[str(cfg.mixed_precision)]
    model = instantiate(cfg.model, model_dtype=model_dtype, device=str(device))
    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must be set.")
    model.load_checkpoint(str(cfg.ckpt))
    model = model.to(device).eval()

    artifact = load_latency_samples(str(benchmark_cfg.sample_path))
    gpu_samples = _prepare_gpu_samples(artifact, device=device, dtype=model.torch_dtype)
    sample_index = int(benchmark_cfg.sample_index)
    if not 0 <= sample_index < len(gpu_samples):
        raise ValueError(
            f"LATENCY_BENCHMARK.sample_index must be in [0, {len(gpu_samples) - 1}], "
            f"got {sample_index}"
        )
    selected_sample = gpu_samples[sample_index]
    expected_shape = tuple(int(value) for value in artifact.metadata["input_shape"])
    if tuple(selected_sample["image"].shape[1:]) != expected_shape:
        raise ValueError("saved input shape does not match artifact metadata")
    if int(selected_sample["proprio"].shape[1]) != int(artifact.metadata["proprio_dim"]):
        raise ValueError("saved proprio dimension does not match artifact metadata")

    task_description = artifact.metadata.get("task_description")
    if not isinstance(task_description, str) or not task_description:
        raise ValueError("saved latency samples must include task_description metadata")
    # Text encoding happens once, before any timed call, and is cached.
    cache_dir = benchmark_cfg.get("text_embed_cache_dir")
    if cache_dir is not None:
        import hashlib

        prompt = DEFAULT_PROMPT.format(task=task_description)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        context_len = int(cfg.data.train.get("context_len", 128))
        cache_path = (
            Path(str(cache_dir)) / f"{hashed}.t5_len{context_len}.wan22ti2v5b.pt"
        )
        if not cache_path.is_file():
            raise FileNotFoundError(f"Missing cached text embedding: {cache_path}")
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        context = payload["context"].unsqueeze(0).to(device=device, dtype=model.torch_dtype)
        context_mask = payload["mask"].unsqueeze(0).to(device=device)
    else:
        context, context_mask = model.encode_prompt(DEFAULT_PROMPT.format(task=task_description))
    torch.cuda.synchronize(device)

    action_horizon = (
        int(cfg.data.train.num_frames) - 1
        if benchmark_cfg.action_horizon is None
        else int(benchmark_cfg.action_horizon)
    )
    num_video_frames = (
        (int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1
    )
    num_inference_steps = (
        int(cfg.eval_num_inference_steps)
        if benchmark_cfg.num_inference_steps is None
        else int(benchmark_cfg.num_inference_steps)
    )
    warmup = int(benchmark_cfg.warmup)
    iterations = int(benchmark_cfg.iterations)
    model_seed = int(benchmark_cfg.model_seed)
    rand_device = str(cfg.EVALUATION.rand_device)
    action_infer_mode = str(benchmark_cfg.action_infer_mode).strip().lower()
    sag_coupling_modes = {
        "sag_coupling_serial",
        "sag_coupling",
    }
    if action_infer_mode not in {"base", "sag_residual", *sag_coupling_modes}:
        raise ValueError(
            f"Unsupported LATENCY_BENCHMARK.action_infer_mode: {action_infer_mode!r}. "
            f"Expected one of: {sorted({'base', 'sag_residual', *sag_coupling_modes})}."
        )
    sag_residual_threshold = float(benchmark_cfg.sag_residual_threshold)
    sag_residual_window_size = int(benchmark_cfg.sag_residual_window_size)
    sag_residual_disable_residual_screen = bool(
        benchmark_cfg.sag_residual_disable_residual_screen
    )
    sag_residual_disable_euler_correction = bool(
        benchmark_cfg.sag_residual_disable_euler_correction
    )
    sag_coupling_lambda = float(benchmark_cfg.sag_coupling_lambda)
    sag_coupling_window_size = int(benchmark_cfg.sag_coupling_window_size)
    sag_coupling_draft_mode = str(benchmark_cfg.sag_coupling_draft_mode)
    sag_coupling_reuse_rejected_clean_action = bool(
        benchmark_cfg.sag_coupling_reuse_rejected_clean_action
    )
    sag_coupling_lambda_last_step = (
        None
        if benchmark_cfg.sag_coupling_lambda_last_step is None
        else float(benchmark_cfg.sag_coupling_lambda_last_step)
    )

    last_action_output: torch.Tensor | None = None
    last_sag_residual_stats: dict[str, object] | None = None
    last_sag_coupling_stats: dict[str, object] | None = None

    random_streams = _resolve_sag_coupling_replan_streams(benchmark_cfg, artifact.metadata)
    sag_coupling_serial_modes = {
        "sag_coupling_serial",
    }

    def run_overall(
        stage_span: Callable[[str], object],
        random_stream: SAGCouplingReplanBenchmarkStream,
    ) -> dict[str, object]:
        nonlocal last_action_output, last_sag_residual_stats, last_sag_coupling_stats
        result = model.infer_action_one_pass_future_cache(
            prompt=None,
            context=context,
            context_mask=context_mask,
            input_image=selected_sample["image"],
            proprio=selected_sample["proprio"],
            action_horizon=action_horizon,
            num_video_frames=num_video_frames,
            num_inference_steps=num_inference_steps,
            sigma_shift=(
                None
                if cfg.EVALUATION.sigma_shift is None
                else float(cfg.EVALUATION.sigma_shift)
            ),
            seed=model_seed,
            rand_device=rand_device,
            stage_span=stage_span,
            action_infer_mode=action_infer_mode,
            sag_residual_threshold=sag_residual_threshold,
            sag_residual_window_size=sag_residual_window_size,
            sag_residual_disable_residual_screen=sag_residual_disable_residual_screen,
            sag_residual_disable_euler_correction=sag_residual_disable_euler_correction,
            sag_coupling_lambda=sag_coupling_lambda,
            sag_coupling_window_size=sag_coupling_window_size,
            sag_coupling_draft_mode=sag_coupling_draft_mode,
            sag_coupling_reuse_rejected_clean_action=sag_coupling_reuse_rejected_clean_action,
            sag_coupling_lambda_last_step=sag_coupling_lambda_last_step,
            sag_coupling_process_noise_seed=random_stream.process_noise_seed,
            sag_coupling_acceptance_seed=(
                None
                if action_infer_mode in sag_coupling_serial_modes
                else random_stream.acceptance_seed
            ),
        )
        last_action_output = result["action"]
        last_sag_residual_stats = result.get("sag_residual_stats")
        last_sag_coupling_stats = result.get("sag_coupling_stats")
        return result

    paired_results = []
    stream_runs: list[dict[str, object]] = []
    for random_stream in random_streams:
        paired_result = run_cuda_paired_benchmark(
            lambda stage_span, active_stream=random_stream: run_overall(
                stage_span, active_stream
            ),
            warmup=warmup,
            iterations=iterations,
        )
        if last_action_output is None:
            raise RuntimeError("Action benchmark returned no output tensor.")
        expected_action_shape = (action_horizon, int(model.action_expert.action_dim))
        if tuple(last_action_output.shape) != expected_action_shape:
            raise ValueError(
                f"Action output shape must be {expected_action_shape}, "
                f"got {tuple(last_action_output.shape)}"
            )
        if last_action_output.device.type != "cpu":
            raise ValueError(
                "Action output must be materialized on CPU after the timed call, "
                f"got {last_action_output.device}"
            )
        if not bool(torch.isfinite(last_action_output).all().item()):
            raise ValueError("Action output contains non-finite values.")
        paired_results.append(paired_result)
        stream_runs.append(
            {
                "stream_index": random_stream.stream_index,
                "process_noise_seed": random_stream.process_noise_seed,
                "acceptance_seed": random_stream.acceptance_seed,
                "sag_coupling_stats": last_sag_coupling_stats,
                "metrics": {
                    name: _serialize_stage_samples(
                        paired_result.stage_samples_ms[name], warmup_count=warmup
                    )
                    for name in ("vae_encode", "visual", "action")
                }
                | {"overall": _serialize_result(paired_result.overall)},
            }
        )

    overall_result = CudaBenchmarkResult(
        warmup_count=warmup,
        cuda_event_samples_ms=tuple(
            sample
            for result in paired_results
            for sample in result.overall.cuda_event_samples_ms
        ),
        host_synchronized_samples_ms=tuple(
            sample
            for result in paired_results
            for sample in result.overall.host_synchronized_samples_ms
        ),
    )
    paired_stage_results = {
        name: _serialize_stage_samples(
            tuple(
                sample
                for result in paired_results
                for sample in result.stage_samples_ms[name]
            ),
            warmup_count=warmup,
        )
        for name in ("vae_encode", "visual", "action")
    }
    for name, result in paired_stage_results.items():
        stats = result["cuda_event_ms"]
        print(
            f"{name}: event={stats['mean_ms']:.3f} +/- "
            f"{stats['std_ms']:.3f} ms (paired)"
        )
    print(
        f"Overall: event={overall_result.cuda_event_mean_ms:.3f} +/- "
        f"{overall_result.cuda_event_std_ms:.3f} ms, "
        f"host={overall_result.host_synchronized_mean_ms:.3f} +/- "
        f"{overall_result.host_synchronized_std_ms:.3f} ms"
    )

    report = {
        "timing_protocol": "cuda_event_paired_stages_v3",
        "model_entry": "infer_action_one_pass_future_cache",
        "captured_input_path": str(Path(benchmark_cfg.sample_path).resolve()),
        "captured_input_metadata": artifact.metadata,
        "environment": {
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "python": platform.python_version(),
        },
        "workload": {
            "dtype": str(model.torch_dtype),
            "model_seed": model_seed,
            "action_horizon": action_horizon,
            "num_video_frames": num_video_frames,
            "num_inference_steps": num_inference_steps,
            "sigma_shift": float(cfg.EVALUATION.sigma_shift) if cfg.EVALUATION.sigma_shift is not None else float(cfg.model.action_scheduler.infer_shift),
            "compile_action_infer": False,
            "action_infer_mode": action_infer_mode,
            "sag_residual_threshold": sag_residual_threshold,
            "sag_residual_window_size": sag_residual_window_size,
            "sag_residual_disable_residual_screen": sag_residual_disable_residual_screen,
            "sag_residual_disable_euler_correction": sag_residual_disable_euler_correction,
            "sag_coupling_lambda": sag_coupling_lambda,
            "sag_coupling_window_size": sag_coupling_window_size,
            "sag_coupling_draft_mode": sag_coupling_draft_mode,
            "sag_coupling_reuse_rejected_clean_action": sag_coupling_reuse_rejected_clean_action,
            "sag_coupling_lambda_last_step": sag_coupling_lambda_last_step,
            "sag_coupling_replan_stream_indices": [
                stream.stream_index for stream in random_streams
            ],
            "sag_coupling_replan_total_seed": (
                model_seed
                if benchmark_cfg.get("sag_coupling_replan_total_seed") is None
                else int(benchmark_cfg.sag_coupling_replan_total_seed)
            ),
            "sag_coupling_replan_idx": int(benchmark_cfg.sag_coupling_replan_idx),
            "initial_action_seed": model_seed,
            "sample_index": sample_index,
            "text_encoding_included": False,
            "image_preprocessing_included": False,
            "action_postprocessing_included": False,
        },
        "boundaries": {
            "vae_encode": "prepared GPU image -> VAE latent",
            "visual": "prepared VAE latent/text/proprio -> visual context and reusable K/V cache",
            "action": f"prepared visual K/V cache -> action noise, {num_inference_steps} denoise/scheduler steps ({action_infer_mode}), raw CPU action",
            "overall": "prepared GPU image/text/proprio -> model.infer_action_one_pass_future_cache -> raw CPU action",
        },
        "paired_components": paired_stage_results,
        "sag_residual_stats": last_sag_residual_stats,
        "sag_coupling_stats": last_sag_coupling_stats,
        "sag_coupling_replan_stream_runs": stream_runs,
        "action_output": {
            "shape": list(last_action_output.shape),
            "device": str(last_action_output.device),
            "dtype": str(last_action_output.dtype),
            "finite": bool(torch.isfinite(last_action_output).all().item()),
        },
        "metrics": {
            "vae_encode": paired_stage_results["vae_encode"],
            "visual": paired_stage_results["visual"],
            "action": paired_stage_results["action"],
            "overall": _serialize_result(overall_result),
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    output_path = Path(str(benchmark_cfg.output_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Saved latency report to {output_path.resolve()}")


if __name__ == "__main__":
    main()
