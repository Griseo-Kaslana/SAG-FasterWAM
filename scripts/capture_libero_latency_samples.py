"""Capture reproducible, model-ready LIBERO observations for latency benchmarks.

The output contains preprocessed CPU image/proprio tensors.  Subsequent latency
benchmarks read this artifact and do not start a simulator.
"""

from __future__ import annotations

import sys
from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.libero.inference import (
    _mixed_precision_to_model_dtype,
    _obs_to_model_input,
    _resolve_dataset_stats_path,
)
from experiments.libero.libero_utils import (
    LIBERO_ENV_RESOLUTION,
    get_libero_dummy_action,
    get_libero_env,
)
from fasterwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fasterwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fasterwam.utils.latency_samples import save_latency_samples
from fasterwam.utils.pytorch_utils import set_global_seed
from libero.libero import benchmark, get_libero_path


def _capture_config(cfg: DictConfig) -> DictConfig:
    return OmegaConf.merge(
        {
            "output_path": "./latency_samples/libero_inputs.pt",
            "num_samples": 1,
            "input_seed": 0,
        },
        cfg.get("LATENCY_CAPTURE", {}),
    )


@hydra.main(config_path="../configs", config_name="sim_libero.yaml", version_base="1.3")
def main(cfg: DictConfig) -> None:
    capture_cfg = _capture_config(cfg)
    num_samples = int(capture_cfg.num_samples)
    if num_samples <= 0:
        raise ValueError(f"LATENCY_CAPTURE.num_samples must be positive, got {num_samples}")
    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must be set so dataset statistics can be resolved.")
    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)

    dataset_stats = load_dataset_stats_from_json(str(_resolve_dataset_stats_path(cfg)))
    processor: FastWAMProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(dataset_stats)
    video_size = cfg.data.train.video_size
    input_h, input_w = int(video_size[0]), int(video_size[1])

    suite_name = str(cfg.EVALUATION.task_suite_name)
    task_id = int(cfg.EVALUATION.task_id)
    task_suite = benchmark.get_benchmark_dict()[suite_name]()
    task = task_suite.get_task(task_id)
    initial_states_path = (
        Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
    )
    initial_state = torch.load(initial_states_path, weights_only=False)[0]
    input_seed = int(capture_cfg.input_seed)
    env, task_description = get_libero_env(task, LIBERO_ENV_RESOLUTION, input_seed)

    try:
        env.reset()
        obs = env.set_init_state(initial_state)
        samples: list[dict[str, torch.Tensor]] = []
        for sample_index in range(num_samples):
            image, proprio, _ = _obs_to_model_input(
                obs,
                cfg=cfg,
                processor=processor,
                width=input_w,
                height=input_h,
                device="cpu",
                dtype=torch.float32,
            )
            samples.append({"image": image[0], "proprio": proprio[0]})
            if sample_index + 1 == num_samples:
                break
            obs, _, done, _ = env.step(get_libero_dummy_action())
            if done:
                env.reset()
                obs = env.set_init_state(initial_state)
    finally:
        close_fn = getattr(env, "close", None)
        if close_fn is not None:
            close_fn()

    output_path = Path(str(capture_cfg.output_path))
    save_latency_samples(
        output_path,
        samples=samples,
        metadata={
            "task_suite": suite_name,
            "benchmark": "libero",
            "task_id": task_id,
            "initial_state_index": 0,
            "task_description": task_description,
            "input_seed": input_seed,
            "input_shape": [3, input_h, input_w],
            "proprio_dim": int(samples[0]["proprio"].shape[0]),
            "preprocessing": "libero_eval_obs_to_model_input_v1",
            "model_dtype": str(_mixed_precision_to_model_dtype(cfg.mixed_precision)),
        },
    )
    print(f"Saved {len(samples)} model-ready LIBERO samples to {output_path.resolve()}")


if __name__ == "__main__":
    main()
