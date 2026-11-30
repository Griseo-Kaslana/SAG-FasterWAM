"""Capture model-ready LIBERO-Plus observations for latency benchmarks.

The generated artifacts contain only preprocessed CPU tensors.  The simulator
is used during capture and is not needed by the subsequent latency benchmark.
By default, capture task 0 in each of the four suites. A custom ``task_file``
selects the first listed task per suite. The requested base seed is passed
directly to the environment, as in the upstream evaluator.
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.libero.inference import (  # noqa: E402
    _mixed_precision_to_model_dtype,
    _obs_to_model_input,
    _resolve_dataset_stats_path,
)
from experiments.libero.libero_backends import (  # noqa: E402
    get_libero_plus_env,
    load_task_initial_states,
)
from experiments.libero.libero_utils import (  # noqa: E402
    LIBERO_ENV_RESOLUTION,
    get_libero_dummy_action,
)
from fasterwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor  # noqa: E402
from fasterwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json  # noqa: E402
from fasterwam.utils.latency_samples import save_latency_samples  # noqa: E402
from fasterwam.utils.pytorch_utils import set_global_seed  # noqa: E402
from libero.libero import benchmark  # noqa: E402


def _capture_config(cfg: DictConfig) -> DictConfig:
    return OmegaConf.merge(
        {
            "task_file": None,
            "task_suite": None,
            "task_id": 0,
            "output_path": None,
            "output_dir": "./logs/libero_plus_latency_inputs",
            "num_samples": 1,
            "base_seed": 42,
        },
        cfg.get("LATENCY_PLUS_CAPTURE", {}),
    )


def _first_task_per_suite(task_file: Path) -> dict[str, int]:
    selected: dict[str, int] = {}
    with task_file.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            fields = [field.strip() for field in stripped.split(",")]
            if len(fields) != 2:
                raise ValueError(
                    f"{task_file}:{line_number}: expected '<suite>,<task_id>', got {stripped!r}"
                )
            suite_name, task_id_text = fields
            try:
                task_id = int(task_id_text)
            except ValueError as exc:
                raise ValueError(
                    f"{task_file}:{line_number}: task_id must be an integer, got {task_id_text!r}"
                ) from exc
            selected.setdefault(suite_name, task_id)
    if not selected:
        raise ValueError(f"No tasks found in {task_file}")
    return selected


@hydra.main(config_path="../configs", config_name="sim_libero_plus.yaml", version_base="1.3")
def main(cfg: DictConfig) -> None:
    capture_cfg = _capture_config(cfg)
    num_samples = int(capture_cfg.num_samples)
    if num_samples <= 0:
        raise ValueError("LATENCY_PLUS_CAPTURE.num_samples must be positive")
    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must be set so dataset statistics can be resolved")

    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)

    dataset_stats = load_dataset_stats_from_json(str(_resolve_dataset_stats_path(cfg)))
    processor: FastWAMProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(dataset_stats)
    video_size = cfg.data.train.video_size
    input_h, input_w = int(video_size[0]), int(video_size[1])

    task_file = Path(str(capture_cfg.task_file)) if capture_cfg.task_file else None
    if capture_cfg.task_suite and task_file:
        raise ValueError("Choose task_suite or task_file, not both")
    selected = ({str(capture_cfg.task_suite): int(capture_cfg.task_id)} if capture_cfg.task_suite else
                _first_task_per_suite(task_file) if task_file else
                {suite: 0 for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10")})
    if capture_cfg.output_path and len(selected) != 1:
        raise ValueError("output_path requires a single selected task")
    base_seed = int(capture_cfg.base_seed)
    output_dir = Path(str(capture_cfg.output_dir))

    for suite_name, task_id in selected.items():
        with contextlib.redirect_stdout(io.StringIO()):
            task_suite = benchmark.get_benchmark_dict()[suite_name]()
        task = task_suite.get_task(task_id)
        initial_states = load_task_initial_states("plus", task_suite, task, task_id)
        env, task_description = get_libero_plus_env(task, LIBERO_ENV_RESOLUTION, base_seed)
        try:
            env.reset()
            obs = env.set_init_state(initial_states[0])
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
                    obs = env.set_init_state(initial_states[0])
        finally:
            close_fn = getattr(env, "close", None)
            if close_fn is not None:
                close_fn()

        output_path = (Path(str(capture_cfg.output_path)) if capture_cfg.output_path else
                       output_dir / f"{suite_name}_task{task_id}_seed{base_seed}.pt")
        save_latency_samples(
            output_path,
            samples=samples,
            metadata={
                "task_suite": suite_name,
                "task_id": task_id,
                "initial_state_index": 0,
                "task_description": task_description,
                "input_seed": base_seed,
                "input_shape": [3, input_h, input_w],
                "proprio_dim": int(samples[0]["proprio"].shape[0]),
                "preprocessing": "libero_eval_obs_to_model_input_v1",
                "model_dtype": str(_mixed_precision_to_model_dtype(cfg.mixed_precision)),
                "benchmark": "libero-plus",
                "source_task_file": str(task_file) if task_file else None,
                "source_base_seed": base_seed,
            },
        )
        print(f"Saved {len(samples)} samples for {suite_name},task{task_id} -> {output_path}")


if __name__ == "__main__":
    main()
