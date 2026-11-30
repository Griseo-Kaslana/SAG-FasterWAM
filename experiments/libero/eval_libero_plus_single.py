"""LIBERO-Plus heartbeat and result metadata, preserving upstream RNG behavior."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig

from experiments.libero import eval_libero_single as _base
from experiments.libero.libero_plus_seeding import (
    EvaluationIdentity,
    derive_run_fingerprint,
)

_ORIGINAL_RUN_SINGLE_EPISODE = _base.run_single_episode
_ORIGINAL_RUN_SINGLE_TASK = _base.run_single_task


def _write_plus_heartbeat(cfg: Any, episode_idx: int) -> None:
    """Report Plus rollout liveness without changing the ordinary worker."""
    if os.environ.get("LIBERO_WORKER_MODE") != "1":
        return
    status_dir = os.environ.get("LIBERO_WORKER_STATUS_DIR")
    if status_dir is None:
        raise RuntimeError("LIBERO-plus worker heartbeat requires LIBERO_WORKER_STATUS_DIR.")
    worker_id = os.environ.get("LIBERO_WORKER_ID")
    if worker_id is None:
        worker_id = str(cfg.get("gpu_id", 0))
    _base.write_worker_status(
        Path(status_dir),
        worker_id,
        "running",
        f"{cfg.EVALUATION.task_suite_name},{int(cfg.EVALUATION.task_id)}: episode={int(episode_idx)}",
    )


def _heartbeat_interval_seconds() -> float:
    raw_interval = os.environ.get("LIBERO_PLUS_HEARTBEAT_INTERVAL_SECONDS", "30")
    try:
        interval = float(raw_interval)
    except ValueError as exc:
        raise ValueError(
            "LIBERO_PLUS_HEARTBEAT_INTERVAL_SECONDS must be a positive number."
        ) from exc
    if interval <= 0:
        raise ValueError("LIBERO_PLUS_HEARTBEAT_INTERVAL_SECONDS must be positive.")
    return interval


def _heartbeat_until_stopped(
    stop_event: threading.Event,
    cfg: Any,
    episode_idx: int,
    interval_seconds: float,
) -> None:
    while not stop_event.wait(interval_seconds):
        _write_plus_heartbeat(cfg, episode_idx)


def run_single_episode_with_heartbeat(*args, **kwargs):
    """Report progress without reseeding the environment or global RNG streams."""
    cfg = kwargs["cfg"]
    _write_plus_heartbeat(cfg, int(kwargs["episode_idx"]))
    stop_event = threading.Event()
    heartbeat_thread = threading.Thread(
        target=_heartbeat_until_stopped,
        args=(stop_event, cfg, int(kwargs["episode_idx"]), _heartbeat_interval_seconds()),
        name="libero-plus-heartbeat",
        daemon=True,
    )
    heartbeat_thread.start()
    try:
        return _ORIGINAL_RUN_SINGLE_EPISODE(*args, **kwargs)
    finally:
        stop_event.set()
        heartbeat_thread.join()


def run_single_task_with_metadata(*args, **kwargs) -> dict:
    """Persist the protocol inputs needed to audit restart-safe evaluation."""
    result = _ORIGINAL_RUN_SINGLE_TASK(*args, **kwargs)
    cfg = kwargs["cfg"]
    identity = EvaluationIdentity(
        base_seed=None if cfg.get("seed") is None else int(cfg.seed),
        num_trials=int(cfg.EVALUATION.num_trials),
        run_fingerprint=derive_run_fingerprint(cfg),
    )
    result.update(
        identity.expected_task_result_metadata(
            str(cfg.EVALUATION.task_suite_name),
            int(cfg.EVALUATION.task_id),
        )
    )
    return result


_base.run_single_episode = run_single_episode_with_heartbeat
_base.run_single_task = run_single_task_with_metadata


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero_plus.yaml")
def main(cfg: DictConfig) -> None:
    _base.eval_single_process.__wrapped__(cfg)


if __name__ == "__main__":
    main()
