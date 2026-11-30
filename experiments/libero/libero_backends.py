"""Backend-specific LIBERO environment and initial-state adapters."""

from pathlib import Path
from typing import Any

import torch
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv, SubprocVectorEnv


def resolve_libero_backend(name: str) -> str:
    """Validate the evaluator backend selector."""
    if name not in {"standard", "plus"}:
        raise ValueError(
            f"Unsupported LIBERO backend: {name!r}. Expected 'standard' or 'plus'."
        )
    return name


def load_task_initial_states(
    backend: str,
    task_suite: Any,
    task: Any,
    task_id: int,
) -> Any:
    """Load task states using the backend's native identifier mapping."""
    backend = resolve_libero_backend(backend)
    if backend == "standard":
        path = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
        return torch.load(path, weights_only=False)
    return task_suite.get_task_init_states(task_id)


def get_libero_plus_env(task: Any, resolution: int, seed: int, env_num: int = 1):
    """Construct a LIBERO-plus environment with its required string BDDL path."""
    task_bddl_file = (
        Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    )
    env_args = {
        "bddl_file_name": str(task_bddl_file),
        "camera_heights": resolution,
        "camera_widths": resolution,
    }
    if env_num > 1:
        env = SubprocVectorEnv([lambda: OffScreenRenderEnv(**env_args) for _ in range(env_num)])
    else:
        env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env, task.language
