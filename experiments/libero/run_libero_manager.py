"""Run original LIBERO tasks with configurable persistent workers per GPU."""

import json
import math
import os
import random
import shlex
import shutil
import subprocess
import sys
import time
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import TextIO

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from experiments.libero.summarize_results import summarize_results
from experiments.libero.summarize_libero_plus_results import summarize_libero_plus_results
from experiments.libero.evaluation_results import EvaluationIdentity, prepare_run, result_file, validate_run_identity
from experiments.libero.libero_rpc import ModelServerPool
from experiments.libero.worker_pool import pending_task_count, read_worker_status, requeue_task


def _suite_task_counts(task_suite_names: list[str]) -> dict[str, int]:
    from libero.libero import benchmark

    benchmark_dict = benchmark.get_benchmark_dict()
    counts = {}
    for suite_name in task_suite_names:
        with redirect_stdout(StringIO()):
            task_suite = benchmark_dict[suite_name]()
        counts[suite_name] = int(task_suite.n_tasks)
    return counts


def create_task_file(
    output_file: Path,
    task_suite_names: list[str],
    task_sample_ratio: float | None = None,
    task_sample_seed: int = 42,
) -> Path:
    if task_sample_ratio is not None and not 0 < float(task_sample_ratio) <= 1:
        raise ValueError("task_sample_ratio must be in (0, 1].")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    task_counts = _suite_task_counts(task_suite_names)
    selected_task_ids: dict[str, list[int]] = {}

    total_tasks = 0
    with output_file.open("w", encoding="utf-8") as f:
        for suite_name in task_suite_names:
            n_tasks = task_counts[suite_name]
            print(f"{suite_name}: {n_tasks} tasks")
            if task_sample_ratio is None:
                task_ids = list(range(n_tasks))
            else:
                sample_count = math.ceil(float(task_sample_ratio) * n_tasks)
                rng = random.Random(f"{task_sample_seed}:{suite_name}")
                task_ids = sorted(rng.sample(range(n_tasks), sample_count))
            selected_task_ids[suite_name] = task_ids
            for task_id in task_ids:
                f.write(f"{suite_name},{task_id}\n")
                total_tasks += 1

    manifest = {
        "task_suite_names": list(task_suite_names),
        "task_sample_ratio": task_sample_ratio,
        "task_sample_seed": task_sample_seed,
        "selected_task_ids": selected_task_ids,
        "total_task_count": total_tasks,
    }
    (output_file.parent / "task_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Task list created: {output_file} ({total_tasks} tasks)")
    return output_file


def _is_blocked_override(raw_override: str) -> bool:
    key = raw_override.split("=", 1)[0].lstrip("+~")
    blocked_exact = {
        "task",
        "ckpt",
        "gpu_id",
        "EVALUATION.task_suite_name",
        "EVALUATION.task_id",
        "EVALUATION.output_dir",
        "EVALUATION.num_trials",
    }
    if key in blocked_exact:
        return True
    return key.startswith("MULTIRUN.") or key.startswith("hydra.")


def collect_worker_overrides() -> list[str]:
    return [
        override
        for override in HydraConfig.get().overrides.task
        if not _is_blocked_override(override)
    ]


def _resolve_worker_task_choice() -> str:
    task_choice = HydraConfig.get().runtime.choices.get("task")
    if task_choice is None or str(task_choice).strip() == "":
        raise ValueError(
            "Hydra task choice is empty. Pass task=..., for example "
            "task=libero_fasterwam_2cam224_1e-4."
        )
    return str(task_choice)


def _task_result_exists(output_dir: Path, suite_name: str, task_id: int, identity=None) -> bool:
    if identity is not None:
        return result_file(output_dir, suite_name, task_id, identity) is not None
    return any((output_dir / suite_name).glob(f"gpu*_task{task_id}_results.json"))


def _worker_current_task(status_dir: Path, worker_id: str) -> tuple[str, int] | None:
    status = read_worker_status(status_dir, worker_id)
    if status is None or status["status"] != "running":
        return None
    suite_name, task_id = status["message"].split(",", 1)
    return suite_name, int(task_id)


def _completed_task_count(output_dir: Path, tasks: list[tuple[str, int]], identity=None) -> int:
    return sum(_task_result_exists(output_dir, suite, task_id, identity) for suite, task_id in tasks)


def copy_task_file_and_manifest(task_file: Path, output_dir: Path) -> Path:
    """Copy an external task list and its optional sampling manifest into results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    source_task_file = task_file.resolve()
    output_task_file = (output_dir / source_task_file.name).resolve()
    if source_task_file != output_task_file:
        shutil.copy2(source_task_file, output_task_file)

    source_manifest = source_task_file.parent / "task_manifest.json"
    output_manifest = output_dir / "task_manifest.json"
    if source_manifest.exists() and source_manifest.resolve() != output_manifest.resolve():
        shutil.copy2(source_manifest, output_manifest)
    return output_task_file


def resolve_libero_plus_classification_path(value: str | Path) -> Path:
    path = Path(os.path.expanduser(os.path.expandvars(str(value)))).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"LIBERO-plus classification file is missing: {path}")
    return path


def run_evaluation(
    *,
    task_file: Path,
    task_choice: str,
    ckpt: str,
    num_gpus: int,
    num_trials: int,
    output_dir: Path,
    extra_overrides: list[str],
    config_name: str,
    identity: EvaluationIdentity | None = None,
    libero_backend: str = "standard",
    libero_plus_classification_path: Path | None = None,
    server_client: bool = False,
    clients_per_gpu: int = 1,
    max_tasks_per_gpu: int = 1,
    server_base_port: int = 8000,
    server_startup_timeout_seconds: int = 900,
) -> None:
    if num_gpus <= 0:
        raise ValueError("MULTIRUN.num_gpus must be positive.")
    if clients_per_gpu <= 0:
        raise ValueError("MULTIRUN.clients_per_gpu must be positive.")
    if type(max_tasks_per_gpu) is not int or max_tasks_per_gpu <= 0:
        raise ValueError("MULTIRUN.max_tasks_per_gpu must be a positive integer.")
    workers_per_gpu = clients_per_gpu if server_client else max_tasks_per_gpu
    if libero_backend == "standard" and identity is None:
        raise ValueError("Ordinary LIBERO evaluation requires a configuration identity")

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    task_lines = [
        line.strip()
        for line in task_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tasks = []
    for task_line in task_lines:
        suite_name, task_id = task_line.split(",", 1)
        tasks.append((suite_name, int(task_id)))
    if not tasks:
        raise ValueError(f"Task file is empty: {task_file}")
    if identity is not None:
        prepare_run(output_dir, tasks, identity)
    task_file = copy_task_file_and_manifest(task_file, output_dir)

    worker_root = output_dir / ".worker_pool"
    pending_file = worker_root / "pending_tasks.txt"
    lock_file = worker_root / "pending_tasks.lock"
    stop_file = worker_root / "stop"
    status_dir = worker_root / "status"
    log_dir = worker_root / "logs"
    failed_file = worker_root / "failed_tasks.txt"
    status_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    pending_lines = [f"{suite},{task_id}" for suite, task_id in tasks
                     if not _task_result_exists(output_dir, suite, task_id, identity)]
    pending_file.write_text("\n".join(pending_lines) + ("\n" if pending_lines else ""), encoding="utf-8")
    failed_file.write_text("", encoding="utf-8")
    stop_file.unlink(missing_ok=True)
    for status_file in status_dir.glob("worker_*.json"):
        status_file.unlink()
    if not pending_lines and libero_backend == "standard":
        summarize_results(str(output_dir), ckpt=ckpt, config=task_choice, expected_tasks=tasks, identity=identity)
        return

    if "CUDA_VISIBLE_DEVICES" in os.environ:
        visible_gpus = [
            gpu.strip()
            for gpu in os.environ["CUDA_VISIBLE_DEVICES"].split(",")
            if gpu.strip()
        ]
        if len(visible_gpus) < num_gpus:
            raise ValueError(
                f"MULTIRUN.num_gpus={num_gpus}, but CUDA_VISIBLE_DEVICES only has "
                f"{len(visible_gpus)} entries."
            )
        gpu_ids = visible_gpus[:num_gpus]
    else:
        gpu_ids = [str(gpu_id) for gpu_id in range(num_gpus)]

    root_dir = str(project_root)
    extra_args_display = shlex.join(extra_overrides) if extra_overrides else ""
    base_env = os.environ.copy()

    print("\nStarting persistent LIBERO worker pool...")
    print(f"task: {task_choice}")
    print(f"checkpoint: {ckpt}")
    print(f"GPUs: {','.join(gpu_ids)}")
    print(f"workers per GPU: {workers_per_gpu}")
    print(f"trials per task: {num_trials}")
    print(f"task list: {task_file}")
    print(f"output: {output_dir}")
    if extra_args_display:
        print(f"forwarded overrides: {extra_args_display}")
    print("recovery: remove a crashed worker and requeue its unfinished task")

    server_pool = None
    if server_client:
        server_pool = ModelServerPool(
            gpu_ids=gpu_ids,
            config_name=config_name,
            task_choice=task_choice,
            ckpt=ckpt,
            num_trials=num_trials,
            output_dir=output_dir,
            extra_overrides=extra_overrides,
            project_root=project_root,
            base_port=server_base_port,
            startup_timeout_seconds=server_startup_timeout_seconds,
            server_python=os.environ.get("SERVER_PYTHON"),
        )
        server_pool.start()

    workers: dict[str, tuple[subprocess.Popen, Path, TextIO]] = {}
    try:
        for gpu_id in gpu_ids:
            for worker_index in range(workers_per_gpu):
                worker_id = (
                    f"{gpu_id}_{worker_index}"
                    if server_client or workers_per_gpu > 1 else gpu_id
                )
                log_file = log_dir / f"worker_{worker_id}.log"
                worker_env = base_env.copy()
                worker_env.update(
                    {
                        "CUDA_VISIBLE_DEVICES": gpu_id,
                        "LIBERO_WORKER_MODE": "1",
                        "LIBERO_WORKER_ID": worker_id,
                        "LIBERO_WORKER_PENDING_FILE": str(pending_file),
                        "LIBERO_WORKER_LOCK_FILE": str(lock_file),
                        "LIBERO_WORKER_STOP_FILE": str(stop_file),
                        "LIBERO_WORKER_STATUS_DIR": str(status_dir),
                        "LIBERO_WORKER_FAILED_FILE": str(failed_file),
                    }
                )
                if server_pool is not None:
                    worker_env.update(server_pool.client_env(gpu_id))
                else:
                    worker_env.pop("LIBERO_MODEL_SERVER_PORT", None)
                    worker_env.pop("LIBERO_MODEL_SERVER_AUTHKEY", None)
                cmd = [
                    os.environ.get("CLIENT_PYTHON", sys.executable) if server_client else sys.executable,
                    "experiments/libero/eval_libero_single.py",
                    "--config-name",
                    config_name,
                    f"task={task_choice}",
                    f"ckpt={ckpt}",
                    f"gpu_id={gpu_id}",
                    f"EVALUATION.num_trials={num_trials}",
                    f"EVALUATION.output_dir={output_dir}",
                    *extra_overrides,
                ]
                log_handle = log_file.open("w", encoding="utf-8")
                try:
                    process = subprocess.Popen(
                        cmd,
                        cwd=root_dir,
                        env=worker_env,
                        stdout=log_handle,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                except BaseException:
                    log_handle.close()
                    raise
                workers[worker_id] = (process, log_file, log_handle)
                print(f"started worker {worker_id}: {log_file}")
    except BaseException:
        for process, _, log_handle in workers.values():
            process.terminate()
            process.wait()
            log_handle.close()
        if server_pool is not None:
            server_pool.close()
        raise

    status_interval = int(os.environ.get("STATUS_INTERVAL", "60"))
    monitor_interval = int(os.environ.get("MONITORING_INTERVAL", "5"))
    last_status_time = 0.0
    terminal_error = None

    try:
        while workers:
            for worker_id, (process, log_file, log_handle) in list(workers.items()):
                returncode = process.poll()
                if returncode is None:
                    continue
                log_handle.close()
                del workers[worker_id]

                if returncode == 0 and stop_file.exists():
                    continue

                current_task = _worker_current_task(status_dir, worker_id)
                if current_task is not None and not _task_result_exists(
                    output_dir, current_task[0], current_task[1], identity
                ):
                    if requeue_task(pending_file, lock_file, current_task):
                        print(f"requeued worker {worker_id} task: {current_task[0]},{current_task[1]}")

                if failed_file.stat().st_size > 0:
                    terminal_error = f"worker {worker_id} reported a task error; log: {log_file}"
                    break
                print(
                    f"worker {worker_id} exited with code {returncode}; "
                    f"this worker is disabled for this run. Log: {log_file}"
                )

            if terminal_error is not None:
                break

            pending = pending_task_count(pending_file, lock_file)
            if pending == 0 and workers:
                statuses = [read_worker_status(status_dir, worker_id) for worker_id in workers]
                if all(status is not None and status["status"] == "idle" for status in statuses):
                    stop_file.write_text("done\n", encoding="utf-8")

            now = time.time()
            if now - last_status_time >= status_interval:
                completed = _completed_task_count(output_dir, tasks, identity)
                print(
                    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                    f"completed={completed}/{len(tasks)} pending={pending} "
                    f"active_workers={len(workers)}"
                )
                last_status_time = now

            if workers:
                time.sleep(monitor_interval)
    finally:
        if terminal_error is not None or not stop_file.exists():
            for process, _, _ in workers.values():
                process.terminate()
        for process, _, log_handle in workers.values():
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if not log_handle.closed:
                log_handle.close()
        if server_pool is not None:
            server_pool.close()

    if terminal_error is not None:
        print(failed_file.read_text(encoding="utf-8"))
        raise RuntimeError(terminal_error)

    pending = pending_task_count(pending_file, lock_file)
    completed = _completed_task_count(output_dir, tasks, identity)
    if pending > 0 or completed < len(tasks):
        raise RuntimeError(
            f"LIBERO evaluation incomplete: completed={completed}, pending={pending}, total={len(tasks)}"
        )

    print("All workers exited; generating summary...")
    if libero_backend == "plus":
        if libero_plus_classification_path is None:
            raise ValueError(
                "EVALUATION.libero_plus_classification_path is required for LIBERO-plus."
            )
        summarize_libero_plus_results(output_dir, libero_plus_classification_path, tasks)
    else:
        summarize_results(str(output_dir), ckpt=ckpt, config=task_choice, expected_tasks=tasks, identity=identity)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero.yaml")
def main(cfg: DictConfig):
    from experiments.libero.libero_backends import resolve_libero_backend

    if cfg.ckpt is None:
        raise ValueError("ckpt must not be None.")
    if cfg.EVALUATION.output_dir is None:
        raise ValueError("EVALUATION.output_dir must not be None.")

    task_choice = _resolve_worker_task_choice()
    manager = cfg.MULTIRUN
    libero_backend = resolve_libero_backend(
        str(cfg.EVALUATION.get("libero_backend", "standard"))
    )
    server_client = bool(manager.get("server_client", False))
    if server_client and libero_backend == "plus":
        from experiments.libero.run_libero_plus_manager import main as plus_main

        return plus_main.__wrapped__(cfg)
    libero_plus_classification_path = None
    if libero_backend == "plus":
        classification_value = cfg.EVALUATION.get("libero_plus_classification_path")
        if classification_value is None:
            raise ValueError(
                "EVALUATION.libero_plus_classification_path is required for LIBERO-plus."
            )
        libero_plus_classification_path = resolve_libero_plus_classification_path(
            classification_value
        )
    output_dir = Path(
        os.path.expanduser(os.path.expandvars(str(cfg.EVALUATION.output_dir)))
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    identity = EvaluationIdentity.from_config(cfg) if libero_backend == "standard" else None
    if identity is not None:
        validate_run_identity(output_dir, identity)

    task_file_cfg = manager.get("task_file")
    task_sample_ratio = manager.get("task_sample_ratio")
    task_sample_seed = int(manager.get("task_sample_seed", 42))
    if task_file_cfg:
        task_file = Path(os.path.expanduser(os.path.expandvars(str(task_file_cfg))))
        if not task_file.exists():
            task_file = create_task_file(
                task_file,
                list(manager.task_suite_names),
                task_sample_ratio=task_sample_ratio,
                task_sample_seed=task_sample_seed,
            )
        else:
            print(f"Using existing task list: {task_file}")
    else:
        task_file = create_task_file(
            output_dir / "tasks.txt",
            list(manager.task_suite_names),
            task_sample_ratio=task_sample_ratio,
            task_sample_seed=task_sample_seed,
        )

    OmegaConf.save(config=cfg, f=str(output_dir / "manager_config.yaml"))
    if bool(manager.get("create_only", False)):
        print("create_only=True; task list generated without starting workers.")
        return

    run_evaluation(
        task_file=task_file,
        task_choice=task_choice,
        ckpt=str(cfg.ckpt),
        num_gpus=int(manager.num_gpus),
        num_trials=int(cfg.EVALUATION.num_trials),
        output_dir=output_dir,
        extra_overrides=collect_worker_overrides(),
        config_name=HydraConfig.get().job.config_name,
        identity=identity,
        libero_backend=libero_backend,
        libero_plus_classification_path=libero_plus_classification_path,
        server_client=server_client,
        clients_per_gpu=int(manager.get("clients_per_gpu", 1)),
        max_tasks_per_gpu=manager.get("max_tasks_per_gpu", 1),
        server_base_port=int(manager.get("server_base_port", 8000)),
        server_startup_timeout_seconds=int(manager.get("server_startup_timeout_seconds", 900)),
    )


if __name__ == "__main__":
    main()
