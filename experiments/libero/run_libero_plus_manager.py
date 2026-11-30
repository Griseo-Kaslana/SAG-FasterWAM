"""Restart-safe manager for the isolated LIBERO-plus evaluator."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TextIO

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from experiments.libero.libero_backends import resolve_libero_backend
from experiments.libero.libero_rpc import ModelServerPool
from experiments.libero.libero_plus_seeding import EvaluationIdentity, derive_run_fingerprint
from experiments.libero.run_libero_manager import (
    _resolve_worker_task_choice,
    collect_worker_overrides,
    copy_task_file_and_manifest,
    create_task_file,
    resolve_libero_plus_classification_path,
)
from experiments.libero.summarize_libero_plus_results import summarize_libero_plus_results
from experiments.libero.worker_pool import (
    read_worker_status,
    requeue_task,
    task_queue_lock,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class WorkerProcess:
    process: subprocess.Popen
    log_file: Path
    log_handle: TextIO
    launched_at: float


def expected_task_result_metadata(
    identity: EvaluationIdentity,
    suite_name: str,
    task_id: int,
) -> dict:
    return identity.expected_task_result_metadata(suite_name, task_id)


def task_result_exists(
    output_dir: Path,
    suite_name: str,
    task_id: int,
    identity: EvaluationIdentity,
) -> bool:
    """Only trust results from the same seeded Plus evaluation protocol."""
    expected = expected_task_result_metadata(identity, suite_name, task_id)
    for result_file in (output_dir / suite_name).glob(f"gpu*_task{task_id}_results.json"):
        try:
            payload = json.loads(result_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and all(payload.get(key) == value for key, value in expected.items()):
            return True
    return False


def validate_existing_results(
    output_dir: Path,
    tasks: list[tuple[str, int]],
    identity: EvaluationIdentity,
) -> None:
    """Reject mixed output directories before launching any Plus workers."""
    expected_tasks = set(tasks)
    matching_counts: dict[tuple[str, int], int] = {}
    for result_file in sorted(output_dir.glob("*/gpu*_task*_results.json")):
        try:
            payload = json.loads(result_file.read_text(encoding="utf-8"))
            task = (str(payload["task_suite"]), int(payload["task_id"]))
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(
                "LIBERO-plus output directory contains an invalid result file: "
                f"{result_file}. Start a fresh EVALUATION.output_dir; existing results are preserved."
            ) from exc
        if task not in expected_tasks:
            raise ValueError(
                "LIBERO-plus output directory contains a result outside the current task manifest: "
                f"{result_file}. Start a fresh EVALUATION.output_dir; existing results are preserved."
            )
        expected = expected_task_result_metadata(identity, *task)
        if not all(payload.get(key) == value for key, value in expected.items()):
            raise ValueError(
                "LIBERO-plus output directory contains an incompatible result file: "
                f"{result_file}. Start a fresh EVALUATION.output_dir; existing results are preserved."
            )
        matching_counts[task] = matching_counts.get(task, 0) + 1
        if matching_counts[task] > 1:
            raise ValueError(
                "LIBERO-plus output directory contains duplicate compatible results for "
                f"{task[0]},{task[1]}; resolve the duplicate files before resuming."
            )


def build_pending_task_lines(
    output_dir: Path,
    tasks: list[tuple[str, int]],
    identity: EvaluationIdentity,
) -> list[str]:
    """Return only incomplete tasks, making a relaunch a task-level resume."""
    return [
        f"{suite_name},{task_id}"
        for suite_name, task_id in tasks
        if not task_result_exists(output_dir, suite_name, task_id, identity)
    ]


def discard_completed_pending_tasks(
    output_dir: Path,
    pending_file: Path,
    lock_file: Path,
    identity: EvaluationIdentity,
) -> int:
    """Remove queue entries whose atomic result file already exists."""
    with task_queue_lock(lock_file):
        remaining = []
        for line in pending_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            suite_name, task_id = line.strip().split(",", 1)
            if not task_result_exists(output_dir, suite_name, int(task_id), identity):
                remaining.append(f"{suite_name},{int(task_id)}")
        pending_file.write_text(
            "\n".join(remaining) + ("\n" if remaining else ""),
            encoding="utf-8",
        )
        return len(remaining)


def register_task_failure(
    failure_counts: dict[tuple[str, int], int],
    task: tuple[str, int],
    *,
    max_task_retries: int,
) -> bool:
    """Record one failed execution and report whether another attempt is allowed."""
    failure_counts[task] = failure_counts.get(task, 0) + 1
    return failure_counts[task] <= max_task_retries


def load_retry_ledger(ledger_path: Path, identity: EvaluationIdentity) -> dict[tuple[str, int], int]:
    """Load retries only when they belong to the exact active Plus evaluation."""
    try:
        payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if (
        not isinstance(payload, dict)
        or payload.get("version") != 1
        or payload.get("run_fingerprint") != identity.run_fingerprint
    ):
        return {}
    counts: dict[tuple[str, int], int] = {}
    for task_text, record in payload.get("tasks", {}).items():
        try:
            suite_name, task_id = str(task_text).split(",", 1)
            failures = int(record["failures"])
        except (KeyError, TypeError, ValueError):
            continue
        if failures >= 0:
            counts[(suite_name, int(task_id))] = failures
    return counts


def save_retry_ledger(
    ledger_path: Path,
    identity: EvaluationIdentity,
    failure_counts: dict[tuple[str, int], int],
    *,
    task: tuple[str, int],
    reason: str,
) -> None:
    """Persist finite task retry accounting and the last recoverable failure."""
    previous_records: dict = {}
    try:
        previous = json.loads(ledger_path.read_text(encoding="utf-8"))
        if (
            isinstance(previous, dict)
            and previous.get("version") == 1
            and previous.get("run_fingerprint") == identity.run_fingerprint
        ):
            previous_records = dict(previous.get("tasks", {}))
    except (OSError, json.JSONDecodeError):
        pass
    task_records = {}
    for (suite_name, task_id), failures in failure_counts.items():
        task_text = f"{suite_name},{task_id}"
        record = dict(previous_records.get(task_text, {}))
        record["failures"] = int(failures)
        if (suite_name, task_id) == task:
            record["last_failure"] = {
                "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "reason": reason,
            }
        task_records[task_text] = record
    payload = {
        "version": 1,
        "run_fingerprint": identity.run_fingerprint,
        "tasks": task_records,
    }
    temp_path = ledger_path.with_name(f".{ledger_path.name}.{os.getpid()}.tmp")
    temp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp_path.replace(ledger_path)


def worker_status_timestamp_is_stale(
    status: dict,
    now: float,
    timeout_seconds: int,
) -> bool:
    try:
        updated_at = datetime.strptime(str(status["updated_at"]), "%Y-%m-%d %H:%M:%S")
    except (KeyError, TypeError, ValueError):
        return True
    return now - updated_at.timestamp() > timeout_seconds


def worker_liveness_failure(
    status: dict | None,
    *,
    now: float,
    launched_at: float,
    startup_timeout_seconds: int,
    heartbeat_timeout_seconds: int,
    pending_tasks: bool = False,
) -> str | None:
    """Describe an unresponsive worker without confusing startup with a rollout."""
    if status is None:
        if now - launched_at > startup_timeout_seconds:
            return f"startup timeout after {startup_timeout_seconds}s"
        return None
    if status.get("status") == "running":
        message = str(status.get("message", ""))
        if ": episode=" in message:
            if worker_status_timestamp_is_stale(status, now, heartbeat_timeout_seconds):
                return f"heartbeat timeout after {heartbeat_timeout_seconds}s"
        elif worker_status_timestamp_is_stale(status, now, startup_timeout_seconds):
            return f"task setup timeout after {startup_timeout_seconds}s"
    if (
        pending_tasks
        and status.get("status") == "idle"
        and worker_status_timestamp_is_stale(status, now, heartbeat_timeout_seconds)
    ):
        return f"idle timeout with pending tasks after {heartbeat_timeout_seconds}s"
    return None


def read_worker_status_safely(status_dir: Path, worker_id: str) -> dict | None:
    try:
        return read_worker_status(status_dir, worker_id)
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _next_worker_attempt(log_dir: Path, gpu_id: str) -> int:
    attempts = []
    for path in log_dir.glob(f"worker_{gpu_id}_attempt*.log"):
        try:
            attempts.append(int(path.stem.rsplit("attempt", 1)[1]))
        except (IndexError, ValueError):
            continue
    return max(attempts, default=-1) + 1


def terminate_worker(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def task_from_worker_status(status: dict | None) -> tuple[str, int] | None:
    if status is None or status.get("status") not in {"running", "failed"}:
        return None
    task_text = str(status.get("message", "")).split(":", 1)[0]
    try:
        suite_name, task_id = task_text.split(",", 1)
        return suite_name, int(task_id)
    except (TypeError, ValueError):
        return None


def _parse_tasks(task_file: Path) -> list[tuple[str, int]]:
    tasks = []
    for line in task_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        suite_name, task_id = line.strip().split(",", 1)
        tasks.append((suite_name, int(task_id)))
    if not tasks:
        raise ValueError(f"Task file is empty: {task_file}")
    return tasks


def _visible_gpu_ids(num_gpus: int) -> list[str]:
    if num_gpus <= 0:
        raise ValueError("MULTIRUN.num_gpus must be positive.")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return [str(gpu_id) for gpu_id in range(num_gpus)]
    gpu_ids = [gpu_id.strip() for gpu_id in visible.split(",") if gpu_id.strip()]
    if len(gpu_ids) < num_gpus:
        raise ValueError(
            f"MULTIRUN.num_gpus={num_gpus}, but CUDA_VISIBLE_DEVICES only has {len(gpu_ids)} entries."
        )
    return gpu_ids[:num_gpus]


def _completed_task_count(
    output_dir: Path,
    tasks: list[tuple[str, int]],
    identity: EvaluationIdentity,
) -> int:
    return sum(task_result_exists(output_dir, suite_name, task_id, identity) for suite_name, task_id in tasks)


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
    classification_path: Path,
    max_task_retries: int,
    max_worker_restarts: int,
    heartbeat_timeout_seconds: int,
    identity: EvaluationIdentity,
    startup_timeout_seconds: int = 900,
    heartbeat_interval_seconds: float | None = None,
    server_client: bool = False,
    clients_per_gpu: int = 1,
    max_tasks_per_gpu: int = 1,
    server_base_port: int = 8000,
    server_startup_timeout_seconds: int = 900,
) -> None:
    if clients_per_gpu <= 0:
        raise ValueError("MULTIRUN.clients_per_gpu must be positive.")
    if type(max_tasks_per_gpu) is not int or max_tasks_per_gpu <= 0:
        raise ValueError("MULTIRUN.max_tasks_per_gpu must be a positive integer.")
    workers_per_gpu = clients_per_gpu if server_client else max_tasks_per_gpu
    if max_task_retries < 0 or max_worker_restarts < 0:
        raise ValueError("Retry limits must be non-negative.")
    if heartbeat_timeout_seconds <= 0:
        raise ValueError("heartbeat_timeout_seconds must be positive.")
    if startup_timeout_seconds <= 0:
        raise ValueError("startup_timeout_seconds must be positive.")
    if heartbeat_interval_seconds is None:
        heartbeat_interval_seconds = min(30.0, heartbeat_timeout_seconds / 3.0)
    if heartbeat_interval_seconds <= 0:
        raise ValueError("heartbeat_interval_seconds must be positive.")
    if heartbeat_interval_seconds >= heartbeat_timeout_seconds:
        raise ValueError("heartbeat_interval_seconds must be smaller than heartbeat_timeout_seconds.")

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    task_file = copy_task_file_and_manifest(task_file, output_dir)
    tasks = _parse_tasks(task_file)
    validate_existing_results(output_dir, tasks, identity)

    worker_root = output_dir / ".worker_pool"
    pending_file = worker_root / "pending_tasks.txt"
    lock_file = worker_root / "pending_tasks.lock"
    stop_file = worker_root / "stop"
    status_dir = worker_root / "status"
    log_dir = worker_root / "logs"
    failed_file = worker_root / "failed_tasks.txt"
    retry_ledger_path = worker_root / "retry_ledger.json"
    unresolved_file = worker_root / "unresolved_tasks.json"
    status_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    pending_lines = build_pending_task_lines(output_dir, tasks, identity)
    pending_file.write_text("\n".join(pending_lines) + ("\n" if pending_lines else ""), encoding="utf-8")
    failed_file.touch(exist_ok=True)
    unresolved_file.unlink(missing_ok=True)
    stop_file.unlink(missing_ok=True)
    for status_file in status_dir.glob("worker_*.json"):
        status_file.unlink()

    if not pending_lines:
        summarize_libero_plus_results(output_dir, classification_path, tasks)
        return

    gpu_ids = _visible_gpu_ids(num_gpus)
    worker_to_gpu = {
        (f"{gpu_id}_{worker_index}" if server_client or workers_per_gpu > 1 else gpu_id): gpu_id
        for gpu_id in gpu_ids
        for worker_index in range(workers_per_gpu)
    }
    worker_ids = list(worker_to_gpu)
    server_pool = None
    if server_client:
        server_pool = ModelServerPool(
            gpu_ids=gpu_ids, config_name=config_name, task_choice=task_choice,
            ckpt=ckpt, num_trials=num_trials, output_dir=output_dir,
            extra_overrides=extra_overrides, project_root=PROJECT_ROOT,
            base_port=server_base_port,
            startup_timeout_seconds=server_startup_timeout_seconds,
            server_python=os.environ.get("SERVER_PYTHON"),
        )
    base_env = os.environ.copy()
    workers: dict[str, WorkerProcess] = {}
    worker_attempts = {
        worker_id: _next_worker_attempt(log_dir, worker_id)
        for worker_id in worker_ids
    }
    unattributed_failures = {worker_id: 0 for worker_id in worker_ids}
    task_failures = load_retry_ledger(retry_ledger_path, identity)
    exhausted_tasks: dict[tuple[str, int], str] = {}

    def launch_worker(worker_id: str) -> None:
        status_file = status_dir / f"worker_{worker_id}.json"
        status_file.unlink(missing_ok=True)
        attempt = worker_attempts[worker_id]
        worker_attempts[worker_id] += 1
        log_file = log_dir / f"worker_{worker_id}_attempt{attempt}.log"
        worker_env = base_env.copy()
        worker_env.update(
            {
                "CUDA_VISIBLE_DEVICES": worker_to_gpu[worker_id],
                "LIBERO_WORKER_MODE": "1",
                "LIBERO_WORKER_ID": worker_id,
                "LIBERO_WORKER_PENDING_FILE": str(pending_file),
                "LIBERO_WORKER_LOCK_FILE": str(lock_file),
                "LIBERO_WORKER_STOP_FILE": str(stop_file),
                "LIBERO_WORKER_STATUS_DIR": str(status_dir),
                "LIBERO_WORKER_FAILED_FILE": str(failed_file),
                "LIBERO_PLUS_HEARTBEAT_INTERVAL_SECONDS": str(heartbeat_interval_seconds),
            }
        )
        if server_pool is not None:
            worker_env.update(server_pool.client_env(worker_to_gpu[worker_id]))
        else:
            worker_env.pop("LIBERO_MODEL_SERVER_PORT", None)
            worker_env.pop("LIBERO_MODEL_SERVER_AUTHKEY", None)
        cmd = [
            os.environ.get("CLIENT_PYTHON", sys.executable) if server_client else sys.executable,
            "experiments/libero/eval_libero_plus_single.py",
            "--config-name",
            config_name,
            f"task={task_choice}",
            f"ckpt={ckpt}",
            f"gpu_id={worker_to_gpu[worker_id]}",
            f"EVALUATION.num_trials={num_trials}",
            f"EVALUATION.output_dir={output_dir}",
            *extra_overrides,
        ]
        log_handle = log_file.open("w", encoding="utf-8")
        try:
            process = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                env=worker_env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
        except Exception:
            log_handle.close()
            raise
        workers[worker_id] = WorkerProcess(
            process=process,
            log_file=log_file,
            log_handle=log_handle,
            launched_at=time.time(),
        )
        print(f"started LIBERO-plus worker {worker_id}: {log_file}")

    print("\nStarting restart-safe LIBERO-plus worker pool...")
    print(f"task: {task_choice}")
    print(f"checkpoint: {ckpt}")
    print(f"GPUs: {','.join(gpu_ids)}")
    print(f"workers per GPU: {workers_per_gpu}")
    print(f"trials per task: {num_trials}")
    print(f"pending={len(pending_lines)} completed={len(tasks) - len(pending_lines)}")
    print(f"recovery: retry each unfinished task up to {max_task_retries} times")
    print(f"recovery: startup timeout={startup_timeout_seconds}s")
    print(f"recovery: heartbeat interval={heartbeat_interval_seconds}s")
    print(f"recovery: heartbeat timeout={heartbeat_timeout_seconds}s")
    status_interval = int(os.environ.get("STATUS_INTERVAL", "60"))
    monitor_interval = int(os.environ.get("MONITORING_INTERVAL", "5"))
    last_status_time = 0.0
    terminal_error: str | None = None
    pending = len(pending_lines)

    def close_worker(worker_id: str, *, terminate: bool) -> WorkerProcess:
        worker = workers.pop(worker_id)
        if terminate:
            terminate_worker(worker.process)
        if not worker.log_handle.closed:
            worker.log_handle.close()
        return worker

    def recover_failed_task(
        worker_id: str,
        task: tuple[str, int],
        reason: str,
        log_file: Path,
    ) -> None:
        can_retry = register_task_failure(
            task_failures,
            task,
            max_task_retries=max_task_retries,
        )
        save_retry_ledger(
            retry_ledger_path,
            identity,
            task_failures,
            task=task,
            reason=reason,
        )
        unattributed_failures[worker_id] = 0
        if can_retry:
            requeue_task(pending_file, lock_file, task)
            print(
                f"retrying {task[0]},{task[1]} after {reason} on worker {worker_id}: "
                f"attempt={task_failures[task] + 1}"
            )
        else:
            exhausted_tasks[task] = reason
            print(
                f"deferring exhausted task {task[0]},{task[1]} after "
                f"{task_failures[task]} failed attempts; continuing remaining tasks; "
                f"last log: {log_file}"
            )
        launch_worker(worker_id)

    def recover_unattributed_worker(worker_id: str, reason: str, log_file: Path) -> None:
        nonlocal terminal_error
        unattributed_failures[worker_id] += 1
        if unattributed_failures[worker_id] > max_worker_restarts:
            if workers:
                print(
                    f"disabling LIBERO-plus worker {worker_id} after "
                    f"{unattributed_failures[worker_id]} consecutive unattributed failures "
                    f"({reason}); remaining_workers={len(workers)}; log: {log_file}"
                )
            else:
                terminal_error = (
                    f"all LIBERO-plus workers are unavailable; worker {worker_id} failed without a "
                    f"recoverable task {unattributed_failures[worker_id]} consecutive times "
                    f"({reason}); log: {log_file}"
                )
            return
        print(
            f"restarting LIBERO-plus worker {worker_id} after {reason}: "
            f"consecutive_unattributed_failure={unattributed_failures[worker_id]}; log: {log_file}"
        )
        launch_worker(worker_id)

    try:
        if server_pool is not None:
            server_pool.start()
        for worker_id in worker_ids:
            launch_worker(worker_id)
        while workers:
            if server_pool is not None:
                server_pool.check_health()
            for worker_id, worker in list(workers.items()):
                returncode = worker.process.poll()
                if returncode is None:
                    status = read_worker_status_safely(status_dir, worker_id)
                    reason = worker_liveness_failure(
                        status,
                        now=time.time(),
                        launched_at=worker.launched_at,
                        startup_timeout_seconds=startup_timeout_seconds,
                        heartbeat_timeout_seconds=heartbeat_timeout_seconds,
                        pending_tasks=pending > 0,
                    )
                    if reason is None:
                        continue
                    task = task_from_worker_status(status)
                    close_worker(worker_id, terminate=True)
                    if task is None:
                        recover_unattributed_worker(worker_id, reason, worker.log_file)
                        if terminal_error is not None:
                            break
                        continue
                    if task_result_exists(output_dir, *task, identity):
                        unattributed_failures[worker_id] = 0
                        print(
                            f"restarting LIBERO-plus worker {worker_id} after a completed task "
                            f"{reason}: {worker.log_file}"
                        )
                        launch_worker(worker_id)
                        continue
                    recover_failed_task(worker_id, task, reason, worker.log_file)
                    continue

                status = read_worker_status_safely(status_dir, worker_id)
                close_worker(worker_id, terminate=False)
                if returncode == 0 and stop_file.exists():
                    continue

                task = task_from_worker_status(status)
                if task is not None and not task_result_exists(output_dir, *task, identity):
                    reason = f"worker exited with code {returncode}"
                    recover_failed_task(worker_id, task, reason, worker.log_file)
                    continue
                if task is not None:
                    unattributed_failures[worker_id] = 0
                    print(
                        f"restarting LIBERO-plus worker {worker_id} after it exited "
                        f"with completed task {task[0]},{task[1]}: {worker.log_file}"
                    )
                    launch_worker(worker_id)
                    continue
                recover_unattributed_worker(
                    worker_id,
                    f"exit code {returncode}",
                    worker.log_file,
                )
                if terminal_error is not None:
                    break

            if terminal_error is not None:
                break

            pending = discard_completed_pending_tasks(output_dir, pending_file, lock_file, identity)
            if pending == 0 and workers:
                statuses = [read_worker_status_safely(status_dir, worker_id) for worker_id in workers]
                if all(status is not None and status.get("status") == "idle" for status in statuses):
                    stop_file.write_text("done\n", encoding="utf-8")

            now = time.time()
            if now - last_status_time >= status_interval:
                print(
                    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                    f"completed={_completed_task_count(output_dir, tasks, identity)}/{len(tasks)} "
                    f"pending={pending} active_workers={len(workers)}"
                )
                last_status_time = now
            if workers:
                time.sleep(monitor_interval)
    finally:
        if terminal_error is not None or not stop_file.exists():
            for worker in workers.values():
                worker.process.terminate()
        for worker in workers.values():
            try:
                worker.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                worker.process.kill()
                worker.process.wait()
            if not worker.log_handle.closed:
                worker.log_handle.close()
        if server_pool is not None:
            server_pool.close()

    if terminal_error is not None:
        raise RuntimeError(terminal_error)
    pending = discard_completed_pending_tasks(output_dir, pending_file, lock_file, identity)
    incomplete_tasks = [
        task
        for task in tasks
        if not task_result_exists(output_dir, *task, identity)
    ]
    if pending > 0 or incomplete_tasks:
        unresolved_payload = {
            "version": 1,
            "run_fingerprint": identity.run_fingerprint,
            "tasks": [
                {
                    "task_suite": suite_name,
                    "task_id": task_id,
                    "reason": exhausted_tasks.get((suite_name, task_id), "incomplete"),
                }
                for suite_name, task_id in incomplete_tasks
            ],
        }
        temp_unresolved_file = unresolved_file.with_name(
            f".{unresolved_file.name}.{os.getpid()}.tmp"
        )
        temp_unresolved_file.write_text(
            json.dumps(unresolved_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temp_unresolved_file.replace(unresolved_file)
        details = ", ".join(
            f"{suite_name},{task_id} ({exhausted_tasks.get((suite_name, task_id), 'incomplete')})"
            for suite_name, task_id in incomplete_tasks[:10]
        )
        suffix = "" if len(incomplete_tasks) <= 10 else f", ... +{len(incomplete_tasks) - 10} more"
        raise RuntimeError(
            f"LIBERO-plus evaluation finished recoverable work with "
            f"{len(incomplete_tasks)} unresolved task(s): {details}{suffix}"
        )
    summarize_libero_plus_results(output_dir, classification_path, tasks)


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero_plus.yaml")
def main(cfg: DictConfig) -> None:
    if cfg.ckpt is None:
        raise ValueError("ckpt must not be None.")
    if cfg.EVALUATION.output_dir is None:
        raise ValueError("EVALUATION.output_dir must not be None.")
    if resolve_libero_backend(str(cfg.EVALUATION.get("libero_backend"))) != "plus":
        raise ValueError("run_libero_plus_manager.py only supports EVALUATION.libero_backend=plus.")

    output_dir = Path(os.path.expanduser(os.path.expandvars(str(cfg.EVALUATION.output_dir)))).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    task_choice = _resolve_worker_task_choice()
    manager = cfg.MULTIRUN
    if bool(manager.get("server_client", False)) and bool(cfg.EVALUATION.get("latency_profile", False)):
        raise ValueError("Server-client LIBERO-Plus does not support latency_profile.")
    task_file_cfg = manager.get("task_file")
    if task_file_cfg:
        task_file = Path(os.path.expanduser(os.path.expandvars(str(task_file_cfg))))
        if not task_file.exists():
            task_file = create_task_file(
                task_file,
                list(manager.task_suite_names),
                task_sample_ratio=manager.get("task_sample_ratio"),
                task_sample_seed=int(manager.get("task_sample_seed", 42)),
            )
    else:
        task_file = create_task_file(
            output_dir / "tasks.txt",
            list(manager.task_suite_names),
            task_sample_ratio=manager.get("task_sample_ratio"),
            task_sample_seed=int(manager.get("task_sample_seed", 42)),
        )
    OmegaConf.save(config=cfg, f=str(output_dir / "manager_config.yaml"))
    if bool(manager.get("create_only", False)):
        print("create_only=True; task list generated without starting workers.")
        return

    classification_path = resolve_libero_plus_classification_path(
        cfg.EVALUATION.libero_plus_classification_path
    )
    identity = EvaluationIdentity(
        base_seed=None if cfg.get("seed") is None else int(cfg.seed),
        num_trials=int(cfg.EVALUATION.num_trials),
        run_fingerprint=derive_run_fingerprint(cfg),
    )
    run_evaluation(
        task_file=task_file,
        task_choice=task_choice,
        ckpt=str(cfg.ckpt),
        num_gpus=int(manager.num_gpus),
        num_trials=int(cfg.EVALUATION.num_trials),
        output_dir=output_dir,
        extra_overrides=collect_worker_overrides(),
        config_name=HydraConfig.get().job.config_name,
        classification_path=classification_path,
        max_task_retries=int(manager.get("max_task_retries", 2)),
        max_worker_restarts=int(manager.get("max_worker_restarts", 2)),
        heartbeat_timeout_seconds=int(manager.get("heartbeat_timeout_seconds", 900)),
        identity=identity,
        startup_timeout_seconds=int(manager.get("startup_timeout_seconds", 900)),
        heartbeat_interval_seconds=int(manager.get("heartbeat_interval_seconds", 30)),
        server_client=bool(manager.get("server_client", False)),
        clients_per_gpu=int(manager.get("clients_per_gpu", 1)),
        max_tasks_per_gpu=manager.get("max_tasks_per_gpu", 1),
        server_base_port=int(manager.get("server_base_port", 8000)),
        server_startup_timeout_seconds=int(manager.get("server_startup_timeout_seconds", 900)),
    )


if __name__ == "__main__":
    main()
