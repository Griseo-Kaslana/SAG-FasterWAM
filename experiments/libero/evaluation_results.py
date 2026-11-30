"""Configuration checks for resuming and summarizing ordinary LIBERO runs."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

from omegaconf import OmegaConf

from experiments.evaluation_identity import find_dataset_stats_path


IDENTITY_FILE = "evaluation_identity.json"
TASKS_FILE = "evaluation_tasks.json"
_RUNTIME_OPTIONS = {"task_suite_name", "task_id", "output_dir", "latency_output_dir", "device"}


@dataclass(frozen=True)
class EvaluationIdentity:
    fingerprint: str
    num_trials: int

    @classmethod
    def from_config(cls, cfg):
        # Keep the full root for interpolation, but never resolve runtime paths.
        raw = OmegaConf.to_container(cfg, resolve=False)
        for key in _RUNTIME_OPTIONS:
            raw["EVALUATION"].pop(key, None)
        scoped = OmegaConf.create(raw)
        payload = {}
        for key in ("ckpt", "seed", "mixed_precision", "model", "data", "EVALUATION"):
            value = scoped.get(key)
            payload[key] = OmegaConf.to_container(value, resolve=True, enum_to_str=True) if OmegaConf.is_config(value) else value
        # Detect checkpoint replacement at the same local path without hashing GBs of weights.
        files = {}
        explicit_stats = payload["EVALUATION"].get("dataset_stats_path")
        stats_path = find_dataset_stats_path(payload["ckpt"], explicit_stats)
        for key, value in (("ckpt", payload["ckpt"]),
                           ("dataset_stats", stats_path or explicit_stats)):
            if value:
                path = Path(os.path.expandvars(str(value))).expanduser().resolve()
                record = {"path": str(path)}
                if path.is_file():
                    stat = path.stat()
                    record.update(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
                    if key == "dataset_stats":
                        record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                files[key] = record
        payload["files"] = files
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return cls(digest, int(cfg.EVALUATION.num_trials))

    def metadata(self):
        return {"name": "libero-evaluation-v1", "value": self.fingerprint, "num_trials": self.num_trials}


def _incompatible(path, reason):
    return ValueError(
        f"Incompatible LIBERO results at {path}: {reason}. "
        "Use a new EVALUATION.output_dir. Existing results are preserved."
    )


def validate_run_identity(output_dir: Path, identity: EvaluationIdentity) -> None:
    path = output_dir / IDENTITY_FILE
    if path.exists():
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise _incompatible(path, "invalid run metadata") from error
        if stored != identity.metadata():
            raise _incompatible(path, "checkpoint, seed, sampling settings or trial count changed")


def result_file(output_dir: Path, suite: str, task_id: int,
                identity: EvaluationIdentity | None) -> Path | None:
    matches = sorted((output_dir / suite).glob(f"gpu*_task{task_id}_results.json"))
    if len(matches) > 1:
        raise _incompatible(output_dir / suite, f"duplicate result files for task {task_id}")
    if not matches:
        return None
    path = matches[0]
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise _incompatible(path, "invalid result file") from error
    if not isinstance(result, dict) or result.get("task_suite") != suite or result.get("task_id") != task_id:
        raise _incompatible(path, "task metadata does not match the filename")
    count, successes = result.get("total_episodes"), result.get("successes")
    if type(count) is not int or count <= 0 or type(successes) is not int or not 0 <= successes <= count:
        raise _incompatible(path, "invalid episode counts")
    if identity is not None and (
        result.get("evaluation_run_fingerprint") != identity.metadata() or count != identity.num_trials
    ):
        raise _incompatible(path, "missing or mismatched evaluation configuration")
    return path


def prepare_run(output_dir: Path, tasks: list[tuple[str, int]], identity: EvaluationIdentity) -> None:
    validate_run_identity(output_dir, identity)
    if len(set(tasks)) != len(tasks):
        raise ValueError("LIBERO task list contains duplicate tasks")
    for suite, task_id in tasks:
        result_file(output_dir, suite, task_id, identity)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, value in ((IDENTITY_FILE, identity.metadata()), (TASKS_FILE, tasks)):
        path = output_dir / filename
        temporary = path.with_name(f".{filename}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)


def summary_inputs(output_dir: Path, tasks=None, identity=None):
    """Read one compatible result per selected task, never scan unrelated files."""
    if tasks is None:
        path = output_dir / TASKS_FILE
        if not path.is_file():
            raise ValueError("No LIBERO task manifest. Pass expected_tasks explicitly to summarize_results.")
        tasks = [tuple(task) for task in json.loads(path.read_text(encoding="utf-8"))]
    if identity is None and (output_dir / IDENTITY_FILE).is_file():
        stored = json.loads((output_dir / IDENTITY_FILE).read_text(encoding="utf-8"))
        identity = EvaluationIdentity(stored["value"], stored["num_trials"])
    if identity is not None:
        validate_run_identity(output_dir, identity)
    if len(set(tasks)) != len(tasks):
        raise ValueError("LIBERO task list contains duplicate tasks")
    records = []
    for suite, task_id in tasks:
        path = result_file(output_dir, suite, task_id, identity)
        if path is None:
            raise ValueError(f"LIBERO evaluation incomplete: missing result for {suite},{task_id}")
        records.append((suite, task_id, json.loads(path.read_text(encoding="utf-8"))))
    return records
