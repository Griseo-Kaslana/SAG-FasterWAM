"""Progress-based timeout recovery inside the existing RoboTwin worker pools."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import time


def add_progress_options(parser):
    parser.add_argument("--progress-timeout", type=float, default=600,
                        help="Seconds without a new episode record before restarting a worker.")
    parser.add_argument("--worker-startup-timeout", type=float, default=900,
                        help="Seconds allowed for a worker to reach its evaluation loop.")
    parser.add_argument("--max-worker-restarts", type=int, default=3,
                        help="Maximum timeout restarts per worker in one task/setting run.")


def validate_progress_options(args):
    for field, default in (("progress_timeout", 600), ("worker_startup_timeout", 900)):
        value = getattr(args, field, default)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"--{field.replace('_', '-')} must be finite and positive")
    if getattr(args, "max_worker_restarts", 3) < 0:
        raise ValueError("--max-worker-restarts must be non-negative")


def mark_worker_ready():
    """Called after model/simulator setup, immediately before evaluating episodes."""
    path = os.environ.get("SAG_WORKER_READY_PATH")
    if path:
        Path(path).write_text("ready\n", encoding="utf-8")


def read_records(paths):
    records = {}
    for path in paths:
        if not path.is_file():
            continue
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        for position, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # A worker can be stopped during its final append.
                if position == len(lines) - 1 and not line.endswith("\n"):
                    break
                raise
            index = int(record["episode_index"])
            if index in records and records[index] != record:
                raise ValueError(f"Conflicting records for episode {index}: {path}")
            records[index] = record
    return records


def write_records(path, records):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        "".join(json.dumps(records[i], sort_keys=True) + "\n" for i in sorted(records)),
        encoding="utf-8",
    )
    temporary.replace(path)


class ProgressWorker:
    def __init__(self, command, env, shard, log_path, selected, args, timeout_log, label,
                 completion_path=None):
        validate_progress_options(args)
        self.command, self.env = command, dict(env)
        self.shard, self.log_path = shard, log_path
        self.selected = list(selected)
        self.timeout_log, self.label = timeout_log, label
        self.completion_path = completion_path
        self.progress_timeout = getattr(args, "progress_timeout", 600)
        self.startup_timeout = getattr(args, "worker_startup_timeout", 900)
        self.max_restarts = getattr(args, "max_worker_restarts", 3)
        self.ready_path = shard.with_suffix(".ready")
        self.env["SAG_WORKER_READY_PATH"] = str(self.ready_path)
        self.restarts = 0
        self.process = self.log = None
        self.finished = False

    def start(self):
        # The old process has stopped, so it is safe to remove a partial last append.
        records = read_records([self.shard])
        write_records(self.shard, records)
        self.seen = set(records)
        self.ready_path.unlink(missing_ok=True)
        self.ready = False
        self.last_progress = time.monotonic()
        self.log = self.log_path.open("a" if self.restarts else "w", encoding="utf-8")
        try:
            self.process = subprocess.Popen(self.command, env=self.env,
                                            stdout=self.log, stderr=subprocess.STDOUT)
        except BaseException:
            self.log.close()
            raise

    def stop(self):
        try:
            if self.process is not None:
                if self.process.poll() is None:
                    self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        finally:
            if self.log is not None:
                self.log.close()

    def poll(self):
        """Return True once this shard is done, otherwise monitor or restart it."""
        if self.finished:
            return True
        code = self.process.poll()
        now = time.monotonic()
        records = read_records([self.shard])
        added = set(records).difference(self.seen)
        if added:
            self.seen.update(added)
            self.ready = True
            self.last_progress = now
        elif not self.ready and self.ready_path.is_file():
            self.ready = True
            self.last_progress = now
        if code is not None:
            if code != 0:
                raise RuntimeError(f"{self.label} failed. See {self.log_path}")
            self.finished = True
            return True
        timeout = self.progress_timeout if self.ready else self.startup_timeout
        if now - self.last_progress < timeout:
            return False

        phase = "evaluation" if self.ready else "startup"
        self.stop()
        # Re-read after stopping to preserve any record written during termination.
        records = read_records([self.shard])
        pending = [i for i in self.selected if i not in records]
        event = dict(state="timeout_failed", worker=self.label, phase=phase,
                     timeout_seconds=timeout, idle_seconds=now - self.last_progress,
                     next_episode_index=pending[0] if pending else None,
                     completed_episodes=len(records), restarts_used=self.restarts,
                     timestamp=time.time(), log=str(self.log_path))
        with self.timeout_log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")
        if not pending and (self.completion_path is None or self.completion_path.is_file()):
            # Evaluation finished but the process stalled while exiting.
            self.finished = True
            return True
        if self.restarts >= self.max_restarts:
            raise TimeoutError(
                f"{self.label} exceeded {self.max_restarts} timeout restarts. "
                f"Progress is saved. See {self.timeout_log}")
        self.restarts += 1
        resume = f"from episode {pending[0]}" if pending else "to finalize output"
        print(f"{self.label}: no progress for {timeout:g}s during {phase}, "
              f"restarting ({self.restarts}/{self.max_restarts}) {resume}", flush=True)
        self.start()
        return False
