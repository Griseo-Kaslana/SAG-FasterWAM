"""Parallel frozen-seed clients, optionally with one local model server per GPU."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from experiments.robotwin.frozen_direct_pool import visible_gpu_ids, write_records
from experiments.robotwin.worker_progress import (
    ProgressWorker, add_progress_options, read_records as _read_progress, validate_progress_options,
)


CLIENT_SCRIPT = Path(__file__).with_name("eval_robotwin_frozen_client.py")
SERVER_SCRIPT = Path(__file__).with_name("robotwin_model_server.py")


@dataclass(frozen=True)
class Endpoint:
    host: str
    port: int
    gpu: str | None = None


class EvaluationPlan:
    def __init__(self, args, frozen: dict):
        episodes = frozen["episodes"]
        if args.episode_count <= 0 or args.start_index < 0:
            raise ValueError("Episode count must be positive and start index non-negative")
        if args.start_index + args.episode_count > len(episodes):
            raise ValueError("Requested episode range is outside the frozen seed list")
        expected = {int(row["episode_index"]): int(row["raw_seed"]) for row in episodes}
        if len(expected) != len(episodes):
            raise ValueError("Frozen episode indices must be unique")
        self.indices = [int(row["episode_index"]) for row in
                        episodes[args.start_index:args.start_index + args.episode_count]]
        self.output = args.episodes_output.resolve()
        self.work_dir = self.output.parent / f".{self.output.stem}_clients"
        self.records = _read_progress([
            self.output, *sorted(self.work_dir.glob("run_*/worker_*.jsonl")),
        ])
        for index, record in self.records.items():
            if index not in expected or int(record["raw_seed"]) != expected[index]:
                raise ValueError(f"Episode {index} does not match this seed list. Use a new output directory")
        self.output.parent.mkdir(parents=True, exist_ok=True)
        write_records(self.output, self.records)

    @property
    def complete(self) -> bool:
        return all(index in self.records for index in self.indices)


def _stop_processes(processes) -> None:
    for process, _ in processes:
        if process.poll() is None:
            process.terminate()
    for process, log in processes:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        finally:
            log.close()


@contextmanager
def cleanup_on_signals():
    """Let the process owners' finally blocks handle terminal interruptions."""
    def interrupt(signum, _frame):
        raise SystemExit(128 + signum)

    previous = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def run_clients(args, plan: EvaluationPlan, endpoints: list[Endpoint], check_health=None) -> None:
    validate_progress_options(args)
    if not endpoints:
        raise ValueError("At least one client is required")
    if plan.complete:
        return
    endpoints = endpoints[:len(plan.indices)]
    from experiments.robotwin.robotwin_rpc import model_metadata

    metadata = {(endpoint.host, endpoint.port): model_metadata(endpoint.host, endpoint.port)
                for endpoint in dict.fromkeys(endpoints)}
    fingerprints = {value["fingerprint"] for value in metadata.values()}
    expected = getattr(args, "server_model_fingerprint", None)
    if len(fingerprints) != 1 or (expected is not None and fingerprints != {expected}):
        raise ValueError("Model server configuration changed or servers use different models")
    expected = next(iter(fingerprints))
    run_dir = plan.work_dir / f"run_{time.time_ns()}"
    run_dir.mkdir(parents=True)
    processes, shards = [], []
    try:
        for index, endpoint in enumerate(endpoints):
            if check_health is not None:
                check_health()
            selected = plan.indices[index::len(endpoints)]
            if all(episode in plan.records for episode in selected):
                continue
            shard = run_dir / f"worker_{index}.jsonl"
            write_records(shard, {episode: plan.records[episode] for episode in selected
                                  if episode in plan.records})
            shards.append(shard)
            command = [
                sys.executable, str(CLIENT_SCRIPT),
                "--seed-list", str(args.seed_list.resolve()),
                "--start-index", str(args.start_index),
                "--episode-count", str(args.episode_count),
                "--env-init-retries", str(args.env_init_retries),
                "--episodes-output", str(shard),
                "--server-host", endpoint.host, "--server-port", str(endpoint.port),
                "--workers", "1", "--worker-index", str(index),
                "--server-model-fingerprint", expected,
                "--worker-count", str(len(endpoints)), "--", *args.eval_args,
            ]
            env = os.environ.copy()
            if endpoint.gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = endpoint.gpu
            worker = ProgressWorker(command, env, shard, run_dir / f"worker_{index}.log",
                                    selected, args, plan.output.parent / "timeouts.jsonl",
                                    f"Simulator client {index}")
            worker.start()
            processes.append(worker)
            print(f"Started client {index}: {len(selected)} episodes, server {endpoint.host}:{endpoint.port}",
                  flush=True)
        while True:
            if check_health is not None:
                check_health()
            done = [worker.poll() for worker in processes]
            if all(done):
                break
            time.sleep(0.1)
    finally:
        for worker in processes:
            worker.stop()
        # Merge completed work on both normal exit and interruption.
        records = _read_progress([plan.output, *shards])
        write_records(plan.output, records)
    missing = set(plan.indices).difference(records)
    if missing:
        raise RuntimeError(f"Evaluation incomplete: {len(missing)} episodes missing")
    print(f"Finished {len(plan.indices)} episodes: {plan.output}", flush=True)


class LocalServers:
    def __init__(self, gpu_ids, base_port, python, eval_args, output_dir, timeout):
        if not gpu_ids or not 1 <= base_port <= 65536 - len(gpu_ids):
            raise ValueError("Model server ports must be between 1 and 65535")
        if timeout <= 0:
            raise ValueError("Server startup timeout must be positive")
        self.endpoints = [Endpoint("127.0.0.1", base_port + i, gpu)
                          for i, gpu in enumerate(gpu_ids)]
        self.python, self.eval_args = python, eval_args
        self.output_dir, self.timeout = output_dir, timeout
        self.processes = []

    def start(self):
        # Check every port before loading any checkpoints.
        probes = []
        try:
            for endpoint in self.endpoints:
                probe = socket.socket()
                probes.append(probe)
                probe.bind((endpoint.host, endpoint.port))
        finally:
            for probe in probes:
                probe.close()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        try:
            for index, endpoint in enumerate(self.endpoints):
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = endpoint.gpu
                log = (self.output_dir / f"server_{index}.log").open("w", encoding="utf-8")
                try:
                    process = subprocess.Popen([
                        self.python, str(SERVER_SCRIPT), "--host", endpoint.host,
                        "--port", str(endpoint.port), "--", *self.eval_args,
                    ], env=env, stdout=log, stderr=subprocess.STDOUT)
                except BaseException:
                    log.close()
                    raise
                self.processes.append((process, log))
            pending = list(self.endpoints)
            deadline = time.monotonic() + self.timeout
            while pending:
                self.check_health()
                for endpoint in list(pending):
                    try:
                        with socket.create_connection((endpoint.host, endpoint.port), timeout=0.2):
                            pending.remove(endpoint)
                    except OSError:
                        pass
                if pending and time.monotonic() >= deadline:
                    raise TimeoutError(f"Model server startup timed out. See {self.output_dir}")
                if pending:
                    time.sleep(0.1)
            self.check_health()
        except BaseException:
            self.close()
            raise

    def check_health(self):
        for process, log in self.processes:
            if process.poll() is not None:
                raise RuntimeError(f"Model server exited. See {log.name}")

    def close(self):
        _stop_processes(self.processes)
        self.processes.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-list", type=Path, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--episode-count", type=int, default=100)
    parser.add_argument("--env-init-retries", type=int, default=3)
    parser.add_argument("--episodes-output", type=Path, required=True)
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--clients-per-gpu", type=int, default=2)
    parser.add_argument("--server-port", type=int, default=8000)
    parser.add_argument("--server-python", default=os.environ.get("SERVER_PYTHON", sys.executable))
    parser.add_argument("--server-startup-timeout", type=float, default=900)
    add_progress_options(parser)
    parser.add_argument("eval_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        validate_progress_options(args)
    except ValueError as error:
        parser.error(str(error))
    if args.eval_args[:1] == ["--"]:
        args.eval_args = args.eval_args[1:]
    if not args.eval_args or args.clients_per_gpu <= 0 or args.env_init_retries < 0:
        parser.error("Policy arguments and a positive client count are required, with non-negative retries")
    gpu_ids = visible_gpu_ids(args.num_gpus)
    from experiments.robotwin.robotwin_rpc import load_policy_config
    from experiments.robotwin.frozen_protocol import validate_seed_list

    frozen = json.loads(args.seed_list.resolve().read_text(encoding="utf-8"))
    validate_seed_list(frozen, load_policy_config(args.eval_args))
    from experiments.robotwin.evaluation_identity import policy_identity, prepare_episode_run

    prepare_episode_run(args, frozen, policy_identity(load_policy_config(args.eval_args)))
    plan = EvaluationPlan(args, frozen)
    if plan.complete:
        print(f"All selected episodes are already complete: {plan.output}", flush=True)
        return
    servers = LocalServers(gpu_ids, args.server_port, args.server_python, args.eval_args,
                           plan.output.parent / "server_logs", args.server_startup_timeout)
    with cleanup_on_signals():
        try:
            servers.start()
            endpoints = [endpoint for _ in range(args.clients_per_gpu) for endpoint in servers.endpoints]
            run_clients(args, plan, endpoints, servers.check_health)
        finally:
            servers.close()


if __name__ == "__main__":
    main()
