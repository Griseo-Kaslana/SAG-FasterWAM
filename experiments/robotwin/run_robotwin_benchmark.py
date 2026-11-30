#!/usr/bin/env python3
"""Evaluate all RoboTwin tasks with shared frozen seeds in any evaluation mode."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
FREEZE_SCRIPT = Path(__file__).with_name("freeze_robotwin_seeds.py")

# Avoid shadowing the installed fasterwam package with experiments/robotwin/fasterwam.
if __name__ == "__main__":
    sys.path = [p for p in sys.path if p and Path(p).resolve() != Path(__file__).parent]
    sys.path.insert(0, str(ROOT))

from experiments.robotwin import frozen_client_pool as clients
from experiments.robotwin import frozen_direct_pool as direct
from experiments.robotwin.frozen_protocol import validate_seed_list
from experiments.robotwin.robotwin_rpc import load_policy_config, model_metadata
from experiments.robotwin.evaluation_identity import policy_identity, validate_manifest
from experiments.robotwin.worker_progress import ProgressWorker, add_progress_options, validate_progress_options


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("direct", "server-client", "client"), required=True)
    parser.add_argument("--robotwin-root", type=Path, default=os.environ.get(
        "ROBOTWIN_ROOT", ROOT / "third_party/RoboTwin"))
    parser.add_argument("--tasks", nargs="+", default=["all"])
    parser.add_argument("--settings", nargs="+", choices=("demo_clean", "demo_randomized"),
                        default=["demo_clean", "demo_randomized"])
    parser.add_argument("--episode-count", type=int, default=100)
    parser.add_argument("--seed-dir", type=Path, default=ROOT / "outputs/robotwin/seeds")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--max-tasks-per-gpu", type=int, default=1)
    parser.add_argument("--clients-per-gpu", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=8000)
    parser.add_argument("--server-python", default=os.environ.get("SERVER_PYTHON", sys.executable))
    parser.add_argument("--server-startup-timeout", type=float, default=900)
    parser.add_argument("--env-init-retries", type=int, default=3)
    add_progress_options(parser)
    parser.add_argument("eval_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        validate_progress_options(args)
    except ValueError as error:
        parser.error(str(error))
    if args.eval_args[:1] == ["--"]:
        args.eval_args = args.eval_args[1:]
    for field in ("episode_count", "num_gpus", "max_tasks_per_gpu", "clients_per_gpu", "workers"):
        if getattr(args, field) <= 0:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    if not 1 <= args.server_port <= 65535 or args.env_init_retries < 0:
        parser.error("Invalid server port or environment retry count")
    if args.server_startup_timeout <= 0:
        parser.error("Server startup timeout must be positive")
    if not args.eval_args:
        parser.error("Policy arguments are required after --")
    for flag in ("--task_name", "--task_config", "--eval_num_episodes"):
        if flag in args.eval_args:
            parser.error(f"Use --tasks, --settings and --episode-count instead of {flag}")
    for field in ("robotwin_root", "seed_dir", "output_dir"):
        setattr(args, field, getattr(args, field).resolve())
    if "--config" in args.eval_args:
        index = args.eval_args.index("--config") + 1
        if index < len(args.eval_args):
            args.eval_args[index] = str(Path(args.eval_args[index]).resolve())
    if "--overrides" not in args.eval_args:
        args.eval_args.append("--overrides")
    return args


def select_tasks(robotwin_root: Path, requested: list[str]) -> list[str]:
    import yaml

    task_file = robotwin_root / "task_config/_eval_step_limit.yml"
    tasks = yaml.safe_load(task_file.read_text(encoding="utf-8"))
    if not isinstance(tasks, dict) or not tasks:
        raise ValueError(f"Invalid RoboTwin task list: {task_file}")
    if requested == ["all"]:
        requested = list(tasks)
    unknown = set(requested).difference(tasks)
    if unknown:
        raise ValueError(f"Unknown RoboTwin tasks: {sorted(unknown)}")
    if any(not isinstance(t, str) or Path(t).name != t or t in {".", ".."} for t in requested):
        raise ValueError("Task names must be plain directory names")
    return list(dict.fromkeys(requested))


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_seeds(args, task, setting, config):
    path = (args.seed_dir / f"seed_{config['seed']}" / config["instruction_type"] /
            task / setting / f"episodes_{args.episode_count}.json")
    policy_args = [*args.eval_args, "--task_name", task, "--task_config", setting,
                   "--eval_num_episodes", str(args.episode_count)]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        log_path = path.with_suffix(".log")
        print(f"Preparing seeds: {task} / {setting}. See {log_path}", flush=True)
        worker = ProgressWorker([
            sys.executable, str(FREEZE_SCRIPT), "--output", str(path),
            "--target-count", str(args.episode_count), "--", *policy_args,
        ], os.environ, path.with_suffix(".jsonl"), log_path, range(args.episode_count),
            args, path.with_suffix(".timeouts.jsonl"), f"Seed preparation {task}/{setting}",
            completion_path=path)
        try:
            worker.start()
            while not worker.poll():
                time.sleep(0.1)
        finally:
            worker.stop()
    frozen = json.loads(path.read_text(encoding="utf-8"))
    validate_seed_list(frozen, {**config, "task_name": task, "task_config": setting})
    episodes = frozen["episodes"]
    if len(episodes) != args.episode_count or [r["episode_index"] for r in episodes] != list(range(len(episodes))):
        raise ValueError(f"Incomplete or invalid frozen seed list: {path}")
    return path, frozen, policy_args


def write_summary(output, jobs, episode_count):
    rows = []
    for task, setting in jobs:
        records = clients._read_progress([output / task / setting / "episodes.jsonl"])
        evaluated = sum(r.get("state") == "evaluated" for r in records.values())
        failures = sum(r.get("state") == "env_failed" for r in records.values())
        successes = sum(r.get("state") == "evaluated" and bool(r.get("success")) for r in records.values())
        # Simulator failures are diagnostic records, not valid evaluation episodes.
        complete = evaluated == episode_count
        rows.append(dict(task=task, setting=setting, requested=episode_count,
                         completed=len(records), evaluated=evaluated, env_failed=failures,
                         successes=successes,
                         successes_over_total=f"{successes}/{evaluated}",
                         success_rate=successes / evaluated if evaluated else None,
                         complete=complete))
    fields = list(rows[0])
    temporary = output / "summary.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output / "summary.csv")
    by_setting = {}
    for setting in dict.fromkeys(setting for _, setting in jobs):
        selected = [r for r in rows if r["setting"] == setting]
        valid_tasks = [r for r in selected if r["evaluated"]]
        successes = sum(r["successes"] for r in selected)
        evaluated = sum(r["evaluated"] for r in selected)
        by_setting[setting] = dict(
            tasks=len(selected), completed_tasks=sum(r["complete"] for r in selected),
            evaluated_tasks=len(valid_tasks), successes=successes, evaluated=evaluated,
            successes_over_total=f"{successes}/{evaluated}",
            # Preserve the benchmark's task average when valid episode counts differ.
            success_rate=sum(r["success_rate"] for r in valid_tasks) / len(valid_tasks)
            if valid_tasks else None,
            pooled_success_rate=successes / evaluated if evaluated else None)
    write_json(output / "summary.json", dict(results=rows, settings=by_setting,
                                             complete=all(r["complete"] for r in rows)))


def run(args):
    tasks = select_tasks(args.robotwin_root, args.tasks)
    settings = list(dict.fromkeys(args.settings))
    jobs = [(task, setting) for task in tasks for setting in settings]
    config = load_policy_config(args.eval_args)
    if config.get("instruction_type") not in {"seen", "unseen"} or not isinstance(config.get("seed"), int):
        raise ValueError("Set --seed to an integer and --instruction_type to seen or unseen")
    if args.mode != "client":
        for key in ("ckpt_setting", "dataset_stats_path"):
            if not config.get(key):
                raise ValueError(f"Missing --{key}")
            # Resolve before entering the simulator directory.
            config[key] = str(Path(config[key]).resolve())
            args.eval_args += [f"--{key}", config[key]]
    manifest = args.output_dir / "run_config.json"
    metadata = model_metadata(args.server_host, args.server_port) if args.mode == "client" else None
    identity = dict(version=2, mode=args.mode, episode_count=args.episode_count, policy=config,
                    model=metadata if metadata is not None else policy_identity(config))
    validate_manifest(manifest, identity,
                      existing_results=any(args.output_dir.rglob("episodes.jsonl")))
    print(f"Evaluating {len(tasks)} tasks x {len(settings)} settings x {args.episode_count} episodes", flush=True)

    # All children use the simulator's working directory and the same repo imports.
    gpu_ids = direct.visible_gpu_ids(args.num_gpus) if args.mode != "client" else []
    previous_cwd = Path.cwd()
    previous_pythonpath = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), str(ROOT), previous_pythonpath]))
    servers = None
    try:
        os.chdir(args.robotwin_root)
        with clients.cleanup_on_signals():
            try:
                # Finish expert seed checks before loading local model servers.
                prepared = {job: prepare_seeds(args, *job, config) for job in jobs}
                for task, setting in jobs:
                    seed_path, frozen, policy_args = prepared[task, setting]
                    job = argparse.Namespace(
                        seed_list=seed_path, start_index=0, episode_count=args.episode_count,
                        episodes_output=args.output_dir / task / setting / "episodes.jsonl",
                        env_init_retries=args.env_init_retries, eval_args=policy_args,
                        num_gpus=args.num_gpus, max_tasks_per_gpu=args.max_tasks_per_gpu,
                        progress_timeout=args.progress_timeout,
                        worker_startup_timeout=args.worker_startup_timeout,
                        max_worker_restarts=args.max_worker_restarts,
                        server_model_fingerprint=metadata["fingerprint"] if metadata else None,
                    )
                    print(f"Evaluating {task} / {setting}", flush=True)
                    if args.mode == "direct":
                        direct.run_pool(job, frozen)
                    else:
                        plan = clients.EvaluationPlan(job, frozen)
                        if not plan.complete:
                            if args.mode == "server-client":
                                if servers is None:
                                    servers = clients.LocalServers(
                                        gpu_ids, args.server_port, args.server_python, args.eval_args,
                                        args.output_dir / "server_logs", args.server_startup_timeout)
                                    servers.start()
                                clients.run_clients(job, plan, servers.endpoints * args.clients_per_gpu,
                                                    servers.check_health)
                            else:
                                clients.run_clients(job, plan, [clients.Endpoint(
                                    args.server_host, args.server_port)] * args.workers)
                    write_summary(args.output_dir, jobs, args.episode_count)
            finally:
                if servers is not None:
                    servers.close()
                write_summary(args.output_dir, jobs, args.episode_count)
    finally:
        os.chdir(previous_cwd)
        if previous_pythonpath is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = previous_pythonpath


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
