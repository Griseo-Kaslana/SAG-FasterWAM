"""Launch independent direct workers for a frozen RoboTwin episode list."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.robotwin.worker_progress import (
    ProgressWorker, read_records, validate_progress_options, write_records,
)

DIRECT_SCRIPT = Path(__file__).with_name("eval_robotwin_frozen.py")
def visible_gpu_ids(num_gpus: int) -> list[str]:
    if num_gpus <= 0:
        raise ValueError("--num-gpus must be positive")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = [s.strip() for s in visible.split(",") if s.strip()] if visible is not None else [
        str(i) for i in range(num_gpus)
    ]
    if len(ids) < num_gpus or len(set(ids)) != len(ids):
        raise ValueError("CUDA_VISIBLE_DEVICES must contain enough distinct GPUs")
    return ids[:num_gpus]


def run_pool(args, frozen: dict) -> None:
    """Partition list positions; workers never append to the same result file."""
    gpu_ids = visible_gpu_ids(args.num_gpus)
    validate_progress_options(args)
    if args.max_tasks_per_gpu <= 0:
        raise ValueError("--max-tasks-per-gpu must be positive")
    chunk = frozen["episodes"][args.start_index:args.start_index + args.episode_count]
    indices = [int(entry["episode_index"]) for entry in chunk]
    if len(set(indices)) != len(indices):
        raise ValueError("Frozen episode indices must be unique")
    output = args.episodes_output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    work_dir = output.parent / f".{output.stem}_workers"
    work_dir.mkdir(exist_ok=True)
    # Keep prior shards for resume, including after a different worker count.
    existing = read_records([output, *sorted(work_dir.glob("run_*/worker_*.jsonl"))])
    for entry in chunk:
        index = int(entry["episode_index"])
        if index in existing and int(existing[index]["raw_seed"]) != int(entry["raw_seed"]):
            raise ValueError(f"Episode {index} has a different seed; use a new output directory")
    write_records(output, existing)
    if all(index in existing for index in indices):
        return

    run_dir = work_dir / f"run_{time.time_ns()}"
    run_dir.mkdir()
    slots = [(gpu, i) for i in range(args.max_tasks_per_gpu) for gpu in gpu_ids]
    slots = slots[:len(chunk)]
    processes = []
    shards = []
    script = DIRECT_SCRIPT
    try:
        for slot, (gpu, local_worker) in enumerate(slots):
            selected = indices[slot::len(slots)]
            if all(index in existing for index in selected):
                continue
            worker_id = f"{gpu}_{local_worker}"
            shard = run_dir / f"worker_{worker_id}.jsonl"
            write_records(shard, {i: existing[i] for i in selected if i in existing})
            shards.append(shard)
            command = [
                sys.executable, str(script),
                "--seed-list", str(args.seed_list.resolve()),
                "--start-index", str(args.start_index),
                "--episode-count", str(args.episode_count),
                "--env-init-retries", str(args.env_init_retries),
                "--episodes-output", str(shard),
                "--worker-index", str(slot), "--worker-count", str(len(slots)),
                "--", *args.eval_args,
            ]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            worker = ProgressWorker(command, env, shard, run_dir / f"worker_{worker_id}.log",
                                    selected, args, output.parent / "timeouts.jsonl",
                                    f"Direct worker {worker_id}")
            worker.start()
            processes.append(worker)
            print(f"Started direct worker {worker_id}: {len(selected)} episodes", flush=True)
        while True:
            done = [worker.poll() for worker in processes]
            if all(done):
                break
            time.sleep(0.1)
    finally:
        for worker in processes:
            worker.stop()
        # Merge completed work even on failure; a rerun skips these episodes.
        records = read_records([output, *shards])
        write_records(output, records)
    missing = set(indices) - records.keys()
    if missing:
        raise RuntimeError(f"Direct evaluation incomplete: {len(missing)} episodes missing")
    print(f"Finished {len(indices)} episodes: {output}", flush=True)
