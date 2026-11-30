"""Recovery from silent stalls without changing episode identity or statistics."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time

import pytest

from experiments.robotwin import frozen_client_pool as clients
from experiments.robotwin import frozen_direct_pool as direct
from experiments.robotwin import run_robotwin_benchmark as benchmark
from experiments.robotwin import worker_progress as progress


def settings(**values):
    return argparse.Namespace(**dict(progress_timeout=0.25, worker_startup_timeout=5,
                                     max_worker_restarts=1, **values))


@pytest.fixture
def stalled_worker(tmp_path, monkeypatch):
    path = tmp_path / "worker.py"
    path.write_text(textwrap.dedent('''\
        import argparse, json, os, time
        from pathlib import Path
        from experiments.robotwin.worker_progress import mark_worker_ready, read_records

        parser = argparse.ArgumentParser()
        parser.add_argument('--seed-list', type=Path)
        parser.add_argument('--episodes-output', type=Path)
        parser.add_argument('--worker-index', type=int)
        parser.add_argument('--worker-count', type=int)
        args, _ = parser.parse_known_args()
        shard = args.episodes_output
        once = shard.with_suffix('.once')
        first = not once.exists()
        once.touch()
        # Loading takes longer than the evaluation progress limit.
        time.sleep(0.4)
        mark_worker_ready()
        rows = read_records([shard])
        if args.worker_index == 0 and os.getenv('SAG_TEST_ALWAYS_HANG'):
            time.sleep(60)
        for entry in json.loads(args.seed_list.read_text())['episodes'][args.worker_index::args.worker_count]:
            if entry['episode_index'] in rows:
                continue
            time.sleep(0.12)
            with shard.open('a') as stream:
                stream.write(json.dumps(dict(entry, state='evaluated', success=True)) + '\\n')
            if first and args.worker_index == 0:
                # Simulate a stop in the middle of an append.
                with shard.open('a') as stream:
                    stream.write('{"episode_index":')
                time.sleep(60)
    '''))
    monkeypatch.setattr(direct, "DIRECT_SCRIPT", path)
    monkeypatch.setattr(clients, "CLIENT_SCRIPT", path)
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1]))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    return path


@pytest.mark.parametrize("mode", ["direct", "client"])
@pytest.mark.parametrize("exhaust", [False, True])
def test_stall_restarts_only_affected_worker(tmp_path, monkeypatch, stalled_worker, mode, exhaust):
    monkeypatch.setattr("experiments.robotwin.robotwin_rpc.model_metadata",
                        lambda *args: {"fingerprint": "test-model"})
    frozen = dict(episodes=[dict(episode_index=i, raw_seed=500 + i) for i in range(8)])
    seed_path = tmp_path / "seeds.json"
    seed_path.write_text(json.dumps(frozen))
    args = settings(seed_list=seed_path, start_index=0, episode_count=8,
                    episodes_output=tmp_path / "alpha/demo_clean/episodes.jsonl", env_init_retries=3,
                    num_gpus=1, max_tasks_per_gpu=2, eval_args=["--config", "unused.yml"])
    if exhaust:
        monkeypatch.setenv("SAG_TEST_ALWAYS_HANG", "1")
    launched = []
    real_popen = subprocess.Popen
    def launch(command, **kwargs):
        process = real_popen(command, **kwargs)
        launched.append((process, kwargs['stdout'], command))
        return process
    monkeypatch.setattr(progress.subprocess, "Popen", launch)
    def run():
        if mode == "direct":
            direct.run_pool(args, frozen)
        else:
            clients.run_clients(args, clients.EvaluationPlan(args, frozen),
                                [clients.Endpoint("unused", 8000)] * 2)
    if exhaust:
        with pytest.raises(TimeoutError, match="exceeded 1 timeout restarts"):
            run()
    else:
        run()
    assert len(launched) == 3
    assert [cmd[cmd.index('--worker-index') + 1] for _, _, cmd in launched] == ['0', '1', '0']
    assert all(proc.poll() is not None and log.closed for proc, log, _ in launched)
    rows = progress.read_records([args.episodes_output])
    assert set(rows) == (set(range(1, 8, 2)) if exhaust else set(range(8)))
    assert all(row['state'] == 'evaluated' and row['raw_seed'] == 500 + i for i, row in rows.items())
    benchmark.write_summary(tmp_path, [("alpha", "demo_clean")], 8)
    result = json.loads((tmp_path / 'summary.json').read_text())['results'][0]
    assert result['evaluated'] == len(rows) and result['success_rate'] == 1.0
    timeouts = [json.loads(line) for line in (args.episodes_output.parent / 'timeouts.jsonl').read_text().splitlines()]
    assert len(timeouts) == (2 if exhaust else 1)
    assert all(row['state'] == 'timeout_failed' and row['phase'] == 'evaluation' for row in timeouts)
    assert all(row['next_episode_index'] == (0 if exhaust else 2) for row in timeouts)
    if not exhaust:
        run()
        assert len(launched) == 3  # Completed work is not repeated after a restart.


class Process:
    def __init__(self): self.code = None
    def poll(self): return self.code
    def terminate(self): self.code = -15
    kill = terminate
    def wait(self, timeout=None): return self.code


def test_startup_and_record_progress(tmp_path, monkeypatch):
    monkeypatch.setattr(progress.subprocess, "Popen", lambda *a, **kw: Process())
    worker = progress.ProgressWorker([], {}, tmp_path / 'rows.jsonl', tmp_path / 'worker.log',
                                     [0, 1], settings(), tmp_path / 'timeouts.jsonl', 'worker')
    try:
        worker.start()
        worker.last_progress = time.monotonic() - 1
        assert not worker.poll() and worker.restarts == 0  # Startup has a separate limit.
        worker.ready_path.write_text('ready')
        assert not worker.poll() and worker.ready
        worker.last_progress = time.monotonic() - 1
        progress.write_records(worker.shard, {0: dict(episode_index=0, raw_seed=123)})
        assert not worker.poll() and worker.restarts == 0  # A new row resets the timer.
        # Touching the file or producing log output is not episode progress.
        worker.shard.touch()
        worker.log.write('still alive\n')
        worker.log.flush()
        worker.last_progress = time.monotonic() - 1
        assert not worker.poll() and worker.restarts == 1
        assert set(progress.read_records([worker.shard])) == {0}
        # The ready marker from the old process must not bypass startup monitoring.
        assert not worker.ready_path.exists()
        worker.last_progress = time.monotonic() - 6
        with pytest.raises(TimeoutError):
            worker.poll()
        events = [json.loads(line) for line in worker.timeout_log.read_text().splitlines()]
        assert [event['phase'] for event in events] == ['evaluation', 'startup']
    finally:
        worker.stop()


def test_no_restart_after_last_record(tmp_path, monkeypatch):
    monkeypatch.setattr(progress.subprocess, "Popen", lambda *a, **kw: Process())
    worker = progress.ProgressWorker([], {}, tmp_path / 'rows.jsonl', tmp_path / 'worker.log',
                                     [0], settings(), tmp_path / 'timeouts.jsonl', 'worker')
    try:
        worker.start()
        progress.write_records(worker.shard, {0: dict(episode_index=0, raw_seed=123)})
        assert not worker.poll()
        worker.last_progress = time.monotonic() - 1
        assert worker.poll() and worker.restarts == 0
    finally:
        worker.stop()


@pytest.mark.parametrize('field,value', [('progress_timeout', 0), ('progress_timeout', float('nan')),
                                       ('worker_startup_timeout', float('inf')), ('max_worker_restarts', -1)])
def test_invalid_timeouts(field, value):
    args = settings()
    setattr(args, field, value)
    with pytest.raises(ValueError):
        progress.validate_progress_options(args)


def test_seed_scan_recovers_before_final_json(tmp_path, monkeypatch):
    script = tmp_path / 'freeze.py'
    script.write_text(textwrap.dedent('''\
        import argparse, json, sys, time
        from pathlib import Path
        from experiments.robotwin.worker_progress import mark_worker_ready, read_records, write_records
        from experiments.robotwin.robotwin_rpc import load_policy_config
        parser = argparse.ArgumentParser()
        parser.add_argument('--output', type=Path)
        parser.add_argument('--target-count', type=int)
        parser.add_argument('rest', nargs=argparse.REMAINDER)
        args = parser.parse_args()
        config = load_policy_config(args.rest[1:])
        mark_worker_ready()
        shard = args.output.with_suffix('.jsonl')
        records = read_records([shard])
        for i in range(args.target_count):
            records.setdefault(i, dict(episode_index=i, raw_seed=4300000+i, instruction='move'))
        write_records(shard, records)
        once = args.output.with_suffix('.once')
        if not once.exists():
            once.touch()
            time.sleep(60)
        args.output.write_text(json.dumps(dict(
            task_name=config['task_name'], task_config=config['task_config'],
            seed_arg=config['seed'], instruction_type=config['instruction_type'],
            episodes=list(records.values()))))
    '''))
    monkeypatch.setattr(benchmark, 'FREEZE_SCRIPT', script)
    monkeypatch.setenv('PYTHONPATH', str(Path(__file__).resolve().parents[1]))
    config_path = tmp_path / 'policy.yml'
    config_path.write_text('seed: 42\ninstruction_type: unseen\n')
    args = settings(episode_count=2, seed_dir=tmp_path / 'seeds',
                    eval_args=['--config', str(config_path), '--overrides'])
    path, frozen, _ = benchmark.prepare_seeds(args, 'alpha', 'demo_clean',
                                            dict(seed=42, instruction_type='unseen'))
    assert path.exists() and [r['raw_seed'] for r in frozen['episodes']] == [4300000, 4300001]
    events = [json.loads(line) for line in path.with_suffix('.timeouts.jsonl').read_text().splitlines()]
    assert len(events) == 1 and events[0]['next_episode_index'] is None
