"""Frozen Direct workers keep disjoint episodes and resumable merged results."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from experiments.robotwin import frozen_direct_pool as pool
from experiments.robotwin import eval_robotwin_frozen as evaluator


@pytest.mark.parametrize("failure", [None, "exit", "launch"])
def test_frozen_parallel_evaluation_and_resume(monkeypatch, tmp_path, failure):
    frozen = {"episodes": [{"episode_index": 100 + i, "raw_seed": 900 + i} for i in range(11)]}
    seed_path = tmp_path / "seeds.json"
    seed_path.write_text(json.dumps(frozen))
    output = tmp_path / "episodes.jsonl"
    args = argparse.Namespace(seed_list=seed_path, start_index=1, episode_count=9, num_gpus=2,
                              max_tasks_per_gpu=2, episodes_output=output, env_init_retries=3,
                              eval_args=["--config", "policy.yml", "--overrides", "--seed", "42"])
    launches, processed, processes = [], [], []
    fail = failure

    class Process:
        def __init__(self, returncode):
            self.returncode = returncode
            self.terminated = False

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True
            self.returncode = -15

        def wait(self, timeout=None):
            return self.returncode

        kill = terminate

    def popen(command, env, stdout, stderr):
        launches.append((command, env, stdout))
        if fail == "launch" and len(launches) == 2:
            raise OSError("launch failed")
        def value(flag):
            return command[command.index(flag) + 1]
        shard = Path(value("--episodes-output"))
        before = pool.read_records([shard])
        slot, count = int(value("--worker-index")), int(value("--worker-count"))
        entries = frozen["episodes"][1:10][slot::count]
        for entry in entries:
            index = entry["episode_index"]
            if index not in before:
                assert index not in processed
                processed.append(index)
                before[index] = {**entry, "state": "evaluated", "success": True}
                if fail == "exit" and len(launches) == 1:
                    break  # Preserve partial progress from a failed process.
        pool.write_records(shard, before)
        process = Process(1 if fail == "exit" and len(launches) == 1 else None if fail == "launch" else 0)
        processes.append(process)
        return process

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    monkeypatch.setattr(pool.subprocess, "Popen", popen)
    if fail:
        with pytest.raises((RuntimeError, OSError), match="failed"):
            pool.run_pool(args, frozen)
        if fail == "launch":
            assert all(process.terminated for process in processes)
        assert pool.read_records([output])
        fail = None
        args.max_tasks_per_gpu = 3  # Resume with a different partition.
    pool.run_pool(args, frozen)
    records = pool.read_records([output])
    assert list(records) == list(range(101, 110))
    assert set(processed) == set(records)
    if failure is None:
        assert len(launches) == 4
        assert [env["CUDA_VISIBLE_DEVICES"] for _, env, _ in launches] == ["3", "7", "3", "7"]
    count_before = len(launches)
    pool.run_pool(args, frozen)
    assert len(launches) == count_before
    assert all(handle.closed for _, _, handle in launches)


@pytest.mark.parametrize("flag", ["--num-gpus", "--max-tasks-per-gpu", "--episode-count"])
def test_invalid_counts_rejected_before_loading_simulator(monkeypatch, flag):
    command = ["eval.py", "--seed-list", "seeds.json", "--episodes-output", "out.jsonl",
               "--episode-count", "100", flag, "0", "--", "--config", "policy.yml"]
    monkeypatch.setattr("sys.argv", command)
    with pytest.raises(SystemExit):
        evaluator._parse_args()


def test_gpu_selection_checks_visible_devices(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    assert pool.visible_gpu_ids(2) == ["3", "7"]
    with pytest.raises(ValueError, match="enough distinct"):
        pool.visible_gpu_ids(3)


def test_real_child_processes_with_fake_simulator(tmp_path):
    """Exercise the real CLI, slicing, rollout wrapper and merge without a GPU."""
    script_dir = tmp_path / "script"
    script_dir.mkdir()
    (script_dir / "test_render.py").write_text("def Sapien_TEST(): pass\n")
    (script_dir / "eval_policy.py").write_text(textwrap.dedent('''\
        from pathlib import Path
        import argparse
        import os

        def parse_args_and_config():
            parser = argparse.ArgumentParser()
            parser.add_argument('--eval_num_episodes', type=int)
            args, _ = parser.parse_known_args()
            return dict(task_name='adjust_bottle', task_config='demo_clean', seed=42,
                        instruction_type='unseen', policy_name='fake', clear_cache_freq=1,
                        skip_get_obs_within_replan=True, eval_num_episodes=args.eval_num_episodes)

        class Environment:
            step_lim = 1
            render_freq = False
            def setup_demo(self, now_ep_num, seed, **kwargs):
                self.take_action_cnt = 0
                self.eval_success = False
                print('EPISODE', now_ep_num, seed, 'GPU', os.environ['CUDA_VISIBLE_DEVICES'])
            def set_instruction(self, instruction): pass
            def close_env(self, **kwargs): pass
            def get_obs(self): return {}

        def eval_function_decorator(policy, operation):
            if operation == 'reset_model':
                return lambda model: None
            def step(env, model, observation):
                env.take_action_cnt += 1
                env.eval_success = True
            return step

        def eval_policy(*args, **kwargs):
            raise AssertionError('The frozen rollout must replace the upstream loop')

        def main(config):
            test_num = 100  # Match the pinned upstream entrypoint.
            directory = Path('eval_result/same-time')
            directory.mkdir(parents=True, exist_ok=True)
            runtime_config = {key: value for key, value in config.items() if key != 'seed'}
            eval_policy('adjust_bottle', Environment(), runtime_config, object(), 42,
                        test_num=test_num)
            (directory / '_result.txt').write_text('complete')
    '''))
    frozen = dict(task_name="adjust_bottle", task_config="demo_clean", seed_arg=42,
                  instruction_type="unseen", episodes=[
                      dict(episode_index=i, raw_seed=300 + i, instruction="move bottle")
                      for i in range(9)
                  ])
    seed_file = tmp_path / "seeds.json"
    seed_file.write_text(json.dumps(frozen))
    output = tmp_path / "episodes.jsonl"
    repo = Path(__file__).resolve().parents[1]
    (tmp_path / "unused.yml").write_text("seed: 42\nreplan_steps: 24\n")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo)
    env["CUDA_VISIBLE_DEVICES"] = "3,7"
    command = [sys.executable, str(repo / "experiments/robotwin/eval_robotwin_frozen.py"),
               "--num-gpus", "2", "--max-tasks-per-gpu", "2",
               "--seed-list", str(seed_file), "--episode-count", "9",
               "--episodes-output", str(output), "--", "--config", "unused.yml",
               "--overrides", "--eval_num_episodes", "9"]
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert list(pool.read_records([output])) == list(range(9))
    assert all(row["success"] for row in pool.read_records([output]).values())
    root = tmp_path / ".episodes_workers"
    assert len(list(root.glob("run_*/worker_*.log"))) == 4
    assert len(list(root.glob("run_*/official_*/_result.txt"))) == 4
    again = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert again.returncode == 0, again.stdout + again.stderr
    assert len(list(root.glob("run_*"))) == 1
