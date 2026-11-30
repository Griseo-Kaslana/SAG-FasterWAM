"""Multi-server/client scheduling with real RPC and lightweight rollout fixtures."""

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import sys
import textwrap
from unittest.mock import Mock

import pytest

from experiments.robotwin import eval_robotwin_frozen_client as evaluator
from experiments.robotwin import frozen_client_pool as pool


def make_run(tmp_path, count=11):
    frozen = dict(task_name="adjust_bottle", task_config="demo_clean", seed_arg=42,
                  instruction_type="unseen", episodes=[
                      dict(episode_index=100 + i, raw_seed=900 + i, instruction="move bottle")
                      for i in range(count)
                  ])
    seeds = tmp_path / "seeds.json"
    seeds.write_text(json.dumps(frozen), encoding="utf-8")
    args = argparse.Namespace(seed_list=seeds, start_index=1, episode_count=count - 2,
                              episodes_output=tmp_path / "episodes.jsonl", env_init_retries=3,
                              eval_args=["--config", "policy.yml", "--overrides", "--seed", "42"])
    return args, frozen


def free_ports(count):
    for _ in range(30):
        probes = [socket.socket()]
        try:
            probes[0].bind(("127.0.0.1", 0))
            base = probes[0].getsockname()[1]
            if base + count > 65536:
                continue
            for i in range(1, count):
                probes.append(socket.socket())
                probes[-1].bind(("127.0.0.1", base + i))
            return base
        except OSError:
            pass
        finally:
            for probe in probes:
                probe.close()
    pytest.fail("No consecutive test ports available")


@pytest.mark.parametrize("failure", [None, "exit", "launch", "server", "interrupt"])
def test_partition_resume_and_failure_cleanup(monkeypatch, tmp_path, failure):
    monkeypatch.setattr("experiments.robotwin.robotwin_rpc.model_metadata",
                        lambda *args: {"fingerprint": "test-model"})
    args, frozen = make_run(tmp_path)
    launches, processes, processed = [], [], []
    fail = failure

    class Process:
        def __init__(self, code):
            self.code = code
            self.stopped = False

        def poll(self):
            return self.code

        def terminate(self):
            self.stopped = True
            self.code = -15

        kill = terminate

        def wait(self, timeout=None):
            return self.code

    def popen(command, env, stdout, stderr):
        launches.append((command, env, stdout))
        if fail == "launch" and len(launches) == 2:
            raise OSError("launch failed")
        def value(flag):
            return command[command.index(flag) + 1]
        shard = Path(value("--episodes-output"))
        rows = pool._read_progress([shard])
        index, count = int(value("--worker-index")), int(value("--worker-count"))
        for row in frozen["episodes"][1:-1][index::count]:
            episode = row["episode_index"]
            if episode not in rows:
                assert episode not in processed
                processed.append(episode)
                rows[episode] = {**row, "state": "evaluated", "success": True}
                if fail == "exit" and len(launches) == 1:
                    break
        pool.write_records(shard, rows)
        process = Process(1 if fail == "exit" and len(launches) == 1 else
                          None if fail in {"launch", "server", "interrupt"} else 0)
        processes.append(process)
        return process

    def health():
        if len(launches) == 1:
            if fail == "server":
                raise RuntimeError("server failed")
            if fail == "interrupt":
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)

    endpoints = [pool.Endpoint("server-a", 8000, "3"), pool.Endpoint("server-b", 8001, "7")] * 2
    monkeypatch.setattr(pool.subprocess, "Popen", popen)
    if fail:
        with pytest.raises((OSError, RuntimeError, SystemExit)):
            with pool.cleanup_on_signals():
                pool.run_clients(args, pool.EvaluationPlan(args, frozen), endpoints, health)
        assert all(process.code is not None for process in processes)
        assert pool._read_progress([args.episodes_output])
        fail = None
        endpoints *= 2  # Resume with a different number of clients.
    pool.run_clients(args, pool.EvaluationPlan(args, frozen), endpoints, health)
    rows = pool._read_progress([args.episodes_output])
    assert list(rows) == list(range(101, 110))
    assert set(processed) == set(rows)
    if failure is None:
        assert len(launches) == 4
        assert [env["CUDA_VISIBLE_DEVICES"] for _, env, _ in launches] == ["3", "7", "3", "7"]
        assert [cmd[cmd.index("--server-port") + 1] for cmd, _, _ in launches] == ["8000", "8001"] * 2
    before = len(launches)
    pool.run_clients(args, pool.EvaluationPlan(args, frozen), endpoints)
    assert len(launches) == before
    assert all(log.closed for _, _, log in launches)


def test_resume_rejects_wrong_seeds_and_recovers_partial_append(tmp_path):
    args, frozen = make_run(tmp_path)
    directory = tmp_path / ".episodes_clients/run_old"
    directory.mkdir(parents=True)
    (directory / "worker_0.jsonl").write_text(
        json.dumps({"episode_index": 101, "raw_seed": 901}) + '\n{"episode_index":', encoding="utf-8")
    plan = pool.EvaluationPlan(args, frozen)
    assert set(plan.records) == {101}
    frozen["episodes"][1]["raw_seed"] += 1
    with pytest.raises(ValueError, match="does not match"):
        pool.EvaluationPlan(args, frozen)


@pytest.mark.parametrize("flag,value", [
    ("--workers", "0"), ("--episode-count", "0"), ("--start-index", "-1"),
    ("--worker-index", "3"), ("--server-port", "0"), ("--env-init-retries", "-1"),
])
def test_client_rejects_invalid_options_before_loading_simulator(monkeypatch, flag, value):
    monkeypatch.setattr(sys, "argv", ["client", "--seed-list", "seeds.json",
                                     "--episode-count", "10", "--episodes-output", "out.jsonl",
                                     flag, value, "--", "--config", "policy.yml"])
    with pytest.raises(SystemExit):
        evaluator._parse_args()


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    script = tmp_path / "script"
    script.mkdir()
    (script / "test_render.py").write_text("def Sapien_TEST(): pass\n")
    config = tmp_path / "policy.yml"
    config.write_text("task_name: adjust_bottle\ntask_config: demo_clean\nseed: 42\ninstruction_type: unseen\n")
    (script / "eval_policy.py").write_text(textwrap.dedent('''\
        import argparse
        import os
        import time
        from pathlib import Path

        def parse_args_and_config():
            parser = argparse.ArgumentParser()
            parser.add_argument('--eval_num_episodes', type=int)
            args, _ = parser.parse_known_args()
            return dict(task_name='adjust_bottle', task_config='demo_clean', seed=42,
                        instruction_type='unseen', policy_name='fake', clear_cache_freq=1,
                        replan_steps=1, skip_get_obs_within_replan=True,
                        eval_num_episodes=args.eval_num_episodes)

        class Environment:
            step_lim = 3
            render_freq = False
            def setup_demo(self, now_ep_num, seed, **kwargs):
                self.episode = now_ep_num
                self.take_action_cnt = 0
                self.eval_success = False
                print('EPISODE', now_ep_num, seed, 'GPU', os.environ.get('CUDA_VISIBLE_DEVICES'), flush=True)
            def set_instruction(self, instruction): pass
            def close_env(self, **kwargs): pass
            def get_obs(self): return {}
            def take_action(self, action, action_type):
                assert int(action[0]) == self.episode
                assert int(action[1]) == self.take_action_cnt
                self.take_action_cnt += 1
                self.eval_success = self.take_action_cnt == self.step_lim
                time.sleep(0.01)

        def eval_function_decorator(policy, operation):
            raise AssertionError('Clients must not load a policy')

        def eval_policy(*args, **kwargs):
            raise AssertionError('Must use the frozen evaluation loop')

        def main(config):
            test_num = 100  # Match the pinned upstream entrypoint.
            model = eval_function_decorator('fake', 'get_model')(config)
            assert model is None
            directory = Path('eval_result/same-time')
            directory.mkdir(parents=True, exist_ok=True)
            runtime_config = {key: value for key, value in config.items() if key != 'seed'}
            eval_policy('adjust_bottle', Environment(), runtime_config, model, 42,
                        test_num=test_num)
            (directory / '_result.txt').write_text('complete')
    '''))
    (script / "eval_policy_client.py").write_text(textwrap.dedent('''\
        import socket
        from experiments.robotwin.robotwin_rpc import send, receive
        class ModelClient:
            def __init__(self, host, port, timeout):
                self.connection = socket.create_connection((host, port), timeout=timeout)
                print('SERVER', host, port, flush=True)
            def call(self, func_name, obs):
                send(self.connection, dict(cmd=func_name, obs=obs))
                result = receive(self.connection)
                if 'error' in result:
                    raise RuntimeError(result['error'])
                return result['res']
            def close(self): self.connection.close()
    '''))
    server = tmp_path / "server.py"
    server.write_text(textwrap.dedent('''\
        import os
        import numpy as np
        from experiments.robotwin.robotwin_model_server import FasterWAMSessionModel, _parse_args
        from experiments.robotwin.robotwin_rpc import ModelServer
        from experiments.robotwin.robotwin_rpc import load_policy_config
        from experiments.robotwin.evaluation_identity import policy_identity
        class Policy:
            replan_steps = 1
            def reset(self): pass
            def _infer_action_chunk(self, obs, instruction):
                return np.array([[self._fasterwam_trace_episode_idx, self._fasterwam_trace_replan_idx]], dtype=np.float32)
        args = _parse_args()
        print('GPU', os.environ.get('CUDA_VISIBLE_DEVICES'), flush=True)
        ModelServer(FasterWAMSessionModel(Policy(), policy_identity=policy_identity(
            load_policy_config(args.eval_args))), args.host, args.port).start()
    '''))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1]))
    monkeypatch.setattr(pool, "SERVER_SCRIPT", server)
    return config


@pytest.mark.parametrize("manual,workers", [(False, 4), (True, 1), (True, 4), (True, 16)])
def test_real_processes_rpc_sharing_and_resume(monkeypatch, tmp_path, runtime, manual, workers):
    args, frozen = make_run(tmp_path)
    args.eval_args = ["--config", str(runtime), "--overrides", "--eval_num_episodes", str(args.episode_count)]
    port = free_ports(2)
    servers = pool.LocalServers(["3", "7"] if not manual else ["3"], port, sys.executable,
                                args.eval_args, tmp_path / "server_logs", 15)
    servers.start()
    children = list(servers.processes)
    try:
        if manual:
            # Exercise the public --workers entrypoint, preserving an external server.
            result = pool.subprocess.run([
                sys.executable, str(pool.CLIENT_SCRIPT), "--seed-list", str(args.seed_list),
                "--start-index", str(args.start_index), "--episode-count", str(args.episode_count),
                "--episodes-output", str(args.episodes_output), "--server-port", str(port),
                "--workers", str(workers), "--", *args.eval_args,
            ], capture_output=True, text=True, timeout=30)
            assert result.returncode == 0, result.stdout + result.stderr
        else:
            endpoints = servers.endpoints * 2
            pool.run_clients(args, pool.EvaluationPlan(args, frozen), endpoints, servers.check_health)
        servers.check_health()
        rows = pool._read_progress([args.episodes_output])
        assert list(rows) == list(range(101, 110))
        assert all(row["success"] and row["action_steps"] == 3 for row in rows.values())
        root = tmp_path / ".episodes_clients"
        count = min(workers, args.episode_count)
        assert len(list(root.glob("run_*/worker_*.log"))) == count
        assert len(list(root.glob("run_*/official_*/_result.txt"))) == count
        pool.run_clients(args, pool.EvaluationPlan(args, frozen), servers.endpoints * 3)
        assert len(list(root.glob("run_*"))) == 1
        if not manual:
            for i in range(4):
                log = next(root.glob(f"run_*/worker_{i}.log")).read_text()
                assert f"SERVER 127.0.0.1 {port + i % 2}" in log
                assert f"GPU {['3', '7'][i % 2]}" in log
    finally:
        servers.close()
    assert all(process.poll() is not None and log.closed for process, log in children)


@pytest.mark.parametrize("interrupt", [False, True])
def test_automatic_entrypoint_owns_servers_and_skips_completed_runs(monkeypatch, tmp_path, runtime, interrupt):
    args, frozen = make_run(tmp_path)
    owned = []
    class TrackedServers(pool.LocalServers):
        def start(self):
            super().start()
            owned.extend(self.processes)
    monkeypatch.setattr(pool, "LocalServers", TrackedServers)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    monkeypatch.setattr(sys, "argv", [
        "launcher", "--num-gpus", "2", "--clients-per-gpu", "2",
        "--server-port", str(free_ports(2)), "--server-python", sys.executable,
        "--seed-list", str(args.seed_list), "--start-index", str(args.start_index),
        "--episode-count", str(args.episode_count), "--episodes-output", str(args.episodes_output),
        "--", "--config", str(runtime), "--overrides", "--eval_num_episodes", str(args.episode_count),
    ])
    if interrupt:
        def stop(*_args):
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        monkeypatch.setattr(pool, "run_clients", stop)
        with pytest.raises(SystemExit):
            pool.main()
    else:
        pool.main()
        assert len(pool._read_progress([args.episodes_output])) == args.episode_count
        pool.main()
    assert len(owned) == 2
    assert all(process.poll() is not None and log.closed for process, log in owned)


@pytest.mark.parametrize("failure", ["launch", "exit", "timeout"])
def test_server_startup_failure_cleans_all_children(monkeypatch, tmp_path, failure):
    processes = []
    class Process:
        def __init__(self, dead): self.code = 1 if dead else None
        def poll(self): return self.code
        def terminate(self): self.code = -15
        kill = terminate
        def wait(self, timeout=None): return self.code
    calls = []
    def launch(command, env, stdout, stderr):
        calls.append(stdout)
        if failure == "launch" and len(calls) == 2:
            raise OSError("failed to launch")
        process = Process(failure == "exit" and len(calls) == 2)
        processes.append(process)
        return process
    monkeypatch.setattr(pool.subprocess, "Popen", launch)
    servers = pool.LocalServers(["3", "7"], free_ports(2), sys.executable, [], tmp_path, 0.01)
    with pytest.raises((OSError, RuntimeError, TimeoutError)):
        servers.start()
    assert all(process.poll() is not None for process in processes)
    assert all(log.closed for log in calls)


def test_occupied_port_prevents_any_model_launch(monkeypatch, tmp_path):
    popen = Mock()
    monkeypatch.setattr(pool.subprocess, "Popen", popen)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        servers = pool.LocalServers(["0"], port, sys.executable, [], tmp_path, 1)
        with pytest.raises(OSError):
            servers.start()
    popen.assert_not_called()
