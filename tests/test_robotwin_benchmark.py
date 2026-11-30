"""Full-task scheduling, shared seed preparation, resume and real worker/RPC paths."""

import csv
import json
import os
from pathlib import Path
import socket
import sys
import textwrap

import pytest

from experiments.robotwin import run_robotwin_benchmark as benchmark


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    robotwin = tmp_path / "rt"
    script = robotwin / "script"
    script.mkdir(parents=True)
    (robotwin / "task_config").mkdir()
    (robotwin / "task_config/_eval_step_limit.yml").write_text("alpha: 10\nbeta: 10\n")
    config = tmp_path / "policy.yml"
    config.write_text("seed: 42\ninstruction_type: unseen\npolicy_name: fake\n"
                      "clear_cache_freq: 1\nrender_freq: 0\nreplan_steps: 1\n")
    (script / "test_render.py").write_text("def Sapien_TEST(): pass\n")
    (script / "eval_policy.py").write_text(textwrap.dedent('''\
        import sys
        from pathlib import Path
        import numpy as np
        from experiments.robotwin.robotwin_rpc import load_policy_config

        class UnStableError(Exception): pass
        def parse_args_and_config(): return load_policy_config(sys.argv[1:])
        def generate_episode_descriptions(task, infos, count):
            return [dict(unseen=[task], seen=[task]) for _ in infos]

        class Environment:
            step_lim = 2
            render_freq = False
            def setup_demo(self, now_ep_num, seed, **config):
                self.episode = now_ep_num
                self.task = config['task_name']
                self.take_action_cnt = 0
                self.eval_success = False
                self.plan_success = True
            def play_once(self): return {'info': {}}
            def check_success(self): return True
            def set_instruction(self, instruction): assert instruction == self.task
            def close_env(self, **kwargs): pass
            def get_obs(self): return {'task': self.task}
            def take_action(self, action, action_type):
                assert int(action[0]) == self.episode
                assert int(action[1]) == self.take_action_cnt
                self.take_action_cnt += 1
                self.eval_success = self.take_action_cnt == self.step_lim

        def eval_function_decorator(policy, operation):
            if operation == 'get_model': return lambda config: object()
            if operation == 'reset_model': return lambda model: None
            def step(env, model, observation):
                env.take_action([env.episode, env.take_action_cnt], 'qpos')
            return step
        def eval_policy(*args, **kwargs): raise AssertionError('Use frozen loop')
        def main(config):
            test_num = 100  # Match the pinned upstream entrypoint.
            model = eval_function_decorator('fake', 'get_model')(config)
            output = Path('eval_result/test')
            output.mkdir(parents=True, exist_ok=True)
            runtime = {key: value for key, value in config.items() if key != 'seed'}
            _, successes = eval_policy(config['task_name'], Environment(), runtime, model,
                        100000 * (1 + config['seed']), test_num=test_num,
                        instruction_type=config['instruction_type'])
            (output / '_result.txt').write_text(str(successes / test_num))
    '''))
    (script / "eval_policy_client.py").write_text(textwrap.dedent('''\
        import socket
        from experiments.robotwin.robotwin_rpc import send, receive
        class ModelClient:
            def __init__(self, host, port, timeout):
                self.connection = socket.create_connection((host, port), timeout=timeout)
            def call(self, func_name, obs):
                send(self.connection, dict(cmd=func_name, obs=obs))
                response = receive(self.connection)
                if 'error' in response: raise RuntimeError(response['error'])
                return response['res']
            def close(self): self.connection.close()
    '''))
    server = tmp_path / "server.py"
    server.write_text(textwrap.dedent('''\
        import numpy as np
        from experiments.robotwin.robotwin_model_server import FasterWAMSessionModel, _parse_args
        from experiments.robotwin.robotwin_rpc import ModelServer
        from experiments.robotwin.robotwin_rpc import load_policy_config
        from experiments.robotwin.evaluation_identity import policy_identity
        class Policy:
            replan_steps = 1
            def reset(self): pass
            def _infer_action_chunk(self, obs, instruction):
                assert obs['task'] == instruction
                return np.array([[self._fasterwam_trace_episode_idx, self._fasterwam_trace_replan_idx]])
        args = _parse_args()
        ModelServer(FasterWAMSessionModel(Policy(), policy_identity=policy_identity(
            load_policy_config(args.eval_args))), args.host, args.port).start()
    '''))
    monkeypatch.setattr(benchmark.clients, "SERVER_SCRIPT", server)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    monkeypatch.setenv("PYTHONPATH", str(benchmark.ROOT))
    return robotwin, config


def options(tmp_path, runtime, mode, *extra):
    robotwin, config = runtime
    return benchmark.parse_args([
        "--mode", mode, "--robotwin-root", str(robotwin), "--seed-dir", str(tmp_path / "seeds"),
        "--output-dir", str(tmp_path / mode), "--episode-count", "3",
        "--num-gpus", "1", "--max-tasks-per-gpu", "2", "--workers", "2",
        *extra, "--", "--config", str(config), "--overrides",
        "--ckpt_setting", str(tmp_path / "fake.pt"), "--dataset_stats_path", str(tmp_path / "stats.json"),
        "--action_infer_mode", "sag_residual",
    ])


def unused_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.mark.parametrize("mode", ["direct", "server-client", "client"])
def test_all_tasks(tmp_path, monkeypatch, runtime, mode):
    args = options(tmp_path, runtime, mode, "--server-port", str(unused_port()),
                   "--server-python", sys.executable)
    owned = []
    class TrackedServers(benchmark.clients.LocalServers):
        def start(self):
            # Local models must not overlap expert seed generation.
            assert len(list(args.seed_dir.rglob("episodes_3.json"))) == 4
            super().start()
            owned.extend(self.processes)
    monkeypatch.setattr(benchmark.clients, "LocalServers", TrackedServers)
    external = None
    if mode == "client":
        external = TrackedServers.__mro__[1](["3"], args.server_port, sys.executable,
                                            args.eval_args, tmp_path / "logs", 10)
        external.start()
    before_cwd, before_path = Path.cwd(), os.environ.get("PYTHONPATH")
    try:
        benchmark.run(args)
        summary = json.loads((args.output_dir / "summary.json").read_text())
        assert summary["complete"]
        assert {(r["task"], r["setting"]) for r in summary["results"]} == {
            (task, setting) for task in ("alpha", "beta") for setting in ("demo_clean", "demo_randomized")}
        assert all(r["success_rate"] == 1.0 and r["completed"] == 3 for r in summary["results"])
        assert all(s["success_rate"] == 1.0 for s in summary["settings"].values())
        assert all(float(path.read_text()) == 1.0
                   for path in args.output_dir.rglob("official_*/_result.txt"))
        seeds = {p: p.read_bytes() for p in args.seed_dir.rglob("episodes_3.json")}
        results = {p: p.read_bytes() for p in args.output_dir.rglob("episodes.jsonl")}
        benchmark.run(args)
        assert all(p.read_bytes() == data for p, data in {**seeds, **results}.items())
        assert len(owned) == (1 if mode == "server-client" else 0)
        if external:
            external.check_health()
    finally:
        if external:
            external.close()
    assert Path.cwd() == before_cwd and os.environ.get("PYTHONPATH") == before_path
    assert all(p.poll() is not None and log.closed for p, log in owned)


def test_task_selection(tmp_path):
    config = tmp_path / "task_config"
    config.mkdir()
    (config / "_eval_step_limit.yml").write_text("".join(f"task_{i}: 100\n" for i in range(50)))
    assert len(benchmark.select_tasks(tmp_path, ["all"])) == 50
    assert benchmark.select_tasks(tmp_path, ["task_4", "task_1", "task_4"]) == ["task_4", "task_1"]
    with pytest.raises(ValueError, match="Unknown"):
        benchmark.select_tasks(tmp_path, ["missing"])


def test_completed_manual_run_checks_actual_server_before_skipping(tmp_path, runtime):
    args = options(tmp_path, runtime, "client", "--tasks", "alpha", "--settings", "demo_clean",
                   "--server-port", str(unused_port()))
    server = benchmark.clients.LocalServers(["0"], args.server_port, sys.executable,
                                            args.eval_args, tmp_path / "server1", 10)
    server.start()
    try:
        benchmark.run(args)
    finally:
        server.close()
    old_results = (args.output_dir / "alpha/demo_clean/episodes.jsonl").read_bytes()
    args.server_port = unused_port()
    changed = [*args.eval_args, "--action_infer_mode", "sag_coupling"]
    server = benchmark.clients.LocalServers(["0"], args.server_port, sys.executable,
                                            changed, tmp_path / "server2", 10)
    server.start()
    try:
        with pytest.raises(ValueError, match="settings changed"):
            benchmark.run(args)
    finally:
        server.close()
    assert (args.output_dir / "alpha/demo_clean/episodes.jsonl").read_bytes() == old_results


def test_local_resume_rejects_replaced_checkpoint(tmp_path, runtime):
    args = options(tmp_path, runtime, "direct", "--tasks", "alpha", "--settings", "demo_clean")
    checkpoint = tmp_path / "fake.pt"
    checkpoint.write_bytes(b"first weights")
    benchmark.run(args)
    checkpoint.write_bytes(b"replacement weights")
    with pytest.raises(ValueError, match="settings changed"):
        benchmark.run(args)


def test_subset_and_seed_reuse(tmp_path, monkeypatch, runtime):
    first = options(tmp_path, runtime, "direct", "--tasks", "beta", "--settings", "demo_randomized")
    benchmark.run(first)
    seeds = list(first.seed_dir.rglob("episodes_3.json"))
    assert len(seeds) == 1
    frozen = seeds[0].read_bytes()
    second = options(tmp_path, runtime, "direct", "--tasks", "beta", "--settings", "demo_randomized",
                     "--output-dir", str(tmp_path / "other"))
    second.eval_args += ["--action_infer_mode", "base"]
    # Any attempt to prepare seeds again would fail.
    monkeypatch.setattr(benchmark, "FREEZE_SCRIPT", tmp_path / "must-not-run.py")
    benchmark.run(second)
    assert seeds[0].read_bytes() == frozen
    second.output_dir = first.output_dir
    with pytest.raises(ValueError, match="settings changed"):
        benchmark.run(second)
    broken = json.loads(frozen)
    broken["seed_arg"] = 43
    seeds[0].write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="does not match"):
        benchmark.run(first)


def test_interruption(tmp_path, monkeypatch, runtime):
    args = options(tmp_path, runtime, "server-client")
    events = []
    class Servers:
        endpoints = [benchmark.clients.Endpoint("127.0.0.1", 8000)]
        def __init__(self, *args): pass
        def start(self): events.append("start")
        def check_health(self): pass
        def close(self): events.append("close")
    def interrupt(*args): raise KeyboardInterrupt
    monkeypatch.setattr(benchmark.clients, "LocalServers", Servers)
    monkeypatch.setattr(benchmark.clients, "run_clients", interrupt)
    before = Path.cwd()
    with pytest.raises(KeyboardInterrupt):
        benchmark.run(args)
    assert events == ["start", "close"] and Path.cwd() == before
    summary = json.loads((args.output_dir / "summary.json").read_text())
    assert not summary["complete"] and len(summary["results"]) == 4
    assert all(row["success_rate"] is None for row in summary["results"])


@pytest.mark.parametrize("states,expected_rate", [
    (["success", "failure", "env_failed"], 0.5),
    (["env_failed", "env_failed", "env_failed"], None),
    (["success", "failure"], 0.5),
    (["success", "failure", "failure"], 1 / 3),
    (["failure", "failure", "failure"], 0.0),
])
def test_summary_failure_counts(tmp_path, states, expected_rate):
    target = tmp_path / "alpha/demo_clean/episodes.jsonl"
    target.parent.mkdir(parents=True)
    target.write_text('\n'.join(json.dumps(dict(
        episode_index=index, state="env_failed" if state == "env_failed" else "evaluated",
        success=state == "success")) for index, state in enumerate(states)) + '\n')
    benchmark.write_summary(tmp_path, [("alpha", "demo_clean")], 3)
    summary = json.loads((tmp_path / "summary.json").read_text())
    row = summary["results"][0]
    valid = sum(state != "env_failed" for state in states)
    assert row["success_rate"] == expected_rate
    assert row["evaluated"] == valid and row["env_failed"] == states.count("env_failed")
    expected_count = f"{states.count('success')}/{valid}"
    assert row["successes_over_total"] == expected_count
    assert row["complete"] == summary["complete"] == (valid == 3)
    assert summary["settings"]["demo_clean"]["success_rate"] == expected_rate
    assert summary["settings"]["demo_clean"]["pooled_success_rate"] == expected_rate
    assert summary["settings"]["demo_clean"]["successes_over_total"] == expected_count
    with (tmp_path / "summary.csv").open(newline="") as stream:
        csv_row = next(csv.DictReader(stream))
    assert csv_row["success_rate"] == ("" if expected_rate is None else str(expected_rate))
    assert csv_row["successes_over_total"] == expected_count


def test_setting_average_with_partial_tasks(tmp_path):
    jobs = [("alpha", "demo_clean"), ("beta", "demo_clean"), ("pending", "demo_clean")]
    for task, setting in jobs[:2]:
        target = tmp_path / task / setting / "episodes.jsonl"
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(dict(episode_index=0, state="evaluated", success=True)) + '\n')
    # This task has one valid failure and one simulator failure, not two valid episodes.
    invalid = tmp_path / "alpha/demo_clean/episodes.jsonl"
    invalid.write_text('\n'.join(json.dumps(row) for row in [
        dict(episode_index=0, state="evaluated", success=False),
        dict(episode_index=1, state="env_failed"),
    ]) + '\n')
    valid = tmp_path / "beta/demo_clean/episodes.jsonl"
    with valid.open("a") as stream:
        stream.write(json.dumps(dict(episode_index=1, state="evaluated", success=True)) + '\n')
    benchmark.write_summary(tmp_path, jobs, 2)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert not summary["complete"]
    assert summary["settings"]["demo_clean"] == dict(
        tasks=3, completed_tasks=1, evaluated_tasks=2, successes=2, evaluated=3,
        successes_over_total="2/3", success_rate=0.5, pooled_success_rate=2 / 3)
    assert summary["results"][0]["success_rate"] == 0.0
    assert summary["results"][1]["success_rate"] == 1.0
    assert summary["results"][2]["success_rate"] is None
    assert summary["results"][2]["successes_over_total"] == "0/0"
