"""Manual clients execute the server's replan length, not their YAML default."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.robotwin import eval_robotwin_frozen_client as evaluator
from experiments.robotwin.robotwin_model_server import FasterWAMSessionModel


@pytest.mark.parametrize("expected_fingerprint", [None, "different-server"])
def test_real_client_worker_uses_server_steps_and_checks_identity(tmp_path, monkeypatch, expected_fingerprint):
    (tmp_path / "script").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path[:])
    taken, calls = [], []

    class Policy:
        replan_steps = 8
        def reset(self): pass
        def _infer_action_chunk(self, obs, instruction):
            calls.append(instruction)
            return np.arange(32).reshape(32, 1)

    served = FasterWAMSessionModel(Policy(), policy_identity={"checkpoint": "test"})

    class Client:
        closed = False
        def __init__(self, **kwargs): pass
        def call(self, func_name, obs):
            return getattr(served, func_name)(obs) if obs is not None else getattr(served, func_name)()
        def close(self): Client.closed = True

    class Environment:
        render_freq = False
        step_lim = 25
        def setup_demo(self, **kwargs):
            self.take_action_cnt, self.eval_success = 0, False
        def set_instruction(self, instruction): pass
        def close_env(self, **kwargs): pass
        def get_obs(self): return {}
        def take_action(self, action, action_type):
            taken.append(int(action[0]))
            self.take_action_cnt += 1
            self.eval_success = self.take_action_cnt == self.step_lim

    config = dict(task_name="adjust_bottle", task_config="demo_clean", seed=42,
                  instruction_type="unseen", policy_name="fake", clear_cache_freq=1, replan_steps=24)

    def upstream_main(user_config):
        test_num = 100
        model = official.eval_function_decorator("fake", "get_model")(user_config)
        runtime_config = {key: value for key, value in user_config.items() if key != "seed"}
        return official.eval_policy("adjust_bottle", Environment(), runtime_config, model, 42,
                                    test_num=test_num, instruction_type="unseen")

    official = SimpleNamespace(main=upstream_main, parse_args_and_config=lambda: config, Path=Path,
                               eval_function_decorator=None, eval_policy=None)
    monkeypatch.setitem(sys.modules, "eval_policy", official)
    monkeypatch.setitem(sys.modules, "test_render", SimpleNamespace(Sapien_TEST=lambda: None))
    monkeypatch.setitem(sys.modules, "eval_policy_client", SimpleNamespace(ModelClient=Client))
    seeds = tmp_path / "seeds.json"
    seeds.write_text(json.dumps(dict(task_name="adjust_bottle", task_config="demo_clean", seed_arg=42,
        instruction_type="unseen", episodes=[dict(episode_index=0, raw_seed=100, instruction="move bottle")])))
    argv = ["client", "--seed-list", str(seeds), "--episode-count", "1",
            "--episodes-output", str(tmp_path / "episodes.jsonl"), "--worker-index", "0"]
    if expected_fingerprint:
        argv += ["--server-model-fingerprint", expected_fingerprint]
    monkeypatch.setattr(sys, "argv", argv + ["--", "--config", "unused.yml"])
    if expected_fingerprint:
        with pytest.raises(ValueError, match="configuration changed"):
            evaluator.main()
        assert not taken
    else:
        evaluator.main()
        assert taken == list(range(8)) * 3 + [0]
        assert len(calls) == 4
    assert Client.closed
