"""Scene-dependent success state must not survive into the next episode."""

import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from experiments.robotwin import eval_robotwin_frozen, eval_robotwin_frozen_client
from experiments.robotwin.frozen_protocol import prime_rollout_state


TASKS = ("place_object_scale", "put_object_cabinet", "open_laptop")
FRONT, BACK = (1, 0, 0, 0), (0, 0, 0, 1)


@pytest.fixture
def task_utilities(monkeypatch):
    # Only the task utility imports are stubbed. No simulator or model is loaded.
    for name in ("envs", "envs.utils", "envs.utils.action", "envs.utils.transforms"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["envs.utils.action"].ArmTag = str

    def face_product(q, first, second):
        assert first == second == [1, 0, 0]
        return {FRONT: 1, BACK: -1}[tuple(q)]

    sys.modules["envs.utils.transforms"].get_face_prod = face_product


def set_scene(environment, index):
    position = ([0.2, 0, 0.75], [-0.2, 0, 0.85], [0, 0, 0.65])[index]
    pose = SimpleNamespace(p=position, q=FRONT if index == 0 else BACK)
    environment.object = environment.laptop = SimpleNamespace(get_pose=lambda: pose)


def expected_arm(task, index):
    if task == "open_laptop":
        return "left" if index == 0 else "right"
    return "right" if index == 0 else "left"


@pytest.mark.parametrize("task", TASKS)
def test_reused_environment_refreshes_arm_and_height(task_utilities, task):
    environment = SimpleNamespace(arm_tag="stale", origin_z=-1)
    for index in (0, 1, 2, 0):
        set_scene(environment, index)
        prime_rollout_state(environment, task)
        assert environment.arm_tag == expected_arm(task, index)
        if task == "put_object_cabinet":
            assert environment.origin_z == environment.object.get_pose().p[2]
        else:
            assert environment.origin_z == -1


def test_other_tasks_do_not_require_or_change_this_state():
    environment = SimpleNamespace(arm_tag="existing", origin_z=0.5)
    prime_rollout_state(environment, "adjust_bottle")
    assert vars(environment) == {"arm_tag": "existing", "origin_z": 0.5}


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("entrypoint", [eval_robotwin_frozen, eval_robotwin_frozen_client], ids=["direct", "client"])
@pytest.mark.parametrize("retry_init", [False, True])
def test_real_worker_loop_refreshes_after_each_successful_setup(
    tmp_path, monkeypatch, task_utilities, task, entrypoint, retry_init,
):
    (tmp_path / "script").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path[:])
    observed, attempts = [], {}

    class Environment:
        render_freq = False
        step_lim = 1

        def setup_demo(self, now_ep_num, seed, **kwargs):
            self.eval_video_path = kwargs.get("eval_video_save_dir")
            assert kwargs["eval_video_log"] is False
            assert seed == 100 + now_ep_num
            attempts[now_ep_num] = attempts.get(now_ep_num, 0) + 1
            if retry_init and now_ep_num == 1 and attempts[now_ep_num] == 1:
                set_scene(self, 0)
                raise RuntimeError("Retry this environment initialization")
            self.index = now_ep_num
            set_scene(self, now_ep_num)
            self.take_action_cnt = 0
            self.eval_success = False

        def close_env(self, **kwargs): pass
        def set_instruction(self, instruction): assert instruction == "test instruction"

        def get_obs(self):
            assert self.arm_tag == expected_arm(task, self.index)
            if task == "put_object_cabinet":
                assert self.origin_z == self.object.get_pose().p[2]
            observed.append(self.index)
            return {}

        def take_action(self, action, action_type="qpos"):
            # Same guard as upstream Base_Task.take_action. No recorder exists.
            if self.eval_video_path is not None:
                self.eval_video_ffmpeg.stdin.write(b"frame")
            self.take_action_cnt += 1
            self.eval_success = True

    environment = Environment()
    config = dict(task_name=task, task_config="demo_clean", seed=42, instruction_type="unseen",
                  policy_name="fake", clear_cache_freq=1, replan_steps=1,
                  eval_video_log=True, eval_video_save_dir="official_default_videos")

    def operation(policy, name):
        if name == "get_model": return lambda cfg: object()
        if name == "reset_model": return lambda model: None
        assert name == "eval"
        return lambda env, model, obs: env.take_action([0])

    def upstream_main(user_config):
        test_num = 100
        model = official.eval_function_decorator("fake", "get_model")(user_config)
        runtime_config = {key: value for key, value in user_config.items() if key != "seed"}
        return official.eval_policy(task, environment, runtime_config, model, 100,
                                    test_num=test_num, instruction_type="unseen")

    official = SimpleNamespace(main=upstream_main, parse_args_and_config=lambda: config,
                               eval_function_decorator=operation, eval_policy=None, Path=Path)
    monkeypatch.setitem(sys.modules, "eval_policy", official)
    monkeypatch.setitem(sys.modules, "test_render", SimpleNamespace(Sapien_TEST=lambda: None))

    class Client:
        def __init__(self, **kwargs): pass
        def call(self, func_name, obs):
            if func_name == "metadata":
                from experiments.robotwin.robotwin_model_server import FasterWAMSessionModel
                return FasterWAMSessionModel(SimpleNamespace(replan_steps=1), policy_identity={}).metadata()
            return [[0]] if func_name == "infer_action_chunk" else None
        def close(self): pass

    monkeypatch.setitem(sys.modules, "eval_policy_client", SimpleNamespace(ModelClient=Client))
    seeds = tmp_path / "seeds.json"
    seeds.write_text(json.dumps(dict(task_name=task, task_config="demo_clean", seed_arg=42,
        instruction_type="unseen", episodes=[dict(episode_index=i, raw_seed=100+i,
        instruction="test instruction") for i in range(3)])))
    output = tmp_path / "episodes.jsonl"
    monkeypatch.setattr(sys, "argv", ["worker", "--seed-list", str(seeds), "--episode-count", "3",
        "--episodes-output", str(output), "--worker-index", "0", "--worker-count", "1",
        "--", "--config", "unused.yml"])
    entrypoint.main()
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert observed == [0, 1, 2]
    assert all(record["state"] == "evaluated" and record["success"] for record in records)
    assert records[1]["env_retries"] == int(retry_init)
