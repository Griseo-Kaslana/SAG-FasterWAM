import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch

from experiments.robotwin import freeze_robotwin_seeds, latency_capture
from fasterwam.utils.latency_samples import load_latency_samples, save_latency_samples
from scripts import run_latency_evaluation as runner


@pytest.mark.parametrize("capture", [False, True])
def test_robotwin_captures_initial_state_after_expert_and_init_checks(monkeypatch, tmp_path, capture):
    (tmp_path / "script").mkdir()
    monkeypatch.chdir(tmp_path)
    calls = []
    first_seed = 4300000
    config = dict(task_name="adjust_bottle", task_config="demo_clean", instruction_type="unseen", seed=42)

    class Environment:
        def setup_demo(self, *, now_ep_num, seed, **kwargs):
            self.seed, self.actions = seed, 0
            calls.append(("setup", seed, now_ep_num))

        def play_once(self):
            self.actions = 50
            self.plan_success = self.seed > first_seed
            return {"info": {}}

        def check_success(self):
            return self.plan_success

        def close_env(self, **kwargs):
            pass

    env = Environment()

    def save(environment, **kwargs):
        assert environment.actions == 0
        assert kwargs["raw_seed"] == first_seed + 1
        assert kwargs["instruction"] == "adjust the bottle"
        calls.append(("capture", environment.seed))

    def official_main(user_config):
        test_num = 100  # Match the pinned upstream entrypoint.
        assert official.eval_function_decorator("fasterwam_policy", "get_model")({}) is None
        return official.eval_policy("adjust_bottle", env, {"render_freq": 1}, None, first_seed,
                                    test_num=test_num, instruction_type="unseen")

    def forbidden_model_load(*args):
        raise AssertionError("Capture must not load policy weights")

    official = SimpleNamespace(
        parse_args_and_config=lambda: config,
        np=SimpleNamespace(random=SimpleNamespace(choice=lambda values: values[0])),
        UnStableError=type("UnStableError", (Exception,), {}),
        generate_episode_descriptions=lambda *args: [{"unseen": ["adjust the bottle"]}],
        eval_function_decorator=forbidden_model_load, eval_policy=None, main=official_main,
    )
    monkeypatch.setitem(sys.modules, "test_render", SimpleNamespace(Sapien_TEST=lambda: None))
    monkeypatch.setitem(sys.modules, "eval_policy", official)
    monkeypatch.setattr(latency_capture, "save_initial_observation", save)
    argv = ["freeze", "--output", str(tmp_path / "seed.json"), "--target-count", "1"]
    if capture:
        argv += ["--capture-output", str(tmp_path / "input.pt"),
                 "--capture-dataset-stats", str(tmp_path / "stats.json")]
    monkeypatch.setattr(sys, "argv", [*argv, "--", "--config", "policy.yml"])
    monkeypatch.setattr(sys, "path", sys.path[:])
    freeze_robotwin_seeds.main()
    saved = json.loads((tmp_path / "seed.json").read_text())
    assert saved["episodes"] == [dict(episode_index=0, raw_seed=first_seed + 1, instruction="adjust the bottle")]
    assert calls == [("setup", first_seed, 0), ("setup", first_seed + 1, 0),
                     ("setup", first_seed + 1, 0)] + ([("capture", first_seed + 1)] if capture else [])
    assert official.eval_function_decorator is forbidden_model_load
    assert official.eval_policy is None


def test_robotwin_input_uses_policy_preprocessing_without_loading_model(monkeypatch, tmp_path):
    import hydra.utils
    from experiments.robotwin.fasterwam_policy import deploy_policy
    from fasterwam.datasets.lerobot.utils import normalizer

    def normalize(batch):
        batch["state"]["default"] += 1
        return batch

    processor = SimpleNamespace(
        shape_meta={"state": [{"key": "default"}]}, action_state_transform=lambda value: value,
        normalizer=SimpleNamespace(forward=normalize), set_normalizer_from_stats=lambda stats: None,
    )
    processor.eval = lambda: processor
    monkeypatch.setattr(deploy_policy, "_compose_sim_cfg", lambda *args: SimpleNamespace(
        data=SimpleNamespace(train=SimpleNamespace(processor="processor-config"))))
    monkeypatch.setattr(hydra.utils, "instantiate", lambda cfg: processor)
    monkeypatch.setattr(normalizer, "load_dataset_stats_from_json", lambda path: {})
    events = []
    observation = dict(observation={camera: {"rgb": np.full((12, 12, 3), value, np.uint8)}
                                   for camera, value in [("head_camera", 255), ("left_camera", 0), ("right_camera", 128)]},
                       joint_action={"vector": np.arange(14, dtype=np.float32)})

    def get_obs():
        events.append("observation")
        return observation

    environment = SimpleNamespace(set_instruction=lambda **kwargs: events.append(kwargs["instruction"]), get_obs=get_obs)
    output = tmp_path / "input.pt"
    latency_capture.save_initial_observation(environment, task_name="adjust_bottle",
        user_config=dict(task_config="demo_clean", seed=42, instruction_type="unseen"), raw_seed=4300000,
        instruction="adjust the bottle", output_path=output, dataset_stats_path=tmp_path / "stats.json")
    artifact = load_latency_samples(output)
    assert events == ["adjust the bottle", "observation"]
    assert artifact.metadata["episode_index"] == artifact.metadata["replan_idx"] == 0
    assert artifact.metadata["task_description"] == "adjust the bottle"
    assert len(artifact.samples) == 1
    sample = artifact.samples[0]
    assert sample["image"].shape == (3, 384, 320)
    assert torch.all(sample["image"][:, :256] == 1)
    assert torch.all(sample["image"][:, 256:, :160] == -1)
    assert torch.equal(sample["proprio"], torch.arange(14, dtype=torch.float32) + 1)


def test_capture_manifest_preserves_duplicate_inputs_and_ignores_prior_capture(monkeypatch, tmp_path):
    from hydra import compose, initialize_config_dir

    def fake_capture(command, **kwargs):
        with initialize_config_dir(config_dir=str(runner.ROOT / "configs"), version_base="1.3"):
            cfg = compose(config_name="sim_libero", overrides=command[2:])
        save_latency_samples(cfg.LATENCY_CAPTURE.output_path,
            samples=[dict(image=torch.zeros(3, 4, 4), proprio=torch.zeros(7))], metadata=dict(
                benchmark="libero", task_suite=cfg.EVALUATION.task_suite_name,
                task_id=cfg.EVALUATION.task_id, initial_state_index=0))

    monkeypatch.setattr(runner.subprocess, "run", fake_capture)
    argv = ["runner", "capture", "--benchmark", "libero", "--input-dir", str(tmp_path), "--tasks"]
    monkeypatch.setattr(sys, "argv", [*argv, "libero_goal:2", "libero_goal:2"])
    runner.main()
    previous = runner.input_paths(tmp_path, "libero")
    assert len(previous) == len(set(previous)) == 2
    assert all(load_latency_samples(path).metadata["task_id"] == 2 for path in previous)
    monkeypatch.setattr(sys, "argv", [*argv, "libero_spatial:1"])
    runner.main()
    current = runner.input_paths(tmp_path, "libero")
    assert len(current) == 1 and current[0] not in previous
    assert all(path.is_file() for path in previous)
