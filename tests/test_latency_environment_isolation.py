"""Exercise capture and saved-input loading in separate dependency boundaries."""

import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("benchmark", ["libero", "libero-plus", "robotwin"])
def test_client_capture_then_server_input_loading(benchmark, tmp_path):
    for stage in ("capture", "server"):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), stage, benchmark, str(tmp_path)],
            cwd=ROOT, capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr


def capture_without_model(benchmark, directory):
    from scripts.setup.check_environment import (
        BlockImports, CLIENT_BLOCKED_IMPORTS, check_latency_capture,
    )

    sys.meta_path.insert(0, BlockImports(CLIENT_BLOCKED_IMPORTS))
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    # Only the external simulator is replaced. Configuration, normalization,
    # image processing, capture entrypoints, and artifact serialization are real.
    if benchmark != "robotwin":
        initial_states = [torch.zeros(3)]
        torch.save(initial_states, directory / "init.pt")
        task = SimpleNamespace(problem_folder="", init_states_file="init.pt", language="test task")
        suite = SimpleNamespace(get_task=lambda index: task,
                                get_task_init_states=lambda index: initial_states)
        package = ModuleType("libero")
        package.__path__ = []
        backend = ModuleType("libero.libero")
        backend.__path__ = []
        backend.benchmark = SimpleNamespace(get_benchmark_dict=lambda: {"libero_spatial": lambda: suite})
        backend.get_libero_path = lambda name: str(directory)
        envs = ModuleType("libero.libero.envs")
        envs.OffScreenRenderEnv = envs.SubprocVectorEnv = object
        sys.modules.update({"libero": package, "libero.libero": backend, "libero.libero.envs": envs})

    check_latency_capture(benchmark)
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = compose(config_name="sim_" + benchmark.replace("-", "_"))
    stats = {}
    for kind in ("action", "state"):
        stats[kind] = {}
        for field in cfg.data.train.shape_meta[kind]:
            count = int(field.shape)
            stats[kind][field.key] = {
                "global_min": [0.0] * count, "global_max": [1.0] * count,
                "global_mean": [1.0] * count, "global_std": [2.0] * count,
            }
    stats_path = directory / "stats.json"
    stats_path.write_text(json.dumps(stats), encoding="utf-8")
    output = directory / "input.pt"

    if benchmark == "robotwin":
        from experiments.robotwin.latency_capture import save_initial_observation

        observation = dict(
            observation={camera: {"rgb": np.full((12, 12, 3), value, np.uint8)}
                         for camera, value in [("head_camera", 255), ("left_camera", 0), ("right_camera", 128)]},
            joint_action={"vector": np.zeros(14, dtype=np.float32)},
        )
        environment = SimpleNamespace(set_instruction=lambda **kwargs: None, get_obs=lambda: observation)
        save_initial_observation(
            environment, task_name="adjust_bottle",
            user_config=dict(task_config="demo_clean", seed=42, instruction_type="unseen"),
            raw_seed=4300000, instruction="test task", output_path=output, dataset_stats_path=stats_path,
        )
    else:
        from scripts import capture_libero_latency_samples, capture_libero_plus_latency_inputs

        capture = capture_libero_latency_samples if benchmark == "libero" else capture_libero_plus_latency_inputs
        observation = dict(
            agentview_image=np.full((12, 12, 3), 255, np.uint8),
            robot0_eye_in_hand_image=np.zeros((12, 12, 3), np.uint8),
            robot0_eef_pos=np.full(3, 0.25), robot0_eef_quat=np.array([0., 0., 0., 1.]),
            robot0_gripper_qpos=np.full(2, 0.25),
        )
        calls = []

        def set_initial_state(state):
            assert torch.equal(state, initial_states[0])
            calls.append("initial")
            return observation

        environment = SimpleNamespace(reset=lambda: None, set_init_state=set_initial_state,
                                      close=lambda: calls.append("close"))
        if benchmark == "libero":
            capture.get_libero_env = lambda *args: (environment, task.language)
            OmegaConf.update(cfg, "LATENCY_CAPTURE", dict(num_samples=1, output_path=str(output)), force_add=True)
        else:
            def plus_environment(task, resolution, seed):
                assert seed == 42  # Pass the requested seed without task/trial hashing.
                return environment, task.language
            capture.get_libero_plus_env = plus_environment
            OmegaConf.update(cfg, "LATENCY_PLUS_CAPTURE", dict(
                task_suite="libero_spatial", task_id=0, num_samples=1, output_path=str(output)), force_add=True)
        cfg.ckpt = str(directory / "unused.pt")
        cfg.EVALUATION.dataset_stats_path = str(stats_path)
        cfg.EVALUATION.task_suite_name = "libero_spatial"
        capture.main.__wrapped__(cfg)
        assert calls == ["initial", "close"]

    from fasterwam.utils.latency_samples import load_latency_samples

    artifact = load_latency_samples(output)
    assert artifact.metadata["benchmark"] == benchmark
    assert artifact.metadata["task_description"] == "test task"
    if benchmark == 'libero-plus':
        assert artifact.metadata['input_seed'] == 42
    sample = artifact.samples[0]
    assert sample["image"].device.type == sample["proprio"].device.type == "cpu"
    if benchmark == "robotwin":
        assert sample["image"].shape == (3, 384, 320)
        torch.testing.assert_close(sample["proprio"], torch.full((14,), -0.5))
        assert torch.all(sample["image"][:, :256] == 1)
        assert torch.all(sample["image"][:, 256:, :160] == -1)
    else:
        assert sample["image"].shape == (3, 224, 448)
        assert torch.all(sample["image"][:, :, :224] == 1)
        assert torch.all(sample["image"][:, :, 224:] == -1)
        torch.testing.assert_close(sample["proprio"], torch.tensor([-.5, -.5, -.5, -1., -1., -1., -.5, -.5]))
    assert not any(name == "fasterwam.models" or name.startswith("fasterwam.models.") for name in sys.modules)


def load_without_simulator(directory):
    from scripts.setup.check_environment import BlockImports

    sys.meta_path.insert(0, BlockImports(["libero", "robosuite", "mujoco", "sapien", "mplib", "envs", "wand"]))
    import torch
    from scripts.benchmark_fasterwam_latency import _prepare_gpu_samples
    from fasterwam.utils.latency_samples import load_latency_samples
    from fasterwam.models.wan22.fasterwam import FasterWAM

    assert callable(FasterWAM.infer_action)
    artifact = load_latency_samples(directory / "input.pt")
    # Exercise the measurement input path on CPU without a checkpoint or GPU.
    samples = _prepare_gpu_samples(artifact, device=torch.device("cpu"), dtype=torch.bfloat16)
    assert len(samples) == 1
    assert samples[0]["image"].shape[0] == 1
    assert samples[0]["image"].dtype == samples[0]["proprio"].dtype == torch.bfloat16


if __name__ == "__main__":
    stage, benchmark, directory = sys.argv[1:]
    if stage == "capture":
        capture_without_model(benchmark, Path(directory))
    else:
        load_without_simulator(Path(directory))
