"""Resume and summary regressions without loading a simulator or model."""

import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest

from experiments.libero.evaluation_results import (
    EvaluationIdentity, prepare_run, result_file, summary_inputs,
)
from experiments.libero import run_libero_manager as manager
from experiments.libero.summarize_results import summarize_results


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg():
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return compose(config_name="sim_libero", overrides=["ckpt=model.pt", "EVALUATION.num_trials=1"])


def write_result(root, identity, suite="libero_10", task=0, gpu="0", successes=1):
    path = root / suite / f"gpu{gpu}_task{task}_results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(task_suite=suite, task_id=task, total_episodes=identity.num_trials,
                                   successes=successes, duration=1,
                                   evaluation_run_fingerprint=identity.metadata())))
    return path


@pytest.mark.parametrize("key,value", [
    ("seed", 43), ("ckpt", "other.pt"), ("mixed_precision", "fp32"),
    ("EVALUATION.num_trials", 50), ("eval_num_inference_steps", 20),
    ("EVALUATION.action_infer_mode", "sag_residual"), ("EVALUATION.sag_residual_threshold", 0.2),
    ("EVALUATION.sag_residual_window_size", 8), ("EVALUATION.sag_coupling_lambda", 0.2),
    ("EVALUATION.dataset_stats_path", "other_stats.json"),
])
def test_changed_configuration_cannot_reuse_one_trial(cfg, tmp_path, key, value):
    original = EvaluationIdentity.from_config(cfg)
    path = write_result(tmp_path, original)
    before = path.read_bytes()
    OmegaConf.update(cfg, key, value)
    changed = EvaluationIdentity.from_config(cfg)
    assert changed != original
    with pytest.raises(ValueError, match="new EVALUATION.output_dir"):
        prepare_run(tmp_path, [("libero_10", 0)], changed)
    assert path.read_bytes() == before
    assert not (tmp_path / "evaluation_identity.json").exists()


def test_runtime_and_task_assignment_do_not_change_identity(cfg):
    original = EvaluationIdentity.from_config(cfg)
    cfg.gpu_id = 7
    cfg.MULTIRUN.num_gpus = 2
    cfg.MULTIRUN.max_tasks_per_gpu = 4
    cfg.EVALUATION.task_suite_name = "libero_goal"
    cfg.EVALUATION.task_id = 8
    cfg.EVALUATION.output_dir = "different/output"
    assert EvaluationIdentity.from_config(cfg) == original


def test_replaced_checkpoint_is_detected(cfg, tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"old")
    cfg.ckpt = str(checkpoint)
    original = EvaluationIdentity.from_config(cfg)
    checkpoint.write_bytes(b"new-weights")
    assert EvaluationIdentity.from_config(cfg) != original


def test_legacy_corrupt_and_duplicate_results_are_rejected(cfg, tmp_path):
    identity = EvaluationIdentity.from_config(cfg)
    path = write_result(tmp_path, identity)
    record = json.loads(path.read_text())
    del record["evaluation_run_fingerprint"]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="missing or mismatched"):
        result_file(tmp_path, "libero_10", 0, identity)
    path.write_text("{")
    with pytest.raises(ValueError, match="invalid result"):
        result_file(tmp_path, "libero_10", 0, identity)
    write_result(tmp_path, identity)
    write_result(tmp_path, identity, gpu="7")
    with pytest.raises(ValueError, match="duplicate"):
        result_file(tmp_path, "libero_10", 0, identity)


def test_summary_uses_only_selected_tasks_and_can_be_rerun(cfg, tmp_path):
    identity = EvaluationIdentity.from_config(cfg)
    write_result(tmp_path, identity)
    write_result(tmp_path, identity, task=1, successes=0)
    write_result(tmp_path, EvaluationIdentity("old-config", 50), suite="libero_goal", successes=0)
    prepare_run(tmp_path, [("libero_10", 0)], identity)
    summarize_results(str(tmp_path))
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert set(summary["task_results"]) == {"libero_10_0"}
    assert summary["suite_stats"]["libero_10"]["total_trials"] == 1
    assert summary["overall"]["average_success_rate"] == 100
    with pytest.raises(ValueError, match="missing result"):
        summary_inputs(tmp_path, [("libero_10", 2)], identity)


def test_manager_validates_before_launch_and_resumes_without_models(cfg, tmp_path, monkeypatch):
    identity = EvaluationIdentity.from_config(cfg)
    write_result(tmp_path, identity)
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("libero_10,0\n")
    def forbidden(*args, **kwargs):
        pytest.fail("A completed or incompatible run must not start a model or worker")
    monkeypatch.setattr(manager.subprocess, "Popen", forbidden)
    monkeypatch.setattr(manager, "ModelServerPool", forbidden)
    args = dict(task_file=tasks, task_choice="libero_fasterwam_2cam224_1e-4", ckpt="model.pt",
                num_gpus=1, num_trials=1, output_dir=tmp_path, extra_overrides=[],
                config_name="sim_libero", identity=identity, server_client=True)
    manager.run_evaluation(**args)
    before = (tmp_path / "evaluation_identity.json").read_bytes()
    cfg.EVALUATION.num_trials = 50
    args.update(identity=EvaluationIdentity.from_config(cfg), num_trials=50)
    with pytest.raises(ValueError, match="trial count changed"):
        manager.run_evaluation(**args)
    assert (tmp_path / "evaluation_identity.json").read_bytes() == before


def test_manager_queues_only_missing_tasks(cfg, tmp_path, monkeypatch):
    from experiments.libero.worker_pool import pop_task
    identity = EvaluationIdentity.from_config(cfg)
    write_result(tmp_path, identity)
    tasks = tmp_path / "tasks.txt"
    tasks.write_text("libero_10,0\nlibero_10,1\n")
    evaluated = []

    class Worker:
        def __init__(self, env):
            self.env, self.code = env, None
        def poll(self):
            if self.code is not None:
                return self.code
            if Path(self.env["LIBERO_WORKER_STOP_FILE"]).exists():
                self.code = 0
                return 0
            task = pop_task(Path(self.env["LIBERO_WORKER_PENDING_FILE"]),
                            Path(self.env["LIBERO_WORKER_LOCK_FILE"]),
                            Path(self.env["LIBERO_WORKER_STATUS_DIR"]), self.env["LIBERO_WORKER_ID"])
            if task:
                evaluated.append(task)
                write_result(tmp_path, identity, *task)
            return None
        def terminate(self): self.code = -1
        kill = terminate
        def wait(self, timeout=None): return self.code

    monkeypatch.setattr(manager.subprocess, "Popen", lambda *args, env, **kwargs: Worker(env))
    monkeypatch.setenv("MONITORING_INTERVAL", "0")
    manager.run_evaluation(task_file=tasks, task_choice="libero_fasterwam_2cam224_1e-4", ckpt="model.pt",
                           num_gpus=1, num_trials=1, output_dir=tmp_path, extra_overrides=[],
                           config_name="sim_libero", identity=identity)
    assert evaluated == [("libero_10", 1)]
    assert json.loads((tmp_path / "summary.json").read_text())["suite_stats"]["libero_10"]["total_tasks"] == 2


def test_actual_worker_writer_records_matching_identity(cfg, tmp_path):
    # Execute the real writer with simulator/model operations stubbed out.
    # Importing the full worker would require the simulator on the test machine.
    path = ROOT / "experiments/libero/eval_libero_single.py"
    functions = [node for node in ast.parse(path.read_text(encoding="utf-8")).body
                 if isinstance(node, ast.FunctionDef) and node.name in {"_run_task_to_file", "_result_file"}]
    tree = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                           *functions], type_ignores=[])
    ast.fix_missing_locations(tree)
    from experiments.libero.evaluation_results import validate_run_identity
    namespace = dict(OmegaConf=OmegaConf, EvaluationIdentity=EvaluationIdentity, result_file=result_file,
                     validate_run_identity=validate_run_identity, Path=Path, os=os, json=json,
                     NumpyEncoder=json.JSONEncoder, time=__import__("time"),
                     benchmark=SimpleNamespace(get_benchmark_dict=lambda: {
                         "libero_10": lambda: SimpleNamespace(get_task=lambda task_id: SimpleNamespace(name="task"))}),
                     resolve_libero_backend=lambda backend: backend,
                     load_task_initial_states=lambda *args: [None],
                     run_single_task=lambda **kwargs: dict(successes=1), get_libero_env=None)
    exec(compile(tree, str(path), "exec"), namespace)
    args = dict(cfg=cfg, suite_name="libero_10", task_id=0, model=None, processor=None,
                action_horizon=32, input_w=224, input_h=224, model_device="cpu",
                output_root=tmp_path, worker_id="0")
    path, record = namespace["_run_task_to_file"](**args)
    expected = EvaluationIdentity.from_config(cfg)
    assert record["evaluation_run_fingerprint"] == expected.metadata()
    assert result_file(tmp_path, "libero_10", 0, expected) == path
    cfg.EVALUATION.num_trials = 50
    with pytest.raises(ValueError, match="missing or mismatched"):
        namespace["_run_task_to_file"](**args)
