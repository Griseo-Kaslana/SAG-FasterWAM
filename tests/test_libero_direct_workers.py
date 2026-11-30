"""Direct scheduling with several independent model workers on each GPU."""

import json
from pathlib import Path
import sys

import pytest
from hydra import compose, initialize_config_dir

from experiments.libero import run_libero_manager as standard
from experiments.libero import run_libero_plus_manager as plus
from experiments.libero.libero_plus_seeding import EvaluationIdentity
from experiments.libero.evaluation_results import EvaluationIdentity as StandardIdentity
from experiments.libero.worker_pool import pop_task


@pytest.mark.parametrize("manager", [standard, plus], ids=["libero", "plus"])
@pytest.mark.parametrize("per_gpu,failure", [(1, None), (3, None), (2, "exit"), (2, "launch")])
def test_direct_worker_assignment_and_recovery(monkeypatch, tmp_path, manager, per_gpu, failure):
    task_file = tmp_path / "tasks.txt"
    tasks = [(suite, i) for suite in ("libero_10", "libero_goal") for i in range(7)]
    task_file.write_text("".join(f"{suite},{i}\n" for suite, i in tasks))
    output = tmp_path / "out"
    identity = EvaluationIdentity(42, 1, "direct-test")
    launches, completed, processes = [], [], []

    class Process:
        def __init__(self, env, fail):
            self.env, self.fail, self.returncode = env, fail, None
            self.terminated = False

        def poll(self):
            if self.returncode is not None:
                return self.returncode
            if Path(self.env["LIBERO_WORKER_STOP_FILE"]).exists():
                self.returncode = 0
                return 0
            task = pop_task(
                Path(self.env["LIBERO_WORKER_PENDING_FILE"]),
                Path(self.env["LIBERO_WORKER_LOCK_FILE"]),
                Path(self.env["LIBERO_WORKER_STATUS_DIR"]), self.env["LIBERO_WORKER_ID"],
            )
            if self.fail:
                assert task is not None
                self.returncode = 1
                return 1
            if task:
                assert task not in completed
                completed.append(task)
                suite, task_id = task
                result_dir = output / suite
                result_dir.mkdir(parents=True, exist_ok=True)
                payload = {"task_suite": suite, "task_id": task_id, "total_episodes": 1, "successes": 1}
                if manager is standard:
                    payload["evaluation_run_fingerprint"] = StandardIdentity("direct-test", 1).metadata()
                else:
                    payload.update(identity.expected_task_result_metadata(suite, task_id))
                (result_dir / f"gpu{self.env['CUDA_VISIBLE_DEVICES']}_task{task_id}_results.json").write_text(
                    json.dumps(payload)
                )
            return None

        def terminate(self):
            self.terminated = True
            self.returncode = -15

        def wait(self, timeout=None):
            return self.returncode

        kill = terminate

    def popen(command, cwd, env, stdout, stderr, text):
        launches.append((command, env, stdout))
        if failure == "launch" and len(launches) == 2:
            raise OSError("simulated launch failure")
        process = Process(env, failure == "exit" and len(launches) == 1)
        processes.append(process)
        return process

    def unexpected_server(**kwargs):
        pytest.fail("Direct evaluation must not create a model server")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    monkeypatch.setenv("CLIENT_PYTHON", "/client/python")
    monkeypatch.setenv("LIBERO_MODEL_SERVER_PORT", "1234")
    monkeypatch.setenv("LIBERO_MODEL_SERVER_AUTHKEY", "stale")
    monkeypatch.setenv("MONITORING_INTERVAL", "0")
    monkeypatch.setattr(manager.subprocess, "Popen", popen)
    monkeypatch.setattr(manager, "ModelServerPool", unexpected_server)
    monkeypatch.setattr(manager, "summarize_libero_plus_results" if manager is plus else "summarize_results",
                        lambda *args, **kwargs: None)
    arguments = dict(
        task_file=task_file, task_choice="libero_fasterwam_2cam224_1e-4", ckpt="model.pt",
        num_gpus=2, num_trials=1, output_dir=output, extra_overrides=[], config_name="sim_libero",
    )
    if per_gpu != 1:  # Also exercise the backward-compatible omitted default.
        arguments["max_tasks_per_gpu"] = per_gpu
    if manager is plus:
        arguments.update(classification_path=tmp_path / "classification.json", identity=identity,
                         max_task_retries=2, max_worker_restarts=2, heartbeat_timeout_seconds=900)
    else:
        arguments["identity"] = StandardIdentity("direct-test", 1)
    if failure == "launch":
        with pytest.raises(OSError, match="launch failure"):
            manager.run_evaluation(**arguments)
        assert all(process.terminated for process in processes)
    else:
        manager.run_evaluation(**arguments)
        assert set(completed) == set(tasks)
        expected_ids = {f"{gpu}_{i}" if per_gpu > 1 else gpu for gpu in ("3", "7") for i in range(per_gpu)}
        assert {env["LIBERO_WORKER_ID"] for _, env, _ in launches} == expected_ids
        assert len(launches) == 2 * per_gpu + (manager is plus and failure == "exit")
    for command, env, handle in launches:
        assert command[0] == sys.executable
        assert f"gpu_id={env['CUDA_VISIBLE_DEVICES']}" in command
        assert "LIBERO_MODEL_SERVER_PORT" not in env
        assert "LIBERO_MODEL_SERVER_AUTHKEY" not in env
        assert handle.closed


@pytest.mark.parametrize("manager", [standard, plus])
@pytest.mark.parametrize("count", [0, -1, 1.5, True])
def test_invalid_direct_worker_count(tmp_path, manager, count):
    arguments = dict(task_file=tmp_path / "absent", task_choice="task", ckpt="model.pt", num_gpus=1,
                     num_trials=1, output_dir=tmp_path, extra_overrides=[], config_name="sim_libero",
                     max_tasks_per_gpu=count)
    if manager is plus:
        arguments.update(classification_path=tmp_path, identity=EvaluationIdentity(42, 1, "test"),
                         max_task_retries=2, max_worker_restarts=2, heartbeat_timeout_seconds=900)
    with pytest.raises(ValueError, match="max_tasks_per_gpu"):
        manager.run_evaluation(**arguments)


@pytest.mark.parametrize("config_name", ["sim_libero", "sim_libero_plus", "sim_robotwin"])
def test_worker_count_can_be_overridden_from_cli(config_name):
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base="1.3"):
        cfg = compose(config_name=config_name, overrides=["MULTIRUN.max_tasks_per_gpu=3"])
    assert cfg.MULTIRUN.max_tasks_per_gpu == 3
