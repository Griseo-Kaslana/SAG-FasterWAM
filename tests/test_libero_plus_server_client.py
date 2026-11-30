"""Plus worker recovery, server sharing and deterministic protocol metadata."""

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from experiments.libero import run_libero_plus_manager as manager
from experiments.libero.libero_plus_seeding import EvaluationIdentity, derive_run_fingerprint


def test_transport_choice_preserves_plus_protocol_fingerprint():
    cfg = OmegaConf.create({
        "seed": 42, "EVALUATION": {"libero_backend": "plus", "num_trials": 1},
        "MULTIRUN": {"server_client": False},
    })
    direct = derive_run_fingerprint(cfg)
    cfg.MULTIRUN.server_client = True
    cfg.MULTIRUN.clients_per_gpu = 3
    assert derive_run_fingerprint(cfg) == direct


@pytest.mark.parametrize("failure", [None, "client", "server", "launch"])
def test_plus_clients_share_server_and_preserve_recovery(monkeypatch, tmp_path, failure):
    identity = EvaluationIdentity(42, 1, "test-protocol")
    task_file = tmp_path / "tasks.txt"
    task_file.write_text("libero_10,0\nlibero_10,1\n", encoding="utf-8")
    output = tmp_path / "output"
    calls = {"start": 0, "close": 0, "launches": [], "processes": []}
    worker_envs = {}

    class Pool:
        def __init__(self, **kwargs):
            calls["pool_config"] = kwargs

        def start(self):
            calls["start"] += 1

        def client_env(self, gpu_id):
            assert gpu_id == "4"
            return {"LIBERO_MODEL_SERVER_PORT": "8000", "LIBERO_MODEL_SERVER_AUTHKEY": "ab",
                    "CUDA_VISIBLE_DEVICES": ""}

        def check_health(self):
            if failure == "server":
                raise RuntimeError("model server exited")

        def close(self):
            calls["close"] += 1

    class Process:
        def __init__(self, env, failed=False):
            self.env, self.failed, self.terminated = env, failed, False

        def poll(self):
            if self.failed:
                return 1
            return 0 if Path(self.env["LIBERO_WORKER_STOP_FILE"]).exists() else None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

        def kill(self):
            self.terminated = True

    def popen(command, cwd, env, stdout, stderr, text):
        calls["launches"].append((command, env))
        if failure == "launch" and len(calls["launches"]) == 2:
            raise OSError("client launch failed")
        worker_id = env["LIBERO_WORKER_ID"]
        worker_envs[worker_id] = env
        fail_client = failure == "client" and len(calls["launches"]) == 1
        process = Process(env, fail_client)
        calls["processes"].append(process)
        task_id = int(worker_id.split("_")[1])
        if not fail_client and failure not in {"server", "launch"}:
            directory = output / "libero_10"
            directory.mkdir(parents=True, exist_ok=True)
            payload = {"task_suite": "libero_10", "task_id": task_id}
            payload.update(identity.expected_task_result_metadata("libero_10", task_id))
            (directory / f"gpu4_task{task_id}_results.json").write_text(json.dumps(payload))
            if len(list(directory.glob("*_results.json"))) == 2:
                Path(env["LIBERO_WORKER_STOP_FILE"]).write_text("done\n")
        return process

    def status(_directory, worker_id):
        failed = failure == "client" and worker_id == "4_0" and len(calls["launches"]) == 2
        return {"status": "failed" if failed else "idle",
                "message": "libero_10,0: failed" if failed else "waiting"}

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")
    monkeypatch.setenv("SERVER_PYTHON", "/model/bin/python")
    monkeypatch.setenv("CLIENT_PYTHON", "/sim/bin/python")
    monkeypatch.setenv("MONITORING_INTERVAL", "0")
    monkeypatch.setattr(manager, "ModelServerPool", Pool)
    monkeypatch.setattr(manager.subprocess, "Popen", popen)
    monkeypatch.setattr(manager, "read_worker_status", status)
    monkeypatch.setattr(manager, "summarize_libero_plus_results", lambda *_: None)
    arguments = dict(
        task_file=task_file, task_choice="libero_fasterwam_2cam224_1e-4", ckpt="checkpoint.pt",
        num_gpus=1, num_trials=1, output_dir=output, extra_overrides=["seed=42"],
        config_name="sim_libero_plus", classification_path=tmp_path / "classification.json",
        max_task_retries=2, max_worker_restarts=2, heartbeat_timeout_seconds=900,
        identity=identity, server_client=True, clients_per_gpu=2, max_tasks_per_gpu=7,
    )
    if failure in {"server", "launch"}:
        with pytest.raises((RuntimeError, OSError), match="exited|launch failed"):
            manager.run_evaluation(**arguments)
        assert all(process.terminated for process in calls["processes"])
        assert (output / ".worker_pool/pending_tasks.txt").read_text().strip()
    else:
        manager.run_evaluation(**arguments)
        for task_id in range(2):
            assert manager.task_result_exists(output, "libero_10", task_id, identity)
        assert len(calls["launches"]) == (3 if failure == "client" else 2)
    assert calls["start"] == calls["close"] == 1
    assert calls["pool_config"]["server_python"] == "/model/bin/python"
    assert calls["pool_config"]["gpu_ids"] == ["4"]
    assert calls["pool_config"]["config_name"] == "sim_libero_plus"
    assert set(worker_envs) == ({"4_0"} if failure == "launch" else {"4_0", "4_1"})
    for command, env in calls["launches"]:
        assert command[0] == "/sim/bin/python"
        assert command[1].endswith("eval_libero_plus_single.py")
        assert "gpu_id=4" in command
        assert env["LIBERO_MODEL_SERVER_PORT"] == "8000"
        assert env["CUDA_VISIBLE_DEVICES"] == ""
