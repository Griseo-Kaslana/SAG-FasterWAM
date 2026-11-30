from __future__ import annotations

import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

from experiments.libero import eval_libero_plus_single as plus_worker
from experiments.libero import run_libero_plus_manager as plus_manager
from experiments.libero.libero_plus_seeding import (
    derive_run_fingerprint,
)
from fasterwam.utils.pytorch_utils import set_global_seed


def _identity() -> "plus_manager.EvaluationIdentity":
    return plus_manager.EvaluationIdentity(
        base_seed=42,
        num_trials=1,
        run_fingerprint="test-run-fingerprint",
    )


def _result_payload(identity: "plus_manager.EvaluationIdentity", suite_name: str, task_id: int) -> str:
    import json

    payload = {
        "task_suite": suite_name,
        "task_id": task_id,
        "task_id_is_zero_based": True,
    }
    payload.update(plus_manager.expected_task_result_metadata(identity, suite_name, task_id))
    return json.dumps(payload)


def test_plus_metadata_records_upstream_seeding_without_per_episode_hashes() -> None:
    metadata = _identity().expected_task_result_metadata('libero_10', 1488)
    protocol = metadata['evaluation_seed_protocol']
    assert protocol['environment_seed'] == protocol['base_seed'] == 42
    assert protocol['reseed_each_episode'] is False
    assert 'episode_seeds' not in protocol


def test_plus_resume_rejects_the_previous_hashed_seed_protocol(tmp_path) -> None:
    import json
    import pytest

    identity = _identity()
    payload = json.loads(_result_payload(identity, 'libero_10', 0))
    payload['evaluation_seed_protocol'] = {
        'name': 'libero-plus-task-trial-v1', 'base_seed': 42,
        'episode_seeds': [1689410653],
    }
    directory = tmp_path / 'libero_10'
    directory.mkdir()
    (directory / 'gpu0_task0_results.json').write_text(json.dumps(payload))
    assert not plus_manager.task_result_exists(tmp_path, 'libero_10', 0, identity)
    with pytest.raises(ValueError, match='incompatible result'):
        plus_manager.validate_existing_results(tmp_path, [('libero_10', 0)], identity)


def test_plus_run_fingerprint_ignores_dynamic_output_paths() -> None:
    first = OmegaConf.create(
        {
            "output_dir": "./runs/train/2026-10-06_00-08-51",
            "ckpt": "checkpoint.pt",
            "seed": 42,
            "EVALUATION": {
                "output_dir": "results/manager",
                "latency_output_dir": "latency/manager",
                "task_suite_name": "libero_10",
                "task_id": 0,
                "num_inference_steps": 10,
                "action_infer_mode": "idm",
                "sag_residual_window_size": 2,
                "sag_residual_threshold": 0.0,
            },
            "MULTIRUN": {"num_gpus": 2},
            "gpu_id": 0,
        }
    )
    second = OmegaConf.create(
        {
            **OmegaConf.to_container(first, resolve=True),
            "output_dir": "./runs/train/2026-10-06_00-09-02",
            "EVALUATION": {
                **OmegaConf.to_container(first.EVALUATION, resolve=True),
                "output_dir": "results/worker",
                "latency_output_dir": "latency/worker",
                "task_suite_name": "libero_goal",
                "task_id": 1488,
            },
            "MULTIRUN": {"num_gpus": 8},
            "gpu_id": 7,
        }
    )

    assert derive_run_fingerprint(first) == derive_run_fingerprint(second)


def test_plus_run_fingerprint_changes_with_evaluation_semantics() -> None:
    base = OmegaConf.create(
        {
            "ckpt": "checkpoint.pt",
            "seed": 42,
            "mixed_precision": "bf16",
            "model": {"_target_": "fasterwam.runtime.create_fasterwam"},
            "data": {"train": {"num_frames": 33}},
            "EVALUATION": {
                "num_inference_steps": 10,
                "action_infer_mode": "sag_residual",
                "sag_residual_window_size": 4,
                "sag_residual_threshold": 0.05,
            },
        }
    )
    baseline = derive_run_fingerprint(base)

    for dot_path, value in (
        ("ckpt", "other.pt"),
        ("EVALUATION.num_inference_steps", 8),
        ("EVALUATION.action_infer_mode", "idm"),
        ("EVALUATION.sag_residual_window_size", 8),
        ("EVALUATION.sag_residual_threshold", 0.03),
    ):
        changed = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
        OmegaConf.update(changed, dot_path, value)
        assert derive_run_fingerprint(changed) != baseline


def test_plus_worker_preserves_upstream_rng_stream_across_episodes(monkeypatch) -> None:
    env_seed_calls: list[int] = []

    class FakeEnv:
        def seed(self, seed: int) -> None:
            env_seed_calls.append(seed)

    def fake_episode(**kwargs):
        return random.random(), float(np.random.random()), float(torch.rand(()))

    monkeypatch.setattr(plus_worker, "_ORIGINAL_RUN_SINGLE_EPISODE", fake_episode)
    heartbeat_calls: list[tuple[Path, str, str, str]] = []
    monkeypatch.setattr(
        plus_worker._base,
        "write_worker_status",
        lambda status_dir, worker_id, status, message: heartbeat_calls.append(
            (status_dir, worker_id, status, message)
        ),
    )
    monkeypatch.setenv("LIBERO_WORKER_MODE", "1")
    monkeypatch.setenv("LIBERO_WORKER_ID", "gpu7")
    monkeypatch.setenv("LIBERO_WORKER_STATUS_DIR", "/tmp/plus-status")
    cfg = OmegaConf.create(
        {
            "seed": 42,
            "EVALUATION": {
                "task_suite_name": "libero_10",
                "task_id": 1488,
            },
        }
    )

    set_global_seed(42)
    expected = [fake_episode(), fake_episode()]
    set_global_seed(42)
    actual = [plus_worker.run_single_episode_with_heartbeat(
        env=FakeEnv(), cfg=cfg, episode_idx=index) for index in range(2)]
    assert actual == expected
    assert env_seed_calls == []
    assert heartbeat_calls == [
        (Path("/tmp/plus-status"), "gpu7", "running", f"libero_10,1488: episode={index}")
        for index in range(2)
    ]


def test_plus_worker_heartbeats_during_a_long_episode(monkeypatch) -> None:
    heartbeat_calls: list[float] = []

    class FakeEnv:
        def seed(self, seed: int) -> None:
            pass

    def slow_episode(**kwargs):
        time.sleep(0.08)
        return "episode-result"

    monkeypatch.setattr(plus_worker, "_ORIGINAL_RUN_SINGLE_EPISODE", slow_episode)
    monkeypatch.setattr(
        plus_worker._base,
        "write_worker_status",
        lambda *args: heartbeat_calls.append(time.monotonic()),
    )
    monkeypatch.setenv("LIBERO_WORKER_MODE", "1")
    monkeypatch.setenv("LIBERO_WORKER_ID", "0")
    monkeypatch.setenv("LIBERO_WORKER_STATUS_DIR", "/tmp/plus-status")
    monkeypatch.setenv("LIBERO_PLUS_HEARTBEAT_INTERVAL_SECONDS", "0.01")
    cfg = OmegaConf.create(
        {
            "seed": 42,
            "EVALUATION": {
                "task_suite_name": "libero_10",
                "task_id": 1488,
            },
        }
    )

    result = plus_worker.run_single_episode_with_heartbeat(
        env=FakeEnv(),
        cfg=cfg,
        episode_idx=0,
    )

    assert result == "episode-result"
    assert len(heartbeat_calls) >= 3


def test_plus_resume_queue_rejects_a_legacy_result_without_plus_metadata(tmp_path) -> None:
    output_dir = tmp_path / "result"
    result_dir = output_dir / "libero_10"
    result_dir.mkdir(parents=True)
    (result_dir / "gpu0_task1_results.json").write_text("{}\n")

    pending = plus_manager.build_pending_task_lines(
        output_dir,
        [("libero_10", 0), ("libero_10", 1), ("libero_10", 2)],
        _identity(),
    )

    assert pending == ["libero_10,0", "libero_10,1", "libero_10,2"]


def test_plus_manager_rejects_an_output_directory_with_legacy_results(tmp_path) -> None:
    output_dir = tmp_path / "output"
    result_dir = output_dir / "libero_10"
    result_dir.mkdir(parents=True)
    (result_dir / "gpu0_task0_results.json").write_text("{}\n")

    try:
        plus_manager.validate_existing_results(output_dir, [("libero_10", 0)], _identity())
    except ValueError as exc:
        assert "result file" in str(exc)
    else:
        raise AssertionError("A legacy result file must reject the output directory before workers start.")


def test_plus_manager_rejects_results_outside_the_current_task_manifest(tmp_path) -> None:
    output_dir = tmp_path / "output"
    result_dir = output_dir / "libero_10"
    result_dir.mkdir(parents=True)
    identity = _identity()
    (result_dir / "gpu0_task1_results.json").write_text(
        _result_payload(identity, "libero_10", 1), encoding="utf-8"
    )

    try:
        plus_manager.validate_existing_results(output_dir, [("libero_10", 0)], identity)
    except ValueError as exc:
        assert "current task manifest" in str(exc)
    else:
        raise AssertionError("Results outside the current task manifest must reject resume.")


def test_plus_resume_queue_skips_only_a_result_with_matching_identity(tmp_path) -> None:
    output_dir = tmp_path / "result"
    result_dir = output_dir / "libero_10"
    result_dir.mkdir(parents=True)
    identity = _identity()
    (result_dir / "gpu0_task1_results.json").write_text(
        _result_payload(identity, "libero_10", 1), encoding="utf-8"
    )

    pending = plus_manager.build_pending_task_lines(
        output_dir,
        [("libero_10", 0), ("libero_10", 1), ("libero_10", 2)],
        identity,
    )

    assert pending == ["libero_10,0", "libero_10,2"]


def test_plus_discards_a_stale_pending_task_after_its_result_is_written(tmp_path) -> None:
    output_dir = tmp_path / "result"
    result_dir = output_dir / "libero_10"
    result_dir.mkdir(parents=True)
    identity = _identity()
    (result_dir / "gpu0_task1_results.json").write_text(
        _result_payload(identity, "libero_10", 1), encoding="utf-8"
    )
    worker_dir = output_dir / ".worker_pool"
    worker_dir.mkdir()
    pending_file = worker_dir / "pending_tasks.txt"
    pending_file.write_text("libero_10,0\nlibero_10,1\n")

    pending = plus_manager.discard_completed_pending_tasks(
        output_dir,
        pending_file,
        worker_dir / "pending_tasks.lock",
        identity,
    )

    assert pending == 1
    assert pending_file.read_text() == "libero_10,0\n"


def test_plus_retries_a_task_only_for_the_configured_budget() -> None:
    failures: dict[tuple[str, int], int] = {}
    task = ("libero_10", 1488)

    assert plus_manager.register_task_failure(failures, task, max_task_retries=2) is True
    assert plus_manager.register_task_failure(failures, task, max_task_retries=2) is True
    assert plus_manager.register_task_failure(failures, task, max_task_retries=2) is False
    assert failures == {task: 3}


def test_plus_retry_ledger_preserves_task_retry_budget_across_manager_restarts(tmp_path) -> None:
    ledger_path = tmp_path / "retry_ledger.json"
    identity = _identity()
    task = ("libero_10", 1488)

    failures = plus_manager.load_retry_ledger(ledger_path, identity)
    assert plus_manager.register_task_failure(failures, task, max_task_retries=2) is True
    plus_manager.save_retry_ledger(
        ledger_path,
        identity,
        failures,
        task=task,
        reason="worker exited",
    )

    resumed_failures = plus_manager.load_retry_ledger(ledger_path, identity)
    assert plus_manager.register_task_failure(resumed_failures, task, max_task_retries=2) is True
    assert plus_manager.register_task_failure(resumed_failures, task, max_task_retries=2) is False


def test_plus_worker_liveness_covers_startup_and_idle_queue_stalls() -> None:
    origin = 1_000_000_000.0
    assert plus_manager.worker_liveness_failure(
        None,
        now=origin + 901.0,
        launched_at=origin,
        startup_timeout_seconds=900,
        heartbeat_timeout_seconds=900,
    ) == "startup timeout after 900s"

    idle = {
        "status": "idle",
        "message": "model loaded",
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(origin)),
    }
    assert plus_manager.worker_liveness_failure(
        idle,
        now=origin + 901.0,
        launched_at=origin,
        startup_timeout_seconds=900,
        heartbeat_timeout_seconds=900,
        pending_tasks=True,
    ) == "idle timeout with pending tasks after 900s"
    assert plus_manager.worker_liveness_failure(
        idle,
        now=origin + 901.0,
        launched_at=origin,
        startup_timeout_seconds=900,
        heartbeat_timeout_seconds=900,
        pending_tasks=False,
    ) is None

    task_setup = {
        "status": "running",
        "message": "libero_10,9",
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(origin)),
    }
    assert plus_manager.worker_liveness_failure(
        task_setup,
        now=origin + 9.0,
        launched_at=origin,
        startup_timeout_seconds=900,
        heartbeat_timeout_seconds=8,
    ) is None
    assert plus_manager.worker_liveness_failure(
        task_setup,
        now=origin + 901.0,
        launched_at=origin,
        startup_timeout_seconds=900,
        heartbeat_timeout_seconds=8,
    ) == "task setup timeout after 900s"

    episode = {
        "status": "running",
        "message": "libero_10,9: episode=0",
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(origin)),
    }
    assert plus_manager.worker_liveness_failure(
        episode,
        now=origin + 9.0,
        launched_at=origin,
        startup_timeout_seconds=900,
        heartbeat_timeout_seconds=8,
    ) == "heartbeat timeout after 8s"


def test_plus_manager_treats_an_old_running_heartbeat_as_a_failed_task(monkeypatch, tmp_path) -> None:
    source_task_file = tmp_path / "tasks.txt"
    source_task_file.write_text("libero_10,0\n")
    output_dir = tmp_path / "output"
    identity = _identity()
    launches = []

    class FakeProcess:
        def __init__(self, returncode: int | None) -> None:
            self.returncode = returncode
            self.terminated = False

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout=None) -> int:
            return 0

        def kill(self) -> None:
            self.terminated = True

    def fake_popen(cmd, cwd, env, stdout, stderr, text):
        launches.append((cmd, env))
        if len(launches) == 2:
            result_dir = output_dir / "libero_10"
            result_dir.mkdir(parents=True, exist_ok=True)
            (result_dir / "gpu0_task0_results.json").write_text(
                _result_payload(identity, "libero_10", 0), encoding="utf-8"
            )
            Path(env["LIBERO_WORKER_STOP_FILE"]).write_text("done\n")
            return FakeProcess(0)
        return FakeProcess(None)

    monkeypatch.setattr(plus_manager.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        plus_manager,
        "read_worker_status",
        lambda *_: {
            "status": "running",
            "message": "libero_10,0: episode=7",
            "updated_at": "2000-01-01 00:00:00",
        },
    )
    monkeypatch.setattr(plus_manager, "summarize_libero_plus_results", lambda *args: None)
    monkeypatch.setattr(plus_manager.time, "sleep", lambda _: None)

    plus_manager.run_evaluation(
        task_file=source_task_file,
        task_choice="libero_fasterwam_2cam224_1e-4",
        ckpt="checkpoint.pt",
        num_gpus=1,
        num_trials=1,
        output_dir=output_dir,
        extra_overrides=[],
        config_name="sim_libero_plus",
        classification_path=tmp_path / "classification.json",
        max_task_retries=2,
        max_worker_restarts=2,
        heartbeat_timeout_seconds=1,
        identity=identity,
    )

    assert len(launches) == 2
    assert launches[0][0]


def test_plus_manager_restarts_a_stale_worker_after_a_compatible_result_is_written(
    monkeypatch, tmp_path
) -> None:
    source_task_file = tmp_path / "tasks.txt"
    source_task_file.write_text("libero_10,0\n")
    output_dir = tmp_path / "output"
    identity = _identity()
    launches = []

    class FakeProcess:
        def __init__(self, returncode: int | None) -> None:
            self.returncode = returncode

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            pass

        def wait(self, timeout=None) -> int:
            return 0

        def kill(self) -> None:
            pass

    def fake_popen(cmd, cwd, env, stdout, stderr, text):
        launches.append((cmd, env))
        result_dir = output_dir / "libero_10"
        result_dir.mkdir(parents=True, exist_ok=True)
        (result_dir / "gpu0_task0_results.json").write_text(
            _result_payload(identity, "libero_10", 0), encoding="utf-8"
        )
        if len(launches) == 2:
            Path(env["LIBERO_WORKER_STOP_FILE"]).write_text("done\n")
            return FakeProcess(0)
        return FakeProcess(None)

    monkeypatch.setattr(plus_manager.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        plus_manager,
        "read_worker_status",
        lambda *_: {
            "status": "running",
            "message": "libero_10,0: episode=7",
            "updated_at": "2000-01-01 00:00:00",
        },
    )
    monkeypatch.setattr(plus_manager, "summarize_libero_plus_results", lambda *args: None)
    monkeypatch.setattr(plus_manager.time, "sleep", lambda _: None)

    plus_manager.run_evaluation(
        task_file=source_task_file,
        task_choice="libero_fasterwam_2cam224_1e-4",
        ckpt="checkpoint.pt",
        num_gpus=1,
        num_trials=1,
        output_dir=output_dir,
        extra_overrides=[],
        config_name="sim_libero_plus",
        classification_path=tmp_path / "classification.json",
        max_task_retries=2,
        max_worker_restarts=2,
        heartbeat_timeout_seconds=1,
        identity=identity,
    )

    assert len(launches) == 2


def test_plus_manager_recovers_failed_worker_status_task() -> None:
    status = SimpleNamespace(
        status="failed",
        message="libero_10,1488: RuntimeError('temporary failure')",
    )

    assert plus_manager.task_from_worker_status(vars(status)) == ("libero_10", 1488)


def test_plus_manager_requeues_a_failed_task_and_finishes_on_the_retry(monkeypatch, tmp_path) -> None:
    source_task_file = tmp_path / "tasks.txt"
    source_task_file.write_text("libero_10,0\n")
    output_dir = tmp_path / "output"
    launches = []
    summaries = []

    class FakeProcess:
        def __init__(self, returncode: int) -> None:
            self.returncode = returncode

        def poll(self) -> int:
            return self.returncode

        def terminate(self) -> None:
            pass

        def wait(self, timeout=None) -> int:
            return self.returncode

        def kill(self) -> None:
            pass

    def fake_popen(cmd, cwd, env, stdout, stderr, text):
        launches.append((cmd, env))
        if len(launches) == 2:
            result_dir = output_dir / "libero_10"
            result_dir.mkdir(parents=True, exist_ok=True)
            (result_dir / "gpu0_task0_results.json").write_text(
                _result_payload(_identity(), "libero_10", 0), encoding="utf-8"
            )
            Path(env["LIBERO_WORKER_STOP_FILE"]).write_text("done\n")
            return FakeProcess(0)
        return FakeProcess(1)

    monkeypatch.setattr(plus_manager.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        plus_manager,
        "read_worker_status",
        lambda *_: {"status": "failed", "message": "libero_10,0: RuntimeError('transient')"},
    )
    monkeypatch.setattr(plus_manager, "summarize_libero_plus_results", lambda *args: summaries.append(args))
    monkeypatch.setattr(plus_manager.time, "sleep", lambda _: None)

    plus_manager.run_evaluation(
        task_file=source_task_file,
        task_choice="libero_fasterwam_2cam224_1e-4",
        ckpt="checkpoint.pt",
        num_gpus=1,
        num_trials=1,
        output_dir=output_dir,
        extra_overrides=[],
        config_name="sim_libero_plus",
        classification_path=tmp_path / "classification.json",
        max_task_retries=2,
        max_worker_restarts=2,
        heartbeat_timeout_seconds=300,
        identity=_identity(),
    )

    assert len(launches) == 2
    assert summaries


def test_plus_manager_clears_predecessor_status_before_replacement_launch(
    monkeypatch, tmp_path
) -> None:
    source_task_file = tmp_path / "tasks.txt"
    source_task_file.write_text("libero_10,0\n")
    output_dir = tmp_path / "output"
    launches = []

    class FakeProcess:
        def __init__(self, returncode: int | None) -> None:
            self.returncode = returncode

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.returncode = -15

        def wait(self, timeout=None) -> int:
            return int(self.returncode or 0)

        def kill(self) -> None:
            self.returncode = -9

    def fake_popen(cmd, cwd, env, stdout, stderr, text):
        launches.append((cmd, env))
        status_file = Path(env["LIBERO_WORKER_STATUS_DIR"]) / "worker_0.json"
        if len(launches) == 1:
            status_file.write_text(
                '{"status":"running","message":"libero_10,0: episode=0",'
                '"updated_at":"2000-01-01 00:00:00"}',
                encoding="utf-8",
            )
            return FakeProcess(None)

        assert not status_file.exists(), "replacement inherited its predecessor's stale status"
        result_dir = output_dir / "libero_10"
        result_dir.mkdir(parents=True, exist_ok=True)
        (result_dir / "gpu0_task0_results.json").write_text(
            _result_payload(_identity(), "libero_10", 0), encoding="utf-8"
        )
        Path(env["LIBERO_WORKER_STOP_FILE"]).write_text("done\n")
        return FakeProcess(0)

    monkeypatch.setattr(plus_manager.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(plus_manager, "summarize_libero_plus_results", lambda *args: None)
    monkeypatch.setattr(plus_manager.time, "sleep", lambda _: None)

    plus_manager.run_evaluation(
        task_file=source_task_file,
        task_choice="libero_fasterwam_2cam224_1e-4",
        ckpt="checkpoint.pt",
        num_gpus=1,
        num_trials=1,
        output_dir=output_dir,
        extra_overrides=[],
        config_name="sim_libero_plus",
        classification_path=tmp_path / "classification.json",
        max_task_retries=2,
        max_worker_restarts=2,
        heartbeat_timeout_seconds=1,
        identity=_identity(),
    )

    assert len(launches) == 2


def test_plus_manager_finishes_other_tasks_before_reporting_an_exhausted_task(
    monkeypatch, tmp_path
) -> None:
    source_task_file = tmp_path / "tasks.txt"
    source_task_file.write_text("libero_10,0\nlibero_10,1\n")
    output_dir = tmp_path / "output"
    launches = []

    class FakeProcess:
        def __init__(self, returncode: int) -> None:
            self.returncode = returncode

        def poll(self) -> int:
            return self.returncode

        def terminate(self) -> None:
            pass

        def wait(self, timeout=None) -> int:
            return self.returncode

        def kill(self) -> None:
            pass

    def fake_popen(cmd, cwd, env, stdout, stderr, text):
        launches.append((cmd, env))
        pending_file = Path(env["LIBERO_WORKER_PENDING_FILE"])
        status_file = Path(env["LIBERO_WORKER_STATUS_DIR"]) / "worker_0.json"
        if len(launches) == 1:
            pending_file.write_text("libero_10,1\n", encoding="utf-8")
            status_file.write_text(
                '{"status":"failed","message":"libero_10,0: RuntimeError",'
                '"updated_at":"2026-10-06 00:00:00"}',
                encoding="utf-8",
            )
            return FakeProcess(1)

        pending_file.write_text("", encoding="utf-8")
        result_dir = output_dir / "libero_10"
        result_dir.mkdir(parents=True, exist_ok=True)
        (result_dir / "gpu0_task1_results.json").write_text(
            _result_payload(_identity(), "libero_10", 1), encoding="utf-8"
        )
        status_file.write_text(
            '{"status":"idle","message":"waiting for tasks",'
            '"updated_at":"2026-10-06 00:00:01"}',
            encoding="utf-8",
        )
        Path(env["LIBERO_WORKER_STOP_FILE"]).write_text("done\n")
        return FakeProcess(0)

    monkeypatch.setattr(plus_manager.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(plus_manager.time, "sleep", lambda _: None)

    try:
        plus_manager.run_evaluation(
            task_file=source_task_file,
            task_choice="libero_fasterwam_2cam224_1e-4",
            ckpt="checkpoint.pt",
            num_gpus=1,
            num_trials=1,
            output_dir=output_dir,
            extra_overrides=[],
            config_name="sim_libero_plus",
            classification_path=tmp_path / "classification.json",
            max_task_retries=0,
            max_worker_restarts=2,
            heartbeat_timeout_seconds=300,
            identity=_identity(),
        )
    except RuntimeError as exc:
        assert "libero_10,0" in str(exc)
    else:
        raise AssertionError("The exhausted task must still make the final evaluation incomplete.")

    assert len(launches) == 2
    assert (output_dir / "libero_10" / "gpu0_task1_results.json").is_file()
    assert (output_dir / ".worker_pool" / "unresolved_tasks.json").is_file()


def test_plus_manager_keeps_a_healthy_gpu_after_another_gpu_is_disabled(
    monkeypatch, tmp_path
) -> None:
    source_task_file = tmp_path / "tasks.txt"
    source_task_file.write_text("libero_10,0\n")
    output_dir = tmp_path / "output"
    summaries = []

    class FakeProcess:
        def __init__(self, returncode: int) -> None:
            self.returncode = returncode

        def poll(self) -> int:
            return self.returncode

        def terminate(self) -> None:
            pass

        def wait(self, timeout=None) -> int:
            return self.returncode

        def kill(self) -> None:
            pass

    def fake_popen(cmd, cwd, env, stdout, stderr, text):
        if env["LIBERO_WORKER_ID"] == "0":
            return FakeProcess(1)

        Path(env["LIBERO_WORKER_PENDING_FILE"]).write_text("", encoding="utf-8")
        result_dir = output_dir / "libero_10"
        result_dir.mkdir(parents=True, exist_ok=True)
        (result_dir / "gpu1_task0_results.json").write_text(
            _result_payload(_identity(), "libero_10", 0), encoding="utf-8"
        )
        status_file = Path(env["LIBERO_WORKER_STATUS_DIR"]) / "worker_1.json"
        status_file.write_text(
            '{"status":"idle","message":"waiting for tasks",'
            '"updated_at":"2026-10-06 00:00:00"}',
            encoding="utf-8",
        )
        Path(env["LIBERO_WORKER_STOP_FILE"]).write_text("done\n")
        return FakeProcess(0)

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(plus_manager.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        plus_manager,
        "summarize_libero_plus_results",
        lambda *args: summaries.append(args),
    )
    monkeypatch.setattr(plus_manager.time, "sleep", lambda _: None)

    plus_manager.run_evaluation(
        task_file=source_task_file,
        task_choice="libero_fasterwam_2cam224_1e-4",
        ckpt="checkpoint.pt",
        num_gpus=2,
        num_trials=1,
        output_dir=output_dir,
        extra_overrides=[],
        config_name="sim_libero_plus",
        classification_path=tmp_path / "classification.json",
        max_task_retries=2,
        max_worker_restarts=0,
        heartbeat_timeout_seconds=300,
        identity=_identity(),
    )

    assert summaries
    assert (output_dir / "libero_10" / "gpu1_task0_results.json").is_file()
