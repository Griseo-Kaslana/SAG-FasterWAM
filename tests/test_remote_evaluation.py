"""Standalone servers and client configuration, without simulator assets or weights."""

import argparse
import os
from multiprocessing import AuthenticationError, Process
from multiprocessing.connection import Client
from pathlib import Path
import socket
import sys
import tempfile
import time
from unittest.mock import patch

import pytest

from experiments.libero.libero_remote_client import build_command, evaluation_metadata
from experiments.libero.libero_rpc import ModelServerPool, RemoteLiberoPolicy, _request, serve_model
from experiments.robotwin.robotwin_model_server import _parse_args
from experiments.robotwin.frozen_protocol import (
    rollout_observation, skip_intermediate_observations, validate_seed_list,
)


def echo(payload):
    return payload["task_description"]


def test_external_server_survives_client_pool_and_wrong_key():
    host = "127.0.0.2"
    with socket.socket() as probe:
        probe.bind((host, 0))
        port = probe.getsockname()[1]
    secret = "test-private-key"
    metadata = {"benchmark": "libero", "overrides": {"EVALUATION.action_infer_mode": "sag_residual"}}
    server = Process(target=serve_model, args=(echo,), kwargs={
        "host": host, "port": port, "authkey": secret.encode(), "metadata": metadata,
    })
    server.start()
    try:
        deadline = time.monotonic() + 10
        while True:
            try:
                with Client((host, port), authkey=secret.encode()) as connection:
                    assert _request(connection, "metadata") == metadata
                break
            except ConnectionRefusedError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
        with pytest.raises(AuthenticationError):
            Client((host, port), authkey=b"wrong-key")
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {
            "LIBERO_MODEL_SERVER_EXTERNAL": "1", "LIBERO_MODEL_SERVER_HOST": host,
            "LIBERO_MODEL_SERVER_PORT": str(port), "SAG_RPC_AUTHKEY": secret,
        }):
            pool = ModelServerPool(
                gpu_ids=["0"], config_name="sim_libero", task_choice="test", ckpt="unused",
                num_trials=1, output_dir=Path(temporary), extra_overrides=[],
                project_root=Path(temporary), server_python="must-not-launch",
            )
            with patch("experiments.libero.libero_rpc.subprocess.Popen") as popen:
                pool.start()
                popen.assert_not_called()
            with patch.dict(os.environ, pool.client_env("0")):
                client = RemoteLiberoPolicy(torch_dtype="bf16")
                try:
                    assert client.predict_action_chunk(obs={}, task_description="pick") == "pick"
                finally:
                    client.close()
            pool.close()
            assert server.is_alive()
            with Client((host, port), authkey=secret.encode()) as connection:
                assert _request(connection, "ping") == "pong"
    finally:
        server.terminate()
        server.join(timeout=5)
        if server.is_alive():
            server.kill()
            server.join()


@pytest.mark.parametrize("benchmark,backend", [("libero", "standard"), ("libero-plus", "plus")])
def test_remote_config_uses_server_method_and_preserves_client_task_selection(benchmark, backend):
    cfg = {"ckpt": "/server/weights.pt", "seed": 42, "mixed_precision": "bf16", "EVALUATION": {
        "libero_backend": backend, "action_infer_mode": "sag_coupling", "replan_steps": 10,
        "sag_coupling_replan_random_streams": backend == "plus",
        "dataset_stats_path": "/server/stats.json", "output_dir": "/server/output",
        "num_trials": 1, "sag_coupling_artifacts": "summary",
    }}
    metadata = evaluation_metadata(cfg)
    args = argparse.Namespace(benchmark=benchmark, workers=3, output_dir=None,
                              overrides=["EVALUATION.num_trials=7"])
    command = build_command(args, metadata)
    assert '++EVALUATION.action_infer_mode="sag_coupling"' in command
    assert "MULTIRUN.clients_per_gpu=3" in command
    assert "EVALUATION.num_trials=7" in command
    assert not any("dataset_stats_path" in token for token in command)
    assert not any("/server/output" in token for token in command)
    assert "sag_coupling" in next(token for token in command if token.startswith("EVALUATION.output_dir="))
    args.overrides = ["EVALUATION.action_infer_mode=base"]
    with pytest.raises(ValueError, match="controlled by the server"):
        build_command(args, metadata)
    args.overrides = []
    args.benchmark = "libero" if benchmark == "libero-plus" else "libero-plus"
    with pytest.raises(ValueError, match="Server is configured"):
        build_command(args, metadata)


def test_remote_resume_identity_tracks_server_only_settings(tmp_path):
    cfg = {"ckpt": "/server/weights.pt", "seed": 42, "mixed_precision": "bf16",
           "model": {"architecture": "original"}, "data": {},
           "EVALUATION": {"num_trials": 50, "dataset_stats_path": "/server/stats.json"}}
    original = evaluation_metadata(cfg)
    cfg["EVALUATION"]["dataset_stats_path"] = "/server/other-stats.json"
    changed = evaluation_metadata(cfg)
    assert original["model_fingerprint"] != changed["model_fingerprint"]
    # The simulator client only receives a digest, not server-local data paths.
    args = argparse.Namespace(benchmark="libero", workers=1, output_dir=tmp_path, overrides=[])
    command = build_command(args, changed)
    assert any(arg.startswith("++EVALUATION.server_model_fingerprint=") for arg in command)
    assert not any("other-stats.json" in arg for arg in command)
    args.overrides = ["+EVALUATION.server_model_fingerprint=fake"]
    with pytest.raises(ValueError, match="controlled by the server"):
        build_command(args, changed)


def test_robotwin_server_accepts_binding_address_and_forwards_policy_args():
    with patch.object(sys, "argv", ["server", "--host", "0.0.0.0", "--port", "9300",
                                    "--", "--config", "policy.yml", "--overrides",
                                    "--action_infer_mode", "sag_coupling"]):
        args = _parse_args()
    assert args.host == "0.0.0.0"
    assert args.port == 9300
    assert args.eval_args == ["--config", "policy.yml", "--overrides",
                              "--action_infer_mode", "sag_coupling"]


@pytest.mark.parametrize("setting,expected", [(True, 2), (False, 5), ("true", 2), ("false", 5)])
def test_robotwin_observation_schedule(setting, expected):
    class Environment:
        calls = 0

        def get_obs(self):
            self.calls += 1
            return {"frame": self.calls}

    environment = Environment()
    skip = skip_intermediate_observations({"skip_get_obs_within_replan": setting})
    for needs_action in [True, False, False, True, False]:
        observation = rollout_observation(environment, needs_action=needs_action, skip_intermediate=skip)
        assert (observation is not None) == (needs_action or not skip)
    assert environment.calls == expected


def test_robotwin_rejects_seeds_from_another_setting():
    frozen = {"task_name": "adjust_bottle", "task_config": "demo_clean",
              "instruction_type": "unseen", "seed_arg": 42}
    config = {"task_name": "adjust_bottle", "task_config": "demo_clean",
              "instruction_type": "unseen", "seed": 42}
    validate_seed_list(frozen, config)
    config["task_config"] = "demo_randomized"
    with pytest.raises(ValueError, match="task_config"):
        validate_seed_list(frozen, config)


@pytest.mark.parametrize("benchmark", ["libero", "libero-plus"])
@pytest.mark.parametrize("method", ["base", "sag_residual", "sag_coupling"])
def test_server_settings_compose_in_client_hydra_config(benchmark, method):
    hydra = pytest.importorskip("hydra")
    from hydra.core.hydra_config import HydraConfig
    from omegaconf import OmegaConf

    name = "sim_libero_plus" if benchmark == "libero-plus" else "sim_libero"
    root = Path(__file__).resolve().parents[1]
    with hydra.initialize_config_dir(version_base="1.3", config_dir=str(root / "configs")):
        server = hydra.compose(config_name=name, return_hydra_config=True, overrides=[
            "ckpt=/server/checkpoint.pt", f"EVALUATION.action_infer_mode={method}",
            "EVALUATION.output_dir=outputs/server", "seed=42",
        ])
        HydraConfig.instance().set_config(server)
        metadata = evaluation_metadata({
            "ckpt": server.ckpt, "seed": server.seed, "mixed_precision": server.mixed_precision,
            "EVALUATION": OmegaConf.to_container(server.EVALUATION, resolve=True),
        })
        args = argparse.Namespace(benchmark=benchmark, workers=2, output_dir=None, overrides=[])
        command = build_command(args, metadata)
        client = hydra.compose(config_name=name, overrides=command[4:])
        assert client.EVALUATION.action_infer_mode == method
        assert client.EVALUATION.replan_steps == server.EVALUATION.replan_steps == 10
        assert client.EVALUATION.num_trials == (1 if benchmark == "libero-plus" else 50)
        if benchmark == "libero-plus":
            assert client.MULTIRUN.task_sample_ratio == 0.15
            assert client.EVALUATION.sag_coupling_replan_random_streams
