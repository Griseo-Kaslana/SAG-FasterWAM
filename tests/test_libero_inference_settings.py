"""Exercise documented sampling overrides through direct and remote configuration."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from experiments.libero import inference
from experiments.libero.libero_remote_client import build_command, evaluation_metadata


@pytest.mark.parametrize("benchmark", ["libero", "libero-plus"])
@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("last_step", ["default", "null", "0.01"])
def test_last_step_lambda_reaches_model(benchmark, remote, last_step, monkeypatch):
    name = "sim_libero_plus" if benchmark == "libero-plus" else "sim_libero"
    overrides = ["ckpt=/server/model.pt", "EVALUATION.output_dir=outputs/test",
                 "EVALUATION.action_infer_mode=sag_coupling"]
    if last_step != "default":
        overrides.append(f"++EVALUATION.sag_coupling_lambda_last_step={last_step}")
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(version_base="1.3", config_dir=str(root / "configs")):
        cfg = compose(config_name=name, overrides=overrides)
        if remote:
            metadata = evaluation_metadata({
                "ckpt": cfg.ckpt, "seed": cfg.seed, "mixed_precision": cfg.mixed_precision,
                "EVALUATION": OmegaConf.to_container(cfg.EVALUATION, resolve=True),
            })
            args = argparse.Namespace(benchmark=benchmark, workers=2, output_dir=None, overrides=[])
            client = compose(config_name=name, overrides=build_command(args, metadata)[4:])
            assert client.EVALUATION.get("sag_coupling_lambda_last_step") == cfg.EVALUATION.get(
                "sag_coupling_lambda_last_step"
            )

    received = []

    def infer_action(*, sag_coupling_lambda_last_step="not passed", **kwargs):
        received.append(sag_coupling_lambda_last_step)
        return {"action": torch.zeros(1, 2, 7)}

    monkeypatch.setattr(inference, "_obs_to_model_input", lambda *args, **kwargs: (
        torch.zeros(1, 3, 16, 16), torch.zeros(1, 8), {},
    ))
    monkeypatch.setattr(inference, "_denormalize_action", lambda *args: np.zeros((1, 2, 7)))
    inference._predict_action_chunk(
        {}, "test task", SimpleNamespace(torch_dtype=torch.float32, infer_action_one_pass_future_cache=infer_action),
        None, cfg, action_horizon=2, input_w=16, input_h=16, model_device="cpu",
    )
    assert received == [0.01 if last_step == "0.01" else None]
