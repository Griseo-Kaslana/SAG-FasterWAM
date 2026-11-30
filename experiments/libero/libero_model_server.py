"""One GPU-resident model serving action chunks to LIBERO rollout workers."""

from __future__ import annotations

import os
import sys
import argparse
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.libero import inference as single
from experiments.libero.libero_rpc import serve_model, server_authkey
from experiments.libero.libero_remote_client import evaluation_metadata
from fasterwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fasterwam.utils.pytorch_utils import set_global_seed


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_libero.yaml")
def main(cfg: DictConfig) -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    authkey = server_authkey()
    if cfg.ckpt is None:
        raise ValueError("ckpt must not be None")
    if bool(cfg.EVALUATION.get("latency_profile", False)):
        raise ValueError("Server-client LIBERO does not support latency_profile.")
    single._validate_visualize_future_video_cfg(cfg)
    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)

    model_device = single._resolve_eval_device(cfg)
    model_dtype = single._mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
    model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)
    single._load_model_checkpoint(model, str(cfg.ckpt))
    model = model.to(model_device).eval()

    stats = load_dataset_stats_from_json(str(single._resolve_dataset_stats_path(cfg)))
    processor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(stats)

    configured_horizon = cfg.EVALUATION.get("action_horizon")
    action_horizon = (
        int(cfg.data.train.num_frames) - 1
        if configured_horizon is None
        else int(configured_horizon)
    )
    if action_horizon <= 0:
        raise ValueError("EVALUATION.action_horizon must be positive")
    input_h, input_w = map(int, cfg.data.train.video_size)

    def predict(payload: dict):
        return single._predict_action_chunk(
            obs=payload["obs"],
            task_description=payload["task_description"],
            model=model,
            processor=processor,
            cfg=cfg,
            action_horizon=action_horizon,
            input_w=input_w,
            input_h=input_h,
            model_device=model_device,
            sag_coupling_process_noise_seed=payload.get("sag_coupling_process_noise_seed"),
            sag_coupling_acceptance_seed=payload.get("sag_coupling_acceptance_seed"),
            latency_metadata=None,
        )

    serve_model(
        predict,
        host=os.environ.get("LIBERO_MODEL_SERVER_HOST", "127.0.0.1"),
        port=int(os.environ.get("LIBERO_MODEL_SERVER_PORT", "8000")),
        authkey=authkey,
        metadata=evaluation_metadata({
            "ckpt": str(cfg.ckpt), "seed": cfg.get("seed"),
            "mixed_precision": str(cfg.get("mixed_precision", "bf16")),
            "model": OmegaConf.to_container(cfg.model, resolve=True),
            "data": OmegaConf.to_container(cfg.data, resolve=True),
            "EVALUATION": OmegaConf.to_container(cfg.EVALUATION, resolve=True),
        }),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--host", default=os.environ.get("LIBERO_MODEL_SERVER_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("LIBERO_MODEL_SERVER_PORT", "8000")))
    address, remaining = parser.parse_known_args()
    os.environ["LIBERO_MODEL_SERVER_HOST"] = address.host
    os.environ["LIBERO_MODEL_SERVER_PORT"] = str(address.port)
    sys.argv = [sys.argv[0], *remaining]
    main()
