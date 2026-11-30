"""Run LIBERO or LIBERO-Plus against an independently started model server."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from multiprocessing.connection import Client

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.libero.libero_rpc import _request, server_authkey


def evaluation_metadata(cfg: dict) -> dict:
    """Send inference settings, leaving simulator paths and task selection local."""
    evaluation = cfg["EVALUATION"]
    backend = evaluation.get("libero_backend", "standard")
    benchmark = "libero-plus" if backend == "plus" else "libero"
    keys = {
        "action_infer_mode", "action_horizon", "replan_steps", "num_inference_steps",
        "sigma_shift", "text_cfg_scale", "negative_prompt", "rand_device", "tiled",
        "compile_action_infer", "binarize_gripper", "use_action_ensembler",
        "visualize_future_video",
    }
    overrides = {key: cfg[key] for key in ("ckpt", "seed", "mixed_precision") if key in cfg}
    overrides.update({
        f"EVALUATION.{key}": value for key, value in evaluation.items()
        if key in keys or (key.startswith("sag_") and not key.endswith("_artifacts"))
    })
    metadata = {"benchmark": benchmark, "overrides": overrides}
    if backend == "standard":
        from omegaconf import OmegaConf
        from experiments.libero.evaluation_results import EvaluationIdentity

        metadata["model_fingerprint"] = EvaluationIdentity.from_config(OmegaConf.create(cfg)).fingerprint
    else:
        from experiments.libero.libero_plus_seeding import derive_run_fingerprint

        metadata["model_fingerprint"] = derive_run_fingerprint(cfg)
    return metadata


def build_command(args, metadata: dict) -> list[str]:
    if metadata["benchmark"] != args.benchmark:
        raise ValueError(f"Server is configured for {metadata['benchmark']}, not {args.benchmark}.")
    plus = args.benchmark == "libero-plus"
    script = "run_libero_plus_manager.py" if plus else "run_libero_manager.py"
    config = "sim_libero_plus" if plus else "sim_libero"
    settings = dict(metadata["overrides"])
    signature_key = "EVALUATION.server_model_fingerprint"
    if "model_fingerprint" in metadata:
        settings[signature_key] = metadata["model_fingerprint"]
    method = settings.get("EVALUATION.action_infer_mode", "base")
    if method == "idm":
        method = "base"
    output_dir = args.output_dir or f"outputs/{args.benchmark}/server-client/{method}"
    reserved = {*settings, "task", "MULTIRUN.server_client", "MULTIRUN.num_gpus",
                "MULTIRUN.clients_per_gpu", "EVALUATION.output_dir"}
    for override in args.overrides:
        key = override.split("=", 1)[0].lstrip("+~")
        if key in reserved or key.startswith(("model.", "data.")):
            raise ValueError(f"{key} is controlled by the server or a dedicated client option.")
    return [
        sys.executable, str(PROJECT_ROOT / "experiments/libero" / script),
        "--config-name", config, "task=libero_fasterwam_2cam224_1e-4",
        # Server overrides may include optional keys absent from the client defaults.
        *(f"++{key}={json.dumps(value)}" for key, value in settings.items()),
        "MULTIRUN.server_client=true", "MULTIRUN.num_gpus=1",
        f"MULTIRUN.clients_per_gpu={args.workers}",
        f"EVALUATION.output_dir={json.dumps(str(Path(output_dir).resolve()))}",
        *args.overrides,
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("libero", "libero-plus"), required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output-dir", help="Defaults to outputs/<benchmark>/server-client/<method>")
    parser.add_argument("overrides", nargs="*", help="Task selection and other Hydra overrides")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    authkey = server_authkey()
    with Client((args.host, args.port), authkey=authkey) as connection:
        metadata = _request(connection, "metadata")
    command = build_command(args, metadata)
    environment = os.environ.copy()
    environment.update(
        LIBERO_MODEL_SERVER_EXTERNAL="1", LIBERO_MODEL_SERVER_HOST=args.host,
        LIBERO_MODEL_SERVER_PORT=str(args.port), LIBERO_MODEL_SERVER_AUTHKEY=authkey.hex(),
        CLIENT_PYTHON=sys.executable,
    )
    # The manager allocates simulator workers, not local model GPUs.
    environment.pop("CUDA_VISIBLE_DEVICES", None)
    raise SystemExit(subprocess.call(command, cwd=PROJECT_ROOT, env=environment))


if __name__ == "__main__":
    main()
