"""Check imports and environment isolation without loading model weights."""

import argparse
import importlib
import importlib.abc
import os
from pathlib import Path
import sys


class BlockImports(importlib.abc.MetaPathFinder):
    def __init__(self, prefixes):
        self.prefixes = prefixes

    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == prefix or fullname.startswith(prefix + ".") for prefix in self.prefixes):
            raise AssertionError(f"Unexpected dependency in this environment: {fullname}")
        return None


CLIENT_BLOCKED_IMPORTS = (
    "fasterwam.models", "fasterwam.runtime", "fasterwam.trainer",
    "fasterwam.datasets.lerobot.robot_video_dataset", "fasterwam.datasets.lerobot.lerobot",
    "fasterwam.datasets.lerobot3", "transformers", "modelscope", "datasets",
    "deepspeed", "accelerate",
)


def check_latency_capture(benchmark):
    """Check capture imports and instantiate CPU preprocessing without a policy."""
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    modules = {
        "libero": "scripts.capture_libero_latency_samples",
        "libero-plus": "scripts.capture_libero_plus_latency_inputs",
        "robotwin": "experiments.robotwin.latency_capture",
    }
    importlib.import_module(modules[benchmark])
    if benchmark == "robotwin":
        importlib.import_module("experiments.robotwin.fasterwam_policy.deploy_policy")
    root = Path(__file__).resolve().parents[2]
    config = "sim_" + benchmark.replace("-", "_")
    with initialize_config_dir(config_dir=str(root / "configs"), version_base="1.3"):
        cfg = compose(config_name=config)
        instantiate(cfg.data.train.processor).eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["server", "client", "direct"])
    parser.add_argument("benchmark", nargs="?", default="")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "src"), str(root)]
    if args.mode == "server":
        sys.meta_path.insert(0, BlockImports(["libero", "robosuite", "mujoco", "sapien", "mplib"]))
    elif args.mode == "client":
        sys.meta_path.insert(0, BlockImports(CLIENT_BLOCKED_IMPORTS))
    if args.mode != "client":
        importlib.import_module("fasterwam.models.wan22.fasterwam")
        importlib.import_module("experiments.libero.libero_model_server")
        importlib.import_module("experiments.robotwin.fasterwam_policy.deploy_policy")
        importlib.import_module("scripts.benchmark_fasterwam_latency")
    if args.benchmark in {"libero", "libero-plus"}:
        os.environ["LIBERO_CONFIG_PATH"] = str(root / ".runtime" / args.benchmark / "config")
        os.environ.setdefault("MUJOCO_GL", "egl")
        importlib.import_module("experiments.libero.eval_libero_single")
        importlib.import_module("experiments.libero.run_libero_manager")
        if args.benchmark == "libero-plus":
            importlib.import_module("wand.image")
            importlib.import_module("experiments.libero.eval_libero_plus_single")
            importlib.import_module("experiments.libero.run_libero_plus_manager")
    elif args.benchmark == "robotwin":
        source = root / "third_party" / "RoboTwin"
        os.chdir(source)
        sys.path[:0] = [str(source), str(source / "script")]
        for module in ("sapien", "mplib", "pytorch3d.ops", "curobo", "eval_policy"):
            importlib.import_module(module)
    if args.benchmark:
        check_latency_capture(args.benchmark)
    print(f"Import check passed: {args.mode} {args.benchmark}".strip())


if __name__ == "__main__":
    main()
