"""Model and rollout identities for safe RoboTwin resume."""

import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf

from experiments.evaluation_identity import file_identity
from experiments.robotwin.policy_config import apply_model_overrides, compose_sim_config, resolve_policy_options


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def policy_identity(config):
    # Task selection and output locations do not change the loaded policy.
    runtime_keys = {"task_name", "task_config", "eval_num_episodes", "eval_output_dir",
                    "device", "timing_enabled", "instruction_type", "skip_get_obs_within_replan"}
    policy = {key: value for key, value in config.items() if key not in runtime_keys}
    files = {key: file_identity(config.get(key), hash_content=(key != "ckpt_setting"))
             for key in ("ckpt_setting", "dataset_stats_path", "sim_cfg_path")}
    cfg = compose_sim_config(config.get("sim_cfg_path"), config.get("sim_cfg_name"),
                             config.get("sim_task"))
    apply_model_overrides(config, cfg)
    options = resolve_policy_options(config, cfg)
    for key in ("device", "timing_enabled"):
        options.pop(key)
    # Resolve only inference inputs. Training paths and Hydra output timestamps
    # are irrelevant, while model/processor interpolations must remain covered.
    resolved = {
        "model": OmegaConf.to_container(cfg.model, resolve=True),
        "processor": OmegaConf.to_container(cfg.data.train.processor, resolve=True),
        "options": options,
    }
    return {"version": 2, "config": policy, "files": files, "resolved": resolved}


def validate_manifest(path, identity, *, existing_results=False):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != identity:
            raise ValueError("Evaluation settings changed. Use a new output directory")
    elif existing_results:
        raise ValueError("Existing results have no model identity. Use a new output directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(identity, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_episode_run(args, frozen, model_identity):
    from experiments.robotwin.robotwin_rpc import load_policy_config

    output = args.episodes_output.resolve()
    config = load_policy_config(args.eval_args)
    identity = {"version": 1, "model": model_identity, "seeds": fingerprint(frozen),
                "skip_get_obs_within_replan": str(config.get("skip_get_obs_within_replan", False)).lower(),
                "env_init_retries": args.env_init_retries}
    shards = [*output.parent.glob(f".{output.stem}_clients/run_*/worker_*.jsonl"),
              *output.parent.glob(f".{output.stem}_workers/run_*/worker_*.jsonl")]
    validate_manifest(output.with_suffix(".identity.json"), identity,
                      existing_results=output.exists() or bool(shards))
