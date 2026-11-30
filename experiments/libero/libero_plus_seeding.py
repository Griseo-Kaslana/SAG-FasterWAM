"""Record the upstream Faster-WAM seed protocol for LIBERO-Plus results."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

SEED_PROTOCOL_NAME = "fasterwam-upstream-process-v1"
RUN_FINGERPRINT_NAME = "libero-plus-evaluation-v4"

_SEMANTIC_TOP_LEVEL_KEYS = (
    "ckpt",
    "seed",
    "mixed_precision",
    "model",
    "data",
    "EVALUATION",
)
_RUNTIME_EVALUATION_KEYS = {
    "task_suite_name",
    "task_id",
    "output_dir",
    "latency_output_dir",
    "sag_coupling_artifacts",
}
_FINGERPRINT_RESOLUTION_KEYS = ("eval_num_inference_steps", "default_action_infer_mode")


def _resolved_config_dict(cfg: Any) -> dict[str, Any]:
    from omegaconf import OmegaConf

    if OmegaConf.is_config(cfg):
        unresolved = OmegaConf.to_container(cfg, resolve=False, enum_to_str=True)
        if not isinstance(unresolved, dict):
            raise TypeError("LIBERO-plus run fingerprint requires a mapping-like config.")
        scoped = {
            key: unresolved[key]
            for key in (*_SEMANTIC_TOP_LEVEL_KEYS, *_FINGERPRINT_RESOLUTION_KEYS)
            if key in unresolved
        }
        # Output paths may reference an active Hydra job. They are not part of
        # the result identity and must be removed before resolving defaults.
        evaluation = scoped.get("EVALUATION")
        if isinstance(evaluation, dict):
            for key in _RUNTIME_EVALUATION_KEYS:
                evaluation.pop(key, None)
        resolved = OmegaConf.to_container(
            OmegaConf.create(scoped),
            resolve=True,
            enum_to_str=True,
        )
    else:
        resolved = cfg
    if not isinstance(resolved, dict):
        raise TypeError("LIBERO-plus run fingerprint requires a mapping-like config.")
    return json.loads(json.dumps(resolved, default=str))


def derive_run_fingerprint(cfg: Any) -> str:
    """Fingerprint only inputs that can change an evaluation result."""
    from experiments.evaluation_identity import file_identity, find_dataset_stats_path

    resolved = _resolved_config_dict(cfg)
    payload = {
        key: resolved[key]
        for key in _SEMANTIC_TOP_LEVEL_KEYS
        if key in resolved
    }
    evaluation = payload.get("EVALUATION")
    if isinstance(evaluation, dict):
        for key in _RUNTIME_EVALUATION_KEYS:
            evaluation.pop(key, None)
    explicit_stats = (evaluation or {}).get("dataset_stats_path")
    stats_path = find_dataset_stats_path(payload.get("ckpt"), explicit_stats)
    payload["files"] = {
        "checkpoint": file_identity(payload.get("ckpt")),
        "dataset_stats": file_identity(stats_path or explicit_stats, hash_content=True),
    }
    canonical_payload = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EvaluationIdentity:
    """Metadata that makes a completed Plus task safe to resume."""

    base_seed: int | None
    num_trials: int
    run_fingerprint: str

    def expected_task_result_metadata(self, suite_name: str, task_id: int) -> dict[str, Any]:
        return {
            "evaluation_seed_protocol": {
                "name": SEED_PROTOCOL_NAME,
                "base_seed": self.base_seed,
                "environment_seed": self.base_seed,
                "num_trials": int(self.num_trials),
                "reseed_each_episode": False,
            },
            "evaluation_run_fingerprint": {
                "name": RUN_FINGERPRINT_NAME,
                "value": self.run_fingerprint,
            },
        }
