"""Replacing weights or server configuration must invalidate cached results."""

import json
import os
from types import SimpleNamespace

import pytest

from experiments.libero.libero_plus_seeding import derive_run_fingerprint
from experiments.libero.evaluation_results import EvaluationIdentity, prepare_run
from experiments.libero.inference import _resolve_dataset_stats_path
from experiments.libero.libero_remote_client import evaluation_metadata
from experiments.robotwin.evaluation_identity import policy_identity, validate_manifest
from experiments.robotwin.robotwin_model_server import FasterWAMSessionModel


@pytest.mark.parametrize("kind", ["checkpoint", "stats"])
def test_replacing_local_files_changes_plus_and_robotwin_identity(tmp_path, kind):
    weights, stats = tmp_path / "weights.pt", tmp_path / "stats.json"
    weights.write_bytes(b"first weights")
    stats.write_text('{"mean": 0}')
    plus = dict(ckpt=str(weights), EVALUATION=dict(dataset_stats_path=str(stats), num_trials=1))
    robotwin = dict(ckpt_setting=str(weights), dataset_stats_path=str(stats))
    before = derive_run_fingerprint(plus), policy_identity(robotwin)
    path = weights if kind == "checkpoint" else stats
    # Retain file size, as replacing a checkpoint need not change its size.
    old_time = path.stat().st_mtime_ns
    data = path.read_bytes()
    path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    os.utime(path, ns=(old_time + 1_000_000, old_time + 1_000_000))
    assert derive_run_fingerprint(plus) != before[0]
    assert policy_identity(robotwin) != before[1]
    manifest = tmp_path / "run.json"
    validate_manifest(manifest, before[1])
    with pytest.raises(ValueError, match="settings changed"):
        validate_manifest(manifest, policy_identity(robotwin))
    assert json.loads(manifest.read_text()) == before[1]


def test_plus_remote_identity_includes_server_only_files(tmp_path):
    stats = tmp_path / "server-stats.json"
    stats.write_text('{"mean": 0}')
    cfg = {"ckpt": "/server/weights.pt", "EVALUATION": {
        "libero_backend": "plus", "dataset_stats_path": str(stats), "num_trials": 1}}
    original = evaluation_metadata(cfg)
    stats.write_text('{"mean": 1}')
    assert original["model_fingerprint"] != evaluation_metadata(cfg)["model_fingerprint"]


def test_server_identity_describes_loaded_weights_not_later_disk_contents(tmp_path):
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"first weights")
    config = {"ckpt_setting": str(weights), "action_infer_mode": "base"}
    server = FasterWAMSessionModel(SimpleNamespace(replan_steps=8), policy_identity=policy_identity(config))
    before = server.metadata()
    weights.write_bytes(b"replacement weights")
    assert server.metadata() == before
    replacement = FasterWAMSessionModel(SimpleNamespace(replan_steps=8), policy_identity=policy_identity(config))
    assert replacement.metadata()["fingerprint"] != before["fingerprint"]
    replacement._policy.replan_steps = 16
    assert replacement.metadata()["replan_steps"] == 16


def test_legacy_results_without_identity_are_not_adopted(tmp_path):
    with pytest.raises(ValueError, match="no model identity"):
        validate_manifest(tmp_path / "run.json", {}, existing_results=True)


@pytest.mark.parametrize("explicit", [None, "missing.json"])
@pytest.mark.parametrize("backend", ["standard", "plus"])
def test_resolved_fallback_stats_invalidate_local_and_remote_results(tmp_path, explicit, backend):
    from omegaconf import OmegaConf

    checkpoint = tmp_path / "checkpoints" / "model.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"unchanged weights")
    stats = tmp_path / "dataset_stats.json"
    stats.write_text('{"mean": 0}')
    cfg = OmegaConf.create(dict(ckpt=str(checkpoint), seed=42, EVALUATION=dict(
        num_trials=1, libero_backend=backend,
        dataset_stats_path=str(tmp_path / explicit) if explicit else None)))
    assert _resolve_dataset_stats_path(cfg) == stats.resolve()
    before = (EvaluationIdentity.from_config(cfg), derive_run_fingerprint(cfg),
              evaluation_metadata(OmegaConf.to_container(cfg))["model_fingerprint"])
    output = tmp_path / "output"
    prepare_run(output, [], before[0])
    saved = (output / "evaluation_identity.json").read_bytes()

    # Even equal-size replacements with a preserved mtime change normalization.
    original_time = stats.stat().st_mtime_ns
    stats.write_text('{"mean": 1}')
    os.utime(stats, ns=(original_time, original_time))
    after = (EvaluationIdentity.from_config(cfg), derive_run_fingerprint(cfg),
             evaluation_metadata(OmegaConf.to_container(cfg))["model_fingerprint"])
    assert all(new != old for old, new in zip(before, after))
    with pytest.raises(ValueError, match="new EVALUATION.output_dir"):
        prepare_run(output, [], after[0])
    assert (output / "evaluation_identity.json").read_bytes() == saved


def test_explicit_stats_take_precedence_over_checkpoint_directory(tmp_path):
    from omegaconf import OmegaConf

    fallback, explicit = tmp_path / "dataset_stats.json", tmp_path / "selected.json"
    fallback.write_text('{"mean": 0}')
    explicit.write_text('{"mean": 1}')
    cfg = OmegaConf.create(dict(ckpt=str(tmp_path / "model.pt"), EVALUATION=dict(
        num_trials=1, dataset_stats_path=str(explicit))))
    assert _resolve_dataset_stats_path(cfg) == explicit.resolve()
    before = EvaluationIdentity.from_config(cfg), derive_run_fingerprint(cfg)
    fallback.write_text('{"mean": 2}')
    assert (EvaluationIdentity.from_config(cfg), derive_run_fingerprint(cfg)) == before
