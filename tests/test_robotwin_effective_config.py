"""Resume must track the configuration that actually reaches the policy."""

import copy
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

from hydra import initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
import pytest

from experiments.robotwin import policy_config
from experiments.robotwin.evaluation_identity import policy_identity, validate_manifest
from experiments.robotwin.robotwin_model_server import FasterWAMSessionModel
from experiments.robotwin.robotwin_rpc import load_policy_config


@pytest.fixture
def isolated_config(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / "configs", tmp_path / "configs")
    monkeypatch.setattr(policy_config, "PROJECT_ROOT", tmp_path)
    config = load_policy_config([
        "--config", str(root / "experiments/robotwin/fasterwam_policy/deploy_policy.yml"),
        "--overrides", "--action_infer_mode", "sag_coupling",
    ])
    return tmp_path, config


@pytest.mark.parametrize("relative,old,new,section,key", [
    ("sim_robotwin.yaml", "sag_coupling_lambda: 0.10", "sag_coupling_lambda: 0.20", "options", "sag_coupling_lambda"),
    ("sim_robotwin.yaml", "sigma_shift: 5.0", "sigma_shift: 3.0", "options", "sigma_shift"),
    ("model/fasterwam.yaml", "tokenizer_max_len: 128", "tokenizer_max_len: 64", "model", "tokenizer_max_len"),
    ("data/robotwin.yaml", 'norm_default_mode: "z-score"', 'norm_default_mode: "min-max"', "processor", "norm_default_mode"),
])
def test_yaml_changes_invalidate_resume_and_new_servers(isolated_config, relative, old, new, section, key):
    root, config = isolated_config
    before = policy_identity(config)
    server = FasterWAMSessionModel(SimpleNamespace(replan_steps=24), policy_identity=before)
    metadata = server.metadata()
    manifest = root / "results/run_config.json"
    validate_manifest(manifest, before)
    saved = manifest.read_bytes()
    path = root / "configs" / relative
    source = path.read_text(encoding="utf-8")
    assert old in source
    path.write_text(source.replace(old, new), encoding="utf-8")

    after = policy_identity(config)
    assert after["resolved"][section][key] != before["resolved"][section][key]
    with pytest.raises(ValueError, match="new output directory"):
        validate_manifest(manifest, after, existing_results=True)
    assert manifest.read_bytes() == saved
    # An already-loaded server retains its original identity until restarted.
    assert server.metadata() == metadata
    replacement = FasterWAMSessionModel(SimpleNamespace(replan_steps=24), policy_identity=after)
    assert replacement.metadata()["fingerprint"] != metadata["fingerprint"]


def test_runtime_and_overridden_defaults_do_not_invalidate_resume(isolated_config):
    root, config = isolated_config
    config["sag_coupling_lambda"] = 0.3
    before = policy_identity(config)
    path = root / "configs/sim_robotwin.yaml"
    path.write_text(path.read_text().replace("sag_coupling_lambda: 0.10", "sag_coupling_lambda: 0.20"))
    training = root / "configs/train.yaml"
    training.write_text(training.read_text().replace("num_workers: 4", "num_workers: 8"))
    assert policy_identity(config) == before
    assert policy_identity({**config, "device": "cuda:7", "timing_enabled": True,
                            "task_name": "adjust_bottle"}) == before
    validate_manifest(root / "unchanged.json", before)
    validate_manifest(root / "unchanged.json", policy_identity(config))


def test_identity_matches_actual_policy_options(isolated_config, monkeypatch):
    from experiments.robotwin.fasterwam_policy import deploy_policy

    root, config = isolated_config
    monkeypatch.setattr(deploy_policy, "PROJECT_ROOT", root)
    monkeypatch.setattr(deploy_policy, "WorldActionRobotWinPolicy", lambda **kwargs: kwargs)
    monkeypatch.setattr(deploy_policy, "_resolve_dataset_stats_path", lambda _: root / "stats.json")
    config.update(ckpt_setting=str(root / "weights.pt"), device="cpu")
    received = deploy_policy.get_model(config)
    options = policy_identity(config)["resolved"]["options"]
    for key, value in options.items():
        if key == "mixed_precision":
            assert received["model_dtype"] == deploy_policy._mixed_precision_to_model_dtype(value)
        else:
            assert received[key] == value


def test_identity_preserves_active_hydra_context(isolated_config):
    root, config = isolated_config
    with initialize_config_dir(version_base="1.3", config_dir=str(root / "configs")):
        active = GlobalHydra.instance().hydra
        policy_identity(config)
        assert GlobalHydra.instance().hydra is active


def test_upstream_fusion_override_reaches_model_and_resume_identity(isolated_config, monkeypatch):
    from experiments.robotwin.fasterwam_policy import deploy_policy

    root, config = isolated_config
    monkeypatch.setattr(deploy_policy, 'PROJECT_ROOT', root)
    monkeypatch.setattr(deploy_policy, 'WorldActionRobotWinPolicy', lambda **kwargs: kwargs)
    monkeypatch.setattr(deploy_policy, '_resolve_dataset_stats_path', lambda _: root / 'stats.json')
    config.update(ckpt_setting=str(root / 'weights.pt'), device='cpu')
    before = policy_identity(config)
    assert before['resolved']['model']['video_kv_fusion'] == 'interval_weighted_sum'
    manifest = root / 'fusion.json'
    validate_manifest(manifest, before)

    config.update(video_kv_fusion=None, video_kv_fusion_init='current_layer')
    received = deploy_policy.get_model(config)
    after = policy_identity(config)
    assert received['model_cfg'].video_kv_fusion is None
    assert received['model_cfg'].video_kv_fusion_init == 'current_layer'
    from omegaconf import OmegaConf
    assert OmegaConf.to_container(received['model_cfg'], resolve=True) == after['resolved']['model']
    with pytest.raises(ValueError, match='new output directory'):
        validate_manifest(manifest, after, existing_results=True)


def test_legacy_identity_cannot_silently_reuse_results(isolated_config):
    root, config = isolated_config
    current = policy_identity(config)
    legacy = copy.deepcopy(current)
    legacy["version"] = 1
    legacy.pop("resolved")
    path = root / "legacy.json"
    path.write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="new output directory"):
        validate_manifest(path, current, existing_results=True)
