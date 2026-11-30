from pathlib import Path

from omegaconf import OmegaConf

from experiments.libero.libero_plus_seeding import derive_run_fingerprint


def test_plus_config_isolated_from_standard_defaults() -> None:
    plus = OmegaConf.load("configs/sim_libero_plus.yaml")
    standard = OmegaConf.load("configs/sim_libero.yaml")

    assert plus.EVALUATION.libero_backend == "plus"
    assert plus.EVALUATION.num_trials == 1
    assert OmegaConf.to_container(plus, resolve=False)["EVALUATION"]["num_inference_steps"] == "${eval_num_inference_steps}"
    assert plus.EVALUATION.sigma_shift == 5.0
    assert plus.EVALUATION.compile_action_infer is False
    assert plus.EVALUATION.save_videos is False
    assert plus.EVALUATION.sag_residual_artifacts == "summary"
    assert plus.EVALUATION.sag_coupling_artifacts == "summary"
    assert plus.MULTIRUN.task_sample_ratio == 0.15
    assert plus.MULTIRUN.task_sample_seed == 42
    assert plus.MULTIRUN.num_gpus == 2
    assert plus.MULTIRUN.max_task_retries == 2
    assert plus.MULTIRUN.startup_timeout_seconds == 900
    assert plus.MULTIRUN.heartbeat_interval_seconds == 30
    assert plus.MULTIRUN.heartbeat_timeout_seconds == 900
    assert 'deterministic_task_trial_seeding' not in plus.EVALUATION
    assert standard.EVALUATION.get("libero_backend", "standard") == "standard"


def test_sag_coupling_artifact_mode_does_not_invalidate_existing_plus_results() -> None:
    existing = OmegaConf.create(
        {
            "seed": 42,
            "EVALUATION": {
                "action_infer_mode": "idm",
                "num_inference_steps": 10,
            },
        }
    )
    expected = derive_run_fingerprint(existing)

    existing.EVALUATION.sag_coupling_artifacts = "summary"
    assert derive_run_fingerprint(existing) == expected


def test_plus_launcher_only_targets_the_isolated_plus_environment() -> None:
    source = Path("scripts/eval_fasterwam_libero_plus.sh").read_text(encoding="utf-8")

    assert ".venvs/libero-plus/bin/python" in source
    assert "third_party/LIBERO-plus" in source
    assert "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD" in source
    assert "MAGICK_CODER_MODULE_PATH" in source
    assert "run_libero_plus_manager.py" in source
    assert "--config-name sim_libero_plus" in source
    assert "fasterwam-libero" not in source
