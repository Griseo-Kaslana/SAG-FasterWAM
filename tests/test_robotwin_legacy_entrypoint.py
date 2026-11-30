"""The retained Hydra entrypoint uses the supported evaluator and result format."""

import json
from pathlib import Path
import shutil
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
import pytest

from experiments.robotwin import eval_robotwin_single as single
from experiments.robotwin import run_robotwin_benchmark as benchmark
from experiments.robotwin.policy_config import compose_sim_config, resolve_policy_options
from experiments.robotwin.robotwin_rpc import load_policy_config
from experiments.robotwin.run_robotwin_manager import _parse_success_rate, _phase_result_filename


@pytest.mark.parametrize("method,overrides,screen,correction,last_lambda", [
    ("sag_residual", [], False, False, 0.01),
    ("sag_residual", ["EVALUATION.sag_residual_disable_residual_screen=true"], True, False, 0.01),
    ("sag_residual", ["EVALUATION.sag_residual_disable_euler_correction=true"], False, True, 0.01),
    ("sag_residual", ["EVALUATION.sag_residual_disable_residual_screen=true",
                      "EVALUATION.sag_residual_disable_euler_correction=true"], True, True, 0.01),
    ("sag_coupling", ["EVALUATION.sag_coupling_lambda_last_step=null"], False, False, None),
    ("sag_coupling", ["EVALUATION.sag_coupling_lambda_last_step=0.03"], False, False, 0.03),
])
def test_legacy_hydra_overrides_reach_policy(
    tmp_path, monkeypatch, method, overrides, screen, correction, last_lambda,
):
    root = single.PROJECT_ROOT
    shutil.copytree(root / "configs", tmp_path / "configs")
    policy_dir = tmp_path / "experiments/robotwin/fasterwam_policy"
    policy_dir.mkdir(parents=True)
    shutil.copyfile(root / "experiments/robotwin/fasterwam_policy/deploy_policy.yml",
                    policy_dir / "deploy_policy.yml")
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    (tmp_path / "dataset_stats.json").write_text("{}")
    robotwin = tmp_path / "RoboTwin"
    robotwin.mkdir()
    with initialize_config_dir(config_dir=str(tmp_path / "configs"), version_base="1.3"):
        cfg = compose(config_name="sim_robotwin", return_hydra_config=True, overrides=[
            f"ckpt={checkpoint.as_posix()}",
            f"EVALUATION.robotwin_root={robotwin.as_posix()}",
            "EVALUATION.task_name=adjust_bottle",
            "EVALUATION.output_dir=outputs/legacy-test",
            f"EVALUATION.action_infer_mode={method}", *overrides,
        ])
    monkeypatch.setattr(single, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(single, "HydraConfig", SimpleNamespace(get=lambda: cfg.hydra))
    monkeypatch.setattr(single, "_ensure_policy_symlink", lambda **kwargs: None)
    received = []

    def start_benchmark(command, **kwargs):
        # Parse the command built by the real entrypoint as the child evaluator does.
        args = benchmark.parse_args(command[3:])
        policy = load_policy_config(args.eval_args)
        child_cfg = compose_sim_config(policy["sim_cfg_path"], sim_task=policy["sim_task"],
                                       configs_root=tmp_path / "configs")
        received.append(resolve_policy_options(policy, child_cfg))
        args.output_dir.mkdir(parents=True)
        (args.output_dir / "summary.json").write_text(json.dumps({"results": [dict(
            task="adjust_bottle", setting=cfg.EVALUATION.task_config,
            success_rate=1.0, successes_over_total="1/1")]}))
        return SimpleNamespace(stdout=iter(()), wait=lambda: 0)

    monkeypatch.setattr(single, "subprocess", SimpleNamespace(
        Popen=start_benchmark, PIPE=single.subprocess.PIPE, STDOUT=single.subprocess.STDOUT,
    ))
    single.main.__wrapped__(cfg)
    assert len(received) == 1
    options = received[0]
    assert options["action_infer_mode"] == method
    assert options["replan_steps"] == 28
    assert options["sag_residual_disable_residual_screen"] is screen
    assert options["sag_residual_disable_euler_correction"] is correction
    assert options["sag_coupling_lambda_last_step"] == last_lambda


def test_legacy_options_route_to_current_runner(tmp_path):
    overrides = []
    for key, value in {"ckpt_setting": str(tmp_path / "model with spaces.pt"),
                       "dataset_stats_path": str(tmp_path / "stats.json"), "seed": 42,
                       "skip_get_obs_within_replan": True, "replan_steps": 8,
                       "action_infer_mode": "sag_residual"}.items():
        single._append_override(overrides, key, value)
    cmd = single._benchmark_command(tmp_path, tmp_path / "results", "adjust_bottle", "demo_clean", 7, overrides)
    assert Path(cmd[2]).name == "run_robotwin_benchmark.py"
    args = benchmark.parse_args(cmd[3:])
    config = load_policy_config(args.eval_args)
    assert args.episode_count == 7
    assert args.tasks == ["adjust_bottle"] and args.settings == ["demo_clean"]
    assert args.output_dir == tmp_path / "results"
    assert config["ckpt_setting"] == str(tmp_path / "model with spaces.pt")
    assert config["skip_get_obs_within_replan"] is True
    assert config["action_infer_mode"] == "sag_residual" and config["replan_steps"] == 8


@pytest.mark.parametrize("phase,setting", [("clean", "demo_clean"), ("random", "demo_randomized")])
def test_legacy_manager_reads_new_evaluation_result(tmp_path, phase, setting):
    (tmp_path / "summary.json").write_text(json.dumps({"results": [dict(
        task="adjust_bottle", setting=setting, success_rate=0.6, successes_over_total="3/5")]}))
    target = tmp_path / "legacy"
    single._write_legacy_result(tmp_path, target, "adjust_bottle", setting)
    assert _parse_success_rate(target / _phase_result_filename(phase)) == 0.6
