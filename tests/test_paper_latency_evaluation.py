import copy
import csv
import json
import math
from pathlib import Path
from statistics import fmean, stdev

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest

from scripts.benchmark_fasterwam_latency import _benchmark_config, _resolve_sag_coupling_replan_streams
from scripts import run_latency_evaluation as runner


@pytest.mark.parametrize("benchmark,config", [("libero", "sim_libero"),
    ("libero-plus", "sim_libero_plus"), ("robotwin", "sim_robotwin")])
@pytest.mark.parametrize("method", runner.METHODS)
def test_launcher_resolves_paper_parameters(benchmark, config, method, tmp_path):
    args = runner.parse_args(["run", "--benchmark", benchmark])
    command = runner.benchmark_command(args, tmp_path / "input.pt", method, tmp_path / "output.json")
    with initialize_config_dir(config_dir=str(runner.ROOT / "configs"), version_base="1.3"):
        cfg = compose(config_name=config, overrides=command[4:])
        settings = _benchmark_config(cfg)
        assert cfg.mixed_precision == "bf16"
        assert settings.num_inference_steps == 10 and settings.action_horizon == 32
        assert settings.warmup == 5 and settings.iterations == 10
        assert settings.model_seed == 42 and cfg.EVALUATION.sigma_shift == 5.0
        assert not settings.compile_action_infer
        assert settings.sag_residual_window_size == (8 if benchmark == "robotwin" else 4)
        assert settings.sag_residual_threshold == (0.1 if benchmark == "robotwin" else 0.05)
        assert settings.sag_coupling_window_size == 4 and settings.sag_coupling_lambda == 0.1
        assert settings.sag_coupling_lambda_last_step == (0.01 if benchmark == "robotwin" else None)
        assert settings.sag_coupling_draft_mode == "frozen_clean_action"
        assert settings.sag_coupling_reuse_rejected_clean_action
        streams = _resolve_sag_coupling_replan_streams(settings, dict(task_suite="libero_10", task_id=0))
        assert len(streams) == (8 if method == "sag_coupling" and benchmark != "robotwin" else 1)


def test_custom_stream_override_is_still_available():
    cfg = OmegaConf.create(dict(EVALUATION=dict(task_suite_name="libero_10"), LATENCY_BENCHMARK=dict(
        action_infer_mode="sag_coupling", sag_coupling_replan_stream_indices=None)))
    assert _benchmark_config(cfg).sag_coupling_replan_stream_indices is None


def metadata(suite):
    return dict(benchmark="libero", task_suite=suite, task_id=0, initial_state_index=0)


def report(suite, method, value):
    count = 8 if method == "sag_coupling" else 1
    runs = []
    for index in range(count):
        # Stream means differ, while their average remains `value`.
        sample = value + index - (count - 1) / 2
        runs.append(dict(stream_index=index if count == 8 else None, metrics={stage: dict(
            warmup_count=5, cuda_event_ms=dict(samples_ms=[sample] * 10),
            host_synchronized_ms=dict(samples_ms=[99999] * 10)) for stage in runner.STAGES}))
    return dict(captured_input_metadata=metadata(suite), captured_input_path=f"{suite}.pt",
        environment=dict(device_name="NVIDIA H100"), workload=dict(action_infer_mode=method,
        num_inference_steps=10, action_horizon=32, sample_index=0, compile_action_infer=False,
        model_seed=42, sigma_shift=5.0, dtype="torch.bfloat16", sag_residual_window_size=4,
        sag_residual_threshold=0.05, sag_coupling_window_size=4, sag_coupling_lambda=0.1,
        sag_coupling_lambda_last_step=None, sag_coupling_draft_mode="frozen_clean_action",
        sag_coupling_reuse_rejected_clean_action=True), sag_coupling_replan_stream_runs=runs)


def test_equal_input_weighting_cuda_timings_and_ratio_of_means():
    base, sag = [100, 200, 400, 800], [50, 40, 200, 200]
    reports = {method: [report(suite, method, value) for suite, value in zip(runner.SUITES, values)]
               for method, values in [("base", base), ("sag_coupling", sag)]}
    rows = runner.summarize(reports, "libero")["results"]
    assert rows[0]["action_ms"] == fmean(base)
    assert rows[1]["action_ms"] == fmean(sag)
    assert rows[1]["action_speedup"] == fmean(base) / fmean(sag)
    assert rows[1]["action_speedup"] != fmean(b / s for b, s in zip(base, sag))


@pytest.mark.parametrize("problem", ["suite", "task", "state", "backend", "streams", "repetitions", "parameter", "hardware"])
def test_rejects_incomplete_or_mismatched_protocol(problem):
    reports = {"sag_coupling": [report(suite, "sag_coupling", 100) for suite in runner.SUITES]}
    first = reports["sag_coupling"][0]
    if problem == "suite": first["captured_input_metadata"]["task_suite"] = "unknown"
    elif problem == "task": first["captured_input_metadata"]["task_id"] = -1
    elif problem == "state": first["captured_input_metadata"]["initial_state_index"] = 1
    elif problem == "backend": first["captured_input_metadata"]["benchmark"] = "libero-plus"
    elif problem == "streams": first["sag_coupling_replan_stream_runs"].pop()
    elif problem == "repetitions": first["sag_coupling_replan_stream_runs"][0]["metrics"]["action"]["cuda_event_ms"]["samples_ms"].pop()
    elif problem == "parameter": first["workload"]["sag_coupling_lambda"] = 0
    elif problem == "hardware": first["environment"]["device_name"] = "Different GPU"
    with pytest.raises(ValueError):
        runner.summarize(reports, "libero")


def test_robotwin_input_count_and_repeated_tasks():
    inputs = [dict(benchmark="robotwin", task_name=f"task_{i}", raw_seed=100+i,
                   task_config="demo_clean" if i < 6 else "demo_randomized", episode_index=0, replan_idx=0)
              for i in range(9)]
    runner.validate_inputs("robotwin", inputs)
    wrong = copy.deepcopy(inputs)
    wrong[0]["task_config"] = "demo_randomized"
    with pytest.raises(ValueError): runner.validate_inputs("robotwin", wrong)
    with pytest.raises(ValueError): runner.validate_inputs("robotwin", inputs[:6])
    duplicate = copy.deepcopy(inputs)
    duplicate[0] = duplicate[1]
    runner.validate_inputs("robotwin", duplicate)


def test_capture_selects_first_task_and_one_observation(tmp_path):
    args = runner.parse_args(["capture", "--benchmark", "libero", "--input-dir", str(tmp_path)])
    commands = runner.capture_commands(args)
    assert len(commands) == 4
    for command, suite in zip(commands, runner.SUITES):
        assert f"EVALUATION.task_suite_name={suite}" in command
        assert "EVALUATION.task_id=0" in command and "+LATENCY_CAPTURE.num_samples=1" in command
    plus = runner.capture_commands(runner.parse_args(["capture", "--benchmark", "libero-plus"]))
    assert len(plus) == 4
    for command in plus:
        assert "+LATENCY_PLUS_CAPTURE.task_file=null" in command
        assert "+LATENCY_PLUS_CAPTURE.num_samples=1" in command
        assert "+LATENCY_PLUS_CAPTURE.task_id=0" in command


@pytest.mark.parametrize("benchmark", ["libero", "libero-plus"])
def test_custom_tasks_preserve_repeats_and_have_separate_files(benchmark, tmp_path):
    args = runner.parse_args(["capture", "--benchmark", benchmark, "--input-dir", str(tmp_path),
                             "--tasks", "libero_goal:2", "libero_spatial:3", "libero_goal:2"])
    assert runner.selected_tasks(args) == [("libero_goal", 2), ("libero_spatial", 3), ("libero_goal", 2)]
    plan = runner.capture_plan(args)
    assert len({path for path, _ in plan}) == 3
    for _, command in plan:
        with initialize_config_dir(config_dir=str(runner.ROOT / "configs"), version_base="1.3"):
            cfg = compose(config_name="sim_libero_plus" if benchmark == "libero-plus" else "sim_libero",
                          overrides=command[2:])
            selection = cfg.LATENCY_PLUS_CAPTURE if benchmark == "libero-plus" else cfg.EVALUATION
            assert selection.task_id in (2, 3)


def test_custom_suite_aggregation_keeps_equal_suite_weights():
    records = [report("libero_goal", "base", 10), report("libero_goal", "base", 30),
               report("libero_spatial", "base", 100)]
    for index, record in enumerate(records):
        record["captured_input_metadata"]["task_id"] = index
        record["captured_input_path"] = f"{index}.pt"
    summary = runner.summarize({"base": records}, "libero")
    assert summary["results"][0]["action_ms"] == 60  # Equal suite means: (20 + 100) / 2.


def test_robotwin_random_selection_and_explicit_repeats(tmp_path):
    task_dir = tmp_path / "task_config"
    task_dir.mkdir()
    (task_dir / "_eval_step_limit.yml").write_text("adjust_bottle: 500\nopen_laptop: 500\n")
    args = runner.parse_args(["capture", "--benchmark", "robotwin", "--robotwin-root", str(tmp_path)])
    selected = runner.selected_tasks(args)
    assert selected == runner.selected_tasks(args)
    assert len(selected) == 9 and len(set(selected)) < 9
    assert [setting for setting, _ in selected] == ["demo_clean"] * 6 + ["demo_randomized"] * 3
    args.clean_tasks = ["adjust_bottle"] * 6
    args.randomized_tasks = ["open_laptop"] * 3
    plan = runner.capture_plan(args)
    assert len({path for path, _ in plan}) == 9
    for output, command in plan:
        assert command[command.index("--capture-output") + 1] == str(output)
        assert command[command.index("--target-count") + 1] == "1"
        assert command[command.index("--seed") + 1] == "42"
    args.clean_tasks[0] = "unknown_task"
    with pytest.raises(ValueError, match="Unknown RoboTwin"):
        runner.capture_plan(args)


def test_manifest_excludes_stale_inputs_and_blocks_partial_captures(tmp_path):
    for name in ("old.pt", "selected.pt"):
        (tmp_path / name).touch()
    manifest = dict(status="complete", benchmark="libero", files=["selected.pt"])
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    assert runner.input_paths(tmp_path, "libero") == [tmp_path / "selected.pt"]
    manifest["status"] = "capturing"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="incomplete"):
        runner.input_paths(tmp_path, "libero")


CUSTOM_OPTIONS = [
    "--num-inference-steps", "20", "--sigma-shift", "3.0",
    "--sag-residual-window-size", "6", "--sag-residual-threshold", "0.02",
    "--sag-coupling-window-size", "5", "--sag-coupling-lambda", "0.2",
    "--sag-coupling-lambda-last-step", "0.03", "--warmup", "2", "--iterations", "7",
]


@pytest.mark.parametrize("benchmark,config", [("libero", "sim_libero"),
    ("libero-plus", "sim_libero_plus"), ("robotwin", "sim_robotwin")])
@pytest.mark.parametrize("method", runner.METHODS)
def test_overrides_reach_the_actual_benchmark_config(benchmark, config, method, tmp_path):
    args = runner.parse_args(["run", "--benchmark", benchmark, *CUSTOM_OPTIONS])
    command = runner.benchmark_command(args, tmp_path / "input.pt", method, tmp_path / "report.json")
    with initialize_config_dir(config_dir=str(runner.ROOT / "configs"), version_base="1.3"):
        cfg = compose(config_name=config, overrides=command[4:])
        actual = _benchmark_config(cfg)
        assert actual.num_inference_steps == 20
        assert cfg.EVALUATION.sigma_shift == 3.0
        assert (actual.sag_residual_window_size, actual.sag_residual_threshold) == (6, 0.02)
        assert (actual.sag_coupling_window_size, actual.sag_coupling_lambda) == (5, 0.2)
        assert actual.sag_coupling_lambda_last_step == 0.03
        assert (actual.warmup, actual.iterations) == (2, 7)
        assert actual.action_infer_mode == method


def test_robotwin_final_step_override_can_be_disabled(tmp_path):
    args = runner.parse_args(["run", "--benchmark", "robotwin", "--sag-coupling-lambda-last-step", "none"])
    command = runner.benchmark_command(args, tmp_path / "input.pt", "sag_coupling", tmp_path / "output.json")
    with initialize_config_dir(config_dir=str(runner.ROOT / "configs"), version_base="1.3"):
        cfg = compose(config_name="sim_robotwin", overrides=command[4:])
        settings = _benchmark_config(cfg)
        assert settings.sag_coupling_lambda_last_step is None
        assert settings.sag_coupling_lambda == 0.1


@pytest.mark.parametrize("option,value", [
    ("--num-inference-steps", "0"), ("--sigma-shift", "0"), ("--sigma-shift", "nan"),
    ("--sag-residual-window-size", "1"), ("--sag-residual-threshold", "-0.1"),
    ("--sag-coupling-window-size", "0"), ("--sag-coupling-lambda", "0"),
    ("--sag-coupling-lambda", "inf"), ("--sag-coupling-lambda-last-step", "-0.1"),
    ("--sag-coupling-lambda-last-step", "0"), ("--sag-coupling-lambda-last-step", "nan"),
    ("--sag-coupling-lambda-last-step", "inf"),
    ("--warmup", "-1"), ("--iterations", "0"),
])
def test_invalid_overrides_fail_before_starting_a_model(option, value):
    with pytest.raises(SystemExit):
        runner.parse_args(["run", "--benchmark", "libero", option, value])


def test_sampling_overrides_cannot_silently_apply_to_capture():
    with pytest.raises(SystemExit):
        runner.parse_args(["capture", "--benchmark", "libero", "--num-inference-steps", "20"])


def custom_reports(settings):
    reports = {method: [report(suite, method, 100 if method == "base" else 50) for suite in runner.SUITES]
               for method in runner.METHODS}
    for method_reports in reports.values():
        for record in method_reports:
            record["workload"].update({key: value for key, value in settings.items()
                                      if key not in {"warmup", "iterations"}})
            for stream in record["sag_coupling_replan_stream_runs"]:
                for metric in stream["metrics"].values():
                    metric["warmup_count"] = settings["warmup"]
                    metric["cuda_event_ms"]["samples_ms"] = [metric["cuda_event_ms"]["samples_ms"][0]] * settings["iterations"]
    return reports


def test_custom_settings_are_accepted_recorded_and_compared_consistently():
    args = runner.parse_args(["run", "--benchmark", "libero", *CUSTOM_OPTIONS])
    reports = custom_reports(args.measurement_settings)
    summary = runner.summarize(reports, "libero", args.measurement_settings)
    assert summary["measurement_settings"] == args.measurement_settings
    assert summary["results"][1]["action_speedup"] == 2.0
    assert summary["results"][2]["action_speedup"] == 2.0
    with pytest.raises(ValueError):
        runner.summarize(reports, "libero")


@pytest.mark.parametrize("method,field,value", [
    ("base", "num_inference_steps", 10), ("base", "sigma_shift", 5.0),
    ("sag_residual", "sag_residual_window_size", 4),
    ("sag_residual", "sag_residual_threshold", 0.05),
    ("sag_coupling", "sag_coupling_lambda", 0.1),
    ("sag_coupling", "sag_coupling_window_size", 4),
    ("sag_coupling", "sag_coupling_lambda_last_step", None),
])
def test_mismatched_reports_are_rejected_with_custom_settings(method, field, value):
    args = runner.parse_args(["run", "--benchmark", "libero", *CUSTOM_OPTIONS])
    reports = custom_reports(args.measurement_settings)
    reports[method][0]["workload"][field] = value
    with pytest.raises(ValueError):
        runner.summarize(reports, "libero", args.measurement_settings)


@pytest.mark.parametrize("methods", [list(runner.METHODS), ["base"]])
def test_run_passes_custom_settings_through_to_saved_summary(monkeypatch, tmp_path, methods):
    import sys
    import torch
    from fasterwam.utils.latency_samples import save_latency_samples

    inputs, outputs = tmp_path / "inputs", tmp_path / "outputs"
    for suite in runner.SUITES:
        save_latency_samples(inputs / f"{suite}.pt", samples=[dict(
            image=torch.zeros(3, 4, 4), proprio=torch.zeros(7))], metadata=metadata(suite))
    argv = ["run", "--benchmark", "libero", "--input-dir", str(inputs), "--output-dir", str(outputs),
            "--methods", *methods, *CUSTOM_OPTIONS]
    expected = runner.parse_args(argv).measurement_settings

    def benchmark_process(command, **kwargs):
        with initialize_config_dir(config_dir=str(runner.ROOT / "configs"), version_base="1.3"):
            cfg = compose(config_name="sim_libero", overrides=command[4:])
        actual = _benchmark_config(cfg)
        resolved = {key: cfg.EVALUATION.sigma_shift if key == "sigma_shift" else actual[key] for key in expected}
        assert resolved == expected
        suite = Path(actual.sample_path).stem
        record = custom_reports(resolved)[actual.action_infer_mode][runner.SUITES.index(suite)]
        for stream in record["sag_coupling_replan_stream_runs"]:
            for metric in stream["metrics"].values():
                center = metric["cuda_event_ms"]["samples_ms"][0]
                metric["cuda_event_ms"]["samples_ms"] = [center + i - 3 for i in range(7)]
        record["captured_input_path"] = str(Path(actual.sample_path).resolve())
        path = Path(actual.output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record), encoding="utf-8")

    monkeypatch.setattr(runner.subprocess, "run", benchmark_process)
    monkeypatch.setattr(sys, "argv", ["runner", *argv])
    runner.main()
    summary = json.loads((outputs / "summary.json").read_text())
    assert summary["measurement_settings"] == expected
    assert len(summary["results"]) == len(methods)
    with (outputs / "summary.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["method"] for row in rows] == methods
    for row, result in zip(rows, summary["results"]):
        for stage in runner.STAGES:
            assert float(row[f"{stage}_ms"]) == result[f"{stage}_ms"]
            assert float(row[f"{stage}_std_ms"]) == result[f"{stage}_std_ms"]
            assert result[f"{stage}_std_ms"] > 0


@pytest.mark.parametrize("benchmark", ["libero", "libero-plus", "robotwin"])
@pytest.mark.parametrize("method", runner.METHODS)
def test_summary_std_matches_raw_sample_sd_for_default_input_weights(benchmark, method):
    records = []
    for index in range(9 if benchmark == "robotwin" else 4):
        record = report(runner.SUITES[index % 4], method, 100)
        record["captured_input_path"] = f"input_{index}.pt"
        if benchmark == "robotwin":
            record["captured_input_metadata"] = dict(benchmark=benchmark, task_name=f"task_{index}",
                task_config="demo_clean" if index < 6 else "demo_randomized", raw_seed=index,
                episode_index=0, replan_idx=0)
            record["sag_coupling_replan_stream_runs"] = record["sag_coupling_replan_stream_runs"][:1]
            record["sag_coupling_replan_stream_runs"][0]["stream_index"] = None
            record["workload"].update({key: value for key, value in runner.paper_settings(benchmark).items()
                                       if key not in {"warmup", "iterations"}})
        else:
            record["captured_input_metadata"]["benchmark"] = benchmark
        for stream_index, stream in enumerate(record["sag_coupling_replan_stream_runs"]):
            for factor, stage in enumerate(runner.STAGES, start=1):
                stream["metrics"][stage]["cuda_event_ms"]["samples_ms"] = [
                    factor * (1 + 30 * index + 7 * stream_index + i) for i in range(10)]
        records.append(record)
    summary = runner.summarize({method: records}, benchmark)
    row = summary["results"][0]
    for stage in runner.STAGES:
        raw = [value for record in records for stream in record["sag_coupling_replan_stream_runs"]
               for value in stream["metrics"][stage]["cuda_event_ms"]["samples_ms"]]
        assert row[f"{stage}_ms"] == pytest.approx(fmean(raw))
        assert row[f"{stage}_std_ms"] == pytest.approx(stdev(raw))


def test_std_preserves_equal_suite_weights_with_custom_task_counts():
    records = [report("libero_goal", "base", 10), report("libero_goal", "base", 30),
               report("libero_spatial", "base", 100)]
    row = runner.summarize({"base": records}, "libero")["results"][0]
    # Goal has two inputs, spatial has one. Each suite contributes half the weight.
    variance = 0.25 * (10 - 60) ** 2 + 0.25 * (30 - 60) ** 2 + 0.5 * (100 - 60) ** 2
    correction = 1 - (20 * 0.025 ** 2 + 10 * 0.05 ** 2)
    assert row["action_ms"] == 60
    assert row["action_std_ms"] == pytest.approx(math.sqrt(variance / correction))
    assert row["action_std_ms"] != pytest.approx(stdev([10] * 10 + [30] * 10 + [100] * 10))


def test_std_keeps_repeat_variation_when_all_observation_means_match():
    records = [report(suite, "base", 100) for suite in runner.SUITES]
    for record in records:
        for metric in record["sag_coupling_replan_stream_runs"][0]["metrics"].values():
            metric["cuda_event_ms"]["samples_ms"] = [90, 110] * 5
    row = runner.summarize({"base": records}, "libero")["results"][0]
    assert row["action_ms"] == 100
    assert row["action_std_ms"] == pytest.approx(stdev([90, 110] * 20))


@pytest.mark.parametrize("iterations", [1, 10])
def test_constant_or_single_measurement_has_zero_sd(iterations):
    settings = runner.paper_settings("libero")
    settings["iterations"] = iterations
    record = report("libero_goal", "base", 100)
    for metric in record["sag_coupling_replan_stream_runs"][0]["metrics"].values():
        metric["cuda_event_ms"]["samples_ms"] = [100] * iterations
    row = runner.summarize({"base": [record]}, "libero", settings)["results"][0]
    for stage in runner.STAGES:
        assert row[f"{stage}_ms"] == 100
        assert row[f"{stage}_std_ms"] == 0
