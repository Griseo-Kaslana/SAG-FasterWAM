"""Sequential fixed-input latency evaluation with paper defaults and optional overrides."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import random
from statistics import fmean
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
METHODS = ("base", "sag_residual", "sag_coupling")
STAGES = ("vae_encode", "visual", "action", "overall")


def path_override(key, path):
    # Hydra parses each argv value, even though subprocess does not use a shell.
    return f"{key}={json.dumps(Path(path).as_posix(), ensure_ascii=False)}"


def paper_settings(benchmark):
    robotwin = benchmark == "robotwin"
    return dict(num_inference_steps=10, sigma_shift=5.0, warmup=5, iterations=10,
                sag_residual_window_size=8 if robotwin else 4,
                sag_residual_threshold=0.1 if robotwin else 0.05,
                sag_coupling_window_size=4, sag_coupling_lambda=0.1,
                sag_coupling_lambda_last_step=0.01 if robotwin else None)


def optional_float(value):
    return None if value.lower() == "none" else float(value)


def validate_settings(settings):
    minimums = dict(num_inference_steps=1, warmup=0, iterations=1,
                    sag_residual_window_size=2, sag_coupling_window_size=2)
    for key, minimum in minimums.items():
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"--{key.replace('_', '-')} must be an integer >= {minimum}")
    for key in ("sigma_shift", "sag_residual_threshold", "sag_coupling_lambda", "sag_coupling_lambda_last_step"):
        value = settings[key]
        if key == "sag_coupling_lambda_last_step" and value is None:
            continue
        strictly_positive = key in {"sigma_shift", "sag_coupling_lambda", "sag_coupling_lambda_last_step"}
        if not math.isfinite(value) or value < 0 or (strictly_positive and value == 0):
            bound = "> 0" if strictly_positive else ">= 0"
            raise ValueError(f"--{key.replace('_', '-')} must be finite and {bound}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("capture", "run"))
    parser.add_argument("--benchmark", choices=("libero", "libero-plus", "robotwin"), required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dataset-stats", type=Path)
    parser.add_argument("--tasks", nargs="+", help="LIBERO / LIBERO-Plus tasks as suite:task_id (zero-based)")
    parser.add_argument("--clean-tasks", nargs=6, help="Six RoboTwin task names for demo_clean")
    parser.add_argument("--randomized-tasks", nargs=3, help="Three RoboTwin task names for demo_randomized")
    parser.add_argument("--seed", type=int, default=42, help="RoboTwin task selection and scene seed")
    parser.add_argument("--robotwin-root", type=Path, default=os.environ.get("ROBOTWIN_ROOT", ROOT / "third_party/RoboTwin"))
    measurement = parser.add_argument_group("Optional run settings (defaults follow the paper)")
    for name, kind, description in (
        ("num_inference_steps", int, "Integration steps, default: 10"),
        ("sigma_shift", float, "Inference schedule shift, default: 5.0"),
        ("sag_residual_window_size", int, "Residual M, default: 4 for LIBERO/Plus, 8 for RoboTwin"),
        ("sag_residual_threshold", float, "Residual delta, default: 0.05 for LIBERO/Plus, 0.1 for RoboTwin"),
        ("sag_coupling_window_size", int, "Coupling M, default: 4"),
        ("sag_coupling_lambda", float, "Coupling lambda, default: 0.1"),
        ("sag_coupling_lambda_last_step", optional_float,
         "Positive final-step lambda, default: none for LIBERO/Plus, 0.01 for RoboTwin. Use none to keep lambda unchanged"),
        ("warmup", int, "Warmup runs per observation and stream, default: 5"),
        ("iterations", int, "Timed runs per observation and stream, default: 10"),
    ):
        measurement.add_argument("--" + name.replace("_", "-"), type=kind,
                                 default=argparse.SUPPRESS, help=description)
    args = parser.parse_args(argv)
    settings = paper_settings(args.benchmark)
    overrides = {key: vars(args)[key] for key in settings if key in vars(args)}
    if overrides and args.action != "run":
        parser.error("Sampling and timing overrides apply to run, not capture")
    settings.update(overrides)
    try:
        validate_settings(settings)
    except ValueError as error:
        parser.error(str(error))
    args.measurement_settings = settings
    if args.action != "capture" and (args.tasks or args.clean_tasks or args.randomized_tasks):
        parser.error("Select tasks during capture. The run command reuses the saved inputs")
    if args.benchmark == "robotwin" and args.tasks:
        parser.error("Use --clean-tasks and --randomized-tasks for RoboTwin")
    if args.benchmark != "robotwin" and (args.clean_tasks or args.randomized_tasks):
        parser.error("--clean-tasks and --randomized-tasks are for RoboTwin")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if not args.gpu or "," in args.gpu:
        parser.error("Select one GPU for sequential latency evaluation")
    checkpoint = "robotwin/step_029355.pt" if args.benchmark == "robotwin" else "libero/step_021700.pt"
    args.checkpoint = (args.checkpoint or ROOT / "checkpoints/fasterwam_release" / checkpoint).resolve()
    args.dataset_stats = (args.dataset_stats or args.checkpoint.with_name("dataset_stats.json")).resolve()
    args.input_dir = (args.input_dir or ROOT / "outputs/latency" / args.benchmark / "inputs").resolve()
    args.output_dir = (args.output_dir or ROOT / "outputs/latency" / args.benchmark).resolve()
    args.methods = list(dict.fromkeys(args.methods))
    args.robotwin_root = args.robotwin_root.resolve()
    return args


def validate_inputs(benchmark, metadata):
    """Allow custom and repeated tasks while checking the initial-observation protocol."""
    if not metadata:
        raise ValueError("No captured inputs found")
    if benchmark in {"libero", "libero-plus"}:
        for row in metadata:
            if (row.get("benchmark") != benchmark or row.get("task_suite") not in SUITES
                    or type(row.get("task_id")) is not int or row["task_id"] < 0
                    or row.get("initial_state_index") != 0):
                raise ValueError("Capture a valid suite/task at initial state 0 using the matching benchmark")
    else:
        if len(metadata) != 9 or Counter(row.get("task_config") for row in metadata) != {
            "demo_clean": 6, "demo_randomized": 3,
        }:
            raise ValueError("RoboTwin requires the nine saved inputs: six clean and three randomized")
        for row in metadata:
            if (row.get("benchmark") != "robotwin" or not row.get("task_name")
                    or not isinstance(row.get("raw_seed"), int)
                    or row.get("episode_index") != 0 or row.get("replan_idx") != 0):
                raise ValueError("RoboTwin input metadata must identify task, raw_seed, episode_index=0 and replan_idx=0")


def selected_tasks(args):
    if args.benchmark != "robotwin":
        selected = []
        for entry in args.tasks or [f"{suite}:0" for suite in SUITES]:
            suite, separator, task = entry.partition(":")
            if not separator or suite not in SUITES or not task.isdecimal():
                raise ValueError(f"Invalid task {entry!r}. Use a LIBERO suite followed by :task_id")
            selected.append((suite, int(task)))
        return selected
    from experiments.robotwin.run_robotwin_benchmark import select_tasks

    available = sorted(select_tasks(args.robotwin_root, ["all"]))
    rng = random.Random(args.seed)
    defaults = rng.choices(available, k=9)
    clean = args.clean_tasks or defaults[:6]
    randomized = args.randomized_tasks or defaults[6:]
    # Validate names, but preserve the user's ordering and repeated entries.
    select_tasks(args.robotwin_root, clean + randomized)
    return [("demo_clean", task) for task in clean] + [("demo_randomized", task) for task in randomized]


def capture_plan(args):
    common = [path_override("ckpt", args.checkpoint),
              path_override("EVALUATION.dataset_stats_path", args.dataset_stats), "seed=42"]
    plan = []
    for index, (group, task) in enumerate(selected_tasks(args)):
        output = args.input_dir / f"{index:03d}_{group}_{task}.pt"
        if args.benchmark == "libero":
            command = [sys.executable, str(ROOT / "scripts/capture_libero_latency_samples.py"), *common,
                       f"EVALUATION.task_suite_name={group}", f"EVALUATION.task_id={task}",
                       "+LATENCY_CAPTURE.num_samples=1", path_override("+LATENCY_CAPTURE.output_path", output)]
        elif args.benchmark == "libero-plus":
            command = [sys.executable, str(ROOT / "scripts/capture_libero_plus_latency_inputs.py"), *common,
                       "+LATENCY_PLUS_CAPTURE.task_file=null", "+LATENCY_PLUS_CAPTURE.num_samples=1",
                       f"+LATENCY_PLUS_CAPTURE.task_suite={group}", f"+LATENCY_PLUS_CAPTURE.task_id={task}",
                       path_override("+LATENCY_PLUS_CAPTURE.output_path", output)]
        else:
            command = [sys.executable, str(ROOT / "experiments/robotwin/freeze_robotwin_seeds.py"),
                       "--output", str(output.with_suffix(".seed.json")), "--target-count", "1",
                       "--capture-output", str(output), "--capture-dataset-stats", str(args.dataset_stats),
                       "--", "--config", str(ROOT / "experiments/robotwin/fasterwam_policy/deploy_policy.yml"),
                       "--overrides", "--task_name", task, "--task_config", group,
                       "--seed", str(args.seed), "--instruction_type", "unseen", "--eval_num_episodes", "1"]
        plan.append((output, command))
    return plan


def capture_commands(args):
    return [command for _, command in capture_plan(args)]


def input_paths(input_dir, benchmark):
    manifest_path = input_dir / "manifest.json"
    if not manifest_path.exists():
        return sorted(input_dir.glob("*.pt"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest.get("benchmark") != benchmark:
        raise ValueError("Input capture is incomplete or belongs to a different benchmark. Rerun capture")
    paths = [(input_dir / name).resolve() for name in manifest["files"]]
    if not paths or any(not path.is_relative_to(input_dir.resolve()) or not path.is_file() for path in paths):
        raise ValueError("Captured input files are missing or outside the input directory")
    return paths


def benchmark_command(args, sample, method, output):
    config = {"libero": "sim_libero", "libero-plus": "sim_libero_plus", "robotwin": "sim_robotwin"}[args.benchmark]
    settings = args.measurement_settings
    sampling = [f"+LATENCY_BENCHMARK.{key}={json.dumps(value)}"
                for key, value in settings.items() if key != "sigma_shift"]
    return [sys.executable, str(ROOT / "scripts/benchmark_fasterwam_latency.py"),
            "--config-name", config, path_override("ckpt", args.checkpoint), "seed=42", "mixed_precision=bf16",
            "EVALUATION.device=cuda", "EVALUATION.rand_device=cpu", f"EVALUATION.sigma_shift={settings['sigma_shift']}",
            path_override("+LATENCY_BENCHMARK.sample_path", sample), path_override("+LATENCY_BENCHMARK.output_path", output),
            f"+LATENCY_BENCHMARK.action_infer_mode={method}", "+LATENCY_BENCHMARK.model_seed=42",
            f"+LATENCY_BENCHMARK.benchmark={args.benchmark}",
            "+LATENCY_BENCHMARK.action_horizon=32", "+LATENCY_BENCHMARK.sample_index=0",
            "+LATENCY_BENCHMARK.compile_action_infer=false", *sampling]


def observation_means(report, method, benchmark, settings=None):
    settings = paper_settings(benchmark) if settings is None else settings
    runs = report["sag_coupling_replan_stream_runs"]
    expected = 8 if method == "sag_coupling" and benchmark != "robotwin" else 1
    if len(runs) != expected:
        raise ValueError(f"Expected {expected} random streams for {method} on {benchmark}")
    if expected == 8 and [run["stream_index"] for run in runs] != list(range(8)):
        raise ValueError("Coupling stream indices must be 0 through 7")
    per_stream = []
    for run in runs:
        means = {}
        for stage in STAGES:
            metric = run["metrics"][stage]
            samples = metric["cuda_event_ms"]["samples_ms"]
            if metric["warmup_count"] != settings["warmup"] or len(samples) != settings["iterations"]:
                raise ValueError("Warmup and measurement counts do not match the selected settings")
            if any(not math.isfinite(value) or value < 0 for value in samples):
                raise ValueError("Latency samples must be finite and non-negative")
            means[stage] = fmean(samples)
        per_stream.append(means)
    return {stage: fmean(row[stage] for row in per_stream) for stage in STAGES}


def latency_standard_deviations(reports, groups, means):
    """Sample SD of raw timings, with the same suite/observation weights as the mean.

    Each group has equal weight, then each observation in that group, then
    each stream and timed repetition. Divide the weighted variance by
    1 - sum(w**2), which reduces to the usual n - 1 correction for equal weights.
    """
    counts = Counter(groups)
    result = {}
    for stage in STAGES:
        variance_terms = []
        squared_weights = []
        sample_count = 0
        for report, group in zip(reports, groups):
            streams = report["sag_coupling_replan_stream_runs"]
            for stream in streams:
                samples = stream["metrics"][stage]["cuda_event_ms"]["samples_ms"]
                weight = 1.0 / (len(counts) * counts[group] * len(streams) * len(samples))
                variance_terms.append(weight * math.fsum((value - means[stage]) ** 2 for value in samples))
                squared_weights.append(len(samples) * weight ** 2)
                sample_count += len(samples)
        correction = 1.0 - math.fsum(squared_weights)
        result[stage] = math.sqrt(math.fsum(variance_terms) / correction) if sample_count > 1 else 0.0
    return result


def summarize(reports, benchmark, settings=None):
    settings = paper_settings(benchmark) if settings is None else dict(settings)
    validate_settings(settings)
    rows = []
    identities = None
    hardware = None
    for method, method_reports in reports.items():
        validate_inputs(benchmark, [r["captured_input_metadata"] for r in method_reports])
        current = [r["captured_input_path"] for r in method_reports]
        if identities is not None and identities != current:
            raise ValueError("All methods must use the same saved inputs in the same order")
        identities = current
        for report in method_reports:
            work = report["workload"]
            if (work["action_infer_mode"] != method or work["num_inference_steps"] != settings["num_inference_steps"]
                    or work["action_horizon"] != 32 or work["sample_index"] != 0
                    or work["model_seed"] != 42 or work["sigma_shift"] != settings["sigma_shift"]
                    or work["compile_action_infer"] or work["dtype"] != "torch.bfloat16"):
                raise ValueError("Latency report does not match the selected workload")
            if method == "sag_residual":
                expected = (settings["sag_residual_window_size"], settings["sag_residual_threshold"])
                if (work["sag_residual_window_size"], work["sag_residual_threshold"]) != expected:
                    raise ValueError("Residual parameters do not match the selected settings")
            if method == "sag_coupling":
                if (work["sag_coupling_window_size"] != settings["sag_coupling_window_size"]
                        or work["sag_coupling_lambda"] != settings["sag_coupling_lambda"]
                        or work["sag_coupling_lambda_last_step"] != settings["sag_coupling_lambda_last_step"]
                        or work["sag_coupling_draft_mode"] != "frozen_clean_action"
                        or not work["sag_coupling_reuse_rejected_clean_action"]):
                    raise ValueError("Coupling parameters do not match the selected settings")
            device = report["environment"]
            if hardware is not None and hardware != device:
                raise ValueError("All latency comparisons must use the same hardware and software environment")
            hardware = device
        observations = [observation_means(r, method, benchmark, settings) for r in method_reports]
        groups = ([r["captured_input_metadata"]["task_suite"] for r in method_reports]
                  if benchmark != "robotwin" else ["all"] * len(observations))
        means = {stage: fmean(fmean(o[stage] for o, group in zip(observations, groups) if group == key)
                             for key in dict.fromkeys(groups)) for stage in STAGES}
        deviations = latency_standard_deviations(method_reports, groups, means)
        row = dict(method=method)
        for stage in STAGES:
            row[f"{stage}_ms"] = means[stage]
            row[f"{stage}_std_ms"] = deviations[stage]
        rows.append(row)
    base = next((row for row in rows if row["method"] == "base"), None)
    for row in rows:
        for stage in ("action", "overall"):
            row[f"{stage}_speedup"] = base[f"{stage}_ms"] / row[f"{stage}_ms"] if base and row[f"{stage}_ms"] > 0 else None
    return dict(benchmark=benchmark, timing="cuda_events", environment=hardware, measurement_settings=settings,
                aggregation=("mean over repetitions, then streams, then equally over observations"
                             if benchmark == "robotwin" else
                             "mean over repetitions, streams, and observations within each suite, then equally over selected suites"),
                standard_deviation="weighted sample SD over raw timed repetitions across observations and streams, "
                                   "using the mean's group weights and correction 1 - sum(w^2), with normalized weights w, "
                                   "and zero for a single measurement",
                inputs=identities, results=rows)


def main():
    args = parse_args()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu)
    if args.action == "capture":
        input_dir = args.input_dir
        # Keep previous captures intact and prevent partial captures from being timed.
        args.input_dir = input_dir / f"capture_{uuid.uuid4().hex[:12]}"
        plan = capture_plan(args)
        args.input_dir.mkdir(parents=True, exist_ok=True)
        manifest = dict(benchmark=args.benchmark, status="capturing",
                        files=[path.relative_to(input_dir).as_posix() for path, _ in plan])
        manifest_path = input_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for output, command in plan:
            print(f"Capturing {output.stem}", flush=True)
            subprocess.run(command, cwd=args.robotwin_root if args.benchmark == "robotwin" else ROOT,
                           env=env, check=True)
        from fasterwam.utils.latency_samples import load_latency_samples

        validate_inputs(args.benchmark, [load_latency_samples(path).metadata for path, _ in plan])
        manifest["status"] = "complete"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {len(plan)} observations to {input_dir}")
        return
    from fasterwam.utils.latency_samples import load_latency_samples

    samples = input_paths(args.input_dir, args.benchmark)
    validate_inputs(args.benchmark, [load_latency_samples(path).metadata for path in samples])
    reports = {}
    for method in args.methods:
        reports[method] = []
        for sample in samples:
            output = args.output_dir / method / f"{sample.stem}.json"
            subprocess.run(benchmark_command(args, sample, method, output), cwd=ROOT, env=env, check=True)
            reports[method].append(json.loads(output.read_text(encoding="utf-8")))
    summary = summarize(reports, args.benchmark, args.measurement_settings)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary["results"][0]))
        writer.writeheader()
        writer.writerows(summary["results"])
    print(json.dumps(summary["results"], indent=2))
    print(f"Saved latency summaries to {args.output_dir}")


if __name__ == "__main__":
    main()
