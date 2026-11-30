"""Render task-evaluation latency measurements and their runtime configuration."""

from pathlib import Path


def write_latency_readme(path: Path, summary: dict, run_metadata: dict | None = None) -> None:
    metrics = summary.get("measured", {})
    metadata = run_metadata or {}
    lines = [
        "# LIBERO Inference Latency",
        "",
        "`latency_ms.model_infer_action` measures the complete model API call with "
        "GPU synchronization before and after the call, using wall-clock time.",
        "Image preprocessing, cached text encoding, and action postprocessing are excluded.",
        "",
        "## Measurements",
        "",
        "Only recorded metrics are listed. Counts exclude warmup calls. "
        "Standard deviations are sample standard deviations.",
        "",
        "| Metric | Count | Mean (ms) | Std (ms) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, stats in sorted(metrics.items()):
        lines.append(f"| {name} | {stats['count']} | {stats['mean']:.3f} | {stats['std']:.3f} |")
    if not metrics:
        lines.append("| No measurements | 0 | — | — |")
    lines.extend(["", "## Run Configuration", ""])
    fields = (
        ("Task suite", "task_suite"),
        ("Task ID", "task_id"),
        ("Checkpoint", "checkpoint"),
        ("Device", "device_name"),
        ("Model dtype", "model_dtype"),
        ("Input height", "input_height"),
        ("Input width", "input_width"),
        ("Action horizon", "action_horizon"),
        ("Integration steps", "num_inference_steps"),
        ("Warmup calls per episode", "warmup_replans"),
        ("Timed calls per episode (limit)", "measure_replans"),
        ("Timing protocol", "timing_protocol"),
        ("Model seed", "model_seed"),
        ("Environment seed", "input_seed"),
    )
    lines.extend(f"- {label}: {metadata.get(key, '—')}" for label, key in fields)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
