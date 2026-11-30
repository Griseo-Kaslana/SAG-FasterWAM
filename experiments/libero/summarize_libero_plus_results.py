"""Summarize a fixed LIBERO-plus task subset by official perturbation category."""

import csv
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any


CATEGORY_NAMES = {
    "Camera Viewpoints": "Camera",
    "Robot Initial States": "Robot",
    "Language Instructions": "Language",
    "Light Conditions": "Light",
    "Background Textures": "Background",
    "Sensor Noise": "Noise",
    "Objects Layout": "Layout",
}

SAG_COUPLING_METRICS = (
    "accepted_steps",
    "rejected_steps",
    "target_calls",
    "target_steps",
    "reflection_count",
    "cache_hits",
    "cache_stores",
    "cache_invalidations",
    "accepted_prefix_length",
    "delta_norm",
    "theoretical_acceptance_probability",
    "actual_acceptance",
)


def _combine_numeric_summaries(summaries: list[dict[str, Any]]) -> dict[str, float | int]:
    """Combine sample mean/std summaries without discarding their observation counts."""
    valid = [summary for summary in summaries if int(summary.get("count", 0)) > 0]
    total_count = sum(int(summary["count"]) for summary in valid)
    if total_count == 0:
        return {"count": 0, "mean": 0.0, "std": 0.0}

    mean = sum(
        int(summary["count"]) * float(summary["mean"])
        for summary in valid
    ) / total_count
    sum_squared_deviations = sum(
        (int(summary["count"]) - 1) * float(summary.get("std", 0.0)) ** 2
        + int(summary["count"]) * (float(summary["mean"]) - mean) ** 2
        for summary in valid
    )
    std = (
        math.sqrt(sum_squared_deviations / (total_count - 1))
        if total_count > 1
        else 0.0
    )
    return {"count": total_count, "mean": float(mean), "std": float(std)}


def _summarize_sag_coupling_results(results: Iterable[dict]) -> dict[str, Any] | None:
    task_summaries = [
        result["sag_coupling_statistics"]
        for result in results
        if isinstance(result.get("sag_coupling_statistics"), dict)
    ]
    if not task_summaries:
        return None

    summary: dict[str, Any] = {
        "task_count": len(task_summaries),
        "replan_count": sum(int(stats.get("replan_count", 0)) for stats in task_summaries),
    }
    for metric in SAG_COUPLING_METRICS:
        metric_summaries = [
            stats[metric]
            for stats in task_summaries
            if isinstance(stats.get(metric), dict)
        ]
        summary[metric] = _combine_numeric_summaries(metric_summaries)
    return summary


def _load_expected_results(
    output_dir: Path,
    expected_tasks: set[tuple[str, int]],
) -> dict[tuple[str, int], dict]:
    results: dict[tuple[str, int], dict] = {}
    for result_path in sorted(output_dir.glob("*/gpu*_task*_results.json")):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        try:
            key = (str(result["task_suite"]), int(result["task_id"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid result metadata in {result_path}") from exc
        if result.get("task_id_is_zero_based") is not True:
            raise ValueError(f"Result does not declare a zero-based task ID: {result_path}")
        if key not in expected_tasks:
            raise ValueError(f"Unexpected result task: {key}")
        if key in results:
            raise ValueError(f"Duplicate result task: {key}")
        results[key] = result

    missing = sorted(expected_tasks.difference(results))
    if missing:
        raise ValueError(f"missing result tasks: {missing}")
    return results


def _classification_index(classification_path: Path) -> dict[tuple[str, int], dict]:
    raw = json.loads(classification_path.read_text(encoding="utf-8"))
    indexed: dict[tuple[str, int], dict] = {}
    for suite_name, entries in raw.items():
        for entry in entries:
            key = (str(suite_name), int(entry["id"]))
            if key in indexed:
                raise ValueError(f"Duplicate classification entry: {key}")
            indexed[key] = entry
    return indexed


def _protocol_label(
    output_dir: Path,
    expected_tasks: set[tuple[str, int]],
) -> str:
    total_task_count = len(expected_tasks)
    manifest_path = output_dir / "task_manifest.json"
    if not manifest_path.is_file():
        return f"LIBERO-plus fixed subset (n={total_task_count})"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_count = int(manifest.get("total_task_count", -1))
    if manifest_count != total_task_count:
        raise ValueError(
            "Task manifest count does not match the expected result tasks: "
            f"manifest={manifest_count}, expected={total_task_count}."
        )
    selected_task_ids = manifest.get("selected_task_ids")
    if not isinstance(selected_task_ids, dict):
        raise ValueError("Task manifest selections are missing or invalid.")
    manifest_tasks = {
        (str(suite_name), int(task_id))
        for suite_name, task_ids in selected_task_ids.items()
        for task_id in task_ids
    }
    if manifest_tasks != expected_tasks:
        raise ValueError(
            "Task manifest selections do not match the expected result tasks: "
            f"missing={sorted(expected_tasks - manifest_tasks)}, "
            f"unexpected={sorted(manifest_tasks - expected_tasks)}."
        )
    ratio = manifest.get("task_sample_ratio")
    seed = manifest.get("task_sample_seed")
    if ratio is None or seed is None:
        return f"LIBERO-plus fixed subset (n={total_task_count})"
    percent = f"{100.0 * float(ratio):g}%"
    return f"LIBERO-plus {percent} fixed subset (seed={seed}, n={total_task_count})"


def summarize_libero_plus_results(
    output_dir: str | Path,
    classification_path: str | Path,
    expected_tasks: Iterable[tuple[str, int]],
) -> dict:
    """Write official-category rates for exactly the supplied Plus task subset."""
    output_dir = Path(output_dir)
    expected_task_list = [(str(suite), int(task_id)) for suite, task_id in expected_tasks]
    expected_task_set = set(expected_task_list)
    if len(expected_task_set) != len(expected_task_list):
        raise ValueError("Expected task list contains duplicates.")
    if not expected_task_set:
        raise ValueError("Expected task list is empty.")

    results = _load_expected_results(output_dir, expected_task_set)
    classifications = _classification_index(Path(classification_path))
    categories = {
        name: {"task_count": 0, "total_episodes": 0, "successes": 0}
        for name in CATEGORY_NAMES.values()
    }

    for (suite_name, task_id), result in results.items():
        classification_key = (suite_name, task_id + 1)
        classification = classifications.get(classification_key)
        if classification is None:
            raise ValueError(f"Missing classification entry: {classification_key}")
        task_name = result.get("task_name")
        if task_name != classification.get("name"):
            raise ValueError(
                "task name mismatch for "
                f"{suite_name},{task_id}: result={task_name!r}, "
                f"classification={classification.get('name')!r}"
            )
        category_name = CATEGORY_NAMES.get(classification.get("category"))
        if category_name is None:
            raise ValueError(
                f"Unknown LIBERO-plus category: {classification.get('category')!r}"
            )
        total_episodes = result.get("total_episodes")
        successes = result.get("successes")
        if (type(total_episodes) is not int or total_episodes <= 0
                or type(successes) is not int or not 0 <= successes <= total_episodes):
            raise ValueError(
                "Invalid LIBERO-plus episode counts: "
                f"successes={successes}, total_episodes={total_episodes} "
                f"for {suite_name},{task_id}."
            )
        categories[category_name]["task_count"] += 1
        categories[category_name]["total_episodes"] += total_episodes
        categories[category_name]["successes"] += successes

    for stats in categories.values():
        episode_count = stats["total_episodes"]
        stats["success_rate"] = (
            100.0 * stats["successes"] / episode_count if episode_count else None
        )

    total_successes = sum(stats["successes"] for stats in categories.values())
    total_task_count = len(expected_task_set)
    total_episodes = sum(stats["total_episodes"] for stats in categories.values())
    summary = {
        "protocol": _protocol_label(output_dir, expected_task_set),
        "categories": categories,
        "total": {
            "task_count": total_task_count,
            "total_episodes": total_episodes,
            "successes": total_successes,
            "success_rate": 100.0 * total_successes / total_episodes,
        },
    }
    sag_coupling_statistics = _summarize_sag_coupling_results(results.values())
    if sag_coupling_statistics is not None:
        summary["sag_coupling_statistics"] = sag_coupling_statistics
        (output_dir / "libero_plus_sag_coupling_summary.json").write_text(
            json.dumps(sag_coupling_statistics, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    (output_dir / "libero_plus_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "libero_plus_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["category", "task_count", "total_episodes", "successes", "success_rate"],
        )
        writer.writeheader()
        for category_name, stats in categories.items():
            writer.writerow({"category": category_name, **stats})
        writer.writerow({"category": "Total", **summary["total"]})
    return summary
