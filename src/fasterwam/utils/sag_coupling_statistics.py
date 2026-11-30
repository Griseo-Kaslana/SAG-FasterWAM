"""SAG-Coupling speculative-sampling diagnostics and representative curves."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, Mapping, Sequence


_CHUNK_METRICS = (
    "accepted_steps",
    "rejected_steps",
    "target_calls",
    "target_steps",
    "reflection_count",
    "cache_hits",
    "cache_stores",
    "cache_invalidations",
)


def _numeric_summary(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "mean": float(fmean(values)) if values else 0.0,
        "std": float(stdev(values)) if len(values) > 1 else 0.0,
    }


def _sag_coupling_stats(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    stats = record.get("sag_coupling_stats")
    return stats if isinstance(stats, Mapping) else None


def _flatten_windows(stats: Mapping[str, Any], name: str) -> list[float]:
    windows = stats.get(name, [])
    if not isinstance(windows, Sequence) or isinstance(windows, (str, bytes)):
        return []
    values: list[float] = []
    for window in windows:
        if not isinstance(window, Sequence) or isinstance(window, (str, bytes)):
            continue
        values.extend(float(value) for value in window if isinstance(value, (int, float, bool)))
    return values


def summarize_sag_coupling_records(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Summarize one SAG-Coupling diagnostic record per generated action chunk."""
    chunk_values = {name: [] for name in _CHUNK_METRICS}
    prefix_lengths: list[float] = []
    delta_norms: list[float] = []
    theoretical_probabilities: list[float] = []
    actual_acceptances: list[float] = []
    replan_count = 0

    for record in records:
        stats = _sag_coupling_stats(record)
        if stats is None:
            continue
        values: dict[str, float] = {}
        for name in _CHUNK_METRICS:
            value = stats.get(name)
            if not isinstance(value, (int, float)):
                break
            values[name] = float(value)
        else:
            replan_count += 1
            for name, value in values.items():
                chunk_values[name].append(value)
            prefixes = stats.get("accepted_prefix_lengths", [])
            if isinstance(prefixes, Sequence) and not isinstance(prefixes, (str, bytes)):
                prefix_lengths.extend(
                    float(value) for value in prefixes if isinstance(value, (int, float))
                )
            delta_norms.extend(_flatten_windows(stats, "delta_norms"))
            theoretical_probabilities.extend(
                _flatten_windows(stats, "theoretical_acceptance_probabilities")
            )
            actual_acceptances.extend(_flatten_windows(stats, "actual_acceptances"))

    if replan_count == 0:
        return None

    return {
        "replan_count": replan_count,
        **{name: _numeric_summary(values) for name, values in chunk_values.items()},
        "accepted_prefix_length": _numeric_summary(prefix_lengths),
        "delta_norm": _numeric_summary(delta_norms),
        "theoretical_acceptance_probability": _numeric_summary(theoretical_probabilities),
        "actual_acceptance": _numeric_summary(actual_acceptances),
    }


def _window_mean(stats: Mapping[str, Any], name: str) -> float:
    values = _flatten_windows(stats, name)
    return float(fmean(values)) if values else 0.0


def build_sag_coupling_episode_curve(
    records: Sequence[Mapping[str, Any]],
    *,
    output_dir: str | Path,
    task_id: int,
    preferred_episode_idx: int = 0,
) -> dict[str, Any]:
    """Write target-call and acceptance diagnostics for one episode."""
    sag_coupling_records = [record for record in records if _sag_coupling_stats(record) is not None]
    if not sag_coupling_records:
        raise ValueError("Cannot build a SAG-Coupling curve without SAG-Coupling records.")
    available_episodes = sorted(
        {
            int(record["episode_idx"])
            for record in sag_coupling_records
            if isinstance(record.get("episode_idx"), int)
        }
    )
    if not available_episodes:
        raise ValueError("SAG-Coupling records must include integer `episode_idx` metadata.")
    episode_idx = (
        preferred_episode_idx
        if preferred_episode_idx in available_episodes
        else available_episodes[0]
    )
    episode_records = sorted(
        (record for record in sag_coupling_records if record.get("episode_idx") == episode_idx),
        key=lambda record: int(record["replan_idx"]),
    )
    if not episode_records:
        raise ValueError(f"No SAG-Coupling records for episode {episode_idx}.")

    stats_by_record = [_sag_coupling_stats(record) for record in episode_records]
    curve = {
        "task_id": int(task_id),
        "episode_idx": episode_idx,
        "replan_indices": [int(record["replan_idx"]) for record in episode_records],
        "target_calls": [int(stats["target_calls"]) for stats in stats_by_record],
        "accepted_steps": [int(stats["accepted_steps"]) for stats in stats_by_record],
        "rejected_steps": [int(stats["rejected_steps"]) for stats in stats_by_record],
        "mean_delta_norm": [_window_mean(stats, "delta_norms") for stats in stats_by_record],
        "theoretical_acceptance_rate": [
            _window_mean(stats, "theoretical_acceptance_probabilities")
            for stats in stats_by_record
        ],
        "actual_acceptance_rate": [
            _window_mean(stats, "actual_acceptances") for stats in stats_by_record
        ],
    }

    artifact_dir = Path(output_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    stem = f"representative_episode_task{task_id}_trial{episode_idx}"
    json_path = artifact_dir / f"{stem}.json"
    png_path = artifact_dir / f"{stem}.png"
    json_path.write_text(json.dumps(curve, indent=2, sort_keys=True), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(8, 7), constrained_layout=True, sharex=True)
    x_values = curve["replan_indices"]
    axes[0].plot(x_values, curve["target_calls"], marker="o", label="Action DiT forwards")
    axes[0].plot(x_values, curve["accepted_steps"], marker="s", label="Accepted steps")
    axes[0].plot(x_values, curve["rejected_steps"], marker="x", label="Reflections")
    axes[0].set_ylabel("Count per action chunk")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].plot(
        x_values,
        curve["theoretical_acceptance_rate"],
        marker="o",
        label="Theoretical acceptance",
    )
    axes[1].plot(
        x_values,
        curve["actual_acceptance_rate"],
        marker="s",
        label="Actual acceptance",
    )
    axes[1].plot(x_values, curve["mean_delta_norm"], marker="x", label="Mean delta norm")
    axes[1].set_xlabel("Policy replan index")
    axes[1].set_ylabel("Rate / norm")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    figure.savefig(png_path, dpi=160)
    plt.close(figure)

    return {**curve, "json_path": str(json_path), "png_path": str(png_path)}
