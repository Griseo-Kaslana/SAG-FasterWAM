"""SAG-Residual replan statistics and representative-episode artifacts."""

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
)


def _numeric_summary(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "mean": float(fmean(values)),
        "std": float(stdev(values)) if len(values) > 1 else 0.0,
    }


def _sag_residual_stats(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    stats = record.get("sag_residual_stats")
    return stats if isinstance(stats, Mapping) else None


def summarize_sag_residual_records(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Summarize SAG-Residual decisions once per generated action chunk."""
    metric_values = {name: [] for name in _CHUNK_METRICS}
    prefix_lengths: list[float] = []
    replan_count = 0

    for record in records:
        stats = _sag_residual_stats(record)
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
                metric_values[name].append(value)
            prefixes = stats.get("accepted_prefix_lengths", [])
            if isinstance(prefixes, Sequence) and not isinstance(prefixes, (str, bytes)):
                prefix_lengths.extend(
                    float(value)
                    for value in prefixes
                    if isinstance(value, (int, float))
                )

    if replan_count == 0:
        return None

    return {
        "replan_count": replan_count,
        **{
            name: _numeric_summary(values)
            for name, values in metric_values.items()
        },
        "accepted_prefix_length": _numeric_summary(prefix_lengths),
    }


def build_sag_residual_episode_curve(
    records: Sequence[Mapping[str, Any]],
    *,
    output_dir: str | Path,
    task_id: int,
    preferred_episode_idx: int = 0,
) -> dict[str, Any]:
    """Write a JSON/PNG SAG-Residual decision curve for one recorded episode."""
    sag_residual_records = [record for record in records if _sag_residual_stats(record) is not None]
    if not sag_residual_records:
        raise ValueError("Cannot build a SAG-Residual curve without SAG-Residual records.")

    available_episodes = sorted(
        {
            int(record["episode_idx"])
            for record in sag_residual_records
            if isinstance(record.get("episode_idx"), int)
        }
    )
    if not available_episodes:
        raise ValueError("SAG-Residual records must include integer `episode_idx` metadata.")
    episode_idx = (
        preferred_episode_idx
        if preferred_episode_idx in available_episodes
        else available_episodes[0]
    )
    episode_records = sorted(
        (
            record
            for record in sag_residual_records
            if record.get("episode_idx") == episode_idx
        ),
        key=lambda record: int(record["replan_idx"]),
    )
    if not episode_records:
        raise ValueError(f"No SAG-Residual records for episode {episode_idx}.")

    curve = {
        "task_id": int(task_id),
        "episode_idx": episode_idx,
        "replan_indices": [int(record["replan_idx"]) for record in episode_records],
        "target_calls": [
            int(_sag_residual_stats(record)["target_calls"])
            for record in episode_records
        ],
        "accepted_steps": [
            int(_sag_residual_stats(record)["accepted_steps"])
            for record in episode_records
        ],
        "rejected_steps": [
            int(_sag_residual_stats(record)["rejected_steps"])
            for record in episode_records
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

    figure, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    x_values = curve["replan_indices"]
    axis.plot(x_values, curve["target_calls"], marker="o", label="Action DiT forwards")
    axis.plot(x_values, curve["accepted_steps"], marker="s", label="Accepted candidates")
    axis.plot(x_values, curve["rejected_steps"], marker="x", label="Euler recoveries")
    axis.set_xlabel("Policy replan index")
    axis.set_ylabel("Count per action chunk")
    axis.set_title(f"SAG-Residual task {task_id}, episode {episode_idx}")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.savefig(png_path, dpi=160)
    plt.close(figure)

    return {**curve, "json_path": str(json_path), "png_path": str(png_path)}
