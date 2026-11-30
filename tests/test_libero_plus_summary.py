import json

import pytest

from experiments.libero.summarize_libero_plus_results import summarize_libero_plus_results


EXPECTED = [("libero_10", 0), ("libero_10", 1)]


def _write_results(tmp_path, records) -> None:
    suite_dir = tmp_path / "libero_10"
    suite_dir.mkdir(exist_ok=True)
    for task_id, task_name, successes in records:
        payload = {
            "task_suite": "libero_10",
            "task_id": task_id,
            "task_id_is_zero_based": True,
            "task_name": task_name,
            "successes": successes,
            "total_episodes": 1,
        }
        (suite_dir / f"gpu0_task{task_id}_results.json").write_text(json.dumps(payload))


def _write_classification(tmp_path) -> str:
    path = tmp_path / "task_classification.json"
    payload = {
        "libero_10": [
            {"id": 1, "name": "a", "category": "Camera Viewpoints"},
            {"id": 2, "name": "b", "category": "Sensor Noise"},
        ]
    }
    path.write_text(json.dumps(payload))
    return str(path)


def test_plus_summary_uses_category_micro_averages(tmp_path) -> None:
    _write_results(tmp_path, [(0, "a", 1), (1, "b", 0)])
    (tmp_path / "task_manifest.json").write_text(
        json.dumps(
            {
                "task_sample_ratio": 0.15,
                "task_sample_seed": 42,
                "total_task_count": 2,
                "selected_task_ids": {"libero_10": [0, 1]},
            }
        )
    )

    summary = summarize_libero_plus_results(tmp_path, _write_classification(tmp_path), EXPECTED)

    assert summary["protocol"] == "LIBERO-plus 15% fixed subset (seed=42, n=2)"
    assert summary["categories"]["Camera"]["success_rate"] == 100.0
    assert summary["categories"]["Noise"]["success_rate"] == 0.0
    assert summary["total"]["success_rate"] == 50.0
    assert (tmp_path / "libero_plus_summary.json").is_file()
    assert (tmp_path / "libero_plus_summary.csv").is_file()


def test_plus_summary_rejects_missing_or_mismatched_tasks(tmp_path) -> None:
    classification = _write_classification(tmp_path)
    _write_results(tmp_path, [(0, "a", 1)])

    with pytest.raises(ValueError, match="missing"):
        summarize_libero_plus_results(tmp_path, classification, EXPECTED)

    _write_results(tmp_path, [(1, "not-b", 0)])
    with pytest.raises(ValueError, match="task name mismatch"):
        summarize_libero_plus_results(tmp_path, classification, EXPECTED)


def test_plus_summary_rejects_a_manifest_for_different_task_ids(tmp_path) -> None:
    _write_results(tmp_path, [(0, "a", 1), (1, "b", 0)])
    (tmp_path / "task_manifest.json").write_text(
        json.dumps(
            {
                "task_sample_ratio": 0.15,
                "task_sample_seed": 42,
                "total_task_count": 2,
                "selected_task_ids": {"libero_10": [0, 2]},
            }
        )
    )

    with pytest.raises(ValueError, match="selections"):
        summarize_libero_plus_results(tmp_path, _write_classification(tmp_path), EXPECTED)


def test_plus_summary_combines_sag_coupling_statistics_by_observation_count(tmp_path) -> None:
    _write_results(tmp_path, [(0, "a", 1), (1, "b", 0)])
    per_task = [
        {"replan_count": 2, "target_calls": {"count": 2, "mean": 2.0, "std": 2**0.5}},
        {"replan_count": 1, "target_calls": {"count": 1, "mean": 5.0, "std": 0.0}},
    ]
    for task_id, stats in enumerate(per_task):
        path = tmp_path / "libero_10" / f"gpu0_task{task_id}_results.json"
        payload = json.loads(path.read_text())
        payload["sag_coupling_statistics"] = stats
        path.write_text(json.dumps(payload))

    summary = summarize_libero_plus_results(tmp_path, _write_classification(tmp_path), EXPECTED)

    sag_coupling = summary["sag_coupling_statistics"]
    assert sag_coupling["task_count"] == 2
    assert sag_coupling["replan_count"] == 3
    assert sag_coupling["target_calls"] == {"count": 3, "mean": 3.0, "std": 2.0}
    assert sag_coupling["accepted_steps"] == {"count": 0, "mean": 0.0, "std": 0.0}
    assert (tmp_path / "libero_plus_sag_coupling_summary.json").is_file()


def test_plus_summary_supports_multiple_trials_and_reports_episode_counts(tmp_path):
    _write_results(tmp_path, [(0, "a", 1), (1, "b", 1)])
    for task_id, count in [(0, 2), (1, 3)]:
        path = tmp_path / "libero_10" / f"gpu0_task{task_id}_results.json"
        data = json.loads(path.read_text())
        data["total_episodes"] = count
        path.write_text(json.dumps(data))
    summary = summarize_libero_plus_results(tmp_path, _write_classification(tmp_path), EXPECTED)
    assert summary["categories"]["Camera"]["success_rate"] == 50.0
    assert summary["categories"]["Noise"]["success_rate"] == pytest.approx(100 / 3)
    assert summary["total"] == dict(task_count=2, total_episodes=5, successes=2, success_rate=40.0)
    import csv
    with (tmp_path / "libero_plus_summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[-1]["total_episodes"] == "5"


@pytest.mark.parametrize("total,successes", [(0, 0), (2, 3), (2, -1), (2.5, 1), (2, True)])
def test_plus_summary_rejects_invalid_counts(tmp_path, total, successes):
    _write_results(tmp_path, [(0, "a", 1), (1, "b", 1)])
    path = tmp_path / "libero_10/gpu0_task0_results.json"
    data = json.loads(path.read_text())
    data.update(total_episodes=total, successes=successes)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid LIBERO-plus episode counts"):
        summarize_libero_plus_results(tmp_path, _write_classification(tmp_path), EXPECTED)
