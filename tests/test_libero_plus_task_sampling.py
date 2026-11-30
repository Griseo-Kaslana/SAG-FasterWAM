import json

import pytest

from experiments.libero import run_libero_manager as manager


SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def test_fixed_subset_is_repeatable_and_has_expected_counts(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        manager,
        "_suite_task_counts",
        lambda _: {
            "libero_spatial": 2402,
            "libero_object": 2518,
            "libero_goal": 2591,
            "libero_10": 2519,
        },
    )

    first = manager.create_task_file(tmp_path / "a.txt", SUITES, 0.15, 42)
    first_manifest = json.loads((tmp_path / "task_manifest.json").read_text())
    second = manager.create_task_file(tmp_path / "b.txt", SUITES, 0.15, 42)

    assert first.read_text() == second.read_text()
    assert len(first.read_text().splitlines()) == 1506
    assert first_manifest["task_sample_ratio"] == 0.15
    assert first_manifest["task_sample_seed"] == 42
    assert first_manifest["total_task_count"] == 1506
    assert first_manifest["selected_task_ids"]["libero_spatial"] == sorted(
        first_manifest["selected_task_ids"]["libero_spatial"]
    )


def test_no_sampling_keeps_standard_full_suite_order(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(manager, "_suite_task_counts", lambda _: {"libero_10": 3})

    task_file = manager.create_task_file(tmp_path / "tasks.txt", ["libero_10"])

    assert task_file.read_text().splitlines() == [
        "libero_10,0",
        "libero_10,1",
        "libero_10,2",
    ]
    manifest = json.loads((tmp_path / "task_manifest.json").read_text())
    assert manifest["task_sample_ratio"] is None
    assert manifest["selected_task_ids"] == {"libero_10": [0, 1, 2]}


def test_external_task_file_copies_its_manifest_to_the_result_directory(tmp_path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source_task_file = source_dir / "tasks.txt"
    source_task_file.write_text("libero_10,0\n")
    (source_dir / "task_manifest.json").write_text('{"total_task_count": 1}\n')
    output_dir = tmp_path / "result"

    copied_task_file = manager.copy_task_file_and_manifest(source_task_file, output_dir)

    assert copied_task_file == output_dir / "tasks.txt"
    assert copied_task_file.read_text() == "libero_10,0\n"
    assert (output_dir / "task_manifest.json").read_text() == '{"total_task_count": 1}\n'


def test_plus_classification_path_is_checked_before_workers_start(tmp_path) -> None:
    classification = tmp_path / "task_classification.json"
    classification.write_text("{}\n")

    assert manager.resolve_libero_plus_classification_path(classification) == classification.resolve()
    with pytest.raises(FileNotFoundError, match="classification"):
        manager.resolve_libero_plus_classification_path(tmp_path / "missing.json")
