from experiments.libero.latency_report import write_latency_readme


def test_report_uses_actual_counts_and_runtime_settings(tmp_path):
    path = tmp_path / "README.md"
    summary = {"measured": {"latency_ms.model_infer_action": {"count": 2, "mean": 12.5, "std": 1.25}}}
    metadata = dict(device_name="NVIDIA A800", num_inference_steps=20,
                    warmup_replans=2, measure_replans=3, model_seed=42)
    write_latency_readme(path, summary, metadata)
    report = path.read_text(encoding="utf-8")
    assert "| latency_ms.model_infer_action | 2 | 12.500 | 1.250 |" in report
    assert "Device: NVIDIA A800" in report
    assert "Integration steps: 20" in report
    assert "Warmup calls per episode: 2" in report
    assert "Timed calls per episode (limit): 3" in report
    assert "H100" not in report and "L20" not in report and "FasterWAM" not in report


def test_empty_report_does_not_invent_measurements_or_hardware(tmp_path):
    path = tmp_path / "README.md"
    write_latency_readme(path, {})
    report = path.read_text(encoding="utf-8")
    assert "No measurements | 0" in report
    assert "Device: —" in report
    assert "Integration steps: —" in report
