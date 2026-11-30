from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fasterwam.utils.latency import (
    LatencyRecorder,
    append_jsonl_record,
    summarize_latency_records,
)


class _FakeCudaEvent:
    def record(self) -> None:
        pass

    def elapsed_time(self, end_event: "_FakeCudaEvent") -> float:
        del end_event
        return 2.5


def _new_fake_event(events: list[_FakeCudaEvent]) -> _FakeCudaEvent:
    event = _FakeCudaEvent()
    events.append(event)
    return event


class LatencyRecorderTest(unittest.TestCase):
    def test_completed_span_waits_before_and_after_the_code_block(self) -> None:
        calls: list[str] = []
        recorder = LatencyRecorder(completion_callback=lambda: calls.append("wait"))

        with recorder.completed_span("vae_encode"):
            calls.append("body")

        self.assertEqual(calls, ["wait", "body", "wait"])
        self.assertIn("vae_encode", recorder.finalize()["latency_ms"])

    def test_gpu_span_records_component_without_nested_completion_fences(self) -> None:
        calls: list[str] = []
        events: list[_FakeCudaEvent] = []
        recorder = LatencyRecorder(
            completion_callback=lambda: calls.append("wait"),
            event_factory=lambda: _new_fake_event(events),
        )

        with recorder.gpu_span("action"):
            calls.append("body")

        self.assertEqual(calls, ["body"])
        self.assertEqual(recorder.finalize()["latency_ms"]["action"], 2.5)

    def test_host_span_records_transfer_without_completion_fences(self) -> None:
        calls: list[str] = []
        recorder = LatencyRecorder(completion_callback=lambda: calls.append("wait"))

        with recorder.host_span("action_output"):
            calls.append("body")

        record = recorder.finalize()
        self.assertEqual(calls, ["body"])
        self.assertIn("action_output", record["latency_ms"])
        self.assertGreaterEqual(record["latency_ms"]["action_output"], 0.0)

    def test_aggregate_spans_sums_completed_components(self) -> None:
        recorder = LatencyRecorder()
        recorder._latency_ms.update({"vae_encode": 10.0, "video_prepare": 2.5})

        recorder.aggregate_spans("visual_context", "vae_encode", "video_prepare")

        self.assertEqual(recorder.finalize()["latency_ms"]["visual_context"], 12.5)

    def test_recorder_does_not_offer_derived_overall_latency(self) -> None:
        self.assertFalse(hasattr(LatencyRecorder, "subtract_spans"))


    def test_completed_spans_are_serialized_without_hardware_categories(self) -> None:
        recorder = LatencyRecorder()
        recorder.set_metadata(task_suite="libero_10", replan_idx=3, is_cold=False)

        with recorder.completed_span("model_infer_action"):
            sum(range(100))

        record = recorder.finalize()

        self.assertEqual(record["task_suite"], "libero_10")
        self.assertEqual(record["replan_idx"], 3)
        self.assertFalse(record["is_cold"])
        self.assertIn("model_infer_action", record["latency_ms"])
        self.assertNotIn("cpu_ms", record)
        self.assertNotIn("gpu_ms", record)
        self.assertNotIn("wall_ms", record)

    def test_summary_reports_sample_standard_deviation(self) -> None:
        records = [
            {"is_cold": False, "latency_ms": {"overall": 10.0}},
            {"is_cold": False, "latency_ms": {"overall": 20.0}},
        ]
        self.assertEqual(
            summarize_latency_records(records)["measured"]["latency_ms.overall"],
            {"count": 2, "mean": 15.0, "std": 7.0710678118654755},
        )

    def test_jsonl_and_latency_summary_include_count_mean_and_std(self) -> None:
        records = [
            {"is_cold": True, "latency_ms": {"model_infer_action": 100.0}},
            {"is_cold": False, "latency_ms": {"model_infer_action": 10.0}},
            {"is_cold": False, "latency_ms": {"model_infer_action": 20.0}},
            {"is_cold": False, "latency_ms": {"model_infer_action": 30.0}},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "nested" / "latency.jsonl"
            for record in records:
                append_jsonl_record(output_path, record)
            self.assertEqual(len(output_path.read_text(encoding="utf-8").splitlines()), 4)

        summary = summarize_latency_records(records)
        self.assertEqual(set(summary), {"measured"})
        model = summary["measured"]["latency_ms.model_infer_action"]
        self.assertEqual(model, {"count": 3, "mean": 20.0, "std": 10.0})

if __name__ == "__main__":
    unittest.main()
