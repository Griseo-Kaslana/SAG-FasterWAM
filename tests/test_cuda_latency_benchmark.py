from __future__ import annotations

import unittest

from fasterwam.utils.cuda_latency_benchmark import (
    measure_cuda_paired,
    measure_cuda_event,
    run_cuda_paired_benchmark,
    run_cuda_benchmark,
)


class _FakeCudaEvent:
    def __init__(self, elapsed_ms: float, calls: list[str], name: str) -> None:
        self.elapsed_ms = elapsed_ms
        self.calls = calls
        self.name = name

    def record(self) -> None:
        self.calls.append(f"record:{self.name}")

    def synchronize(self) -> None:
        self.calls.append(f"synchronize:{self.name}")

    def elapsed_time(self, end_event: "_FakeCudaEvent") -> float:
        self.calls.append(f"elapsed:{self.name}->{end_event.name}")
        return self.elapsed_ms


class CudaLatencyBenchmarkTest(unittest.TestCase):
    def test_measure_cuda_event_fences_before_and_after_the_measured_call(self) -> None:
        calls: list[str] = []
        events = iter(
            [
                _FakeCudaEvent(7.5, calls, "start"),
                _FakeCudaEvent(0.0, calls, "end"),
            ]
        )

        measurement, output = measure_cuda_event(
            lambda: calls.append("body") or "output",
            synchronize=lambda: calls.append("synchronize:device"),
            event_factory=lambda: next(events),
            clock=iter([1.0, 1.012]).__next__,
        )

        self.assertEqual(output, "output")
        self.assertEqual(measurement.cuda_event_ms, 7.5)
        self.assertAlmostEqual(measurement.host_synchronized_ms, 12.0)
        self.assertEqual(
            calls,
            [
                "synchronize:device",
                "record:start",
                "body",
                "record:end",
                "synchronize:end",
                "elapsed:start->end",
            ],
        )

    def test_run_cuda_benchmark_keeps_warmup_out_of_formal_statistics(self) -> None:
        calls: list[str] = []
        elapsed_values = iter(range(1, 16))
        next_is_start = True

        def event_factory() -> _FakeCudaEvent:
            nonlocal next_is_start
            if next_is_start:
                event = _FakeCudaEvent(float(next(elapsed_values)), calls, "start")
            else:
                event = _FakeCudaEvent(0.0, calls, "end")
            next_is_start = not next_is_start
            return event

        result = run_cuda_benchmark(
            lambda: calls.append("body"),
            warmup=5,
            iterations=10,
            synchronize=lambda: None,
            event_factory=event_factory,
            clock=lambda: 1.0,
        )

        self.assertEqual(len(calls), 15 * 5)
        self.assertEqual(result.warmup_count, 5)
        self.assertEqual(result.cuda_event_samples_ms, tuple(float(value) for value in range(6, 16)))
        self.assertEqual(result.host_synchronized_samples_ms, (0.0,) * 10)
        self.assertEqual(result.cuda_event_mean_ms, 10.5)
        self.assertGreater(result.cuda_event_std_ms, 0.0)

    def test_run_cuda_benchmark_requires_the_paper_sample_counts_to_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "warmup"):
            run_cuda_benchmark(lambda: None, warmup=-1, iterations=10)
        with self.assertRaisesRegex(ValueError, "iterations"):
            run_cuda_benchmark(lambda: None, warmup=5, iterations=0)

    def test_measure_cuda_paired_reads_stage_events_after_overall_completion(self) -> None:
        calls: list[str] = []
        events = iter(
            [
                _FakeCudaEvent(7.5, calls, "overall-start"),
                _FakeCudaEvent(0.0, calls, "overall-end"),
                _FakeCudaEvent(2.5, calls, "stage-start"),
                _FakeCudaEvent(0.0, calls, "stage-end"),
            ]
        )

        def call(span):
            with span("action"):
                calls.append("body")
            return "output"

        measurement, output, stages = measure_cuda_paired(
            call,
            stage_names=("action",),
            synchronize=lambda: calls.append("synchronize:device"),
            event_factory=lambda: next(events),
            clock=iter([1.0, 1.012]).__next__,
        )

        self.assertEqual(output, "output")
        self.assertEqual(measurement.cuda_event_ms, 7.5)
        self.assertAlmostEqual(measurement.host_synchronized_ms, 12.0)
        self.assertEqual(stages, {"action": 2.5})

    def test_paired_benchmark_callback_runs_after_outer_event_synchronizes(self) -> None:
        calls: list[str] = []
        events = iter(
            [
                _FakeCudaEvent(7.5, calls, "overall-start"),
                _FakeCudaEvent(0.0, calls, "overall-end"),
            ]
        )
        callback_calls: list[tuple[str, list[str]]] = []

        run_cuda_paired_benchmark(
            lambda _span: calls.append("body") or "sample",
            warmup=0,
            iterations=1,
            synchronize=lambda: calls.append("synchronize:device"),
            event_factory=lambda: next(events),
            clock=iter([1.0, 1.012]).__next__,
            after_measurement=lambda value: callback_calls.append((value, list(calls))),
        )

        self.assertEqual(callback_calls, [("sample", calls)])
        self.assertLess(
            callback_calls[0][1].index("synchronize:overall-end"),
            len(callback_calls[0][1]),
        )


if __name__ == "__main__":
    unittest.main()
