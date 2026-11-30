from __future__ import annotations

import unittest

from fasterwam.utils.sag_coupling_randomness import derive_sag_coupling_replan_seeds
from fasterwam.utils.sag_coupling_timing import SAGCouplingExecutionTiming


class _FakeCudaEvent:
    def __init__(self, elapsed_ms: float, calls: list[str], name: str) -> None:
        self.elapsed_ms = elapsed_ms
        self.calls = calls
        self.name = name

    def record(self) -> None:
        self.calls.append(f"record:{self.name}")

    def elapsed_time(self, end_event: "_FakeCudaEvent") -> float:
        self.calls.append(f"elapsed:{self.name}->{end_event.name}")
        return self.elapsed_ms


class SAGCouplingUtilitiesTest(unittest.TestCase):
    def test_replan_streams_are_reproducible_and_independent(self) -> None:
        identity = {
            "total_seed": 42,
            "task_suite": "libero_10",
            "task_id": 3,
            "episode_idx": 7,
            "replan_idx": 11,
        }

        first = derive_sag_coupling_replan_seeds(**identity)
        repeated = derive_sag_coupling_replan_seeds(**identity)
        next_replan = derive_sag_coupling_replan_seeds(
            **(identity | {"replan_idx": 12})
        )

        self.assertEqual(first, repeated)
        self.assertNotEqual(first.process_noise_seed, first.acceptance_seed)
        self.assertNotEqual(first, next_replan)

    def test_timing_does_not_synchronize_cuda_events(self) -> None:
        calls: list[str] = []
        events = iter(
            [
                _FakeCudaEvent(2.5, calls, "start"),
                _FakeCudaEvent(0.0, calls, "end"),
            ]
        )
        timing = SAGCouplingExecutionTiming(
            event_factory=lambda: next(events),
            clock=iter([1.0, 1.004]).__next__,
        )

        with timing.cuda_span("action_dit_forward", batch_size=4):
            calls.append("body")

        report = timing.summarize_after_synchronize()

        self.assertEqual(
            calls,
            ["record:start", "body", "record:end", "elapsed:start->end"],
        )
        self.assertEqual(report["samples"][0]["cuda_event_ms"], 2.5)


if __name__ == "__main__":
    unittest.main()
