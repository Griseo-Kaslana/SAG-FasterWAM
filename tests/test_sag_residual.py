from __future__ import annotations

import unittest

import torch

from fasterwam.models.wan22.sag_residual import sag_residual_sample


class SAGResidualSampleTest(unittest.TestCase):
    def _run_two_steps(self, predictor, threshold=0.1, initial_velocity=1.0):
        initial = torch.zeros((1, 1, 1), dtype=torch.float32)
        timesteps = torch.tensor([2.0, 1.0], dtype=torch.float32)
        deltas = torch.tensor([-0.5, -0.5], dtype=torch.float32)
        batches: list[int] = []

        def wrapped(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            batches.append(int(states.shape[0]))
            return predictor(states, times)

        output, stats = sag_residual_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=wrapped,
            residual_threshold=threshold,
            initial_velocity=torch.full_like(initial, initial_velocity),
        )
        return output, stats, batches

    def assert_stats_invariants(self, stats: dict, num_steps: int) -> None:
        self.assertEqual(
            stats["accepted_steps"] + stats["rejected_steps"],
            num_steps,
        )
        self.assertEqual(sum(stats["window_advancements"]), num_steps)
        self.assertEqual(len(stats["window_advancements"]), stats["window_count"])
        self.assertEqual(
            len(stats["accepted_prefix_lengths"]),
            stats["window_count"],
        )
        self.assertEqual(len(stats["target_batch_sizes"]), stats["target_calls"])
        self.assertEqual(sum(stats["target_batch_sizes"]), stats["target_steps"])

    def test_accepts_full_window(self) -> None:
        output, stats, batches = self._run_two_steps(
            lambda states, times: torch.ones_like(states)
        )

        self.assertTrue(torch.equal(output, torch.tensor([[[-1.0]]])))
        self.assertEqual(batches, [2])
        self.assertEqual(stats["accepted_steps"], 2)
        self.assertEqual(stats["rejected_steps"], 0)
        self.assert_stats_invariants(stats, 2)

    def test_recovers_first_rejection_then_restarts(self) -> None:
        output, stats, batches = self._run_two_steps(
            lambda states, times: torch.full_like(states, 2.0)
        )

        self.assertTrue(torch.equal(output, torch.tensor([[[-2.0]]])))
        self.assertEqual(batches, [2, 1])
        self.assertEqual(stats["accepted_steps"], 1)
        self.assertEqual(stats["rejected_steps"], 1)
        self.assert_stats_invariants(stats, 2)

    def test_accepts_prefix_and_recovers_middle_candidate(self) -> None:
        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            del times
            output = torch.ones_like(states)
            output[1] = 3.0
            return output

        output, stats, batches = self._run_two_steps(predictor)

        self.assertTrue(torch.equal(output, torch.tensor([[[-2.0]]])))
        self.assertEqual(batches, [2])
        self.assertEqual(stats["accepted_prefix_lengths"], [1])
        self.assertEqual(stats["rejected_steps"], 1)
        self.assert_stats_invariants(stats, 2)

    def test_recovers_last_candidate_in_four_step_window(self) -> None:
        initial = torch.zeros((1, 1, 1), dtype=torch.float32)
        timesteps = torch.tensor([4.0, 3.0, 2.0, 1.0])
        deltas = torch.full((4,), -0.25)

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            del times
            output = torch.ones_like(states)
            output[-1] = 3.0
            return output

        output, stats = sag_residual_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            residual_threshold=0.1,
            initial_velocity=torch.ones_like(initial),
            window_size=4,
        )

        self.assertTrue(torch.equal(output, torch.tensor([[[-1.5]]])))
        self.assertEqual(stats["accepted_prefix_lengths"], [3])
        self.assertEqual(stats["rejected_steps"], 1)
        self.assert_stats_invariants(stats, 4)

    def test_tail_step_accepts_or_recovers(self) -> None:
        initial = torch.zeros((1, 1, 1), dtype=torch.float32)
        timesteps = torch.tensor([3.0, 2.0, 1.0])
        deltas = torch.full((3,), -0.25)

        def run(tail_velocity: float):
            call_index = 0

            def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
                nonlocal call_index
                del times
                call_index += 1
                value = 1.0 if call_index == 1 else tail_velocity
                return torch.full_like(states, value)

            return sag_residual_sample(
                initial_state=initial,
                timesteps=timesteps,
                deltas=deltas,
                target_predictor=predictor,
                residual_threshold=0.0,
                initial_velocity=torch.ones_like(initial),
                window_size=2,
            )

        accepted_output, accepted_stats = run(tail_velocity=1.0)
        rejected_output, rejected_stats = run(tail_velocity=2.0)

        self.assertTrue(torch.equal(accepted_output, torch.tensor([[[-0.75]]])))
        self.assertTrue(torch.equal(rejected_output, torch.tensor([[[-1.0]]])))
        self.assertEqual(accepted_stats["accepted_prefix_lengths"], [2, 1])
        self.assertEqual(rejected_stats["accepted_prefix_lengths"], [2, 0])
        self.assert_stats_invariants(accepted_stats, 3)
        self.assert_stats_invariants(rejected_stats, 3)

    def test_initial_target_query_is_accounted_separately(self) -> None:
        batches: list[int] = []

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            del times
            batches.append(int(states.shape[0]))
            return torch.ones_like(states)

        _, stats = sag_residual_sample(
            initial_state=torch.zeros((1, 1, 1)),
            timesteps=torch.tensor([4.0, 3.0, 2.0, 1.0]),
            deltas=torch.full((4,), -0.25),
            target_predictor=predictor,
            residual_threshold=0.0,
            window_size=4,
        )

        self.assertEqual(batches, [1, 4])
        self.assertEqual(stats["target_calls"], 2)
        self.assertEqual(stats["target_steps"], 5)
        self.assert_stats_invariants(stats, 4)

    def test_rejects_invalid_window_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 2"):
            sag_residual_sample(
                initial_state=torch.zeros((1, 1, 1)),
                timesteps=torch.ones(1),
                deltas=-torch.ones(1),
                target_predictor=lambda states, times: states,
                residual_threshold=0.0,
                window_size=1,
            )


if __name__ == "__main__":
    unittest.main()
