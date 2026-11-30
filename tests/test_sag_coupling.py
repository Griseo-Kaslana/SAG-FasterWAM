from __future__ import annotations

import unittest
from contextlib import contextmanager

import torch

from fasterwam.models.wan22.sag_coupling import sag_coupling_serial_sample, sag_coupling_speculative_sample


class _RecordingExecutionTiming:
    def __init__(self) -> None:
        self.spans: list[tuple[str, int | None]] = []

    @contextmanager
    def cpu_span(self, name: str):
        self.spans.append((name, None))
        yield

    @contextmanager
    def cuda_span(self, name: str, *, batch_size: int | None = None):
        self.spans.append((name, batch_size))
        yield


class SAGCouplingSerialSampleTest(unittest.TestCase):
    def test_fp32_state_path_keeps_state_and_noise_updates_in_fp32(self) -> None:
        initial = torch.zeros((1, 2, 1), dtype=torch.bfloat16)
        timesteps = torch.tensor([1000.0, 500.0], dtype=torch.float32)
        deltas = torch.tensor([-0.5, -0.5], dtype=torch.float32)
        predictor_state_dtypes: list[torch.dtype] = []

        def predictor(states: torch.Tensor, _times: torch.Tensor) -> torch.Tensor:
            predictor_state_dtypes.append(states.dtype)
            # The sampler must accept BF16 Action DiT velocities while keeping
            # the target-chain state and arithmetic in FP32.
            return torch.ones_like(states, dtype=torch.bfloat16)

        output, stats = sag_coupling_serial_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            noise_strength=0.1,
            noise_generator=torch.Generator(device="cpu").manual_seed(7),
            state_dtype=torch.float32,
        )

        self.assertEqual(output.dtype, torch.float32)
        self.assertEqual(predictor_state_dtypes, [torch.float32, torch.float32])
        self.assertEqual(stats["state_dtype"], "torch.float32")

    def test_zero_lambda_matches_base_euler_exactly(self) -> None:
        initial = torch.tensor([[[0.25], [-0.5]]], dtype=torch.float32)
        timesteps = torch.tensor([1000.0, 500.0], dtype=torch.float32)
        deltas = torch.tensor([-0.5, -0.5], dtype=torch.float32)

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            return 0.5 * states + times.view(-1, 1, 1) / 1000.0

        expected = initial.clone()
        for timestep, delta in zip(timesteps, deltas):
            expected = expected + delta * predictor(expected, timestep.reshape(1))

        output, stats = sag_coupling_serial_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            noise_strength=0.0,
        )

        self.assertTrue(torch.equal(output, expected))
        self.assertEqual(stats["target_calls"], 2)
        self.assertEqual(stats["target_batch_sizes"], [1, 1])
        self.assertEqual(stats["noise_scales"], [0.0, 0.0])

    def test_nonzero_lambda_has_the_prescribed_gaussian_mean_and_variance(self) -> None:
        dimension = 8192
        initial = torch.zeros((1, dimension, 1), dtype=torch.float32)
        timesteps = torch.tensor([500.0], dtype=torch.float32)
        deltas = torch.tensor([-0.25], dtype=torch.float32)
        noise_strength = 0.8

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            del times
            return torch.ones_like(states)

        output, _stats = sag_coupling_serial_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            noise_strength=noise_strength,
            noise_generator=torch.Generator(device="cpu").manual_seed(123),
        )

        tau = 0.5
        expected_mean = -0.25 * (1.0 + noise_strength**2 / 2.0 * (1.0 - tau))
        expected_variance = noise_strength**2 * 0.25 * tau
        samples = output.reshape(-1)
        self.assertAlmostEqual(float(samples.mean()), expected_mean, delta=0.015)
        self.assertAlmostEqual(float(samples.var(unbiased=True)), expected_variance, delta=0.012)

    def test_explicit_noise_generator_reproduces_the_complete_random_chain(self) -> None:
        initial = torch.zeros((1, 3, 2), dtype=torch.float32)
        timesteps = torch.tensor([1000.0, 500.0], dtype=torch.float32)
        deltas = torch.tensor([-0.5, -0.5], dtype=torch.float32)

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            return states + times.view(-1, 1, 1) / 1000.0

        first, _ = sag_coupling_serial_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            noise_strength=0.3,
            noise_generator=torch.Generator(device="cpu").manual_seed(7),
        )
        second, _ = sag_coupling_serial_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            noise_strength=0.3,
            noise_generator=torch.Generator(device="cpu").manual_seed(7),
        )

        self.assertTrue(torch.equal(first, second))

    def test_rejects_negative_noise_strength(self) -> None:
        initial = torch.zeros((1, 1, 1), dtype=torch.float32)

        with self.assertRaisesRegex(ValueError, "noise_strength"):
            sag_coupling_serial_sample(
                initial_state=initial,
                timesteps=torch.tensor([1000.0]),
                deltas=torch.tensor([-1.0]),
                target_predictor=lambda states, _times: torch.zeros_like(states),
                noise_strength=-0.1,
            )


class SAGCouplingSpeculativeSampleTest(unittest.TestCase):
    def test_fp32_state_path_keeps_reflection_result_in_fp32(self) -> None:
        initial = torch.zeros((1, 1, 1), dtype=torch.bfloat16)
        timesteps = torch.tensor([1000.0, 500.0], dtype=torch.float32)
        deltas = torch.tensor([-0.5, -0.5], dtype=torch.float32)
        predictor_state_dtypes: list[torch.dtype] = []

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            predictor_state_dtypes.append(states.dtype)
            return torch.where(
                times.view(-1, 1, 1) < 750.0,
                torch.full_like(states, 50.0, dtype=torch.bfloat16),
                torch.zeros_like(states, dtype=torch.bfloat16),
            )

        output, stats = sag_coupling_speculative_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            noise_strength=0.2,
            proposal_noise_generator=torch.Generator(device="cpu").manual_seed(31),
            acceptance_generator=torch.Generator(device="cpu").manual_seed(32),
            window_size=2,
            cache_endpoint_velocity=False,
            state_dtype=torch.float32,
        )

        self.assertEqual(output.dtype, torch.float32)
        self.assertEqual(stats["state_dtype"], "torch.float32")
        self.assertTrue(all(dtype == torch.float32 for dtype in predictor_state_dtypes))

    def test_equal_draft_and_target_transitions_accept_all_and_match_serial_chain(self) -> None:
        initial = torch.zeros((1, 2, 1), dtype=torch.float32)
        timesteps = torch.tensor([1000.0, 750.0, 500.0, 250.0], dtype=torch.float32)
        deltas = torch.full((4,), -0.25, dtype=torch.float32)

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            del times
            return torch.ones_like(states)

        serial, _ = sag_coupling_serial_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            noise_strength=0.2,
            noise_generator=torch.Generator(device="cpu").manual_seed(11),
        )
        speculative, stats = sag_coupling_speculative_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            noise_strength=0.2,
            proposal_noise_generator=torch.Generator(device="cpu").manual_seed(11),
            acceptance_generator=torch.Generator(device="cpu").manual_seed(12),
            window_size=4,
            cache_endpoint_velocity=True,
        )

        self.assertTrue(torch.equal(speculative, serial))
        self.assertEqual(stats["target_batch_sizes"], [1, 3])
        self.assertEqual(stats["target_calls"], 2)
        self.assertEqual(stats["accepted_steps"], 4)
        self.assertEqual(stats["rejected_steps"], 0)
        self.assertEqual(stats["accepted_prefix_lengths"], [4])

    def test_clean_action_draft_uses_the_exact_target_velocity_at_each_window_start(self) -> None:
        initial = torch.zeros((1, 2, 1), dtype=torch.float32)
        timesteps = torch.tensor([1000.0, 750.0, 500.0, 250.0], dtype=torch.float32)
        deltas = torch.full((4,), -0.25, dtype=torch.float32)

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            return 0.25 * states + times.view(-1, 1, 1) / 1000.0

        _output, stats = sag_coupling_speculative_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            noise_strength=0.2,
            proposal_noise_generator=torch.Generator(device="cpu").manual_seed(19),
            acceptance_generator=torch.Generator(device="cpu").manual_seed(20),
            window_size=2,
            cache_endpoint_velocity=False,
            state_dtype=torch.float32,
            draft_mode="frozen_clean_action",
        )

        self.assertTrue(all(window_delta_norms[0] == 0.0 for window_delta_norms in stats["delta_norms"]))

    def test_clean_action_draft_matches_ideal_velocity_field_at_all_candidate_positions(self) -> None:
        initial = torch.zeros((1, 2, 1), dtype=torch.float32)
        clean_action = torch.tensor([[[1.0], [-1.0]]], dtype=torch.float32)
        timesteps = torch.tensor([1000.0, 750.0, 500.0, 250.0], dtype=torch.float32)
        deltas = torch.full((4,), -0.25, dtype=torch.float32)

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            return (states - clean_action) / (times.view(-1, 1, 1) / 1000.0)

        serial, _ = sag_coupling_serial_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            noise_strength=0.2,
            noise_generator=torch.Generator(device="cpu").manual_seed(29),
            state_dtype=torch.float32,
        )
        speculative, stats = sag_coupling_speculative_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            noise_strength=0.2,
            proposal_noise_generator=torch.Generator(device="cpu").manual_seed(29),
            acceptance_generator=torch.Generator(device="cpu").manual_seed(30),
            window_size=4,
            cache_endpoint_velocity=True,
            state_dtype=torch.float32,
            draft_mode="frozen_clean_action",
        )

        self.assertTrue(torch.equal(speculative, serial))
        self.assertEqual(stats["actual_acceptances"], [[True, True, True, True]])
        self.assertEqual(stats["delta_norms"], [[0.0, 0.0, 0.0, 0.0]])

    def test_first_rejection_uses_reflected_target_transition(self) -> None:
        initial = torch.zeros((1, 1, 1), dtype=torch.float32)
        timesteps = torch.tensor([1000.0, 500.0], dtype=torch.float32)
        deltas = torch.tensor([-0.5, -0.5], dtype=torch.float32)
        noise_strength = 0.2

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            return torch.where(
                times.view(-1, 1, 1) < 750.0,
                torch.full_like(states, 50.0),
                torch.zeros_like(states),
            )

        expected_noise = torch.Generator(device="cpu").manual_seed(31)
        z0 = torch.randn((1, 1, 1), generator=expected_noise)
        z1 = torch.randn((1, 1, 1), generator=expected_noise)
        lambda_squared = noise_strength**2
        sigma0 = noise_strength * (0.5 * 1.0) ** 0.5
        x1 = sigma0 * z0
        sigma1 = noise_strength * (0.5 * 0.5) ** 0.5
        coefficient1 = 1.0 + 0.5 * lambda_squared * (1.0 - 0.5)
        target_mean1 = x1 - 0.5 * (coefficient1 * 50.0 + 0.5 * lambda_squared * x1)
        expected = target_mean1 - sigma1 * z1

        output, stats = sag_coupling_speculative_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            noise_strength=noise_strength,
            proposal_noise_generator=torch.Generator(device="cpu").manual_seed(31),
            acceptance_generator=torch.Generator(device="cpu").manual_seed(32),
            window_size=2,
            cache_endpoint_velocity=False,
        )

        self.assertTrue(torch.allclose(output, expected, atol=1.0e-6, rtol=0.0))
        self.assertEqual(stats["target_batch_sizes"], [1, 1])
        self.assertEqual(stats["accepted_steps"], 1)
        self.assertEqual(stats["rejected_steps"], 1)
        self.assertEqual(stats["accepted_prefix_lengths"], [1])
        self.assertEqual(stats["rejection_offsets"], [1])
        self.assertEqual(stats["reflection_count"], 1)

    def test_execution_timing_records_draft_acceptance_and_reflection(self) -> None:
        initial = torch.zeros((1, 1, 1), dtype=torch.float32)
        timesteps = torch.tensor([1000.0, 500.0], dtype=torch.float32)
        deltas = torch.tensor([-0.5, -0.5], dtype=torch.float32)
        timing = _RecordingExecutionTiming()

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            return torch.where(
                times.view(-1, 1, 1) < 750.0,
                torch.full_like(states, 50.0),
                torch.zeros_like(states),
            )

        _output, stats = sag_coupling_speculative_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            noise_strength=0.2,
            proposal_noise_generator=torch.Generator(device="cpu").manual_seed(31),
            acceptance_generator=torch.Generator(device="cpu").manual_seed(32),
            window_size=2,
            cache_endpoint_velocity=False,
            execution_timing=timing,
        )

        self.assertEqual(stats["reflection_count"], 1)
        self.assertTrue(
            {
                "process_noise_cpu",
                "draft_state_update",
                "acceptance_probability_and_decision",
                "acceptance_random_cpu",
                "reflection_correction",
            }.issubset({name for name, _batch_size in timing.spans})
        )

    def test_full_window_caches_endpoint_velocity_but_tail_does_not_query_one(self) -> None:
        initial = torch.zeros((1, 1, 1), dtype=torch.float32)
        timesteps = torch.tensor([1000.0, 750.0, 500.0, 250.0], dtype=torch.float32)
        deltas = torch.full((4,), -0.25, dtype=torch.float32)
        batches: list[int] = []

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            del times
            batches.append(int(states.shape[0]))
            return torch.ones_like(states)

        output, stats = sag_coupling_speculative_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            noise_strength=0.2,
            proposal_noise_generator=torch.Generator(device="cpu").manual_seed(41),
            acceptance_generator=torch.Generator(device="cpu").manual_seed(42),
            window_size=2,
            cache_endpoint_velocity=True,
        )

        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(batches, [1, 2, 1])
        self.assertEqual(stats["target_calls"], 3)
        self.assertEqual(stats["cache_stores"], 1)
        self.assertEqual(stats["cache_hits"], 1)
        self.assertEqual(stats["cache_invalidations"], 0)

    def test_rejection_invalidates_precomputed_endpoint_velocity(self) -> None:
        initial = torch.zeros((1, 1, 1), dtype=torch.float32)
        timesteps = torch.tensor([1000.0, 750.0, 500.0, 250.0], dtype=torch.float32)
        deltas = torch.full((4,), -0.25, dtype=torch.float32)
        batches: list[int] = []

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            batches.append(int(states.shape[0]))
            return torch.where(
                times.view(-1, 1, 1) == 750.0,
                torch.full_like(states, 50.0),
                torch.zeros_like(states),
            )

        output, stats = sag_coupling_speculative_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            noise_strength=0.2,
            proposal_noise_generator=torch.Generator(device="cpu").manual_seed(51),
            acceptance_generator=torch.Generator(device="cpu").manual_seed(52),
            window_size=2,
            cache_endpoint_velocity=True,
        )

        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(batches, [1, 2, 1, 1])
        self.assertEqual(stats["cache_hits"], 0)
        self.assertEqual(stats["cache_stores"], 0)
        self.assertEqual(stats["cache_invalidations"], 1)
        self.assertEqual(stats["accepted_prefix_lengths"], [1, 2])
        self.assertEqual(stats["rejection_offsets"], [1])

    def test_rejected_candidate_clean_action_reuses_one_batch_for_next_window(self) -> None:
        """A rejection may seed the next draft, but its first step is verified."""
        initial = torch.zeros((1, 1, 1), dtype=torch.float32)
        timesteps = torch.tensor([1000.0, 750.0, 500.0, 250.0], dtype=torch.float32)
        deltas = torch.full((4,), -0.25, dtype=torch.float32)
        batches: list[int] = []

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            batches.append(int(states.shape[0]))
            return torch.where(
                times.view(-1, 1, 1) == 750.0,
                torch.full_like(states, 50.0),
                torch.zeros_like(states),
            )

        output, stats = sag_coupling_speculative_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            noise_strength=0.2,
            proposal_noise_generator=torch.Generator(device="cpu").manual_seed(51),
            acceptance_generator=torch.Generator(device="cpu").manual_seed(52),
            window_size=2,
            cache_endpoint_velocity=True,
            draft_mode="frozen_clean_action",
            reuse_rejected_clean_action=True,
        )

        self.assertTrue(torch.isfinite(output).all())
        # The second window is one B=2 verification batch, rather than an
        # exact B=1 start call followed by a B=1 candidate call.
        self.assertEqual(batches, [1, 2, 2, 1])
        self.assertEqual(stats["target_calls"], 4)
        self.assertEqual(stats["target_steps"], 6)
        self.assertEqual(
            stats["window_start_sources"],
            [
                "fresh_target_velocity",
                "rejected_candidate_clean_action",
                "rejected_candidate_clean_action",
            ],
        )
        # The reused clean-action estimate is only a draft parameter. Its
        # first transition is evaluated by maximal coupling and can reject.
        self.assertNotEqual(stats["delta_norms"][1][0], 0.0)
        self.assertEqual(stats["rejection_offsets"], [1, 0, 0])
        self.assertEqual(stats["window_advancements"], [2, 1, 1])

    def test_reuse_queries_a_nonterminal_endpoint_without_exact_cache(self) -> None:
        initial = torch.zeros((1, 1, 1), dtype=torch.float32)
        timesteps = torch.tensor([1000.0, 750.0, 500.0, 250.0], dtype=torch.float32)
        deltas = torch.full((4,), -0.25, dtype=torch.float32)
        batches: list[int] = []

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            batches.append(int(states.shape[0]))
            return torch.where(
                times.view(-1, 1, 1) == 750.0,
                torch.full_like(states, 50.0),
                torch.zeros_like(states),
            )

        output, stats = sag_coupling_speculative_sample(
            initial_state=initial,
            timesteps=timesteps,
            deltas=deltas,
            target_predictor=predictor,
            noise_strength=0.2,
            proposal_noise_generator=torch.Generator(device="cpu").manual_seed(51),
            acceptance_generator=torch.Generator(device="cpu").manual_seed(52),
            window_size=2,
            cache_endpoint_velocity=False,
            draft_mode="frozen_clean_action",
            reuse_rejected_clean_action=True,
        )

        self.assertTrue(torch.isfinite(output).all())
        # The first B=2 call includes the endpoint only to make a potential
        # final-position rejection reusable; it is not retained as an exact
        # endpoint-velocity cache after full acceptance.
        self.assertEqual(batches, [1, 2, 2, 1])
        self.assertEqual(stats["cache_stores"], 0)
        self.assertEqual(stats["cache_hits"], 0)
        self.assertEqual(stats["reused_clean_action_starts"], 2)

    def test_maximal_coupling_matches_serial_target_distribution_across_seeds(self) -> None:
        initial = torch.zeros((1, 2, 1), dtype=torch.float32)
        timesteps = torch.tensor([1000.0, 500.0], dtype=torch.float32)
        deltas = torch.tensor([-0.5, -0.5], dtype=torch.float32)

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            return torch.where(
                times.view(-1, 1, 1) < 750.0,
                torch.ones_like(states),
                torch.zeros_like(states),
            )

        serial_outputs = []
        for seed in range(512):
            serial, _ = sag_coupling_serial_sample(
                initial_state=initial,
                timesteps=timesteps,
                deltas=deltas,
                target_predictor=predictor,
                noise_strength=0.5,
                noise_generator=torch.Generator(device="cpu").manual_seed(seed),
                state_dtype=torch.float32,
            )
            serial_outputs.append(serial.reshape(-1))
        serial_samples = torch.stack(serial_outputs)

        for draft_mode in ("frozen_velocity", "frozen_clean_action"):
            speculative_outputs = []
            total_accepts = 0
            total_rejections = 0
            for seed in range(512):
                speculative, stats = sag_coupling_speculative_sample(
                    initial_state=initial,
                    timesteps=timesteps,
                    deltas=deltas,
                    target_predictor=predictor,
                    noise_strength=0.5,
                    proposal_noise_generator=torch.Generator(device="cpu").manual_seed(seed),
                    acceptance_generator=torch.Generator(device="cpu").manual_seed(10_000 + seed),
                    window_size=2,
                    cache_endpoint_velocity=False,
                    state_dtype=torch.float32,
                    draft_mode=draft_mode,
                )
                speculative_outputs.append(speculative.reshape(-1))
                total_accepts += int(stats["accepted_steps"])
                total_rejections += int(stats["rejected_steps"])

            speculative_samples = torch.stack(speculative_outputs)
            self.assertGreater(total_accepts, 0, draft_mode)
            self.assertGreater(total_rejections, 0, draft_mode)
            self.assertTrue(
                torch.allclose(serial_samples.mean(0), speculative_samples.mean(0), atol=0.04),
                draft_mode,
            )
            self.assertTrue(
                torch.allclose(
                    serial_samples.var(0, unbiased=True),
                    speculative_samples.var(0, unbiased=True),
                    atol=0.04,
                ),
                draft_mode,
            )

    def test_rejected_clean_action_reuse_matches_the_serial_target_distribution(self) -> None:
        initial = torch.zeros((1, 2, 1), dtype=torch.float32)
        timesteps = torch.tensor([1000.0, 750.0, 500.0, 250.0], dtype=torch.float32)
        deltas = torch.full((4,), -0.25, dtype=torch.float32)

        def predictor(states: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
            return 0.4 * states + times.view(-1, 1, 1) / 1000.0

        serial_outputs = []
        speculative_outputs = []
        reused_starts = 0
        total_rejections = 0
        for seed in range(512):
            serial, _ = sag_coupling_serial_sample(
                initial_state=initial,
                timesteps=timesteps,
                deltas=deltas,
                target_predictor=predictor,
                noise_strength=0.5,
                noise_generator=torch.Generator(device="cpu").manual_seed(seed),
                state_dtype=torch.float32,
            )
            speculative, stats = sag_coupling_speculative_sample(
                initial_state=initial,
                timesteps=timesteps,
                deltas=deltas,
                target_predictor=predictor,
                noise_strength=0.5,
                proposal_noise_generator=torch.Generator(device="cpu").manual_seed(seed),
                acceptance_generator=torch.Generator(device="cpu").manual_seed(10_000 + seed),
                window_size=2,
                cache_endpoint_velocity=True,
                state_dtype=torch.float32,
                draft_mode="frozen_clean_action",
                reuse_rejected_clean_action=True,
            )
            serial_outputs.append(serial.reshape(-1))
            speculative_outputs.append(speculative.reshape(-1))
            reused_starts += int(stats["reused_clean_action_starts"])
            total_rejections += int(stats["rejected_steps"])

        serial_samples = torch.stack(serial_outputs)
        speculative_samples = torch.stack(speculative_outputs)
        self.assertGreater(reused_starts, 0)
        self.assertGreater(total_rejections, 0)
        self.assertTrue(torch.allclose(serial_samples.mean(0), speculative_samples.mean(0), atol=0.05))
        self.assertTrue(
            torch.allclose(
                serial_samples.var(0, unbiased=True),
                speculative_samples.var(0, unbiased=True),
                atol=0.05,
            )
        )

