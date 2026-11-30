from __future__ import annotations

import inspect
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from fasterwam.models.wan22.jointwam import JointWAM
from fasterwam.models.wan22.schedulers.scheduler_continuous import (
    WanContinuousFlowMatchScheduler,
)


class _FakeVideoExpert:
    fuse_vae_embedding_in_latents = False

    def build_video_to_video_mask(
        self,
        *,
        video_seq_len,
        video_tokens_per_frame,
        device,
    ):
        del video_tokens_per_frame
        return torch.ones(
            (video_seq_len, video_seq_len),
            dtype=torch.bool,
            device=device,
        )

    def pre_dit(
        self,
        *,
        x,
        timestep,
        context,
        context_mask,
        action,
        fuse_vae_embedding_in_latents,
    ):
        del timestep, action, fuse_vae_embedding_in_latents
        return {
            "tokens": torch.zeros((x.shape[0], 2, 1), dtype=x.dtype),
            "freqs": torch.zeros((2, 1, 2), dtype=x.dtype),
            "t_mod": torch.zeros((x.shape[0], 6, 1), dtype=x.dtype),
            "context": context,
            "context_mask": context_mask,
            "meta": {"tokens_per_frame": 2},
        }


class _FakeMoT:
    num_layers = 1

    def prefill_video_cache(self, **kwargs):
        batch_size = int(kwargs["video_tokens"].shape[0])
        return [
            {
                "k": torch.zeros((batch_size, 2, 1)),
                "v": torch.zeros((batch_size, 2, 1)),
            }
        ]


class SAGResidualIntegrationTest(unittest.TestCase):
    def _build_model(
        self,
        target_batches: list[int],
        *,
        model_dtype: torch.dtype = torch.float32,
        target_dtypes: list[tuple[torch.dtype, torch.dtype]] | None = None,
    ) -> JointWAM:
        model = JointWAM.__new__(JointWAM)
        torch.nn.Module.__init__(model)
        model.device = torch.device("cpu")
        model.torch_dtype = model_dtype
        model.vae = SimpleNamespace(
            temporal_downsample_factor=4,
            upsampling_factor=8,
            model=SimpleNamespace(z_dim=1),
        )
        model.video_expert = _FakeVideoExpert()
        model.action_expert = SimpleNamespace(action_dim=2)
        model.mot = _FakeMoT()
        model._mot_action_video_attention_layer_set = frozenset({0})
        model.infer_video_scheduler = WanContinuousFlowMatchScheduler()
        model.infer_action_scheduler = WanContinuousFlowMatchScheduler()

        def encode_first_frame(self, *, input_image, tiled):
            del tiled
            return torch.zeros(
                (1, 1, 1, input_image.shape[-2] // 8, input_image.shape[-1] // 8)
            )

        def predict(self, *, latents_action, **kwargs):
            target_batches.append(int(latents_action.shape[0]))
            if target_dtypes is not None:
                target_dtypes.append(
                    (latents_action.dtype, kwargs["timestep_action"].dtype)
                )
            return torch.ones_like(latents_action)

        model._encode_input_image_latents_tensor = MethodType(encode_first_frame, model)
        model._predict_action_noise_with_cache = MethodType(predict, model)
        return model

    def test_one_pass_inference_defaults_to_baseline(self) -> None:
        signature = inspect.signature(JointWAM.infer_action_one_pass_future_cache)

        self.assertEqual(signature.parameters["action_infer_mode"].default, "base")
        self.assertIn("sag_residual_threshold", signature.parameters)
        self.assertIn("sag_residual_window_size", signature.parameters)
        self.assertIn("sag_coupling_lambda", signature.parameters)
        self.assertIn("sag_coupling_window_size", signature.parameters)

    def test_baseline_and_sag_residual_are_explicit_branches(self) -> None:
        source = inspect.getsource(JointWAM.infer_action_one_pass_future_cache)

        self.assertIn('if action_infer_mode == "base"', source)
        self.assertIn("sag_residual_sample(", source)
        self.assertIn('result["sag_residual_stats"]', source)
        self.assertIn("sag_coupling_speculative_sample(", source)
        self.assertIn('result["sag_coupling_stats"]', source)

    def test_sag_residual_preserves_baseline_inputs_and_batches_target_window(self) -> None:
        baseline_batches: list[int] = []
        sag_residual_batches: list[int] = []
        baseline_model = self._build_model(baseline_batches)
        sag_residual_model = self._build_model(sag_residual_batches)
        common_kwargs = {
            "prompt": None,
            "input_image": torch.zeros((1, 3, 16, 16)),
            "action_horizon": 3,
            "num_video_frames": 1,
            "context": torch.zeros((1, 2, 1)),
            "context_mask": torch.ones((1, 2), dtype=torch.bool),
            "num_inference_steps": 4,
            "seed": 7,
            "rand_device": "cpu",
        }

        baseline = baseline_model.infer_action_one_pass_future_cache(**common_kwargs)
        sag_residual = sag_residual_model.infer_action_one_pass_future_cache(
            **common_kwargs,
            action_infer_mode="sag_residual",
            sag_residual_threshold=0.0,
            sag_residual_window_size=4,
        )

        self.assertTrue(torch.equal(baseline["action"], sag_residual["action"]))
        self.assertNotIn("sag_residual_stats", baseline)
        self.assertEqual(baseline_batches, [1, 1, 1, 1])
        self.assertEqual(sag_residual_batches, [1, 4])
        self.assertEqual(sag_residual["sag_residual_stats"]["accepted_steps"], 4)
        self.assertIs(sag_residual["sag_residual_stats"], sag_residual["sag_residual_stats"])

    def test_sag_coupling_serial_zero_lambda_matches_baseline_without_changing_call_pattern(self) -> None:
        baseline_batches: list[int] = []
        sag_coupling_batches: list[int] = []
        baseline_model = self._build_model(baseline_batches)
        sag_coupling_model = self._build_model(sag_coupling_batches)
        common_kwargs = {
            "prompt": None,
            "input_image": torch.zeros((1, 3, 16, 16)),
            "action_horizon": 3,
            "num_video_frames": 1,
            "context": torch.zeros((1, 2, 1)),
            "context_mask": torch.ones((1, 2), dtype=torch.bool),
            "num_inference_steps": 4,
            "seed": 7,
            "rand_device": "cpu",
        }

        baseline = baseline_model.infer_action_one_pass_future_cache(**common_kwargs)
        sag_coupling = sag_coupling_model.infer_action_one_pass_future_cache(
            **common_kwargs,
            action_infer_mode="sag_coupling_serial",
            sag_coupling_lambda=0.0,
        )

        self.assertTrue(torch.equal(baseline["action"], sag_coupling["action"]))
        self.assertNotIn("sag_coupling_stats", baseline)
        self.assertEqual(baseline_batches, [1, 1, 1, 1])
        self.assertEqual(sag_coupling_batches, [1, 1, 1, 1])
        self.assertEqual(sag_coupling["sag_coupling_stats"]["target_calls"], 4)
        self.assertIs(sag_coupling["sag_coupling_stats"], sag_coupling["sag_coupling_stats"])

    def test_sag_coupling_fp32_batches_candidate_predecessors(self) -> None:
        sag_coupling_batches: list[int] = []
        model = self._build_model(sag_coupling_batches)

        result = model.infer_action_one_pass_future_cache(
            prompt=None,
            input_image=torch.zeros((1, 3, 16, 16)),
            action_horizon=3,
            num_video_frames=1,
            context=torch.zeros((1, 2, 1)),
            context_mask=torch.ones((1, 2), dtype=torch.bool),
            num_inference_steps=4,
            seed=7,
            rand_device="cpu",
            action_infer_mode="sag_coupling",
            sag_coupling_lambda=0.2,
            sag_coupling_window_size=4,
        )

        self.assertTrue(torch.isfinite(result["action"]).all())
        self.assertEqual(result["action"].dtype, torch.float32)
        self.assertEqual(sag_coupling_batches, [1, 3])
        self.assertEqual(result["sag_coupling_stats"]["accepted_steps"], 4)
        self.assertEqual(result["sag_coupling_stats"]["state_dtype"], "torch.float32")

    def test_sag_coupling_fp32_keeps_action_dit_inputs_in_model_dtype(self) -> None:
        batches: list[int] = []
        dtypes: list[tuple[torch.dtype, torch.dtype]] = []
        model = self._build_model(
            batches,
            model_dtype=torch.bfloat16,
            target_dtypes=dtypes,
        )
        schedule_dtypes: list[torch.dtype] = []
        build_schedule = model.infer_action_scheduler.build_inference_schedule

        def record_schedule(*args, **kwargs):
            schedule_dtypes.append(kwargs["dtype"])
            return build_schedule(*args, **kwargs)

        model.infer_action_scheduler.build_inference_schedule = record_schedule

        result = model.infer_action_one_pass_future_cache(
            prompt=None,
            input_image=torch.zeros((1, 3, 16, 16)),
            action_horizon=3,
            num_video_frames=1,
            context=torch.zeros((1, 2, 1)),
            context_mask=torch.ones((1, 2), dtype=torch.bool),
            num_inference_steps=4,
            seed=7,
            rand_device="cpu",
            action_infer_mode="sag_coupling",
            sag_coupling_lambda=0.2,
            sag_coupling_window_size=4,
        )

        self.assertEqual(result["action"].dtype, torch.float32)
        self.assertEqual(schedule_dtypes, [torch.float32])
        self.assertEqual(result["sag_coupling_stats"]["state_dtype"], "torch.float32")
        self.assertTrue(dtypes)
        self.assertTrue(
            all(
                state_dtype == torch.bfloat16
                and timestep_dtype == torch.bfloat16
                for state_dtype, timestep_dtype in dtypes
            )
        )

    def test_all_sag_coupling_modes_are_wired_to_the_cache_entrypoint(self) -> None:
        modes = (
            "sag_coupling_serial",
            "sag_coupling",
        )
        for mode in modes:
            with self.subTest(mode=mode):
                batches: list[int] = []
                model = self._build_model(batches)
                result = model.infer_action_one_pass_future_cache(
                    prompt=None,
                    input_image=torch.zeros((1, 3, 16, 16)),
                    action_horizon=3,
                    num_video_frames=1,
                    context=torch.zeros((1, 2, 1)),
                    context_mask=torch.ones((1, 2), dtype=torch.bool),
                    num_inference_steps=2,
                    seed=7,
                    rand_device="cpu",
                    action_infer_mode=mode,
                    sag_coupling_lambda=0.2,
                    sag_coupling_window_size=2,
                )

                self.assertTrue(torch.isfinite(result["action"]).all())
                self.assertIn("sag_coupling_stats", result)
                self.assertTrue(batches)

    def test_residual_ablation_flags_reach_sampler(self) -> None:
        model = self._build_model([])
        with patch(
            "fasterwam.models.wan22.jointwam.sag_residual_sample",
            side_effect=lambda **kwargs: (kwargs["initial_state"], {}),
        ) as sampler:
            model.infer_action_one_pass_future_cache(
                prompt=None,
                input_image=torch.zeros((1, 3, 16, 16)),
                action_horizon=3,
                num_video_frames=1,
                context=torch.zeros((1, 2, 1)),
                context_mask=torch.ones((1, 2), dtype=torch.bool),
                num_inference_steps=5,
                action_infer_mode="sag_residual",
                sag_residual_disable_residual_screen=True,
                sag_residual_disable_euler_correction=True,
            )
        self.assertIs(sampler.call_args.kwargs["disable_residual_screen"], True)
        self.assertIs(sampler.call_args.kwargs["disable_euler_correction"], True)

    def test_coupling_ablation_flags_reach_sampler(self) -> None:
        model = self._build_model([])
        with patch(
            "fasterwam.models.wan22.jointwam.sag_coupling_speculative_sample",
            side_effect=lambda **kwargs: (kwargs["initial_state"], {}),
        ) as sampler:
            model.infer_action_one_pass_future_cache(
                prompt=None,
                input_image=torch.zeros((1, 3, 16, 16)),
                action_horizon=3,
                num_video_frames=1,
                context=torch.zeros((1, 2, 1)),
                context_mask=torch.ones((1, 2), dtype=torch.bool),
                num_inference_steps=5,
                action_infer_mode="sag_coupling",
                sag_coupling_draft_mode="frozen_velocity",
                sag_coupling_reuse_rejected_clean_action=False,
            )
        self.assertEqual(sampler.call_args.kwargs["draft_mode"], "frozen_velocity")
        self.assertIs(sampler.call_args.kwargs["reuse_rejected_clean_action"], False)


if __name__ == "__main__":
    unittest.main()
