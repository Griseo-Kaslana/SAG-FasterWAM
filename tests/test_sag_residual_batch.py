from __future__ import annotations

import unittest

import torch

from fasterwam.models.wan22.fastwam import FastWAM


class _FakeActionExpert:
    def pre_dit(self, *, action_tokens, timestep, context, context_mask):
        del timestep
        return {
            "tokens": action_tokens,
            "freqs": torch.zeros(action_tokens.shape[1], 1, 2),
            "t_mod": torch.zeros(action_tokens.shape[0], 6, 1),
            "context": context,
            "context_mask": context_mask,
        }

    def post_dit(self, tokens, action_pre):
        del action_pre
        return tokens


class _FakeMoT:
    def __init__(self):
        self.seen_batches: list[tuple[int, int, int]] = []

    def forward_action_with_video_cache(
        self,
        *,
        action_tokens,
        action_freqs,
        action_t_mod,
        action_context_payload,
        video_kv_cache,
        attention_mask,
        video_seq_len,
    ):
        del action_freqs, action_t_mod, attention_mask, video_seq_len
        cache = next(item for item in video_kv_cache if item is not None)
        self.seen_batches.append(
            (
                int(action_tokens.shape[0]),
                int(action_context_payload["context"].shape[0]),
                int(cache["k"].shape[0]),
            )
        )
        return action_tokens


class SAGResidualBatchExpansionTest(unittest.TestCase):
    def test_singleton_conditioning_is_expanded_for_sag_residual_batch(self) -> None:
        model = FastWAM.__new__(FastWAM)
        model.action_expert = _FakeActionExpert()
        model.mot = _FakeMoT()

        output = model._predict_action_noise_with_cache(
            latents_action=torch.zeros((4, 3, 1)),
            timestep_action=torch.tensor([4.0, 3.0, 2.0, 1.0]),
            context=torch.zeros((1, 5, 1)),
            context_mask=torch.ones((1, 5), dtype=torch.bool),
            video_kv_cache=[
                None,
                {
                    "k": torch.zeros((1, 7, 1)),
                    "v": torch.zeros((1, 7, 1)),
                },
            ],
            attention_mask=torch.ones((10, 10), dtype=torch.bool),
            video_seq_len=7,
        )

        self.assertEqual(tuple(output.shape), (4, 3, 1))
        self.assertEqual(model.mot.seen_batches, [(4, 4, 4)])

    def test_baseline_singleton_batch_remains_singleton(self) -> None:
        model = FastWAM.__new__(FastWAM)
        model.action_expert = _FakeActionExpert()
        model.mot = _FakeMoT()

        model._predict_action_noise_with_cache(
            latents_action=torch.zeros((1, 3, 1)),
            timestep_action=torch.ones(1),
            context=torch.zeros((1, 5, 1)),
            context_mask=torch.ones((1, 5), dtype=torch.bool),
            video_kv_cache=[
                {
                    "k": torch.zeros((1, 7, 1)),
                    "v": torch.zeros((1, 7, 1)),
                }
            ],
            attention_mask=torch.ones((10, 10), dtype=torch.bool),
            video_seq_len=7,
        )

        self.assertEqual(model.mot.seen_batches, [(1, 1, 1)])


if __name__ == "__main__":
    unittest.main()
