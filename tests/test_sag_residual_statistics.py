from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fasterwam.utils.sag_residual_statistics import (
    build_sag_residual_episode_curve,
    summarize_sag_residual_records,
)


class SAGResidualStatisticsTest(unittest.TestCase):
    def _records(self) -> list[dict]:
        return [
            {
                "episode_idx": 0,
                "replan_idx": 0,
                "sag_residual_stats": {
                    "accepted_steps": 7,
                    "rejected_steps": 3,
                    "accepted_prefix_lengths": [1, 4, 2, 0],
                    "target_calls": 5,
                    "target_steps": 14,
                },
            },
            {
                "episode_idx": 0,
                "replan_idx": 1,
                "sag_residual_stats": {
                    "accepted_steps": 10,
                    "rejected_steps": 0,
                    "accepted_prefix_lengths": [4, 4, 2],
                    "target_calls": 4,
                    "target_steps": 12,
                },
            },
            {
                "episode_idx": 1,
                "replan_idx": 0,
                "sag_residual_stats": {
                    "accepted_steps": 2,
                    "rejected_steps": 8,
                    "accepted_prefix_lengths": [0, 1, 0, 1],
                    "target_calls": 9,
                    "target_steps": 22,
                },
            },
        ]

    def test_summary_reports_chunk_and_prefix_means(self) -> None:
        summary = summarize_sag_residual_records(self._records())

        self.assertEqual(summary["replan_count"], 3)
        self.assertEqual(summary["accepted_steps"]["mean"], 19.0 / 3.0)
        self.assertEqual(summary["rejected_steps"]["mean"], 11.0 / 3.0)
        self.assertEqual(summary["target_calls"]["mean"], 6.0)
        self.assertEqual(summary["target_steps"]["mean"], 16.0)
        self.assertEqual(summary["accepted_prefix_length"]["count"], 11)
        self.assertEqual(summary["accepted_prefix_length"]["mean"], 19.0 / 11.0)

    def test_summary_omits_empty_sag_residual_sequence(self) -> None:
        self.assertIsNone(summarize_sag_residual_records([]))

    def test_curve_selects_requested_episode_and_writes_png(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            curve = build_sag_residual_episode_curve(
                self._records(),
                output_dir=output_dir,
                task_id=0,
                preferred_episode_idx=0,
            )

            self.assertEqual(curve["episode_idx"], 0)
            self.assertEqual(curve["replan_indices"], [0, 1])
            self.assertEqual(curve["target_calls"], [5, 4])
            self.assertEqual(curve["accepted_steps"], [7, 10])
            self.assertEqual(curve["rejected_steps"], [3, 0])
            self.assertTrue(Path(curve["json_path"]).is_file())
            self.assertGreater(Path(curve["png_path"]).stat().st_size, 0)

    def test_libero_evaluator_persists_and_summarizes_sag_residual_records(self) -> None:
        source = Path("experiments/libero/eval_libero_single.py").read_text(encoding="utf-8")

        self.assertIn('"sag_residual_statistics"', source)
        self.assertIn('"sag_residual_replans_path"', source)
        self.assertIn("build_sag_residual_episode_curve", source)


if __name__ == "__main__":
    unittest.main()
