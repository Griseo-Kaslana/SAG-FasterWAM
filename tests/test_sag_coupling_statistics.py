from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fasterwam.utils.sag_coupling_statistics import (
    build_sag_coupling_episode_curve,
    summarize_sag_coupling_records,
)


class SAGCouplingStatisticsTest(unittest.TestCase):
    def _records(self) -> list[dict]:
        return [
            {
                "episode_idx": 0,
                "replan_idx": 0,
                "sag_coupling_stats": {
                    "accepted_steps": 3,
                    "rejected_steps": 1,
                    "target_calls": 3,
                    "target_steps": 7,
                    "reflection_count": 1,
                    "cache_hits": 1,
                    "cache_stores": 1,
                    "cache_invalidations": 0,
                    "accepted_prefix_lengths": [2, 1],
                    "delta_norms": [[0.5, 1.5], [2.0]],
                    "theoretical_acceptance_probabilities": [[0.8, 0.4], [0.2]],
                    "actual_acceptances": [[True, False], [True]],
                },
            },
            {
                "episode_idx": 0,
                "replan_idx": 1,
                "sag_coupling_stats": {
                    "accepted_steps": 4,
                    "rejected_steps": 0,
                    "target_calls": 2,
                    "target_steps": 6,
                    "reflection_count": 0,
                    "cache_hits": 1,
                    "cache_stores": 1,
                    "cache_invalidations": 0,
                    "accepted_prefix_lengths": [4],
                    "delta_norms": [[0.25, 0.5, 0.75, 1.0]],
                    "theoretical_acceptance_probabilities": [[0.9, 0.8, 0.7, 0.6]],
                    "actual_acceptances": [[True, True, True, True]],
                },
            },
        ]

    def test_summary_flattens_transition_acceptance_diagnostics(self) -> None:
        summary = summarize_sag_coupling_records(self._records())

        self.assertEqual(summary["replan_count"], 2)
        self.assertEqual(summary["target_calls"]["mean"], 2.5)
        self.assertEqual(summary["accepted_prefix_length"]["count"], 3)
        self.assertEqual(summary["delta_norm"]["count"], 7)
        self.assertAlmostEqual(summary["delta_norm"]["mean"], 6.5 / 7.0)
        self.assertAlmostEqual(summary["theoretical_acceptance_probability"]["mean"], 4.4 / 7.0)
        self.assertAlmostEqual(summary["actual_acceptance"]["mean"], 6.0 / 7.0)

    def test_curve_writes_replan_target_calls_and_acceptance_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            curve = build_sag_coupling_episode_curve(
                self._records(),
                output_dir=Path(tmpdir),
                task_id=0,
            )
            self.assertTrue(Path(curve["json_path"]).is_file())
            self.assertGreater(Path(curve["png_path"]).stat().st_size, 0)

        self.assertEqual(curve["episode_idx"], 0)
        self.assertEqual(curve["replan_indices"], [0, 1])
        self.assertEqual(curve["target_calls"], [3, 2])
        self.assertEqual(curve["actual_acceptance_rate"], [2.0 / 3.0, 1.0])
        self.assertEqual(curve["mean_delta_norm"], [4.0 / 3.0, 0.625])

    def test_libero_evaluator_persists_and_summarizes_sag_coupling_records(self) -> None:
        source = Path("experiments/libero/eval_libero_single.py").read_text(encoding="utf-8")

        self.assertIn("summarize_sag_coupling_records", source)
        self.assertIn("build_sag_coupling_episode_curve", source)
        self.assertIn('"sag_coupling_statistics"', source)
        self.assertIn('"sag_coupling_replans_path"', source)


if __name__ == "__main__":
    unittest.main()
