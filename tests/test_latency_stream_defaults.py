from __future__ import annotations

import unittest

from omegaconf import OmegaConf

from scripts.benchmark_fasterwam_latency import (
    _benchmark_config,
    _resolve_sag_coupling_replan_streams,
)


class LatencyStreamDefaultsTest(unittest.TestCase):
    def test_coupling_defaults_to_eight_paper_streams(self) -> None:
        config = _benchmark_config(
            OmegaConf.create({"LATENCY_BENCHMARK": {"action_infer_mode": "sag_coupling"}})
        )
        streams = _resolve_sag_coupling_replan_streams(
            config,
            {"task_suite": "libero_10", "task_id": 0},
        )
        self.assertEqual([stream.stream_index for stream in streams], list(range(8)))

    def test_base_keeps_one_non_coupling_stream(self) -> None:
        config = _benchmark_config(
            OmegaConf.create({"LATENCY_BENCHMARK": {"action_infer_mode": "base"}})
        )
        streams = _resolve_sag_coupling_replan_streams(config, {})
        self.assertEqual(len(streams), 1)
        self.assertIsNone(streams[0].stream_index)


if __name__ == "__main__":
    unittest.main()
