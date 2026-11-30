from __future__ import annotations

import unittest
from pathlib import Path

from omegaconf import OmegaConf


class LiberoLatencyConfigTest(unittest.TestCase):
    def test_video_saving_is_disabled_by_default(self) -> None:
        config = OmegaConf.load(Path("configs/sim_libero.yaml"))

        self.assertIn("save_videos", config.EVALUATION)
        self.assertFalse(config.EVALUATION.save_videos)

    def test_latency_profile_is_disabled_by_default(self) -> None:
        config = OmegaConf.load(Path("configs/sim_libero.yaml"))

        self.assertIn("latency_profile", config.EVALUATION)
        self.assertFalse(config.EVALUATION.latency_profile)
        self.assertEqual(config.EVALUATION.latency_warmup_replans, 5)
        self.assertEqual(config.EVALUATION.latency_input_seed, 0)

    def test_latency_measure_replans_defaults_to_ten(self) -> None:
        config = OmegaConf.load(Path("configs/sim_libero.yaml"))

        self.assertEqual(config.EVALUATION.latency_measure_replans, 10)


if __name__ == "__main__":
    unittest.main()
