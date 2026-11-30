from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from fasterwam.utils.latency_samples import load_latency_samples, save_latency_samples


class LatencySamplesTest(unittest.TestCase):
    def test_saved_samples_round_trip_as_cpu_model_inputs(self) -> None:
        image = torch.zeros((3, 224, 448), dtype=torch.float32)
        proprio = torch.ones((8,), dtype=torch.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "samples.pt"
            save_latency_samples(
                path,
                samples=[{"image": image, "proprio": proprio}],
                metadata={"task_description": "put objects in basket"},
            )
            artifact = load_latency_samples(path)

        self.assertEqual(artifact.metadata["task_description"], "put objects in basket")
        self.assertEqual(len(artifact.samples), 1)
        self.assertEqual(tuple(artifact.samples[0]["image"].shape), (3, 224, 448))
        self.assertEqual(tuple(artifact.samples[0]["proprio"].shape), (8,))
        self.assertEqual(artifact.samples[0]["image"].device.type, "cpu")

    def test_save_rejects_non_model_ready_image_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "samples.pt"
            with self.assertRaisesRegex(ValueError, "image"):
                save_latency_samples(
                    path,
                    samples=[{"image": torch.zeros((224, 448)), "proprio": torch.zeros(8)}],
                    metadata={},
                )


if __name__ == "__main__":
    unittest.main()
