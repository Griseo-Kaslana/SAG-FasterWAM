"""On-disk model-ready LIBERO inputs for latency benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch


_FORMAT_VERSION = 1


@dataclass(frozen=True)
class LatencySampleArtifact:
    metadata: dict[str, Any]
    samples: tuple[dict[str, torch.Tensor], ...]


def _validate_sample(sample: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    image = sample.get("image")
    proprio = sample.get("proprio")
    if not isinstance(image, torch.Tensor) or image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("sample image must be a tensor with shape [3, H, W]")
    if not isinstance(proprio, torch.Tensor) or proprio.ndim != 1:
        raise ValueError("sample proprio must be a tensor with shape [D]")
    return {
        "image": image.detach().to(device="cpu", dtype=torch.float32).contiguous(),
        "proprio": proprio.detach().to(device="cpu", dtype=torch.float32).contiguous(),
    }


def save_latency_samples(
    path: str | Path,
    *,
    samples: Sequence[Mapping[str, Any]],
    metadata: Mapping[str, Any],
) -> None:
    """Persist preprocessed CPU tensors so benchmark runs need no simulator."""
    normalized_samples = [_validate_sample(sample) for sample in samples]
    if not normalized_samples:
        raise ValueError("at least one latency sample is required")

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": _FORMAT_VERSION,
            "metadata": dict(metadata),
            "samples": normalized_samples,
        },
        output_path,
    )


def load_latency_samples(path: str | Path) -> LatencySampleArtifact:
    """Load and validate model-ready CPU tensors saved by ``save_latency_samples``."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("latency sample artifact must contain a mapping")
    if payload.get("format_version") != _FORMAT_VERSION:
        raise ValueError(
            f"unsupported latency sample artifact version: {payload.get('format_version')!r}"
        )
    metadata = payload.get("metadata")
    raw_samples = payload.get("samples")
    if not isinstance(metadata, Mapping) or not isinstance(raw_samples, Sequence):
        raise ValueError("latency sample artifact requires metadata and samples")
    samples = tuple(_validate_sample(sample) for sample in raw_samples)
    if not samples:
        raise ValueError("latency sample artifact contains no samples")
    return LatencySampleArtifact(metadata=dict(metadata), samples=samples)
