"""Deterministic SAG-Coupling random streams for LIBERO replanning."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2b


_MAX_TORCH_SEED = (1 << 63) - 1
_DOMAIN = b"fastwam-ra-v1"


@dataclass(frozen=True)
class SAGCouplingReplanSeeds:
    """Independent process-noise and acceptance streams for one action block."""

    process_noise_seed: int
    acceptance_seed: int


def _derive_seed(
    *,
    total_seed: int,
    task_suite: str,
    task_id: int,
    episode_idx: int,
    replan_idx: int,
    stream_name: str,
) -> int:
    payload = "\x00".join(
        (
            str(int(total_seed)),
            str(task_suite),
            str(int(task_id)),
            str(int(episode_idx)),
            str(int(replan_idx)),
            stream_name,
        )
    ).encode("utf-8")
    digest = blake2b(payload, digest_size=8, person=_DOMAIN).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) % _MAX_TORCH_SEED


def derive_sag_coupling_replan_seeds(
    *,
    total_seed: int,
    task_suite: str,
    task_id: int,
    episode_idx: int,
    replan_idx: int,
) -> SAGCouplingReplanSeeds:
    """Derive reproducible independent SAG-Coupling streams for one replanning call."""
    process_noise_seed = _derive_seed(
        total_seed=total_seed,
        task_suite=task_suite,
        task_id=task_id,
        episode_idx=episode_idx,
        replan_idx=replan_idx,
        stream_name="process_noise",
    )
    acceptance_seed = _derive_seed(
        total_seed=total_seed,
        task_suite=task_suite,
        task_id=task_id,
        episode_idx=episode_idx,
        replan_idx=replan_idx,
        stream_name="acceptance",
    )
    if acceptance_seed == process_noise_seed:
        acceptance_seed = (acceptance_seed + 1) % _MAX_TORCH_SEED
    return SAGCouplingReplanSeeds(
        process_noise_seed=process_noise_seed,
        acceptance_seed=acceptance_seed,
    )
