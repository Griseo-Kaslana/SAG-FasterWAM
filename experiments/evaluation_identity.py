"""Lightweight file resolution and identities for evaluation resume checks."""

import hashlib
import os
from pathlib import Path


def find_dataset_stats_path(checkpoint, explicit=None):
    """Find the normalization file used by LIBERO inference, without model imports."""
    candidates = []
    if explicit is not None:
        candidates.append(Path(os.path.expandvars(str(explicit))).expanduser())
    if checkpoint is not None:
        checkpoint = Path(os.path.expandvars(str(checkpoint))).expanduser()
        candidates.extend(parent / "dataset_stats.json" for parent in list(checkpoint.parents)[:4])
    seen = set()
    for path in candidates:
        path = path.resolve()
        if path not in seen and path.is_file():
            return path
        seen.add(path)
    return None


def file_identity(value, *, hash_content=False):
    if value is None or str(value).strip().lower() in {"", "none", "null"}:
        return None
    path = Path(os.path.expandvars(str(value))).expanduser().resolve()
    record = {"path": str(path)}
    if path.is_file():
        stat = path.stat()
        # Avoid rereading multi-GB checkpoints on every worker startup. Include
        # replacement identity as well as size and nanosecond modification time.
        record.update(size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                      ctime_ns=stat.st_ctime_ns, inode=stat.st_ino)
        if hash_content:
            record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return record
