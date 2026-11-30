"""Write a separate, non-interactive LIBERO configuration for each benchmark."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--config-dir", required=True, type=Path)
    args = parser.parse_args()
    root = args.source_root.resolve() / "libero" / "libero"
    values = {"benchmark_root": root, "bddl_files": root / "bddl_files",
              "init_states": root / "init_files", "assets": root / "assets",
              "datasets": root.parent / "datasets"}
    for key in ("bddl_files", "init_states", "assets"):
        if not values[key].is_dir():
            raise FileNotFoundError(values[key])
    args.config_dir.mkdir(parents=True, exist_ok=True)
    (args.config_dir / "config.yaml").write_text(
        "".join(f"{key}: {json.dumps(str(value))}\n" for key, value in values.items()), encoding="utf-8")


if __name__ == "__main__":
    main()
