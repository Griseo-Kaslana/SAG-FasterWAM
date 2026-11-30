"""Resolve the complete benchmark selection before changing an environment."""

import argparse
import importlib.util
import json
from pathlib import Path


BENCHMARKS = ("libero", "libero-plus", "robotwin")
STATE_FILE = ".sag-environment.json"


def make_plan(mode, requested, previous=None):
    if mode not in {"server", "client", "direct"}:
        raise ValueError(f"Unknown installation mode: {mode}")
    if previous and previous["mode"] != mode:
        raise ValueError(
            f"This environment uses {previous['mode']} mode. "
            f"Choose a different --env directory for {mode} mode."
        )
    selected = set(requested) | set((previous or {}).get("benchmarks", []))
    if selected - set(BENCHMARKS):
        raise ValueError(f"Unknown benchmarks: {sorted(selected - set(BENCHMARKS))}")
    if {"libero", "libero-plus"} <= selected:
        raise ValueError(
            "LIBERO and LIBERO-Plus both provide the libero package. "
            "Install them in separate --env directories."
        )
    if mode == "server" and selected:
        raise ValueError("The server environment does not install simulators.")
    if mode != "server" and not selected:
        raise ValueError("Select at least one benchmark.")
    benchmarks = [name for name in BENCHMARKS if name in selected]
    name = "-".join(benchmarks)
    profile = "server" if mode == "server" else (
        f"direct-{name}" if mode == "direct" else f"{name}-client"
    )
    return {"mode": mode, "benchmarks": benchmarks, "profile": profile}


def check_libero_installation(benchmarks, root):
    """Also protect environments created before the setup manifest existed."""
    spec = importlib.util.find_spec("libero")
    if spec is None:
        return
    locations = [Path(path).resolve() for path in spec.submodule_search_locations or []]
    installed = None
    for name, directory in (("libero", "LIBERO"), ("libero-plus", "LIBERO-plus")):
        source = (root / "third_party" / directory).resolve()
        if any(location == source or source in location.parents for location in locations):
            installed = name
            break
    if installed is None:
        raise ValueError(
            "This environment already contains an unrecognized libero installation. "
            "Use a new --env directory to avoid replacing it."
        )
    if installed not in benchmarks:
        raise ValueError(
            f"This environment already contains {installed}. Include it in the "
            "benchmark selection, or choose a different --env directory."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["server", "direct", "client"])
    parser.add_argument("env_dir", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("benchmarks", nargs="*")
    args = parser.parse_args()
    state_file = args.env_dir / STATE_FILE
    previous = json.loads(state_file.read_text()) if state_file.exists() else None
    try:
        plan = make_plan(args.mode, args.benchmarks, previous)
        check_libero_installation(plan["benchmarks"], args.root.resolve())
    except ValueError as error:
        parser.error(str(error))
    print(plan["profile"])
    for benchmark in plan["benchmarks"]:
        print(benchmark)


if __name__ == "__main__":
    main()
