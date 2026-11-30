"""Write an activation wrapper and record a successfully installed selection."""

import argparse
import json
from pathlib import Path
from shlex import quote

if __package__:
    from .environment_plan import STATE_FILE, make_plan
else:
    from environment_plan import STATE_FILE, make_plan


def activation_text(mode, env_dir, benchmarks, root):
    lines = [f"source {quote(str(env_dir / 'bin' / 'activate'))}",
             f"export PYTHONPATH={quote(str(root / 'src') + ':' + str(root))}${{PYTHONPATH:+:${{PYTHONPATH}}}}"]
    for benchmark in benchmarks:
        if benchmark in {"libero", "libero-plus"}:
            lines += [f"export LIBERO_CONFIG_PATH={quote(str(root / '.runtime' / benchmark / 'config'))}",
                      'export MUJOCO_GL="${MUJOCO_GL:-egl}"',
                      'export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"',
                      'export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"']
        elif benchmark == "robotwin":
            lines += [f"export ROBOTWIN_ROOT={quote(str(root / 'third_party' / 'RoboTwin'))}"]
    if mode == "server":
        lines += [f"export SERVER_PYTHON={quote(str(env_dir / 'bin' / 'python'))}"]
    elif mode == "client":
        lines += [f"export CLIENT_PYTHON={quote(str(env_dir / 'bin' / 'python'))}"]
    return "\n".join(lines) + "\n"


def write_activation(mode, env_dir, benchmarks, root, legacy_name=None):
    plan = make_plan(mode, benchmarks)
    target = env_dir / "activate.sh"
    target.write_text(activation_text(mode, env_dir, plan["benchmarks"], root), encoding="utf-8")
    if legacy_name:
        alias = root / ".runtime" / legacy_name / "activate.sh"
        alias.parent.mkdir(parents=True, exist_ok=True)
        alias.write_text(f"source {quote(str(target))}\n", encoding="utf-8")
    (env_dir / STATE_FILE).write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["server", "direct", "client"])
    parser.add_argument("env_dir", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("benchmarks", nargs="*")
    parser.add_argument("--legacy-name")
    args = parser.parse_args()
    write_activation(args.mode, args.env_dir.resolve(), args.benchmarks,
                     args.root.resolve(), args.legacy_name)


if __name__ == "__main__":
    main()
