"""Exercise installer orchestration with downloads/builds replaced by local shims."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def installer(tmp_path):
    bash = os.environ.get("SAG_TEST_BASH")
    if bash is None and os.name != "nt":
        bash = shutil.which("bash")
    if bash is None:
        pytest.skip("Bash is needed for installer orchestration checks")
    repo = tmp_path / "repo"
    shutil.copytree(ROOT / "scripts/setup", repo / "scripts/setup")
    (repo / "experiments/robotwin/fasterwam_policy").mkdir(parents=True)
    (repo / "environments").mkdir()
    for lock in (ROOT / "environments").glob("*.txt"):
        shutil.copyfile(lock, repo / "environments" / lock.name)
    bin_dir = tmp_path / "commands"
    bin_dir.mkdir()
    log = tmp_path / "commands.log"

    def script(name, body):
        path = bin_dir / name
        path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body, encoding="utf-8", newline="\n")
        path.chmod(0o755)

    script("uname", 'if [ "$1" = -s ]; then echo Linux; else echo x86_64; fi\n')
    script("nvcc", 'echo "Cuda compilation tools, release ${SAG_TEST_CUDA_VERSION:-12.8}"\n')
    script("g++", 'exit 0\n')
    script("convert", 'exit 0\n')
    script("git", '''
if [ "$1" = clone ]; then
  mkdir -p "${@: -1}"
elif [ "${3:-}" = rev-parse ]; then
  echo same-revision
fi
''')
    script("python-shim", '''
printf 'python %s\\n' "$*" >> "$SAG_TEST_LOG"
case "$1" in
  */environment_plan.py|*/write_activation.py)
    "$SAG_TEST_PYTHON" -S "$@" | tr -d '\\r' ;;
  */check_environment.py)
    if [ -n "${SAG_FAIL_BENCHMARK:-}" ] && [ "${3:-}" = "$SAG_FAIL_BENCHMARK" ]; then exit 1; fi ;;
esac
''')
    script("uv", '''
printf 'uv %s\\n' "$*" >> "$SAG_TEST_LOG"
previous=""
for argument in "$@"; do
  if [ "$previous" = -r ]; then test -f "$argument"; fi
  previous="$argument"
done
if [ "$1" = venv ]; then
  target="${@: -1}"
  mkdir -p "$target/bin"
  touch "$target/pyvenv.cfg" "$target/bin/activate"
  cp "$SAG_TEST_COMMANDS/python-shim" "$target/bin/python"
  chmod +x "$target/bin/python"
fi
''')
    # No symbolic-link privilege is needed on Windows for this installation shim.
    script("ln", 'mkdir -p "${@: -1}"\n')
    script("readlink", 'printf "%s/experiments/robotwin/fasterwam_policy\\n" "$PWD"\n')
    env = os.environ.copy()
    env.update({
        "PATH": str(bin_dir) + os.pathsep + env.get("PATH", ""),
        "SAG_TEST_COMMANDS": bin_dir.as_posix(),
        "SAG_TEST_PYTHON": Path(sys.executable).as_posix(),
        "SAG_TEST_LOG": log.as_posix(),
        "SAG_TEST_REPO": repo.as_posix(),
        "UV_BIN": "uv", "TORCH_CUDA_ARCH_LIST": "8.0",
    })

    def run(*args, fail_benchmark="", cuda_version="12.8"):
        run_env = dict(env, SAG_FAIL_BENCHMARK=fail_benchmark, SAG_TEST_CUDA_VERSION=cuda_version)
        command = 'export PATH="$(cd "$SAG_TEST_COMMANDS" && pwd):$PATH"; exec bash scripts/setup/install.sh "$@"'
        result = subprocess.run([bash, "-c", command, "setup-test", *args], cwd=repo,
                                env=run_env, capture_output=True, text=True)
        return result

    return repo, log, run


@pytest.mark.parametrize("mode", ["direct", "client"])
@pytest.mark.parametrize("cuda_version", ["12.6", "12.8"])
def test_combined_install_uses_one_env_and_checks_both_simulators(installer, mode, cuda_version):
    repo, log, run = installer
    result = run(mode, "robotwin", "libero", "--env", ".venvs/custom env", cuda_version=cuda_version)
    assert result.returncode == 0, result.stdout + result.stderr
    env_dir = repo / ".venvs/custom env"
    state = json.loads((env_dir / ".sag-environment.json").read_text())
    assert state["benchmarks"] == ["libero", "robotwin"]
    commands = log.read_text()
    assert commands.count("uv venv") == 1
    assert f"environments/{state['profile']}.txt" in commands
    assert f"check_environment.py {mode} libero" in commands
    assert f"check_environment.py {mode} robotwin" in commands
    activation = (env_dir / "activate.sh").read_text()
    assert "LIBERO_CONFIG_PATH=" in activation and "ROBOTWIN_ROOT=" in activation
    assert not (repo / ".runtime/custom env/activate.sh").exists()


def test_incremental_install_retains_existing_benchmark(installer):
    repo, log, run = installer
    first = run("direct", "robotwin", "--env", ".venvs/shared")
    assert first.returncode == 0, first.stderr
    second = run("direct", "libero", "--env", ".venvs/shared")
    assert second.returncode == 0, second.stdout + second.stderr
    state = json.loads((repo / ".venvs/shared/.sag-environment.json").read_text())
    assert state["profile"] == "direct-libero-robotwin"
    assert log.read_text().count("uv venv") == 1


def test_failed_check_does_not_record_successful_installation(installer):
    repo, log, run = installer
    result = run("direct", "libero", "robotwin", fail_benchmark="robotwin")
    assert result.returncode != 0
    assert "check_environment.py direct robotwin" in log.read_text()
    env_dir = repo / ".venvs/libero-robotwin"
    assert not (env_dir / ".sag-environment.json").exists()
    assert not (env_dir / "activate.sh").exists()


def test_existing_conflict_fails_before_installing_packages(installer):
    repo, log, run = installer
    first = run("direct", "libero")
    assert first.returncode == 0, first.stderr
    prior_commands = log.read_text()
    result = run("direct", "libero-plus", "--env", ".venvs/libero")
    assert result.returncode != 0
    assert "separate --env" in result.stderr
    assert "uv pip" not in log.read_text()[len(prior_commands):]
    state = json.loads((repo / ".venvs/libero/.sag-environment.json").read_text())
    assert state["benchmarks"] == ["libero"]


def test_server_setup_has_no_simulator_steps_and_retains_legacy_alias(installer):
    repo, log, run = installer
    result = run("server")
    assert result.returncode == 0, result.stdout + result.stderr
    commands = log.read_text()
    assert "check_environment.py server" in commands
    assert "prepare_assets.py" not in commands
    assert (repo / ".runtime/server/activate.sh").is_file()
