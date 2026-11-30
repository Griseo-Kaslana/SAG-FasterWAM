"""Environment selection, extension, conflict protection, and activation paths."""

import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from scripts.setup import environment_plan as planner
from scripts.setup.write_activation import activation_text, write_activation


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("mode", ["direct", "client"])
@pytest.mark.parametrize("variant", ["libero", "libero-plus"])
def test_combined_selection_keeps_both_benchmarks(mode, variant):
    plan = planner.make_plan(mode, ["robotwin", variant, "robotwin"])
    assert plan["benchmarks"] == [variant, "robotwin"]
    assert (ROOT / "environments" / f"{plan['profile']}.in").is_file()
    assert (ROOT / "environments" / f"{plan['profile']}.txt").is_file()


@pytest.mark.parametrize("first,second", [("libero", "robotwin"), ("robotwin", "libero")])
def test_append_preserves_existing_selection(first, second):
    previous = planner.make_plan("direct", [first])
    plan = planner.make_plan("direct", [second], previous)
    assert plan["benchmarks"] == ["libero", "robotwin"]
    assert plan["profile"] == "direct-libero-robotwin"
    assert planner.make_plan("direct", [second], plan) == plan


@pytest.mark.parametrize("previous", [None, planner.make_plan("direct", ["libero"])])
def test_conflicting_libero_variants_rejected(previous):
    requested = ["libero-plus"] if previous else ["libero", "libero-plus"]
    with pytest.raises(ValueError, match="separate --env"):
        planner.make_plan("direct", requested, previous)


@pytest.mark.parametrize("old,new", [("client", "direct"), ("direct", "client"), ("server", "direct")])
def test_installation_cannot_change_environment_role(old, new):
    previous = planner.make_plan(old, [] if old == "server" else ["libero"])
    with pytest.raises(ValueError, match="different --env"):
        planner.make_plan(new, ["libero"], previous)


@pytest.mark.parametrize("mode,benchmarks", [("server", ["libero"]), ("direct", []), ("client", ["invalid"])])
def test_invalid_selections_fail(mode, benchmarks):
    with pytest.raises(ValueError):
        planner.make_plan(mode, benchmarks)


def test_existing_unrecorded_libero_cannot_be_replaced(monkeypatch, tmp_path):
    location = tmp_path / "third_party" / "LIBERO" / "libero"
    spec = SimpleNamespace(submodule_search_locations=[str(location)])
    monkeypatch.setattr(planner.importlib.util, "find_spec", lambda name: spec)
    planner.check_libero_installation(["libero", "robotwin"], tmp_path)
    with pytest.raises(ValueError, match="already contains libero"):
        planner.check_libero_installation(["libero-plus"], tmp_path)
    with pytest.raises(ValueError, match="unrecognized"):
        planner.check_libero_installation(["libero"], tmp_path / "other-checkout")


def test_custom_combined_activation_uses_one_interpreter_and_both_simulators():
    env_dir = PurePosixPath("/scratch/my env")
    root = PurePosixPath("/work/SAG FasterWAM")
    text = activation_text("client", env_dir, ["libero", "robotwin"], root)
    assert f"source {shlex.quote(str(env_dir / 'bin/activate'))}" in text
    assert f"export CLIENT_PYTHON={shlex.quote(str(env_dir / 'bin/python'))}" in text
    assert "LIBERO_CONFIG_PATH=" in text and "ROBOTWIN_ROOT=" in text
    assert "/.runtime/libero/config" in text
    assert "SERVER_PYTHON=" not in text


def test_server_activation_does_not_add_simulator_paths():
    text = activation_text("server", PurePosixPath("/env/server"), [], PurePosixPath("/repo"))
    assert "SERVER_PYTHON=/env/server/bin/python" in text
    assert "LIBERO_CONFIG_PATH" not in text and "ROBOTWIN_ROOT" not in text


def test_activation_records_selection_and_retains_legacy_alias(tmp_path):
    root = tmp_path / "repo"
    env_dir = root / ".venvs/libero"
    env_dir.mkdir(parents=True)
    write_activation("direct", env_dir, ["libero", "robotwin"], root, "libero")
    assert json.loads((env_dir / planner.STATE_FILE).read_text())["benchmarks"] == ["libero", "robotwin"]
    assert (env_dir / "activate.sh").is_file()
    assert str(env_dir / "activate.sh") in (root / ".runtime/libero/activate.sh").read_text()


def test_custom_environment_does_not_overwrite_default_activation(tmp_path):
    env_dir = tmp_path / "custom env"
    env_dir.mkdir()
    root = tmp_path / "repo"
    write_activation("client", env_dir, ["robotwin"], root)
    assert (env_dir / "activate.sh").is_file()
    assert not (root / ".runtime").exists()


@pytest.fixture
def bash():
    executable = os.environ.get("SAG_TEST_BASH")
    if executable is None and os.name != "nt":
        executable = shutil.which("bash")
    if executable is None:
        pytest.skip("Bash is needed for installer CLI checks")
    return executable


@pytest.mark.parametrize("arguments", [
    ["direct", "libero", "libero-plus"],
    ["client", "libero-plus", "robotwin", "libero"],
    ["server", "robotwin"], ["direct"],
    ["direct", "libero", "--env"], ["direct", "unknown"],
])
def test_invalid_cli_arguments_fail_before_installing(bash, arguments):
    result = subprocess.run([bash, "scripts/setup/install.sh", *arguments],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "Linux" not in result.stderr


def test_help_documents_multiple_benchmarks_and_custom_env(bash):
    result = subprocess.run([bash, "scripts/setup/install.sh", "--help"],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "BENCHMARK..." in result.stdout and "--env PATH" in result.stdout
