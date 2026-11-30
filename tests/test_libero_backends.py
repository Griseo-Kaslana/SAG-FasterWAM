from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock

import pytest

from experiments.libero import libero_backends as backends


def test_standard_loader_uses_the_current_direct_init_path(monkeypatch) -> None:
    task = SimpleNamespace(problem_folder="suite", init_states_file="direct.init")
    loaded = object()
    monkeypatch.setattr(backends, "get_libero_path", lambda _: "/states")
    monkeypatch.setattr(backends.torch, "load", lambda path, **kwargs: (path, kwargs, loaded))

    path, kwargs, value = backends.load_task_initial_states("standard", object(), task, 3)

    assert path == Path('/states/suite/direct.init')
    assert kwargs == {"weights_only": False}
    assert value is loaded


def test_plus_loader_uses_native_task_suite_mapping() -> None:
    suite = Mock()
    suite.get_task_init_states.return_value = ["mapped"]
    task = SimpleNamespace(problem_folder="suite", init_states_file="x_table_1.pruned_init")

    assert backends.load_task_initial_states("plus", suite, task, 7) == ["mapped"]
    suite.get_task_init_states.assert_called_once_with(7)


@pytest.mark.parametrize("name", ["", "libero", "PLUS", "standard-plus"])
def test_backend_resolver_rejects_unknown_names(name: str) -> None:
    with pytest.raises(ValueError, match="Unsupported LIBERO backend"):
        backends.resolve_libero_backend(name)


def test_plus_environment_converts_the_bddl_path_to_string(monkeypatch) -> None:
    captured = {}

    class FakeEnv:
        def seed(self, value):
            captured["seed"] = value

    def fake_env(**kwargs):
        captured["kwargs"] = kwargs
        return FakeEnv()

    task = SimpleNamespace(
        language="instruction",
        problem_folder="suite",
        bddl_file="task.bddl",
    )
    monkeypatch.setattr(backends, "get_libero_path", lambda _: "/bddl")
    monkeypatch.setattr(backends, "OffScreenRenderEnv", fake_env)

    env, description = backends.get_libero_plus_env(task, resolution=256, seed=42)

    assert isinstance(env, FakeEnv)
    assert description == "instruction"
    assert captured["kwargs"]["bddl_file_name"] == str(Path('/bddl/suite/task.bddl'))
    assert isinstance(captured["kwargs"]["bddl_file_name"], str)
    assert captured["seed"] == 42


def test_legacy_chunk_environment_helper_accepts_plus_string_operations(monkeypatch):
    import libero.libero as package
    import libero.libero.envs as envs
    from experiments.libero.libero_utils import get_libero_env

    received = {}

    class PlusEnv:
        def __init__(self, **kwargs):
            filename = kwargs['bddl_file_name']
            # The pinned Plus constructor checks substrings before loading assets.
            assert '_view_' in filename and '_initstate_' in filename
            received['filename'] = filename

        def seed(self, seed):
            received['seed'] = seed

    monkeypatch.setattr(package, 'get_libero_path', lambda _: '/bddl')
    monkeypatch.setattr(envs, 'OffScreenRenderEnv', PlusEnv)
    task = SimpleNamespace(language='test instruction', problem_folder='suite',
                           bddl_file='task_view_0_0_100_0_0_initstate_0.bddl')
    environment, description = get_libero_env(task, 256, 42)
    assert isinstance(environment, PlusEnv)
    assert description == task.language
    assert isinstance(received['filename'], str)
    assert received['seed'] == 42
