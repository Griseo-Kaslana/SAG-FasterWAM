from types import SimpleNamespace

import pytest

from experiments.robotwin.official_evaluator import run_official_main


def upstream_main(config):
    test_num = 100
    assert config["eval_num_episodes"] == test_num
    successes = sum(config["rollout"](index) for index in range(test_num))
    config["result"].write_text(str(successes / test_num))
    return test_num


@pytest.mark.parametrize("count", [1, 5, 100, 120])
def test_requested_count_controls_rollouts_and_upstream_result(tmp_path, count):
    module = SimpleNamespace(main=upstream_main)
    visited = []

    def rollout(index):
        visited.append(index)
        return index != 0

    config = dict(eval_num_episodes=100, rollout=rollout, result=tmp_path / "result.txt")
    original_code = module.main.__code__
    assert run_official_main(module, config, count) == count
    assert visited == list(range(count))
    assert float(config["result"].read_text()) == (count - 1) / count
    assert config["eval_num_episodes"] == 100
    assert module.main.__code__ is original_code


def changed_upstream_main(config):
    test_num = 200
    return test_num


def test_changed_upstream_contract_is_not_silently_accepted():
    with pytest.raises(RuntimeError, match="Unexpected RoboTwin"):
        run_official_main(SimpleNamespace(main=changed_upstream_main), {}, 5)
