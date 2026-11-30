"""Real-process queue locking, including abrupt worker termination."""

import multiprocessing
import os
from pathlib import Path

import pytest

from experiments.libero.worker_pool import pop_task, task_queue_lock


def _hold_lock(path, ready, release, crash):
    with task_queue_lock(Path(path)):
        ready.set()
        if not release.wait(15):
            raise RuntimeError("Test did not release lock owner")
        if crash:
            os._exit(9)


def _wait_for_lock(path, started, acquired):
    started.set()
    with task_queue_lock(Path(path)):
        acquired.set()


def _stop(process):
    if process.pid is not None:
        if process.is_alive():
            process.terminate()
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join(5)


@pytest.mark.parametrize("exit_mode", ["normal", "crash", "terminate"])
def test_waiter_recovers_after_owner_exit(tmp_path, exit_mode):
    context = multiprocessing.get_context("spawn")
    ready, release, started, acquired = [context.Event() for _ in range(4)]
    path = str(tmp_path / "tasks.lock")
    owner = context.Process(target=_hold_lock, args=(path, ready, release, exit_mode == "crash"))
    waiter = context.Process(target=_wait_for_lock, args=(path, started, acquired))
    try:
        owner.start()
        assert ready.wait(10), "Owner did not acquire the lock"
        waiter.start()
        assert started.wait(10), "Waiter did not start"
        assert not acquired.wait(0.2), "Two processes entered the critical section"
        if exit_mode == "terminate":
            owner.terminate()
        else:
            release.set()
        owner.join(10)
        assert owner.exitcode is not None
        assert acquired.wait(10), "Dead owner's lock prevented recovery"
        waiter.join(10)
        assert waiter.exitcode == 0
    finally:
        _stop(owner)
        _stop(waiter)


def _drain_queue(directory, worker_id):
    root = Path(directory)
    tasks = []
    while (task := pop_task(root / "pending.txt", root / "tasks.lock", root / "status", worker_id)):
        tasks.append(f"{task[0]},{task[1]}")
    (root / f"claimed_{worker_id}.txt").write_text("\n".join(tasks), encoding="utf-8")


def test_concurrent_workers_claim_each_task_once(tmp_path):
    expected = [f"libero_spatial,{index}" for index in range(100)]
    (tmp_path / "pending.txt").write_text("\n".join(expected) + "\n", encoding="utf-8")
    context = multiprocessing.get_context("spawn")
    workers = [context.Process(target=_drain_queue, args=(str(tmp_path), str(index))) for index in range(4)]
    try:
        for process in workers:
            process.start()
        for process in workers:
            process.join(15)
            assert process.exitcode == 0
        claimed = [task for path in tmp_path.glob("claimed_*.txt")
                   for task in path.read_text(encoding="utf-8").splitlines()]
        assert sorted(claimed) == sorted(expected)
    finally:
        for process in workers:
            _stop(process)
