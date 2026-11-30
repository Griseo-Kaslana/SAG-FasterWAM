#!/usr/bin/env python3
"""Frozen-seed RoboTwin evaluation client (model served over RPC).

Identical protocol to ``eval_robotwin_frozen.py`` (same frozen seed list,
same per-episode records, same rollout semantics incl.
``skip_get_obs_within_replan``) but the policy runs in a separate model
server process (``robotwin_model_server.py``); this worker only runs the
SAPIEN environment and talks to the server over the RoboTwin socket
protocol.

The action queue mirrors ``WorldActionRobotWinPolicy`` semantics locally:
when the queue is empty the worker renders an observation, sends it to the
server, and queues the first ``replan_steps`` actions of the returned chunk.

Run with the RoboTwin root as the working directory.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from collections import deque
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    from experiments.robotwin.worker_progress import add_progress_options, validate_progress_options

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-list", type=Path, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--episode-count", type=int, required=True)
    parser.add_argument("--env-init-retries", type=int, default=3)
    parser.add_argument("--episodes-output", type=Path, required=True)
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=8000)
    parser.add_argument("--server-model-fingerprint", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--workers", type=int, default=2,
                        help="Number of simulator clients to run in parallel.")
    parser.add_argument("--worker-index", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-count", type=int, default=1, help=argparse.SUPPRESS)
    add_progress_options(parser)
    parser.add_argument(
        "eval_args",
        nargs=argparse.REMAINDER,
        help="official eval_policy.py arguments, preceded by --",
    )
    parsed = parser.parse_args()
    try:
        validate_progress_options(parsed)
    except ValueError as error:
        parser.error(str(error))
    if parsed.eval_args[:1] == ["--"]:
        parsed.eval_args = parsed.eval_args[1:]
    if not parsed.eval_args:
        parser.error("official evaluator arguments are required after --")
    if parsed.workers <= 0 or parsed.worker_count <= 0 or parsed.episode_count <= 0:
        parser.error("Worker and episode counts must be positive")
    if parsed.start_index < 0 or parsed.env_init_retries < 0:
        parser.error("Start index and retry count must be non-negative")
    if not 1 <= parsed.server_port <= 65535:
        parser.error("Server port must be between 1 and 65535")
    if parsed.worker_index is not None and not 0 <= parsed.worker_index < parsed.worker_count:
        parser.error("Worker index must be within worker count")
    return parsed


def _load_done_indices(path: Path) -> set[int]:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            done.add(int(json.loads(line)["episode_index"]))
    return done


def main() -> None:
    script_parent = Path(__file__).resolve().parent
    sys.path = [
        entry for entry in sys.path
        if entry and Path(entry).resolve() != script_parent
    ]
    sys.path.insert(0, str(script_parent.parents[1]))
    args = _parse_args()

    robotwin_root = Path.cwd()
    script_dir = robotwin_root / "script"
    if not script_dir.is_dir():
        raise FileNotFoundError(f"run from the RoboTwin root, missing: {script_dir}")
    sys.path.insert(0, str(script_dir))

    frozen = json.loads(args.seed_list.resolve().read_text(encoding="utf-8"))
    episodes = frozen["episodes"]
    if args.start_index < 0 or args.start_index + args.episode_count > len(episodes):
        raise ValueError(
            f"chunk [{args.start_index}, {args.start_index + args.episode_count}) "
            f"outside frozen list of {len(episodes)} episodes"
        )
    chunk = episodes[args.start_index: args.start_index + args.episode_count]
    if args.worker_index is None:
        from experiments.robotwin.frozen_client_pool import (
            Endpoint, EvaluationPlan, cleanup_on_signals, run_clients,
        )
        from experiments.robotwin.robotwin_rpc import load_policy_config, model_metadata
        from experiments.robotwin.evaluation_identity import prepare_episode_run
        from experiments.robotwin.frozen_protocol import validate_seed_list

        validate_seed_list(frozen, load_policy_config(args.eval_args))
        metadata = model_metadata(args.server_host, args.server_port)
        prepare_episode_run(args, frozen, metadata)
        args.server_model_fingerprint = metadata["fingerprint"]
        plan = EvaluationPlan(args, frozen)
        with cleanup_on_signals():
            run_clients(args, plan, [Endpoint(args.server_host, args.server_port)] * args.workers)
        return
    chunk = chunk[args.worker_index::args.worker_count]
    args.episodes_output.parent.mkdir(parents=True, exist_ok=True)
    done_indices = _load_done_indices(args.episodes_output)

    sys.argv = [str(script_dir / "eval_policy.py"), *args.eval_args]
    from test_render import Sapien_TEST
    import eval_policy
    from eval_policy_client import ModelClient

    Sapien_TEST()
    user_config = eval_policy.parse_args_and_config()
    from experiments.robotwin.frozen_protocol import (
        prepare_rollout_config, prime_rollout_state, rollout_observation,
        skip_intermediate_observations, validate_seed_list,
    )
    validate_seed_list(frozen, user_config)
    skip_intermediate = skip_intermediate_observations(user_config)
    client = ModelClient(host=args.server_host, port=args.server_port, timeout=600)
    from experiments.robotwin.robotwin_rpc import validate_metadata

    try:
        metadata = validate_metadata(client.call(func_name="metadata", obs=None))
        if args.server_model_fingerprint and metadata["fingerprint"] != args.server_model_fingerprint:
            raise ValueError("Model server configuration changed before worker startup")
        replan_steps = metadata["replan_steps"]
    except BaseException:
        client.close()
        raise
    outcome = {"evaluated": 0, "successes": 0, "env_failed": 0}

    def frozen_eval(
        task_name: str,
        TASK_ENV,
        config: dict,
        model,
        st_seed: int,
        test_num: int = 100,
        video_size=None,
        instruction_type=None,
        skip_get_obs_within_replan: bool = False,
    ):
        if test_num != len(chunk):
            raise RuntimeError(
                f"official evaluator test_num={test_num} does not match "
                f"worker episode count={len(chunk)}"
            )
        clear_cache_freq = int(config["clear_cache_freq"])
        from experiments.robotwin.worker_progress import mark_worker_ready

        mark_worker_ready()
        config = prepare_rollout_config(config)
        TASK_ENV.suc = 0
        TASK_ENV.test_num = 0

        for position, entry in enumerate(chunk):
            episode_index = int(entry["episode_index"])
            if episode_index in done_indices:
                continue
            raw_seed = int(entry["raw_seed"])
            record = {
                "episode_index": episode_index,
                "raw_seed": raw_seed,
                "started_at_unix_s": time.time(),
            }

            env_retries = 0
            while True:
                try:
                    TASK_ENV.setup_demo(
                        now_ep_num=episode_index, seed=raw_seed, is_test=True, **config
                    )
                    break
                except Exception:
                    traceback.print_exc()
                    env_retries += 1
                    try:
                        TASK_ENV.close_env(clear_cache=True)
                    except Exception:
                        pass
                    if env_retries > args.env_init_retries:
                        break
            if env_retries > args.env_init_retries:
                record.update(state="env_failed", env_retries=env_retries)
                outcome["env_failed"] += 1
            else:
                prime_rollout_state(TASK_ENV, task_name)
                TASK_ENV.set_instruction(instruction=entry["instruction"])
                succ = False
                client.call(func_name="reset_model",
                            obs={"__episode_index__": episode_index})
                pending_actions: deque = deque()
                while TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
                    observation = rollout_observation(
                        TASK_ENV, needs_action=not pending_actions,
                        skip_intermediate=skip_intermediate,
                    )
                    if not pending_actions:
                        observation["__instruction__"] = entry["instruction"]
                        observation["__episode_index__"] = episode_index
                        action_chunk = client.call(
                            func_name="infer_action_chunk", obs=observation
                        )
                        n_exec = min(replan_steps, len(action_chunk))
                        for i in range(n_exec):
                            pending_actions.append(action_chunk[i])
                    action = pending_actions.popleft()
                    TASK_ENV.take_action(action, action_type="qpos")
                    if TASK_ENV.eval_success:
                        succ = True
                        break
                record.update(
                    state="evaluated",
                    success=bool(succ),
                    action_steps=int(TASK_ENV.take_action_cnt),
                    env_retries=env_retries,
                )
                outcome["evaluated"] += 1
                outcome["successes"] += int(succ)
                if succ:
                    TASK_ENV.suc += 1

            TASK_ENV.close_env(clear_cache=((position + 1) % clear_cache_freq == 0))
            if TASK_ENV.render_freq:
                TASK_ENV.viewer.close()
            TASK_ENV.test_num += 1
            record["wall_seconds"] = time.time() - record["started_at_unix_s"]
            with args.episodes_output.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
                stream.flush()
            done_indices.add(episode_index)
            print(
                f"FROZEN_EPISODE index={episode_index} raw_seed={raw_seed} "
                f"state={record['state']} success={record.get('success')} "
                f"progress={len(done_indices)}/{len(chunk)}",
                flush=True,
            )

        return st_seed, outcome["successes"]

    # The official main() would load the 30GB model here; skip it.
    real_decorator = eval_policy.eval_function_decorator

    def decorator_without_model(policy_name: str, model_name: str):
        if model_name == "get_model":
            return lambda usr_args: None
        return real_decorator(policy_name, model_name)

    eval_policy.eval_function_decorator = decorator_without_model
    official_eval = eval_policy.eval_policy
    official_path = eval_policy.Path

    def worker_output_path(path, *parts):
        if str(path).startswith("eval_result/"):
            return args.episodes_output.parent / f"official_{args.worker_index}"
        return official_path(path, *parts)

    eval_policy.Path = worker_output_path
    eval_policy.eval_policy = frozen_eval
    try:
        from experiments.robotwin.official_evaluator import run_official_main

        run_official_main(eval_policy, user_config, len(chunk))
    finally:
        eval_policy.eval_policy = official_eval
        eval_policy.Path = official_path
        eval_policy.eval_function_decorator = real_decorator
        close_client = getattr(client, "close", None)
        if callable(close_client):
            close_client()

    print(f"FROZEN_EVAL_OUTCOME {json.dumps(outcome, sort_keys=True)}", flush=True)


if __name__ == "__main__":
    main()
