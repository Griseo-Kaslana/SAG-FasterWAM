#!/usr/bin/env python3
"""Evaluate a FasterWAM policy on a frozen RoboTwin seed list.

Replays exactly the episodes recorded by ``freeze_robotwin_seeds.py``:
for each entry the environment is initialized with the frozen raw seed and
the frozen instruction, then the official rollout loop (unchanged semantics:
``skip_get_obs_within_replan``, per-episode ``reset_model``, step limit) is
executed.  No seed scanning and no expert check happen here, so every FasterWAM
config evaluated on the same frozen list sees byte-identical episode
initializations and instructions -- success rates are paired by seed.

Episodes are appended to a JSONL record file as they complete, so a chunk can
be resumed or retried by simply re-running the same command.

Run with the RoboTwin root as the working directory.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    from experiments.robotwin.worker_progress import add_progress_options, validate_progress_options

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-list", type=Path, required=True,
                        help="Frozen seed list JSON from freeze_robotwin_seeds.py.")
    parser.add_argument("--start-index", type=int, default=0,
                        help="First position in the frozen list to evaluate.")
    parser.add_argument("--episode-count", type=int, required=True,
                        help="How many frozen episodes to evaluate in this process.")
    parser.add_argument("--env-init-retries", type=int, default=3,
                        help="Retries when rollout-stage setup_demo fails for a seed.")
    parser.add_argument("--episodes-output", type=Path, required=True,
                        help="JSONL file receiving one record per finished episode.")
    parser.add_argument("--num-gpus", type=int, default=1,
                        help="Number of GPUs for direct evaluation.")
    parser.add_argument("--max-tasks-per-gpu", type=int, default=1,
                        help="Concurrent direct workers per GPU; each loads its own model.")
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
    if parsed.num_gpus <= 0 or parsed.max_tasks_per_gpu <= 0 or parsed.episode_count <= 0:
        parser.error("GPU, worker, and episode counts must be positive")
    if parsed.worker_index is not None and not 0 <= parsed.worker_index < parsed.worker_count:
        parser.error("worker index must be within worker count")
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
    # This script lives in experiments/robotwin/, which contains a local
    # ``fasterwam/`` policy directory.  Python puts the script's directory first
    # on sys.path, which would shadow the real ``fasterwam`` package; remove it.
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

    seed_list_path = args.seed_list.resolve()
    frozen = json.loads(seed_list_path.read_text(encoding="utf-8"))
    episodes = frozen["episodes"]
    if args.start_index < 0 or args.start_index + args.episode_count > len(episodes):
        raise ValueError(
            f"chunk [{args.start_index}, {args.start_index + args.episode_count}) "
            f"outside frozen list of {len(episodes)} episodes"
        )
    chunk = episodes[args.start_index: args.start_index + args.episode_count]
    if args.worker_index is None:
        from experiments.robotwin.evaluation_identity import policy_identity, prepare_episode_run
        from experiments.robotwin.robotwin_rpc import load_policy_config
        from experiments.robotwin.frozen_direct_pool import run_pool
        from experiments.robotwin.frozen_client_pool import cleanup_on_signals

        prepare_episode_run(args, frozen, policy_identity(load_policy_config(args.eval_args)))
        with cleanup_on_signals():
            run_pool(args, frozen)
        return
    if args.worker_index is not None:
        chunk = chunk[args.worker_index::args.worker_count]

    args.episodes_output.parent.mkdir(parents=True, exist_ok=True)
    done_indices = _load_done_indices(args.episodes_output)

    sys.argv = [str(script_dir / "eval_policy.py"), *args.eval_args]
    from test_render import Sapien_TEST
    import eval_policy

    Sapien_TEST()
    user_config = eval_policy.parse_args_and_config()
    from experiments.robotwin.frozen_protocol import (
        prepare_rollout_config, prime_rollout_state, rollout_observation,
        skip_intermediate_observations, validate_seed_list,
    )
    validate_seed_list(frozen, user_config)
    skip_intermediate = skip_intermediate_observations(user_config)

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
        """Fixed-seed rollout loop mirroring the official eval loop."""
        if test_num != len(chunk):
            raise RuntimeError(
                f"official evaluator test_num={test_num} does not match "
                f"worker episode count={len(chunk)}"
            )
        eval_func = eval_policy.eval_function_decorator(config["policy_name"], "eval")
        reset_func = eval_policy.eval_function_decorator(config["policy_name"], "reset_model")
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
                reset_func(model)
                while TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
                    need_obs = True
                    if hasattr(model, "should_request_observation"):
                        need_obs = bool(model.should_request_observation())
                    observation = rollout_observation(
                        TASK_ENV, needs_action=need_obs, skip_intermediate=skip_intermediate,
                    )
                    eval_func(TASK_ENV, model, observation)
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

    official_eval = eval_policy.eval_policy
    official_path = eval_policy.Path
    if args.worker_index is not None:
        # Upstream names result directories with second-resolution timestamps.
        # Keep its auxiliary outputs separate when workers start simultaneously.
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

    print(f"FROZEN_EVAL_OUTCOME {json.dumps(outcome, sort_keys=True)}", flush=True)


if __name__ == "__main__":
    main()
