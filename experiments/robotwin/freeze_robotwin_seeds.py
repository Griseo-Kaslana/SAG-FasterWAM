#!/usr/bin/env python3
"""Freeze the RoboTwin accepted-seed list for one task/setting.

The official RoboTwin evaluator (script/eval_policy.py) scans raw seeds
upward from ``100000 * (1 + seed)`` and accepts a seed only when
1) the expert-check ``setup_demo`` + ``play_once`` succeeds and reports
   ``plan_success and check_success()``, and
2) the rollout-stage ``setup_demo`` for the same seed also succeeds.

Both stages are policy-independent but not perfectly reproducible across
runs/processes, so every fresh run of the official loop evaluates a slightly
different episode set.  For paired comparison of FasterWAM configs (baseline
vs SAG-Residual) we therefore run this acceptance scan exactly once per
(task, setting), record the first N accepted ``(episode_index, raw_seed,
instruction)`` entries, and evaluate every config on that frozen list.

This driver reuses the official entrypoint with the requested episode count
(same argv parsing and ``main()`` argument construction) and patches two seams:
- ``eval_function_decorator(..., "get_model")`` returns a dummy so the policy
  checkpoint is never loaded;
- ``eval_policy.eval_policy`` is replaced by the acceptance scan below.

Run with the RoboTwin root as the working directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True,
                        help="Frozen seed list JSON output path.")
    parser.add_argument("--target-count", type=int, default=100,
                        help="Number of accepted episodes to freeze.")
    parser.add_argument("--capture-output", type=Path,
                        help="Also save the first accepted episode's initial input for latency evaluation")
    parser.add_argument("--capture-dataset-stats", type=Path)
    parser.add_argument(
        "eval_args",
        nargs=argparse.REMAINDER,
        help="official eval_policy.py arguments, preceded by --",
    )
    parsed = parser.parse_args()
    if parsed.eval_args[:1] == ["--"]:
        parsed.eval_args = parsed.eval_args[1:]
    if not parsed.eval_args:
        parser.error("official evaluator arguments are required after --")
    if parsed.target_count <= 0:
        parser.error("--target-count must be positive")
    if parsed.capture_output and (parsed.target_count != 1 or not parsed.capture_dataset_stats):
        parser.error("--capture-output requires --target-count 1 and --capture-dataset-stats")
    return parsed


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    args = _parse_args()
    robotwin_root = Path.cwd()
    script_dir = robotwin_root / "script"
    if not script_dir.is_dir():
        raise FileNotFoundError(f"run from the RoboTwin root, missing: {script_dir}")
    sys.path.insert(0, str(script_dir))

    sys.argv = [str(script_dir / "eval_policy.py"), *args.eval_args]
    from test_render import Sapien_TEST
    import eval_policy

    Sapien_TEST()
    user_config = eval_policy.parse_args_and_config()

    np = eval_policy.np
    UnStableError = eval_policy.UnStableError
    generate_episode_descriptions = eval_policy.generate_episode_descriptions

    output_path: Path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_path.with_suffix(".jsonl")

    accepted: list[dict] = []
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                accepted.append(json.loads(line))
        if accepted:
            print(f"FREEZE_RESUME {len(accepted)} episodes already frozen", flush=True)
    if args.capture_output and accepted and not args.capture_output.is_file():
        raise ValueError("The seed is already frozen but its input is missing. Rerun the capture command in a new directory")
    scan_stats = {
        "expert_check_failures": 0,
        "expert_check_errors": 0,
        "rollout_init_failures": 0,
    }
    started_at = time.time()

    def freeze_eval(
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
        """Acceptance scan replicating the official eval loop, policy-free."""
        if test_num != args.target_count:
            raise RuntimeError(
                f"official evaluator test_num={test_num} does not match "
                f"--target-count={args.target_count}"
            )
        TASK_ENV.suc = 0
        TASK_ENV.test_num = 0
        now_id = len(accepted)
        now_seed = st_seed if not accepted else int(accepted[-1]["raw_seed"]) + 1
        config["eval_mode"] = True
        from experiments.robotwin.worker_progress import mark_worker_ready

        mark_worker_ready()

        while len(accepted) < test_num:
            render_freq = config["render_freq"]
            config["render_freq"] = 0

            # ---- Stage 1: expert check (identical to the official loop) ----
            try:
                TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **config)
                episode_info = TASK_ENV.play_once()
                TASK_ENV.close_env(clear_cache=True)
            except UnStableError:
                TASK_ENV.close_env(clear_cache=True)
                scan_stats["expert_check_errors"] += 1
                now_seed += 1
                config["render_freq"] = render_freq
                continue
            except Exception:
                traceback.print_exc()
                TASK_ENV.close_env(clear_cache=True)
                scan_stats["expert_check_errors"] += 1
                now_seed += 1
                config["render_freq"] = render_freq
                continue

            if not (TASK_ENV.plan_success and TASK_ENV.check_success()):
                scan_stats["expert_check_failures"] += 1
                now_seed += 1
                config["render_freq"] = render_freq
                continue
            config["render_freq"] = render_freq

            # ---- Stage 2: rollout-stage env init + instruction sampling ----
            try:
                TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **config)
            except Exception:
                traceback.print_exc()
                TASK_ENV.close_env(clear_cache=True)
                scan_stats["rollout_init_failures"] += 1
                now_seed += 1
                continue

            episode_info_list = [episode_info["info"]]
            results = generate_episode_descriptions(task_name, episode_info_list, test_num)
            instruction = str(np.random.choice(results[0][instruction_type]))
            if args.capture_output:
                from experiments.robotwin.latency_capture import save_initial_observation

                try:
                    save_initial_observation(
                        TASK_ENV, task_name=task_name, user_config=user_config, raw_seed=now_seed,
                        instruction=instruction, output_path=args.capture_output,
                        dataset_stats_path=args.capture_dataset_stats,
                    )
                except BaseException:
                    TASK_ENV.close_env(clear_cache=True)
                    raise
            TASK_ENV.close_env(clear_cache=True)

            record = {
                "episode_index": now_id,
                "raw_seed": now_seed,
                "instruction": instruction,
            }
            accepted.append(record)
            with jsonl_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
            print(
                f"FREEZE_ACCEPT {len(accepted)}/{test_num} "
                f"raw_seed={now_seed} elapsed_s={time.time() - started_at:.1f}",
                flush=True,
            )
            now_id += 1
            now_seed += 1

        return now_seed, len(accepted)

    # The policy model is never needed for the acceptance scan.
    real_decorator = eval_policy.eval_function_decorator

    def decorator_without_model(policy_name: str, model_name: str):
        if model_name == "get_model":
            return lambda usr_args: None
        return real_decorator(policy_name, model_name)

    eval_policy.eval_function_decorator = decorator_without_model
    official_eval = eval_policy.eval_policy
    eval_policy.eval_policy = freeze_eval
    from experiments.robotwin.official_evaluator import run_official_main

    try:
        run_official_main(eval_policy, user_config, args.target_count)
    finally:
        eval_policy.eval_policy = official_eval
        eval_policy.eval_function_decorator = real_decorator

    summary = {
        "task_name": user_config["task_name"],
        "task_config": user_config["task_config"],
        "instruction_type": user_config["instruction_type"],
        "seed_arg": user_config["seed"],
        "start_raw_seed": 100000 * (1 + int(user_config["seed"])),
        "target_count": args.target_count,
        "accepted_count": len(accepted),
        "first_raw_seed": accepted[0]["raw_seed"] if accepted else None,
        "last_raw_seed": accepted[-1]["raw_seed"] if accepted else None,
        "scan_stats": scan_stats,
        "wall_seconds": time.time() - started_at,
        "episodes": accepted,
    }
    tmp_path = output_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(output_path)
    print(f"FROZEN_SEED_LIST {output_path}", flush=True)


if __name__ == "__main__":
    main()
