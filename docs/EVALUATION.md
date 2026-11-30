# Evaluation details

See the [README](../README.md#3-task-performance-evaluation) for direct and server-client evaluation
on LIBERO, LIBERO-Plus, and RoboTwin 2.0.

## RoboTwin task selection and seeds

`run_robotwin_benchmark.py` supports direct evaluation, automatic server-client
launch, and clients connected to an existing server. All three default to the
full task list in RoboTwin's `task_config/_eval_step_limit.yml`, both
`demo_clean` and `demo_randomized`, and 100 episodes per task and setting.

- `--tasks all`: Evaluate every task. Replace `all` with space-separated task names for a subset.
- `--settings demo_clean demo_randomized`: Evaluate both settings or choose either one.
- `--episode-count 100`: Episodes per task and setting.
- `--seed-dir`: Shared seed cache, defaulting to `outputs/robotwin/seeds`.

Before evaluation, missing seed lists are generated using RoboTwin's expert
checks. Lists are stored separately by seed, instruction type, task, setting,
and episode count. Subsequent methods and modes reuse these lists. Automatic
launch starts model servers after seed preparation and reuses them across tasks.

Rerunning a command resumes completed episodes. Use a new output directory when
changing inference settings. `summary.csv` reports each task and setting, and
`summary.json` also reports averages for each setting. Only episodes that finish
evaluation count toward the success-rate denominator, including both task
successes and task failures. Environment initialization failures are recorded
separately and excluded. Results include the success rate and
`successes_over_total` (for example, `60/98`) even when fewer than the requested
episodes finish. With no valid episodes, the count is `0/0` and the rate is empty.
The `complete` flag indicates whether the requested valid episode count was reached.

For each setting, `success_rate` remains the mean over tasks with valid results.
The summary also reports total successes and valid episodes, their ratio in
`pooled_success_rate`, and the number of tasks with valid results in `evaluated_tasks`.

Automatic replacement of invalid episodes and cross-method paired selection
are not yet implemented.

The single-task frozen evaluators and original `run_robotwin_manager.py` remain
available for existing workflows.

## Same-machine server launchers

| Benchmark | Launcher |
| --- | --- |
| LIBERO | `scripts/eval_fasterwam_libero_server_client.sh` |
| LIBERO-Plus | `scripts/eval_fasterwam_libero_plus_server_client.sh` |
| RoboTwin 2.0 | `scripts/eval_fasterwam_robotwin_server_client.sh` |

Set `CKPT_PATH` and `DATASET_STATS_PATH` to absolute paths. The launchers use
`.venvs/server/bin/python` for the model and the matching benchmark client
environment. Override `SERVER_PYTHON` and `CLIENT_PYTHON` for custom paths.

All three support `NUM_GPUS` and `CLIENTS_PER_GPU`, with one model server per GPU.
For RoboTwin, `TASKS` defaults to `all` and `SETTINGS` defaults to
`demo_clean demo_randomized`. An explicit `SEED_LIST` with `TASK_NAME` retains
the single-task workflow. For manual launch, use `--workers` to start multiple
clients sharing one server.
