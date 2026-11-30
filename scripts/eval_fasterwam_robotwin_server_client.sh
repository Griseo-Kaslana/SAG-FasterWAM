#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
: "${CKPT_PATH:?Set CKPT_PATH to the FasterWAM RoboTwin checkpoint.}"
: "${DATASET_STATS_PATH:?Set DATASET_STATS_PATH to the RoboTwin statistics JSON.}"
SERVER_PYTHON="${SERVER_PYTHON:-${ROOT}/.venvs/server/bin/python}"
CLIENT_PYTHON="${CLIENT_PYTHON:-${ROOT}/.venvs/robotwin-client/bin/python}"
ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-${ROOT}/third_party/RoboTwin}"
SERVER_PORT="${SERVER_PORT:-8000}"
EPISODE_COUNT="${EPISODE_COUNT:-100}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/outputs/robotwin/server-client}"
NUM_GPUS="${NUM_GPUS:-1}"
CLIENTS_PER_GPU="${CLIENTS_PER_GPU:-2}"
export PYTHONPATH="${ROOT}/src:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
ARGS=(--config "${ROOT}/experiments/robotwin/fasterwam_policy/deploy_policy.yml"
  --overrides
  --ckpt_setting "${CKPT_PATH}" --dataset_stats_path "${DATASET_STATS_PATH}"
  "$@")
# Preserve the explicit single-list entrypoint for existing evaluation scripts.
if [[ -n "${SEED_LIST:-}" ]]; then
  : "${TASK_NAME:?Set TASK_NAME when supplying SEED_LIST.}"
  ARGS+=(--task_name "${TASK_NAME}" --task_config "${TASK_CONFIG:-demo_clean}"
    --eval_num_episodes "${EPISODE_COUNT}")
  cd "${ROBOTWIN_ROOT}"
  exec "${CLIENT_PYTHON}" -m experiments.robotwin.frozen_client_pool \
    --num-gpus "${NUM_GPUS}" --clients-per-gpu "${CLIENTS_PER_GPU}" \
    --server-python "${SERVER_PYTHON}" --server-port "${SERVER_PORT}" \
    --server-startup-timeout "${SERVER_STARTUP_TIMEOUT:-900}" \
    --progress-timeout "${PROGRESS_TIMEOUT:-600}" \
    --worker-startup-timeout "${WORKER_STARTUP_TIMEOUT:-900}" \
    --max-worker-restarts "${MAX_WORKER_RESTARTS:-3}" \
    --seed-list "${SEED_LIST}" --start-index "${START_INDEX:-0}" \
    --episode-count "${EPISODE_COUNT}" --episodes-output "${OUTPUT_DIR}/episodes.jsonl" \
    -- "${ARGS[@]}"
fi
read -r -a TASK_SELECTION <<< "${TASKS:-${TASK_NAME:-all}}"
read -r -a SETTING_SELECTION <<< "${SETTINGS:-${TASK_CONFIG:-demo_clean demo_randomized}}"
cd "${ROOT}"
exec "${CLIENT_PYTHON}" -m experiments.robotwin.run_robotwin_benchmark \
  --mode server-client --robotwin-root "${ROBOTWIN_ROOT}" \
  --tasks "${TASK_SELECTION[@]}" --settings "${SETTING_SELECTION[@]}" \
  --num-gpus "${NUM_GPUS}" --clients-per-gpu "${CLIENTS_PER_GPU}" \
  --server-python "${SERVER_PYTHON}" --server-port "${SERVER_PORT}" \
  --server-startup-timeout "${SERVER_STARTUP_TIMEOUT:-900}" \
  --progress-timeout "${PROGRESS_TIMEOUT:-600}" \
  --worker-startup-timeout "${WORKER_STARTUP_TIMEOUT:-900}" \
  --max-worker-restarts "${MAX_WORKER_RESTARTS:-3}" \
  --seed-dir "${SEED_DIR:-${ROOT}/outputs/robotwin/seeds}" \
  --episode-count "${EPISODE_COUNT}" --output-dir "${OUTPUT_DIR}" \
  -- "${ARGS[@]}"
