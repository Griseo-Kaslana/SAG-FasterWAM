#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

: "${CKPT_PATH:?Set CKPT_PATH to the FasterWAM LIBERO checkpoint.}"
: "${DATASET_STATS_PATH:?Set DATASET_STATS_PATH to dataset_stats.json.}"

export SERVER_PYTHON="${SERVER_PYTHON:-${REPO_ROOT}/.venvs/server/bin/python}"
export CLIENT_PYTHON="${CLIENT_PYTHON:-${REPO_ROOT}/.venvs/libero-client/bin/python}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${REPO_ROOT}/.runtime/libero/config}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"
NUM_GPUS="${NUM_GPUS:-8}"
CLIENTS_PER_GPU="${CLIENTS_PER_GPU:-2}"
TASK_NAME="${TASK_NAME:-libero_fasterwam_2cam224_1e-4}"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

exec "${CLIENT_PYTHON}" experiments/libero/run_libero_manager.py \
  "task=${TASK_NAME}" \
  "ckpt=${CKPT_PATH}" \
  "EVALUATION.dataset_stats_path=${DATASET_STATS_PATH}" \
  "MULTIRUN.num_gpus=${NUM_GPUS}" \
  "MULTIRUN.server_client=true" \
  "MULTIRUN.clients_per_gpu=${CLIENTS_PER_GPU}" \
  "$@"
