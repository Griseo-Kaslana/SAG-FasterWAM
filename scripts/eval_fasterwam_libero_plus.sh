#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

: "${CKPT_PATH:?Set CKPT_PATH to the FasterWAM LIBERO checkpoint.}"
: "${DATASET_STATS_PATH:?Set DATASET_STATS_PATH to dataset_stats.json.}"

PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venvs/libero-plus/bin/python}"
LIBERO_PLUS_SOURCE_DIR="${REPO_ROOT}/third_party/LIBERO-plus"
LIBERO_PLUS_RUNTIME_DIR="${REPO_ROOT}/.runtime/libero-plus"
IMAGEMAGICK_ROOT="${LIBERO_PLUS_RUNTIME_DIR}/imagemagick"
IMAGEMAGICK_LIBRARY_DIR="${IMAGEMAGICK_ROOT}/usr/lib/x86_64-linux-gnu"
IMAGEMAGICK_CODER_DIR="${IMAGEMAGICK_LIBRARY_DIR}/ImageMagick-6.9.12/modules-Q16/coders"
if [ ! -x "${PYTHON_BIN}" ]; then
  echo "LIBERO-plus Python is not executable: ${PYTHON_BIN}" >&2
  exit 1
fi
if [ ! -d "${LIBERO_PLUS_SOURCE_DIR}" ]; then
  echo "LIBERO-plus source is missing: ${LIBERO_PLUS_SOURCE_DIR}" >&2
  exit 1
fi
export LIBERO_CONFIG_PATH="${LIBERO_PLUS_CONFIG_PATH:-${LIBERO_PLUS_RUNTIME_DIR}/config}"
if [ ! -f "${LIBERO_CONFIG_PATH}/config.yaml" ]; then
  echo "LIBERO-plus runtime config is missing: ${LIBERO_CONFIG_PATH}/config.yaml" >&2
  exit 1
fi

NUM_GPUS="${NUM_GPUS:-2}"
TASK_NAME="${TASK_NAME:-libero_fasterwam_2cam224_1e-4}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"
if [ -d "${IMAGEMAGICK_CODER_DIR}" ]; then
  export MAGICK_CONFIGURE_PATH="${IMAGEMAGICK_ROOT}/etc/ImageMagick-6"
  export MAGICK_CODER_MODULE_PATH="${IMAGEMAGICK_CODER_DIR}"
  export LD_LIBRARY_PATH="${IMAGEMAGICK_LIBRARY_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
export PYTHONPATH="${LIBERO_PLUS_SOURCE_DIR}:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

exec "${PYTHON_BIN}" experiments/libero/run_libero_plus_manager.py \
  --config-name sim_libero_plus \
  "task=${TASK_NAME}" \
  "ckpt=${CKPT_PATH}" \
  "EVALUATION.dataset_stats_path=${DATASET_STATS_PATH}" \
  "MULTIRUN.num_gpus=${NUM_GPUS}" \
  "$@"
