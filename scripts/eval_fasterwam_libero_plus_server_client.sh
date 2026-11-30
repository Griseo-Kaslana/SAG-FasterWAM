#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export SERVER_PYTHON="${SERVER_PYTHON:-${ROOT}/.venvs/server/bin/python}"
export CLIENT_PYTHON="${CLIENT_PYTHON:-${ROOT}/.venvs/libero-plus-client/bin/python}"
export PYTHON_BIN="${CLIENT_PYTHON}"
export PYTHONPATH="${ROOT}/src:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if [ ! -x "${SERVER_PYTHON}" ]; then
  echo "Model server Python is not executable: ${SERVER_PYTHON}" >&2; exit 1
fi
# Reuse the Plus source, assets, config, seeding and recovery setup.
exec bash "${ROOT}/scripts/eval_fasterwam_libero_plus.sh" \
  "MULTIRUN.server_client=true" \
  "MULTIRUN.clients_per_gpu=${CLIENTS_PER_GPU:-2}" "$@"
