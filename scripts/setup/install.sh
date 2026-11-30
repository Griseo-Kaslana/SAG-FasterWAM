#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
usage() {
  echo "Usage: bash scripts/setup/install.sh server [--env PATH]"
  echo "       bash scripts/setup/install.sh {direct|client} BENCHMARK... [--env PATH]"
  echo "Benchmarks: libero, libero-plus, robotwin"
  echo "Combine robotwin with libero or libero-plus; keep the two LIBERO variants separate."
  echo "Example: bash scripts/setup/install.sh direct libero robotwin --env .venvs/eval"
}
MODE="${1:-}"
case "${MODE}" in
  -h|--help) usage; exit 0 ;;
  server|direct|client) shift ;;
  *) usage >&2; exit 2 ;;
esac
REQUESTED=()
CUSTOM_ENV=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --env)
      [ "$#" -ge 2 ] && [ -n "$2" ] && [ -z "${CUSTOM_ENV}" ] || {
        echo "Provide --env PATH once." >&2; exit 2;
      }
      CUSTOM_ENV="$2"; shift 2 ;;
    libero|libero-plus|robotwin) REQUESTED+=("$1"); shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
BENCHMARKS=()
for candidate in libero libero-plus robotwin; do
  for requested in "${REQUESTED[@]}"; do
    if [ "${requested}" = "${candidate}" ]; then
      BENCHMARKS+=("${candidate}"); break
    fi
  done
done
if [[ " ${BENCHMARKS[*]} " == *" libero "* && " ${BENCHMARKS[*]} " == *" libero-plus "* ]]; then
  echo "LIBERO and LIBERO-Plus must use separate --env directories." >&2; exit 2
fi
if { [ "${MODE}" = server ] && [ "${#BENCHMARKS[@]}" -ne 0 ]; } ||
   { [ "${MODE}" != server ] && [ "${#BENCHMARKS[@]}" -eq 0 ]; }; then
  usage >&2; exit 2
fi
if [ "$(uname -s)" != Linux ]; then
  echo "This installer targets Linux x86_64." >&2; exit 1
fi
if [ "$(uname -m)" != x86_64 ]; then
  echo "The pinned CUDA and simulator wheels target x86_64." >&2; exit 1
fi
UV="${UV_BIN:-uv}"
command -v "${UV}" >/dev/null || { echo "Install uv: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
command -v git >/dev/null
ENV_NAME="$(IFS=-; echo "${BENCHMARKS[*]}")"
[ "${MODE}" != server ] || ENV_NAME=server
[ "${MODE}" != client ] || ENV_NAME="${ENV_NAME}-client"
ACTIVATION_OPTIONS=()
if [ -n "${CUSTOM_ENV}" ]; then
  ENV_DIR="$(realpath -m -- "${CUSTOM_ENV}")"
else
  ENV_DIR="${ROOT}/.venvs/${ENV_NAME}"
  ACTIVATION_OPTIONS=(--legacy-name "${ENV_NAME}")
fi
PYTHON="${ENV_DIR}/bin/python"
if [ ! -f "${ENV_DIR}/pyvenv.cfg" ]; then
  "${UV}" venv --python 3.10 "${ENV_DIR}"
fi
"${PYTHON}" -c 'import sys; assert sys.version_info[:2] == (3, 10), "This environment must use Python 3.10"'
# Include previously installed benchmarks when extending the same environment.
# Validate before installing packages so a conflicting request cannot replace LIBERO.
PLAN_OUTPUT="$("${PYTHON}" scripts/setup/environment_plan.py "${MODE}" "${ENV_DIR}" "${ROOT}" "${BENCHMARKS[@]}")"
mapfile -t PLAN <<< "${PLAN_OUTPUT}"
PROFILE="${PLAN[0]}"
BENCHMARKS=("${PLAN[@]:1}")
has_benchmark() { [[ " ${BENCHMARKS[*]} " == *" $1 "* ]]; }
if has_benchmark robotwin; then
  # Let PyTorch's extension build check CUDA/compiler compatibility.
  command -v nvcc >/dev/null || { echo "RoboTwin's CUDA extensions need nvcc from a compatible CUDA toolkit on PATH." >&2; exit 1; }
  command -v g++ >/dev/null || { echo "RoboTwin's CUDA extensions need a C++ compiler (g++)." >&2; exit 1; }
fi
if has_benchmark libero-plus; then
  command -v convert >/dev/null || { echo "Install the system ImageMagick library/tools for LIBERO-Plus (Ubuntu: apt install imagemagick libmagickwand-dev)." >&2; exit 1; }
fi

clone_pinned() {
  local url="$1" revision="$2" target="$3"
  if [ ! -e "${target}" ]; then
    git clone --filter=blob:none "${url}" "${target}"
    git -C "${target}" checkout --detach "${revision}"
  else
    local expected actual
    expected="$(git -C "${target}" rev-parse "${revision}^{commit}")"
    actual="$(git -C "${target}" rev-parse HEAD)"
    if [ "${actual}" != "${expected}" ]; then
      echo "${target} is at ${actual}; expected ${revision}. Existing files were preserved." >&2
      exit 1
    fi
  fi
}

BUILD_OPTIONS=()
if has_benchmark libero || has_benchmark libero-plus; then
  # egl-probe's setup.py invokes cmake without declaring it as a build dependency.
  "${UV}" pip install --python "${PYTHON}" cmake==3.31.10 setuptools==80.10.2 wheel==0.46.3
  export PATH="${ENV_DIR}/bin:${PATH}"
  BUILD_OPTIONS=(--no-build-isolation-package egl-probe)
fi
# Install one jointly resolved profile for the entire selected combination.
"${UV}" pip install --python "${PYTHON}" --torch-backend cu128 \
  "${BUILD_OPTIONS[@]}" -r "environments/${PROFILE}.txt"

mkdir -p "${ROOT}/third_party"
for BENCHMARK in "${BENCHMARKS[@]}"; do
case "${BENCHMARK}" in
  libero|libero-plus)
    if [ "${BENCHMARK}" = libero ]; then
      SOURCE="${ROOT}/third_party/LIBERO"
      clone_pinned https://github.com/Lifelong-Robot-Learning/LIBERO.git \
        8f1084e3132a39270c3a13ebe37270a43ece2a01 "${SOURCE}"
    else
      SOURCE="${ROOT}/third_party/LIBERO-plus"
      clone_pinned https://github.com/sylvestf/LIBERO-plus.git 4976dc3 "${SOURCE}"
    fi
    # Both upstream setup.py files have empty dependency lists; the profile
    # above supplies their runtime dependencies explicitly.
    "${UV}" pip install --python "${PYTHON}" -e "${SOURCE}"
    "${PYTHON}" scripts/setup/prepare_assets.py "${BENCHMARK}" "${SOURCE}"
    "${PYTHON}" scripts/setup/configure_libero.py \
      --source-root "${SOURCE}" --config-dir "${ROOT}/.runtime/${BENCHMARK}/config"
    ;;
  robotwin)
    SOURCE="${ROOT}/third_party/RoboTwin"
    clone_pinned https://github.com/RoboTwin-Platform/RoboTwin.git \
      bf44be51cf5717a5595ce59447f2cf5263d2aa95 "${SOURCE}"
    clone_pinned https://github.com/facebookresearch/pytorch3d.git \
      75ebeeaea0908c5527e7b1e305fbc7681382db47 "${ROOT}/third_party/pytorch3d"
    clone_pinned https://github.com/NVlabs/curobo.git v0.7.8 "${SOURCE}/envs/curobo"
    if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
      "${PYTHON}" -c 'import torch; assert torch.cuda.is_available(), "No GPU visible: set TORCH_CUDA_ARCH_LIST for the build target"'
    fi
    export MAX_JOBS="${MAX_JOBS:-8}"
    export CMAKE_BUILD_PARALLEL_LEVEL="${MAX_JOBS}"
    "${UV}" pip install --python "${PYTHON}" --torch-backend cu128 \
      -r "environments/${PROFILE}.txt" --no-build-isolation \
      "${ROOT}/third_party/pytorch3d" -e "${SOURCE}/envs/curobo"
    "${PYTHON}" scripts/setup/patch_robotwin_env.py
    "${PYTHON}" scripts/setup/prepare_assets.py robotwin "${SOURCE}"
    (cd "${SOURCE}" && "${PYTHON}" script/update_embodiment_config_path.py)
    TARGET="${SOURCE}/policy/fasterwam_policy"
    if [ -e "${TARGET}" ] || [ -L "${TARGET}" ]; then
      [ "$(readlink -f "${TARGET}")" = "${ROOT}/experiments/robotwin/fasterwam_policy" ] || {
        echo "Existing policy path differs: ${TARGET}. Preserved; resolve it before retrying." >&2; exit 1;
      }
    else
      ln -s "${ROOT}/experiments/robotwin/fasterwam_policy" "${TARGET}"
    fi
    ;;
esac
done

"${UV}" pip check --python "${PYTHON}"
if [ "${MODE}" = server ]; then
  "${PYTHON}" scripts/setup/check_environment.py server
else
  # Check each simulator in a fresh process, using the same installed environment.
  for BENCHMARK in "${BENCHMARKS[@]}"; do
    "${PYTHON}" scripts/setup/check_environment.py "${MODE}" "${BENCHMARK}"
  done
fi
"${PYTHON}" scripts/setup/write_activation.py "${MODE}" "${ENV_DIR}" "${ROOT}" \
  "${BENCHMARKS[@]}" "${ACTIVATION_OPTIONS[@]}"
echo "Installed ${PROFILE}. Activate it with:"
printf 'source %q\n' "${ENV_DIR}/activate.sh"
