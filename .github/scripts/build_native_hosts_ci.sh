#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# Build in an isolated source tree and verify the installed Native Host wheel.
set -euo pipefail
mode="${1:-}"
case "$mode" in
  ""|--test-install|--check-installed|--build-default|--install-default) ;;
  *) echo "Unknown Native Host CI operation: $mode" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  echo "Expected at most one Native Host CI operation." >&2
  exit 2
fi

cd "${GITHUB_WORKSPACE:?}"
unset FLAGOS_VENDOR_TORCH_LIB FLAGOS_VENDOR_TORCH_VERSION
if [[ -n "${TORCH_FL_CPU_PYTHON:-}" ]]; then
  export PATH="$(dirname "$TORCH_FL_CPU_PYTHON"):$PATH"
  export VIRTUAL_ENV="$(dirname "$(dirname "$TORCH_FL_CPU_PYTHON")")"
fi
evidence="${RUNNER_TEMP:?}/torch-fl-native-host-evidence"
install="$RUNNER_TEMP/torch-fl-native-host-install"
# Self-hosted runners can retain an earlier release. Preflight and pip consume
# every wheel in this directory, so reset both job outputs only before building.
if [[ "$mode" == --build-default ]]; then
  [[ -d "$RUNNER_TEMP" && ! "$RUNNER_TEMP" -ef / ]] || {
    echo "Expected a dedicated runner temporary directory" >&2
    exit 1
  }
  rm -rf -- "$evidence" "$install"
fi
mkdir -p "$evidence"
echo "Native host evidence: $evidence"
preflight="$GITHUB_WORKSPACE/scripts/tools/torch-fl-preflight"
record_wheel="$GITHUB_WORKSPACE/.github/scripts/record_native_host_wheel.py"

install_for_tests() {
  python -m pip install --no-deps --upgrade --target "$install" "$evidence"/*.whl
  export PYTHONPATH="$install${PYTHONPATH:+:$PYTHONPATH}"
  python "$preflight" --installed --platform "$FLAGOS_ACCELERATOR" \
    --check-build-env --check-native-host-backend | tee "$evidence/installed-preflight.log"
  python "$record_wheel" --wheel "$evidence"/*.whl --evidence "$evidence"
}

if [[ "$mode" == --install-default ]]; then
  install_for_tests
  printf 'PYTHONPATH=%s\n' "$PYTHONPATH" >> "${GITHUB_ENV:?}"
  exit 0
fi

if [[ "$mode" == --test-install && "${FLAGCICD_NATIVE_HOST_DEFAULT:-0}" == 1 ]]; then
  python "$record_wheel" --verify-installed --evidence "$evidence"
  exit 0
fi

if [[ "$mode" == --check-installed ]]; then
  # The Metal runtime is shipped in the ordinary wheel installed by this job.
  python "$preflight" --wheel dist/*.whl --platform "$FLAGOS_ACCELERATOR" \
    --check-build-env | tee "$evidence/preflight.log"
  python "$preflight" --installed --platform "$FLAGOS_ACCELERATOR" \
    --check-build-env | tee "$evidence/installed-preflight.log"
  python "$record_wheel" --wheel dist/*.whl --evidence "$evidence"
  exit 0
fi

build_source="$(mktemp -d "$RUNNER_TEMP/torch-fl-native-host-source.XXXXXX")"
# The container user can differ from the checkout owner; trust only this read.
git -c safe.directory="$GITHUB_WORKSPACE" archive HEAD | tar -x -C "$build_source"
cd "$build_source"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export FLAGOS_BUILD_NATIVE_HOST=1
if [[ "$mode" == --build-default ]]; then
  export FLAGOS_BUILD_NATIVE_HOST_STRICT_ROUTES=0
fi
export FLAGOS_BUILD_FLAGGEMS=1 FLAGOS_BUILD_FLAGGEMS_CPP=0 FLAGOS_BUILD_TILEOPS=0
if [[ "$FLAGOS_ACCELERATOR" == metax ]]; then
  export FLAGOS_BUILD_VENDOR=1
elif [[ "$FLAGOS_ACCELERATOR" == hygon || "$FLAGOS_ACCELERATOR" == dcu ]]; then
  export FLAGOS_BUILD_VENDOR=1
elif [[ "$mode" == --build-default &&
        ( "$FLAGOS_ACCELERATOR" == thead || "$FLAGOS_ACCELERATOR" == ppu ) ]]; then
  # Provider source discovery also runs on builders without attached PPUs.
  export GEMS_VENDOR=thead
fi
unset FLAGOS_FORCE_BACKEND FLAGOS_BACKEND_CONFIG FLAGOS_METAX_CUDART_SHIM

source "$GITHUB_WORKSPACE/.github/scripts/lib/set_env_common.sh"
source "$GITHUB_WORKSPACE/.github/version-pins.env"
cython_args=()
if [[ "${FLAGCICD_HYGON_OVERLAP_NATIVE_HOST:-0}" == 1 && "$mode" == --test-install &&
      ( "$FLAGOS_ACCELERATOR" == hygon || "$FLAGOS_ACCELERATOR" == dcu ) ]]; then
  # Ordinary test interpreters still use the shared venv and compiler caches.
  cython_args=(--target "$build_source/.build-deps")
  export PYTHONPATH="$build_source/.build-deps${PYTHONPATH:+:$PYTHONPATH}"
  export XDG_CACHE_HOME="$build_source/.cache"
  export FLAGGEMS_CACHE_DIR="$XDG_CACHE_HOME/flaggems" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
  export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
  # Leave CPU capacity for the four concurrent per-file test interpreters.
  export FLAGOS_BUILD_JOBS="${FLAGOS_BUILD_JOBS:-${MAX_JOBS:-${CMAKE_BUILD_PARALLEL_LEVEL:-8}}}"
fi
PIP_RETRY_PYTHON="$(command -v python)" pip_retry "${cython_args[@]}" "Cython==$NATIVE_HOST_CYTHON_VERSION"
if [[ "$mode" == --build-default &&
      ( "$FLAGOS_ACCELERATOR" == thead || "$FLAGOS_ACCELERATOR" == ppu ) ]]; then
  cache_args=()
  if [[ -n "${TORCH_FL_NATIVE_HOST_CACHE_DIR:-}" ]]; then
    cache_args+=("$TORCH_FL_NATIVE_HOST_CACHE_DIR")
  fi
  python .github/scripts/native_host_ci_cache.py build-wheel "${cache_args[@]}" \
    --dist "$evidence" --evidence "$evidence" 2>&1 | tee "$evidence/build.log"
elif [[ ( "$mode" == --test-install || "$mode" == --build-default ) && "${TORCH_FL_CI_NATIVE_HOST_CACHE:-0}" == 1 &&
      ( "$FLAGOS_ACCELERATOR" == hygon || "$FLAGOS_ACCELERATOR" == dcu ) ]]; then
  python "$GITHUB_WORKSPACE/.github/scripts/hygon_native_host_cache.py" "$evidence" \
    2>&1 | tee "$evidence/build.log"
elif [[ "$mode" == --build-default && "$FLAGOS_ACCELERATOR" == ascend &&
        -n "${TORCH_FL_ASCEND_NATIVE_HOST_CACHE_DIR:-${TORCH_FL_CI_NATIVE_HOST_CACHE_DIR:-}}" ]]; then
  export TORCH_FL_CI_NATIVE_HOST_CACHE_DIR="${TORCH_FL_ASCEND_NATIVE_HOST_CACHE_DIR:-${TORCH_FL_CI_NATIVE_HOST_CACHE_DIR:-}}"
  export TORCH_FL_CI_NATIVE_HOST_CACHE_SOURCE="${TORCH_FL_ASCEND_NATIVE_HOST_CACHE_SOURCE:-${TORCH_FL_CI_NATIVE_HOST_CACHE_SOURCE:-cold}}"
  python "$GITHUB_WORKSPACE/.github/scripts/ascend_native_host_ci_cache.py" "$evidence" --wheel-dir "$evidence" \
    2>&1 | tee "$evidence/build.log"
elif [[ "$mode" == --build-default && "${TORCH_FL_CI_NATIVE_HOST_CACHE:-0}" == 1 &&
        ( "$FLAGOS_ACCELERATOR" == nvidia || "$FLAGOS_ACCELERATOR" == cuda ) ]]; then
  python "$GITHUB_WORKSPACE/.github/scripts/nvidia_native_host_ci_cache.py" "$evidence" \
    2>&1 | tee "$evidence/build.log"
else
  python setup.py bdist_wheel --dist-dir "$evidence" 2>&1 | tee "$evidence/build.log"
fi
if [[ "$mode" == --build-default ]]; then
  exit 0
fi
python "$preflight" --wheel "$evidence"/*.whl \
  --platform "$FLAGOS_ACCELERATOR" --check-build-env --check-native-host-backend \
  | tee "$evidence/preflight.log"
if [[ "$mode" == --test-install ]]; then
  install_for_tests
  exit 0
fi
python -m pip install --force-reinstall --no-deps "$evidence"/*.whl
python "$record_wheel" --wheel "$evidence"/*.whl --evidence "$evidence"
