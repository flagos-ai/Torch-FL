#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# Build in an isolated source tree and verify the installed Native Host wheel.
set -euo pipefail
mode="${1:-}"
case "$mode" in
  ""|--metax-precision|--test-install|--check-installed|--build-default|--install-default) ;;
  *) echo "Unknown Native Host CI operation: $mode" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  echo "Expected at most one Native Host CI operation." >&2
  exit 2
fi

cd "${GITHUB_WORKSPACE:?}"
if [[ "$mode" == --metax-precision ]]; then
  if [[ "${FLAGOS_ACCELERATOR:?}" != metax ]]; then
    echo "--metax-precision requires FLAGOS_ACCELERATOR=metax" >&2
    exit 2
  fi
  : "${FLAGOS_VENDOR_TORCH_LIB:?MetaX precision requires the published vendor Torch libraries}"
  : "${FLAGOS_VENDOR_TORCH_VERSION:?Set the verified MetaX vendor Torch version}"
  evidence="$(mktemp -d "${RUNNER_TEMP:?}/torch-fl-metax-precision-evidence.XXXXXX")"
else
  evidence="${RUNNER_TEMP:?}/torch-fl-native-host-evidence"
  mkdir -p "$evidence"
fi
if [[ -n "${GITHUB_ENV:-}" ]]; then
  printf 'TORCH_FL_NATIVE_HOST_EVIDENCE=%s\n' "$evidence" >> "$GITHUB_ENV"
fi
echo "Native host evidence: $evidence"
preflight="$GITHUB_WORKSPACE/scripts/tools/torch-fl-preflight"
record_wheel="$GITHUB_WORKSPACE/.github/scripts/record_native_host_wheel.py"

install_for_tests() {
  local install="$RUNNER_TEMP/torch-fl-native-host-install"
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
trap 'rm -rf -- "$build_source"' EXIT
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
  # Default CI stages link inputs without the optional precision cohort's
  # published package/headers. This lane tests the SDK-only native artifact.
  if [[ "$mode" != --metax-precision ]]; then
    unset FLAGOS_VENDOR_TORCH_LIB FLAGOS_VENDOR_TORCH_VERSION
  fi
elif [[ "$FLAGOS_ACCELERATOR" == hygon || "$FLAGOS_ACCELERATOR" == dcu ]]; then
  export FLAGOS_BUILD_VENDOR=1
  : "${FLAGOS_VENDOR_TORCH_LIB:?HCU native precision requires the published DTK torch libraries}"
elif [[ "$mode" == --build-default &&
        ( "$FLAGOS_ACCELERATOR" == thead || "$FLAGOS_ACCELERATOR" == ppu ) ]]; then
  # Provider source discovery also runs on builders without attached PPUs.
  export GEMS_VENDOR=thead
fi
unset FLAGOS_FORCE_BACKEND FLAGOS_BACKEND_CONFIG FLAGOS_METAX_CUDART_SHIM

source "$GITHUB_WORKSPACE/.github/scripts/lib/set_env_common.sh"
source "$GITHUB_WORKSPACE/.github/version-pins.env"
prepare_ci_cmake_cache "$build_source/build"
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

if [[ "$mode" == --metax-precision ]]; then
  # Copy the tests into a wheel-only test root so pytest cannot import the
  # source package. Exercise the same native suites as CI and the vendor cohort.
  unset FLAGOS_VENDOR_TORCH_LIB FLAGOS_VENDOR_TORCH_VERSION
  test_root="$(mktemp -d "$RUNNER_TEMP/torch-fl-metax-precision-tests.XXXXXX")"
  cp -a tests pyproject.toml "$test_root/"
  cd "$test_root"
  torch-fl-preflight --installed --platform metax --check-build-env \
    --check-native-host-backend | tee "$evidence/installed-preflight.log"
  python -c 'from torch_fl import _build_config; assert _build_config.NATIVE_VENDOR'
  python -m pytest tests/integration/ops/test_native_metax_hosts.py \
    tests/integration/ops/test_native_metax_qwen_routes.py \
    tests/manual/test_native_metax_vendor_precision.py -v --tb=short \
    --junitxml="$evidence/conformance.xml" | tee "$evidence/conformance.log"
fi
