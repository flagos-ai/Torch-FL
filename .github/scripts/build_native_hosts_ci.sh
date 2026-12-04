#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# Build the Native Host wheel in an isolated source tree.
set -euo pipefail
case "${1:-}" in
  ""|--metax-precision|--test-install|--check-installed|--build-default) ;;
  *) echo "Usage: $0 [--metax-precision|--test-install|--check-installed|--build-default]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  echo "Usage: $0 [--metax-precision|--test-install|--check-installed|--build-default]" >&2
  exit 2
fi

cd "${GITHUB_WORKSPACE:?}"
if [[ "${1:-}" == --metax-precision ]]; then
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
echo "Native host evidence: $evidence"
preflight="$GITHUB_WORKSPACE/scripts/tools/torch-fl-preflight"
record_wheel="$GITHUB_WORKSPACE/.github/scripts/record_native_host_wheel.py"

if [[ "${1:-}" == --test-install && "${FLAGCICD_NATIVE_HOST_DEFAULT:-0}" == 1 ]]; then
  python "$record_wheel" --verify-installed --evidence "$evidence"
  exit 0
fi

if [[ "${1:-}" == --check-installed ]]; then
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
if [[ "${1:-}" == --build-default ]]; then
  export FLAGOS_BUILD_NATIVE_HOST_STRICT_ROUTES=0
fi
export FLAGOS_BUILD_FLAGGEMS=1 FLAGOS_BUILD_FLAGGEMS_CPP=0 FLAGOS_BUILD_TILEOPS=0
if [[ "$FLAGOS_ACCELERATOR" == metax ]]; then
  export FLAGOS_BUILD_VENDOR=1
  # Default CI stages link inputs without the optional precision cohort's
  # published package/headers. This lane tests the SDK-only native artifact.
  if [[ "${1:-}" != --metax-precision ]]; then
    unset FLAGOS_VENDOR_TORCH_LIB FLAGOS_VENDOR_TORCH_VERSION
  fi
elif [[ "$FLAGOS_ACCELERATOR" == hygon || "$FLAGOS_ACCELERATOR" == dcu ]]; then
  export FLAGOS_BUILD_VENDOR=1
  : "${FLAGOS_VENDOR_TORCH_LIB:?HCU native precision requires the published DTK torch libraries}"
fi
unset FLAGOS_FORCE_BACKEND FLAGOS_BACKEND_CONFIG FLAGOS_METAX_CUDART_SHIM

source "$GITHUB_WORKSPACE/.github/scripts/lib/set_env_common.sh"
cython_args=()
if [[ "${FLAGCICD_HYGON_OVERLAP_NATIVE_HOST:-0}" == 1 && "${1:-}" == --test-install &&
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
PIP_RETRY_PYTHON="$(command -v python)" pip_retry "${cython_args[@]}" 'Cython==3.2.4'
wheel_dir="$evidence"
if [[ "${1:-}" == --build-default ]]; then
  wheel_dir="$GITHUB_WORKSPACE/dist"
fi
if [[ "${1:-}" == --build-default && "$FLAGOS_ACCELERATOR" == metax ]]; then
  cache_args=()
  if [[ -n "${TORCH_FL_NATIVE_HOST_CACHE_DIR:-}" ]]; then
    cache_args+=("$TORCH_FL_NATIVE_HOST_CACHE_DIR")
  fi
  if [[ -n "${TORCH_FL_NATIVE_HOST_CACHE_PUBLISH_DIR:-}" ]]; then
    cache_args+=(--publish "$TORCH_FL_NATIVE_HOST_CACHE_PUBLISH_DIR")
    if [[ -n "${TORCH_FL_NATIVE_HOST_CCACHE_ARCHIVE:-}" ]]; then
      cache_args+=(--ccache-archive "$TORCH_FL_NATIVE_HOST_CCACHE_ARCHIVE")
    fi
  fi
  python .github/scripts/native_host_ci_cache.py build-wheel "${cache_args[@]}" \
    --platform metax --dist "$wheel_dir" --evidence "$evidence" 2>&1 | tee "$evidence/build.log"
else
  python setup.py bdist_wheel --dist-dir "$wheel_dir" 2>&1 | tee "$evidence/build.log"
fi
if [[ "${1:-}" == --build-default ]]; then
  exit 0
fi
python "$preflight" --wheel "$evidence"/*.whl \
  --platform "$FLAGOS_ACCELERATOR" --check-build-env --check-native-host-backend \
  | tee "$evidence/preflight.log"
if [[ "${1:-}" == --test-install ]]; then
  # The common suite keeps its ordinary wheel. Native tests select this
  # verified package in a separate interpreter.
  install="$RUNNER_TEMP/torch-fl-native-host-install"
  python -m pip install --no-deps --upgrade --target "$install" "$evidence"/*.whl
  export PYTHONPATH="$install${PYTHONPATH:+:$PYTHONPATH}"
else
  python -m pip install --force-reinstall --no-deps "$evidence"/*.whl
fi

if [[ "${1:-}" == --test-install ]]; then
  python "$preflight" --installed --platform "$FLAGOS_ACCELERATOR" \
    --check-build-env --check-native-host-backend | tee "$evidence/installed-preflight.log"
fi
python "$record_wheel" --wheel "$evidence"/*.whl --evidence "$evidence"

if [[ "${1:-}" == --metax-precision ]]; then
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
