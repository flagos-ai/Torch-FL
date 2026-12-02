#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# Keep the ordinary wheel and its generated vendor libraries separate from the
# native build, then test the installed opt-in wheel.
set -euo pipefail
case "${1:-}" in
  ""|--metax-precision|--test-install|--check-installed) ;;
  *) echo "Usage: $0 [--metax-precision|--test-install|--check-installed]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  echo "Usage: $0 [--metax-precision|--test-install|--check-installed]" >&2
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

prepare_ascend_ccache() {
  local root="$1" binary version="4.14.3" release archive checksum downloaded
  local config="$build_source/.ccache.conf"
  binary="$(command -v ccache || true)"
  if [[ -z "$binary" || "$(ccache --version | head -1)" != "ccache version $version" ]]; then
    [[ "$(uname -m)" == "aarch64" ]] || return 0
    release="ccache-$version-linux-aarch64-musl-static"
    archive="$root/$release.tar.gz"
    checksum="4b0ecece7929cbaf548ff1ab9a24074b240132ab8176bc3865a27d88c457a0d8"
    if ! printf '%s  %s\n' "$checksum" "$archive" | sha256sum --check --status; then
      downloaded="$build_source/$release.tar.gz"
      if ! curl --fail --silent --show-error --location --connect-timeout 5 --max-time 20 \
           "https://github.com/ccache/ccache/releases/download/v$version/$release.tar.gz" -o "$downloaded" ||
         ! printf '%s  %s\n' "$checksum" "$downloaded" | sha256sum --check --status ||
         ! mv -- "$downloaded" "$archive"; then
        echo "::warning::Could not prepare the pinned Ascend ccache binary"
        return 0
      fi
    fi
    binary="$build_source/.ccache"
    if ! tar -xOzf "$archive" "$release/ccache" > "$binary" || ! chmod +x "$binary"; then
      echo "::warning::Could not extract the pinned Ascend ccache binary"
      return 0
    fi
  fi

  if "$binary" --version >/dev/null 2>&1 &&
     mkdir -p "$root/objects" && [[ -w "$root/objects" ]] && : > "$config"; then
    export _TORCH_FL_NATIVE_HOST_CCACHE="$binary"
    export CCACHE_DIR="$root/objects" CCACHE_BASEDIR="$build_source"
    export CCACHE_COMPILERCHECK=content CCACHE_MAXSIZE=4G
    export CCACHE_CONFIGPATH="$config"
    export CCACHE_STATSLOG="$build_source/.ccache-stats"
    echo "Ascend Native Host compiler cache: $CCACHE_DIR"
  fi
}

prepare_ascend_native_host_cache() {
  if [[ -n "${CYTHON_CACHE_DIR:-}" || -z "${GITHUB_REPOSITORY:-}" || -z "${GITHUB_REF:-}" ]] ||
     ! command -v flock >/dev/null || ! command -v sha256sum >/dev/null; then
    return 0
  fi
  local root scope previous_scope
  root="$(dirname "${RUNNER_WORKSPACE:-${GITHUB_WORKSPACE}/..}")/.torch-fl-native-host-cache/ascend"
  if ! scope=$(
    {
      printf '%s\n' "$GITHUB_REPOSITORY" "$GITHUB_REF" "${GITHUB_EVENT_NAME:-}" "${TORCH_FL_CI_IMAGE:-}"
      git -c safe.directory="$GITHUB_WORKSPACE" -C "$GITHUB_WORKSPACE" rev-parse 'HEAD^{tree}'
      python -c 'import platform, sysconfig; print(platform.machine(), sysconfig.get_config_var("SOABI"))'
      cat "$GITHUB_WORKSPACE/.github/version-pins.env"
    } | sha256sum | cut -d' ' -f1
  ); then
    echo "::warning::Could not compute the Ascend Native Host cache scope"
    return 0
  fi
  # Cython uses a fixed temporary name for each cache entry. Keep one cache
  # per runner and prevent concurrent writers or reuse across source revisions.
  if ! mkdir -p "$root" || ! exec {native_host_cache_fd}>"$root/lock" ||
     ! flock -n "$native_host_cache_fd"; then
    echo "::warning::Could not acquire the runner-local Ascend Native Host cache"
    return 0
  fi
  previous_scope="$(cat "$root/scope" 2>/dev/null || true)"
  if [[ "$previous_scope" != "$scope" ]]; then
    if ! rm -rf -- "$root/cython" "$root/objects" || ! printf '%s\n' "$scope" > "$root/scope"; then
      echo "::warning::Could not rotate the Ascend Native Host cache"
      return 0
    fi
  fi
  if mkdir -p "$root/cython" && [[ -w "$root/cython" ]]; then
    export CYTHON_CACHE_DIR="$root/cython"
    echo "Ascend Native Host Cython cache: $CYTHON_CACHE_DIR"
  fi
  prepare_ascend_ccache "$root"
}

cython_args=()
if [[ "${1:-}" == --test-install && (
      ( "${FLAGCICD_HYGON_OVERLAP_NATIVE_HOST:-0}" == 1 &&
        ( "$FLAGOS_ACCELERATOR" == hygon || "$FLAGOS_ACCELERATOR" == dcu ) ) ||
      ( "${FLAGCICD_ASCEND_PARALLEL_TESTS:-0}" == 1 && "$FLAGOS_ACCELERATOR" == ascend )
    ) ]]; then
  # Ordinary test interpreters use the active venv during the build.
  cython_args=(--target "$build_source/.build-deps")
  export PYTHONPATH="$build_source/.build-deps${PYTHONPATH:+:$PYTHONPATH}"
  export XDG_CACHE_HOME="$build_source/.cache"
  export FLAGGEMS_CACHE_DIR="$XDG_CACHE_HOME/flaggems" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
  export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
  if [[ "$FLAGOS_ACCELERATOR" == ascend ]]; then
    export ASCEND_WORK_PATH="$build_source/.ascend-work"
    mkdir -p "$ASCEND_WORK_PATH"
    prepare_ascend_native_host_cache
  fi
  # Leave CPU capacity for the concurrent test interpreters.
  export FLAGOS_BUILD_JOBS="${FLAGOS_BUILD_JOBS:-${MAX_JOBS:-${CMAKE_BUILD_PARALLEL_LEVEL:-8}}}"
fi
PIP_RETRY_PYTHON="$(command -v python)" pip_retry "${cython_args[@]}" 'Cython==3.2.4'
python setup.py bdist_wheel --dist-dir "$evidence" 2>&1 | tee "$evidence/build.log"
if [[ -n "${_TORCH_FL_NATIVE_HOST_CCACHE:-}" && -s "${CCACHE_STATSLOG:-}" ]]; then
  "$_TORCH_FL_NATIVE_HOST_CCACHE" --print-log-stats | tee "$evidence/ccache-stats.txt" ||
    echo "::warning::Could not read Native Host compiler cache statistics"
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
