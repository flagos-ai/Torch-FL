# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# The runtime image's Bash startup script would repopulate its vendor
# Python paths in every later step. Initialize the SDK once here and keep
# later shells on the isolated CI environment.
export BASH_ENV=/dev/null

# Official CPU torch core with the independent CoreX C-ABI runtime.
# The runtime image supplies CoreX and Python 3.12 but not the previous CI
# development venv. Create the job-owned venv the verifier expects.
VENV_ROOT="${TORCH_FL_VENV_ROOT:-/opt/torch-fl-iluvatar-venv}"
if [[ ! -x "$VENV_ROOT/bin/python" ]]; then
  if ! python3.12 -m venv --clear "$VENV_ROOT"; then
    if ! command -v uv >/dev/null 2>&1; then
      echo "::error::Python 3.12 venv creation failed and no uv fallback is available" >&2
      exit 1
    fi
    uv venv --clear --seed --python python3.12 "$VENV_ROOT" || exit 1
  fi
fi

export VIRTUAL_ENV="$VENV_ROOT"
VENV_PYTHON="$VENV_ROOT/bin/python"
export PATH="$VENV_ROOT/bin:/usr/local/corex/bin:$PATH"
export PYTHONPATH=""
export PYTHONNOUSERSITE=1
export COREX_PATH=/usr/local/corex
# Clear legacy image defaults in this shell and subsequent Actions steps.
# The independent runtime must never select a vendor torch facade.
export FLAGOS_VENDOR_TORCH_LIB=""
export FLAGOS_VENDOR_TORCH_VERSION=""
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export FLAGOS_ACCELERATOR=iluvatar
export FLAGOS_BUILD_VENDOR=1
export FLAGOS_BUILD_FLAGGEMS=1
export FLAGOS_BUILD_FLAGGEMS_CPP=0
export FLAGOS_BUILD_TILEOPS=0
export FLAGOS_SKIP_CUDA_ASSETS=1
export FLAGOS_DISABLE_CUDA_ASSETS=1
export FLAGOS_BUILD_JOBS="${FLAGOS_BUILD_JOBS:-8}"
export FLAGTREE_VERSION="${TORCH_FL_FLAGTREE_VERSION:-$FLAGTREE_VERSION_iluvatar}"
FLAGTREE_INDEX_URL="${TORCH_FL_FLAGTREE_INDEX_URL:-$FLAGTREE_INDEX_URL_DEFAULT}"
export FLAGGEMS_VERSION="${TORCH_FL_FLAGGEMS_VERSION:-$FLAGGEMS_VERSION_DEFAULT}"
FLAGGEMS_INDEX_URL="${TORCH_FL_FLAGGEMS_INDEX_URL:-$FLAGOS_WHEEL_ROOT_DEFAULT/flagos-pypi-iluvatar/simple}"
# Record the container SDK in the wheel name and compatibility manifest.
export FLAGOS_SDK_VERSION=5.0.1
export FLAGOS_WHEEL_LOCAL="corex$FLAGOS_SDK_VERSION"

for directory in "$COREX_PATH/lib64" "$COREX_PATH/lib"; do
  if [[ -d "$directory" ]]; then
    export LIBRARY_PATH="$directory${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="$directory${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
done
export CPATH="$COREX_PATH/include${CPATH:+:$CPATH}"

# Triton matmul tuning queries clock information through the runtime's ixsmi.
if [[ "$CI_STAGE" == integration ]]; then
  ixsmi_path="$COREX_PATH/bin/ixsmi"
  if [[ ! -s "$ixsmi_path" || ! -x "$ixsmi_path" ]]; then
    echo "::error::CoreX runtime requires a nonempty executable at $ixsmi_path" >&2
    exit 1
  fi
fi

# Provision the isolated CPU front end into the job venv. The runtime image's
# vendor Torch stays outside it, as the verifier requires.
CPU_TORCH_VERSION="${TORCH_FL_CPU_TORCH_VERSION:-$CPU_TORCH_VERSION_DEFAULT}"
CPU_TORCH_INDEX_URL="${TORCH_FL_CPU_TORCH_INDEX_URL:-$CPU_TORCH_INDEX_URL_DEFAULT}"
if ! "$VENV_PYTHON" -c 'import torch' >/dev/null 2>&1; then
  "$VENV_PYTHON" -m pip install --upgrade pip
  install_cpu_torch
fi
# The checkout verifier requires this CMake version in the CI venv.
"$VENV_PYTHON" -m pip install --upgrade pip setuptools wheel 'cmake==3.31.10' ninja build patchelf pytest

# set_env.sh replaces the baked constraints with the checkout's constraints,
# which protect CPU torch without pinning FlagTree/Gems to the old image.
# shellcheck source=.github/scripts/lib/iluvatar_packages.sh
source "$REPO_ROOT/.github/scripts/lib/iluvatar_packages.sh"
# The platform FlagGems wheel is installed without dependencies.
pip_retry --index-url "${TORCH_FL_PIP_INDEX_URL:-$PIP_INDEX_URL_DEFAULT}" \
  'numpy<2' 'PyYAML==6.0.1' 'sqlalchemy==2.0.48'
prepare_iluvatar_packages

# Use the checkout's verifier and pins, not the older copy baked into Harbor.
TORCH_FL_VERSION_PINS="$REPO_ROOT/.github/version-pins.env" \
  "$VENV_PYTHON" "$REPO_ROOT/.github/scripts/verify_iluvatar.py"

if [[ -n "${GITHUB_PATH:-}" ]]; then
  printf '%s\n' /opt/torch-fl-iluvatar-venv/bin /usr/local/corex/bin >> "$GITHUB_PATH"
fi
export_ci_env BASH_ENV PATH VIRTUAL_ENV PYTHONPATH PYTHONNOUSERSITE COREX_PATH \
  FLAGOS_ACCELERATOR FLAGOS_BUILD_VENDOR FLAGOS_BUILD_FLAGGEMS \
  FLAGOS_BUILD_FLAGGEMS_CPP FLAGOS_BUILD_TILEOPS \
  FLAGOS_SKIP_CUDA_ASSETS FLAGOS_DISABLE_CUDA_ASSETS FLAGOS_BUILD_JOBS \
  FLAGTREE_VERSION FLAGGEMS_VERSION PIP_CONSTRAINT FLAGOS_SDK_VERSION FLAGOS_WHEEL_LOCAL FLAGOS_VENDOR_TORCH_VERSION \
  FLAGOS_VENDOR_TORCH_LIB TORCH_DEVICE_BACKEND_AUTOLOAD CPATH LIBRARY_PATH LD_LIBRARY_PATH

# Build against the active CPU torch headers, CMake config and C++ ABI.
# Keep optional CUDA occupancy headers out of the CoreX profiler build.
mkdir -p "$REPO_ROOT/build"
printf '\nCUDA_OCCUPANCY_INCLUDE_DIR:PATH=\n' >> "$REPO_ROOT/build/CMakeCache.txt"
build_flagos_inplace
