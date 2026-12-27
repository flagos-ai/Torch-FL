# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# Official CPU torch core with the independent CoreX C-ABI runtime.
VENV_ROOT=/opt/torch-fl-iluvatar-venv
VENV_PYTHON="$VENV_ROOT/bin/python"
export PYTHONPATH=""
export PYTHONNOUSERSITE=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
if [[ ! -x "$VENV_PYTHON" ]]; then
  # The official runtime supplies vendor PyTorch in /flagos.
  if ! /flagos/bin/python -m venv "$VENV_ROOT"; then
    uv venv --clear --seed --python /flagos/bin/python "$VENV_ROOT"
  fi
  CPU_TORCH_VERSION="${TORCH_FL_CPU_TORCH_VERSION:-$CPU_TORCH_VERSION_DEFAULT}"
  CPU_TORCH_INDEX_URL="${TORCH_FL_CPU_TORCH_INDEX_URL:-$CPU_TORCH_INDEX_URL_DEFAULT}"
  pip_retry --upgrade pip setuptools wheel build ninja cmake==3.31.10
  install_cpu_torch
  pip_retry pytest 'numpy<2' pybind11 'packaging>=26.0' 'PyYAML==6.0.1' 'sqlalchemy==2.0.48'
fi
export VIRTUAL_ENV="$VENV_ROOT"
export PATH="/opt/torch-fl-iluvatar-venv/bin:/usr/local/corex/bin:$PATH"
export COREX_PATH=/usr/local/corex
# FlagTree derives its SDK root from the real path of ixsmi. The host
# driver mount contains ixsmi but only the image ships the compiler bitcode.
export TRITON_LIBCUDA_PATH="$COREX_PATH"
# Clear legacy image defaults in this shell and subsequent Actions steps.
# The independent runtime must never select a vendor torch facade.
export FLAGOS_VENDOR_TORCH_LIB=""
export FLAGOS_VENDOR_TORCH_VERSION=""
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
FLAGGEMS_INDEX_URL="${TORCH_FL_FLAGGEMS_INDEX_URL:-$FLAGTREE_INDEX_URL_DEFAULT}"
# The pinned runtime image supplies CoreX 4.5.0 independently of the
# host kernel driver's version. Record that SDK, not the host's driver 5.0.0.
export FLAGOS_SDK_VERSION=4.5.0

for directory in "$COREX_PATH/lib64" "$COREX_PATH/lib"; do
  if [[ -d "$directory" ]]; then
    export LIBRARY_PATH="$directory${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="$directory${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
done
export CPATH="$COREX_PATH/include${CPATH:+:$CPATH}"

if [[ -d /opt/host-corex ]]; then
  for library in libcuda.so.1 libixml.so; do
    if [[ -f "/opt/host-corex/lib64/$library" ]]; then
      ln -sfn "/opt/host-corex/lib64/$library" "$COREX_PATH/lib64/$library"
    fi
  done
  if [[ -x /opt/host-corex/bin/ixsmi && -f /opt/host-corex/bin/ixsmi ]]; then
    ln -sfn /opt/host-corex/bin/ixsmi "$COREX_PATH/bin/ixsmi"
  fi
fi

# The development base leaves an empty ixsmi placeholder. Triton matmul tuning
# needs the host driver tool, even when the basic CUDA/Triton add probe passes.
if [[ "$CI_STAGE" == integration ]]; then
  ixsmi_path="$(command -v ixsmi || true)"
  if [[ ! -s "$ixsmi_path" || ! -x "$ixsmi_path" ]]; then
    echo "::error::Mount the host CoreX bin/ixsmi read-only at /opt/host-corex/bin/ixsmi" >&2
    exit 1
  fi
fi

# set_env.sh replaces the baked constraints with the checkout's constraints,
# which protect CPU torch without pinning FlagTree/Gems to the old image.
# shellcheck source=.github/scripts/lib/iluvatar_packages.sh
source "$REPO_ROOT/.github/scripts/lib/iluvatar_packages.sh"
prepare_iluvatar_packages
FLAGCX_VERSION="${TORCH_FL_FLAGCX_VERSION:-$FLAGCX_VERSION_iluvatar}"
install_flagcx

# Use the checkout's verifier and pins, not the older copy baked into Harbor.
TORCH_FL_VERSION_PINS="$REPO_ROOT/.github/version-pins.env" \
  "$VENV_PYTHON" "$REPO_ROOT/.github/scripts/verify_iluvatar.py"

if [[ -n "${GITHUB_PATH:-}" ]]; then
  printf '%s\n' /opt/torch-fl-iluvatar-venv/bin /usr/local/corex/bin >> "$GITHUB_PATH"
fi
# The image startup hook treats unprefixed versions as reinstall requests
# against its legacy indexes. Only pass the checkout's pins to later steps.
export TORCH_FL_FLAGTREE_VERSION="$FLAGTREE_VERSION"
export TORCH_FL_FLAGGEMS_VERSION="$FLAGGEMS_VERSION"
export_ci_env FLAGCX_TORCH_BACKEND PATH VIRTUAL_ENV PYTHONPATH PYTHONNOUSERSITE COREX_PATH TRITON_LIBCUDA_PATH \
  FLAGOS_ACCELERATOR FLAGOS_BUILD_VENDOR FLAGOS_BUILD_FLAGGEMS \
  FLAGOS_BUILD_FLAGGEMS_CPP FLAGOS_BUILD_TILEOPS \
  FLAGOS_SKIP_CUDA_ASSETS FLAGOS_DISABLE_CUDA_ASSETS FLAGOS_BUILD_JOBS \
  TORCH_FL_FLAGTREE_VERSION TORCH_FL_FLAGGEMS_VERSION PIP_CONSTRAINT FLAGOS_SDK_VERSION FLAGOS_VENDOR_TORCH_VERSION \
  FLAGOS_VENDOR_TORCH_LIB TORCH_DEVICE_BACKEND_AUTOLOAD CPATH LIBRARY_PATH LD_LIBRARY_PATH

# Build against the active CPU torch headers, CMake config and C++ ABI.
build_flagos_inplace
