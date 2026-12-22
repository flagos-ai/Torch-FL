#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# The FlagOS runtime image can expose the driver without the CUDA compiler.
# Only provision development packages inside this lane's disposable container.
set -euo pipefail
if [[ "${GITHUB_ACTIONS:-}" != true ||
      "${TORCH_FL_CI_IMAGE:-}" != harbor.baai.ac.cn/flagos-runtime/flagos-runtime-nvidia-cuda13.3:* ||
      "${CUDA_VERSION:-}" != 13.3.* ]]; then
  echo "::error::Expected the FlagOS CUDA 13.3 CI image" >&2
  exit 1
fi

probe="$(mktemp -d)"
trap 'rm -rf "$probe"' EXIT
cat > "$probe/check.cu" <<'CUDA'
#include <cuda_runtime.h>
#include <cub/version.cuh>
#include <cublas_v2.h>
#include <curand_kernel.h>
#include <cusolverDn.h>
#include <cusparse.h>
__global__ void check_toolkit() {}
CUDA

toolkit_ready() {
  [[ -x "$CUDA_HOME/bin/nvcc" ]] || return 1
  "$CUDA_HOME/bin/nvcc" -std=c++17 -arch=sm_80 -c "$probe/check.cu" -o "$probe/check.o"
}

if ! toolkit_ready; then
  export DEBIAN_FRONTEND=noninteractive
  # The runtime image holds cuBLAS. Newer development packages in the same
  # CUDA minor line can require a different runtime revision.
  math_deps=()
  for library in libcublas libcurand libcusolver libcusparse; do
    package="${library}-dev-13-3"
    if version="$(dpkg-query -W -f='${Version}' "${library}-13-3" 2>/dev/null)" && [[ -n "$version" ]]; then
      package+="=$version"
    fi
    math_deps+=("$package")
  done
  apt-get -o Acquire::Retries=2 update -qq
  apt-get -o Acquire::Retries=2 install -y --no-install-recommends \
    g++ cuda-nvcc-13-3 cuda-cudart-dev-13-3 cuda-cccl-13-3 cuda-cupti-dev-13-3 \
    "${math_deps[@]}"
  toolkit_ready
fi

if ! "$CUDA_HOME/bin/nvcc" --version | grep -E 'release 13\.3,'; then
  echo "::error::Missing or incompatible CUDA 13.3 development toolkit at $CUDA_HOME" >&2
  exit 1
fi
