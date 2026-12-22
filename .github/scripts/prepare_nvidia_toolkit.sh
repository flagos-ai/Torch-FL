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

toolkit_ready() {
  local header
  [[ -x "$CUDA_HOME/bin/nvcc" ]] || return 1
  command -v g++ >/dev/null || return 1
  for header in cuda_runtime.h cub/version.cuh cublas_v2.h curand_kernel.h cusolverDn.h cusparse.h; do
    [[ -f "$CUDA_HOME/include/$header" ]] || return 1
  done
}

if ! toolkit_ready; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get -o Acquire::Retries=2 update -qq
  apt-get -o Acquire::Retries=2 install -y --no-install-recommends \
    g++ cuda-nvcc-13-3 cuda-cudart-dev-13-3 cuda-cccl-13-3 cuda-cupti-dev-13-3 \
    libcublas-dev-13-3 libcurand-dev-13-3 libcusolver-dev-13-3 libcusparse-dev-13-3
fi

if ! toolkit_ready || ! "$CUDA_HOME/bin/nvcc" --version | grep -E 'release 13\.3,'; then
  echo "::error::Missing or incompatible CUDA 13.3 development toolkit at $CUDA_HOME" >&2
  exit 1
fi
