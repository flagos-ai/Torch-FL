#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Native SDK subset of the digest-pinned XRE image in configs/kunlunxin.yml.
# Never put the image's site-packages on Python or dynamic loader paths.
set -euo pipefail
cd "${1:?expected the image SDK directory}"
headers=(include/xdnn_pytorch include/xpu xhpc/xblas/include xhpc/xfa/include xhpc/xdnn/include)
libraries=(libxdnn_pytorch.so libxpu_blas.so libxpu_dnn.so libxpu_flash_attention.so libxpujitc.so libomp.so libxpuapi.so)
# XPU JIT looks for its compiler and device builtins beside libxpujitc.so.
libraries+=(clang ld.lld lld libLLVM-15.so libclang-cpp.so.15 cluster_builtins_p800.enc sdnn_builtins_p800.enc xbfloat16_wrapper.enc xccl_builtins_p800.enc)
expected=93f8ae73ca60d66e2e16a548458256fc5ad2a5f3c88d5b458608bb724a8ed5ed
if [[ -n "$(find "${headers[@]}" "${libraries[@]}" ! -type f ! -type d -print -quit)" ]]; then
  echo "::error::Unexpected file type in XDNN SDK" >&2
  exit 1
fi
actual="$(
  find "${headers[@]}" "${libraries[@]}" -type f -print0 |
    LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum
)"
if [[ "${actual%% *}" != "$expected" ]]; then
  echo "::error::XDNN SDK checksum mismatch. Verify the pinned image and native dependency list." >&2
  exit 1
fi
sdk="$(mktemp -d "${RUNNER_TEMP:-/tmp}/torch-fl-xdnn.XXXXXXXX")"
mkdir "$sdk/include" "$sdk/lib"
cp -R --parents "${headers[@]}" "$sdk/"
cp --reflink=auto "${libraries[@]}" "$sdk/lib/"
printf '%s\n' "$sdk"
