#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Native SDK subset of the digest-pinned XRE image in configs/kunlunxin.yml.
# Never put the image's site-packages on Python or dynamic loader paths.
set -euo pipefail
cd "${1:?expected the image SDK directory}"
headers=(include/xdnn_pytorch include/xpu)
libraries=(libxdnn_pytorch.so libxpu_blas.so libxpu_dnn.so libxpu_flash_attention.so libxpujitc.so libomp.so)
expected=926a14352988efd406d25ec47a84c338a49d8f5eb26e78011ced696b4019cc21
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
cp -R "${headers[@]}" "$sdk/include/"
cp --reflink=auto "${libraries[@]}" "$sdk/lib/"
printf '%s\n' "$sdk"
