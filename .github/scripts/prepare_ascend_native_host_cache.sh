#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
cd "${GITHUB_WORKSPACE:?}"
source .github/version-pins.env

image="$(awk '$1 == "ci_image:" { print $2 }' .github/configs/ascend.yml)"
state="${RUNNER_TEMP:?}/ascend-native-host"
mkdir -p "$state/inputs" "$state/rootfs"
python3 .github/scripts/prepare_ascend_native_host_toolchain.py "$image" "$state/inputs" &
toolchain_pid=$!

python3 .github/scripts/prepare_cpu_torch.py download \
  --directory "$state/wheels" --version "$CPU_TORCH_VERSION_DEFAULT" \
  --index-url "$CPU_TORCH_INDEX_URL_DEFAULT" --sha256 "$CPU_TORCH_WHEEL_SHA256_ascend" \
  --python-version "$FLAGTREE_PYTHON_VERSION_ascend" --torch-wheel "$CPU_TORCH_WHEEL_ascend" \
  --release-wheel flagtree "$FLAGTREE_VERSION_ascend" "$FLAGTREE_INDEX_URL_DEFAULT" \
    "$FLAGTREE_WHEEL_ascend" "$FLAGTREE_WHEEL_SHA256_ascend" \
  --release-wheel flag-gems "$FLAGGEMS_VERSION_DEFAULT" "$FLAGTREE_INDEX_URL_DEFAULT" \
    "$FLAGGEMS_WHEEL_DEFAULT" "$FLAGGEMS_WHEEL_SHA256_DEFAULT" &
wheels_pid=$!

archive=ccache-4.14.3-linux-aarch64-musl-static.tar.gz
curl --fail --silent --show-error --location --retry 2 --connect-timeout 10 --max-time 120 \
  "https://github.com/ccache/ccache/releases/download/v4.14.3/$archive" \
  --output "$state/inputs/$archive"
printf '%s  %s\n' 4b0ecece7929cbaf548ff1ab9a24074b240132ab8176bc3865a27d88c457a0d8 \
  "$state/inputs/$archive" | sha256sum --check
wait "$toolchain_pid"

# Let Docker apply the image whiteouts. Only the two digest-verified CPU
# layers are needed, without the CANN payload.
(
  cd "$state/rootfs"
  for n in 1 2; do
    gzip -dc "../inputs/layer-$n.tar.gz" > "layer-$n.tar"
  done
  python3 - <<'PY'
import hashlib
import json
from pathlib import Path

layers = ["layer-1.tar", "layer-2.tar"]
ids = []
for layer in layers:
    with open(layer, "rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        ids.append("sha256:" + digest.hexdigest())
config = json.dumps({
    "architecture": "arm64", "os": "linux",
    "rootfs": {"type": "layers", "diff_ids": ids},
}).encode()
name = hashlib.sha256(config).hexdigest() + ".json"
Path(name).write_bytes(config)
Path("manifest.json").write_text(json.dumps([{
    "Config": name, "RepoTags": ["ascend-native-host:cpu"], "Layers": layers,
}]))
PY
  tar -cf - *.json layer-*.tar | docker load
)
wait "$wheels_pid"

docker run --pull=never --rm -i \
  --mount "type=bind,source=$GITHUB_WORKSPACE,target=/workspace,readonly" \
  --mount "type=bind,source=$state,target=/state" \
  --workdir /workspace --env GITHUB_WORKSPACE=/workspace --env RUNNER_TEMP=/state \
  --env GITHUB_REPOSITORY --env "TORCH_FL_CI_IMAGE=$image" \
  --env "PIP_INDEX_URL=$PIP_INDEX_URL_DEFAULT" --env "CCACHE_ARCHIVE=$archive" \
  ascend-native-host:cpu /bin/bash -s <<'BASH'
set -euo pipefail
source .github/version-pins.env
test "$(uname -m)" = aarch64
# The verified Ubuntu toolchain layer supplies GCC and CPython headers.
test "$(gcc -dumpmachine)" = aarch64-linux-gnu
test -x "$(gcc -print-prog-name=cc1)"
source .github/scripts/lib/ascend_venv.sh
create_ascend_venv /usr/bin/python3.11 /state/venv
export PATH="/state/venv/bin:$PATH"
python -c 'import sys; assert sys.version_info[:2] == (3, 11)'
python -m pip install --only-binary=:all: --no-cache-dir --no-deps --no-compile \
  /state/wheels/*.whl "setuptools==$ASCEND_NATIVE_HOST_SETUPTOOLS_VERSION" \
  "packaging==$ASCEND_NATIVE_HOST_PACKAGING_VERSION" "Cython==$NATIVE_HOST_CYTHON_VERSION" \
  pybind11 PyYAML==6.0.1 SQLAlchemy==2.0.48 greenlet==3.5.6 numpy==1.26.4

export FLAGOS_ACCELERATOR=ascend
controller=.github/scripts/ascend_native_host_ci_cache.py
if [[ -d /state/previous ]] && python "$controller" --verify /state/previous; then
  mv -T /state/previous /state/ready
else
  mkdir /state/ready
fi
cp "/state/inputs/$CCACHE_ARCHIVE" /state/ready/
time python "$controller" --prebuild-cpython /state/ready
python "$controller" --verify /state/ready
BASH
