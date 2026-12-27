#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
cd "${GITHUB_WORKSPACE:?}"
source .github/version-pins.env

ci_image="$(awk '$1 == "ci_image:" { print $2 }' .github/configs/thead.yml)"
if [[ "$ci_image" != harbor.baai.ac.cn/flagos-runtime/flagos-runtime-thead-ppu2.1.0:2.3.0rc1@sha256:408120289f8b101c79afd38a2d854c3d1a7debc9bb602321cf847461c2d3f73a ||
      "$CPU_TORCH_VERSION_DEFAULT" != 2.10.0 ||
      "$FLAGGEMS_VERSION_DEFAULT" != 5.5.0rc1.post20261218 ||
      "$FLAGTREE_VERSION_thead" != 0.8.0rc1.post20261217+ppu3.6 ]]; then
  echo '::warning::No Ubuntu compiler pin matches the current T-Head CI cohort.'
  exit 1
fi

state="${RUNNER_TEMP:?}/thead-native-host"
inputs="$state/inputs"
mkdir -p "$inputs"

download() {
  local url="$1" file="$inputs/$2" checksum="$3"
  curl --fail --silent --show-error --location --retry 2 --retry-all-errors \
    --connect-timeout 10 --max-time 300 --retry-max-time 360 --output "$file" "$url"
  printf '%s  %s\n' "$checksum" "$file" | sha256sum --check
}

python_archive=Python-3.12.3.tar.xz
torch="torch-$CPU_TORCH_VERSION_DEFAULT+cpu-cp312-cp312-manylinux_2_28_x86_64.whl"
gems="flag_gems-$FLAGGEMS_VERSION_DEFAULT-py3-none-any.whl"
tree="flagtree-$FLAGTREE_VERSION_thead-cp312-cp312-linux_x86_64.whl"
ccache=ccache-4.14.3-linux-x86_64-musl-static.tar.gz

download "https://www.python.org/ftp/python/3.12.3/$python_archive" "$python_archive" \
  56bfef1fdfc1221ce6720e43a661e3eb41785dd914ce99698d8c7896af4bdaa1 &
archive_pid=$!
download "https://download-r2.pytorch.org/whl/cpu/$torch" "$torch" \
  ee40b8a4b4b2cf0670c6fd4f35a7ef23871af956fecb238fbf5da15a72650b1d &
torch_pid=$!
download "${FLAGTREE_INDEX_URL_DEFAULT%/simple}/packages/flag-gems/$FLAGGEMS_VERSION_DEFAULT/$gems" "$gems" \
  7d3385bf613a9d2e1ea720d5dbf33dd9acae8da8310af60afcda6bf436bb0954 &
gems_pid=$!
download "${FLAGTREE_INDEX_URL_DEFAULT%/simple}/packages/flagtree/$FLAGTREE_VERSION_thead/$tree" "$tree" \
  ac6e822ca1ce02206a4db1cbc907027a8ff1f7718df1eaa4c58f27362d8e7938 &
tree_pid=$!
download "https://github.com/ccache/ccache/releases/download/v4.14.3/$ccache" "$ccache" \
  e4583fd653b794a480b9915358679a75cdd7a7010dd865eaf4cbdc61e665a3f0 &
ccache_pid=$!

# Keep the package indexes, exact GCC package versions, and executable digests
# in sync. The live noble-security pocket can replace GCC between workflow runs.
gcc_snapshot=20261214T071500Z
gcc_package_version='13.3.0-6ubuntu2~24.04.2'
sudo apt-get --snapshot "$gcc_snapshot" update -qq
sudo apt-get --snapshot "$gcc_snapshot" install -y --no-install-recommends \
  "gcc-13=$gcc_package_version" "g++-13=$gcc_package_version" make pkg-config python3.12-venv \
  libbluetooth-dev libbz2-dev libexpat1-dev libffi-dev libgdbm-dev \
  libgdbm-compat-dev liblzma-dev libncurses-dev libreadline-dev libsqlite3-dev \
  libssl-dev uuid-dev zlib1g-dev

mkdir "$state/compiler"
ln -s /usr/bin/gcc-13 "$state/compiler/gcc"
ln -s /usr/bin/g++-13 "$state/compiler/g++"
export PATH="$state/compiler:/usr/bin:$PATH"
printf '%s  %s\n' \
  d32b775cee11c3940d0ae8ca0cac87a0ff7d0506792b036100172134e8c0337c "$(command -v gcc)" \
  ad9c7cecc1abde5f9da20189dad25b53bf0ff1c6abd7cfed5545455bbd7b1fc7 "$(command -v g++)" \
  c87315fd12a233defa1fbab18ccec8eb47b621e392e16ecb4dd87d323459df50 "$(gcc -print-prog-name=cc1)" \
  c532b1934378fc6526caa247656a2fe3d699a2a8c3c4fab7e3531a0a8d0c41a6 "$(g++ -print-prog-name=cc1plus)" \
  | sha256sum --check
python3.12 -c 'import sys; assert sys.version_info[:3] == (3, 12, 3)'

wait "$archive_pid"
mkdir "$state/cpython-source" "$state/cpython-build"
tar -xf "$inputs/$python_archive" --strip-components=1 -C "$state/cpython-source"
(
  cd "$state/cpython-build"
  "$state/cpython-source/configure" --build=x86_64-redhat-linux \
    --enable-loadable-sqlite-extensions --enable-optimizations --enable-shared \
    --enable-option-checking=fatal --with-system-expat > configure.log 2>&1
  make inclinstall "DESTDIR=$state/devkit" > include-install.log 2>&1
)
export TORCH_FL_THEAD_CPYTHON_HEADERS="$state/devkit/usr/local/include/python3.12"
(
  cd "$TORCH_FL_THEAD_CPYTHON_HEADERS"
  LC_ALL=C find . -name '*.h' -type f -printf '%P\0' | LC_ALL=C sort -z | xargs -0 sha256sum
) > "$state/headers.sha256"
printf '%s  %s\n' 0f531c066198063555de003b4b799d269dd129c422257e84c6c0d8ce47f49277 \
  "$state/headers.sha256" | sha256sum --check

for pid in "$torch_pid" "$gems_pid" "$tree_pid" "$ccache_pid"; do
  wait "$pid"
done
python3.12 -m venv "$state/venv"
python="$state/venv/bin/python"
"$python" -m pip install --disable-pip-version-check --only-binary=:all: \
  --no-cache-dir --no-deps --no-compile --index-url "$PIP_INDEX_URL_DEFAULT" \
  "$inputs/$torch" "$inputs/$gems" "$inputs/$tree" \
  setuptools==78.1.0 wheel==0.48.0 packaging==26.4 Cython==3.2.4 PyYAML==6.0.1 \
  SQLAlchemy==2.0.48 greenlet==3.5.6 filelock==4.2.4 fsspec==2026.9.0 \
  Jinja2==3.1.6 MarkupSafe==3.0.3 mpmath==1.3.0 networkx==3.7 numpy==1.26.4 \
  sympy==1.14.0 typing_extensions==4.16.0

export FLAGOS_ACCELERATOR=thead FLAGOS_BUILD_JOBS=4 TORCH_FL_CI_IMAGE="$ci_image"
controller=.github/scripts/native_host_ci_cache.py
if [[ -d "$state/previous" ]] && "$python" "$controller" verify "$state/previous"; then
  mv -T "$state/previous" "$state/ready"
else
  mkdir "$state/ready"
fi
cp "$inputs/$ccache" "$state/ready/"
time "$python" "$controller" prebuild "$state/ready"
"$python" "$controller" verify "$state/ready"
