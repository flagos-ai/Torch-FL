# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Enflame GCU environment for the common build/integration workflow.
#
# GCU uses the TopsRider runtime directly. The vendor torch-gcu package that
# may be present in the base image is intentionally not copied into the
# isolated environment: this backend builds against stock CPU PyTorch and
# links TopsRider's libtopsrt/libtopsaten libraries instead.
#
# The FlagGems Python path is provisioned here the same way set_env_mthreads.sh
# provisions it: the generated configs/backends_enflame.conf routes most overloads
# to a FlagGems Triton kernel and the rest to the native topsaten kernel, so the
# isolated venv needs a Triton build carrying the "enflame" backend (flagtree)
# plus FlagGems itself. See docs/vendors/gcu/flaggems-setup.md.
CPU_TORCH_INDEX_URL="${TORCH_FL_CPU_TORCH_INDEX_URL:-$CPU_TORCH_INDEX_URL_DEFAULT}"
CPU_TORCH_VERSION="${TORCH_FL_CPU_TORCH_VERSION:-$CPU_TORCH_VERSION_DEFAULT}"
PIP_INDEX_URL_ARG="${TORCH_FL_PIP_INDEX_URL:-$PIP_INDEX_URL_DEFAULT}"

# Print the include prefix containing gcu/topsaten/topsaten.h for a TopsRider
# root. The runtime libraries live under the SDK root, but the topsaten headers
# may be installed system-wide at /usr/include/gcu instead of $root/include/gcu.
find_topsaten_include_root() {
  local root="$1" candidate
  local -a candidates=(
    "$root/include"
    "/usr/include"
  )

  for candidate in "${candidates[@]}"; do
    if [[ -f "$candidate/gcu/topsaten/topsaten.h" ]]; then
      printf '%s' "$candidate"
      return 0
    fi
  done
  return 1
}

discover_tops_root() {
  local candidate found
  local -a candidates=(
    "${TOPS_HOME:-}"
    "/opt/tops"
    "/opt/topsrider"
    "/opt/tops-rider"
    "/usr/local/tops"
  )

  for candidate in "${candidates[@]}"; do
    [[ -z "$candidate" ]] && continue
    if [[ -f "$candidate/lib/libtopsrt.so" ]] &&
       find_topsaten_include_root "$candidate" >/dev/null; then
      printf '%s' "$candidate"
      return 0
    fi
  done

  found="$(find /opt /usr/local -maxdepth 5 -type f -name libtopsrt.so \
    -print -quit 2>/dev/null || true)"
  if [[ -n "$found" ]]; then
    candidate="$(dirname "$(dirname "$found")")"
    if [[ -f "$candidate/lib/libtopsrt.so" ]] &&
       find_topsaten_include_root "$candidate" >/dev/null; then
      printf '%s' "$candidate"
      return 0
    fi
  fi
  return 1
}

if ! TOPS_HOME="$(discover_tops_root)"; then
  echo "::error::TopsRider SDK not found; expected lib/libtopsrt.so and topsaten/topsaten.h under include/gcu or /usr/include/gcu" >&2
  exit 1
fi
export TOPS_HOME
echo "TOPS_HOME=$TOPS_HOME"

if ! TOPSATEN_INCLUDE_ROOT="$(find_topsaten_include_root "$TOPS_HOME")"; then
  echo "::error::topsaten/topsaten.h was not found under $TOPS_HOME/include/gcu or /usr/include/gcu" >&2
  exit 1
fi

TOPSATEN_LIB="${TOPSATEN_LIB:-}"
if [[ -z "$TOPSATEN_LIB" ]]; then
  for candidate in \
    "$TOPS_HOME/lib/libtopsaten.so" \
    /usr/lib/libtopsaten.so \
    /usr/lib64/libtopsaten.so; do
    if [[ -f "$candidate" ]]; then
      TOPSATEN_LIB="$candidate"
      break
    fi
  done
fi
if [[ -z "$TOPSATEN_LIB" || ! -f "$TOPSATEN_LIB" ]]; then
  echo "::error::libtopsaten.so was not found under $TOPS_HOME/lib, /usr/lib, or /usr/lib64" >&2
  exit 1
fi
export TOPSATEN_LIB
TOPSATEN_LIB_DIR="$(dirname "$(readlink -f "$TOPSATEN_LIB")")"
echo "TOPSATEN_LIB=$TOPSATEN_LIB"

if [[ "$CI_STAGE" == "integration" && ! -c /dev/gcu0 ]]; then
  echo "::error::Enflame device node /dev/gcu0 is unavailable"
  exit 1
fi

export FLAGOS_ACCELERATOR=gcu
export FLAGOS_BUILD_VENDOR=1
# FLAGOS_BUILD_FLAGGEMS_CPP=0: the FlagGems C++ kernels (liboperators.so) need
# FLAGOS_BUILD_FLAGGEMS_CPP=ON, which is not built here. FLAGOS_BUILD_FLAGGEMS=1 is what makes
# the flaggems routes in backends_enflame.conf resolvable at all: setup.py turns
# FLAGOS_BUILD_FLAGGEMS on for FLAGOS_ACCELERATOR=gcu, but this environment variable is
# applied afterwards and would otherwise switch it back off, producing a wheel
# whose conf routes ops to dispatcher slots that were never compiled in.
export FLAGOS_BUILD_FLAGGEMS_CPP=0
export FLAGOS_BUILD_FLAGGEMS=1
export FLAGOS_DISABLE_CUDA_ASSETS=1
unset CUDA_HOME 2>/dev/null || true
unset CUDA_PATH 2>/dev/null || true

TOPS_GCU_CPATH="$TOPS_HOME/include/gcu"
if [[ "$TOPSATEN_INCLUDE_ROOT" != "$TOPS_HOME/include" ]]; then
  TOPS_GCU_CPATH="$TOPSATEN_INCLUDE_ROOT/gcu:$TOPS_GCU_CPATH"
fi
export CPATH="$TOPS_GCU_CPATH:$TOPS_HOME/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$TOPS_HOME/lib:$TOPSATEN_LIB_DIR${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$TOPS_HOME/lib:$TOPSATEN_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

VENDOR_PYTHON="${TORCH_FL_VENDOR_PYTHON:-}"
if [[ -z "$VENDOR_PYTHON" || ! -x "$VENDOR_PYTHON" ]]; then
  for candidate in python3.12 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then
      VENDOR_PYTHON="$(command -v "$candidate")"
      break
    fi
  done
fi
if [[ -z "$VENDOR_PYTHON" || ! -x "$VENDOR_PYTHON" ]]; then
  echo "::error::Unable to find Python 3.12 to bootstrap the isolated environment"
  exit 1
fi

PREBUILT_VENV="${TORCH_FL_PREBUILT_GCU_VENV:-/opt/torch-fl-gcu-venv}"
export PYTHONNOUSERSITE=1
export PYTHONPATH=""
if [[ -z "${TORCH_FL_VENV_ROOT:-}" && -x "$PREBUILT_VENV/bin/python" ]]; then
  VENV_ROOT="$PREBUILT_VENV"
  echo "Using prebuilt GCU venv: $VENV_ROOT"
else
  VENV_ROOT="${TORCH_FL_VENV_ROOT:-${RUNNER_TEMP:-$REPO_ROOT/.ci}/torch-fl-gcu-${CI_STAGE}}"
  "$VENDOR_PYTHON" -m venv --clear "$VENV_ROOT" || true
fi

VENV_PYTHON="$VENV_ROOT/bin/python"
if ! venv_is_usable; then
  # The TopsRider image ships pip and can create a venv without ensurepip.
  # Seed that isolated interpreter from the same package index used below.
  if "$VENDOR_PYTHON" -m pip --python "$VENDOR_PYTHON" --version >/dev/null 2>&1 &&
      "$VENDOR_PYTHON" -m venv --clear --without-pip "$VENV_ROOT"; then
    echo "Seeding pip in the isolated GCU venv: $VENV_ROOT"
    "$VENDOR_PYTHON" -m pip --python "$VENV_PYTHON" install \
      --only-binary=:all: --index-url "$PIP_INDEX_URL_ARG" pip
  elif command -v apt-get >/dev/null 2>&1 && [[ "$(id -u)" -eq 0 ]]; then
    python_mm="$($VENDOR_PYTHON -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    export DEBIAN_FRONTEND=noninteractive
    apt-get update
    apt-get install -y --no-install-recommends "python${python_mm}-venv"
    "$VENDOR_PYTHON" -m venv --clear "$VENV_ROOT"
  fi
fi

if ! venv_is_usable; then
  echo "::error::Isolated Python was not created at $VENV_ROOT; install python3.12-venv in the CI image" >&2
  exit 1
fi

if [[ "$VENV_ROOT" != "$PREBUILT_VENV" ]]; then
  "$VENV_PYTHON" -m pip install --upgrade pip setuptools wheel cmake ninja build
  install_cpu_torch
fi

export VIRTUAL_ENV="$VENV_ROOT"
export PATH="$VENV_ROOT/bin:$PATH"

"$VENV_PYTHON" - <<'PY'
from pathlib import Path
import importlib.util
import os
import sys
import torch

torch_path = Path(torch.__file__).resolve()
assert torch.__version__.split("+", 1)[0] == "2.10.0", torch.__version__
assert torch.version.cuda is None, torch.version.cuda
assert "/usr/local/lib/python3.12/dist-packages" not in str(torch_path), torch_path
assert importlib.util.find_spec("torch_gcu") is None, "torch_gcu leaked into isolated venv"
print(f"Isolated Python: {sys.executable}")
print(f"CPU PyTorch: {torch.__version__}")
print(f"CPU torch path: {torch_path}")
print(f"Topsaten library: {os.environ['TOPSATEN_LIB']}")
PY

# --- Enflame Triton (flagtree) + FlagGems ------------------------------------
# Installed for both stages, not just integration: build and integration share
# one platform job, and restricting this to CI_STAGE=integration would leave the
# build job's venv without flag_gems -- the wheel then fails as soon as a
# FlagGems route dispatches. Same reasoning as set_env_mthreads.sh.
#
# --no-deps on both source packages so pip cannot replace the pinned CPU torch
# 2.10 with something a transitive requirement prefers.
# An NVIDIA triton wheel must not be present: it carries no "enflame" backend,
# so flag_gems' backend discovery fails and every FlagGems route raises at
# import. flagtree installs its own `triton` package under the same import name
# without registering a `triton` distribution, so remove any real one first --
# repeatedly, because a partially uninstalled triton leaves a dist record that
# keeps the stale files in place. This is the uninstall step from the vendor
# install instructions, run against the isolated interpreter.
while "$VENV_PYTHON" -m pip show triton >/dev/null 2>&1; do
  "$VENV_PYTHON" -m pip uninstall -y triton || break
done
"$VENV_PYTHON" -m pip uninstall -y triton_gcu torch_gcu 2>/dev/null || true

# flagtree is the Triton build carrying the "enflame" backend. 3.6 is not a
# preference but a requirement: current FlagGems uses tl.map_elementwise and
# triton.knobs, which a Triton 3.1 build does not have -- that pair fails at
# import, so the flagtree and FlagGems pins move together.
FLAGTREE_VERSION="${TORCH_FL_FLAGTREE_VERSION:-$FLAGTREE_VERSION_enflame}"
FLAGTREE_INDEX_URL="${TORCH_FL_FLAGTREE_INDEX_URL:-$FLAGTREE_INDEX_URL_DEFAULT}"
install_flagtree

# flagtree may bring torch_gcu as a dependency or bundle it in the wheel.
# Uninstall it again to keep the isolated venv free of the vendor ABI.
"$VENV_PYTHON" -m pip uninstall -y torch_gcu 2>/dev/null || true

# The shared FlagOS RC index publishes the pinned FlagGems wheel, so this job
# never needs a GitHub source checkout.
FLAGGEMS_VERSION="${TORCH_FL_FLAGGEMS_VERSION:-$FLAGGEMS_VERSION_DEFAULT}"
FLAGGEMS_INDEX_URL="${TORCH_FL_FLAGGEMS_INDEX_URL:-$FLAGTREE_INDEX_URL_DEFAULT}"
install_flag_gems

# The FlagOS runtime supplies the vendor Python tree. The TOPS 1.9.29 FlagCX
# candidate is published to the same shared FlagOS RC index.
if [[ "$VENDOR_PYTHON" == /flagos/* ]]; then
  FLAGCX_VERSION="${TORCH_FL_FLAGCX_VERSION:-$FLAGCX_VERSION_gcu}"
  FLAGCX_INDEX_URL="${TORCH_FL_FLAGCX_INDEX_URL:-$FLAGTREE_INDEX_URL_DEFAULT}"
  pip_retry --no-deps --only-binary=:all: --index-url "$FLAGCX_INDEX_URL" \
    "flagcx===$FLAGCX_VERSION"
  export FLAGCX_TORCH_BACKEND=flagos
  # torch_fl._C is built after this script provisions the environment.
  export TORCH_DEVICE_BACKEND_AUTOLOAD=0
fi

# FlagGems' own runtime deps, installed one at a time for the IncompleteRead
# reason above. numpy is deliberately not listed: the CPU torch wheel does not
# pull it in, and nothing on this path imports it -- FlagGems' GCU route and the
# integration tests are both numpy-free. pip still warns that flag_gems declares
# a numpy requirement it cannot satisfy; that warning is expected here and is not
# a failure, because flag_gems is installed with --no-deps.
pip_retry --index-url "$PIP_INDEX_URL_ARG" 'packaging>=26.0'
pip_retry --index-url "$PIP_INDEX_URL_ARG" 'PyYAML==6.0.1'
pip_retry --index-url "$PIP_INDEX_URL_ARG" 'sqlalchemy==2.0.48'

# --- Verify the Triton stack imports -----------------------------------------
# flagtree must be the only provider of the `triton` package: a stock wheel left
# behind by the base image carries no "enflame" backend and FlagGems' backend
# discovery would fail against it.
#
# flag_gems itself is not imported here. FlagGems 5.x resolves its vendor through
# the torch_fl device surface, which does not exist until the wheel is installed,
# so a bare `import flag_gems` raises "No device were detected on your machine".
# The integration "Check isolated GCU environment" group does that import once
# torch_fl is importable, and is the check that matters.
"$VENV_PYTHON" - <<'PY'
import importlib.util

import triton

assert "enflame" in triton.backends.backends, sorted(triton.backends.backends)
assert importlib.util.find_spec("flag_gems") is not None, "flag_gems is not installed"
print(f"Triton: {triton.__version__} (backends: {sorted(triton.backends.backends)})")
print("flag_gems: installed")
PY

if [[ -n "${GITHUB_PATH:-}" ]]; then
  printf '%s\n' "$VENV_ROOT/bin" >> "$GITHUB_PATH"
fi
if [[ -n "${GITHUB_ENV:-}" ]]; then
  export_ci_env PATH VIRTUAL_ENV PYTHONNOUSERSITE PYTHONPATH FLAGOS_ACCELERATOR FLAGOS_BUILD_VENDOR FLAGOS_BUILD_FLAGGEMS_CPP FLAGOS_BUILD_FLAGGEMS FLAGOS_DISABLE_CUDA_ASSETS TOPS_HOME TOPSATEN_LIB CPATH LIBRARY_PATH LD_LIBRARY_PATH
  if [[ -n "${FLAGCX_TORCH_BACKEND:-}" ]]; then
    printf 'FLAGCX_TORCH_BACKEND=%s\n' "$FLAGCX_TORCH_BACKEND" >> "$GITHUB_ENV"
  fi
  if [[ -n "${TORCH_DEVICE_BACKEND_AUTOLOAD:-}" ]]; then
    printf 'TORCH_DEVICE_BACKEND_AUTOLOAD=%s\n' "$TORCH_DEVICE_BACKEND_AUTOLOAD" >> "$GITHUB_ENV"
  fi
fi

cd "$REPO_ROOT"
if [[ "$CI_STAGE" == "build" ]]; then
  # Prebuild so package_data contains the generated libtorch_fl.so before the
  # common wheel workflow stages the final artifact.
  build_flagos_inplace

  python - <<'PY'
import torch_fl

assert torch_fl.flagos.is_available(), "flagos device is unavailable"
print(f"flagos devices: {torch_fl.flagos.device_count()}")
PY
fi
