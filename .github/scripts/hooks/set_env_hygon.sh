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

CPU_TORCH_INDEX_URL="${TORCH_FL_CPU_TORCH_INDEX_URL:-$CPU_TORCH_INDEX_URL_DEFAULT}"
PIP_INDEX_URL_ARG="${TORCH_FL_PIP_INDEX_URL:-$PIP_INDEX_URL_DEFAULT}"

# Capture the image interpreter before DTK env.sh changes PATH. The retained
# development image provides /usr/bin/python rather than /flagos/bin/python;
# neither its system packages nor its prebuilt venv are the CI environment.
TORCH_FL_VENDOR_PYTHON="${TORCH_FL_VENDOR_PYTHON:-$(command -v python 2>/dev/null || true)}"
export BASH_ENV=/dev/null
export PYTHONNOUSERSITE=1
export PYTHONPATH=""
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

# Locate the DTK install root. The image may ship DTK under /opt/dtk,
# /opt/dtk-26.04, or a versioned directory; honor an explicit ROCM_PATH,
# then probe common roots, then fall back to a filesystem search.
discover_dtk_root() {
  local candidate
  local -a candidates=(
    "${ROCM_PATH:-}"
    "/opt/dtk"
    "/opt/dtk-26.10"
    "/opt/dtk-26.04"
    "/opt/dtk26.04"
    "/opt/dtk-26.04.4"
    "/opt/dtk-25.04.4"
  )
  for candidate in "${candidates[@]}"; do
    [[ -z "$candidate" ]] && continue
    if [[ -f "$candidate/env.sh" ]]; then
      printf '%s' "$candidate"
      return 0
    fi
  done
  local found
  found="$(find /opt /usr/local -maxdepth 3 -type f -name env.sh \
    \( -path '*dtk*' -o -path '*rocm*' \) -print -quit 2>/dev/null | head -n1)"
  if [[ -n "$found" ]]; then
    printf '%s' "$(dirname "$found")"
    return 0
  fi
  return 1
}

if ! ROCM_PATH="$(discover_dtk_root)"; then
  echo "::error::DTK env.sh not found under /opt or /usr/local; set ROCM_PATH explicitly"
  exit 1
fi
echo "ROCM_PATH discovered: $ROCM_PATH"
set +u
# shellcheck disable=SC1091
source "$ROCM_PATH/env.sh"
set -u
export ROCM_PATH
export BASH_ENV=/dev/null
export PYTHONPATH=""
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

select_vendor_python() {
  local candidate="${TORCH_FL_VENDOR_PYTHON:-}"
  if [[ -n "$candidate" && "$candidate" != */* ]]; then
    candidate="$(command -v "$candidate" 2>/dev/null || true)"
  fi
  if [[ -z "$candidate" ]]; then
    candidate="$(command -v python 2>/dev/null || true)"
  fi
  if [[ -z "$candidate" || ! -x "$candidate" ]]; then
    echo "::error::Unable to find the vendor Python interpreter" >&2
    exit 1
  fi
  if ! "$candidate" -I -c 'from importlib.metadata import distribution; distribution("torch")' >/dev/null 2>&1; then
    echo "::error::Vendor Python has no torch distribution: $candidate" >&2
    exit 1
  fi
  printf '%s' "$candidate"
}

VENDOR_PYTHON="$(select_vendor_python)"
VENDOR_INFO="$("$VENDOR_PYTHON" -I - <<'PY'
from importlib import metadata
import json
from pathlib import Path
import sys

dist = metadata.distribution("torch")
print(json.dumps({
    "version": dist.version,
    "base_version": dist.version.split("+", 1)[0],
    "root": str(Path(dist.locate_file("torch")).resolve()),
    "python": sys.version.split()[0],
}, sort_keys=True))
PY
)"

readarray -t VENDOR_FIELDS < <(
  VENDOR_INFO="$VENDOR_INFO" "$VENDOR_PYTHON" - <<'PY'
import json
import os

info = json.loads(os.environ["VENDOR_INFO"])
for key in ("version", "base_version", "root", "python"):
    print(info.get(key) or "")
PY
)
VENDOR_TORCH_VERSION="${VENDOR_FIELDS[0]}"
VENDOR_TORCH_BASE_VERSION="${VENDOR_FIELDS[1]}"
VENDOR_TORCH_ROOT="${VENDOR_FIELDS[2]}"
VENDOR_PYTHON_VERSION="${VENDOR_FIELDS[3]}"
VENDOR_TORCH_LIB="$VENDOR_TORCH_ROOT/lib"

# The DTK torch package supplies libtorch_hip.so for the Hygon runtime bundle.
# The ordinary wheel uses the operator routes in backends_hygon.conf.
if [[ ! -f "$VENDOR_TORCH_LIB/libtorch_hip.so" ]]; then
  echo "::error::$VENDOR_TORCH_LIB has no libtorch_hip.so, not a DTK torch/lib" >&2
  exit 1
fi
export FLAGOS_VENDOR_TORCH_LIB="$VENDOR_TORCH_LIB"
export FLAGOS_VENDOR_TORCH_VERSION="$VENDOR_TORCH_VERSION"

# Keep the shared frontend pin and reject mismatched vendor device libraries
# before constructing the venv. The bundle's symbol ABI guard remains mandatory.
CPU_TORCH_VERSION="${TORCH_FL_CPU_TORCH_VERSION:-$CPU_TORCH_VERSION_DEFAULT}"
CPU_TORCH_VERSION="${CPU_TORCH_VERSION%+cpu}"
if [[ "$CPU_TORCH_VERSION" != "$VENDOR_TORCH_BASE_VERSION" ]]; then
  echo "::error::CPU Torch $CPU_TORCH_VERSION must match vendor Torch $VENDOR_TORCH_VERSION" >&2
  exit 1
fi
export FLAGOS_DCU_SKIP_RUNTIME_CHECK=0
export FLAGOS_DCU_SKIP_LEGACY_SMOKE=0
# Record only a version actually provided by the sourced SDK. A missing
# SDK version remains unknown rather than being inferred from the image tag.
if [[ "${DTK_VERSION:-}" =~ ^[0-9]+(\.[0-9]+)*$ ]]; then
  export FLAGOS_SDK_VERSION="$DTK_VERSION"
else
  unset FLAGOS_SDK_VERSION
  echo "::warning::DTK env.sh did not provide a verified DTK_VERSION; SDK metadata remains unknown"
fi

# FlagGems C++ package is optional for DCU (FLAGOS_BUILD_FLAGGEMS_CPP=OFF in setup.py);
# the flaggems runtime path uses the DTK triton hcu backend + Python flag_gems.
# Probe it for CMAKE_PREFIX_PATH but never fail when absent.
VENDOR_FLAGGEMS_DIR="$("$VENDOR_PYTHON" - <<'PY'
import importlib.util
from pathlib import Path

spec = importlib.util.find_spec("flag_gems")
if spec is None or not spec.submodule_search_locations:
    print("")
else:
    root = Path(next(iter(spec.submodule_search_locations))).resolve()
    candidate = root / "lib" / "cmake" / "FlagGems"
    print(candidate if (candidate / "FlagGemsConfig.cmake").is_file() else "")
PY
)"
VENDOR_FLAGGEMS_LIB=""
if [[ -n "$VENDOR_FLAGGEMS_DIR" ]]; then
  VENDOR_FLAGGEMS_LIB="$(cd "$VENDOR_FLAGGEMS_DIR/../.." && pwd)"
  if ! compgen -G "$VENDOR_FLAGGEMS_LIB/liboperators.so*" >/dev/null; then
    echo "::notice::FlagGems C++ liboperators.so not found under $VENDOR_FLAGGEMS_LIB (optional for DCU)"
    VENDOR_FLAGGEMS_LIB=""
  fi
else
  echo "::notice::FlagGems C++ package not found in vendor image (optional for DCU)"
fi

echo "Vendor Python: $VENDOR_PYTHON ($VENDOR_PYTHON_VERSION)"
echo "Vendor PyTorch: $VENDOR_TORCH_VERSION (base $VENDOR_TORCH_BASE_VERSION)"
echo "Vendor torch root: $VENDOR_TORCH_ROOT"
echo "CPU torch target: $CPU_TORCH_VERSION+cpu"

# Isolated venv with the matching CPU-only torch wheel. Unlike CUDA, DCU does
# not stage libtorch_cuda.so into .libtorch_cuda_assets; the DTK forked libtorch
# .so are bundled into torch_fl/lib_hygon by bundle_hygon_libtorch.sh below.
VENV_ROOT="${TORCH_FL_VENV_ROOT:-${RUNNER_TEMP:-$REPO_ROOT/.ci}/torch-fl-hygon-${CI_STAGE}}"
create_runtime_venv "$VENDOR_PYTHON"
"$VENDOR_PYTHON" "$REPO_ROOT/.github/scripts/seed_runtime.py" \
  --target-python "$VENV_PYTHON" \
  --torch-version "$CPU_TORCH_VERSION" \
  --flagtree-version "${TORCH_FL_FLAGTREE_VERSION:-$FLAGTREE_VERSION_hygon}" \
  --flaggems-version "${TORCH_FL_FLAGGEMS_VERSION:-$FLAGGEMS_VERSION_DEFAULT}" \
  --requirements-file "$REPO_ROOT/.github/requirements-hygon.txt"
export VIRTUAL_ENV="$VENV_ROOT"
export PATH="$VENV_ROOT/bin:$PATH"
ensure_runtime_requirements "$REPO_ROOT/.github/requirements-hygon.txt" "$PIP_INDEX_URL_ARG"
validate_runtime_build_tools
CPU_TORCH_VERSION="$CPU_TORCH_VERSION+cpu"
install_cpu_torch
CPU_TORCH_VERSION="${CPU_TORCH_VERSION%+cpu}"
if [[ "$CI_STAGE" == integration ]]; then
  ensure_runtime_requirement transformers "$PIP_INDEX_URL_ARG"
fi

# --- Published Hygon wheels --------------------------------------------------
# Installed for both stages, not just integration: build and integration share
# one platform job, and restricting this to CI_STAGE=integration would leave the
# build job's venv without flag_gems -- the wheel then fails as soon as a
# FlagGems route dispatches. Same reasoning as set_env_mthreads.sh.
#
# --no-deps on the wheels prevents their metadata from replacing the pinned
# CPU torch with a vendor wheel or another PyTorch version.
# Reuse a correctly provisioned image. Older images copied the vendor's triton
# without dist-info, so only a matching FlagTree distribution with the hcu
# backend is safe to keep. Otherwise remove the old tree by path before pip
# installs the wheel, and bound the uninstall loop by remaining dist-info.
#
# `pip uninstall -y` exits 0 even when it skips every named package ("WARNING:
# Skipping triton as it is not installed"), so a loop keyed on the pip command
# itself never terminates. It did exactly that on the first run of this
# manifest: the DCU job sat in this line with all output redirected to
# /dev/null for the remainder of its 60-minute budget and was cancelled before
# reaching a single test.
# flagtree is the Triton build carrying the "hcu" (Hygon) backend. 3.6 is not a
# preference but a requirement: current FlagGems uses tl.map_elementwise and
# triton.knobs, which flagtree 0.5.x (Triton 3.1) does not have -- that pair
# fails at import, so the two pins move together.
FLAGTREE_VERSION="${TORCH_FL_FLAGTREE_VERSION:-$FLAGTREE_VERSION_hygon}"
FLAGTREE_INDEX_URL="${TORCH_FL_FLAGTREE_INDEX_URL:-$FLAGTREE_INDEX_URL_DEFAULT}"
if "$VENV_PYTHON" - "$FLAGTREE_VERSION" <<'PY'
import importlib.metadata as metadata
import sys

try:
    import triton.backends
    assert metadata.version("flagtree") == sys.argv[1]
    assert "hcu" in triton.backends.backends
except (AssertionError, ImportError, metadata.PackageNotFoundError):
    raise SystemExit(1)
PY
then
  echo "Using preinstalled FlagTree $FLAGTREE_VERSION with hcu backend"
else
  # Copies are RECORD-owned wheels in a fresh venv. Remove the FlagTree
  # metadata owner as well as Triton before replacing an unusable provider;
  # otherwise pip can treat the same pinned version as already installed.
  "$VENV_PYTHON" -m pip uninstall -y flagtree triton triton_kernels
  install_flagtree
fi

HYGON_INDEX_URL="${TORCH_FL_HYGON_INDEX_URL:-$HYGON_INDEX_URL_DEFAULT}"
FLAGGEMS_VERSION="${TORCH_FL_FLAGGEMS_VERSION:-$FLAGGEMS_VERSION_DEFAULT}"
FLAGGEMS_INDEX_URL="$HYGON_INDEX_URL"

# The release wheel avoids a GitHub clone on every job. The index advertises a
# SHA-256 for each wheel, so pip verifies the download before installing it.
install_flag_gems

# Native Torch-FL extensions are imported explicitly after wheel installation.
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

"$VENV_PYTHON" -m pip check
"$VENV_PYTHON" "$REPO_ROOT/.github/scripts/seed_runtime.py" --report-environment

CPU_TORCH_ROOT="$(CPU_TORCH_VERSION="$CPU_TORCH_VERSION" "$VENV_PYTHON" - <<'PY'
import os
from pathlib import Path
import torch

print(Path(torch.__file__).resolve().parent)
assert torch.__version__.split("+", 1)[0] == os.environ["CPU_TORCH_VERSION"], torch.__version__
assert torch.version.cuda is None, torch.version.cuda
PY
)"

export VIRTUAL_ENV="$VENV_ROOT"
export PATH="$VENV_ROOT/bin:$PATH"
export PYTHONNOUSERSITE=1
export PYTHONPATH=""
export FLAGOS_ACCELERATOR=dcu
# FlagGems on DCU goes through the Python (Triton) path, not the C++ wrapped
# one: the flagtree hcu backend lands the kernels on the HIP runtime, which is
# exactly the CUDA-compatible path a kernel library needs here. Mirrors the
# backend selection set_env_mthreads.sh performs -- FLAGOS_BUILD_FLAGGEMS_CPP is the C++
# switch and stays off so nothing tries to rebuild flag_gems
# against the DCU toolchain.
export FLAGOS_BUILD_FLAGGEMS_CPP=0
export FLAGOS_BUILD_FLAGGEMS=1
export FLAGGEMS_DIR="$VENDOR_FLAGGEMS_DIR"

CLEAN_CMAKE_PREFIX_PATH="$(strip_vendor_paths "${CMAKE_PREFIX_PATH:-}")"
CLEAN_LIBRARY_PATH="$(strip_vendor_paths "${LIBRARY_PATH:-}")"
CLEAN_LD_LIBRARY_PATH="$(strip_vendor_paths "${LD_LIBRARY_PATH:-}")"

# libhydmi.so (Hygon DMI device management) ships in the host hyhal driver,
# which dcu.yml bind-mounts into the container at the standard hyhal root.
# DTK's env.sh does not add it to the search path, so flagos device init's
# dlopen(libhydmi.so) fails with "cannot open shared object file". Probe the
# standard roots (honoring an explicit HYHAL_ROOT) and prepend them so the
# loader finds libhydmi.so plus its sibling driver libs (libhydrm, libamd_smi).
HYHAL_LD_PATH=""
for hyhal_root in "${HYHAL_ROOT:-}" /usr/local/hyhal /opt/hyhal; do
  [[ -z "$hyhal_root" ]] && continue
  [[ -d "$hyhal_root/lib" ]] || continue
  HYHAL_LD_PATH="${HYHAL_LD_PATH:+$HYHAL_LD_PATH:}$hyhal_root/lib"
done
# Recreate the host's /opt/hyhal -> /usr/local/hyhal symlink inside the
# container (the flagos image lacks it). dlopen(libhydmi.so) goes through
# LD_LIBRARY_PATH above, but sibling hyhal libs or host code may resolve .so
# by absolute /opt/hyhal/... paths; mirror the host layout so those resolve.
if [[ -d /usr/local/hyhal && ! -e /opt/hyhal ]]; then
  ln -sf /usr/local/hyhal /opt/hyhal 2>/dev/null || \
    echo "::warning::failed to create /opt/hyhal -> /usr/local/hyhal symlink"
fi
if [[ -n "$HYHAL_LD_PATH" ]]; then
  echo "hyhal lib path: $HYHAL_LD_PATH"
else
  echo "::warning::No hyhal/lib found; flagos device init may fail to dlopen libhydmi.so"
fi

export CMAKE_PREFIX_PATH="$CPU_TORCH_ROOT/share/cmake${VENDOR_FLAGGEMS_DIR:+:$VENDOR_FLAGGEMS_DIR}${CLEAN_CMAKE_PREFIX_PATH:+:$CLEAN_CMAKE_PREFIX_PATH}"
export LIBRARY_PATH="${HYHAL_LD_PATH:+$HYHAL_LD_PATH:}$CPU_TORCH_ROOT/lib${VENDOR_FLAGGEMS_LIB:+:$VENDOR_FLAGGEMS_LIB}${CLEAN_LIBRARY_PATH:+:$CLEAN_LIBRARY_PATH}"
export LD_LIBRARY_PATH="${HYHAL_LD_PATH:+$HYHAL_LD_PATH:}$CPU_TORCH_ROOT/lib${VENDOR_FLAGGEMS_LIB:+:$VENDOR_FLAGGEMS_LIB}${CLEAN_LD_LIBRARY_PATH:+:$CLEAN_LD_LIBRARY_PATH}"

if [[ "${FLAGCICD_NATIVE_HOST_DEFAULT:-0}" != 1 ]]; then
  cd "$REPO_ROOT"
  # In-place packaging for the ordinary wheel needs the bundled native libraries.
  build_flagos_inplace
  PYTHON="$VENV_PYTHON" bash scripts/vendor/bundle_hygon_libtorch.sh
  bash .github/scripts/check_hygon_runtime.sh --inplace
fi

if [[ -n "${GITHUB_PATH:-}" ]]; then
  printf '%s\n' "$VENV_ROOT/bin" >> "$GITHUB_PATH"
fi
if [[ -n "${GITHUB_ENV:-}" ]]; then
  export_ci_env BASH_ENV FLAGOS_VENDOR_TORCH_VERSION FLAGOS_DCU_SKIP_RUNTIME_CHECK FLAGOS_DCU_SKIP_LEGACY_SMOKE
  if [[ -n "${FLAGOS_SDK_VERSION:-}" ]]; then
    export_ci_env FLAGOS_SDK_VERSION
  fi

  : "${FLAGOS_BACKEND_CONFIG:=}"
  export_ci_env PATH VIRTUAL_ENV PYTHONNOUSERSITE PYTHONPATH FLAGOS_ACCELERATOR FLAGOS_BACKEND_CONFIG ROCM_PATH FLAGOS_VENDOR_TORCH_LIB FLAGGEMS_DIR FLAGOS_BUILD_FLAGGEMS_CPP FLAGOS_BUILD_FLAGGEMS TORCH_DEVICE_BACKEND_AUTOLOAD CMAKE_PREFIX_PATH LIBRARY_PATH LD_LIBRARY_PATH
fi
