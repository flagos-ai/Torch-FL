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


# Resolve the operator names the checked-in Python kernels call against the
# FlagGems an interpreter in $1 imports, and print "<missing>/<total>".
#
# A generated kernel calls its operator by package-level name
# (`flag_gems.<name>`), resolved at dispatch time by
# csrc/aten/backends/flagos/python_op_caller.cc:GetFunc -- by getattr on the
# package. A cohort that does not define one of those names therefore raises
# AttributeError on the routes that use it, which is why "a FlagGems is
# installed" is not the property worth checking. Must run from the repo root:
# that is where the generated kernels are.
#
# $2, when "torch_fl", imports torch_fl in the probe process before flag_gems.
gems_cohort_gap() {
  (
    cd "$REPO_ROOT" || exit 1
    GEMS_COHORT_PRELUDE="${2:-}" "$1" - <<'PY'
import importlib
import os
import re
from pathlib import Path

if os.environ.get("GEMS_COHORT_PRELUDE") == "torch_fl":
    # Must precede flag_gems: torch_fl registers the MetaX device.
    # Without that, MetaX FlagTree Triton resolves no
    # active driver, so flag_gems raises at import. See the cohort check below.
    import torch_fl  # noqa: F401, E402

source = Path("csrc/aten/generated/flaggems_python_kernels.cc").read_text()
names = sorted(set(re.findall(r'"(flag_gems\.[A-Za-z0-9_.]+)"', source)))

import flag_gems  # noqa: E402  -- the cohort under test

missing = []
for qualname in names:
    func = qualname.split(".", 1)[1]
    try:
        getattr(flag_gems, func)
        continue
    except Exception:  # noqa: BLE001  -- unresolvable here, try the module form
        pass
    # GetFunc's fallback: a dotted name imports the prefix and takes the last
    # component, so flag_gems.sum.dim_IntList may resolve as flag_gems.sum.
    if "." in func:
        prefix, last = func.rsplit(".", 1)
        try:
            getattr(importlib.import_module(f"flag_gems.{prefix}"), last)
            continue
        except Exception:  # noqa: BLE001
            pass
    missing.append(qualname)

print(f"{len(missing)}/{len(names)}")
PY
  )
}

CPU_TORCH_INDEX_URL="${TORCH_FL_CPU_TORCH_INDEX_URL:-$CPU_TORCH_INDEX_URL_DEFAULT}"
CPU_TORCH_VERSION="${TORCH_FL_CPU_TORCH_VERSION:-$CPU_TORCH_VERSION_DEFAULT}"
VENV_PYTHON=/opt/venv/bin/python
if [[ -x /flagos/bin/python ]]; then
  if ! /flagos/bin/python -m venv /opt/venv; then
    uv venv --clear --seed --python /flagos/bin/python /opt/venv
  fi
  install_cpu_torch
  pip_retry --index-url "$PIP_INDEX_URL_DEFAULT" \
    build cmake ninja setuptools wheel pytest patchelf
  export PYTHONPATH=""
fi
export PATH="/opt/venv/bin:/opt/maca/tools/cu-bridge/bin:/opt/maca/mxgpu_llvm/bin:/opt/maca/bin:$PATH"
export VIRTUAL_ENV=/opt/venv
export PYTHONNOUSERSITE=1

export FLAGOS_ACCELERATOR=metax
export MACA_PATH=/opt/maca
export MACA_HOME=/opt/maca

# The ordinary wheel uses FlagGems with the MACA device runtime.
export FLAGOS_BUILD_VENDOR=OFF
export FLAGOS_BUILD_FLAGGEMS_CPP=0
export FLAGOS_BUILD_FLAGGEMS=1

export LD_LIBRARY_PATH="/opt/maca/lib:/opt/maca/tools/cu-bridge/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/mxshmem/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="/opt/maca/lib:/opt/maca/tools/cu-bridge/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export CPATH="/opt/maca/tools/cu-bridge/include:/opt/maca/include:/opt/maca/include/mcr${CPATH:+:$CPATH}"

export FLAGOS_DISABLE_CUDA_ASSETS=1 FLAGOS_SKIP_CUDA_ASSETS=1

if [[ ! -c /dev/mxcd ]]; then
  echo "::error::MetaX device node /dev/mxcd is unavailable"
  exit 1
fi

python - <<'PY'
from pathlib import Path

import torch

torch_path = Path(torch.__file__).resolve()
assert torch.__version__.startswith("2.10.0+cpu"), torch.__version__
assert str(torch_path).startswith("/opt/venv/"), torch_path
assert "/opt/conda/" not in str(torch_path), torch_path

print(f"Build Python: {Path(__import__('sys').executable).resolve()}")
print(f"Build PyTorch: {torch.__version__}")
print(f"Build torch path: {torch_path}")
PY

# Expose a FlagTree Triton and a FlagGems cohort to the CPU torch venv.
# torch.compile needs Triton: the active torch is the CPU wheel, which ships no
# Triton, so inductor raises TritonMissing without this. The Triton has to be
# the MetaX FlagTree build -- the one whose "metax" backend is the one the
# generated kernels were measured on -- rather than the triton-metax the image
# carries beside its own MetaX torch install. FlagGems is required because
# backends_metax.conf routes 594 ops to the Python FlagGems path by default
# (FLAGOS_BUILD_FLAGGEMS=1 above compiles the dispatcher slot).
#
# Both are installed into the venv rather than linked out of the image, so the
# packages the tests import are the ones this script put there. Linking is what
# let a stale image cohort shadow the pinned revision: the venv resolved
# whatever the image's editable install pointed at, and the pin below never ran.
if [[ "$CI_STAGE" == "integration" ]]; then
  VENV_SITE="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"

  # Install FlagGems' runtime dependencies into the venv. flag_gems imports
  # packaging, yaml (PyYAML), sqlalchemy and numpy at or shortly after import.
  # Use --no-deps to protect the torch ABI (same rationale as test-dependencies).
  # numpy<2 because numpy 2.x breaks the stock +cpu torch C extensions at import
  # (documented in set_env_mthreads.sh:176-178).
  python -m pip install --no-deps 'packaging>=26.0' 'PyYAML==6.0.1' 'sqlalchemy==2.0.48' 'numpy>=1.20,<2.0'

  # --- FlagTree: the Triton build carrying the "metax" backend ----------------
  #
  # The MetaX wheel supplies the backend used by FlagGems. Install only a
  # published binary so CI cannot fall back to a source build.
  FLAGTREE_VERSION="${TORCH_FL_FLAGTREE_VERSION:-$FLAGTREE_VERSION_metax}"
  FLAGTREE_INDEX_URL="${TORCH_FL_FLAGTREE_INDEX_URL:-$FLAGTREE_INDEX_URL_DEFAULT}"
  install_flagtree

  # flagtree installs itself as the `triton` module, so assert on the resolved
  # module and not on the distribution name: an image triton-metax winning the
  # import, or a stock PyPI triton arriving as a dependency, would leave every
  # triton test running on a Triton the conf was not generated against --
  # silently, since both import as `triton`.
  #
  python - <<'PY'
from pathlib import Path
import sysconfig

import triton
import triton.backends

site = Path(triton.__file__).resolve().parent
venv_site = Path(sysconfig.get_paths()["purelib"]).resolve()

assert site.parent == venv_site, (
    f"the venv resolves triton from {site}, not from {venv_site}: another "
    "triton shadows the flagtree install"
)
assert "metax" in triton.backends.backends, sorted(triton.backends.backends)
assert (site / "_flagtree_spec.py").is_file(), (
    f"the active triton is not a FlagTree build: {site}"
)

print(f"FlagTree Triton: {triton.__version__} ({site})")
PY

  # A generated kernel resolves each flag_gems.<name> at dispatch time. Keep
  # the cohort-gap probe at the end of this script, after torch_fl is built.
  FLAGGEMS_VERSION="${TORCH_FL_FLAGGEMS_VERSION:-$FLAGGEMS_VERSION_DEFAULT}"
  FLAGGEMS_INDEX_URL="${TORCH_FL_FLAGGEMS_INDEX_URL:-$FLAGTREE_INDEX_URL_DEFAULT}"
  # Older images linked a vendor source checkout into this venv. A matching
  # dist-info alone would otherwise make that link look like the wheel.
  if [[ -L "$VENV_SITE/flag_gems" ]]; then
    rm "$VENV_SITE/flag_gems"
  fi
  for metadata in "$VENV_SITE"/flag_gems-*.dist-info; do
    [[ -L "$metadata" ]] && rm "$metadata"
  done
  install_flag_gems

  # The FlagOS runtime provides MACA 3.8.1.3 for the pinned FlagCX wheel.
  if [[ -x /flagos/bin/python ]]; then
    FLAGCX_VERSION="${TORCH_FL_FLAGCX_VERSION:-$FLAGCX_VERSION_metax}"
    pip_retry --no-deps --only-binary=:all: --index-url "$FLAGGEMS_INDEX_URL" \
      "flagcx===$FLAGCX_VERSION"
    export FLAGCX_TORCH_BACKEND=flagos
    # The extension is built after provisioning, so defer PyTorch's FlagCX
    # entry-point import until later workflow steps.
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
  fi
fi

if [[ -n "${GITHUB_PATH:-}" ]]; then
  printf '%s\n' \
    /opt/venv/bin \
    /opt/maca/tools/cu-bridge/bin \
    /opt/maca/mxgpu_llvm/bin \
    /opt/maca/bin >> "$GITHUB_PATH"
fi

if [[ -n "${GITHUB_ENV:-}" ]]; then
  printf '%s=%s\n' PATH "$PATH" >> "$GITHUB_ENV"

  : "${FLAGOS_BACKEND_CONFIG:=}"
  export_ci_env VIRTUAL_ENV PYTHONNOUSERSITE FLAGOS_ACCELERATOR FLAGOS_BACKEND_CONFIG MACA_PATH MACA_HOME FLAGOS_BUILD_VENDOR FLAGOS_DISABLE_CUDA_ASSETS FLAGOS_BUILD_FLAGGEMS_CPP FLAGOS_BUILD_FLAGGEMS FLAGOS_SKIP_CUDA_ASSETS LD_LIBRARY_PATH LIBRARY_PATH CPATH
  if [[ -n "${FLAGCX_TORCH_BACKEND:-}" ]]; then
    printf 'FLAGCX_TORCH_BACKEND=%s\n' "$FLAGCX_TORCH_BACKEND" >> "$GITHUB_ENV"
  fi
  if [[ -n "${TORCH_DEVICE_BACKEND_AUTOLOAD:-}" ]]; then
    printf 'TORCH_DEVICE_BACKEND_AUTOLOAD=%s\n' "$TORCH_DEVICE_BACKEND_AUTOLOAD" >> "$GITHUB_ENV"
  fi
fi

cd "$REPO_ROOT"

# The integration workflow builds and checks the installed Native Host wheel.
if [[ "$CI_STAGE" == "integration" && "${FLAGCICD_NATIVE_HOST_DEFAULT:-0}" == 1 ]]; then
  return 0
fi

if [[ "$CI_STAGE" == "build" || "$CI_STAGE" == "integration" ]]; then
  # setuptools collects package_data before build_ext on the first wheel build.
  # Prebuilding makes torch_fl/lib/*.so available when the common workflow
  # packages the local wheel for either stage. The following python -m build
  # is incremental.
  build_flagos_inplace
fi

# torch_fl._C is what makes torch_fl importable at all, and build_ext has just
# built it. The gate mirrors set_env_mthreads.sh's `import torch_fl._C` guard: on a
# tree without the extension there is nothing to probe, and that is not a
# FlagGems failure. The probe is skipped with a warning rather than failing the
# job for a state this script has not reached yet.
if [[ "$CI_STAGE" == "integration" ]]; then
  if ! python -c "import torch_fl._C" >/dev/null 2>&1; then
    echo "::warning::torch_fl._C is not importable from $REPO_ROOT, so the" \
         "FlagGems cohort cannot be probed here; the installed wheel answers" \
         "for it instead."
  else
    FLAGGEMS_GAP="$(gems_cohort_gap python torch_fl || true)"
    if [[ -z "$FLAGGEMS_GAP" ]]; then
      echo "::error::The venv cannot import flag_gems even with torch_fl" \
           "imported first; the 594 FlagGems routes in backends_metax.conf have" \
           "nothing to call."
      exit 1
    fi
    if [[ "$FLAGGEMS_GAP" != "0/"* ]]; then
      echo "::error::The FlagGems the venv resolves does not define $FLAGGEMS_GAP" \
           "of the names csrc/aten/generated/flaggems_python_kernels.cc calls;" \
           "those routes would raise AttributeError at dispatch."
      exit 1
    fi
    echo "FlagGems cohort: $FLAGGEMS_GAP kernel names resolve"

    python - <<'PY'
import importlib.machinery
import importlib.util
import sys
from pathlib import Path

_record = Path("torch_fl/_build_config.py")
assert _record.is_file(), _record
_loader = importlib.machinery.SourceFileLoader("_flagos_build_config", str(_record))
_spec = importlib.util.spec_from_loader(_loader.name, _loader)
_config = importlib.util.module_from_spec(_spec)
_loader.exec_module(_config)
kernels = tuple(_config.KERNELS)
assert "flaggems" in kernels, kernels
assert "boxing" not in kernels, kernels
print(f"Kernel sets: {kernels}")
PY

    python - <<'PY'
import hashlib
import importlib.util
from pathlib import Path

lib = Path(importlib.util.find_spec("torch").submodule_search_locations[0]) / "lib"
before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
          for path in lib.iterdir() if path.is_file()}
import torch_fl  # noqa: F401  -- must precede flag_gems; see the cohort check above

import triton

import flag_gems

after = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
         for path in lib.iterdir() if path.is_file()}
assert after == before, "MetaX import changed the installed torch/lib"

print(f"Triton: {triton.__version__} ({triton.__file__})")
print(f"FlagGems: {flag_gems.__version__} ({flag_gems.__file__})")
PY
  fi
fi
