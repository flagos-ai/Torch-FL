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

# PPU (T-Head Jianwu ZW810E) environment bootstrap for CI.
#
# Build against the official CPU torch core and use the PPU SDK runtime.
# The isolated venv supplies the published T-Head FlagTree and FlagGems wheels.

CPU_TORCH_VERSION="${TORCH_FL_CPU_TORCH_VERSION:-$CPU_TORCH_VERSION_DEFAULT}"
# Use the official indexes by default: the PPU runner pod's HTTP proxy returns
# 500 on HTTPS CONNECT to *.tuna.tsinghua.edu.cn, so the Tsinghua PyPI and
# pytorch-wheels mirrors are unreachable from the pod (the proxy whitelists
# pypi.org and download.pytorch.org, which CI was green on before). The PPU
# image's own pip.conf points at an internal mirror that 503s, so the explicit
# index-url here bypasses it. Both stay overridable via env: flip to the
# Tsinghua mirrors once the pod proxy allows them.
#
# Setting this is not enough on its own, and that is why these lanes still saw
# Tsinghua. install_cpu_torch probes a *second* index -- the shared
# CPU_TORCH_MIRROR_INDEX_URL_DEFAULT -- and prefers it when it measures faster.
# That policy is unchanged; the default it points at is now mirror.nju.edu.cn,
# because mirror.sjtu.edu.cn redirected into the one host this comment set out
# to avoid, which is how a filelock 403 failed 6 of 14 consecutive runs across
# the T-Head lane. The fallback in install_cpu_torch still
# returns to this pin when the mirror does not serve the wheel, and the mirror
# stays enabled, because it is also what keeps the 146-190 MB CPU-torch wheel
# from taking 17-21 minutes.
CPU_TORCH_INDEX_URL="${TORCH_FL_CPU_TORCH_INDEX_URL:-$CPU_TORCH_INDEX_URL_DEFAULT}"
PIP_INDEX_URL="${TORCH_FL_PIP_INDEX_URL:-$PIP_INDEX_URL_DEFAULT}"

# FlagTree is the FlagOS Triton distribution, and its `ppu` variant *is* the
# `triton` package: the wheel ships triton/ (with triton/FLAGTREE_BACKEND =
# ppu), not a triton plugin, so it replaces the vendor triton rather than
# sitting beside it. cp312 only, hosted on the FlagOS RC index (the
# flagos-pypi-230 default in $FLAGTREE_INDEX_URL_DEFAULT). The runner's HTTP
# proxy does not allowlist that index (it answers CONNECT with 500), so the
# install below reaches it directly -- see prefer_direct_route. After sourcing
# .github/version-pins.env, install it as:
#   python3.12 -m pip install "flagtree===$FLAGTREE_VERSION_thead" \
#     --index-url="$FLAGTREE_INDEX_URL_DEFAULT"
FLAGTREE_VERSION="${TORCH_FL_FLAGTREE_VERSION:-$FLAGTREE_VERSION_thead}"
FLAGTREE_INDEX_URL="${TORCH_FL_FLAGTREE_INDEX_URL:-$FLAGTREE_INDEX_URL_DEFAULT}"

# The shared FlagOS RC index publishes a Python wheel for the pinned FlagGems
# release.
FLAGGEMS_VERSION="${TORCH_FL_FLAGGEMS_VERSION:-$FLAGGEMS_VERSION_DEFAULT}"
FLAGGEMS_INDEX_URL="${TORCH_FL_FLAGGEMS_INDEX_URL:-$FLAGTREE_INDEX_URL_DEFAULT}"

# PPU SDK lives under either /usr/local/PPU-SDK (hyphen, host-mounted on the
# CI runner via container_volumes) or /usr/local/PPU_SDK (underscore, in-image
# on dev pods). A preset PPU_SDK wins; otherwise scan candidates
# and pick the first with CUDA_SDK/lib64/libcudart.so. Mirrors
# set_env_ascend.sh's CANN toolkit scan so layout changes do not break the env.
_ppu_candidates=(
  "${PPU_SDK:-}"
  /usr/local/PPU-SDK
  /usr/local/PPU_SDK
  /opt/PPU-SDK
)
PPU_SDK=""
for _cand in "${_ppu_candidates[@]}"; do
  [[ -z "$_cand" ]] && continue
  if [[ -d "$_cand" && -e "$_cand/CUDA_SDK/lib64/libcudart.so" ]]; then
    PPU_SDK="$_cand"
    break
  fi
done
if [[ -z "$PPU_SDK" ]]; then
  echo "::error::PPU SDK not found; none of the candidates had CUDA_SDK/lib64/libcudart.so."
  echo "::error::Tried: ${_ppu_candidates[*]}. Set PPU_SDK to the SDK root."
  exit 1
fi

BASE_PYTHON="${TORCH_FL_TEST_PYTHON:-$(command -v python3)}"
# Device nodes: three classes on the runner -- /dev/alixpu (base),
# /dev/alixpu_ctl (control), /dev/alixpu_ppu0-15 (compute). The CI container
# mounts all of them via container_options --device=...; probe alixpu_ppu0 as
# the "devices are visible" canary.
if [[ "${FLAGCICD_NATIVE_HOST_DEFAULT:-0}" != 1 && ! -c /dev/alixpu_ppu0 ]]; then
  echo "::error::PPU device node /dev/alixpu_ppu0 is unavailable"
  exit 1
fi

export FLAGOS_SKIP_CUDA_ASSETS=1
export FLAGOS_DISABLE_CUDA_ASSETS=1

VENV_ROOT="${TORCH_FL_VENV_ROOT:-${RUNNER_TEMP:-$REPO_ROOT/.ci}/torch-fl-ppu-${CI_STAGE}}"
if ! "$BASE_PYTHON" -m venv --clear "$VENV_ROOT"; then
  echo "::warning::Base Python cannot create a venv; trying uv"
  if ! command -v uv >/dev/null 2>&1; then
    "$BASE_PYTHON" -m pip install --upgrade uv
  fi
  uv venv --clear --seed --python "$BASE_PYTHON" "$VENV_ROOT"
fi
VENV_PYTHON="$VENV_ROOT/bin/python"
if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "::error::Isolated Python was not created at $VENV_ROOT"
  exit 1
fi

# The pod's proxied egress to files.pythonhosted.org has been observed at
# ~90 kB/s, well below what pip's 15s default read timeout tolerates for a
# single wheel (e.g. the ~30 MB cmake wheel stalled mid-download and tripped
# ReadTimeoutError). Raise it for every venv pip install below so a slow but
# still-progressing download is not killed early; this is independent of the
# index-url choice and applies regardless of which index ends up serving it.
export PIP_DEFAULT_TIMEOUT=120
# Keep pip's nested network retries within the hardware job budget.
PIP_RETRY_TIMEOUT=60
PIP_RETRY_RETRIES=2
PIP_RETRY_MAX_ATTEMPTS=2

# --- Reaching a host around the runner's HTTP proxy --------------------------
# This pod's proxy refuses the CONNECT to resource.flagos.net, which is why the
# installs below reach it directly. The probe that decides this lives in
# .github/scripts/lib/proxy_route.sh, shared with the release upload step, which
# hits the same host from this same pod -- so the pod-specific detail (its
# NO_PROXY list, why the unproxied route works anyway) is documented there.
# Install only what the venv lacks: cmake, patchelf, build (the dedicated
# workflow runs `python -m build`, which needs the build package in the venv),
# and wheel (the setuptools wheel-build backend used by `python -m build
# --wheel --no-isolation` requires it; ensurepip on this image does not
# provide it).
pip_retry --index-url "$PIP_INDEX_URL" cmake patchelf build wheel
install_cpu_torch
if [[ "$CI_STAGE" == "integration" ]]; then
  # sentencepiece + tiktoken: the Qwen3 inference/training tests load the model
  # tokenizer via AutoTokenizer; the bundled model dir has no tokenizer.json, so
  # transformers converts the slow tokenizer to a fast one, which needs one of
  # these two. protobuf is what the sentencepiece branch of that conversion uses
  # to parse the spm model proto. The isolated venv cannot see the vendor image's
  # copies. These belong here rather than in a workflow step: pip must be given
  # an explicit --index-url to bypass the image pip.conf internal mirror (503).
  # transformers is pinned to [4.51, 5): the lower bound is where Qwen3
  # model_type support landed (older releases raise "Unrecognized model" on
  # AutoConfig.from_pretrained); the upper bound excludes 5.x, whose
  # TokenizersBackend rewrite has an unresolved upstream bug where the Qwen3
  # slow-to-fast tokenizer conversion still raises "Couldn't instantiate the
  # backend tokenizer" even with sentencepiece/tiktoken installed (see
  # https://huggingface.co/Qwen/Qwen3-8B/discussions/33). An unpinned install
  # picks whichever of those two failure modes is currently latest on PyPI, so
  # both ends must stay pinned. Revisit the upper bound once upstream ships a
  # fix for the 5.x regression.
  pip_retry --index-url "$PIP_INDEX_URL" \
    pytest "transformers>=4.51,<5" sentencepiece tiktoken protobuf
  # FlagGems' pure Python deps. The CI image lacks them (sqlalchemy/PyYAML/
  # packaging -- not in the image site-packages, verified by import failure).
  # numpy ships with the stock +cpu torch wheel installed above, so it is not
  # re-pinned here to avoid a numpy/torch version clash. Versions follow
  # FlagGems' pyproject.toml dependencies.
  pip_retry --index-url "$PIP_INDEX_URL" \
    "packaging>=26.0" "PyYAML==6.0.1" "sqlalchemy==2.0.48"
fi

# Copy only the helper package. Editable finders can expose the image's
# entire FlagTree checkout ahead of the pinned Triton distribution.
VENV_SITE="$("$VENV_PYTHON" -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
"$BASE_PYTHON" -I - "$VENV_SITE" <<'PY'
from importlib.util import find_spec
from pathlib import Path
import shutil
import sys

spec = find_spec("triton_kernels")
if spec and spec.submodule_search_locations:
    source = Path(next(iter(spec.submodule_search_locations))).resolve()
    shutil.copytree(source, Path(sys.argv[1]) / "triton_kernels", dirs_exist_ok=True)
PY

# Install the FlagGems stack instead of importing it from a host mount.
#
# This replaces a probe of /workspace/FlagGems that hard-failed the job when the
# bind mount was absent, which is what every PPU run did once the runner pod
# stopped carrying it. Installing removes the dependency on runner-side state
# entirely.
#
# Why --no-deps on both: flag_gems would otherwise pull PyPI's NVIDIA `triton`,
# replacing the FlagTree build installed one line earlier, and it would also
# re-resolve `torch`, replacing the pinned CPU wheel this whole setup depends on
# (the PPU core libs are selected through a private facade at import time).
# FlagGems' own runtime deps are installed explicitly above.
#
# FlagTree first: it owns the `triton` package, and flag_gems' vendor detection
# reads triton's registry at import time (FlagGems 5.4.0 picks its `thead`
# backend whenever PPU_SDK is in the environment -- exported near the bottom of
# this script -- so no GEMS_VENDOR wiring is needed here).
#
# Integration stage only: it is the only stage that imports flag_gems (the
# dedicated PPU workflow runs everything in one job), and the C++ build needs
# neither triton nor flag_gems -- the FlagGems Python kernels are compiled from
# the checked-in csrc/aten/generated/flaggems_python_kernels.cc. Add it to the
# build stage if PPU is ever wired into build-wheel-common.yml.
if [[ "$CI_STAGE" == "integration" ]]; then
  # Both wheels live on resource.flagos.net. install_flagtree/install_flag_gems
  # probe that host for an unproxied route on every platform, so this pod -- the
  # one whose proxy is known to refuse it -- needs no route call of its own.
  install_flagtree
  install_flag_gems
fi
prefer_direct_route "$FLAGGEMS_INDEX_URL" "FlagCX wheel"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
FLAGCX_VERSION="${TORCH_FL_FLAGCX_VERSION:-$FLAGCX_VERSION_ppu}"
install_flagcx

CPU_TORCH_ROOT="$("$VENV_PYTHON" - <<'PY'
from pathlib import Path
import torch

print(Path(torch.__file__).resolve().parent)
assert torch.__version__.split("+", 1)[0] == "2.10.0", torch.__version__
assert torch.version.cuda is None, torch.version.cuda
PY
)"

export VIRTUAL_ENV="$VENV_ROOT"
export PATH="$VENV_ROOT/bin:$PATH"
export PYTHONNOUSERSITE=1
# Override the image's /opt/flagtree search path in subsequent CI steps.
export PYTHONPATH="$VENV_SITE"
if [[ "$CI_STAGE" == integration ]]; then
  "$VENV_PYTHON" - "$VENV_SITE" "$FLAGTREE_VERSION" <<'PY'
from importlib import metadata, util
from pathlib import Path
import sys

site = Path(sys.argv[1]).resolve()
tree = metadata.distribution("flagtree")
triton = Path(util.find_spec("triton").origin).resolve()
if (tree.version != sys.argv[2] or Path(tree.locate_file("")).resolve() != site
        or not triton.is_relative_to(site)):
    raise RuntimeError(f"Unexpected FlagTree {tree.version} at {tree.locate_file('')}, Triton at {triton}")
print(f"Verified FlagTree {tree.version} with Triton at {triton}")
PY
fi
export FLAGOS_ACCELERATOR=ppu
export CUDA_HOME="$PPU_SDK/CUDA_SDK"
export CUDA_PATH="$CUDA_HOME"
export PPU_SDK="$PPU_SDK"
# FLAGOS_WHEEL_LOCAL is not set here: the wheel's local segment is the vendor
# name, taken from the wheel_local column of cmake/flagos_platforms.json
# ("thead", the Nexus lane PPU publishes to). Setting it here would make the
# artifact name depend on the build script instead of the platform table.
# PPU image ships FlagGems as source only (no built liboperators.so /
# FlagGemsConfig.cmake), so the C++ kFlagOs dispatch (FLAGOS_BUILD_FLAGGEMS_CPP) must be off.
# setup.py's `ppu` branch already forces it OFF; exporting it here keeps the
# environment consistent for the pre-build assertions and any manual cmake run.
# The Python-path kernels (FLAGOS_BUILD_FLAGGEMS) stay at the default ON -- they
# compile without importing flag_gems, and the FlagGems runtime test step needs
# them.
export FLAGOS_BUILD_FLAGGEMS_CPP=0
export FLAGCX_PATH="${FLAGCX_PATH:-/opt/FlagCX}"

CLEAN_CMAKE_PREFIX_PATH="$(strip_vendor_paths "${CMAKE_PREFIX_PATH:-}")"
CLEAN_LIBRARY_PATH="$(strip_vendor_paths "${LIBRARY_PATH:-}")"
CLEAN_LD_LIBRARY_PATH="$(strip_vendor_paths "${LD_LIBRARY_PATH:-}")"
export CMAKE_PREFIX_PATH="$CPU_TORCH_ROOT/share/cmake${CLEAN_CMAKE_PREFIX_PATH:+:$CLEAN_CMAKE_PREFIX_PATH}"
export CPATH="$CUDA_HOME/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CUDA_HOME/lib64:$PPU_SDK/lib:$PPU_SDK/lib64${CLEAN_LIBRARY_PATH:+:$CLEAN_LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$PPU_SDK/lib:$PPU_SDK/lib64:$CPU_TORCH_ROOT/lib${CLEAN_LD_LIBRARY_PATH:+:$CLEAN_LD_LIBRARY_PATH}"

cd "$REPO_ROOT"
if [[ "${FLAGCICD_NATIVE_HOST_DEFAULT:-0}" != 1 ]]; then
  if [[ "$CI_STAGE" == build || "$CI_STAGE" == integration ]]; then
    # Prebuild so package_data sees libtorch_fl.so before wheel creation.
    build_flagos_inplace
  fi
  bash "$REPO_ROOT/.github/scripts/check_thead_runtime.sh" --devices
fi

python - <<'PY'
import os
from pathlib import Path
import sys
import torch

torch_path = Path(torch.__file__).resolve()
assert sys.executable.startswith("/"), sys.executable
assert torch.__version__.split("+", 1)[0] == "2.10.0", torch.__version__
assert torch.version.cuda is None, torch.version.cuda
assert "/opt/conda/" not in str(torch_path), torch_path
assert not Path("torch_fl/lib_thead/libtorch_cuda.so").exists()
print(f"Isolated Python: {sys.executable}")
print(f"CPU PyTorch: {torch.__version__}")
print(f"CPU torch path: {torch_path}")
PY

if [[ "$CI_STAGE" == integration && "${FLAGCICD_NATIVE_HOST_DEFAULT:-0}" != 1 ]]; then
  bash "$REPO_ROOT/.github/scripts/check_thead_runtime.sh" --inplace
fi

if [[ -n "${GITHUB_PATH:-}" ]]; then
  printf '%s\n' "$VENV_ROOT/bin" >> "$GITHUB_PATH"
fi
if [[ -n "${GITHUB_ENV:-}" ]]; then

  : "${FLAGOS_BACKEND_CONFIG:=}"
  export_ci_env FLAGCX_TORCH_BACKEND TORCH_DEVICE_BACKEND_AUTOLOAD PATH VIRTUAL_ENV PYTHONNOUSERSITE PYTHONPATH FLAGOS_ACCELERATOR FLAGOS_BACKEND_CONFIG CUDA_HOME CUDA_PATH PPU_SDK FLAGOS_SKIP_CUDA_ASSETS FLAGOS_DISABLE_CUDA_ASSETS FLAGOS_BUILD_FLAGGEMS_CPP FLAGCX_PATH CMAKE_PREFIX_PATH CPATH LIBRARY_PATH LD_LIBRARY_PATH
fi
