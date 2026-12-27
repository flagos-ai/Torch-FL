#!/usr/bin/env bash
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

# The one parameterized entrypoint for platform environment provisioning:
#
#   bash .github/scripts/set_env.sh --platform <cuda|ascend|dcu|gcu|iluvatar|kunlunxin|metax|mps|musa|ppu>
#
# It owns the boilerplate every platform shares -- the CI_STAGE check, REPO_ROOT,
# the version pins and the shared library -- then sources the platform hook at
# hooks/set_env_<platform>.sh, which is the platform-specific part (SDK root
# discovery, vendor interpreter choice, device/toolkit setup, vendor assets).
# The hooks call the shared phases (install_cpu_torch, install_flagtree,
# install_flag_gems, build_flagos_inplace, export_ci_env, ...) defined in
# lib/set_env_common.sh.
#
# The old set_env_<platform>.sh files are thin wrappers around this entrypoint.

set -euo pipefail

# Job logs can expire independently of check annotations. Report the source
# location without exposing pip arguments or environment values.
if [[ "${GITHUB_ACTIONS:-}" == true ]]; then
  set -E
  trap 'echo "::error::CI setup failed at ${BASH_SOURCE[0]##*/}:$LINENO (exit $?)" >&2' ERR
fi

PLATFORM=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --platform)
      PLATFORM="${2:-}"
      shift 2
      ;;
    -h|--help)
      echo "usage: set_env.sh --platform <cuda|ascend|dcu|gcu|iluvatar|kunlunxin|metax|mps|musa|ppu>"
      exit 0
      ;;
    *)
      echo "::error::set_env.sh: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$PLATFORM" ]]; then
  echo "::error::set_env.sh: --platform is required" >&2
  exit 2
fi

case "${CI_STAGE:-}" in
  build|integration) ;;
  *)
    echo "::error::CI_STAGE must be either 'build' or 'integration'"
    exit 1
    ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Keep pip downloads in the directory restored by the integration/build jobs.
# /github/home may be unwritable inside vendor containers, while RUNNER_TEMP is
# available to the job user. Later workflow steps need the same location.
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${RUNNER_TEMP:-$REPO_ROOT/.ci}/pip-cache}"
mkdir -p "$PIP_CACHE_DIR"
if [[ -n "${GITHUB_ENV:-}" ]]; then
  printf 'PIP_CACHE_DIR=%s\n' "$PIP_CACHE_DIR" >> "$GITHUB_ENV"
fi

# Cache ordinary pip_retry downloads. Individual oversized wheel installs can
# still opt out with an explicit --no-cache-dir.
export PIP_RETRY_NO_CACHE=0

# Shared version pins (torch, FlagTree, FlagGems); see .github/version-pins.env.
# shellcheck source=.github/version-pins.env
source "${REPO_ROOT}/.github/version-pins.env"

# Reaching a host around the runner's HTTP proxy (prefer_direct_route). Shared
# with the release upload step, which hits the same Nexus host from the same pod.
# Sourced before set_env_common.sh because install_flagtree/install_flag_gems
# call prefer_direct_route on every platform's FlagTree and FlagGems index.
# shellcheck source=.github/scripts/lib/proxy_route.sh
source "${REPO_ROOT}/.github/scripts/lib/proxy_route.sh"

# Shared helpers and provisioning phases.
# shellcheck source=.github/scripts/lib/set_env_common.sh
source "${REPO_ROOT}/.github/scripts/lib/set_env_common.sh"

# pip constraints for the provisioning venvs: the transitive pulls the pin table
# cannot reach. Exported so every pip install in the platform hook honours it.
export PIP_CONSTRAINT="${REPO_ROOT}/.github/constraints.txt"

HOOK="${REPO_ROOT}/.github/scripts/hooks/set_env_${PLATFORM}.sh"
if [[ ! -f "$HOOK" ]]; then
  echo "::error::set_env.sh: unknown platform '${PLATFORM}'; expected one of: ascend cuda dcu gcu iluvatar kunlunxin metax mps musa ppu" >&2
  exit 2
fi

# Preserve the native XDNN files before image cleanup removes torch_xmlir.
if [[ "$PLATFORM" == kunlunxin ]]; then
  # shellcheck source=.github/scripts/lib/kunlunxin_sdk.sh
  source "$REPO_ROOT/.github/scripts/lib/kunlunxin_sdk.sh"
fi

# Only modify the disposable job container. Local setup and macOS never
# uninstall anything from the caller's interpreter.
if [[ "${GITHUB_ACTIONS:-}" == true &&
      "${TORCH_FL_JOB_IMAGE:-}" == harbor.baai.ac.cn/flagos-runtime/* ]]; then
  export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONNOUSERSITE=1 PYTHONPATH=""
  export FLAGOS_DISABLE_CUDA_ASSETS=1 FLAGOS_SKIP_CUDA_ASSETS=1
  export_ci_env FLAGOS_DISABLE_CUDA_ASSETS FLAGOS_SKIP_CUDA_ASSETS
  export FLAGOS_VENDOR_TORCH_LIB="" FLAGOS_VENDOR_TORCH_VERSION="" TORCH_FL_VENDOR_TORCH_VERSION=""
  export_ci_env FLAGOS_VENDOR_TORCH_LIB FLAGOS_VENDOR_TORCH_VERSION TORCH_FL_VENDOR_TORCH_VERSION
  for key in LD_LIBRARY_PATH LIBRARY_PATH CMAKE_PREFIX_PATH; do
    printf -v "$key" '%s' "$(strip_vendor_paths "${!key:-}")"
    export "$key"
  done
  /flagos/bin/python -I "$REPO_ROOT/.github/scripts/ci_cpu_torch.py" remove
  # Keep later dependency installations on the same CPU build.
  cpu_constraints="$RUNNER_TEMP/torch-fl-cpu-constraints.txt"
  grep -v '^torch==' "$PIP_CONSTRAINT" > "$cpu_constraints"
  printf '\ntorch==%s+cpu\n' "$CPU_TORCH_VERSION_DEFAULT" >> "$cpu_constraints"
  export PIP_CONSTRAINT="$cpu_constraints"
  export_ci_env PIP_CONSTRAINT

fi

# shellcheck source=/dev/null
source "$HOOK"

if [[ "${GITHUB_ACTIONS:-}" == true &&
      "${TORCH_FL_JOB_IMAGE:-}" == harbor.baai.ac.cn/flagos-runtime/* ]]; then
  export TORCH_FL_CPU_PYTHON="$VENV_PYTHON"
  # Container runners may restore the image PATH before each bash step.
  # Apply the same interpreter selection to preflight, installation and tests.
  export TORCH_FL_PREVIOUS_BASH_ENV="${BASH_ENV:-}"
  export BASH_ENV="$REPO_ROOT/.github/scripts/lib/ci_python_env.sh"
  export_ci_env TORCH_FL_CPU_PYTHON TORCH_DEVICE_BACKEND_AUTOLOAD BASH_ENV TORCH_FL_PREVIOUS_BASH_ENV
  printf '%s\n' "$(dirname "$VENV_PYTHON")" >> "${GITHUB_PATH:?}"
  "$VENV_PYTHON" -I "$REPO_ROOT/.github/scripts/ci_cpu_torch.py" verify "$CPU_TORCH_VERSION_DEFAULT"
fi
