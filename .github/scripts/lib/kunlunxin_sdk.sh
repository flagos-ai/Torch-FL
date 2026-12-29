# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# --- XPU SDK -----------------------------------------------------------------
# XPU_ROOT has to carry both header trees: xpu/runtime.h is the native libxpurt
# header the backend links, and cuda_runtime.h is what the pinned-pointer probe
# compiles against. Both are checked here, with the same pair of conditions
# setup.py::_kunlunxin_roots() applies, so a CUDA-facade-only tree fails at
# setup time rather than at cmake configure.
discover_xpu_root() {
  local candidate
  local -a candidates=("${XPU_ROOT:-}" "/usr/local/xpu")

  for candidate in "${candidates[@]}"; do
    [[ -z "$candidate" ]] && continue
    if [[ -f "$candidate/include/xpu/runtime.h" &&
          -f "$candidate/include/cuda_runtime.h" ]]; then
      printf '%s' "$candidate"
      return 0
    fi
  done
  return 1
}

if ! XPU_ROOT="$(discover_xpu_root)"; then
  echo "::error::XPU SDK not found; expected include/xpu/runtime.h and include/cuda_runtime.h under \$XPU_ROOT or /usr/local/xpu" >&2
  exit 1
fi
export XPU_ROOT
echo "XPU_ROOT=$XPU_ROOT"

# The CUDA-compat shim's soname tracks the SDK's CUDA-compat version rather than
# a fixed one, and it sits either directly in XCUDART_ROOT (the SDK's own so/
# directory on a P800 install) or one level down in lib/, so match the family in
# both spots instead of pinning a filename. This is the only CUDA-shaped build
# input that remains: it carries no kernel and is not reachable from routing.
XCUDART_ROOT="${XCUDART_ROOT:-$XPU_ROOT/so}"
XCUDART_DIR=""
for candidate in "$XCUDART_ROOT" "$XCUDART_ROOT/lib"; do
  if compgen -G "$candidate/libcudart.so*" >/dev/null; then
    XCUDART_DIR="$candidate"
    break
  fi
done
if [[ -z "$XCUDART_DIR" ]]; then
  echo "::error::libcudart.so* was not found under $XCUDART_ROOT or $XCUDART_ROOT/lib" >&2
  exit 1
fi
export XCUDART_ROOT
echo "XCUDART_ROOT=$XCUDART_ROOT"

# Prefer an explicit standalone SDK. The pinned CI image also ships the native
# XDNN development files alongside XMLIR, outside the isolated interpreter.
xdnn_root_is_complete() {
  local root="${1:-}"
  [[ -n "$root" ]] || return 1
  [[ -f "$root/include/xdnn_pytorch/xdnn_pytorch.h" ]] || return 1
  [[ -f "$root/libxdnn_pytorch.so" || -f "$root/lib/libxdnn_pytorch.so" ]]
}

if [[ -z "${XDNN_ROOT:-}" ]]; then
  XDNN_ROOT="$XPU_ROOT"
  if ! xdnn_root_is_complete "$XDNN_ROOT" && [[ -d /flagos/lib/python3.10/site-packages/torch_xmlir ]]; then
    XDNN_ROOT="$(bash "$REPO_ROOT/.github/scripts/stage_kunlunxin_xdnn.sh" \
      /flagos/lib/python3.10/site-packages/torch_xmlir)"
  fi
fi
if ! xdnn_root_is_complete "$XDNN_ROOT"; then
  echo "::error::Kunlunxin CI requires XDNN. Set XDNN_ROOT to a complete SDK." >&2
  exit 1
fi
export XDNN_ROOT
echo "XDNN_ROOT=$XDNN_ROOT"
