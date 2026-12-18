#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
case "${1:-}" in
  --inplace) package_root="$repo" ;;
  --installed) package_root="${RUNNER_TEMP:?}/torch-fl-native-host-install" ;;
  *) echo "Usage: $0 --inplace|--installed" >&2; exit 2 ;;
esac
mode="$1"
cd "$package_root"
export PYTHONPATH="$package_root${PYTHONPATH:+:$PYTHONPATH}"

# Check the build record before importing the extension.
python - <<'PY'
import importlib.machinery
import importlib.util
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

# Wheel invariants for the decoupled default. A vendor core .so in lib_hygon means
# the wheel would shadow the official core through RPATH order, i.e. silently
# fall back to the old coupled layout; the shim's absence means the DTK device
# libraries have nothing to satisfy their DTK-private imports with.
if [[ "${FLAGCICD_NATIVE_HOST_DEFAULT:-0}" == 1 ]]; then
  python - <<'PY'
from pathlib import Path
import torch_fl
import torch

assert torch.__version__.endswith("+cpu"), torch.__version__
for name in ("libtorch*.so*", "libc10*.so*"):
    leaked = [p for p in Path("torch_fl").rglob(name) if not p.name.startswith("libtorch_fl")]
    assert not leaked, leaked
assert torch_fl.flagos.is_available()
for op in ("aten::mm", "aten::add.Tensor", "aten::_softmax", "aten::bmm"):
    assert torch._C._dispatch_has_kernel_for_dispatch_key(op, "PrivateUse1"), op
a = torch.randn(64, 64, device="flagos")
b = torch.randn(64, 64, device="flagos")
err = (a @ b).cpu() - (a.cpu() @ b.cpu())
assert err.abs().max().item() < 1e-3, err.abs().max().item()
PY
elif [[ "${FLAGOS_DCU_VENDOR_CORE:-0}" != "1" ]]; then
  python - <<'PY'
from pathlib import Path
import sys

bundle = Path("torch_fl/lib_hygon")
core = (
    "libc10.so",
    "libtorch_cpu.so",
    "libtorch.so",
    "libtorch_global_deps.so",
    "libtorch_python.so",
    "libshm.so",
)
leaked = [name for name in core if (bundle / name).exists()]
if leaked:
    print(f"::error::decoupled DCU bundle contains vendor core libs: {leaked}")
    sys.exit(1)
for required in ("libtorch_hip.so", "libc10_hip.so", "libflagos_dtk_core_compat.so"):
    if not (bundle / required).is_file():
        print(f"::error::{bundle / required} is missing from the DCU bundle")
        sys.exit(1)
print(f"Decoupled DCU bundle verified: {len(list(bundle.glob('*.so*')))} .so, no vendor core")
PY

  # Import gate: the device libraries must bind to the official core and register
  # CUDA-key kernels. _validate_dcu_decoupled_runtime() in torch_fl/__init__.py
  # enforces this, so a regression fails here rather than inside a later test's
  # dispatch. Also checks the torch.cuda shim, which is what triton's hcu backend
  # and therefore all of FlagGems gate on.
  python - <<'PY'
import torch_fl  # noqa: F401  (must precede torch: preload happens at import)
import torch

assert torch.cuda.is_available(), "torch.cuda shim did not activate on DCU"
assert torch.version.hip, f"torch.version.hip not restored: {torch.version.hip!r}"
# triton's autotuner times candidate configs with this, so every FlagGems op that
# autotunes depends on it being constructible (the +cpu wheel ships a dummy).
torch.cuda.Event(enable_timing=True)
for op in ("aten::mm", "aten::add.Tensor", "aten::_softmax", "aten::bmm"):
    assert torch._C._dispatch_has_kernel_for_dispatch_key(op, "CUDA"), op
a = torch.randn(64, 64, device="flagos")
b = torch.randn(64, 64, device="flagos")
err = (a @ b).cpu() - (a.cpu() @ b.cpu())
assert err.abs().max().item() < 1e-3, err.abs().max().item()
props = torch.cuda.get_device_properties(0)
print(
    f"Decoupled DCU runtime OK: torch {torch.__version__} hip {torch.version.hip}, "
    f"{props.name} {props.gcnArchName} x{props.multi_processor_count}, "
    f"mm err {err.abs().max().item():.3g}"
)
PY

  # Legacy-mode smoke path (FLAGOS_DCU_VENDOR_CORE=1). It is the documented
  # rollback for anything the decoupled mode cannot express -- DTK-private
  # schemas such as aten::native_fuse_rmsnorm, whose wrappers live in the core
  # fork -- so it must not be allowed to rot. Two properties are checked:
  #
  #   1. Selecting legacy mode against a decoupled bundle fails fast with the
  #      mode-mismatch message, without touching torch/lib.
  #   2. A full legacy bundle selects the vendor core and computes cleanly.
  #
  if [[ "${FLAGOS_DCU_SKIP_LEGACY_SMOKE:-0}" != "1" ]]; then
    echo "Legacy-mode smoke: refusing a decoupled bundle"
    FLAGOS_DCU_VENDOR_CORE=1 python - <<'PY'
try:
    import torch_fl  # noqa: F401
except RuntimeError as exc:
    assert "bundled in decoupled mode" in str(exc), exc
    print(f"Legacy mode correctly refused the decoupled bundle: {exc}")
else:
    raise SystemExit(
        "::error::FLAGOS_DCU_VENDOR_CORE=1 silently accepted a decoupled bundle"
    )
PY

    legacy_root="$package_root"
    if [[ "$mode" == --installed ]]; then
      # Rebundle only a private copy. The legacy builder replaces lib_hygon
      # entirely and rewrites the plugin's RPATH, so preserve the installed wheel.
      legacy_root="$(mktemp -d "$RUNNER_TEMP/torch-fl-hygon-legacy.XXXXXX")"
      trap 'rm -rf -- "$legacy_root"' EXIT
      mkdir "$legacy_root/torch_fl"
      for component in "$package_root/torch_fl/"*; do
        if [[ "${component##*/}" != lib_hygon ]]; then
          cp -a --reflink=auto -- "$component" "$legacy_root/torch_fl/"
        fi
      done
    fi
    (
      cd "$legacy_root"
      export PYTHONPATH="$legacy_root${PYTHONPATH:+:$PYTHONPATH}"
      export FLAGOS_DCU_VENDOR_CORE=1
      echo "Legacy-mode smoke: full-core bundle"
      PYTHON="$(command -v python)" bash "$repo/scripts/vendor/bundle_hygon_libtorch.sh" \
        "$legacy_root/torch_fl"
      if [[ "$mode" == --installed ]]; then
        # Exercise the full-core rollback with its ordinary routing. The Native
        # Host precision manifest is specific to the decoupled wheel's libraries.
        export _TORCH_FL_BUILDING_NATIVE_HOST=1
        export FLAGOS_BACKEND_CONFIG="$repo/torch_fl/configs/backends_hygon.conf"
      fi
      python - <<'PY'
import hashlib
import importlib.util
from pathlib import Path

lib = Path(importlib.util.find_spec("torch").submodule_search_locations[0]) / "lib"
before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
          for path in lib.iterdir() if path.is_file()}
import torch_fl  # noqa: F401  (selects DTK's core without changing torch/lib)
import torch

from torch_fl.accelerator.hygon._dcu_libtorch_link import restore_original_libtorch

try:
    assert torch.version.hip, f"torch.version.hip not restored: {torch.version.hip!r}"
    a = torch.randn(64, 64, device="flagos")
    b = torch.randn(64, 64, device="flagos")
    err = (a @ b).cpu() - (a.cpu() @ b.cpu())
    assert err.abs().max().item() < 1e-3, err.abs().max().item()
    after = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
             for path in lib.iterdir() if path.is_file()}
    assert after == before, "DCU vendor-core import changed the installed torch/lib"
    print(
        f"Legacy DCU runtime OK: torch {torch.__version__} hip {torch.version.hip}, "
        f"mm err {err.abs().max().item():.3g}"
    )
finally:
    # Kept for older callers. The private facade leaves the installed wheel intact.
    restore_original_libtorch()
PY
    )
    python - <<'PY'
import importlib.util
import os
from pathlib import Path
import sys

lib = Path(importlib.util.find_spec("torch").submodule_search_locations[0]) / "lib"
links = sorted(entry.name for entry in os.scandir(lib) if entry.is_symlink())
if links or (lib / "_orig_backup").exists():
    print(f"::error::legacy smoke left {lib} modified: {links}")
    sys.exit(1)
print(f"Legacy smoke left the installed torch/lib unchanged: {lib}")
PY

    if [[ "$mode" == --inplace ]]; then
      echo "Restoring the decoupled bundle for the wheel"
      PYTHON="$(command -v python)" bash "$repo/scripts/vendor/bundle_hygon_libtorch.sh"
      python - <<'PY'
from pathlib import Path
import sys

bundle = Path("torch_fl/lib_hygon")
leaked = [
    name
    for name in ("libc10.so", "libtorch_cpu.so", "libtorch.so", "libtorch_python.so")
    if (bundle / name).exists()
]
if leaked or not (bundle / "libflagos_dtk_core_compat.so").is_file():
    print(f"::error::decoupled bundle not restored after the legacy smoke: {leaked}")
    sys.exit(1)
print("Decoupled bundle restored")
PY
    fi
  fi
fi

# --- Verify the FlagGems stack imports ---------------------------------------
# torch_fl is imported before flag_gems on purpose. It installs the torch.cuda
# shim that makes this box look like the CUDA-compatible device FlagGems expects;
# importing flag_gems first would resolve the vendor against a stock torch and
# pick the wrong backend.
#
# The assertions cover the three ways this provisioning can silently regress:
# the flagtree wheel failing to replace the deleted vendor triton, the hcu
# backend not being discoverable, and FlagGems falling back to a non-Hygon
# vendor. Each of those would otherwise surface as a confusing per-op failure
# deep inside the FlagGems test group.
if [[ "$mode" == --installed ]] || python -c "import torch_fl._C" 2>/dev/null; then
  python - <<'PY'
import torch_fl  # noqa: F401  -- must precede flag_gems; installs the torch.cuda shim

import triton
import triton.backends
import flag_gems

assert "hcu" in triton.backends.backends, sorted(triton.backends.backends)
assert flag_gems.vendor_name == "hygon", flag_gems.vendor_name
print(f"Triton: {triton.__version__} (backends: {sorted(triton.backends.backends)})")
print(f"FlagGems: {flag_gems.__version__} (vendor: {flag_gems.vendor_name})")
PY
fi

if [[ "$mode" == --inplace ]]; then
  rocm-smi
fi

python - <<'PY'
import os
from pathlib import Path
import sys
import torch

torch_path = Path(torch.__file__).resolve()
assert sys.executable.startswith("/"), sys.executable
assert torch.version.cuda is None, torch.version.cuda
assert "/opt/conda/" not in str(torch_path), torch_path
assert Path("torch_fl/lib/libtorch_fl.so").is_file()
print(f"Isolated Python: {sys.executable}")
print(f"CPU PyTorch: {torch.__version__}")
print(f"CPU torch path: {torch_path}")
print(f"DCU torch lib: {os.environ.get('FLAGOS_VENDOR_TORCH_LIB', '?')}")
PY
