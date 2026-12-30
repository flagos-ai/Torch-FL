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
cd "$package_root"
export PYTHONPATH="$package_root${PYTHONPATH:+:$PYTHONPATH}"

# Check the build record before importing the extension.
"${PYTHON:-python}" - <<'PY'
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

# Check the same CPU-only contract for installed and in-place builds.
"${PYTHON:-python}" - <<'PY'
from pathlib import Path
for name in ("libtorch*.so*", "libc10*.so*"):
    leaked = [p for p in Path("torch_fl").rglob(name) if not p.name.startswith(("libtorch_fl.", "libtorch_bindings."))]
    assert not leaked, leaked
import torch_fl
import torch

assert torch.__version__.endswith("+cpu"), torch.__version__
assert torch_fl.flagos.is_available()
for op in ("aten::mm", "aten::add.Tensor", "aten::_softmax", "aten::bmm"):
    assert torch._C._dispatch_has_kernel_for_dispatch_key(op, "PrivateUse1"), op
a = torch.randn(64, 64, device="flagos")
b = torch.randn(64, 64, device="flagos")
err = (a @ b).cpu() - (a.cpu() @ b.cpu())
assert err.abs().max().item() < 1e-3, err.abs().max().item()
PY
