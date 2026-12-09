#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
case "${1:-}" in
  --devices)
    if [[ ! -c /dev/alixpu_ppu0 ]]; then
      echo "::error::PPU device node /dev/alixpu_ppu0 is unavailable"
      exit 1
    fi
    if command -v ppu-smi >/dev/null 2>&1; then
      ppu-smi
    elif command -v nvidia-smi >/dev/null 2>&1; then
      nvidia-smi
    else
      echo "::error::Neither ppu-smi nor nvidia-smi is available in the PPU runtime"
      exit 1
    fi
    if [[ "${FLAGCICD_NATIVE_HOST_DEFAULT:-0}" == 1 ]]; then
      python "$repo/.github/scripts/run_thead_integration_groups.py" --check-runner-devices
    fi
    exit ;;
  --inplace) package_root="$repo" ;;
  --installed) package_root="${RUNNER_TEMP:?}/torch-fl-native-host-install" ;;
  *) echo "Usage: $0 --devices|--inplace|--installed" >&2; exit 2 ;;
esac
cd "$package_root"
export PYTHONPATH="$package_root${PYTHONPATH:+:$PYTHONPATH}"

# Verify the wheel's runtime without modifying the official CPU Torch package.
python - <<'PY'
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

lib = Path(importlib.util.find_spec("torch").submodule_search_locations[0]) / "lib"

def library_hashes():
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in lib.iterdir()
        if path.is_file()
    }


before = library_hashes()
import torch_fl  # noqa: F401
import flag_gems
import triton
import triton.backends

venv = sys.prefix
assert str(Path(triton.__file__).resolve()).startswith(venv), triton.__file__
assert "ppu" in triton.backends.backends, list(triton.backends.backends)
assert str(Path(flag_gems.__file__).resolve()).startswith(venv), flag_gems.__file__

vendor = flag_gems.runtime.backend.device_finder.DeviceDetector()._get_vendor_from_env()
assert vendor == "thead", f"flag_gems selected vendor {vendor!r}; PPU_SDK={os.environ.get('PPU_SDK')!r}"

assert library_hashes() == before, "PPU import changed the installed torch/lib"

import torch_fl._env as _env
from torch_fl import _build_config

kernels = _env.build_kernels()
conf = torch_fl.backend_config_path()
assert "boxing" not in kernels, kernels
assert conf.endswith("backends_thead.conf"), conf
assert "flaggems" in kernels, kernels
if os.environ.get("FLAGCICD_NATIVE_HOST_DEFAULT") == "1":
    assert _build_config.NATIVE_HOSTS
    assert _build_config.NATIVE_HOST_STRICT_ROUTES is False
    devices = torch_fl.flagos.device_count()
    assert devices >= 2, f"T-Head multi-device tests require two visible devices, found {devices}"
print(f"triton (FlagTree): {triton.__version__} -> {triton.__file__}")
print(f"triton backends: {sorted(triton.backends.backends)}")
print(f"flag_gems: {flag_gems.__version__} -> {flag_gems.__file__}")
print(f"flag_gems vendor: {vendor}")
PY
