# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the eager and traced launch paths without accelerator dependencies."""

from pathlib import Path
import importlib.util
import sys
from types import ModuleType

import torch


def test_compile_does_not_populate_eager_launch_cache(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "torch_fl/compat/flaggems"
    spec = importlib.util.spec_from_file_location(
        "klx_capture", path / "kunlunxin_addmm.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    patch = module.patch_addmm
    gems = ModuleType("flag_gems")
    monkeypatch.setitem(sys.modules, "flag_gems", gems)
    patch()

    class Entry:
        def __init__(self):
            self.calls = 0

        def _first_run(self, x, *, scale):
            return x * scale

        def run(self, x, *, scale):
            self.calls += 1
            return self._first_run(x, scale=scale)

    entry = Entry()
    gems.addmm_kernel = entry
    exec("def addmm(x): return addmm_kernel.run(x, scale=2)", gems.__dict__)
    patch()
    run = entry.run
    patch()
    assert entry.run is run
    compiled = torch.compile(gems.addmm, backend="eager", fullgraph=True)
    for rows in (2, 6, 2):
        x = torch.arange(rows * 4).reshape(rows, 4)
        torch.testing.assert_close(compiled(x), 2 * x)
    assert entry.calls == 0
    torch.testing.assert_close(gems.addmm(x), 2 * x)
    assert entry.calls == 1


def test_vendor_import_completes_after_recursive_device_init(monkeypatch):
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[2] / "torch_fl/compat/flaggems"
    package = ModuleType("klx")
    package._env = SimpleNamespace(set_foreign=lambda *_: None)
    package._vendor = SimpleNamespace(validate_explicit=lambda v: v)
    monkeypatch.setitem(sys.modules, "klx", package)
    shim = ModuleType("torch_fl.accelerator.kunlunxin._klx_compat")
    shim.install_klx_cuda_shim = lambda: None
    shim.patch_klx_flag_gems_device_name = lambda: None
    shim.restore_klx_torch_randperm = lambda: None
    monkeypatch.setitem(sys.modules, shim.__name__, shim)

    def load(name):
        spec = importlib.util.spec_from_file_location(
            "klx.compat.flaggems." + name, root / (name + ".py")
        )
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        return module

    gems = ModuleType("flag_gems")
    monkeypatch.setitem(sys.modules, "flag_gems", gems)
    wrapper = load("kunlunxin_addmm")
    runtime = load("runtime")
    # Device setup may run while flag_gems still has no vendor override.
    wrapper.patch_addmm()
    gems.addmm_kernel = SimpleNamespace(run=lambda: "eager", _first_run=lambda: "trace")
    exec("def addmm(): return addmm_kernel.run()", gems.__dict__)
    runtime.configure_vendor("kunlunxin", None)
    assert gems.addmm() == "eager"
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert gems.addmm() == "trace"
