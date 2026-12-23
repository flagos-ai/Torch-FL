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

"""Real import-order and activation checks for built accelerator environments."""

import importlib.util
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest


def _run(code, profile, *, autoload=None):
    env = os.environ.copy()
    env["FLAGOS_STARTUP_PROFILE"] = profile
    if autoload is not None:
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = autoload
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _require_torch():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("PyTorch and a built torch_fl are needed for subprocess tests")


def _build_accelerator():
    return _installed_platform_module()["build_accelerator"]()


def _require_torch_first_supported():
    if _accelerator_recorded_by_the_install() != "cuda":
        pytest.skip("Vendor libtorch overlays require torch_fl before torch")


def _entry_point_hooks():
    """Whether the wheel registers a ``torch.backends`` entry point for torch_fl.

    A fresh interpreter in this process's environment, because a package
    installed after this one started is invisible to the parent's
    ``importlib.metadata`` cache. Inspect the metadata directly so the probe
    leaves the backend unloaded.
    """
    probe = (
        "from importlib.metadata import entry_points\n"
        "print(any(ep.name == 'torch_fl' for ep in entry_points(group='torch.backends')))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        env={**os.environ, "PYTHONNOUSERSITE": "1"},
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip() == "True"


def _installed_platform_module():
    """The package's own ``_platform.py``, loaded without importing it.

    ``import torch_fl`` runs backend selection, which this test must observe
    rather than pre-empt, so the file is read by path. The package is the one
    ``import torch_fl`` would load -- the wheel's when it is installed, this
    checkout when it is not -- because a path relative to this file is not the
    contract group's package: it runs on a temporary copy of the tree.
    """
    _require_torch()
    spec = importlib.util.find_spec("torch_fl")
    assert spec is not None and spec.submodule_search_locations, (
        "torch_fl package is not installed"
    )
    return runpy.run_path(
        str(Path(next(iter(spec.submodule_search_locations))) / "_platform.py")
    )


def _entry_point_metadata_exists():
    """Whether ``importlib.metadata`` could answer for torch_fl at all.

    An installed distribution -- wheel, editable or egg-info -- registers one;
    a tree with none of them answers "no entry points" for every group, which is
    not the wheel-omits-the-hook case this guard is about.
    """
    from importlib.metadata import distributions

    return any(
        dist.metadata["Name"].replace("-", "_").lower() == "torch_fl"
        for dist in distributions()
    )


def _resolved(name):
    """``name`` in the platform table's vocabulary, or "" when it names nothing.

    Every accelerator reader here answers in its own spelling -- the build
    record carries the vendor setup.py chose (``apple``), ``FLAGOS_ACCELERATOR``
    carries what the build was told, and either may be a table id already.
    Resolving them here keeps every answer in the table's vocabulary.
    """
    if not name:
        return ""
    detector = _installed_platform_module()
    return detector["platform_for"](name)


def _accelerator_recorded_by_the_install():
    """The accelerator this install was built for, or "".

    The wheel's own record first. A tree that was never built for one has no
    record, and what setup.py was told (``FLAGOS_ACCELERATOR``) is what its
    next build will be.
    """
    _require_torch()
    return _resolved(_build_accelerator()) or _resolved(
        os.environ.get("FLAGOS_ACCELERATOR", "")
    )


def _require_declared_entry_point():
    """Skip an install that is not an accelerator wheel, and fail one without hook.

    Every accelerator wheel declares the ``torch.backends`` hook, MPS included
    (see ``test_backend_autoload_contract.py``); the MPS build keeps flagos off
    a bare ``import torch`` through ``TORCH_DEVICE_BACKEND_AUTOLOAD``, which the
    autoload group's cases pin.
    """
    if _entry_point_hooks():
        return
    if not _entry_point_metadata_exists():
        pytest.skip("this install is not a built wheel")
    accelerator = _accelerator_recorded_by_the_install()
    if not accelerator:
        # Nothing says what this install is: a source checkout that was never
        # built for an accelerator. The test is about that wheel, not this tree.
        pytest.skip("this install records no accelerator")
    pytest.fail(f"the {accelerator} wheel declares no torch.backends entry point")


def test_minimal_import_and_explicit_repeated_activation():
    _require_torch()
    _require_declared_entry_point()
    _run(
        """
import torch_fl
import torch
from importlib.metadata import entry_points

assert all(value == 'inactive' for value in
           torch_fl.optional_integration_status().values())
assert torch._C._get_privateuse1_backend_name() == 'flagos'
hooks = [ep for ep in entry_points(group='torch.backends')
         if ep.name == 'torch_fl']
assert len(hooks) == 1, hooks
hook = hooks[0].load()
hook()
hook()
assert torch._C._get_privateuse1_backend_name() == 'flagos'
torch.empty(1, device='flagos')
first_status = torch_fl.activate_optional_integrations('ddp', strict=False)['ddp']
first = torch.nn.parallel.DistributedDataParallel.__init__
second_status = torch_fl.activate_optional_integrations('ddp', strict=False)['ddp']
assert torch.nn.parallel.DistributedDataParallel.__init__ is first
assert second_status == first_status
assert first_status == 'active' or first_status.startswith('failed:'), first_status
""",
        "minimal",
    )


@pytest.mark.parametrize("profile", ["full", "minimal"])
@pytest.mark.parametrize(
    "torch_first", [False, True], ids=["torch_fl-first", "torch-first"]
)
def test_import_order_and_startup_profile(profile, torch_first):
    _require_torch()
    _require_declared_entry_point()
    if torch_first and _accelerator_recorded_by_the_install() not in ("cuda", "mps"):
        build = _installed_platform_module()["build_info"]()
        if build.platform != "metax" or not build.native_hosts:
            pytest.skip("Vendor libtorch overlays require torch_fl before torch")

    imports = (
        "import torch\n"
        "import sys\n"
        "assert 'torch_fl' not in sys.modules\n"
        "import torch_fl\n"
        if torch_first
        else "import torch_fl\nimport torch\n"
    )
    _run(
        imports
        + """
import os
status = torch_fl.optional_integration_status()
if os.environ['FLAGOS_STARTUP_PROFILE'] == 'minimal':
    assert all(value == 'inactive' for value in status.values()), status
else:
    for name in ('ddp', 'parallel_comm'):
        assert status[name] == 'active' or status[name].startswith('failed:'), status

assert torch.flagos is torch_fl.flagos
assert torch._C._get_privateuse1_backend_name() == 'flagos'
assert torch.device('flagos').type == 'flagos'
assert isinstance(torch_fl.get_registered_ops(), list)
assert isinstance(torch_fl.is_flaggems_enabled(), bool)
torch.flagos.init()
torch.flagos.init()
assert torch.empty(1, device='flagos').device.type == 'flagos'
assert torch_fl.optional_integration_status() == status
""",
        profile,
        autoload="0",
    )


def test_bare_torch_autoloads_in_fresh_compile_worker_on_cuda():
    _require_torch_first_supported()
    if os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD", "1") != "1":
        pytest.skip("This CI image disables all torch.backends entry points")
    _run(
        """
import sys
import torch
import triton

assert 'torch_fl' in sys.modules
assert torch._C._get_privateuse1_backend_name() == 'flagos'
assert torch.device('flagos').type == 'flagos'
assert hasattr(torch, 'flagos')
assert torch.flagos.is_available()
from torch_fl._autoload import init
init()
init()
assert torch._C._get_privateuse1_backend_name() == 'flagos'
""",
        "full",
        autoload="1",
    )


def test_nvidia_lazy_native_host_without_visible_devices(monkeypatch):
    _require_torch()
    if not _installed_platform_module()["build_info"]().uses_nvidia_sdk:
        pytest.skip("requires an NVIDIA SDK Native Host build")
    _require_declared_entry_point()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("FLAGOS_NVIDIA_LAZY_INIT", "1")
    _run(
        """
import sys
import torch

assert torch._C._get_privateuse1_backend_name() == "flagos"
assert not torch.flagos.is_available()
assert not torch.accelerator.is_available()
assert "flag_gems" not in sys.modules
assert (torch.tensor([1.0]) + 2).item() == 3
""",
        "full",
        autoload="1",
    )


@pytest.mark.parametrize(
    "first_use",
    [
        "factory",
        "alias",
        "transfer",
        "aten",
        "strided",
        "audit",
        "threads",
        "compile",
        "properties",
        "gems",
    ],
)
def test_nvidia_lazy_native_host_first_use(monkeypatch, first_use):
    _require_torch()
    if not _installed_platform_module()["build_info"]().uses_nvidia_sdk:
        pytest.skip("requires an NVIDIA SDK Native Host build")
    _require_declared_entry_point()
    monkeypatch.setenv("FLAGOS_NVIDIA_LAZY_INIT", "1")
    monkeypatch.setenv("FLAGOS_ALIAS_CUDA", "1")
    monkeypatch.setenv("FLAGOS_ALIAS_CUDA_FACTORIES", "1")
    monkeypatch.setenv("FLAGOS_DISABLE_CPU_FALLBACK", "1")
    if first_use in ("compile", "gems", "properties"):
        monkeypatch.setenv("FLAGOS_NVIDIA_NATIVE_RUNTIME", "1")
    _run(
        f"mode = {first_use!r}\n"
        """
import sys
import torch

assert torch._C._get_privateuse1_backend_name() == "flagos"
torch_fl = sys.modules["torch_fl"]
source = torch.tensor([1., 2.]) + 1
assert source.device.type == "cpu"
assert "flag_gems" not in sys.modules

if mode == "threads":
    import threading
    from concurrent.futures import ThreadPoolExecutor
    barrier = threading.Barrier(4)
    def transfer(_):
        barrier.wait(timeout=30)
        return source.to("flagos:0")
    with ThreadPoolExecutor(max_workers=4) as pool:
        tensors = list(pool.map(transfer, range(4)))
elif mode == "compile":
    assert torch.cuda.is_available() and torch.cuda.device_count() > 0
    assert "flag_gems" not in sys.modules
    fn = torch.compile(lambda x: x + 1, fullgraph=True)
    tensors = [fn(source.to("flagos:0"))]
    assert tensors[0].cpu().tolist() == [3., 4.]
elif mode == "aten":
    tensors = [torch.ops.aten.empty.memory_format([2], device=torch.device("flagos:0"))]
elif mode == "strided":
    tensors = [torch.ops.aten.empty_strided([2], [2], device=torch.device("flagos:0"))]
elif mode in ("factory", "alias"):
    tensors = [torch.empty(2, device="cuda:0" if mode == "alias" else "flagos:0")]
elif mode in ("properties", "gems"):
    if mode == "properties":
        props = torch.flagos.get_device_properties(0)
        assert isinstance(props.name, str) and props.name
        assert props.multi_processor_count > 0
        assert props.total_memory > 0
        assert props.major > 0
        assert "flag_gems" not in sys.modules
    import flag_gems
    tensors = [source.to("flagos:0")]
else:
    if mode == "audit":
        torch_fl.native_host.audit()
        assert "flag_gems" in sys.modules
    tensors = [source.to("flagos:0")]

assert "flag_gems" in sys.modules
assert not torch.ops.flagos.cpu_fallback_allowed()
torch_fl.native_host.audit()
for tensor in tensors:
    assert tensor.device == torch.device("flagos:0")
    tensor.fill_(2)
    assert (tensor * 3 + 1).cpu().tolist() == [7., 7.]
with open("/proc/self/maps", encoding="utf-8") as maps:
    assert "libtorch_cuda.so" not in maps.read()
""",
        "full",
        autoload="1",
    )


def test_foreign_privateuse1_plugin_has_actionable_diagnostic_on_cuda():
    _require_torch_first_supported()
    _run(
        """
import sys
import torch

torch.utils.rename_privateuse1_backend('foreign')
try:
    import torch_fl
except RuntimeError as error:
    message = str(error)
    assert "PrivateUse1 is already claimed by the 'foreign' backend" in message
    assert 'TORCH_DEVICE_BACKEND_AUTOLOAD=0' in message
    assert 'torch_fl._C' not in sys.modules
else:
    raise AssertionError('torch_fl claimed a foreign PrivateUse1 backend')
""",
        "minimal",
        autoload="0",
    )


def _require_mps():
    if _accelerator_recorded_by_the_install() != "mps":
        pytest.skip("This check needs an MPS build")


def test_mps_minimal_add_runs_clean():
    """The smallest native MPS op there is: one add, no compiled matmul.

    A fresh process has to reach the device, build a queue and encode one graph
    without dying. That is the ground the whole backend stands on, and it is
    the one part of this file that is a contract rather than a probe: it runs
    on every MPS lane so a bring-up regression fails here, next to the device
    and queue code, instead of inside an operator suite.
    """
    _require_mps()
    env = os.environ.copy()
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch, torch_fl\n"
            "torch_fl.flagos.init()\n"
            "dev = torch.device('flagos', 0)\n"
            "a = torch.randn(4, device=dev)\n"
            "b = torch.randn(4, device=dev)\n"
            "assert (a + b).shape == (4,)\n"
            "torch_fl._C._synchronize()\n",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_mps_allocator_shutdown_survives_persistent_test_tensors():
    """Leaving test tensors alive must not turn a clean suite into exit 134."""
    _require_mps()
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch, torch_fl\n"
            "a = torch.arange(12, dtype=torch.float32, device='mps')\n"
            "b = torch.empty(3, 4, device='flagos')\n"
            "b.copy_(a.reshape(3, 4))\n"
            "assert torch.equal(b.cpu(), a.reshape(3, 4).cpu())\n"
            "raise SystemExit(0)\n",
        ],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
