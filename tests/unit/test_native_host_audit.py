# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import hashlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

PATH = Path(__file__).resolve().parents[2] / "torch_fl/native_host/load.py"
SPEC = importlib.util.spec_from_file_location("native_host_loader", PATH)
loader = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(loader)


@pytest.mark.parametrize("prepare_hook", [False, True])
def test_native_startup_prepares_platform_and_launcher_before_device_init(
    tmp_path, monkeypatch, prepare_hook
):
    path = PATH.with_name("__init__.py")
    spec = importlib.util.spec_from_file_location("native_startup_fixture", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    module.__file__ = str(tmp_path / "__init__.py")
    (tmp_path / "_generated").mkdir()
    (tmp_path / "_generated/manifest.json").write_text("{}")
    monkeypatch.delenv("_TORCH_FL_BUILDING_NATIVE_HOST", raising=False)
    calls = []
    backend = ModuleType(spec.name + ".backend")
    adapter = SimpleNamespace(
        prepare_runtime=lambda: None, initialize_runtime=lambda: None
    )
    if prepare_hook:
        adapter.prepare_runtime = lambda: calls.append("compat")
    backend.get_backend = lambda name: adapter

    def install(package):
        assert calls == (["compat"] if prepare_hook else [])
        calls.append("launcher")

    def initialize():
        assert calls[-1] == "launcher"
        calls.append("device")

    if prepare_hook:
        adapter.initialize_runtime = initialize

    class Hosts:
        def __init__(self, path):
            assert calls[-1] == ("device" if prepare_hook else "launcher")
            calls.append("hosts")

        def activate(self):
            calls.append("activate")

    load = ModuleType(spec.name + ".load")
    load.install_launcher = install
    load.Hosts = Hosts
    vendor = ModuleType(spec.name + ".vendor")
    vendor.activate = lambda: calls.append("vendor")
    torch_fl = ModuleType("torch_fl")
    torch_fl._build_config = SimpleNamespace(
        ACCELERATOR="ascend", NATIVE_HOSTS=True, KERNELS=("flaggems",)
    )
    torch_fl.flagos = SimpleNamespace(init=initialize)
    for name, value in (
        (backend.__name__, backend),
        (load.__name__, load),
        (vendor.__name__, vendor),
        ("torch_fl", torch_fl),
    ):
        monkeypatch.setitem(sys.modules, name, value)
    module._bootstrap_launcher()
    module._activate()
    expected = ["launcher", "hosts", "activate", "vendor"]
    assert calls == (
        ["compat", "launcher", "device", *expected[1:]] if prepare_hook else expected
    )


@pytest.mark.parametrize("major", [0, 8, 9])
def test_pointwise_helpers_use_published_vendor_capability(monkeypatch, major):
    calls = []
    device_info = ModuleType("flag_gems.utils.device_info")

    def capability():
        calls.append("published")
        return major, 0

    device_info.get_device_capability = capability
    for name in ("flag_gems", "flag_gems.utils"):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, device_info.__name__, device_info)
    functions = [object() for _ in range(5)]
    modules = {
        "flag_gems.utils.shape_utils": SimpleNamespace(
            heuristics_for_tile_size=functions[0],
            heuristics_for_num_warps=functions[1],
            stride_order=functions[2],
        ),
        "flag_gems.utils.pointwise_dynamic": SimpleNamespace(
            _balanced_grid_partition=functions[3],
            _tensor_inputs_all_complex=functions[4],
        ),
    }
    assert loader._pointwise_helpers(modules) == (*functions, major)
    assert calls == ["published"]


def test_unrelated_application_compiler_is_not_blocked():
    before = list(loader._native_commands)
    loader.audit_native_compilers("subprocess.Popen", ("gcc", ["gcc", "application.c"]))
    assert loader._native_commands == before


def test_flaggems_native_compiler_is_blocked_but_device_assembler_is_allowed():
    namespace = {"audit": loader.audit_native_compilers}
    exec(
        compile(
            "def call(command):\n    audit('subprocess.Popen', (command[0], command))\n",
            "/installed/flag_gems/utils/compiler.py",
            "exec",
        ),
        namespace,
    )
    with pytest.raises(RuntimeError, match="runtime native compilation is forbidden"):
        namespace["call"](["/usr/bin/g++", "launcher.cc"])
    namespace["call"](["/usr/local/cuda/bin/ptxas", "kernel.ptx"])
    assert loader._native_commands[-1] == ["/usr/local/cuda/bin/ptxas", "kernel.ptx"]


def test_launcher_rejects_kernel_without_flaggems_provenance():
    source = SimpleNamespace(fn=object())
    with pytest.raises(RuntimeError, match="no admitted FlagGems source"):
        loader.kernel_launcher(source, SimpleNamespace(name="foreign_kernel"))


def test_launcher_rejects_source_changed_after_admission(monkeypatch):
    function = SimpleNamespace(src="changed source")
    monkeypatch.setitem(
        loader._admitted_kernels,
        id(function),
        {"jit_sha256": hashlib.sha256(b"original source").hexdigest()},
    )
    with pytest.raises(RuntimeError, match="JIT source changed after admission"):
        loader.kernel_launcher(
            SimpleNamespace(fn=function), SimpleNamespace(name="changed_kernel")
        )


def test_admits_only_recorded_indexed_reduction_kernels(tmp_path, monkeypatch):
    source = tmp_path / loader.COMPAT_REDUCTIONS_SOURCE
    source.parent.mkdir(parents=True)
    kernel_names = ("_copy_flat", "_select_positions", "_gather_winners", "other")
    definitions = "\n".join(f"def {name}(): pass" for name in kernel_names)
    source.write_text(definitions)
    module = ModuleType("torch_fl.compat.flaggems.reductions")
    exec(compile(definitions, str(source), "exec"), vars(module))
    for name in kernel_names:
        setattr(module, name, SimpleNamespace(fn=getattr(module, name), src=name))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(loader, "_admitted_kernels", {})
    monkeypatch.setattr(loader, "_launched_kernels", {})
    monkeypatch.setattr(
        loader, "_launcher_module", SimpleNamespace(Launcher=lambda src, _: src)
    )
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    hosts = loader.Hosts.__new__(loader.Hosts)
    hosts.manifest = {"compat_reductions_sha256": digest}
    hosts.provenance = []
    hosts._admit_compat_reductions(tmp_path)

    launch = SimpleNamespace(fn=module._select_positions)
    metadata = SimpleNamespace(name="_select_positions")
    assert loader.kernel_launcher(launch, metadata) is launch
    assert loader._launched_kernels[metadata.name]["sha256"] == digest
    with pytest.raises(RuntimeError, match="no admitted FlagGems source"):
        loader.kernel_launcher(SimpleNamespace(fn=module.other), metadata)
    source.write_text(definitions + "\n# changed")
    with pytest.raises(RuntimeError, match="indexed reduction source changed"):
        hosts._admit_compat_reductions(tmp_path)


@pytest.mark.parametrize("method", ["_make_launchers", "_coordinate_descent_tuning"])
def test_inductor_launcher_admits_only_its_generated_kernel(monkeypatch, method):
    metadata = SimpleNamespace(name="inductor_kernel")

    class Autotuner:
        custom_kernel = False

        def _make_launchers(self, source):
            return loader.kernel_launcher(source, metadata)

        _coordinate_descent_tuning = _make_launchers

    module_name = "torch._inductor.runtime.triton_heuristics"
    monkeypatch.setitem(
        sys.modules, module_name, SimpleNamespace(CachingAutotuner=Autotuner)
    )
    monkeypatch.setattr(
        loader, "_launcher_module", SimpleNamespace(Launcher=lambda src, _: src)
    )
    loader.bind_inductor_launcher()
    wrapped = getattr(Autotuner, method)
    loader.bind_inductor_launcher()
    assert getattr(Autotuner, method) is wrapped

    tuner = Autotuner()
    tuner.fn = SimpleNamespace(src="changed source")
    source = SimpleNamespace(fn=tuner.fn)
    bind = getattr(tuner, method)
    assert bind(source) is source
    with pytest.raises(RuntimeError, match="no admitted FlagGems source"):
        bind(SimpleNamespace(fn=object()))
    with pytest.raises(RuntimeError, match="no admitted FlagGems source"):
        loader.kernel_launcher(source, metadata)

    tuner.custom_kernel = True
    with pytest.raises(RuntimeError, match="no admitted FlagGems source"):
        bind(source)

    tuner.custom_kernel = False
    monkeypatch.setitem(
        loader._admitted_kernels,
        id(tuner.fn),
        {"jit_sha256": hashlib.sha256(b"original source").hexdigest()},
    )
    with pytest.raises(RuntimeError, match="JIT source changed after admission"):
        bind(source)
