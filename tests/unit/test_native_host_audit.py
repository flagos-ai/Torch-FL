# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import hashlib
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace

import pytest

PATH = Path(__file__).resolve().parents[2] / "torch_fl/native_host/load.py"
SPEC = importlib.util.spec_from_file_location("native_host_loader", PATH)
loader = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(loader)


@pytest.mark.parametrize("prepare_hook", [False, True])
@pytest.mark.parametrize("device_count", [0, 1])
@pytest.mark.parametrize("accelerator", ["ascend", "nvidia"])
def test_native_startup_prepares_platform_and_launcher_before_device_init(
    tmp_path, monkeypatch, prepare_hook, device_count, accelerator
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

    def register(name, *, device_types):
        return device_types

    torch = SimpleNamespace(
        library=SimpleNamespace(custom_op=register),
        _C=SimpleNamespace(_get_privateuse1_backend_name=lambda: "flagos"),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    cann = importlib.util.spec_from_file_location(
        "torch_fl._cann_version", PATH.parents[1] / "_cann_version.py"
    )
    api = importlib.util.module_from_spec(cann)
    cann.loader.exec_module(api)
    monkeypatch.setitem(sys.modules, cann.name, api)

    class Hosts:
        def __init__(self, path):
            device = torch.library.custom_op(
                "flag_gems::_dyn_quant_matmul_4bit_ascend", device_types="npu"
            )
            assert device == ("flagos" if accelerator == "ascend" else "npu")
            assert calls[-1] == ("device" if prepare_hook else "launcher")
            calls.append("hosts")

        def activate(self):
            assert torch.library.custom_op is register
            calls.append("activate")

    load = ModuleType(spec.name + ".load")
    load.install_launcher = install
    load.Hosts = Hosts
    vendor = ModuleType(spec.name + ".vendor")
    vendor.activate = lambda: calls.append("vendor")
    torch_fl = ModuleType("torch_fl")
    torch_fl._build_config = SimpleNamespace(
        ACCELERATOR=accelerator, NATIVE_HOSTS=True, KERNELS=("flaggems",)
    )
    torch_fl.flagos = SimpleNamespace(
        init=initialize, device_count=lambda: device_count
    )
    for name, value in (
        (backend.__name__, backend),
        (load.__name__, load),
        (vendor.__name__, vendor),
        ("torch_fl", torch_fl),
    ):
        monkeypatch.setitem(sys.modules, name, value)
    module._bootstrap_launcher()
    module._activate()
    if device_count == 0:
        assert calls == (["compat", "launcher"] if prepare_hook else ["launcher"])
        return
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


def test_native_case_selects_the_torch_core_before_importing_torch(
    tmp_path, monkeypatch
):
    package = tmp_path / "torch_fl"
    package.mkdir()
    (package / "__init__.py").write_text(
        "import sys\n"
        "from types import SimpleNamespace\n"
        "assert 'torch' not in sys.modules\n"
        "_build_config = SimpleNamespace(NATIVE_HOSTS=True)\n"
        "native_host = SimpleNamespace(_model_runtime=object)\n"
    )
    (tmp_path / "torch.py").write_text(
        "import sys\n"
        "from types import SimpleNamespace\n"
        "assert 'torch_fl' in sys.modules\n"
        "calls = []\n"
        "ops = SimpleNamespace(flagos=SimpleNamespace(strict_host_routes=calls.append))\n"
    )
    case = tmp_path / "case.py"
    case.write_text(
        "def check():\n    import torch\n    assert torch.calls == [True]\n"
    )
    monkeypatch.setitem(
        sys.modules, "torch_fl", SimpleNamespace(__file__=str(package / "__init__.py"))
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.delenv("RUNNER_TEMP", raising=False)
    helper = PATH.parents[2] / "tests/integration/common/_native_host.py"
    runpy.run_path(str(helper))["run_native_host_case"](
        runpy.run_path(str(case))["check"], None
    )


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


def _mock_flaggems_runtime(monkeypatch, kernel_interface):
    monkeypatch.setitem(
        sys.modules, "triton", SimpleNamespace(KernelInterface=kernel_interface)
    )
    monkeypatch.setitem(
        sys.modules, "flag_gems.runtime", SimpleNamespace(torch_device_fn=object())
    )


def test_native_indexed_reduction_admits_only_the_bound_kernel(tmp_path, monkeypatch):
    class Kernel:
        def __init__(self):
            self.jit_function = SimpleNamespace(
                __name__="_select_positions", fn=object(), src="reduction source"
            )

    _mock_flaggems_runtime(monkeypatch, Kernel)
    source = tmp_path / "reductions.py"
    source.write_text("packaged reduction source")
    monkeypatch.setattr(loader.inspect, "getsourcefile", lambda _: str(source))
    monkeypatch.setattr(loader, "_admitted_kernels", {})
    monkeypatch.setattr(loader, "_verified_singleton_tuner", lambda: False)
    kernel = Kernel()
    reductions = SimpleNamespace(__file__=str(source), _select_positions=kernel)
    hosts = SimpleNamespace(
        objects={},
        generated_kernel_sources={},
        originals={loader._INDEXED_REDUCTIONS: reductions},
        compatibility_sources={},
        LibEntry=Kernel,
        manifest={"backend": {"vendor": "thead"}},
        backend=SimpleNamespace(),
        provenance=[],
        runtime=SimpleNamespace(KernelEntry=lambda published, *_args, **_kw: published),
    )

    assert loader.Hosts.resolve(hosts, kernel) is kernel
    assert loader._admitted_kernels[id(kernel.jit_function)]["source"] == str(source)
    with pytest.raises(RuntimeError, match="device kernel is not from FlagGems"):
        loader.Hosts.resolve(hosts, Kernel())


@pytest.mark.parametrize("native", [False, True])
def test_hygon_flash_forward_binds_the_published_host(monkeypatch, native):
    from unittest.mock import Mock

    published = Mock(return_value=(Mock(),))
    compiled = Mock(return_value=(Mock(),))
    hosts = SimpleNamespace(resolve=Mock(return_value=compiled)) if native else None
    monkeypatch.setitem(
        sys.modules, "flag_gems", SimpleNamespace(_flash_attention_forward=published)
    )
    monkeypatch.setitem(
        sys.modules, "torch_fl.native_host", SimpleNamespace(_hosts=hosts)
    )
    path = PATH.parents[1] / "accelerator/hygon/_attention.py"
    forward = runpy.run_path(str(path))["flash_forward"]
    inputs = [Mock() for _ in range(3)]
    packed = [x.transpose.return_value.contiguous.return_value for x in inputs]
    packed[0].size.return_value = 64
    result = forward(*inputs, False)
    target = compiled if native else published
    if native:
        hosts.resolve.assert_called_once_with(published)
        published.assert_not_called()
    target.assert_called_once_with(*packed, None, None, 64, 64, 0.0, False, False)
    assert result is target.return_value[0].transpose.return_value


def test_native_index_add_uses_the_staged_overloads(monkeypatch):
    _mock_flaggems_runtime(monkeypatch, type("Kernel", (), {}))

    class IndexAddFunction:
        pass

    class CompiledIndexAdd:
        pass

    IndexAddFunction.__module__ = "flag_gems.ops.index_add"
    provider = SimpleNamespace(IndexAddFunction=IndexAddFunction)
    compiled = SimpleNamespace(IndexAddFunction=CompiledIndexAdd)
    rank_two = SimpleNamespace(_index_add_wrapper=object())
    hosts = loader.Hosts.__new__(loader.Hosts)
    hosts.objects = {}
    hosts.padding_ranks = hosts.index_copy_ranks = {}
    hosts.gather_ranks = {}
    hosts.nonzero_ranks = {}
    hosts.index_ranks = {}
    hosts.index_add_ranks = {"2": "rank_two"}
    hosts.originals = {IndexAddFunction.__module__: provider}
    hosts.modules = {IndexAddFunction.__module__: compiled, "rank_two": rank_two}
    original = IndexAddFunction()
    original.pid = 1
    original.overloads = {}

    resolved = hosts.resolve(original)
    assert isinstance(resolved, CompiledIndexAdd)
    assert resolved.pid == original.pid
    assert resolved.overloads == {"2": rank_two._index_add_wrapper}


def test_native_index_put_binds_only_staged_broadcast_signatures(monkeypatch):
    _mock_flaggems_runtime(monkeypatch, type("Kernel", (), {}))
    module = "flag_gems.ops.index_put"
    source = type("IndexPutFunction", (), {"__module__": module})
    compiled = type("CompiledIndexPut", (), {})
    keys = (
        "inp_rank_3_indices_len_2_index_rank_2",
        "inp_rank_3_indices_len_1_index_rank_1",
    )
    wrappers = {key: object() for key in keys}
    functions = {f"_index_put_wrapper_{k}": v for k, v in wrappers.items()}
    hosts = loader.Hosts.__new__(loader.Hosts)
    hosts.objects = {}
    hosts.gather_ranks = hosts.padding_ranks = {}
    hosts.index_copy_ranks = hosts.index_add_ranks = {}
    hosts.scatter_ranks = hosts.scatter_add_ranks = {}
    hosts.nonzero_ranks = hosts.index_ranks = {}
    hosts.index_put_ranks = {"3": "rank_three"}
    hosts.originals = {module: SimpleNamespace(IndexPutFunction=source)}
    hosts.modules = {
        module: SimpleNamespace(IndexPutFunction=compiled),
        "rank_three": SimpleNamespace(**functions, _index_put_wrapper_extra=object()),
    }
    hosts.manifest = {"modules": {"rank_three": {"functions": list(functions)}}}
    original = source()
    original.overloads = {"obsolete": object()}
    resolved = hosts.resolve(original)
    assert isinstance(resolved, compiled)
    assert resolved.overloads == wrappers


@pytest.mark.parametrize(
    "module,family,rank",
    [
        ("flag_gems.ops.scatter", "scatter", "3"),
        ("flag_gems.ops.scatter_add", "scatter_add", "3"),
        ("_hygon.ops.scatter", "hygon_scatter", "1"),
        ("flag_gems.runtime.backend._hygon.ops.scatter", "hygon_scatter", "1"),
    ],
)
def test_native_scatter_binds_the_staged_rank(monkeypatch, module, family, rank):
    _mock_flaggems_runtime(monkeypatch, type("Kernel", (), {}))

    source = type("ScatterFunction", (), {"__module__": module})
    compiled = type("CompiledScatter", (), {})
    wrapper = object()
    hosts = loader.Hosts.__new__(loader.Hosts)
    hosts.objects = {}
    hosts.gather_ranks = {}
    hosts.nonzero_ranks = {}
    hosts.index_ranks = {}
    hosts.padding_ranks = {}
    hosts.index_copy_ranks = {}
    hosts.index_add_ranks = {}
    hosts.index_put_ranks = {}
    hosts.scatter_ranks = {"1": "generic"}
    hosts.hygon_scatter_ranks = {}
    hosts.scatter_add_ranks = {}
    setattr(hosts, f"{family}_ranks", {rank: "selected"})
    hosts.originals = {
        "flag_gems.ops.scatter": SimpleNamespace(ScatterFunction=object()),
        module: SimpleNamespace(ScatterFunction=source),
    }
    wrapper_name = f"_{family.removeprefix('hygon_')}_wrapper"
    hosts.modules = {
        module: SimpleNamespace(ScatterFunction=compiled),
        "generic": SimpleNamespace(_scatter_wrapper=object()),
        "selected": SimpleNamespace(**{wrapper_name: wrapper}),
    }
    original = source()
    original.overloads = {rank: object()}

    resolved = hosts.resolve(original)
    assert isinstance(resolved, compiled)
    assert resolved.overloads == {rank: wrapper}
    assert original.overloads[rank] is not wrapper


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


def test_activation_uses_loaded_ops_without_parent_attribute(monkeypatch):
    gems = ModuleType("flag_gems")
    gems.__path__ = []
    ops = ModuleType("flag_gems.ops")
    ops.add = object()
    torch = SimpleNamespace(
        __version__="2.10.0+cpu", _C=SimpleNamespace(_has_cuda=False)
    )
    package = SimpleNamespace(_build_config=SimpleNamespace(KERNELS=("flaggems",)))
    for name, module in (
        ("torch", torch),
        ("torch_fl", package),
        ("flag_gems", gems),
        ("flag_gems.ops", ops),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    compiled = object()
    hosts = SimpleNamespace(
        manifest={"torch": torch.__version__, "ops": {"add": ()}},
        originals={},
        compatibility_ops={},
        op=lambda name: compiled,
    )
    loader.Hosts.activate(hosts)
    assert gems.add is ops.add is compiled
