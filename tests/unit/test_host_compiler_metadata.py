# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify compiler metadata contracts before native code is built or launched."""

import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from native_host_test_utils import torch_fl_source


def load_host_compiler_source(name):
    path = torch_fl_source(f"host_compiler/{name}.py")
    spec = importlib.util.spec_from_file_location(f"_host_compiler_{name}_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_native_guard_keeps_strided_shape_checks():
    guards = load_host_compiler_source("guards")
    # The reshape constrains the symbolic first dimension to be even.
    graph = make_fx(lambda x: x[:, 1:].reshape(-1, 2), tracing_mode="symbolic")(
        torch.empty(4, 5, dtype=torch.float64)
    )
    source = guards.native_guard(graph)

    assert "if (count != 1) return false;" in source
    assert "args[0].dim() == 2" in source
    assert "args[0].scalar_type() == at::ScalarType::Double" in source
    assert "args[0].device().type() == c10::kPrivateUse1" in source
    assert "args[0].size(0)" in source and "args[0].size(1)" in source
    assert "args[0].stride(0)" in source and "args[0].stride(1) == (1L)" in source
    assert "args[0].storage_offset() == (0L)" in source
    assert "reinterpret_cast<uintptr_t>(args[0].const_data_ptr()) % 16" in source
    assert len(graph.shape_env.guards) > 0
    assert "return true;" in source


def test_native_guard_rejects_scalar_placeholders():
    guards = load_host_compiler_source("guards")
    graph = make_fx(lambda x, scalar: x + scalar, tracing_mode="symbolic")(
        torch.empty(4), 2
    )
    with pytest.raises(RuntimeError, match="expects tensor placeholders"):
        guards.native_guard(graph)


@pytest.fixture
def descriptors(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "triton.tools.tensor_descriptor",
        SimpleNamespace(TensorDescriptor=type("TensorDescriptor", (), {})),
    )
    return load_host_compiler_source("descriptors")


WRAPPER = """struct StableTMADescriptor { int unused; };
StableTMADescriptor desc;
initTMADescriptor(&desc.m, input_ptr, 0L, 2, desc.block_shape, desc.global_shape, desc.strides);
    void* kernel_args_[] = {&desc.m, &desc.block_shape[0], &desc.block_shape[1]};
    launchKernel(load_tile, kernel_args_);
"""


def test_descriptor_adapter_uses_physical_block_and_logical_shape(descriptors):
    assert descriptors.native_abi(WRAPPER) == WRAPPER
    descriptors.compiled["load_tile"] = {
        "descriptors": [
            {
                "fp4_padded": False,
                "block_size": [32, 64],
                "elem_type": 8,
                "elem_size": 2,
                "swizzle": 3,
            }
        ]
    }
    result = descriptors.native_abi(WRAPPER)
    assert "#include <torch/csrc/inductor/cpp_wrapper/host_tma.h>" in result
    assert "FlagosTMADescriptor desc;" in result
    assert "desc.base_ptr = input_ptr;" in result
    assert "uint32_t desc_physical[] = {32, 64};" in result
    assert "flagos_init_tma(desc, 2, 2, 10, 3, desc_physical);" in result
    assert "&desc.m, &desc_shape[0], &desc_shape[1]" in result
    assert "static_cast<int32_t>(desc.global_shape[1])" in result


@pytest.mark.parametrize(
    "metadata, source, error",
    [
        ([], WRAPPER, "arity mismatch"),
        ([None], WRAPPER, "non-TMA"),
        ([{"fp4_padded": True}], WRAPPER, "padded"),
        ([{"fp4_padded": False, "block_size": []}], WRAPPER, "descriptor rank"),
        ([], WRAPPER.replace("load_tile", "different_kernel"), "not every TMA kernel"),
        ([], WRAPPER.replace("initTMADescriptor", "otherInit"), "initialization code"),
        (
            [],
            WRAPPER.replace("struct StableTMADescriptor { int unused; };", ""),
            "structure declaration",
        ),
    ],
)
def test_descriptor_adapter_refuses_an_unverified_abi(
    descriptors, metadata, source, error
):
    descriptors.compiled["load_tile"] = {"descriptors": metadata}
    with pytest.raises(ValueError, match=error):
        descriptors.native_abi(source)


@pytest.fixture
def buffers(monkeypatch):
    class StridedBuffer:
        def __init__(self, base, shape, strides, dtype, offset):
            self._base = base

        def data_ptr(self):
            return self._base.data_ptr()

    monkeypatch.setattr(FakeTensor, "data_ptr", FakeTensor.data_ptr)
    monkeypatch.setitem(
        sys.modules,
        "flag_gems.utils.tensor_wrapper",
        SimpleNamespace(StridedBuffer=StridedBuffer),
    )
    return load_host_compiler_source("buffers"), StridedBuffer


def test_fake_buffer_preserves_metadata_and_rejects_raw_pointer_access(buffers):
    adapter, Buffer = buffers
    real = torch.empty(3, 4)
    native = Buffer(real)
    assert native.data_ptr() == real.data_ptr()

    fake = FakeTensorMode().from_tensor(real)
    buffer = Buffer(fake, shape=(4, 3), strides=(1, 4))
    assert buffer.shape == (4, 3)
    assert buffer._strides == (1, 4)
    assert buffer.dtype == fake.dtype and buffer.device == fake.device
    assert buffer.ndim == 2
    assert adapter.tensor_argument(buffer) is fake
    assert adapter.tensor_argument(2) == 2
    with pytest.raises(RuntimeError, match="raw device pointer"):
        buffer.data_ptr()
    with pytest.raises(RuntimeError, match="offset/reinterpret"):
        Buffer(fake, offset=1)
    buffer.offset = 1
    with pytest.raises(RuntimeError, match="pointer reinterpretation"):
        adapter.tensor_argument(buffer)

    pointer = fake.data_ptr()
    assert pointer % 16 == pointer % 8 == 0
    with pytest.raises(RuntimeError, match="stronger alignment"):
        _ = pointer % 32
    with pytest.raises(RuntimeError, match="truth tests"):
        bool(pointer)
    with pytest.raises(RuntimeError, match="comparisons"):
        _ = pointer == 0


@pytest.fixture
def compiler_worker(monkeypatch):
    from unittest.mock import Mock
    from types import ModuleType

    monkeypatch.setitem(
        sys.modules,
        "torch._inductor.compile_fx",
        SimpleNamespace(compile_fx=Mock(), compile_fx_inner=Mock()),
    )
    guards = load_host_compiler_source("guards")
    host_package = ModuleType("torch_fl.host_compiler")
    host_package.buffers = SimpleNamespace()
    host_package.descriptors = SimpleNamespace(
        compiled={}, native_abi=lambda source: source
    )
    host_package.mutations = SimpleNamespace()
    host_package.source = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "torch_fl", ModuleType("torch_fl"))
    monkeypatch.setitem(sys.modules, host_package.__name__, host_package)
    monkeypatch.setitem(sys.modules, "torch_fl.host_compiler.guards", guards)
    monkeypatch.setitem(
        sys.modules,
        "torch_fl.host_compiler.lowering",
        SimpleNamespace(DECOMPOSITIONS={}),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch_fl.compile.inductor_codegen",
        SimpleNamespace(
            FlagOSDeviceOpOverrides=object(), register_flagos_codegen=lambda: None
        ),
    )

    class JITFunction:
        def run(self):
            pass

    class LibEntry:
        def run(self):
            pass

    module = ModuleType("triton")
    module.__spec__ = importlib.util.spec_from_loader("triton", loader=None)
    module.runtime = SimpleNamespace(JITFunction=JITFunction)
    monkeypatch.setitem(sys.modules, "triton", module)
    monkeypatch.setitem(
        sys.modules, "flag_gems.utils.libentry", SimpleNamespace(LibEntry=LibEntry)
    )
    worker = load_host_compiler_source("worker")
    monkeypatch.setattr(worker, "setup", Mock())
    return worker, LibEntry, JITFunction


def worker_request(tmp_path, provider_name, operation="identity"):
    import json

    tensor = {
        "tensor": True,
        "shape": [2, 3],
        "stride": [3, 1],
        "offset": 1,
        "dtype": "float32",
        "device": "cpu",
        "conj": False,
        "neg": False,
    }
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "key": "test-host",
                "outputs": 1,
                "module": provider_name,
                "name": operation,
                "args": {"sequence": "tuple", "items": [tensor]},
                "kwargs": {"dtype": {"dtype": "float32"}},
            }
        )
    )
    return request


@pytest.mark.parametrize("bad_result", [None, "alias", "identity"])
def test_worker_validates_identity_outputs_before_writing_artifact(
    compiler_worker, tmp_path, monkeypatch, bad_result
):
    import hashlib
    import json
    from unittest.mock import Mock

    worker, entry, jit = compiler_worker
    original_entry, original_jit = entry.run, jit.run

    def identity(value, *, dtype):
        assert value.dtype == dtype
        assert value.storage_offset() == 1
        return value

    implementation = SimpleNamespace(identity=identity)
    monkeypatch.setitem(sys.modules, "worker_implementation", implementation)
    request = worker_request(tmp_path, "worker_implementation")
    # The identity graph needs no launch and supplies its C++ wrapper directly.
    monkeypatch.setattr(worker, "compile_fx", Mock())
    artifact = tmp_path / "compiled.so"
    artifact.write_bytes(b"test compiler output")
    load = Mock(return_value=str(artifact))
    monkeypatch.setattr(worker, "load", load)
    monkeypatch.setattr(worker.importlib.metadata, "version", lambda name: "test")
    register = Mock()
    monkeypatch.setattr(
        torch.ops.flagos, "host_program_register", register, raising=False
    )

    def run(key, tensors):
        value = tensors[0]
        if bad_result == "alias":
            return [value.clone()]
        if bad_result == "identity":
            return [value.view_as(value)]
        return [value]

    monkeypatch.setattr(torch.ops.flagos, "host_program_run", run, raising=False)
    manifest = tmp_path / "artifact.json"
    if bad_result:
        with pytest.raises(ValueError, match=bad_result):
            worker.compile_request(request)
        assert not manifest.exists()
    else:
        worker.compile_request(request)
        records = json.loads(manifest.read_text())
        source = (tmp_path / "host.cpp").read_text()
        assert "inputs[0]" in source
        assert records["native_kernel_calls"] == []
        assert records["source_sha256"] == hashlib.sha256(source.encode()).hexdigest()
        assert (
            records["library_sha256"]
            == hashlib.sha256(artifact.read_bytes()).hexdigest()
        )
        assert load.call_args.kwargs["is_python_module"] is False
        register.assert_called_once_with(
            "test-host", str(artifact), 1, artifact.stat().st_size
        )
    assert entry.run is original_entry and jit.run is original_jit


def test_worker_rejects_numerical_graphs_without_replacement_kernels(
    compiler_worker, tmp_path, monkeypatch
):
    from unittest.mock import Mock

    worker, entry, jit = compiler_worker
    original_entry, original_jit = entry.run, jit.run
    monkeypatch.setitem(
        sys.modules,
        "worker_implementation",
        SimpleNamespace(add=lambda value, *, dtype: value + 2),
    )
    request = worker_request(tmp_path, "worker_implementation", "add")
    compiler = Mock()
    monkeypatch.setattr(worker, "compile_fx", compiler)
    with pytest.raises(ValueError, match="unsupported residual.*aten.add"):
        worker.compile_request(request)
    compiler.assert_not_called()
    assert entry.run is original_entry and jit.run is original_jit


def generate_ttir(kernel, ordered_args):
    constants = {}
    ordered_tensor_names = []
    return constants, ordered_tensor_names


def test_mutation_analysis_keeps_scalar_slots_out_of_tensor_writes(monkeypatch):
    from itertools import chain
    from unittest.mock import Mock
    from torch._higher_order_ops import triton_kernel_wrap as wrap

    monkeypatch.setattr(wrap, "generate_ttir", generate_ttir)
    monkeypatch.setattr(
        wrap, "identify_mutated_tensors", Mock(return_value=["x", "stride", "unused"])
    )
    monkeypatch.setattr(wrap, "itertools", SimpleNamespace(chain=chain), raising=False)
    monkeypatch.setattr(
        wrap,
        "is_tensor_like_arg",
        lambda value: isinstance(value, torch.Tensor),
        raising=False,
    )
    monkeypatch.setattr(wrap, "get_tensor_names", lambda name, _: [name], raising=False)
    mutations = load_host_compiler_source("mutations")
    mutations.install()

    tensor = torch.empty(3)
    ordered = {"x": tensor, "stride": 4, "BLOCK": 32}
    kernel = SimpleNamespace(
        params=[
            SimpleNamespace(name="x", is_constexpr=False),
            SimpleNamespace(name="stride", is_constexpr=False),
            SimpleNamespace(name="BLOCK", is_constexpr=True),
        ]
    )
    constants, names = wrap.generate_ttir(kernel, ordered)
    assert constants == {"BLOCK": 32}
    assert names == ["x", "stride SCALAR PLACEHOLDER"]
    assert wrap.identify_mutated_tensors(kernel, ordered, {}) == ["x"]

    with pytest.raises(RuntimeError, match="cannot prove any Triton output writes"):
        wrap.identify_mutated_tensors(kernel, {"stride": 4}, {})
    # The patch must fail closed when upstream changes the expected structure.
    with pytest.raises(
        RuntimeError, match="unsupported PyTorch mutation-analysis source"
    ):
        wrap.generate_ttir = unsupported_generate_ttir
        mutations.install()


def unsupported_generate_ttir(kernel, ordered_args):
    return None


def test_triton_descriptor_hooks_capture_view_and_launch_metadata(
    descriptors, monkeypatch
):
    from unittest.mock import Mock

    wrapper = descriptors.PythonWrapperCodegen
    wrap = descriptors.wrap
    monkeypatch.setattr(
        wrapper,
        "_generate_tma_descriptor_call_stable",
        lambda self, desc, apply_size_hints: "original",
    )
    monkeypatch.setattr(
        wrap.TracingTritonHOPifier, "call_HOP", wrap.TracingTritonHOPifier.call_HOP
    )
    monkeypatch.setattr(
        descriptors._triton, "has_triton_tensor_descriptor_host_tma", lambda: False
    )

    class CachingAutotuner:
        save_gpu_kernel = Mock(return_value="saved")

    monkeypatch.setitem(
        sys.modules,
        "torch._inductor.runtime.triton_heuristics",
        SimpleNamespace(CachingAutotuner=CachingAutotuner),
    )
    stable_metadata = Mock(return_value="stable descriptor")
    mutation = Mock(return_value="captured launch")
    monkeypatch.setattr(wrap, "create_tma_stable_metadata", stable_metadata)
    monkeypatch.setattr(wrap, "triton_kernel_wrapper_mutation", mutation)
    descriptors.install()
    assert descriptors._triton.has_triton_tensor_descriptor_host_tma()

    autotuner = CachingAutotuner()
    autotuner.inductor_meta = {"kernel_name": "load_tile"}
    autotuner.triton_meta = {"signature": {"descriptor": "view"}}
    record = SimpleNamespace(
        bin=SimpleNamespace(metadata=SimpleNamespace(tensordesc_meta=[[1, 2]]))
    )
    assert autotuner.save_gpu_kernel(4, record) == "saved"
    assert descriptors.compiled == {
        "load_tile": {"descriptors": [[1, 2]], "signature": {"descriptor": "view"}}
    }

    descriptor = descriptors.TensorDescriptor()
    descriptor.base = torch.arange(20.0).reshape(4, 5)
    descriptor.shape = (2, 3)
    descriptor.strides = (5, 1)
    descriptor.block_shape = [2, 4]
    graphable = SimpleNamespace(store_non_graphable_args=lambda args: (args, 5))
    call_hop = wrap.TracingTritonHOPifier.call_HOP
    assert (
        call_hop(
            graphable,
            SimpleNamespace(kernel_idx=7),
            [(1,)],
            {"descriptor": descriptor},
            None,
        )
        == "captured launch"
    )
    kwargs = mutation.call_args.kwargs
    assert kwargs["kernel_idx"] == 7 and kwargs["constant_args_idx"] == 5
    assert kwargs["grid"] == [(1,)]
    assert kwargs["tma_descriptor_metadata"] == {"descriptor": "stable descriptor"}
    torch.testing.assert_close(kwargs["kwargs"]["descriptor"], descriptor.base[:2, :3])
    stable_metadata.assert_called_once_with([2, 4])

    descriptor.padding = "nan"
    with pytest.raises(ValueError, match="padding mode"):
        call_hop(graphable, None, [], {"descriptor": descriptor}, None)
    with pytest.raises(RuntimeError, match="make_fx only"):
        call_hop(graphable, None, [], {}, object())

    sizevars = SimpleNamespace(atomically_apply_size_hint=lambda value: value * 2)
    monkeypatch.setattr(
        descriptors, "V", SimpleNamespace(graph=SimpleNamespace(sizevars=sizevars))
    )
    sample = SimpleNamespace(
        block_shape=(2, 4), tensor=SimpleNamespace(get_name=lambda: "buf")
    )
    generate = wrapper._generate_tma_descriptor_call_stable
    assert generate(None, sample) == "original"
    assert generate(None, sample, True).endswith(".from_tensor(buf, (4, 8))")


def test_worker_restores_constexpr_defaults_inside_typed_containers(compiler_worker):
    import inspect

    worker, _, _ = compiler_worker

    def kernel(x, axes=(1, 2), scale=2.0, labels=None):
        return x

    signature = inspect.signature(kernel)
    kernel_spec = SimpleNamespace(
        signature=signature,
        arg_names=list(signature.parameters),
        params=[
            SimpleNamespace(name=name, is_constexpr=name != "x")
            for name in signature.parameters
        ],
    )
    x = torch.empty(5)
    args, kwargs = worker.complete_defaults(
        kernel_spec, [x, [3, (4, 5)]], {"scale": 3.0}
    )
    assert args[0] is x and args[1] == [3, (4, 5)]
    assert kwargs == {"scale": 3.0, "labels": None}
    args, kwargs = worker.complete_defaults(kernel_spec, [x], {"labels": ["a"]})
    assert args[0] is x
    assert kwargs == {"axes": (1, 2), "scale": 2.0, "labels": ["a"]}


def test_worker_decodes_integer_stride_metadata_and_rejects_math_bits(compiler_worker):
    worker, _, _ = compiler_worker
    tensor = {
        "tensor": True,
        "shape": [2, 3],
        "stride": [1, 2],
        "offset": 1,
        "dtype": "int32",
        "device": "cpu",
        "conj": False,
        "neg": False,
    }
    tensors = []
    value = worker.decode({"sequence": "list", "items": [tensor, 5]}, tensors)
    restored = worker.materialize(value, tensors)
    assert isinstance(restored, list) and restored[0] is tensors[0]
    assert tensors[0].shape == (2, 3) and tensors[0].stride() == (1, 2)
    assert tensors[0].storage_offset() == 1 and tensors[0].dtype == torch.int32
    assert restored[1] == 5
    with pytest.raises(ValueError, match="unresolved tensor math bits"):
        worker.decode({**tensor, "neg": True}, tensors)
    with pytest.raises(ValueError):
        worker.decode({"invalid": "record"}, tensors)
    assert len(tensors) == 1


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("wrapped", "captured graph reached compilation"),
        ("direct", "captured graph reached compilation"),
        ("stateful", "autotuner stateful hooks require explicit lowering"),
        ("unrecognized", "unsupported Triton host wrapper"),
        ("opaque", "cannot lower the custom Triton run hook"),
    ],
)
def test_worker_captures_only_supported_triton_launch_hooks(
    compiler_worker, tmp_path, monkeypatch, kind, expected
):
    import inspect
    from unittest.mock import Mock

    worker, entry_type, jit_type = compiler_worker

    def launched(self, value, **options):
        return value

    def signature(value, BLOCK=16):
        return value

    monkeypatch.setattr(jit_type, "run", launched)
    monkeypatch.setattr(entry_type, "run", launched)
    monkeypatch.setattr(
        worker.buffers, "tensor_argument", lambda value: value, raising=False
    )
    kernel = jit_type()
    kernel.__name__ = "captured_kernel"
    kernel.signature = inspect.signature(signature)
    kernel.arg_names = tuple(kernel.signature.parameters)
    kernel.params = [
        SimpleNamespace(name=name, is_constexpr=name == "BLOCK")
        for name in kernel.arg_names
    ]

    def custom_wrapper(underlying):
        def custom(*args, **kwargs):
            return underlying(*args, **{**kwargs, "grid": (7,)})

        return custom

    if kind == "wrapped":
        kernel.run = custom_wrapper(kernel.run)
    elif kind == "opaque":
        kernel.run = lambda value, **options: value

    class Heuristics(SimpleNamespace):
        pass

    class Autotuner(SimpleNamespace):
        pass

    triton_runtime = sys.modules["triton"].runtime
    monkeypatch.setattr(triton_runtime, "Heuristics", Heuristics, raising=False)
    monkeypatch.setattr(triton_runtime, "Autotuner", Autotuner, raising=False)
    pre_hook = Mock()
    entry = entry_type()
    entry.fn = Heuristics(
        fn=Autotuner(
            fn=kernel,
            arg_names=kernel.arg_names,
            best_config=SimpleNamespace(
                kwargs={"BLOCK": 32}, num_warps=4, num_stages=2, pre_hook=pre_hook
            ),
            user_defined_post_hook=(kind == "stateful"),
        ),
        arg_names=kernel.arg_names,
        values={"EVEN": lambda named: named["value"].shape[-1] % 2 == 0},
    )
    entry.jit_function = kernel
    if kind == "unrecognized":
        entry.fn = object()

    records = []

    class TraceKernel:
        def __getitem__(self, grid):
            def launch(value, **options):
                records.append((grid, options))
                return value

            return launch

    wrap = Mock(return_value=TraceKernel())
    monkeypatch.setattr(torch.library, "wrap_triton", wrap)

    def provider(value, *, dtype):
        assert value.dtype == dtype
        operation = kernel if kind == "direct" else entry
        operation.run(value, grid=(3,), warmup=False)
        return value

    monkeypatch.setitem(
        sys.modules, "worker_implementation", SimpleNamespace(identity=provider)
    )
    request = worker_request(tmp_path, "worker_implementation")
    compile_graph = Mock(side_effect=ValueError("captured graph reached compilation"))
    monkeypatch.setattr(worker, "compile_fx", compile_graph)

    with pytest.raises((ValueError, TypeError), match=expected):
        worker.compile_request(request)

    assert entry_type.run is jit_type.run is launched
    if kind == "wrapped":
        assert records == [
            ((7,), {"BLOCK": 32, "EVEN": False, "num_warps": 4, "num_stages": 2})
        ]
        wrap.assert_called_once_with(kernel)
        pre_hook.assert_called_once()
        compile_graph.assert_called_once()
    elif kind == "direct":
        assert records == [((3,), {"BLOCK": 16})]
        wrap.assert_called_once_with(kernel)
        compile_graph.assert_called_once()
    else:
        assert records == []
        compile_graph.assert_not_called()
