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
