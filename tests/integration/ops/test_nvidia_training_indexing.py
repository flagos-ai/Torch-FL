# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""NVIDIA indexing and indexed reductions used by eager training and inference."""

import pytest
import torch
import torch_fl  # noqa: F401

from run_in_subprocess import run_python_source

DEVICE = "flagos:0"

pytestmark = [pytest.mark.nvidia, pytest.mark.native_source_host]


@pytest.fixture(autouse=True)
def strict_routes():
    fallback = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        yield
    finally:
        torch.ops.flagos.strict_host_routes(not fallback)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.complex128])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_gather_strided_inference(dtype, index_dtype):
    base = torch.arange(80).reshape(8, 10).to(dtype)
    positions = torch.arange(24, dtype=index_dtype).reshape(3, 8).remainder(5)
    with torch.inference_mode():
        expected = base.as_strided((4, 5), (20, 2), 1).gather(-1, positions[:, ::2])
        device_view = base.to(DEVICE).as_strided((4, 5), (20, 2), 1)
        result = device_view.gather(-1, positions.to(DEVICE)[:, ::2])
    assert result.device.type == "flagos"
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("width", [1, 69])
def test_scatter_strided_source_and_destination(inplace, width):
    target = torch.arange(3 * 4 * 10, dtype=torch.float32).reshape(3, 4, 10)
    source = torch.arange(2 * width * 6, dtype=torch.float32).reshape(2, width, 6)
    index = torch.arange(2 * width * 6).reshape(2, width, 6).remainder(4)
    cpu = target[:, :, ::2].clone() if not inplace else target[:, :, ::2]
    device = target.to(DEVICE)[:, :, ::2]
    device_source = source.to(DEVICE)[:, :, 1::2]
    device_index = index.to(DEVICE)[:, :, ::2]
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        expected = cpu.scatter_(-2, index[:, :, ::2], source[:, :, 1::2])
        if inplace:
            result = device.scatter_(-2, device_index, device_source)
            assert result.data_ptr() == device.data_ptr()
        else:
            result = device.scatter(-2, device_index, device_source)
            torch.testing.assert_close(device.cpu(), target[:, :, ::2], rtol=0, atol=0)
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


def test_gather_scatter_scalar_and_empty_index():
    value = torch.tensor(5, dtype=torch.int64)
    source = torch.tensor(8, dtype=torch.int64)
    index = torch.tensor(0)
    empty = torch.empty((0, 3))
    device, src, idx = (tensor.to(DEVICE) for tensor in (value, source, index))
    torch.testing.assert_close(device.gather(-1, idx).cpu(), value.gather(-1, index))
    torch.testing.assert_close(
        device.scatter(0, idx, src).cpu(), value.scatter(0, index, source)
    )
    torch.testing.assert_close(
        device.gather(0, empty.to(DEVICE)).cpu(), value.gather(0, empty)
    )
    torch.testing.assert_close(
        device.scatter_(0, empty.to(DEVICE), src).cpu(),
        value.scatter_(0, empty, source),
    )


def test_scatter_fp16_scalar_into_strided_out():
    host = torch.arange(24, dtype=torch.float16).reshape(3, 8)[:, ::2]
    index = torch.tensor([[2, 2], [0, 3], [1, 1]])
    value = torch.finfo(host.dtype).min
    expected = host.scatter(-1, index, value)
    device_input = host.to(DEVICE)
    device_index = index.to(DEVICE)
    out = torch.empty((3, 8), dtype=host.dtype, device=DEVICE)[:, ::2]
    pointer, stride = out.data_ptr(), out.stride()

    result = torch.scatter(device_input, -1, device_index, value, out=out)

    assert result is out
    assert (result.data_ptr(), result.stride()) == (pointer, stride)
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(device_input.cpu(), host, rtol=0, atol=0)


@pytest.mark.parametrize("op", ["gather", "scatter"])
def test_index_metadata_must_fit_input(op):
    value = torch.zeros(2, 3).to(DEVICE)
    index = torch.zeros((3, 1), dtype=torch.long).to(DEVICE)
    with pytest.raises(RuntimeError, match="expected index|Expected index"):
        if op == "gather":
            value.gather(1, index)
        else:
            value.scatter_(1, index, value)


@pytest.mark.parametrize("op", ["gather", "scatter"])
def test_index_out_of_bounds_is_rejected_on_device(op):
    # CUDA device assertions poison the context, so check them in a child.
    result = run_python_source(
        f"""
import torch
import torch_fl

torch.ops.flagos.strict_host_routes(True)
value = torch.arange(8, dtype=torch.float32).reshape(2, 4).to('flagos:0')
index = torch.tensor([[2, -1], [1, 0]]).to('flagos:0')
try:
    if {op!r} == 'gather':
        value.gather(-1, index)
    else:
        value.scatter(-1, index, value)
    torch_fl.flagos.synchronize()
except RuntimeError as error:
    print(error)
else:
    raise AssertionError('The invalid index did not trigger a device assertion')
"""
    )
    assert "device-side assert" in result.stdout or "selected >= 0" in result.stderr


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
@pytest.mark.parametrize("keepdim", [False, True])
def test_max_dim_keeps_first_winner_bits(dtype, keepdim):
    if dtype.is_floating_point:
        work = torch.tensor(
            [[1, torch.nan, 3, torch.nan], [-0.0, 0.0, -0.0, -1.0], [0, 0, -1, 0]],
            dtype=dtype,
        )
        if dtype == torch.float32:
            work.view(torch.int32)[0, 1] = 0x7FC00001
            work.view(torch.int32)[0, 3] = 0x7FC00002
    else:
        work = torch.tensor(
            [[1, 8, 3, 8], [-7, -7, -7, -9], [0, 0, -1, 0]], dtype=dtype
        )
    base = work.t().contiguous()
    expected = base.t().max(-1, keepdim=keepdim)
    assert expected.indices.flatten().tolist() == [1, 0, 0]
    result = base.to(DEVICE).t().max(-1, keepdim=keepdim)
    word_dtype = {torch.float32: torch.int32, torch.bfloat16: torch.int16}.get(
        dtype, dtype
    )
    torch.testing.assert_close(result.indices.cpu(), expected.indices, rtol=0, atol=0)
    torch.testing.assert_close(
        result.values.cpu().view(word_dtype),
        expected.values.view(word_dtype),
        rtol=0,
        atol=0,
    )


def test_max_dim_backward_routes_gradient_to_first_winner():
    host = torch.tensor([[3.0, 3.0, -1.0], [1.0, 2.0, 2.0]], requires_grad=True)
    device = host.detach().to(DEVICE).requires_grad_(True)
    gradient = torch.tensor([-1.0, 2.0])
    host.max(-1).values.backward(gradient)
    device.max(-1).values.backward(gradient.to(DEVICE))
    torch.testing.assert_close(device.grad.cpu(), host.grad, rtol=0, atol=0)


def test_max_dim_empty_output_and_empty_reduction():
    empty = torch.empty((0, 2))
    expected = empty.max(1)
    actual = empty.to(DEVICE).max(1)
    torch.testing.assert_close(actual.values.cpu(), expected.values)
    torch.testing.assert_close(actual.indices.cpu(), expected.indices)
    with pytest.raises(IndexError, match="non-zero size"):
        torch.empty((0, 0)).to(DEVICE).max(-1)


@pytest.mark.parametrize(
    ("dtype", "word_dtype", "nan_word", "columns"),
    [
        (torch.float32, torch.int32, 0x7FC00001, 32771),
        (torch.float16, torch.int16, 0x7E01, 32771),
        (torch.float16, torch.int16, 0x7E01, 32770),
        (torch.float16, torch.int16, 0x7E01, 32768),
        (torch.bfloat16, torch.int16, 0x7FC1, 32771),
    ],
)
def test_max_dim_large_inner_stride_preserves_values_and_indices(
    dtype, word_dtype, nan_word, columns
):
    source = (
        torch.arange(2 * 129 * columns, dtype=torch.float32)
        .remainder_(509)
        .to(dtype)
        .reshape(2, 129, columns)
    )
    source[:, :, 0] = -1
    source[:, 3, 0] = -0.0
    source[:, 97, 0] = 0.0
    source[:, :, 1] = -torch.inf
    bits = source.view(word_dtype)
    bits[:, 5, 2] = nan_word
    bits[:, 121, 2] = nan_word + 1
    expected = source.max(1)
    actual = source.to(DEVICE).max(1)
    assert expected.indices[0, :3].tolist() == [3, 0, 5]
    torch.testing.assert_close(
        actual.values.cpu().view(word_dtype),
        expected.values.view(word_dtype),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(actual.indices.cpu(), expected.indices)


@pytest.mark.parametrize(
    ("dtype", "value"), [(torch.int32, 1 << 30), (torch.int64, 1 << 53)]
)
def test_sum_dim_promotes_and_preserves_integer_accumulation(dtype, value):
    source = torch.tensor([[value, 1, 2], [3, value, 4]], dtype=dtype).t()
    result = source.to(DEVICE).sum(-1, keepdim=True)
    assert result.dtype == torch.int64
    torch.testing.assert_close(result.cpu(), source.sum(-1, keepdim=True))
