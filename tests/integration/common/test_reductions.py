# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Test reductions against the same PyTorch reference on each device."""

import math
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch
import torch_fl  # noqa: F401


@pytest.mark.anyplatform
@pytest.mark.parametrize("dim", [0, 1])
def test_empty_mean_keeps_reduction_shape(dim):
    host = torch.empty((0, 4), dtype=torch.float32)
    data = host.to("flagos:0")
    result = data.mean(dim=dim, keepdim=True)
    assert result.device == data.device
    torch.testing.assert_close(
        result.cpu(), host.mean(dim=dim, keepdim=True), equal_nan=True
    )


DEVICE = torch.device("flagos:0")
OPERATORS = {"argmin": "argmin", "max": "max.dim", "min": "min.dim"}


@pytest.mark.anyplatform
def test_mean_all_axes_promotes_strided_input():
    host = torch.arange(24, dtype=torch.float16).view(2, 3, 4)
    options = dict(dim=None, keepdim=True, dtype=torch.float32)
    result = host.to(DEVICE).transpose(0, 1).mean(**options)
    assert result.device == DEVICE
    torch.testing.assert_close(result.cpu(), host.transpose(0, 1).mean(**options))


@pytest.mark.anyplatform
def test_softmax_preserves_double_precision():
    x = torch.linspace(-3, 3, 17, dtype=torch.float64)
    grid = torch.linspace(-40, 40, 3 * 513, dtype=torch.float64).reshape(3, 513)
    for host, dim in [(x, 0), (grid, 1), (grid.t(), 0), (grid[:, :0], -1)]:
        result = host.to(DEVICE).softmax(dim)
        assert result.device == DEVICE
        torch.testing.assert_close(
            result.cpu(), host.softmax(dim), rtol=1e-9, atol=1e-9
        )


@pytest.mark.anyplatform
@pytest.mark.parametrize("reduce", ["amax", "amin", "sum"])
@pytest.mark.parametrize("include_self", [False, True])
def test_scatter_reduce_preserves_double_precision(reduce, include_self):
    src = torch.linspace(0.1, 3.1, 257, dtype=torch.float64)
    index = torch.arange(src.numel()) % 31
    initial = torch.linspace(-1, 2, 32, dtype=torch.float64)
    expected = initial.scatter_reduce(0, index, src, reduce, include_self=include_self)
    data = initial.to(DEVICE)
    result = data.scatter_reduce(
        0, index.to(DEVICE), src.to(DEVICE), reduce, include_self=include_self
    )
    assert result.device == DEVICE
    torch.testing.assert_close(result.cpu(), expected, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(data.cpu(), initial, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("op", [torch.sum, torch.softmax, torch.log_softmax])
def test_four_row_non_inner_reduction(op):
    # Four interpolation weights per token in the vision position embedding.
    rng = torch.Generator().manual_seed(617)
    host = torch.randn(556, 4, 1024, generator=rng).bfloat16()
    data = host.to(DEVICE)
    expected = op(host.double(), dim=1).bfloat16()
    first = op(data, dim=1)
    assert first.device == data.device
    torch.testing.assert_close(first.cpu(), expected, rtol=0.016, atol=0.004)
    for _ in range(3):
        torch.testing.assert_close(op(data, dim=1), first, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("width,k", [(100, 100), (100, 7), (128, 128), (257, 65)])
@pytest.mark.parametrize("largest", [True, False])
def test_topk_infinite_ties_use_real_indices(width, k, largest):
    host = torch.full((1, width), -math.inf if largest else math.inf)
    host[0, :3] = torch.tensor([0.3, 2.0, 1.0])
    values, indices = host.to(DEVICE).topk(k, largest=largest)
    assert values.device == indices.device == DEVICE
    assert indices.dtype == torch.long and indices.shape == (1, k)
    # Tied elements may appear in any order. Each index must name a real lane.
    ids = indices.cpu()
    assert ((ids >= 0) & (ids < width)).all()
    assert ids.unique().numel() == k
    torch.testing.assert_close(values.cpu(), host.gather(1, ids))
    torch.testing.assert_close(values.cpu(), host.topk(k, largest=largest).values)


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8])
def test_empty_any_reduction_identity(dtype):
    host = torch.empty((2, 0, 3), dtype=dtype)
    data = host.to(DEVICE)
    for kwargs in ({}, {"dim": -2}, {"dim": (0, 1), "keepdim": True}, {"dim": ()}):
        result = data.any(**kwargs)
        assert result.device == DEVICE
        torch.testing.assert_close(result.cpu(), host.any(**kwargs))


@pytest.mark.anyplatform
@pytest.mark.parametrize("shape", [(0,), (2, 0), (2, 0, 3)])
def test_empty_nonzero_rank(shape):
    host = torch.empty(shape, dtype=torch.bool)
    result = host.to(DEVICE).nonzero()
    assert result.device == DEVICE
    torch.testing.assert_close(result.cpu(), host.nonzero())


@pytest.mark.anyplatform
@pytest.mark.parametrize("stable", [False, True])
def test_empty_sort_dimension(stable):
    host = torch.empty((2, 0), dtype=torch.long)
    result = host.to(DEVICE).sort(stable=stable)
    for actual, expected in zip(result, host.sort(stable=stable), strict=True):
        assert actual.device == DEVICE
        torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.anyplatform
@pytest.mark.parametrize("transpose", [False, True])
def test_full_min_preserves_multidimensional_values(transpose):
    host = torch.arange(-12, 12, dtype=torch.float32).reshape(4, 6) / 4
    device = host.to(DEVICE)
    if transpose:
        host = host.T
        device = device.T
    actual = device.min()
    assert actual.device == DEVICE
    torch.testing.assert_close(actual.cpu(), host.min(), rtol=0, atol=0)


def _assert_reduction(op, input_cpu, dim, keepdim=False, *, transpose=False):
    reduce = getattr(torch, op)
    device_input = input_cpu.to(DEVICE)
    if transpose:
        input_cpu = input_cpu.T
        # Create the strided view without invoking a second operator backend.
        device_input = device_input.as_strided(
            input_cpu.shape, input_cpu.stride(), input_cpu.storage_offset()
        )
    expected = reduce(input_cpu, dim=dim, keepdim=keepdim)
    actual = reduce(device_input, dim=dim, keepdim=keepdim)
    if op == "argmin":
        actual, expected = (actual,), (expected,)
    for result, reference in zip(actual, expected, strict=True):
        assert result.device == DEVICE
        torch.testing.assert_close(
            result.cpu(), reference, atol=0, rtol=0, equal_nan=True
        )


def _check_cases(op):
    # A fresh interpreter makes the dispatch log independent of earlier tests.
    torch.ops.flagos.strict_host_routes(True)
    nan, inf = float("nan"), float("inf")
    ties = torch.tensor([[4.0, -2, -2, 4], [-3, -3, 6, 6], [2, 2, 2, 2]])
    nans = torch.tensor([[inf, -inf, nan, nan], [nan, 4, -2, -2], [nan] * 4])
    extremes = torch.tensor([[inf, -1, inf], [-inf] * 3, [inf] * 3])
    rank_three = nans.reshape(2, 2, 3)
    for keepdim in (False, True):
        _assert_reduction(op, ties, -1, keepdim)
        _assert_reduction(op, nans, -1, keepdim)
        _assert_reduction(op, extremes, -1, keepdim)
        _assert_reduction(op, nans, 0, keepdim, transpose=True)
        _assert_reduction(op, rank_three, 0, keepdim)
        _assert_reduction(op, rank_three, 2, keepdim)
        _assert_reduction(op, torch.empty(0, 3), 1, keepdim)

    # The later blocks must neither displace an earlier tie nor miss a NaN.
    wide = torch.full((2, 2051), 3.0)
    wide[0, [17, 1537]] = -4.0
    wide[1, [1025, 2050]] = nan
    _assert_reduction(op, wide, 1)
    tail = torch.full((2, 20), 1000.0)
    tail[0, -1] = 1.0
    tail[1, :12] = -1000.0
    _assert_reduction(op, tail, 1)
    _assert_reduction(op, torch.tensor([[3.0, nan, -4, -4, 9, 9, nan]]), 1)
    _assert_reduction(op, torch.tensor([[2.0]]), 1)
    _assert_reduction(op, torch.tensor([2.0, nan, 2.0]), 0)
    _assert_reduction(op, torch.tensor(nan), 0)
    if op == "argmin":
        _assert_reduction(op, nans, None, transpose=True)
        _assert_reduction(op, nans, None, True, transpose=True)

    for device in ("cpu", DEVICE):
        empty = torch.empty(2, 0, 3, device=device)
        with pytest.raises(IndexError, match="reduction dim 1 to have non-zero size"):
            getattr(torch, op)(empty, dim=1)


@pytest.mark.anyplatform
@pytest.mark.parametrize("op", OPERATORS)
def test_indexed_reduction(op):
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys, torch_fl; runpy.run_path(sys.argv[1])['_check_cases'](sys.argv[2])",
            str(Path(__file__).resolve()),
            op,
        ],
        env={**os.environ, "FLAGOS_LOG": "dispatch,fallback"},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert "[flagos cpu_fallback]" not in process.stderr, process.stderr
    assert f"[flagos dispatch] {OPERATORS[op]} -> " in process.stderr, process.stderr


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "shape,dim,keepdim",
    [
        ((32, 5, 3), 1, False),
        ((2, 127, 3), -2, True),
        ((5, 2, 3), 0, False),
        ((2, 3, 5), -1, False),
        ((2, 5, 1, 1), 1, True),
        ((2, 128, 3), 1, False),
        ((2, 129, 3), 1, False),
    ],
)
def test_argmax_reduction_width_and_axis(shape, dim, keepdim):
    host = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    expected = torch.argmax(host, dim=dim, keepdim=keepdim)
    actual = torch.argmax(host.to(DEVICE), dim=dim, keepdim=keepdim)
    assert actual.device == DEVICE
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_argmax_first_tie_on_strided_view():
    storage = torch.tensor(
        [
            [[1, 6, 2, 6, 0], [5, 2, 5, 1, 3], [-6, -6, -6, -6, -6]],
            [[3, 3, 1, 2, 0], [1, 9, 9, -2, 5], [3, 0, 1, 4, 4]],
        ],
        dtype=torch.float32,
    )
    host = storage.transpose(1, 2)
    data = storage.to(DEVICE).as_strided(host.shape, host.stride())
    assert not data.is_contiguous()
    expected = torch.argmax(host, dim=-2, keepdim=True)
    actual = torch.argmax(data, dim=-2, keepdim=True)
    assert actual.device == DEVICE
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("shape", [(0, 16, 128), (2, 16, 0)])
def test_mean_empty_input(shape):
    inputs = torch.empty(shape, dtype=torch.float32)
    expected = inputs.mean(-1, keepdim=True)
    result = inputs.to(DEVICE).mean(-1, keepdim=True)
    assert result.device == DEVICE
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "dtype,tolerance", [(torch.float32, 1e-5), (torch.float16, 1e-3)]
)
@pytest.mark.parametrize("axis", [-1, 0])
def test_softmax_propagates_nonfinite_rows(dtype, tolerance, axis):
    inf, nan = float("inf"), float("nan")
    host = torch.tensor(
        [
            [0.0, inf, 1.0, -inf, 2.0],
            [0.0, -inf, 1.0, -inf, 0.0],
            [inf, nan, -inf, 2.0, 1.0],
            [-inf, -inf, -inf, -inf, -inf],
            [inf, 1.0, inf, 2.0, 3.0],
            [2.0, 0.0, 1.0, -2.0, 3.0],
        ],
        dtype=dtype,
    )
    if axis == 0:
        host = host.T.contiguous()
    device_input = host.to(DEVICE)

    expected = torch.softmax(host, dim=axis)
    actual = torch.softmax(device_input, dim=axis)
    assert actual.device == DEVICE
    assert actual.dtype == dtype
    torch.testing.assert_close(
        actual.cpu(), expected, rtol=tolerance, atol=tolerance, equal_nan=True
    )


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "shape,dtype,output_dtype",
    [
        pytest.param((0, 64), torch.bfloat16, None, id="bf16-empty-rows"),
        pytest.param((0,), torch.float32, None, id="float-empty-vector"),
        pytest.param((2, 0), torch.float32, None, id="float-empty-columns"),
        pytest.param((0,), torch.int64, torch.float32, id="long-to-float"),
    ],
)
def test_mean_of_empty_tensor_returns_nan(shape, dtype, output_dtype):
    host = torch.empty(shape, dtype=dtype)
    expected = host.mean(dtype=output_dtype)
    result = host.to(DEVICE).mean(dtype=output_dtype)

    assert result.device == DEVICE
    assert result.ndim == 0
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "dtype,output_dtype",
    [(torch.int64, None), (torch.float32, torch.int64)],
    ids=["implicit-integral-input", "explicit-integral-output"],
)
def test_mean_of_empty_tensor_rejects_integral_output(dtype, output_dtype):
    host = torch.empty(0, dtype=dtype)
    for value in (host, host.to(DEVICE)):
        with pytest.raises(RuntimeError, match="dtype|floating point"):
            value.mean(dtype=output_dtype)


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "shape,dtype,dim,keepdim,correction",
    [
        pytest.param((0,), torch.float32, None, False, None, id="all-axis-scalar"),
        pytest.param((2, 0), torch.float32, -1, False, 0, id="empty-axis"),
        pytest.param((2, 0), torch.float32, -1, True, -1, id="negative-correction"),
        pytest.param((0, 64), torch.bfloat16, -1, True, 1, id="remaining-empty-axis"),
        pytest.param((2, 16, 0), torch.float32, (-3, -1), True, 1, id="multiple-axes"),
    ],
)
def test_var_mean_of_empty_tensor(shape, dtype, dim, keepdim, correction):
    host = torch.empty(shape, dtype=dtype)

    def reduce(value):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            outputs = torch.var_mean(value, dim, keepdim=keepdim, correction=correction)
        dof_warnings = [
            warning
            for warning in caught
            if str(warning.message).startswith("var_mean(): degrees of freedom")
        ]
        return outputs, len(dof_warnings)

    expected, expected_warnings = reduce(host)
    actual, actual_warnings = reduce(host.to(DEVICE))
    assert actual_warnings == expected_warnings
    for result, reference in zip(actual, expected, strict=True):
        assert result.device == DEVICE
        torch.testing.assert_close(
            result.cpu(), reference, rtol=0, atol=0, equal_nan=True
        )


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
@pytest.mark.parametrize("dim,keepdim", [(0, False), (-1, True)])
def test_sum_scalar_explicit_dimension(dtype, dim, keepdim):
    host = torch.tensor(3, dtype=dtype)
    device = host.to(DEVICE)
    result = torch.sum(device, dim=dim, keepdim=keepdim)
    expected = torch.sum(host, dim=dim, keepdim=keepdim)
    assert result.device == DEVICE
    assert result.shape == expected.shape
    torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)

    out = torch.empty(0, dtype=dtype, device=DEVICE)
    expected_out = torch.empty(0, dtype=dtype)
    torch.sum(host, dim=dim, keepdim=keepdim, out=expected_out)
    actual_out = torch.sum(device, dim=dim, keepdim=keepdim, out=out)
    assert actual_out is out
    assert out.device == DEVICE
    assert out.shape == expected_out.shape
    torch.testing.assert_close(out.cpu(), expected_out, atol=0, rtol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("inplace", [False, True])
def test_scatter_add_expanded_index(inplace):
    rows, columns = 16, 12
    inputs = torch.full((rows + 2, columns), 0.5, dtype=torch.bfloat16)
    source = torch.full((rows, columns), 0.25, dtype=inputs.dtype)
    storage = torch.zeros(rows * columns, dtype=torch.long)
    storage[:rows] = torch.arange(1, rows + 1)
    index = storage[:rows].view(rows, 1).expand_as(source)
    device_index = storage.to(DEVICE)[:rows].view(rows, 1).expand_as(source)
    assert device_index.stride() == (1, 0)
    expected = inputs.scatter_add(0, index, source)

    destination = inputs.to(DEVICE)
    operation = destination.scatter_add_ if inplace else destination.scatter_add
    result = operation(0, device_index, source.to(DEVICE))
    assert result.device == DEVICE
    assert result.dtype == inputs.dtype
    assert (result is destination) == inplace
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(
        destination.cpu(), expected if inplace else inputs, rtol=0, atol=0
    )


@pytest.mark.anyplatform
@pytest.mark.parametrize("dim", [1, -1])
@pytest.mark.parametrize(
    "dtype,rtol,atol", [(torch.float32, 1e-5, 1e-6), (torch.float16, 1e-3, 1e-3)]
)
def test_softmax_values_and_gradients_on_strided_views(dim, dtype, rtol, atol):
    def strided_view(tensor, device):
        storage = tensor.permute(0, 3, 1, 2).contiguous()
        logical = storage.permute(0, 2, 3, 1)
        return storage.to(device).as_strided(logical.shape, logical.stride())

    generator = torch.Generator(device="cpu").manual_seed(771)
    source = torch.randn((2, 5, 5, 4), dtype=dtype, generator=generator)
    weights = torch.arange(source.numel(), dtype=torch.float32).reshape(source.shape)
    weights = (weights / source.numel()).to(dtype)
    host = strided_view(source, "cpu").requires_grad_()
    data = strided_view(source, DEVICE).requires_grad_()
    host_weights = strided_view(weights, "cpu")
    device_weights = strided_view(weights, DEVICE)
    assert data.stride() == (100, 5, 1, 25)
    assert device_weights.stride() == host_weights.stride()

    expected = torch.softmax(host, dim=dim)
    actual = torch.softmax(data, dim=dim)
    assert actual.device == DEVICE
    assert actual.stride() == expected.stride()
    torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)

    reference_grad = torch.autograd.grad(expected, host, host_weights)[0]
    grad = torch.autograd.grad(actual, data, device_weights)[0]
    assert grad.device == DEVICE
    torch.testing.assert_close(grad.cpu(), reference_grad, rtol=rtol, atol=atol)

    saved = strided_view(expected.detach(), DEVICE)
    assert not saved.is_contiguous()
    direct_grad = torch.ops.aten._softmax_backward_data.default(
        device_weights, saved, dim, source.dtype
    )
    assert direct_grad.device == DEVICE
    torch.testing.assert_close(direct_grad.cpu(), reference_grad, rtol=rtol, atol=atol)


@pytest.mark.anyplatform
def test_all_detects_a_single_false_in_a_row():
    mask = torch.ones((1, 2, 64, 64), dtype=torch.bool)
    mask[:, :, 0, 0] = False
    mask[:, :, 1, -1] = False
    mask[:, :, 2, :] = False
    device = mask.to(DEVICE)
    for keepdim in (False, True):
        actual = device.all(dim=-1, keepdim=keepdim)
        assert actual.device == device.device
        torch.testing.assert_close(actual.cpu(), mask.all(dim=-1, keepdim=keepdim))


@pytest.mark.anyplatform
def test_amin_integer_minimum_in_last_partial_block():
    data = torch.full((2, 4097), 2**60 + 7, dtype=torch.int64)
    data[0, -1] = 2**60 + 1
    data[1, 0] = -(2**60) + 3
    value = data.to(DEVICE)
    result = value.amin(dim=-1)
    assert result.device == value.device
    torch.testing.assert_close(result.cpu(), data.amin(dim=-1), rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.bool, torch.float32])
def test_amin_preserves_dtype_across_reduction_axes(dtype):
    storage = torch.arange(1, 25, dtype=torch.int64).reshape(2, 3, 4)
    storage[1, 0, 1] = 0
    storage = storage.to(dtype)
    if dtype == torch.int32:
        storage += 2**27
    elif dtype == torch.int64:
        storage += 2**60
    host = storage.transpose(0, 1)
    data = storage.to(DEVICE).as_strided(host.shape, host.stride())
    assert not data.is_contiguous()
    for dim, keepdim in (((), False), ((1,), False), ((-3, -1), True)):
        expected = torch.amin(host, dim=dim, keepdim=keepdim)
        actual = torch.amin(data, dim=dim, keepdim=keepdim)
        assert actual.device == DEVICE
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("reduction", [torch.amin, torch.amax])
def test_extrema_scalar_and_empty_output(reduction):
    scalar = torch.tensor(2**60 + 1, dtype=torch.int64)
    data = scalar.to(DEVICE)
    for dim in ((), (0,), (-1,)):
        expected = reduction(scalar, dim=dim, keepdim=True)
        actual = reduction(data, dim=dim, keepdim=True)
        assert actual.device == DEVICE
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    empty = torch.empty((0, 3), dtype=torch.int32)
    expected = reduction(empty, dim=1, keepdim=True)
    actual = reduction(empty.to(DEVICE), dim=1, keepdim=True)
    assert actual.device == DEVICE
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("reduction", [torch.amin, torch.amax])
def test_extrema_rejects_invalid_reductions(reduction):
    for device in (torch.device("cpu"), DEVICE):
        empty = torch.empty((0, 3), device=device, dtype=torch.int32)
        values = torch.arange(6, dtype=torch.int32).reshape(2, 3).to(device)
        with pytest.raises(IndexError, match="reduction dim 0 to have non-zero size"):
            reduction(empty, dim=0)
        with pytest.raises(
            RuntimeError, match="Expected reduction dim to be specified"
        ):
            reduction(empty)
        with pytest.raises(RuntimeError, match="dim 1 appears multiple times"):
            reduction(values, dim=(1, -1))
        with pytest.raises(IndexError, match="Dimension out of range"):
            reduction(values, dim=2)


@pytest.mark.anyplatform
def test_amin_splits_the_gradient_between_equal_minima():
    host = torch.tensor(
        [[[1.0, 2.0], [0.0, 5.0]], [[6.0, 1.0], [4.0, 0.0]]],
        requires_grad=True,
    )
    data = host.detach().to(DEVICE).requires_grad_()
    expected = torch.amin(host, dim=(0, 2), keepdim=True)
    actual = torch.amin(data, dim=(0, 2), keepdim=True)
    assert actual.device == DEVICE
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    weights = torch.ones_like(expected)
    (expected_grad,) = torch.autograd.grad(expected, host, weights)
    (actual_grad,) = torch.autograd.grad(actual, data, weights.to(DEVICE))
    assert actual_grad.device == DEVICE
    torch.testing.assert_close(actual_grad.cpu(), expected_grad, rtol=0, atol=0)
