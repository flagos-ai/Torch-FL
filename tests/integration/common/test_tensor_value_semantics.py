# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare value-dependent ATen behavior with the same CPU inputs on every lane."""

import pytest
import torch
import torch_fl  # noqa: F401

pytestmark = pytest.mark.anyplatform
DEVICE = torch.device("flagos:0")


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("form", ["wrapped", "tensor", "scalar"])
def test_true_division_preserves_fractional_results(dtype, form):
    host = torch.tensor([3, -3, 5, -5], dtype=dtype)
    data = host.to(DEVICE)
    if form == "tensor":
        divisor = torch.tensor([2, 2, -2, -2], dtype=dtype)
        actual = torch.div(data, divisor.to(DEVICE))
        expected = torch.div(host, divisor)
    else:
        # The public spelling may send a wrapped number to div.Tensor.
        op = torch.div if form == "wrapped" else torch.ops.aten.div.Scalar
        actual, expected = op(data, 2), op(host, 2)
    assert actual.device == DEVICE
    torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.parametrize("dtype", [torch.bool, torch.int32])
@pytest.mark.parametrize("op", [torch.sum, torch.cumsum])
def test_integral_reductions_promote_to_long(dtype, op):
    host = torch.tensor([[0, 1, 1], [1, 0, 1]], dtype=dtype)
    data = host.to(DEVICE)
    result = op(data, dim=-1)
    assert result.device == DEVICE
    assert result.dtype == torch.int64
    torch.testing.assert_close(result.cpu(), op(host, dim=-1))


def test_sum_widens_before_accumulation():
    limits = torch.iinfo(torch.int32)
    host = torch.tensor([[limits.max, 1], [limits.min, -1]], dtype=torch.int32)
    data = host.to(DEVICE)
    result = data.sum(dim=-1, keepdim=True)
    assert result.device == DEVICE
    torch.testing.assert_close(result.cpu(), host.sum(dim=-1, keepdim=True))
    explicit = data.sum(dim=-1, dtype=torch.int32)
    assert explicit.device == DEVICE
    torch.testing.assert_close(explicit.cpu(), host.sum(dim=-1, dtype=torch.int32))


def test_mm_observes_inplace_weight_update():
    x = torch.ones((1, 1024), dtype=torch.float16)
    w = torch.eye(1024, dtype=x.dtype)
    data, weight = x.to(DEVICE), w.to(DEVICE)
    for clear in (False, True):
        if clear:
            weight.zero_()
            w.zero_()
        result = data @ weight
        assert result.device == DEVICE
        torch.testing.assert_close(result.cpu(), x @ w, atol=1e-3, rtol=1e-3)
