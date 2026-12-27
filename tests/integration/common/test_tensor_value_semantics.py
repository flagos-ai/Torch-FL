# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare value-dependent ATen behavior with the same CPU inputs on every lane."""

import pytest
import torch
import torch_fl  # noqa: F401

pytestmark = pytest.mark.anyplatform
DEVICE = torch.device("flagos:0")


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_true_division_preserves_fractional_results(dtype):
    host = torch.tensor([3, -3, 5, -5], dtype=dtype)
    data = host.to(DEVICE)
    divisor = torch.tensor([2, 2, -2, -2], dtype=dtype)
    for actual, expected in (
        (torch.div(data, 2), torch.div(host, 2)),
        (torch.div(data, divisor.to(DEVICE)), torch.div(host, divisor)),
    ):
        assert actual.device == DEVICE
        torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.parametrize("dtype", [torch.bool, torch.int32])
def test_integral_reductions_promote_to_long(dtype):
    host = torch.tensor([[0, 1, 1], [1, 0, 1]], dtype=dtype)
    data = host.to(DEVICE)
    for op in (torch.sum, torch.cumsum):
        result = op(data, dim=-1)
        assert result.device == DEVICE
        assert result.dtype == torch.int64
        torch.testing.assert_close(result.cpu(), op(host, dim=-1))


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
