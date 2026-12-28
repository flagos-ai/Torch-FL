# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check empty-input all reductions against PyTorch on every platform."""

import pytest
import torch
import torch_fl  # noqa: F401


DEVICE = "flagos:0"
pytestmark = pytest.mark.anyplatform


def _assert_empty_all(host, **kwargs):
    device_input = host.to(DEVICE)
    expected = torch.all(host, **kwargs)
    actual = torch.all(device_input, **kwargs)
    assert actual.device == device_input.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def test_all_empty_tensor():
    _assert_empty_all(torch.empty(0, dtype=torch.bool))


@pytest.mark.parametrize(
    "shape, dim",
    [
        ((0, 3), 0),
        ((2, 0, 3), 1),
        ((0, 2), -1),
        ((0, 3), (0, 1)),
    ],
)
def test_all_empty_dimensions(shape, dim):
    _assert_empty_all(torch.empty(shape, dtype=torch.float32), dim=dim)


@pytest.mark.parametrize("keepdim", [False, True])
def test_all_dim_empty_reduction_with_keepdim(keepdim):
    _assert_empty_all(torch.empty(3, 0, dtype=torch.float32), dim=-1, keepdim=keepdim)


@pytest.mark.parametrize("shape", [(0, 0), (3, 0), (0, 3)])
@pytest.mark.parametrize("dtype", [torch.bool, torch.float32, torch.uint8])
def test_all_empty_full_reduction(shape, dtype):
    _assert_empty_all(torch.empty(shape, dtype=dtype))


@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8])
def test_all_empty_dim_reduction(dtype):
    _assert_empty_all(torch.empty(0, 3, dtype=dtype), dim=0)


@pytest.mark.parametrize("dim", [0, 1, -1, (0, 1), (1, 2), None, ()])
@pytest.mark.parametrize("keepdim", [False, True])
def test_all_empty_results_keep_their_shape(dim, keepdim):
    _assert_empty_all(torch.empty(2, 0, 3, dtype=torch.uint8), dim=dim, keepdim=keepdim)


def test_all_empty_rejects_duplicate_dims():
    host = torch.empty(2, 0, 3, dtype=torch.bool)
    for tensor in (host, host.to(DEVICE)):
        with pytest.raises(RuntimeError, match="dim 1 appears multiple times"):
            torch.all(tensor, dim=(1, -2))
