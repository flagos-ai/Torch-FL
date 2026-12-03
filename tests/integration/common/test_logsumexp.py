# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the same logsumexp reduction contract on every platform."""

import pytest
import torch
import torch_fl  # noqa: F401


DEVICE = "flagos:0"
pytestmark = pytest.mark.anyplatform


def _assert_logsumexp(host, tensor, dim, keepdim):
    expected = torch.logsumexp(host, dim=dim, keepdim=keepdim)
    actual = torch.logsumexp(tensor, dim=dim, keepdim=keepdim)
    assert actual.device == tensor.device
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == torch.float32
    torch.testing.assert_close(
        actual.cpu(), expected, rtol=1e-6, atol=1e-6, equal_nan=True
    )
    return expected, actual


@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize(
    "shape,dim",
    [
        pytest.param((2, 0), 1, id="empty-reduced-axis"),
        pytest.param((0, 2), 1, id="empty-unreduced-axis"),
        pytest.param((2, 0, 3), (0, 1), id="empty-among-reduced-axes"),
        pytest.param((2, 0, 3), (0, -1), id="empty-between-reduced-axes"),
        pytest.param((2, 0), [], id="empty-all-axes"),
    ],
)
def test_logsumexp_empty_reductions(shape, dim, keepdim):
    host = torch.empty(shape, dtype=torch.float32)
    _assert_logsumexp(host, host.to(DEVICE), dim, keepdim)


@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("dim", [0, -1])
def test_logsumexp_scalar_axes(dim, keepdim):
    host = torch.tensor(0.75, dtype=torch.float32)
    _assert_logsumexp(host, host.to(DEVICE), dim, keepdim)


def test_logsumexp_empty_dim_list_keeps_all_reduced_axes():
    host = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 4
    _assert_logsumexp(host, host.to(DEVICE), [], keepdim=True)


def test_logsumexp_empty_dim_list_without_keepdim_raises():
    host = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 4
    for tensor in (host, host.to(DEVICE)):
        with pytest.raises(RuntimeError, match="doesn't match the broadcast shape"):
            torch.logsumexp(tensor, dim=[])


@pytest.mark.parametrize(
    "dim,error,message",
    [
        pytest.param((1, -2), RuntimeError, "appears multiple times", id="duplicate"),
        pytest.param((0, 3), IndexError, "Dimension out of range", id="out-of-range"),
    ],
)
@pytest.mark.parametrize("shape", [(2, 0, 3), (2, 3, 4)])
def test_logsumexp_rejects_invalid_dims(shape, dim, error, message):
    host = torch.zeros(shape, dtype=torch.float32)
    for tensor in (host, host.to(DEVICE)):
        with pytest.raises(error, match=message):
            torch.logsumexp(tensor, dim=dim)


@pytest.mark.parametrize("dim", [0, -1])
def test_logsumexp_nonfinite_rows(dim):
    inf, nan = float("inf"), float("nan")
    host = torch.tensor(
        [
            [inf, 0.0, -inf, 2.0],
            [-inf, -inf, -inf, -inf],
            [nan, 0.0, -inf, -1.0],
            [nan, inf, 2.0, -inf],
            [3.0, -inf, -1.0, -inf],
        ],
        dtype=torch.float32,
    )
    if dim == 0:
        host = host.T.contiguous()
    _assert_logsumexp(host, host.to(DEVICE), dim, keepdim=False)


def test_logsumexp_transposed_input_and_gradients():
    source = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 4 - 1
    host = source.T.requires_grad_()
    tensor = source.to(DEVICE).T.requires_grad_()
    assert not tensor.is_contiguous()
    expected, actual = _assert_logsumexp(host, tensor, 0, keepdim=False)

    grad = torch.tensor([0.5, -0.25, 1.0], dtype=torch.float32)
    (expected_grad,) = torch.autograd.grad(expected, host, grad)
    (actual_grad,) = torch.autograd.grad(actual, tensor, grad.to(tensor.device))
    assert actual_grad.device == tensor.device
    torch.testing.assert_close(actual_grad.cpu(), expected_grad, rtol=1e-6, atol=1e-6)


def _assert_logsumexp_out(host, tensor, dim, keepdim=False):
    expected = torch.logsumexp(host, dim=dim, keepdim=keepdim)
    expected_storage = torch.full(
        (expected.numel() * 2 + 1,), -19.0, dtype=torch.float32
    )
    expected_out = expected_storage[1::2].view(expected.shape)
    storage = expected_storage.to(tensor.device, copy=True)
    out = storage.as_strided(
        expected_out.shape, expected_out.stride(), expected_out.storage_offset()
    )
    pointer = out.untyped_storage().data_ptr()

    assert (
        torch.logsumexp(host, dim=dim, keepdim=keepdim, out=expected_out)
        is expected_out
    )
    assert torch.logsumexp(tensor, dim=dim, keepdim=keepdim, out=out) is out

    assert out.device == tensor.device
    assert out.dtype == expected_out.dtype == torch.float32
    assert out.shape == expected_out.shape
    assert out.stride() == expected_out.stride()
    assert out.storage_offset() == expected_out.storage_offset()
    assert out.untyped_storage().data_ptr() == pointer
    torch.testing.assert_close(
        storage.cpu(), expected_storage, rtol=1e-6, atol=1e-6, equal_nan=True
    )


def test_logsumexp_out_reduces_empty_axis():
    host = torch.empty((2, 0), dtype=torch.float32)
    _assert_logsumexp_out(host, host.to(DEVICE), dim=1, keepdim=True)


def test_logsumexp_out_accepts_scalar():
    host = torch.tensor(0.75, dtype=torch.float32)
    _assert_logsumexp_out(host, host.to(DEVICE), dim=-1)


def test_logsumexp_out_nonfinite_transposed_input():
    inf, nan = float("inf"), float("nan")
    source = torch.tensor(
        [[inf, 0.0, -inf], [nan, inf, 2.0], [3.0, -inf, -1.0]],
        dtype=torch.float32,
    )
    _assert_logsumexp_out(source.T, source.to(DEVICE).T, dim=0)


def test_logsumexp_empty_integral_input_promotes():
    host = torch.empty((2, 0), dtype=torch.long)
    _assert_logsumexp(host, host.to(DEVICE), dim=1, keepdim=False)


@pytest.mark.parametrize("width", [32_768, 32_769])
def test_logsumexp_long_inner_axis(width):
    rng = torch.Generator().manual_seed(829)
    host = torch.randn((1, width), generator=rng)
    expected = torch.logsumexp(host, dim=-1)
    device = host.to("flagos:0")
    actual = torch.logsumexp(device, dim=-1)

    assert actual.device == device.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-6, atol=1e-6)
