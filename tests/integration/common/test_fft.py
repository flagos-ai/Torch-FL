# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fourier transforms must preserve the input, even for an inverse real plan."""

import pytest
import torch
import torch_fl  # noqa: F401


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "op,dtype,n,dim,norm",
    [
        (torch.fft.fft, torch.float32, None, -1, None),
        (torch.fft.fft, torch.complex64, 11, 0, "forward"),
        (torch.fft.fft, torch.complex128, 5, 0, "ortho"),
        (torch.fft.irfft, torch.complex64, None, -1, "backward"),
        (torch.fft.irfft, torch.complex128, 17, 0, "forward"),
        (torch.fft.rfft, torch.float64, 7, 0, "ortho"),
    ],
)
def test_fft_strided_input(op, dtype, n, dim, norm):
    host = torch.randn(5, 8, dtype=dtype, generator=torch.Generator().manual_seed(817))
    data = host.to("flagos:0")
    expected = op(host.T[:, ::2], n=n, dim=dim, norm=norm)
    actual = op(data.T[:, ::2], n=n, dim=dim, norm=norm)
    assert actual.device == data.device
    tol = 2e-5 if dtype in (torch.float32, torch.complex64) else 1e-11
    torch.testing.assert_close(actual.cpu(), expected, rtol=tol, atol=tol)
    torch.testing.assert_close(data.cpu(), host, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("op", [torch.fft.fft, torch.fft.irfft])
def test_fft_gradient(op):
    rng = torch.Generator().manual_seed(818)
    host = torch.randn(3, 8, dtype=torch.complex64, generator=rng, requires_grad=True)
    data = host.detach().to("flagos:0").requires_grad_()
    expected = op(host)
    actual = op(data)
    grad = torch.randn(expected.shape, dtype=expected.dtype, generator=rng)
    expected.backward(grad)
    actual.backward(grad.to(data.device))
    assert data.grad.device == data.device
    torch.testing.assert_close(data.grad.cpu(), host.grad, rtol=2e-5, atol=2e-5)
