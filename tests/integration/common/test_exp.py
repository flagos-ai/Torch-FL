# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch


@pytest.mark.anyplatform
@pytest.mark.parametrize("overload", ["functional", "inplace", "out"])
def test_exp_preserves_float64_range_and_precision(overload):
    device = torch.device("flagos:0")
    samples = torch.tensor(
        [
            [0.3, 90.0, 700.0, -90.0],
            [1e-9, -700.0, -705.0, -746.0],
            [float("inf"), float("-inf"), float("nan"), 710.0],
            [709.782712893384, 709.7827128933841, -745.0, -744.0],
        ],
        dtype=torch.float64,
    )
    reference = samples.exp()
    cpu_backing = torch.full((samples.size(0), 8), -17.0, dtype=samples.dtype)
    cpu_backing[:, ::2] = samples
    backing = cpu_backing.to(device)
    operand = backing[:, ::2]
    untouched = cpu_backing

    if overload == "functional":
        result = operand.exp()
    elif overload == "inplace":
        result = operand.exp_()
        assert result is operand
        untouched = cpu_backing.clone()
        untouched[:, ::2] = reference
    else:
        initial = torch.full_like(cpu_backing, -7.0)
        destination = initial.to(device)
        out = destination[:, 1::2]
        result = torch.exp(operand, out=out)
        assert result is out
        assert result.data_ptr() == out.data_ptr()
        initial[:, 1::2] = reference
        torch.testing.assert_close(
            destination.cpu(), initial, rtol=2e-12, atol=0, equal_nan=True
        )

    assert result.device == device
    torch.testing.assert_close(
        result.cpu(), reference, rtol=2e-12, atol=0, equal_nan=True
    )
    torch.testing.assert_close(
        backing.cpu(), untouched, rtol=2e-12, atol=0, equal_nan=True
    )


@pytest.mark.anyplatform
def test_exp_float64_out_resizes_and_casts():
    device = torch.device("flagos:0")
    source = torch.tensor([0.3, 20.0, 90.0], dtype=torch.float64)
    out = torch.empty(0, device=device, dtype=torch.float32)

    assert torch.exp(source.to(device), out=out) is out
    assert out.device == device
    torch.testing.assert_close(out.cpu(), source.exp().float(), rtol=2e-6, atol=0)


@pytest.mark.anyplatform
def test_exp_float64_finite_difference_matches_reference():
    device = torch.device("flagos:0")
    source = torch.tensor([[0.1, 0.3, 0.7], [1.0, 2.0, 10.0]], dtype=torch.float64)
    step = 1e-6
    positive = (source + step).to(device).exp().cpu()
    negative = (source - step).to(device).exp().cpu()

    torch.testing.assert_close(
        (positive - negative) / (2 * step), source.exp(), rtol=1e-5, atol=1e-5
    )


@pytest.mark.anyplatform
def test_exp_backward_float32_matches_reference():
    device = torch.device("flagos:0")
    source = torch.tensor([0.1, 0.3, 0.7, 2.0], dtype=torch.float32)
    operand = source.to(device).detach().requires_grad_()
    upstream = torch.tensor([-0.4, 0.6, 1.5, 1.25], dtype=source.dtype)
    derivative = torch.autograd.grad(operand.exp(), operand, upstream.to(device))[0]

    assert derivative.device == device
    torch.testing.assert_close(
        derivative.cpu(), source.exp() * upstream, rtol=2e-6, atol=0
    )
