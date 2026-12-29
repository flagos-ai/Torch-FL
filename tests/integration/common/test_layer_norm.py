# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch


@pytest.mark.anyplatform
def test_layer_norm_returns_normalized_values_and_saved_statistics():
    rng = torch.Generator().manual_seed(0)
    source = torch.randn((2, 2048), dtype=torch.float32, generator=rng)
    weight = torch.randn(2048, dtype=torch.float32, generator=rng)
    bias = torch.randn(2048, dtype=torch.float32, generator=rng)
    device = torch.device("flagos:0")

    expected = torch.native_layer_norm(source, (2048,), weight, bias, 1e-5)
    actual = torch.native_layer_norm(
        source.to(device), (2048,), weight.to(device), bias.to(device), 1e-5
    )

    for result, reference in zip(actual, expected, strict=True):
        assert result.device == device
        assert result.dtype == torch.float32
        torch.testing.assert_close(result.cpu(), reference, rtol=2e-5, atol=3e-6)


@pytest.mark.anyplatform
@pytest.mark.parametrize("width", [320, 1280])
@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("nonfinite", [False, True])
def test_layer_norm_sensitive_rows(width, affine, nonfinite):
    rng = torch.Generator().manual_seed(317)
    x = torch.randn(3, 7, width, generator=rng)
    if nonfinite:
        x[0, 0, 0] = float("nan")
        x[0, 1, 0] = float("inf")
    else:
        x = x * 1e-4 + 3.0
    x = x.transpose(0, 1)
    weight = torch.randn(width, generator=rng) if affine else None
    bias = torch.randn(width, generator=rng) if affine else None

    def run(device):
        return torch.native_layer_norm(
            x.to(device),
            (width,),
            weight.to(device) if affine else None,
            bias.to(device) if affine else None,
            1e-5,
        )

    device = torch.device("flagos:0")
    for actual, expected in zip(run(device), run("cpu"), strict=True):
        assert actual.device == device
        torch.testing.assert_close(
            actual.cpu(), expected, rtol=1e-4, atol=1e-5, equal_nan=True
        )
