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
