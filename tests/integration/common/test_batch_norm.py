# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import itertools

import pytest
import torch


@pytest.mark.anyplatform
@pytest.mark.parametrize("mask", list(itertools.product((False, True), repeat=3)))
def test_batch_norm_backward_respects_training_output_mask(mask):
    device = torch.device("flagos:0")
    source = (
        torch.linspace(-1.2, 1.4, 72, dtype=torch.float32).reshape(2, 4, 3, 3).cos()
    )
    upstream = torch.linspace(-0.8, 1.1, 72, dtype=torch.float32).reshape_as(source)
    weight = torch.tensor([0.4, -0.8, 1.1, 1.3], dtype=torch.float32)
    eps = 1e-5
    _, mean, invstd = torch.ops.aten.native_batch_norm.default(
        source, weight, None, None, None, True, 0.1, eps
    )
    backward = torch.ops.aten.native_batch_norm_backward.default
    expected = backward(
        upstream, source, weight, None, None, mean, invstd, True, eps, mask
    )
    actual = backward(
        upstream.to(device),
        source.to(device),
        weight.to(device),
        None,
        None,
        mean.to(device),
        invstd.to(device),
        True,
        eps,
        mask,
    )

    for requested, result, reference in zip(mask, actual, expected):
        if requested:
            assert result.device == device
            torch.testing.assert_close(result.cpu(), reference, rtol=1e-5, atol=1e-5)
        else:
            assert result is None
            assert reference is None
