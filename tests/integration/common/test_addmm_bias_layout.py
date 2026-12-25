# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_fl  # noqa: F401 -- registers the accelerator

DEVICE = "flagos:0"


def _matrix_storage(dtype):
    left = (torch.arange(128).reshape(32, 4) % 9 - 4).to(dtype) / 8
    right = (torch.arange(256).reshape(8, 32) % 7 - 3).to(dtype) / 16
    return left, right


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bias_shape", [(8,), (4, 1)], ids=["row-bias", "column-bias"])
def test_addmm_broadcasts_bias_with_transposed_matrices(dtype, bias_shape):
    left, right = _matrix_storage(dtype)
    bias = torch.arange(bias_shape[0], dtype=dtype).reshape(bias_shape) / 8
    device_left, device_right = (tensor.to(DEVICE).t() for tensor in (left, right))
    assert not device_left.is_contiguous()
    assert not device_right.is_contiguous()

    actual = torch.addmm(
        bias.to(DEVICE), device_left, device_right, alpha=-0.5, beta=0.25
    )
    expected = torch.addmm(bias, left.t(), right.t(), alpha=-0.5, beta=0.25)

    assert actual.device == device_left.device
    torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_linear_with_bias_and_batched_input(dtype):
    left, weight = _matrix_storage(dtype)
    inputs = left.t().contiguous().reshape(1, 4, 32)
    bias = torch.arange(weight.size(0), dtype=dtype) / 16
    device_inputs = inputs.to(DEVICE)
    actual = torch.nn.functional.linear(
        device_inputs, weight.to(DEVICE), bias.to(DEVICE)
    )
    expected = torch.nn.functional.linear(inputs, weight, bias)

    assert actual.device == device_inputs.device
    torch.testing.assert_close(actual.cpu(), expected)
