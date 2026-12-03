# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch


@pytest.mark.anyplatform
def test_addmm_combines_matrix_product_and_broadcast_bias():
    device = torch.device("flagos:0")
    left = (torch.arange(16 * 32, dtype=torch.float32).reshape(16, 32) % 7 - 3) / 8
    right = (torch.arange(16 * 32, dtype=torch.float32).reshape(16, 32) % 5 - 2) / 4
    bias = torch.arange(16, dtype=torch.float32) / 16
    expected = torch.addmm(bias, left, right.T, alpha=0.5, beta=-2)

    actual = torch.addmm(
        bias.to(device), left.to(device), right.to(device).T, alpha=0.5, beta=-2
    )

    assert actual.device == device
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-6, atol=1e-6)
