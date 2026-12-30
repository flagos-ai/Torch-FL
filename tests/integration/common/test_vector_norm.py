# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_fl  # noqa: F401


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "dim,keepdim", [(1, True), (-1, False), (0, True), (None, False)]
)
def test_double_vector_norm(dim, keepdim):
    host = torch.randn(
        7, 11, dtype=torch.float64, generator=torch.Generator().manual_seed(35)
    )
    device = host.to("flagos:0")
    for x, y in (
        (host, device),
        (host[1:, ::2], device[1:, ::2]),
        (host[:, :0], device[:, :0]),
    ):
        expected = torch.linalg.vector_norm(x, ord=2, dim=dim, keepdim=keepdim)
        actual = torch.linalg.vector_norm(y, ord=2, dim=dim, keepdim=keepdim)
        assert actual.device == device.device
        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-9, atol=1e-9)
