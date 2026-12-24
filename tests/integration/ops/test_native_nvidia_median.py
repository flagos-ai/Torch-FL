# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_fl  # noqa: F401


pytestmark = [pytest.mark.nvidia, pytest.mark.native_source_host, pytest.mark.flaggems]


@pytest.mark.parametrize("width", [16384, 16385, 127618, 127619])
@pytest.mark.parametrize("nan", [None, float("nan"), -float("nan")])
def test_flat_bf16_median(width, nan):
    # Even counts distinguish the lower median from the upper one.
    x = torch.ones((width, 2), dtype=torch.bfloat16)
    x[::2, 0] = -1
    if nan is not None:
        x[width // 3, 0] = nan
    actual = x.to("flagos:0")[:, 0].median()
    assert actual.device.type == "flagos"
    torch.testing.assert_close(
        actual.cpu(), x[:, 0].median(), rtol=0, atol=0, equal_nan=True
    )
