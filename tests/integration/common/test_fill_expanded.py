# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_fl  # noqa: F401


@pytest.mark.parametrize("source", ["scalar", "cpu", "device", "alias"])
@pytest.mark.parametrize("width", [0, 4])
def test_fill_expanded_view_updates_only_selected_storage(source, width):
    host = torch.arange(12, dtype=torch.float64)
    host[3] = 5.000001
    device = host.to("flagos:0")
    target = device[1::2].view(1, 6, 1).expand(2, 6, width)
    value = {
        "scalar": host[3].item(),
        "cpu": host[3],
        "device": host[3].to(device.device),
        "alias": device[3],
    }[source]
    host[1::2].view(1, 6, 1).expand(2, 6, width).fill_(host[3].item())
    assert target.fill_(value) is target
    assert target.shape == (2, 6, width)
    assert target.stride() == (0, 2, 0)
    torch.testing.assert_close(device.cpu().view(torch.int64), host.view(torch.int64))
