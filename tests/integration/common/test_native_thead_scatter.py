# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the T-Head scatter hosts that use rank-generated kernels."""

import pytest
import torch

import torch_fl
from tests.integration.common._native_host import run_native_host_case
from torch_fl._platform import build_info, detect_platform


def _check_thead_scatter():
    device = torch.device("flagos", torch.flagos.current_device())
    inp = torch.full((3, 2, 4), 0.5)
    src = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4) / 4
    positions = torch.tensor([2, 0], dtype=torch.int64)
    index = positions.view(2, 1, 1).expand_as(src)
    device_src = src.to(device)
    device_index = positions.to(device).view(2, 1, 1).expand_as(device_src)

    torch_fl.native_host.require_native_enqueues()
    before = torch_fl.native_host.enqueue_origins()
    for name in ("scatter", "scatter_", "scatter_add", "scatter_add_"):
        cpu = inp.clone()
        target = inp.to(device)
        expected = getattr(cpu, name)(0, index, src)
        result = getattr(target, name)(0, device_index, device_src)
        assert (result is target) == name.endswith("_")
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(target.cpu(), cpu, rtol=0, atol=0)

    after = torch_fl.native_host.enqueue_origins()
    assert after["python"] == before["python"]
    assert sum(after["native"].values()) > sum(before["native"].values())


@pytest.mark.anyplatform
def test_thead_native_scatter(pytestconfig):
    if detect_platform() == "ppu" and build_info().native_hosts:
        run_native_host_case(_check_thead_scatter, pytestconfig)
