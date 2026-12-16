# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the T-Head multi-axis logical reduction on the Native Host wheel."""

import pytest
import torch

import torch_fl
from tests.integration.common._native_host import run_native_host_case
from torch_fl._platform import build_info, detect_platform


def _check_thead_any_dims():
    device = torch.device("flagos", torch.flagos.current_device())
    torch_fl.native_host.require_native_enqueues()
    before = torch_fl.native_host.enqueue_origins()["python"]
    op = torch.ops.aten.any.dims

    cpu = torch.zeros((2, 3, 4), dtype=torch.bfloat16).transpose(0, 1)
    cpu[1, 1, 2] = float("nan")
    byte = torch.zeros(cpu.shape, dtype=torch.uint8)
    byte[1, 0, 2] = 7
    wide = torch.zeros((3, 129), dtype=torch.bfloat16)
    wide[1, -1] = 1
    for input, dimensions in (
        (cpu, (None, (), (1,), (0, -1))),
        (byte, (None, (), (0, 2))),
        (wide, ((1,),)),
        (torch.empty((3, 0, 2)), (None, (1,), (0, 2))),
        (torch.tensor(7, dtype=torch.uint8), (None, (), (-1,))),
    ):
        value = input.to(device)
        for dims in dimensions:
            for keepdim in (False, True):
                expected = op(input, dims, keepdim)
                result = op(value, dims, keepdim)
                torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
                replay = op(value, dims, keepdim)
                torch.testing.assert_close(replay.cpu(), expected, rtol=0, atol=0)

    with pytest.raises(RuntimeError, match="appears multiple times"):
        op(cpu.to(device), [0, 0])
    assert torch_fl.native_host.enqueue_origins()["python"] == before


@pytest.mark.anyplatform
def test_thead_native_any_dims(pytestconfig):
    if detect_platform() == "ppu" and build_info().native_hosts:
        run_native_host_case(_check_thead_any_dims, pytestconfig)
