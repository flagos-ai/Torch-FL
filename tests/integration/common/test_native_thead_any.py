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
    for input, dimensions in (
        (cpu, (None, (), (1,), (0, -1))),
        (byte, (None, (), (0, 2))),
        (torch.empty((3, 0, 2)), (None, (1,), (0, 2))),
        (torch.tensor(7, dtype=torch.uint8), (None, (), (-1,))),
    ):
        value = input.to(device)
        for dims in dimensions:
            for keepdim in (False, True):
                expected = op(input, dims, keepdim)
                result = op(value, dims, keepdim)
                torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)

    with pytest.raises(RuntimeError, match="appears multiple times"):
        op(cpu.to(device), [0, 0])
    assert torch_fl.native_host.enqueue_origins()["python"] == before


@pytest.mark.anyplatform
def test_thead_native_any_dims(pytestconfig):
    if detect_platform() == "ppu" and build_info().native_hosts:
        run_native_host_case(_check_thead_any_dims, pytestconfig)


def _check_thead_any_out():
    device = torch.device("flagos", torch.flagos.current_device())
    torch_fl.native_host.require_native_enqueues()
    before = torch_fl.native_host.enqueue_origins()["python"]
    hits = torch.ops.flagos.native_source_typed_hits
    op = torch.ops.aten.any
    cpu = torch.zeros((2, 3, 4), dtype=torch.bfloat16).transpose(0, 1)
    cpu[1, 1, 2] = float("nan")
    byte = torch.tensor([[0, 7], [0, 0]], dtype=torch.uint8)

    for overload, source, args, dtype in (
        (op.all_out, cpu, (), torch.bool),
        (op.out, byte, (-1, False), torch.bool),
        (op.dims_out, cpu, ((0, -1), True), torch.bool),
        (op.dims_out, byte, ((), False), torch.uint8),
        (op.dims_out, torch.empty(3, 0, 2), ((1,), False), torch.bool),
        (op.dims_out, torch.empty(3, 0, 2), ((0, 2), False), torch.bool),
        (op.all_out, torch.tensor([0.5, 0.0]), (), torch.uint8),
        (op.all_out, torch.tensor(0.5), (), torch.uint8),
    ):
        expected = overload(source, *args, out=torch.empty(0, dtype=dtype))
        value = source.to(device)
        output = torch.empty(0, device=device, dtype=dtype)
        count = hits("aten::any.dim")
        assert overload(value, *args, out=output) is output
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
        if source.numel() > 1 and (not args or args[0] != ()):
            assert hits("aten::any.dim") > count

    backing = torch.ones(4, dtype=torch.bool).to(device)
    output = backing[::2]
    assert op.out(byte.to(device), 0, out=output) is output
    assert output.stride() == (2,)
    torch.testing.assert_close(backing.cpu(), torch.tensor([False, True, True, True]))
    with pytest.raises(RuntimeError, match="only supports bool"):
        op.all_out(
            byte.to(device), out=torch.empty(0, dtype=torch.int32, device=device)
        )
    with pytest.raises(RuntimeError, match="appears multiple times"):
        op.dims_out(cpu.to(device), [0, 0], out=output)
    assert torch_fl.native_host.enqueue_origins()["python"] == before


@pytest.mark.anyplatform
def test_thead_native_any_out(pytestconfig):
    if detect_platform() == "ppu" and build_info().native_hosts:
        run_native_host_case(_check_thead_any_out, pytestconfig)
