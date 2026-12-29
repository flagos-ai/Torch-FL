# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""T-Head Native Host output overloads use the existing functional routes."""

import pytest
import torch

import torch_fl
from tests.integration.common._native_host import run_native_host_case
from torch_fl._platform import build_info, detect_platform


def _check_thead_out_routes():
    device = torch.device("flagos", torch.flagos.current_device())
    torch_fl.native_host.require_native_enqueues()
    before = torch_fl.native_host.enqueue_origins()["python"]

    def check_output(op, inputs, expected):
        backing = torch.full(
            (*expected.shape[:-1], expected.size(-1) * 2), -9, dtype=expected.dtype
        )
        backing = backing.to(device)
        out = backing[..., ::2]
        strides = out.stride()
        result = op(*inputs, out=out)
        assert result.data_ptr() == out.data_ptr()
        assert result.stride() == strides
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(
            backing[..., 1::2].cpu(), torch.full_like(expected, -9), rtol=0, atol=0
        )
        with pytest.raises(RuntimeError, match="out must have the input dtype"):
            op(
                *inputs,
                out=torch.empty(expected.shape, dtype=torch.int64, device=device),
            )

    for dtype in (torch.float32, torch.bfloat16):
        left = (torch.arange(15).reshape(5, 3) % 7 - 3).to(dtype).T
        right = (torch.arange(10).reshape(2, 5) % 5 - 2).to(dtype).T
        check_output(
            torch.mm, (left.to(device), right.to(device)), torch.mm(left, right)
        )

        batch_left = torch.stack((left, -left))
        batch_right = torch.stack((right, right))
        check_output(
            torch.bmm,
            (batch_left.to(device), batch_right.to(device)),
            torch.bmm(batch_left, batch_right),
        )

        index = torch.tensor([4, 0, 2], dtype=torch.int64)
        check_output(
            torch.index_select,
            (left.to(device), -1, index.to(device)),
            torch.index_select(left, -1, index),
        )

    lhs = torch.empty((3, 0), device=device)
    rhs = torch.empty((0, 2), device=device)
    empty_out = torch.empty((0,), device=device)
    assert torch.mm(lhs, rhs, out=empty_out) is empty_out
    torch.testing.assert_close(empty_out.cpu(), torch.zeros(3, 2), rtol=0, atol=0)
    assert torch_fl.native_host.enqueue_origins()["python"] == before


@pytest.mark.anyplatform
def test_thead_native_out_routes(pytestconfig):
    if detect_platform() == "ppu" and build_info().native_hosts:
        run_native_host_case(_check_thead_out_routes, pytestconfig)
