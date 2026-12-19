# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Output buffer semantics shared across devices, with strict MetaX dispatch."""

import pytest
import torch

import torch_fl
from tests.integration.common._native_host import run_native_host_case
from torch_fl._platform import build_info


@torch.no_grad()
def _check_output_buffers(device):
    for dtype in (torch.float32, torch.bfloat16):
        left = torch.arange(12, dtype=dtype).view(4, 3)
        right = left - 5
        a, b = left.to(device), right.to(device)
        backing = torch.full((4, 6), -19, dtype=dtype).to(device)
        out = backing[:, ::2]
        address, stride = out.data_ptr(), out.stride()
        result = torch.add(a, b, alpha=2, out=out)
        assert result is out and result.device == a.device
        assert result.data_ptr() == address and result.stride() == stride
        expected = torch.full((4, 6), -19, dtype=dtype)
        torch.add(left, right, alpha=2, out=expected[:, ::2])
        torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)

        # Three columns keep each row off the MACA dense-cat alignment boundary.
        resized = torch.empty(0, dtype=dtype, device=device)
        assert torch.cat((a, b), dim=-1, out=resized) is resized
        assert resized.device == a.device
        torch.testing.assert_close(
            resized.cpu(), torch.cat((left, right), dim=-1), rtol=0, atol=0
        )
        with pytest.raises(RuntimeError):
            torch.add(a, b, out=torch.empty(a.shape, dtype=torch.int64, device=device))
        with pytest.raises(RuntimeError):
            torch.cat((a[:2], b[:2]), dim=0, out=a)
        with pytest.raises(RuntimeError):
            torch.add(a, b, out=a[:1].expand_as(a))


def _check_native_out():
    torch_fl.native_host.require_native_enqueues()
    origins = torch_fl.native_host.enqueue_origins
    hits = torch.ops.flagos.native_source_typed_hits
    before = origins()
    counts = {op: hits(op) for op in ("aten::add.Tensor", "aten::cat")}
    _check_output_buffers("flagos:0")
    for op, count in counts.items():
        assert hits(op) >= count + 2, op
    after = origins()
    assert after["python"] == before["python"]
    assert sum(after["native"].values()) > sum(before["native"].values())


@pytest.mark.anyplatform
def test_add_cat_output_buffers(pytestconfig):
    if build_info().vendor == "metax":
        run_native_host_case(_check_native_out, pytestconfig)
    else:
        _check_output_buffers("flagos:0")
