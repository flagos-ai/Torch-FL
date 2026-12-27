# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the repeated-index gradient from #895 on the installed native hosts."""

import pytest
import torch

import torch_fl
from tests.integration.common._native_host import run_native_host_case


def _check_index_add_layouts():
    device = torch.device("flagos:0")
    torch_fl.native_host.require_native_enqueues()
    before = torch_fl.native_host.enqueue_origins()
    generator = torch.Generator().manual_seed(42)
    host = torch.randn((25, 64, 1, 1152), generator=generator)
    ids = torch.tensor([0] + [1] * 3 + [2] * 5 + [3] * 7 + [4] * 9)
    base = torch.zeros((5, 64, 1, 1152))
    expected = base.double().index_add_(0, ids, host.double()).float()
    index = ids.to(device)
    dense = host.to(device)
    strided = dense.transpose(1, 3).contiguous().transpose(1, 3)
    assert strided.stride() == (73728, 1, 64, 64)
    for source in (dense, strided):
        target = base.to(device)
        result = target.index_add(0, index, source)
        assert result.device == device and result.data_ptr() != target.data_ptr()
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-5, atol=3e-6)
        torch.testing.assert_close(target.cpu(), base)
        assert target.index_add_(0, index, source) is target
        torch.testing.assert_close(target.cpu(), expected, rtol=1e-5, atol=3e-6)

        weight = host[:5].to(device).requires_grad_()
        selected = torch.index_select(weight, 0, index)
        torch.testing.assert_close(selected.cpu(), host[:5].index_select(0, ids))
        (gradient,) = torch.autograd.grad(selected, weight, source)
        assert gradient.device == device
        torch.testing.assert_close(gradient.cpu(), expected, rtol=1e-5, atol=3e-6)

    # Check actual writeback through a gapped view and a non-unit index stride.
    storage = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    values = torch.arange(9, dtype=torch.float32).reshape(3, 3)
    indices = torch.tensor([1, 0, 3, 0, 1])
    backing = storage.to(device)
    view = backing[:, 1::2]
    returned = view.index_add_(0, indices.to(device)[::2], values.to(device).T, alpha=2)
    assert returned is view and returned.stride() == (6, 2)
    storage[:, 1::2].index_add_(0, indices[::2], values.T, alpha=2)
    torch.testing.assert_close(backing.cpu(), storage, rtol=0, atol=0)
    after = torch_fl.native_host.enqueue_origins()
    assert after["python"] == before["python"]
    assert sum(after["native"].values()) > sum(before["native"].values())


@pytest.mark.anyplatform
def test_native_index_add_layouts(pytestconfig):
    run_native_host_case(_check_index_add_layouts, pytestconfig)
