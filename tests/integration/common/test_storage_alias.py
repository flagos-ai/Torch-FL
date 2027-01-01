# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Storage semantics on the public device, independent of vendor bridges."""

import gc
import weakref

import pytest
import torch


pytestmark = pytest.mark.anyplatform
DEVICE = "flagos:0"


def _check_view(actual, expected):
    assert actual.device == torch.device(DEVICE)
    assert actual.stride() == expected.stride()
    assert actual.storage_offset() == expected.storage_offset()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("stop", [1, 5])
def test_shared_views_and_strided_out(stop):
    host = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    base = host.to(DEVICE)
    expected = host[:, 1:stop:2].t()
    expected.add_(2)
    expected_after_add = host.clone()
    expected.add_(3)
    dest = base[:, 1:stop:2].t()
    sibling = base.t()[1:stop:2]
    ptr = base.untyped_storage().data_ptr()
    assert dest.untyped_storage().data_ptr() == ptr
    assert sibling.untyped_storage().data_ptr() == ptr
    before = base._version
    sibling.add_(2)
    assert dest._version == sibling._version == base._version > before
    _check_view(dest, expected_after_add[:, 1:stop:2].t())
    source = dest.clone()
    before = base._version
    assert torch.add(source, 3, out=dest) is dest
    assert dest._version == sibling._version == base._version > before
    assert dest.untyped_storage().data_ptr() == ptr
    _check_view(sibling, host.t()[1:stop:2])
    _check_view(dest, host[:, 1:stop:2].t())
    _check_view(base, host)


def test_zeros_like_preserves_dense_transpose_by_default():
    host = torch.arange(64, dtype=torch.float32).reshape(4, 16)
    view = host.to(DEVICE).t()
    _check_view(torch.zeros_like(view), torch.zeros_like(host.t()))
    _check_view(
        torch.zeros_like(view, memory_format=torch.contiguous_format),
        torch.zeros_like(host.t(), memory_format=torch.contiguous_format),
    )


def test_view_keeps_storage_alive_until_last_reference():
    host = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    base = host.to(DEVICE)
    view = base[1:, 1::2].t()
    reference = weakref.ref(base)
    del base
    gc.collect()
    scratch = torch.zeros_like(host, device=DEVICE)
    _check_view(view, host[1:, 1::2].t())
    view.add_(1)
    _check_view(view, (host + 1)[1:, 1::2].t())
    torch.testing.assert_close(scratch.cpu(), torch.zeros_like(host))
    del view
    gc.collect()
    assert reference() is None
    _check_view(host.to(DEVICE), host)


def test_view_mutation_respects_autograd():
    host = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    for leaf in (host.clone().requires_grad_(), host.to(DEVICE).requires_grad_()):
        with pytest.raises(RuntimeError, match="view of a leaf"):
            leaf[:, 1:].add_(1)
        result = leaf * 2
        result[:, 1:].mul_(3)
        result.sum().backward()
        expected = torch.full_like(host, 6)
        expected[:, 0] = 2
        assert leaf.grad.device == leaf.device
        torch.testing.assert_close(leaf.grad.cpu(), expected)
