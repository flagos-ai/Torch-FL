# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch


@pytest.mark.anyplatform
@pytest.mark.parametrize("k", [2**20 + 1, 513], ids=["large-k", "large-merge"])
def test_kthvalue_handles_oversized_topk_tiles(k):
    device = torch.device("flagos:0")
    source = torch.randn(2**21, generator=torch.Generator().manual_seed(0))
    expected = torch.kthvalue(source, k)
    actual = torch.kthvalue(source.to(device), k)

    assert actual.values.device == actual.indices.device == device
    assert actual.values.shape == actual.indices.shape == ()
    assert actual.indices.dtype == torch.int64
    index = actual.indices.cpu()
    assert 0 <= index.item() < source.numel()
    torch.testing.assert_close(actual.values.cpu(), expected.values, rtol=0, atol=0)
    torch.testing.assert_close(actual.values.cpu(), source[index], rtol=0, atol=0)
    assert actual.values.untyped_storage().nbytes() == actual.values.element_size()
    assert actual.indices.untyped_storage().nbytes() == actual.indices.element_size()


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    ("dtype", "k", "keepdim"),
    [
        (torch.float32, 1025, False),
        (torch.float32, 4096, True),
        (torch.int64, 2049, False),
    ],
    ids=["finite-ties", "signed-nan", "int64"],
)
def test_kthvalue_preserves_nonlast_axis_values_and_indices(dtype, k, keepdim):
    device = torch.device("flagos:0")
    backing = torch.arange(4096 * 2 * 6, dtype=torch.int64).reshape(4096, 2, 6)
    if dtype == torch.float32:
        backing = (backing.remainder(128) - 50).float()
        backing[0] = -float("nan")
        backing[1] = float("nan")
        backing[2] = float("inf")
        backing[3] = -float("inf")
    else:
        backing += 2**40
    source = backing[:, :, ::2]
    actual = torch.kthvalue(backing.to(device)[:, :, ::2], k, dim=0, keepdim=keepdim)
    expected = torch.kthvalue(source, k, dim=0, keepdim=keepdim)

    assert actual.values.device == actual.indices.device == device
    assert actual.indices.dtype == torch.int64
    indices = actual.indices.cpu()
    assert ((indices >= 0) & (indices < source.size(0))).all()
    index_along_axis = indices if keepdim else indices.unsqueeze(0)
    selected = source.gather(0, index_along_axis)
    if not keepdim:
        selected = selected.squeeze(0)
    torch.testing.assert_close(
        actual.values.cpu(), expected.values, rtol=0, atol=0, equal_nan=True
    )
    torch.testing.assert_close(
        actual.values.cpu(), selected, rtol=0, atol=0, equal_nan=True
    )


@pytest.mark.anyplatform
def test_kthvalue_large_selection_backpropagates_to_its_selected_index():
    device = torch.device("flagos:0")
    source = torch.arange(4096, dtype=torch.float32)
    operand = source.to(device).detach().requires_grad_()
    actual = torch.kthvalue(operand, 1025)
    upstream = torch.tensor(2.0, dtype=source.dtype)

    (gradient,) = torch.autograd.grad(actual.values, operand, upstream.to(device))
    expected = torch.zeros_like(source)
    expected[1024] = upstream
    assert actual.indices.cpu().item() == 1024
    assert gradient.device == device
    torch.testing.assert_close(gradient.cpu(), expected, rtol=0, atol=0)
