# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""The stable sort result must have the layout advertised by ATen."""

import pytest
import torch

import torch_fl  # noqa: F401 -- registers the accelerator


@pytest.mark.anyplatform
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("stable", [False, True])
def test_sort_long_vector_with_repeated_keys(descending, stable):
    host = torch.randint(
        -(343**2), 343**2, (17096,), generator=torch.Generator().manual_seed(1234)
    )
    host[:4] = torch.tensor([-(2**63), 2**63 - 1, 0, -(2**63)])
    data = host.to("flagos")
    options = {"stable": True} if stable else {}
    actual = data.sort(dim=-1, descending=descending, **options)
    expected = host.sort(dim=-1, descending=descending, **options)
    assert actual.values.device == actual.indices.device == data.device
    indices = actual.indices.cpu()
    torch.testing.assert_close(actual.values.cpu(), expected.values, rtol=0, atol=0)
    torch.testing.assert_close(indices.sort().values, torch.arange(host.numel()))
    torch.testing.assert_close(host[indices], expected.values)
    if stable:
        torch.testing.assert_close(indices, expected.indices)
    torch.testing.assert_close(data.cpu(), host)


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.bool, torch.int64, torch.bfloat16])
def test_stable_sort_preserves_transposed_dense_layout(dtype):
    source = torch.tensor([[[[1, 0], [1, 1]]]], dtype=dtype)
    reference = source.transpose(-2, -1)
    tensor = source.to("flagos").transpose(-2, -1)
    assert not tensor.is_contiguous()
    expected = torch.sort(reference, dim=-1, descending=True, stable=True)
    actual = torch.sort(tensor, dim=-1, descending=True, stable=True)
    for result, baseline in zip(actual, expected):
        assert result.device == tensor.device
        assert result.stride() == baseline.stride()
        torch.testing.assert_close(result.cpu(), baseline, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("stable", [False, True])
def test_sort_orders_float_values_and_indices(stable):
    reference = torch.arange(66, dtype=torch.float32).reshape(2, 33)
    if stable:
        reference.remainder_(7)
    tensor = reference.to("flagos")

    options = {"stable": True} if stable else {}
    expected = torch.sort(reference, dim=-1, descending=True, **options)
    actual = torch.sort(tensor, dim=-1, descending=True, **options)
    for result, baseline in zip(actual, expected):
        assert result.device == tensor.device
        torch.testing.assert_close(result.cpu(), baseline, rtol=0, atol=0)
    torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)
