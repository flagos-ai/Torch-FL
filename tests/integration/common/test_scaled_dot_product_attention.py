# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the attention layouts used by Qwen3.5-VL on every platform."""

import pytest
import torch
import torch.nn.functional as F
import torch_fl  # noqa: F401


pytestmark = pytest.mark.anyplatform


@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_square_fp32_attention(width, causal):
    rng = torch.Generator().manual_seed(454)
    host = [torch.randn(1, 2, 64, width, generator=rng) for _ in range(3)]
    device = [x.to("flagos:0") for x in host]
    expected = F.scaled_dot_product_attention(
        *(x.double() for x in host), is_causal=causal
    )
    actual = F.scaled_dot_product_attention(*device, is_causal=causal)
    assert actual.device == device[0].device
    torch.testing.assert_close(actual.cpu(), expected.float(), atol=2e-5, rtol=1e-4)


def _bf16_inputs(*shapes):
    rng = torch.Generator().manual_seed(668)
    return tuple(
        torch.randint(-8, 9, shape, generator=rng).to(torch.bfloat16) / 8
        for shape in shapes
    )


def _assert_sdpa_matches_cpu(host, device, **kwargs):
    expected = F.scaled_dot_product_attention(
        *(tensor.float() for tensor in host), **kwargs
    )
    with torch.no_grad():
        actual = F.scaled_dot_product_attention(*device, **kwargs)

    assert actual.shape == expected.shape
    assert actual.device == device[0].device
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.cpu().float(), expected, rtol=1e-2, atol=3e-3)


def test_scaled_dot_product_attention_transposed_vision_layout():
    # The vision tower forms BHSD inputs by transposing dense BSHD projections.
    shape = (1, 336, 16, 64)
    inputs = _bf16_inputs(shape, shape, shape)
    host = tuple(tensor.transpose(1, 2) for tensor in inputs)
    device = tuple(tensor.to("flagos:0").transpose(1, 2) for tensor in inputs)
    assert all(not tensor.is_contiguous() for tensor in device)

    _assert_sdpa_matches_cpu(host, device)


def test_scaled_dot_product_attention_causal_gqa():
    query_shape = (1, 8, 32, 256)
    kv_shape = (1, 2, 32, 256)
    host = _bf16_inputs(query_shape, kv_shape, kv_shape)
    device = tuple(tensor.to("flagos:0") for tensor in host)

    _assert_sdpa_matches_cpu(host, device, is_causal=True, enable_gqa=True)


def test_scaled_dot_product_attention_noncausal_rectangular():
    query_shape = (2, 4, 33, 128)
    kv_shape = (2, 4, 65, 128)
    host = _bf16_inputs(query_shape, kv_shape, kv_shape)
    device = tuple(tensor.to("flagos:0") for tensor in host)

    _assert_sdpa_matches_cpu(host, device)
