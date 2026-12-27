# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch


def rotary_parts(x, weight, angles):
    """Keep the two RoPE terms separate to expose a corrupted RMS denominator."""
    phases = angles.transpose(1, 2).repeat(1, 1, 2)
    sin = phases.sin().to(x.dtype).unsqueeze(1)
    cos = phases.cos().to(x.dtype).unsqueeze(1)
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)
    y = (y * (1.0 + weight.float())).to(x.dtype).transpose(1, 2)
    prefix = y[..., :64]
    rotated = torch.cat((-prefix[..., 32:], prefix[..., :32]), dim=-1)
    return (
        (prefix * cos).transpose(1, 2).contiguous(),
        (rotated * sin).transpose(1, 2).contiguous(),
    )


def rotary_inputs(length):
    return (
        torch.ones(1, length, 2, 256, dtype=torch.bfloat16),
        torch.zeros(256, dtype=torch.bfloat16),
        torch.full((1, 32, length), torch.pi / 2),
    )


def check_rotary_parts(fn, length, device):
    host = rotary_inputs(length)
    inputs = [t.to(device) for t in host]
    outputs = fn(*inputs)
    for actual, expected in zip(outputs, rotary_parts(*host), strict=True):
        assert actual.device == inputs[0].device
        assert actual.is_contiguous()
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=1e-6)
    for value, original in zip(inputs, host, strict=True):
        torch.testing.assert_close(value.cpu(), original, rtol=0, atol=0)
