# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""FP32 layer normalization for Hygon rows sensitive to mean rounding."""

import torch
import triton
import triton.language as tl


@triton.jit
def _moments(ptr, LANES: tl.constexpr, STEPS: tl.constexpr):
    lane = tl.arange(0, LANES)
    mean = tl.full((LANES,), 0.0, tl.float32)
    m2 = tl.full((LANES,), 0.0, tl.float32)
    for i in tl.static_range(STEPS):
        x = tl.load(ptr + i * LANES + lane)
        delta = x - mean
        mean = tl.fma(delta, 1.0 / (i + 1), mean)
        m2 = tl.fma(delta, x - mean, m2)
    return mean, m2


@triton.jit
def _merge(a, av, b, bv, A: tl.constexpr, B: tl.constexpr):
    delta = b - a
    shift = delta * (B / (A + B))
    return a + shift, tl.fma(delta * A, shift, av + bv)


@triton.jit
def _tree(ptr, LANES: tl.constexpr, GROUPS: tl.constexpr):
    if GROUPS == 1:
        return _moments(ptr, LANES, 16)
    else:
        a, av = _tree(ptr, LANES, GROUPS // 2)
        b, bv = _tree(ptr + LANES * 8 * GROUPS, LANES, GROUPS // 2)
        return _merge(a, av, b, bv, 8 * GROUPS, 8 * GROUPS)


@triton.jit
def _norm(
    X, W, B, Y, M, R, eps, N: tl.constexpr, LANES: tl.constexpr, GROUPS: tl.constexpr
):
    row = tl.program_id(0)
    ptr = X + row * N
    # Accumulate 16 vectors at a time and fold the remainder first, following
    # the CPU reference. One ulp of mean error is amplified by inverse std.
    a, av = _tree(ptr, LANES, GROUPS)
    tail: tl.constexpr = N // LANES - GROUPS * 16
    if tail > 16:
        b, bv = _tree(ptr + GROUPS * 16 * LANES, LANES, tail // 16)
    else:
        b, bv = _moments(ptr + GROUPS * 16 * LANES, LANES, tail)
    means, variances = _merge(b, bv, a, av, tail, GROUPS * 16)
    lane = tl.arange(0, LANES)
    mean = 0.0
    m2 = 0.0
    for i in tl.static_range(LANES):
        delta = tl.sum(tl.where(lane == i, means, 0.0), 0) - mean
        var = tl.sum(tl.where(lane == i, variances, 0.0), 0)
        mean = tl.fma(delta, 1.0 / (i + 1), mean)
        m2 += var + delta * delta * (1.0 / (i + 1)) * (i * (N // LANES))
    rstd = 1.0 / tl.sqrt(m2 / N + eps)
    tl.store(M + row, mean)
    tl.store(R + row, rstd)
    col = tl.arange(0, tl.constexpr(triton.next_power_of_2(N)))
    mask = col < N
    y = (tl.load(ptr + col, mask, 0.0) - mean) * rstd
    if W is not None:
        y *= tl.load(W + col, mask, 0.0)
    if B is not None:
        y += tl.load(B + col, mask, 0.0)
    tl.store(Y + row * N + col, y, mask)


def layer_norm(x, weight, bias, eps):
    x = x.contiguous()
    n = x.shape[-1]
    y = torch.empty_like(x)
    mean = x.new_empty((*x.shape[:-1], 1))
    rstd = torch.empty_like(mean)
    lanes = 8
    # Both measured widths have a power-of-two prefix and a shorter tail.
    groups = 1 << ((n // (16 * lanes)).bit_length() - 1)
    _norm[(mean.numel(),)](
        x,
        weight.contiguous() if weight is not None else None,
        bias.contiguous() if bias is not None else None,
        y,
        mean,
        rstd,
        eps,
        n,
        lanes,
        groups,
        num_warps=1,
    )
    return y, mean, rstd
