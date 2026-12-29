# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Binary64 exp for devices without a working double exponential intrinsic."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mul_q52(a, b):
    # Two 26-bit limbs keep every intermediate in signed int64.
    ah, bh = a >> 26, b >> 26
    al, bl = a & 67108863, b & 67108863
    cross = ah * bl + al * bh + ((al * bl) >> 26)
    return ah * bh + ((cross + 33554432) >> 26)


@triton.jit
def _exp_bits(
    src,
    dst,
    count,
    shape: tl.constexpr,
    strides: tl.constexpr,
    out_strides: tl.constexpr,
    RANK: tl.constexpr,
    FRAC: tl.constexpr,
    BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    linear = idx.to(tl.int64)
    src_offset = tl.full((BLOCK,), 0, tl.int64)
    dst_offset = tl.full((BLOCK,), 0, tl.int64)
    for d in tl.static_range(RANK):
        coord = linear % shape[d]
        linear = linear // shape[d]
        src_offset += coord * strides[d]
        dst_offset += coord * out_strides[d]
    if RANK == 0:
        src_offset = linear
        dst_offset = linear
    bits = tl.load(src + src_offset, idx < count, other=0)
    mag = bits & 0x7FFFFFFFFFFFFFFF
    exponent = (mag >> 52) - 1023
    mantissa = (mag & 0xFFFFFFFFFFFFF) | 0x10000000000000
    # Only |x| < 1024 needs range reduction. Tiny inputs round to one.
    left = tl.minimum(9, tl.maximum(exponent, 0))
    right = tl.minimum(53, tl.maximum(-exponent, 0))
    x = (mantissa << left) >> right
    # Choose the nearest multiple of log(2) using its Q20 approximation.
    k = ((x >> 32) + 363408) // 726817
    k = tl.where(bits < 0, -k, k)
    r = tl.where(bits < 0, -x, x) - k * 3121657384082680
    # log(2) * 2**52 = 3121657384082680 - 414774 / 2**20 (rounded).
    # The low part keeps adjacent inputs distinct at the overflow boundary.
    r += (k * 414774 + 524288) >> 20
    # Horner coefficients round(2**52 / n!) on [-0.347, 0.347].
    y = tl.full((BLOCK,), 723235, tl.int64)
    y = _mul_q52(y, r) + 9402055
    y = _mul_q52(y, r) + 112824666
    y = _mul_q52(y, r) + 1241071326
    y = _mul_q52(y, r) + 12410713259
    y = _mul_q52(y, r) + 111696419330
    y = _mul_q52(y, r) + 893571354637
    y = _mul_q52(y, r) + 6254999482459
    y = _mul_q52(y, r) + 37529996894754
    y = _mul_q52(y, r) + 187649984473771
    y = _mul_q52(y, r) + 750599937895083
    y = _mul_q52(y, r) + 2251799813685248
    y = _mul_q52(y, r) + 4503599627370496
    y = _mul_q52(y, r) + 4503599627370496
    below = y < 0x10000000000000
    y = tl.where(below, y + y, y)
    biased = tl.where(below, k + BIAS - 1, k + BIAS)
    # Round to nearest even, including gradual underflow in the output format.
    shift = tl.minimum(54, 52 - FRAC + tl.maximum(0, 1 - biased))
    unit = tl.full((BLOCK,), 1, tl.int64)
    half = unit << tl.maximum(0, shift - 1)
    rounded = (y + half - 1 + ((y >> shift) & 1)) >> shift
    rounded = tl.where(shift == 0, y, rounded)
    inf: tl.constexpr = (2 * BIAS + 1) << FRAC
    result = (tl.maximum(biased - 1, 0) << FRAC) + rounded
    result = tl.where(biased >= 2 * BIAS + 1, inf, result)
    result = tl.where(exponent >= 10, tl.where(bits < 0, 0, inf), result)
    result = tl.where(mag > 0x7FF0000000000000, inf | (1 << (FRAC - 1)), result)
    tl.store(dst + dst_offset, result, idx < count)


_FORMATS = {
    torch.float64: (torch.int64, 52, 1023),
    torch.float32: (torch.int32, 23, 127),
    torch.float16: (torch.int16, 10, 15),
    torch.bfloat16: (torch.int16, 7, 127),
}


def exp_double_bits(x, out):
    if out is None:
        out = torch.empty_like(x)
    if not x.numel():
        return out
    storage, frac, bias = _FORMATS[out.dtype]
    if x.is_contiguous() and out.is_contiguous():
        shape, src_stride, dst_stride = (), (), ()
    else:
        shape, src_stride, dst_stride = tuple(x.shape), x.stride(), out.stride()
    _exp_bits[(triton.cdiv(x.numel(), 128),)](
        x.view(torch.int64),
        out.view(storage),
        x.numel(),
        shape,
        src_stride,
        dst_stride,
        len(shape),
        frac,
        bias,
        128,
    )
    return out
