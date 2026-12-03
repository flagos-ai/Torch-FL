# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Portable FlagTree kernel for tensorwise FP8 GEMM."""

from importlib.metadata import version

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language.extra import libdevice

from torch_fl._platform import build_info

# The TLE module is supplied by the installed FlagTree distribution.
version("flagtree")


@triton.jit
def _decode_e4m3fn(raw, KEEP_SCALED: tl.constexpr = False):
    # Reinterpret the E4M3FN exponent and fraction as binary16 at 2**-8
    # scale. Widen before rescaling to preserve the FP8 subnormal range.
    byte = raw.to(tl.uint16)
    magnitude = byte & 0x7F
    bits = tl.where(magnitude == 0x7F, 0x7E00, magnitude << 7).to(tl.uint16)
    small = (bits | ((byte & 0x80) << 8)).to(tl.float16, bitcast=True)
    if KEEP_SCALED:
        return small
    return (small.to(tl.float32) * 256.0).to(tl.float16)


@triton.jit
def _encode_e4m3fn(value):
    bits = value.to(tl.uint32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    exponent = (magnitude >> 23).to(tl.int32) - 120
    # Round the significand once, including for subnormals. Bounding the
    # shift handles tiny FP32 values without a shift outside the word.
    shift = tl.minimum(20 + tl.maximum(1 - exponent, 0), 31).to(tl.uint32)
    significand = (magnitude & 0x7FFFFF) | 0x800000
    unit = tl.full((), 1, tl.uint32) << shift
    rounded = significand >> shift
    remainder = significand & (unit - 1)
    half = unit >> 1
    round_up = (remainder > half) | ((remainder == half) & ((rounded & 1) != 0))
    code = ((tl.maximum(exponent, 1) - 1).to(tl.uint32) << 3) + rounded + round_up
    # Native CUDA scaled GEMM rounds to E4M3FN with finite saturation.
    # Keep the NaN code for NaN inputs to the output conversion.
    code = tl.where(magnitude > 0x7F800000, 0x7F, tl.minimum(code, 0x7E))
    return (code | ((bits >> 24) & 0x80)).to(tl.uint8)


@triton.jit
def _epilogue(
    acc,
    scale_a,
    scale_b,
    bias,
    cols,
    n,
    k: tl.constexpr,
    bias_stride: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FP8_OUTPUT: tl.constexpr,
):
    # CUDA returns zeros for an empty K before applying scales or bias.
    value = acc
    if k > 0:
        value *= tl.load(scale_a) * tl.load(scale_b)
        if HAS_BIAS:
            value += tl.load(bias + cols.to(tl.int64) * bias_stride, cols < n, other=0)
    if FP8_OUTPUT:
        value = _encode_e4m3fn(value)
    return value


@triton.jit
def _scaled_mv(
    a,
    b,
    scale_a,
    scale_b,
    bias,
    out,
    n: tl.constexpr,
    k: tl.constexpr,
    am: tl.constexpr,
    ak: tl.constexpr,
    bk: tl.constexpr,
    bn: tl.constexpr,
    om: tl.constexpr,
    on: tl.constexpr,
    bias_stride: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FP8_OUTPUT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K).to(tl.int64)
    pa = a + row * am + inner[None, :] * ak
    pb = b + cols[:, None].to(tl.int64) * bn + inner[None, :] * bk
    acc = tl.full((BLOCK_N, BLOCK_K), 0.0, tl.float32)
    for it in range(tl.cdiv(k, BLOCK_K)):
        if k % BLOCK_K == 0 and n % BLOCK_N == 0:
            x = tl.load(pa)
            y = tl.load(pb)
        else:
            active = inner[None, :] < k - it * BLOCK_K
            x = tl.load(pa, active, other=0)
            y = tl.load(pb, (cols[:, None] < n) & active, other=0)
        acc += _decode_e4m3fn(x).to(tl.float32) * _decode_e4m3fn(y).to(tl.float32)
        pa += BLOCK_K * ak
        pb += BLOCK_K * bk
    # A single wave owns both TLE tiles on each supported backend.
    lo = tle.extract_tile(acc, index=[0, 0], tile_shape=[BLOCK_N, BLOCK_K // 2])
    hi = tle.extract_tile(acc, index=[0, 1], tile_shape=[BLOCK_N, BLOCK_K // 2])
    value = _epilogue(
        tl.sum(lo + hi, axis=1),
        scale_a,
        scale_b,
        bias,
        cols,
        n,
        k,
        bias_stride,
        HAS_BIAS,
        FP8_OUTPUT,
    )
    tl.store(out + row * om + cols.to(tl.int64) * on, value, cols < n)


@triton.jit
def _scaled_mm(
    a,
    b,
    scale_a,
    scale_b,
    bias,
    out,
    m: tl.constexpr,
    n: tl.constexpr,
    k: tl.constexpr,
    am: tl.constexpr,
    ak: tl.constexpr,
    bk: tl.constexpr,
    bn: tl.constexpr,
    om: tl.constexpr,
    on: tl.constexpr,
    bias_stride: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FP8_OUTPUT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CORRECT_GRID: tl.constexpr,
):
    pid = tl.program_id(0)
    row_tiles = tl.cdiv(m, BLOCK_M)
    rows = (pid % row_tiles) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = (pid // row_tiles) * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K).to(tl.int64)
    pa = a + rows[:, None].to(tl.int64) * am + inner[None, :] * ak
    pb = b + cols[:, None].to(tl.int64) * bn + inner[None, :] * bk
    acc = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
    if CORRECT_GRID:
        rhs_min = tl.full((BLOCK_N, BLOCK_K), 127, tl.uint8)
    for it in range(tl.cdiv(k, BLOCK_K)):
        if m % BLOCK_M == 0 and n % BLOCK_N == 0 and k % BLOCK_K == 0:
            x = tl.load(pa)
            y = tl.load(pb)
        else:
            active = inner[None, :] < k - it * BLOCK_K
            x = tl.load(pa, (rows[:, None] < m) & active, other=0)
            y = tl.load(pb, (cols[:, None] < n) & active, other=0)
        if CORRECT_GRID:
            # Subtracting one maps both signed zeros to the sentinel 127.
            magnitude = (y - 1).to(tl.uint8) & 127
            rhs_min = tl.minimum(rhs_min, magnitude)
        lhs = _decode_e4m3fn(x, CORRECT_GRID)
        rhs = tl.trans(_decode_e4m3fn(y, CORRECT_GRID))
        acc = tl.dot(lhs, rhs, acc, out_dtype=tl.float32)
        pa += BLOCK_K * ak
        pb += BLOCK_K * bk
    if CORRECT_GRID:
        # A nonzero E4M3FN value with exponent field E is an integer times
        # 2**(max(E, 1)-10). Every LHS value is an integer times 2**-9.
        # Snap the FP32 matrix-unit sum to its known product quantum before
        # applying the user scales so a residual cannot flip a BF16 tie.
        col_min = tl.min(rhs_min, axis=1).to(tl.int32)
        exponent = tl.maximum((col_min + 1) >> 3, 1) - 19
        inverse = ((127 - exponent) << 23).to(tl.float32, bitcast=True)
        quantum = ((127 + exponent) << 23).to(tl.float32, bitcast=True)
        acc = libdevice.rint((acc * 65536.0) * inverse[None, :]) * quantum[None, :]
    value = _epilogue(
        acc, scale_a, scale_b, bias, cols, n, k, bias_stride, HAS_BIAS, FP8_OUTPUT
    )
    ptr = out + rows[:, None].to(tl.int64) * om + cols[None, :].to(tl.int64) * on
    tl.store(ptr, value, (rows[:, None] < m) & (cols[None, :] < n))


def launch_software_scaled_mm(a, b, scale_a, scale_b, bias, out, *, fp8_output):
    m, k = a.shape
    n = b.size(1)
    operands = (a, b, scale_a, scale_b, scale_a if bias is None else bias, out)
    layout = (
        *a.stride(),
        *b.stride(),
        *out.stride(),
        0 if bias is None else bias.stride(0),
    )
    if m < 16:
        block_n, block_k = 2, 512
        _scaled_mv[(triton.cdiv(n, block_n), m)](
            *operands,
            n,
            k,
            *layout,
            bias is not None,
            fp8_output,
            block_n,
            block_k,
            num_warps=1,
            num_stages=1,
        )
    else:
        metax = build_info().vendor == "metax"
        block_m = min(128, triton.next_power_of_2(m))
        block_n, block_k = (64, 64) if metax else (32, 128)
        grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
        _scaled_mm[grid](
            *operands,
            m,
            n,
            k,
            *layout,
            bias is not None,
            fp8_output,
            block_m,
            block_n,
            block_k,
            metax,
            num_warps=4,
            num_stages=2,
            **({"pipeline": "cpasync"} if metax else {}),
        )
