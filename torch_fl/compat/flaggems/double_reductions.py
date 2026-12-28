# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Device reductions for targets without binary64 arithmetic."""

import torch
import triton
import triton.language as tl

from torch_fl.compat.flaggems.exp_bits import _mul_q52, exp_double_bits


@triton.jit
def _parts(bits):
    mag = bits & 0x7FFFFFFFFFFFFFFF
    e = mag >> 52
    m = (mag & 0xFFFFFFFFFFFFF) | tl.where(e == 0, 0, 0x10000000000000)
    return tl.maximum(e, 1), m


@triton.jit
def _pack(e, m):
    # Round a positive significand with three guard bits, including subnormals.
    shift = tl.minimum(tl.maximum(1 - e, 0), 60)
    high = m >> shift
    m = high | tl.where((high << shift) != m, 1, 0)
    rounded = (m + 3 + ((m >> 3) & 1)) >> 3
    return tl.where(
        e > 2046, 0x7FF0000000000000, (tl.maximum(e - 1, 0) << 52) + rounded
    )


@triton.jit
def _add(x, y):
    ax = x & 0x7FFFFFFFFFFFFFFF
    ay = y & 0x7FFFFFFFFFFFFFFF
    a = tl.where(ax >= ay, x, y)
    b = tl.where(ax >= ay, y, x)
    ea, ma = _parts(a)
    eb, mb = _parts(b)
    shift = tl.minimum(ea - eb, 60)
    low = (mb << 3) >> shift
    low = low | tl.where((low << shift) != (mb << 3), 1, 0)
    m = (ma << 3) + tl.where((a ^ b) < 0, -low, low)
    carry = tl.where(m >= 0x100000000000000, 1, 0)
    m = (m >> carry) | (carry & m)
    e = ea + carry
    for i in tl.static_range(6):
        move = tl.where(m < (1 << (56 - (32 >> i))), tl.minimum(e - 1, 32 >> i), 0)
        m = m << move
        e -= move
    result = _pack(e, m) | (a & -9223372036854775808)
    result = tl.where(m == 0, 0, result)
    inf: tl.constexpr = 0x7FF0000000000000
    result = tl.where(tl.maximum(ax, ay) >= inf, a, result)
    return tl.where(
        (ax == inf) & (ay == inf) & ((x ^ y) < 0), 0x7FF8000000000000, result
    )


@triton.jit
def _extreme(a, b, MIN: tl.constexpr):
    # Negative binary64 values have reversed magnitude ordering.
    ka = a ^ tl.where(a < 0, 0x7FFFFFFFFFFFFFFF, 0)
    kb = b ^ tl.where(b < 0, 0x7FFFFFFFFFFFFFFF, 0)
    if MIN:
        r = tl.where(ka < kb, a, b)
    else:
        r = tl.where(ka > kb, a, b)
    nan = ((a & 0x7FFFFFFFFFFFFFFF) > 0x7FF0000000000000) | (
        (b & 0x7FFFFFFFFFFFFFFF) > 0x7FF0000000000000
    )
    return tl.where(nan, 0x7FF8000000000000, r)


@triton.jit
def _scatter(
    x,
    idx,
    src,
    out,
    invalid,
    n,
    count,
    OP: tl.constexpr,
    INCLUDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.load(x + lane, lane < n, 0)
    seen = tl.full((BLOCK,), 0, tl.int32)
    bad = tl.full((BLOCK,), 0, tl.int32)
    for j in range(count):
        target = tl.load(idx + j)
        bad = tl.where((target < 0) | (target >= n), 1, bad)
        hit = target == lane
        v = tl.full((BLOCK,), 0, tl.int64) + tl.load(src + j)
        if OP == "sum":
            merged = _add(acc, v)
        else:
            merged = _extreme(acc, v, OP == "amin")
        if not INCLUDE:
            merged = tl.where(seen != 0, merged, v)
            seen = tl.where(hit, 1, seen)
        acc = tl.where(hit, merged, acc)
    tl.store(invalid + lane, bad, lane == 0)
    tl.store(out + lane, acc, lane < n)


def scatter(x, idx, src, op, include):
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    if not x.numel() and idx.numel():
        raise RuntimeError("scatter_reduce index out of bounds")
    if x.numel():
        invalid = torch.empty(1, device=x.device, dtype=torch.int32)
        _scatter[(triton.cdiv(x.numel(), 128),)](
            x.contiguous().view(torch.long),
            idx.contiguous(),
            src.contiguous().view(torch.long),
            out.view(torch.long),
            invalid,
            x.numel(),
            idx.numel(),
            op,
            include,
            128,
        )
        if invalid.item():
            raise RuntimeError("scatter_reduce index out of bounds")
    return out


@triton.jit
def _rows(x, out, rows, width, OP: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.int64)
    if OP == "max":
        acc = tl.full((BLOCK,), -4503599627370496, tl.int64)
    for j in range(width):
        v = tl.load(x + i * width + j, i < rows, 0)
        if OP == "max":
            acc = _extreme(acc, v, False)
        elif OP == "absmax":
            acc = _extreme(acc, v & 0x7FFFFFFFFFFFFFFF, False)
        else:
            acc = _add(acc, v)
    tl.store(out + i, acc, i < rows)


@triton.jit
def _normalized(bits):
    e, m = _parts(bits)
    for i in tl.static_range(6):
        move = tl.where(m < (1 << (53 - (32 >> i))), 32 >> i, 0)
        m = m << move
        e -= move
    return e, m


@triton.jit
def _broadcast(x, ref, out, n, width, OP: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + i, i < n, 0)
    b = tl.load(ref + i // width, i < n, 0)
    if OP == "subtract":
        r = _add(a, b ^ -9223372036854775808)
    elif OP == "square":
        ea, ma = _normalized(a)
        eb, _ = _normalized(b)
        # Scale by a common power of two before squaring.
        square = _mul_q52(ma, ma)
        high = tl.where(square >= 0x20000000000000, 1, 0)
        r = _pack(1023 + 2 * (ea - eb) + high, (square << 3) >> high)
        r = tl.where(ma == 0, 0, r)
    else:
        if OP == "reciprocal":
            a = tl.full((BLOCK,), 0x3FF0000000000000, tl.int64)
        ea, ma = _normalized(a)
        eb, mb = _normalized(b)
        lower = tl.where(ma < mb, 1, 0)
        rem = ma << lower
        q = tl.full((BLOCK,), 0, tl.int64)
        # Binary long division keeps the remainder within 54 bits.
        for j in range(56):
            q = (q << 1) + tl.where(rem >= mb, 1, 0)
            rem = tl.where(rem >= mb, rem - mb, rem) << 1
        r = _pack(1023 + ea - eb - lower, q | tl.where(rem != 0, 1, 0))
        r = tl.where(ma == 0, 0, r)
        if OP == "reciprocal" or OP == "quotient":
            ax = a & 0x7FFFFFFFFFFFFFFF
            ay = b & 0x7FFFFFFFFFFFFFFF
            inf: tl.constexpr = 0x7FF0000000000000
            r = tl.where((ay == 0) | (ax == inf), inf, tl.where(ay == inf, 0, r))
            r = r | ((a ^ b) & -9223372036854775808)
            invalid = (ax == ay) & ((ax == 0) | (ax == inf))
            r = tl.where(invalid | (ax > inf) | (ay > inf), 0x7FF8000000000000, r)
        else:
            r = tl.where(b >= 0x7FF0000000000000, 0x7FF8000000000000, r)
    tl.store(out + i, r, i < n)


def divide(x, y):
    # The Python bridge unwraps ATen wrapped numbers into Python scalars.
    device = x.device if isinstance(x, torch.Tensor) and not x.is_cpu else y.device
    x, y = torch.broadcast_tensors(
        torch.as_tensor(x, device=device, dtype=torch.double),
        torch.as_tensor(y, device=device, dtype=torch.double),
    )
    out = torch.empty(x.shape, device=device, dtype=torch.long)
    n = out.numel()
    if n:
        lhs = x.contiguous().view(torch.long)
        rhs = y.contiguous().view(torch.long)
        _broadcast[(triton.cdiv(n, 128),)](lhs, rhs, out, n, 1, "quotient", 128)
    return out.view(torch.double)


def reciprocal(x):
    bits = x.contiguous().view(torch.long)
    out = torch.empty_like(bits)
    n = bits.numel()
    _broadcast[(triton.cdiv(n, 128),)](bits, bits, out, n, 1, "reciprocal", 128)
    return out.view(torch.double)


@triton.jit
def _root(x, scale, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + i, i < n, 0)
    b = tl.load(scale + i, i < n, 0)
    ea, ma = _normalized(a)
    eb, _ = _normalized(b)
    target = ma << ((ea - 1023) & 1)
    root = tl.full((BLOCK,), 0, tl.int64)
    rem = tl.full((BLOCK,), 0, tl.int64)
    # Consume two radicand bits per step, retaining three rounding bits.
    for j in range(56):
        rem = (rem << 2) | ((target >> 52) & 3)
        target = (target & 0xFFFFFFFFFFFFF) << 2
        trial = (root << 2) | 1
        root = (root << 1) | tl.where(rem >= trial, 1, 0)
        rem = tl.where(rem >= trial, rem - trial, rem)
    r = _pack(eb + ((ea - 1023) >> 1), root | tl.where(rem != 0, 1, 0))
    r = tl.where((b == 0) | (b >= 0x7FF0000000000000), b, r)
    tl.store(out + i, r, i < n)


def _reduce(x, axis, norm):
    mat = x.movedim(axis, -1).contiguous()
    width = mat.shape[-1]
    rows = mat.numel() // width
    row_grid = (triton.cdiv(rows, 64),)
    grid = (triton.cdiv(mat.numel(), 128),)
    scale = torch.empty(rows, device=x.device, dtype=torch.long)
    sums = torch.empty_like(scale)
    tmp = torch.empty_like(mat, dtype=torch.long)
    bits = mat.view(torch.long)
    _rows[row_grid](bits, scale, rows, width, "absmax" if norm else "max", 64)
    _broadcast[grid](
        bits, scale, tmp, mat.numel(), width, "square" if norm else "subtract", 128
    )
    if not norm:
        exp_double_bits(tmp.view(torch.double), tmp.view(torch.double))
    _rows[row_grid](tmp, sums, rows, width, "sum", 64)
    if norm:
        _root[row_grid](sums, scale, sums, rows, 64)
        return sums.view(torch.double).reshape(mat.shape[:-1])
    _broadcast[grid](tmp, sums, tmp, mat.numel(), width, "divide", 128)
    return tmp.view(torch.double).movedim(-1, axis).contiguous()


def softmax(x, axis):
    if not x.numel():
        return torch.empty(x.shape, dtype=x.dtype, device=x.device)
    return _reduce(x.reshape(1) if not x.ndim else x, axis, False).reshape(x.shape)


def vector_norm(x, axis, keepdim):
    # The generated caller wraps negative axes before using -1 for all axes.
    flat = axis == -1 or not x.ndim
    data = x.reshape(-1) if flat else x
    dim = 0 if flat else axis
    if data.numel():
        out = _reduce(data, dim, True)
    else:
        out = torch.zeros(
            data.shape[:dim] + data.shape[dim + 1 :], device=x.device, dtype=x.dtype
        )
    if not keepdim:
        return out
    return out.reshape([1] * x.ndim) if flat else out.unsqueeze(axis)


def sum_all(x):
    # Bound the serial work per row while retaining binary64 between passes.
    bits = x.contiguous().view(torch.long).reshape(-1)
    while bits.numel() > 1:
        width = min(bits.numel(), 128)
        rows = triton.cdiv(bits.numel(), width)
        if bits.numel() != rows * width:
            padded = bits.new_zeros(rows * width)
            padded[: bits.numel()].copy_(bits)
            bits = padded
        out = bits.new_empty(rows)
        _rows[(triton.cdiv(rows, 64),)](bits, out, rows, width, "sum", 64)
        bits = out
    return bits.view(torch.double).reshape(()).clone()
