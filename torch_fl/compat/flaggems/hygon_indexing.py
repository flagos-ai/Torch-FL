# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Checked vector indexing and repeat counts for ordinary Hygon wheels."""

import torch
import triton
import triton.language as tl


@triton.jit
def _index_vector(
    src,
    idx,
    out,
    error,
    extent,
    size,
    step,
    stride,
    width,
    other_step,
    AXIS: tl.constexpr,
    WRAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < size
    if AXIS == 0:
        indices = offsets // width
        base = (offsets % width) * other_step
    elif AXIS == 1:
        indices = offsets % width
        base = (offsets // width) * other_step
    else:
        indices = offsets
        base = 0
    positions = tl.load(idx + indices * stride, mask, 0).to(tl.int64)
    if WRAP:
        positions = tl.where(positions < 0, positions + extent, positions)
    valid = (positions >= 0) & (positions < extent)
    # Never address invalid memory, including in a failing block. Only an
    # invalid lane records a one-based position for the host error message.
    safe = tl.where(valid, positions, 0)
    values = tl.load(src + base + safe * step, mask & valid, 0)
    tl.store(out + offsets, values, mask)
    last = tl.max(tl.where(mask & ~valid, indices + 1, 0), 0)
    if last != 0:
        tl.atomic_max(error, last)


def vector_index(
    source: torch.Tensor, index: torch.Tensor, dim: int, wrap: bool
) -> torch.Tensor:
    """Gather a single signed index vector and report bounds errors synchronously."""
    if source.ndim not in (1, 2) or index.ndim != 1 or not 0 <= dim < source.ndim:
        raise IndexError("expected a vector index on a vector or matrix")
    if index.device != source.device or index.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("expected int32 or int64 indices on the source device")
    shape = list(source.shape)
    shape[dim] = index.numel()
    if index.numel() and not source.size(dim):
        raise IndexError("index is out of bounds for dimension with size 0")
    result = source.new_empty(shape)
    if not result.numel():
        # A matrix with an empty unselected axis still validates its indices.
        if index.numel():
            lower, upper = torch.aminmax(index)
            if lower.item() < 0 or upper.item() >= source.size(dim):
                raise IndexError("index out of range in self")
        return result
    error = index.new_zeros((), dtype=torch.int64)
    block = 1024
    matrix = source.ndim == 2
    _index_vector[(triton.cdiv(result.numel(), block),)](
        source,
        index,
        result,
        error,
        source.size(dim),
        result.numel(),
        source.stride(dim),
        index.stride(0),
        shape[-1],
        source.stride(1 - dim) if matrix else 0,
        dim if matrix else -1,
        wrap,
        block,
    )
    position = error.item()
    if position:
        value = index[position - 1].item()
        raise IndexError(
            f"index {value} is out of bounds for dimension {dim} with size {source.size(dim)}"
        )
    return result


@triton.jit
def _scan_tiles(counts, prefix, tiles, size, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    i = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(counts + i, i < size, 0).to(tl.int64)
    partial = tl.cumsum(x, 0)
    tl.store(prefix + i, partial, i < size)
    # A first signed overflow of nonnegative counts always has a negative prefix.
    # Reserve negative tile totals for errors, with negative counts taking priority.
    error = tl.max(tl.where(x < 0, 3, tl.where(partial < 0, 2, 0)), 0)
    tl.store(tiles + tile, tl.where(error > 0, -error, tl.sum(x, 0)))


@triton.jit
def _scan_totals(tiles, status, n, expected, KNOWN: tl.constexpr, BLOCK: tl.constexpr):
    total = tl.full((), 0, tl.int64)
    error = tl.full((), 0, tl.int32)
    for start in range(0, n, BLOCK):
        i = start + tl.arange(0, BLOCK)
        x = tl.load(tiles + i, i < n, 0)
        partial = total + tl.cumsum(x, 0)
        invalid = tl.where(x == -3, 3, tl.where((x < 0) | (partial < 0), 2, 0))
        error = tl.maximum(error, tl.max(invalid, 0))
        tl.store(tiles + i, partial - x, i < n)
        total += tl.sum(x, 0)
    if KNOWN:
        total = tl.where(total == expected, 0, -1).to(tl.int64)
    tl.store(status, tl.where(error > 0, -error, total))


@triton.jit
def _apply_offsets(prefix, tiles, size, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    i = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    partial = tl.load(prefix + i, i < size, 0)
    tl.store(prefix + i, partial + tl.load(tiles + tile), i < size)


def repeat_interleave(repeats: torch.Tensor, output_size: int | None) -> torch.Tensor:
    """Validate the scan before launching the provider's unchecked scatter."""
    from flag_gems.runtime.backend._hygon.ops.repeat_interleave import (
        repeat_interleave_tensor_kernel,
    )

    if repeats.ndim != 1 or repeats.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("repeats must be a vector of int32 or int64 counts")
    if not repeats.numel():
        # ATen returns immediately for an empty vector, even with a size hint.
        return repeats.new_empty((0,))
    counts = repeats.contiguous()
    block = 1024
    size = counts.numel()
    n = triton.cdiv(size, block)
    prefix = torch.empty_like(counts, dtype=torch.int64)
    tiles = counts.new_empty((n,), dtype=torch.int64)
    status = counts.new_empty((), dtype=torch.int64)
    _scan_tiles[(n,)](counts, prefix, tiles, size, block)
    _scan_totals[(1,)](
        tiles,
        status,
        n,
        output_size or 0,
        output_size is not None,
        min(block, triton.next_power_of_2(n)),
    )
    if n > 1:
        _apply_offsets[(n,)](prefix, tiles, size, block)
    # One status read preserves eager exceptions. For a supplied size only
    # validation status crosses the device boundary, not the output length.
    value = status.item()
    if value == -3:
        raise RuntimeError("repeats can not be negative")
    if value == -2:
        raise RuntimeError("repeat_interleave output size overflow")
    if value == -1:
        raise RuntimeError("allocated size does not match required size")
    length = value if output_size is None else output_size
    result = counts.new_empty((length,))
    if length:
        repeat_interleave_tensor_kernel[(counts.numel(),)](
            counts, prefix, result, counts.numel(), BLOCK_SIZE=32, num_warps=1
        )
    return result
