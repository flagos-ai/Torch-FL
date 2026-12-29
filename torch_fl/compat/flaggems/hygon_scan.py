# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Vector scans and mask compaction for the ordinary Hygon wheel."""

import torch
import triton
import triton.language as tl


@triton.jit
def _tile_sums(x, sums, size, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    i = tile * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(x + i, i < size, 0).to(tl.int64)
    tl.store(sums + tile, tl.sum(values, 0))


@triton.jit
def _scan(
    x,
    sums,
    source,
    out,
    count,
    size,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
    COMPACT: tl.constexpr,
):
    tile = tl.program_id(0)
    if sums is None:
        # For short vectors it is cheaper to sum preceding (full) tiles
        # again than to launch a separate reduction.
        offset = tl.full((), 0, tl.int64)
        for j in range(0, tile):
            v = tl.load(x + j * BLOCK + tl.arange(0, BLOCK))
            offset += tl.sum(v, 0)
    else:
        # Only the preceding totals are needed, at most 1023 of them.
        previous = tl.arange(0, TILES)
        offset = tl.sum(tl.load(sums + previous, previous < tile, 0), 0)
    i = tile * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(x + i, i < size, 0).to(tl.int64)
    positions = offset + tl.cumsum(values, 0)
    if COMPACT:
        active = (values != 0) & (positions > 0) & (positions <= size)
        if source is None:
            payload = i
        else:
            payload = tl.load(source + i, active, 0)
        tl.store(out + positions - 1, payload, active)
        if tile == tl.num_programs(0) - 1:
            tl.store(count, offset + tl.sum(values, 0))
    else:
        tl.store(out + i, positions, i < size)


def _run(
    x: torch.Tensor,
    source: torch.Tensor | None,
    out: torch.Tensor,
    count: torch.Tensor | None,
) -> None:
    size = x.numel()
    block = 1024
    if size > block * block:
        raise ValueError("vector exceeds the tile reduction limit")
    tiles = triton.cdiv(size, block)
    sums = None
    # Aliasing scans must finish reading all tile totals before the first
    # output write. Otherwise another tile may read the updated prefix.
    if tiles > 32 or x.data_ptr() == out.data_ptr():
        sums = x.new_empty((tiles,), dtype=torch.int64)
        _tile_sums[(tiles,)](x, sums, size, block)
    _scan[(tiles,)](
        x,
        sums,
        source,
        out,
        count,
        size,
        triton.next_power_of_2(tiles),
        block,
        count is not None,
    )


def prefix(x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Inclusive signed vector sum with optional preallocated output."""
    if x.ndim != 1 or not x.is_contiguous() or x.dtype != torch.long:
        raise ValueError("expected a contiguous int64 vector")
    if out is None:
        out = torch.empty_like(x)
    elif (
        x.shape != out.shape
        or out.dtype != x.dtype
        or out.device != x.device
        or not out.is_contiguous()
    ):
        raise ValueError("expected a matching contiguous output")
    if not x.numel():
        return out
    _run(x, None, out, None)
    return out


def compact(mask: torch.Tensor, source: torch.Tensor | None = None) -> torch.Tensor:
    """Return ordered true coordinates or the corresponding source elements."""
    size = mask.numel()
    if mask.ndim != 1 or mask.dtype != torch.bool or not mask.is_contiguous():
        raise ValueError("expected a contiguous boolean vector")
    if source is not None and (
        source.device != mask.device
        or source.shape != mask.shape
        or not source.is_contiguous()
    ):
        raise ValueError("expected a matching contiguous source")
    result = mask.new_empty(
        (size,), dtype=source.dtype if source is not None else torch.long
    )
    if not size:
        return result if source is not None else result.view(0, 1)
    count = mask.new_empty((), dtype=torch.int64)
    _run(mask, source, result, count)
    # Eager shape inference needs only the final count on the host.
    result = result[: count.item()]
    return result if source is not None else result.view(-1, 1)
