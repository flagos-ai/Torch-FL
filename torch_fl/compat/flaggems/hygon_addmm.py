# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Long FP32 matrix-vector products on Hygon accumulate in FP64."""

import torch
import triton
import triton.language as tl


@triton.jit
def _partials(
    matrix, vector, partials, rows, k, row_stride, col_stride, step, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    offsets = chunk * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    x = tl.load(matrix + row * row_stride + offsets * col_stride, offsets < k, 0)
    y = tl.load(vector + offsets * step, offsets < k, 0)
    total = tl.sum(x.to(tl.float64) * y.to(tl.float64), 0)
    tl.store(partials + chunk * rows + row, total)


@triton.jit
def _finish(partials, bias, out, rows, chunks, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    values = tl.load(partials + offsets * rows + row, offsets < chunks, 0)
    value = tl.sum(values, 0) + tl.load(bias + row.to(tl.int64) * stride).to(tl.float64)
    tl.store(out + row, value)


def addmm_vector(bias, left, right):
    """Compute a unit-scaled vector addmm, rounding only after adding bias."""
    m, k = left.shape
    n = right.shape[1]
    bias = bias.expand(m, n)
    if n == 1:
        matrix, vector = left, right
        step, stride = right.stride(0), bias.stride(0)
    else:
        matrix, vector = right.t(), left
        step, stride = left.stride(1), bias.stride(1)
    rows = max(m, n)
    chunks = triton.cdiv(k, 1024)
    partials = torch.empty((chunks, rows), device=left.device, dtype=torch.float64)
    out = torch.empty((m, n), device=left.device, dtype=left.dtype)
    _partials[(rows, chunks)](
        matrix, vector, partials, rows, k, *matrix.stride(), step, 1024
    )
    _finish[(rows,)](
        partials, bias, out, rows, chunks, stride, triton.next_power_of_2(chunks)
    )
    return out
