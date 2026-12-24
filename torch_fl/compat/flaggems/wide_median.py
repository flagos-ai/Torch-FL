# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Flat BF16 median for NVIDIA hosts built with pre-radix FlagGems."""

import torch
from flag_gems.ops.median import _F16_KEY_SELECT_LIMIT, median as _median
from flag_gems.ops.sort import sort


def median(inp):
    n = inp.numel()
    if inp.dtype != torch.bfloat16 or n <= _F16_KEY_SELECT_LIMIT:
        return _median(inp)

    # FlagGems radix sort orders negative NaNs first and positive NaNs last.
    # Check both endpoints on device. where also materializes an independent
    # scalar so the result doesn't retain the entire sorted buffer.
    values, _ = sort(inp.reshape(-1))
    first = values[0]
    last = values[n - 1]
    lower = values[(n - 1) // 2]
    return torch.where(
        torch.isnan(first), first, torch.where(torch.isnan(last), last, lower)
    )
