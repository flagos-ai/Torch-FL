# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Reuse FlagTree launchers for the specialized FP8 kernels."""

import os
from collections import OrderedDict
from threading import Lock

from triton import knobs
from triton.runtime import jit

from torch_fl import _C

_MAX_LAUNCHERS = 128
_launchers = OrderedDict()
_lock = Lock()


def launch_with_cache(kernel, grid, operands, constants, **compiler_options):
    """Launch on the operand device already selected by the ATen bridge."""
    device = operands[0].device.index
    flagprism = getattr(jit, "_flagprism", None)
    get_stream = getattr(_C, "_get_current_raw_stream", None)
    # The JIT path owns distributed launch arguments and dynamic compiler
    # options. CompiledKernel's runner forwards the standard launch hooks.
    if (
        get_stream is None
        or kernel.pre_run_hooks
        or knobs.runtime.debug
        or getattr(knobs.compilation, "instrumentation_mode", None)
        or os.getenv("FLAGTREE_LITE_DIST", "").strip().upper() in ("1", "TRUE", "ON")
        or getattr(flagprism, "_components", None)
    ):
        kernel[grid](*operands, *constants, **compiler_options)
        return

    # FlagTree specializes these tensor arguments on dtype and address
    # alignment. Cache those properties, never a tensor or a stream handle.
    key = (
        kernel,
        device,
        grid,
        tuple((operand.dtype, operand.data_ptr() % 16) for operand in operands),
        constants,
        tuple(compiler_options.items()),
    )
    with _lock:
        runner = _launchers.get(key)
        if runner is not None:
            _launchers.move_to_end(key)
    if runner is not None:
        runner(*operands, *constants, stream=get_stream(device))
        return

    compiled = kernel[grid](*operands, *constants, **compiler_options)
    if compiled is not None:
        runner = compiled[grid]
        with _lock:
            _launchers[key] = runner
            if len(_launchers) > _MAX_LAUNCHERS:
                _launchers.popitem(last=False)
