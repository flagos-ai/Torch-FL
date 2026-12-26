# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Keep traced Kunlunxin addmm launches out of the eager LibEntry cache."""

import sys

import torch


def patch_addmm():
    gems = sys.modules.get("flag_gems")
    addmm = getattr(gems, "addmm", None)
    entry = getattr(addmm, "__globals__", {}).get("addmm_kernel")
    original = getattr(entry, "run", None)
    first_run = getattr(entry, "_first_run", None)
    if not callable(first_run) or not callable(original):
        return
    if getattr(original, "_flagos_trace_safe", False):
        return

    def run(*args, **kwargs):
        # During Dynamo capture Triton records the launch but returns None.
        # LibEntry would cache it and subscript it on the next invocation.
        if torch.compiler.is_compiling():
            return first_run(*args, **kwargs)
        return original(*args, **kwargs)

    run._flagos_trace_safe = True
    entry.run = run
