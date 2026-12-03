# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare the profiler's FlagGems matmul specializations on CPU."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from math import prod
from pathlib import Path
from time import perf_counter


def precompile_matmul(size):
    import torch
    import triton
    from flag_gems import runtime
    from flag_gems.ops.mm import mm_kernel_general

    if runtime.device.vendor_name != "thead":
        raise RuntimeError("FlagGems did not select the T-Head backend")

    tuner = mm_kernel_general.fn
    kernel = tuner.fn
    dtype = torch.get_default_dtype()
    # Triton replaces dtype arguments with aligned mock tensors for warmup.
    # Match three contiguous square matrices without allocating device memory.
    args = (dtype, dtype, dtype, size, size, size, size, 1, size, 1, size, 1)
    workers = min(4, len(os.sched_getaffinity(0)))
    # Start large tiles first to keep the long compiler invocations in parallel.
    configs = sorted(
        tuner.configs,
        key=lambda config: prod(
            config.kwargs[axis] for axis in ("BLOCK_M", "BLOCK_N", "BLOCK_K")
        ),
        reverse=True,
    )
    compiled = []
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        with triton.AsyncCompileMode(executor, ignore_errors=True):
            for config in configs:
                compiled.append(
                    kernel.warmup(
                        *args,
                        grid=(1,),
                        GROUP_M=8,
                        IS_FP64=dtype == torch.float64,
                        **config.all_kwargs(),
                    )
                )
    ready = sum(
        future is not None and future.result(ignore_errors=True) is not None
        for future in compiled
    )
    print(
        f"T-Head profiler prepared {ready}/{len(compiled)} matmul variants "
        f"in {perf_counter() - start:.3f} s using {workers} CPUs",
        flush=True,
    )
    return ready, len(compiled)


def main():
    from torch_fl import flagos

    if flagos.device_count() != 1:
        raise RuntimeError("Profiler compilation requires one reserved T-Head device")
    sys.path.insert(0, str(Path.cwd() / "tests/integration"))
    from profiler_support import PROFILER_MM_SIZE

    precompile_matmul(PROFILER_MM_SIZE)


if __name__ == "__main__":
    main()
