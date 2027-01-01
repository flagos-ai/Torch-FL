# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""HGGC launch adapter for the published PPU FlagTree backend."""

import os
from pathlib import Path

from ..backend import (
    BackendConfig,
    BackendInterface,
    BuildOptions,
    LauncherOptions,
    align_published_embedding_device,
    align_published_mul_device,
)


# FlagGems 5.5 RC uses the generic kernels for any.dim and FP32 products.
# Select only configurations in the published T-Head tuning domain. Without
# a match, the first launch would benchmark candidates through Python.
_EAGER_CONFIGS = {
    (
        "log_softmax_backward_kernel",
        "246042ef7028ba07aa6535d752a3a98a4308cf09a7c2e27baf666b113b3388f7",
    ): dict(BLOCK_M=16, BLOCK_N=512, num_warps=8, num_stages=2, num_ctas=1),
    (
        "any_kernel_dim",
        "159d1c050d159758ed64055265ade09508c89186825d510af544024b7a8c4575",
    ): dict(BLOCK_M=4, BLOCK_N=1024, num_warps=4, num_stages=2, num_ctas=1),
    (
        "mm_kernel_general",
        "2a0babac9160ac8d5c911b9d64b28bc2667361cecb6965e9239d0cef6544743e",
    ): dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=64, num_warps=4, num_stages=4, num_ctas=1),
    (
        "bmm_kernel",
        "e1d435ac4c213389514fdd51e9a2ea49b43e1ced79c465089346e5e9a04a4755",
    ): dict(
        TILE_M=64,
        TILE_N=64,
        TILE_K=32,
        GROUP_M=2,
        num_warps=4,
        num_stages=2,
        num_ctas=1,
    ),
}


class Backend(BackendInterface):
    eager_kernel_configs = _EAGER_CONFIGS

    config = BackendConfig(
        vendor="thead",
        compiler_backend="ppu",
        driver_directory="ppu",
        driver_files=("driver.py", "driver.c", "compiler.py"),
        driver_symbols=("PPUDriver", "HggcUtils", "HggcLauncher"),
        utility_module="hggc_utils",
        utility_exports=("PyHGtensorMap",),
        capabilities=253,
        scratch_alignment=256,
        shared_headers=("launch_params.h",),
    )

    def initialize_runtime(self) -> None:
        align_published_embedding_device("cuda")
        align_published_mul_device("cuda")

    def extension_options(self, driver: Path, source_dir: Path) -> BuildOptions:
        sdk = Path(
            os.environ.get("PPU_SDK")
            or os.environ.get("PPU_HOME")
            or "/usr/local/PPU_SDK"
        )
        toolkit: LauncherOptions = {
            "include_dirs": [str(sdk / "include")],
            "library_dirs": [str(sdk / "lib"), str(sdk / "lib64")],
            "libraries": ["hggc"],
        }
        return toolkit, {**toolkit, "sources": [str(driver / "driver.c")]}
