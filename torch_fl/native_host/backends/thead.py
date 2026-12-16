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


class Backend(BackendInterface):
    # FlagGems 5.4.0 any_dim can otherwise launch through its Python
    # autotuner on a cold shape. Use a candidate from the published tuning
    # domain, only for this exact kernel source; the loader validates the
    # tuner and rejects configs outside its active domain.
    eager_kernel_configs = {
        (
            "any_kernel_dim",
            "39ac481b02d54a3aafd4d21f258c86ad7d98946b04c39373bb78e616260d0237",
        ): dict(BLOCK_M=1, BLOCK_N=32, num_warps=4, num_stages=2, num_ctas=1),
    }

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
