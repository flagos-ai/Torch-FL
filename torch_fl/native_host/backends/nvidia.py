# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""NVIDIA adapter for the pinned published FlagTree driver."""

from functools import cache
import hashlib
import importlib
import os
from pathlib import Path
import sys

from ..backend import BackendConfig, BackendInterface, BuildOptions, LauncherOptions


@cache
def _published_layer_norm_pruner(prune):
    module = sys.modules.get("_nvidia.ops.layernorm")
    return (
        getattr(module, "prune_layer_norm_configs", None) is prune
        and hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        == "2098b06c46787f5e8e873d08da1dc2fc2c051d4b71fcd8de3ff04d56f3fa5acc"
    )


def _layer_norm_config(wrapper, args, options):
    # The generic and NVIDIA row tuners wrap the same device function. The
    # latter limits rows per warp using the normalized width at runtime.
    prune = getattr(wrapper, "early_config_prune", None)
    if prune is None:
        target = dict(num_warps=4, num_stages=2, num_ctas=1)
        return next((c for c in wrapper.configs if c.all_kwargs() == target), None)
    if not _published_layer_norm_pruner(prune):
        return None
    named = dict(zip(wrapper.arg_names, args))
    candidates = prune(wrapper.configs, named, **options)
    return min(
        (c for c in candidates if c.pre_hook is None),
        key=lambda c: (abs(c.num_warps - 4), c.kwargs["TILE_M"]),
        default=None,
    )


_EXTREMA_SOURCES = {
    "maximum": "4eb671b225d217eeb9d6f77e3807ddcc9a85232793e9b35b93f191c5b322be82",
    "minimum": "d1b0695ade45f89e910a13eb39956e090cb6646b0a65edcb8955537ba332c82e",
}


class Backend(BackendInterface):
    eager_kernel_configs = {
        (
            "layer_norm_persistent_kernel_multiline",
            "1e2d9e1a002f7f6440def58f851c49cdc152306c592960c396b274b1a8567168",
        ): _layer_norm_config,
        (
            "log_softmax_backward_kernel",
            "246042ef7028ba07aa6535d752a3a98a4308cf09a7c2e27baf666b113b3388f7",
        ): dict(BLOCK_M=16, BLOCK_N=512, num_warps=8, num_stages=2, num_ctas=1),
    }

    config = BackendConfig(
        vendor="nvidia",
        compiler_backend="cuda",
        driver_directory="nvidia",
        driver_files=("driver.py", "driver.c"),
        driver_symbols=("CudaDriver", "CudaUtils", "CudaLauncher"),
        utility_module="cuda_utils",
        utility_exports=("PyCUtensorMap",),
        capabilities=255,
        scratch_alignment=256,
        shared_headers=("launch_params.h",),
    )

    def initialize_runtime(self) -> None:
        # These two hosts cache the detector name for input validation before
        # PrivateUse1 is renamed. Bind the compiled copies to the tensor device.
        for name, digest in _EXTREMA_SOURCES.items():
            module = importlib.import_module(f"flag_gems.ops.{name}")
            if (
                getattr(module, "device", None) == "cuda"
                and hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                == digest
            ):
                module.device = "flagos"

    def extension_options(self, driver: Path, source_dir: Path) -> BuildOptions:
        cuda = Path(
            os.environ.get("CUDA_HOME")
            or os.environ.get("CUDA_PATH")
            or "/usr/local/cuda"
        )
        toolkit: LauncherOptions = {
            "include_dirs": [str(cuda / "include")],
            "library_dirs": [str(cuda / "lib64/stubs"), str(cuda / "lib/stubs")],
            "libraries": ["cuda"],
        }
        return toolkit, {**toolkit, "sources": [str(driver / "driver.c")]}
