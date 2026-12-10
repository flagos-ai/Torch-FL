# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-shaped JIT metadata for the MACA bridge on CPU PyTorch.

The target labels describe MACA's reported compatibility capability, not an
NVIDIA GPU or a CUDA-enabled PyTorch build. The SDK's cucc owns translation to
native targets and runtime libraries.
"""

import os
from pathlib import Path

import torch

_installed = False


def get_arch_list():
    """Return CUDA-bridge labels for the visible, native MACA devices."""
    capabilities = {
        torch.cuda.get_device_capability(index)
        for index in range(torch.cuda.device_count())
    }
    for major, minor in capabilities:
        if major <= 0 or minor < 0:
            raise RuntimeError("MACA reported an invalid compute capability")
    return [f"sm_{major}{minor}" for major, minor in sorted(capabilities)]


def get_gencode_flags():
    """Describe native MACA targets using the CUDA-bridge flag syntax."""
    return " ".join(
        f"-gencode=arch=compute_{arch[3:]},code={arch}" for arch in get_arch_list()
    )


def get_cuda_arch_flags(cflags=None):
    """Resolve native targets without PyTorch's NVIDIA-only target allowlist."""
    if any(
        "arch" in flag and "TORCH_EXTENSION_NAME" not in flag for flag in cflags or ()
    ):
        return []

    capabilities = {
        torch.cuda.get_device_capability(index)
        for index in range(torch.cuda.device_count())
    }
    supported = {f"{major}.{minor}" for major, minor in capabilities}
    requested = os.environ.get("TORCH_CUDA_ARCH_LIST", "")
    if requested and requested != "native":
        targets = set(requested.replace(" ", ";").split(";"))
        if not targets <= supported:
            raise ValueError(
                "MACA JIT supports the visible native targets only; "
                f"requested {sorted(targets)}, available {sorted(supported)}"
            )
        capabilities = {
            (int(target.split(".")[0]), int(target.split(".")[1])) for target in targets
        }
    flags = []
    for major, minor in sorted(capabilities):
        if major <= 0 or minor < 0:
            raise RuntimeError("MACA reported an invalid compute capability")
        arch = f"{major}{minor}"
        flags.append(f"-gencode=arch=compute_{arch},code=sm_{arch}")
    return flags


def install(maca_path):
    """Bind JIT helpers only for CPU Torch and a complete native MACA bridge.

    Explicit compiler settings remain authoritative. cucc is also the default
    host linker: the vendor driver translates -lcudart to MACA's real runtime.
    A runtime-only SDK leaves the optional JIT integration unavailable.
    """
    global _installed
    if _installed:
        return True
    if torch.version.cuda is not None:
        return False

    from torch.utils import cpp_extension

    configured = cpp_extension.CUDA_HOME or os.environ.get("CUDA_HOME")
    if not configured and not maca_path:
        return False
    bridge = Path(configured) if configured else Path(maca_path) / "tools/cu-bridge"
    compiler = bridge / "bin/cucc"
    if not compiler.is_file() or not (bridge / "include/cuda_runtime.h").is_file():
        return False

    previous = (
        torch.cuda.get_arch_list,
        torch.cuda.get_gencode_flags,
        cpp_extension._get_cuda_arch_flags,
        cpp_extension.CUDA_HOME,
        os.environ.get("CXX"),
        os.environ.get("PYTORCH_NVCC"),
    )
    try:
        torch.cuda.get_arch_list = get_arch_list
        torch.cuda.get_gencode_flags = get_gencode_flags
        cpp_extension._get_cuda_arch_flags = get_cuda_arch_flags
        if cpp_extension.CUDA_HOME is None:
            cpp_extension.CUDA_HOME = str(bridge)
        os.environ.setdefault("CXX", str(compiler))
        os.environ.setdefault("PYTORCH_NVCC", str(compiler))
    except BaseException:
        (
            torch.cuda.get_arch_list,
            torch.cuda.get_gencode_flags,
            cpp_extension._get_cuda_arch_flags,
            cpp_extension.CUDA_HOME,
            previous_cxx,
            previous_nvcc,
        ) = previous
        for name, value in (("CXX", previous_cxx), ("PYTORCH_NVCC", previous_nvcc)):
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        raise
    _installed = True
    return True
