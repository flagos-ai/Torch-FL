# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Keep accelerator SDKs but remove the image's PyTorch stack from CI."""

import importlib.metadata
from importlib.machinery import PathFinder
import os
from pathlib import Path
import subprocess
import sys
import sysconfig


EXTENSIONS = {
    "torch-npu",
    "torch-gcu",
    "torch-musa",
    "torch-xmlir",
    "torch-mlu",
    "torch-xray",
    "torch-xray-import-hook",
}
IMAGE_PACKAGES = EXTENSIONS | {"torch", "torchvision", "torchaudio", "torchtext"}


def installed():
    return {
        dist.name.lower().replace("_", "-")
        for dist in importlib.metadata.distributions()
    }


def remove():
    if (
        sys.prefix != "/flagos"
        or sys.prefix == sys.base_prefix
        or os.environ.get("GITHUB_ACTIONS") != "true"
    ):
        raise RuntimeError("Expected the disposable /flagos CI virtual environment")
    site = Path(sysconfig.get_path("purelib"))
    if not site.resolve().is_relative_to("/flagos"):
        raise RuntimeError(f"Unexpected image package directory: {site}")
    packages = installed() & IMAGE_PACKAGES
    if packages:
        subprocess.run(
            [sys.executable, "-I", "-m", "pip", "uninstall", "-y", *sorted(packages)],
            check=True,
        )
    if installed() & IMAGE_PACKAGES or any(
        PathFinder.find_spec(name) is not None
        for name in (
            "torch",
            "torch_xray_import_hook",
            *(pkg.replace("-", "_") for pkg in EXTENSIONS),
        )
    ):
        raise RuntimeError("Image Torch packages remain after uninstall")


def verify(version):
    if installed() & EXTENSIONS:
        raise RuntimeError("Vendor PyTorch extension in the job environment")
    import torch

    if (
        torch.__version__ != version + "+cpu"
        or torch.version.cuda is not None
        or torch.version.hip is not None
        or not Path(torch.__file__).resolve().is_relative_to(sys.prefix)
    ):
        raise RuntimeError(
            f"Expected isolated CPU torch {version}, got {torch.__version__} at {torch.__file__}"
        )
    print(f"Verified CPU torch {torch.__version__} at {torch.__file__}")


if __name__ == "__main__":
    if sys.argv[1:] == ["remove"]:
        remove()
    elif sys.argv[1:2] == ["verify"]:
        verify(sys.argv[2])
    else:
        raise SystemExit("Expected remove or verify VERSION")
