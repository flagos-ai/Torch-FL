# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Keep accelerator SDKs but remove the image's PyTorch stack from CI."""

import importlib
import importlib.metadata
from importlib.machinery import PathFinder
import os
from pathlib import Path
import shutil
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


def remnants(names):
    importlib.invalidate_caches()
    return sorted(
        (installed() & names)
        | {
            name
            for name in names
            if PathFinder.find_spec(name.replace("-", "_")) is not None
        }
    )


def purge_orphans(site):
    # pip leaves files outside RECORD behind, including namespace directories.
    for name in IMAGE_PACKAGES:
        module = name.replace("-", "_")
        for path in (site / module, site / (module + ".py")):
            if path.is_symlink() or path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)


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
    purge_orphans(site)
    if remaining := remnants(IMAGE_PACKAGES):
        raise RuntimeError(f"Image Torch packages remain after uninstall: {remaining}")
    print("Verified image Torch packages removed")


def verify(version):
    if remaining := remnants(EXTENSIONS):
        raise RuntimeError(
            f"Vendor PyTorch extension in the job environment: {remaining}"
        )
    import torch

    expected = version if sys.platform == "darwin" else version + "+cpu"
    if (
        torch.__version__ != expected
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
