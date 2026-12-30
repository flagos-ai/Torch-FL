# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the MetaX runtime and FlagGems provider used by integration CI."""

import argparse
import hashlib
import importlib
import importlib.util
import os
from pathlib import Path
import re
import sys


def library_digests(directory):
    digests = {}
    for path in directory.iterdir():
        if path.is_file():
            with path.open("rb") as stream:
                digests[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return digests


def missing_entrypoints(flag_gems, names):
    missing = []
    for name in names:
        try:
            getattr(flag_gems, name)
            continue
        except Exception:  # noqa: BLE001 - resolve the generated dispatcher's module fallback
            pass
        if "." in name:
            prefix, last = name.rsplit(".", 1)
            try:
                getattr(importlib.import_module(f"flag_gems.{prefix}"), last)
                continue
            except Exception:  # noqa: BLE001 - the diagnostic lists every unresolved name
                pass
        missing.append(name)
    return missing


def check_runtime(source, installed):
    if not installed:
        sys.path.insert(0, str(source))
    torch = importlib.util.find_spec("torch")
    library = Path(torch.submodule_search_locations[0]) / "lib"
    before = library_digests(library)

    # Torch-FL selects the MetaX core before FlagGems resolves its device.
    import torch_fl
    from torch_fl import _build_config
    import flag_gems
    import triton

    if installed:
        root = Path(os.environ["RUNNER_TEMP"], "torch-fl-native-host-install")
        package = Path(torch_fl.__file__).resolve()
        if not package.is_relative_to(root.resolve()) or not _build_config.NATIVE_HOSTS:
            raise RuntimeError(
                f"Expected the installed MetaX Native Host wheel, got {package}"
            )
    kernels = _build_config.KERNELS
    if "flaggems" not in kernels or "boxing" in kernels:
        raise RuntimeError(f"Unexpected MetaX kernel sets {kernels}")

    generated = source / "csrc/aten/generated/flaggems_python_kernels.cc"
    names = sorted(
        set(re.findall(r'"flag_gems\.([A-Za-z0-9_.]+)"', generated.read_text()))
    )
    gaps = missing_entrypoints(flag_gems, names)
    if gaps:
        raise RuntimeError(f"Missing MetaX FlagGems entry points {gaps}")
    if library_digests(library) != before:
        raise RuntimeError("MetaX import changed the installed Torch library files")

    print(f"FlagGems cohort has all {len(names)} generated entry points.")
    print(f"Triton {triton.__version__} ({triton.__file__})")
    print(f"FlagGems {flag_gems.__version__} ({flag_gems.__file__})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installed", action="store_true")
    args = parser.parse_args()
    check_runtime(Path(__file__).resolve().parents[2], args.installed)


if __name__ == "__main__":
    main()
