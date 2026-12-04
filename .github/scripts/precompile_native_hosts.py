# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Precompile Native Host CPython extensions on a CPU worker."""

import os
from pathlib import Path
import sys
import sysconfig
from types import ModuleType


def prepare_source_package(source, vendor):
    """Import the build helpers without starting the installed wheel runtime."""
    if "torch_fl" in sys.modules:
        raise RuntimeError("Native Host prebuild requires a fresh interpreter")
    root = source / "torch_fl"
    conf = root / "configs" / f"backends_{vendor}.conf"
    if not conf.is_file():
        raise FileNotFoundError(conf)
    package = ModuleType("torch_fl")
    package.__path__ = [str(root)]
    package.backend_config_path = lambda: str(conf)
    # The indexed-reduction adapter is read as source on a CPU worker.
    package.flagos = ModuleType("torch_fl.flagos")
    build = ModuleType("torch_fl._build_config")
    # Match the default build record produced by build_native_hosts_ci.sh.
    build.PLATFORM = "ppu" if vendor == "thead" else vendor
    build.ACCELERATOR = vendor
    build.KERNELS = ("flaggems", "vendor")
    build.NATIVE_HOSTS = True
    build.NATIVE_VENDOR = vendor == "thead"
    package._build_config = build
    sys.modules["torch_fl"] = package
    sys.modules[build.__name__] = build


def main(build_root, vendor):
    source = Path.cwd()
    prepare_source_package(source, vendor)

    import flag_gems
    from torch_fl.compat.flaggems import ops
    from torch_fl.compat.flaggems.runtime import prepare_launches
    from torch_fl.native_host.backend import WHEEL_PACKAGE
    from torch_fl.native_host.build import (
        build_host_extensions,
        stage_python_hosts,
        translate_python_hosts,
    )

    if flag_gems.vendor_name != vendor:
        raise RuntimeError(f"FlagGems selected {flag_gems.vendor_name} for {vendor}")
    ops.patch_layer_norm_backward(vendor)
    prepare_launches(vendor)
    platform = f"{sysconfig.get_platform()}-{sys.implementation.cache_tag}"
    destination = build_root / "build" / f"lib.{platform}"
    temporary = build_root / "build" / f"temp.{platform}" / "native_hosts"
    sources = temporary / "sources"
    package = destination.joinpath(*WHEEL_PACKAGE.split("."))
    sources.mkdir(parents=True)
    package.mkdir(parents=True)
    os.chdir(destination)
    jobs = min(8, int(os.environ.get("FLAGOS_BUILD_JOBS", "4")))
    manifest = {"modules": {}, "closures": {}}
    python_hosts = stage_python_hosts(source, sources, package, WHEEL_PACKAGE, manifest)
    extensions = translate_python_hosts(python_hosts, jobs)
    build_host_extensions(extensions, destination, temporary, jobs)
    print(
        f"Prepared {len(extensions)} CPython extensions covering {len(manifest['ops'])} operators.",
        flush=True,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
