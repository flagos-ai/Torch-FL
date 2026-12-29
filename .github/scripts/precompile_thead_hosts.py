# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Precompile the T-Head Native Host CPython extensions on a CPU worker."""

import os
from pathlib import Path
import sys
import sysconfig
from types import ModuleType


def prepare_source_package(source):
    """Import the build helpers without starting the installed wheel runtime."""
    if "torch_fl" in sys.modules:
        raise RuntimeError("Native Host prebuild requires a fresh interpreter")
    root = source / "torch_fl"
    conf = root / "configs" / "backends_thead.conf"
    if not conf.is_file():
        raise FileNotFoundError(conf)
    package = ModuleType("torch_fl")
    package.__path__ = [str(root)]
    package.backend_config_path = lambda: str(conf)
    # The indexed-reduction adapter is read as source on a CPU worker.
    package.flagos = ModuleType("torch_fl.flagos")
    build = ModuleType("torch_fl._build_config")
    # Match the default build record produced by build_native_hosts_ci.sh.
    build.PLATFORM = "ppu"
    build.ACCELERATOR = "thead"
    build.KERNELS = ("flaggems", "vendor")
    build.NATIVE_HOSTS = True
    build.NATIVE_VENDOR = True
    package._build_config = build
    sys.modules["torch_fl"] = package
    sys.modules[build.__name__] = build


def main(build_root):
    source = Path.cwd()
    prepare_source_package(source)

    # The RC captures driver.active at module scope in greater_.py. This
    # process only translates hosts. Any device call must still fail here.
    from triton.runtime import driver

    driver.set_active(object())
    import flag_gems
    from torch_fl.compat.flaggems import ops
    from torch_fl.compat.flaggems.runtime import prepare_launches
    from torch_fl.native_host.backend import WHEEL_PACKAGE
    from torch_fl.native_host.build import (
        build_host_extensions,
        stage_python_hosts,
        translate_python_hosts,
    )

    if flag_gems.vendor_name != "thead":
        raise RuntimeError(f"FlagGems selected {flag_gems.vendor_name} for T-Head")
    ops.patch_layer_norm_backward("thead")
    prepare_launches("thead")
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
    main(Path(sys.argv[1]).resolve())
