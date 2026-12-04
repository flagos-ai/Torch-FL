# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile the Iluvatar CPython host extensions without an attached accelerator."""

import os
from pathlib import Path
import sys
import sysconfig
from types import ModuleType


def main(root):
    source = Path.cwd()
    package = ModuleType("torch_fl")
    package.__path__ = [str(source / "torch_fl")]
    config = source / "torch_fl/configs/backends_iluvatar.conf"
    package.backend_config_path = lambda: str(config)
    record = ModuleType("torch_fl._build_config")
    record.PLATFORM = "iluvatar"
    record.ACCELERATOR = "iluvatar"
    record.KERNELS = ("flaggems", "vendor")
    record.NATIVE_HOSTS = True
    record.NATIVE_VENDOR = True
    package._build_config = record
    sys.modules["torch_fl"] = package
    sys.modules[record.__name__] = record

    import flag_gems
    from torch_fl.compat.flaggems.runtime import prepare_launches
    from torch_fl.native_host.backend import WHEEL_PACKAGE
    from torch_fl.native_host.build import (
        build_host_extensions,
        stage_python_hosts,
        translate_python_hosts,
    )

    if flag_gems.vendor_name != "iluvatar":
        raise RuntimeError(f"FlagGems selected {flag_gems.vendor_name}")
    prepare_launches("iluvatar")
    platform = f"{sysconfig.get_platform()}-{sys.implementation.cache_tag}"
    output = root / "build" / f"lib.{platform}"
    temporary = root / "build" / f"temp.{platform}" / "native_hosts"
    sources = temporary / "sources"
    output_package = output.joinpath(*WHEEL_PACKAGE.split("."))
    sources.mkdir(parents=True)
    output_package.mkdir(parents=True)
    os.chdir(output)
    manifest = {"modules": {}, "closures": {}}
    hosts = stage_python_hosts(source, sources, output_package, WHEEL_PACKAGE, manifest)
    print(
        f"Generated {len(hosts)} extensions for {len(manifest['ops'])} operators.",
        flush=True,
    )
    extensions = translate_python_hosts(hosts, 4)
    build_host_extensions(extensions, output, temporary, 4)
    print(f"Compiled {len(extensions)} Iluvatar Native Host extensions.", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
