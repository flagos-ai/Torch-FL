# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Populate the Ascend Native Host CPython compiler cache without an NPU."""

from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys
import sysconfig
from types import ModuleType


def main(root):
    import torch

    source = Path.cwd()
    if "torch_fl" in sys.modules:
        raise RuntimeError("The host prebuild requires a fresh interpreter")
    package = ModuleType("torch_fl")
    package.__path__ = [str(source / "torch_fl")]
    config = source / "torch_fl/configs/backends_ascend.conf"
    package.backend_config_path = lambda: str(config)
    record = ModuleType("torch_fl._build_config")
    record.PLATFORM = "ascend"
    record.ACCELERATOR = "ascend"
    record.KERNELS = ("flaggems", "vendor")
    record.NATIVE_HOSTS = True
    record.NATIVE_VENDOR = False
    package._build_config = record
    sys.modules["torch_fl"] = package
    sys.modules[record.__name__] = record

    # Supply the device API used by FlagGems to choose its published provider.
    # A hardware-dependent call remains unavailable during this build.
    module = ModuleType("torch.npu")
    module.is_available = lambda: False
    module.device_count = lambda: 0

    def unavailable(*args, **kwargs):
        raise RuntimeError("The CPU build has no Ascend device")

    module.get_device_properties = unavailable
    torch.npu = module
    from torch_fl._cann_version import ascend_registrations, install_version_api

    install_version_api(module)

    # The compile package initializer needs the installed C++ runtime. The TLE
    # import bootstrap itself only depends on the standard library.
    spec = spec_from_file_location(
        "ascend_tle_bootstrap", source / "torch_fl/compile/flagtree_ascend_tle.py"
    )
    bootstrap = module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    bootstrap.ensure_tle_importable()

    # FlagGems binds the stream getter at import time. No driver or stream
    # exists on the CPU builder, so an actual launch must still fail.
    from types import SimpleNamespace

    import triton

    triton.runtime.driver.set_active(SimpleNamespace(get_current_stream=unavailable))
    with ascend_registrations(torch):
        import flag_gems
    from torch_fl.compat.flaggems import ops
    from torch_fl.compat.flaggems.runtime import prepare_launches
    from torch_fl.native_host.backend import WHEEL_PACKAGE
    from torch_fl.native_host.build import (
        build_host_extensions,
        stage_python_hosts,
        translate_python_hosts,
    )

    if flag_gems.vendor_name != "ascend":
        raise RuntimeError(f"FlagGems selected {flag_gems.vendor_name}")
    ops.patch_layer_norm_backward("ascend")
    prepare_launches("ascend")
    platform = f"{sysconfig.get_platform()}-{sys.implementation.cache_tag}"
    output = root / "build" / f"lib.{platform}"
    temporary = root / "build" / f"temp.{platform}" / "native_hosts"
    sources = temporary / "sources"
    output_package = output.joinpath(*WHEEL_PACKAGE.split("."))
    sources.mkdir(parents=True)
    output_package.mkdir(parents=True)
    os.chdir(output)
    manifest = {"modules": {}, "closures": {}}
    python_hosts = stage_python_hosts(
        source, sources, output_package, WHEEL_PACKAGE, manifest
    )
    print(
        f"Generated {len(python_hosts)} extensions for {len(manifest['ops'])} FlagGems operators.",
        flush=True,
    )
    extensions = translate_python_hosts(python_hosts, 4)
    build_host_extensions(extensions, output, temporary, 4)
    print(f"Compiled {len(extensions)} Ascend Native Host extensions.", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
