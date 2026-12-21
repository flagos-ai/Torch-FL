# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""CANN version queries used by FlagGems during compilation and execution."""

from contextlib import contextmanager
from importlib.machinery import ModuleSpec
import os
from pathlib import Path
import re
import sys
from types import ModuleType


def get_cann_version(module="CANN"):
    root = Path(
        os.getenv("ASCEND_HOME_PATH")
        or os.getenv("ASCEND_HOME")
        or "/usr/local/Ascend/ascend-toolkit/latest"
    )
    for path in (
        root / "version.cfg",
        root / "version.info",
        *root.glob("*/ascend_toolkit_install.info"),
    ):
        if path.is_file():
            match = re.search(
                r"(?im)^\s*version\s*[:=]\s*(\d+\.\d+\.\d+)", path.read_text()
            )
            if match:
                return match[1]
    version = root.resolve().name
    return version if re.fullmatch(r"\d+\.\d+\.\d+", version) else None


def install_version_api(npu):
    """Expose the version helper at both import locations used by FlagGems."""
    package = sys.modules.get("torch_npu")
    if package is None:
        package = ModuleType("torch_npu")
        package.__spec__ = ModuleSpec("torch_npu", None, origin="torch_fl_shim")
        package.__torch_fl_shim__ = True
        sys.modules["torch_npu"] = package
    if not getattr(package, "__torch_fl_shim__", False):
        raise RuntimeError("Another PrivateUse1 provider has already loaded torch_npu")
    # FlagGems probes optional stream helpers with getattr during CPU prebuild.
    if not hasattr(package, "_C"):
        package._C = sys.modules["torch_npu._C"] = ModuleType("torch_npu._C")
    utils = ModuleType("torch_npu.npu.utils")
    utils.get_cann_version = get_cann_version
    package.npu = npu
    package.utils = npu.utils = utils
    sys.modules["torch_npu.npu"] = npu
    sys.modules["torch_npu.npu.utils"] = sys.modules["torch_npu.utils"] = utils


@contextmanager
def ascend_registrations(torch):
    """Route FlagGems' NPU-only custom op to the current PrivateUse1 name."""
    register = torch.library.custom_op

    def custom_op(name, *args, **kwargs):
        if (
            name == "flag_gems::_dyn_quant_matmul_4bit_ascend"
            and kwargs.get("device_types") == "npu"
        ):
            kwargs["device_types"] = torch._C._get_privateuse1_backend_name()
        return register(name, *args, **kwargs)

    torch.library.custom_op = custom_op
    try:
        yield
    finally:
        torch.library.custom_op = register
