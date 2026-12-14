# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""TOPS launch adapter for the published Enflame FlagTree backend."""

import ctypes
import importlib
import os
from pathlib import Path
import re
from types import SimpleNamespace

from ..backend import BackendConfig, BackendInterface, BuildOptions, LauncherOptions
from .driver import active_drivers, bind_instances, reject_compilation


def _build_utility(tops: Path, source: Path, source_dir: Path) -> Path:
    """Adapt the published loader only for a TOPS 4 native-host build."""
    # This build bypasses FlagTree's JIT hook. It uses TOPS_HOME, not CAPS_PATH.
    header = tops / "include/tops_runtime_api.h"
    if not header.is_file():
        return source
    version = re.search(
        rb"(?m)^\s*#\s*define\s+TOPSRT_VERSION\s+(\d+)\b", header.read_bytes()
    )
    if version is None or int(version[1]) < 4000:
        return source

    names = {
        "TOPS_SUCCESS": "topsSuccess",
        "topsDeviceProp_t": "topsDeviceProp",
        "ThreadDim": "threadDim",
        "TOPS_ERROR_INVALID_VALUE": "topsErrorInvalidValue",
    }
    tokens = re.compile(r"\b(?:" + "|".join(names) + r")\b")
    original = source.read_text(encoding="utf-8")
    adapted = tokens.sub(lambda match: names[match[0]], original)
    if adapted == original:
        return source
    # The manifest must continue to fingerprint the unmodified driver.
    staged = source_dir / "enflame/gcu.cpp"
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_text(adapted, encoding="utf-8")
    return staged


def prepare(source, metadata, driver):
    """Resolve the published scalar-pointer ABI once per device specialization."""
    # FlagTree 3.7 adds a descriptor flag absent from the shared descriptor value.
    # Reject that ABI rather than silently packing the 3.6 layout for it.
    if driver._triton_version() != (3, 6):
        raise RuntimeError("Enflame native hosts require the published Triton 3.6 ABI")
    signature = driver._expand_signature(source.signature.values())
    runtime = [kind for kind in signature if kind != "constexpr"]
    pointers = tuple(getattr(metadata, "ptr_int_args", ()))
    for position in pointers:
        if (
            type(position) is not int
            or position < 0
            or position >= len(runtime)
            or runtime[position] not in ("i64", "u64")
        ):
            raise ValueError("invalid Enflame integer pointer argument metadata")
    fields = {
        name: getattr(metadata, name)
        for name in (
            "name",
            "num_warps",
            "shared",
            "arch",
            "num_ctas",
            "cluster_dims",
            "launch_cooperative_grid",
            "redundant_sip",
            "global_scratch_size",
            "profile_scratch_size",
            "launch_pdl",
            "tensordesc_meta",
        )
        if hasattr(metadata, name)
    }
    fields["ptr_int_args"] = pointers
    return SimpleNamespace(**fields)


class Backend(BackendInterface):
    config = BackendConfig(
        vendor="enflame",
        compiler_backend="gcu",
        driver_directory="enflame",
        driver_entry="backend",
        driver_files=(
            "backend.py",
            "driver.py",
            "utils/gcu.cpp",
            "compiler.py",
            "VERSION",
        ),
        utility_module="gcu_utils",
        capabilities=177,
        scratch_alignment=256,
        launcher_headers=("tops_launch.h",),
    )

    def extension_options(self, driver: Path, source_dir: Path) -> BuildOptions:
        tops = Path(os.environ.get("TOPS_HOME") or "/opt/tops")
        toolkit: LauncherOptions = {
            "include_dirs": [str(tops / "include")],
            "library_dirs": [str(tops / "lib"), str(tops / "lib64")],
            "libraries": ["topsrt"],
        }
        source = driver / "utils/gcu.cpp"
        utility = _build_utility(tops, source, source_dir)
        return toolkit, {
            **toolkit,
            "sources": [str(utility)],
            "include_dirs": [*toolkit["include_dirs"], str(source.parent)],
            "language": "c++",
            "extra_compile_args": ["-std=c++17"],
        }

    def bind_driver(self, module, utilities, create_launcher, current_stream) -> None:
        wrapper = importlib.import_module("triton.backends.enflame.driver")

        runtime = (
            Path(importlib.import_module("torch_fl").__file__).parent
            / "lib/libflagos.so"
        )
        enable = ctypes.CDLL(
            str(runtime), mode=ctypes.RTLD_GLOBAL
        ).FlagosEnflameEnableInterop
        enable.argtypes = [ctypes.c_uint32]
        enable.restype = ctypes.c_int
        if enable(2):
            raise RuntimeError("Enflame native-host stream interop ABI was rejected")

        def create(source, metadata):
            return create_launcher(source, prepare(source, metadata, module))

        module.GCUUtils = lambda: utilities
        module.GcuLauncher = create
        module.build_gcu_ext = reject_compilation
        module.compile_module_from_src = reject_compilation
        module._flagos_native_stream = current_stream
        # The existing compatibility layer wraps both constructors to restore
        # current-device/stream binding. Keep that wrapper and apply ours last.
        if not getattr(module.GCUDriver.__init__, "_flagos_native_host", False):
            original = module.GCUDriver.__init__

            def initialize(instance, *args, **kwargs):
                original(instance, *args, **kwargs)
                instance.get_current_stream = lambda device=0: (
                    module._flagos_native_stream(device)
                )

            initialize._flagos_native_host = True
            module.GCUDriver.__init__ = initialize
        wrapped = getattr(wrapper._GCUDriver, "instance", None)
        for active in (*active_drivers(), wrapped):
            bind_instances(
                (active, getattr(active, "_driver", None)),
                utilities,
                create,
                current_stream,
            )
