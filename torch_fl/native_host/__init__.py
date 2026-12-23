# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Build-time compiled FlagGems hosts, enabled by the wheel's build record."""

from contextlib import nullcontext
import os
from pathlib import Path

_hosts = None
_prepared = False


def _ensure_ready():
    """Complete the root package's pending accelerator activation on demand."""
    from torch_fl import _ensure_accelerator_ready

    _ensure_accelerator_ready()


def _bootstrap_launcher():
    """Install the prebuilt backend before FlagGems initializes its compiler driver."""
    global _prepared
    from torch_fl import _build_config

    if os.environ.get("_TORCH_FL_BUILDING_NATIVE_HOST") == "1":
        return
    if not getattr(_build_config, "NATIVE_HOSTS", False):
        return
    if "boxing" in _build_config.KERNELS:
        raise RuntimeError("native hosts require a non-boxing build")
    from .backend import get_backend

    backend = get_backend(_build_config.ACCELERATOR)
    manifest = Path(__file__).parent / "_generated/manifest.json"
    if not manifest.is_file():
        raise RuntimeError("this wheel's precompiled FlagGems hosts are missing")
    backend.prepare_runtime()
    from .load import install_launcher

    install_launcher("torch_fl.native_host._generated")
    _prepared = True


def _activate():
    global _hosts
    if not _prepared:
        return
    from torch_fl import _build_config, flagos

    # A device-masked worker can still import Torch-FL for seeding. Its
    # runtime has no device properties for the compiled host closures.
    if flagos.device_count() == 0:
        return
    from .backend import get_backend
    from .load import Hosts

    get_backend(_build_config.ACCELERATOR).initialize_runtime()
    # Hosts can be the first importer of FlagGems after dispatch preparation.
    registrations = nullcontext()
    if _build_config.ACCELERATOR == "ascend":
        import torch
        from torch_fl._cann_version import ascend_registrations

        registrations = ascend_registrations(torch)
    with registrations:
        _hosts = Hosts(Path(__file__).parent / "_generated")
    _hosts.activate()
    from . import vendor

    vendor.activate()


def audit():
    """Return source and artifact evidence for the active precompiled hosts."""
    _ensure_ready()
    if _hosts is None:
        raise RuntimeError("the wheel was built without native FlagGems hosts")
    return _hosts.audit()


def collect_device_build_outputs():
    """Record generated pointwise sources for an isolated device build."""
    _ensure_ready()
    if _hosts is None:
        raise RuntimeError("the wheel was built without native FlagGems hosts")
    _hosts.pointwise_build_outputs = {}


def enqueue_origins():
    """Return process-wide C++ and Python-argument enqueues by kernel name."""
    launcher = _model_runtime()
    if launcher is None or not hasattr(launcher, "enqueue_origins"):
        raise RuntimeError("install a Native Host wheel with enqueue-origin counters")
    return launcher.enqueue_origins()


def require_native_enqueues():
    """Reject Python-argument enqueues from the installed Native Host launcher.

    Enable this process-wide policy before starting inference. It stays enabled
    until process exit. Use :func:`enqueue_origins` to inspect prior submissions.
    """
    launcher = _model_runtime()
    if launcher is None or not hasattr(launcher, "require_native_enqueues"):
        raise RuntimeError("install a Native Host wheel with strict enqueue support")
    launcher.require_native_enqueues()


def execution_scope(device=None):
    """Bind the current device-library stream while ordinary eager code runs."""
    _ensure_ready()
    from .vendor import stream_scope

    return stream_scope(device)


def _model_runtime():
    """Return the installed runtime for precompiled operator hosts."""
    _ensure_ready()
    from torch_fl import _C

    if _hosts is not None and hasattr(_hosts, "typed"):
        from .load import _launcher_module

        return _launcher_module
    return getattr(_C, "_native_host", None)


def compile(model, *, dynamic=True, fullgraph=True):
    """Compile an inference host graph over the wheel's precompiled operators."""
    _ensure_ready()
    from .model import compile_model

    return compile_model(model, dynamic=dynamic, fullgraph=fullgraph)
