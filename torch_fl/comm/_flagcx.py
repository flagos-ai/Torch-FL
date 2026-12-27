# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Use the published FlagCX ctypes API without loading its PyTorch extension."""

import functools
import importlib.metadata
import importlib.util
import sys
import threading
import weakref

import torch


@functools.lru_cache(maxsize=1)
def load_api():
    root = importlib.metadata.distribution("flagcx").locate_file("flagcx")
    spec = importlib.util.spec_from_file_location(
        "_torch_fl_flagcx_api", root / "api.py"
    )
    module = importlib.util.module_from_spec(spec)
    # dataclasses consults sys.modules during class creation.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise
    return module, str(root / "lib/libflagcx.so")


def _release(lib, comm, stream, device):
    with torch.flagos.device(device):
        try:
            lib.adaptor_stream_destroy(stream)
        finally:
            lib.flagcxCommDestroy(comm)


class DeviceCollectives:
    """One synchronous FlagCX communicator per group, bound on first use."""

    def __init__(self, store, rank, size):
        self.api, path = load_api()
        self.lib = self.api.FLAGCXLibrary(path)
        self.store, self.rank, self.size = store, rank, size
        self.device = None
        self.lock = threading.Lock()

    def _bind(self, device):
        if self.device is not None:
            if device != self.device:
                raise RuntimeError("FlagCX group already bound to a different device")
            return
        key = "torch_fl/flagcx/id"
        if self.rank == 0:
            self.store.set(key, bytes(self.lib.flagcxGetUniqueId()))
        uid = self.lib.unique_id_from_bytes(self.store.get(key))
        self.comm = self.lib.flagcxCommInitRank(self.size, uid, self.rank)
        try:
            self.stream = self.lib.adaptor_stream_create()
        except Exception:
            self.lib.flagcxCommDestroy(self.comm)
            raise
        self.device = device
        cleanup = weakref.finalize(
            self, _release, self.lib, self.comm, self.stream, device
        )
        cleanup.atexit = False

    def run(self, operation, source, output, opts):
        if source.device != output.device or source.dtype != output.dtype:
            raise ValueError("FlagCX requires matching devices and dtypes")
        gather = operation == "AllGather"
        scatter = operation == "ReduceScatter"
        count = output.numel() if scatter else source.numel()
        if source.numel() != count * (
            self.size if scatter else 1
        ) or output.numel() != count * (self.size if gather else 1):
            raise ValueError("FlagCX collective buffer size mismatch")
        if not count:
            return
        dtype = self.api.flagcxDataTypeEnum.from_torch(source.dtype)
        args = []
        if operation in ("AllReduce", "Reduce", "ReduceScatter"):
            args.append(
                self.api.flagcxRedOpTypeEnum.from_torch(
                    getattr(opts.reduceOp, "op", opts.reduceOp)
                )
            )
        if operation in ("Broadcast", "Reduce"):
            if opts.rootTensor != 0 or not 0 <= opts.rootRank < self.size:
                raise ValueError("Invalid FlagCX root")
            args.append(opts.rootRank)
        with self.lock, torch.flagos.device(source.device), torch.no_grad():
            self._bind(source.device)
            send = source.contiguous()
            recv = (
                output
                if output.is_contiguous()
                else torch.empty_like(output, memory_format=torch.contiguous_format)
            )
            # The adaptor owns a distinct stream. Complete producers first and
            # keep both buffers alive until the collective has finished.
            torch.flagos.synchronize(source.device)
            getattr(self.lib, "flagcx" + operation)(
                send.data_ptr(),
                recv.data_ptr(),
                count,
                dtype,
                *args,
                self.comm,
                self.stream,
            )
            self.lib.sync_stream(self.stream)
            if recv is not output and (
                operation != "Reduce" or self.rank == opts.rootRank
            ):
                output.copy_(recv)
                torch.flagos.synchronize(source.device)
