# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""DTK rocBLAS reductions on Hygon PrivateUse1 storage."""

import ctypes as ct
import threading
import weakref

import torch


def _check(status, operation):
    if status:
        raise RuntimeError(f"rocBLAS {operation} failed with status {status}")


class _Handle:
    def __init__(self):
        self.lib = lib = ct.CDLL("librocblas.so.4")
        ptr, size = ct.c_void_p, ct.c_int64
        lib.rocblas_create_handle.argtypes = [ct.POINTER(ptr)]
        lib.rocblas_destroy_handle.argtypes = [ptr]
        lib.rocblas_set_pointer_mode.argtypes = [ptr, ct.c_int]
        lib.rocblas_set_stream.argtypes = [ptr, ptr]
        lib.rocblas_dnrm2_strided_batched_64.argtypes = [
            ptr,
            size,
            ptr,
            size,
            size,
            size,
            ptr,
        ]
        self.handle = ptr()
        _check(lib.rocblas_create_handle(ct.byref(self.handle)), "create_handle")
        weakref.finalize(self, lib.rocblas_destroy_handle, self.handle)
        # rocblas_pointer_mode_device writes results to the caller's stream.
        _check(lib.rocblas_set_pointer_mode(self.handle, 1), "set_pointer_mode")


_local = threading.local()


def vector_norm(source, axis, keepdim):
    """Reduce one axis, or the flattened input when axis is -1."""
    if source.dtype != torch.float64 or source.device.type != "flagos":
        raise ValueError("Hygon dnrm2 requires a float64 flagos tensor")
    with torch.flagos.device(source.device):
        if axis == -1 or source.ndim == 0:
            shape = (1,) * source.ndim if keepdim else ()
            rows = source.reshape(-1)
        else:
            shape = list(source.shape)
            if keepdim:
                shape[axis] = 1
            else:
                shape.pop(axis)
            rows = source.movedim(axis, -1)
        if not source.numel():
            return source.new_zeros(shape)
        rows = rows.contiguous()
        result = source.new_empty(shape)
        # Handles carry mutable stream state. Never share one across threads
        # or devices, and rebind it on every call after a stream switch.
        if not hasattr(_local, "handles"):
            _local.handles = {}
        if source.device not in _local.handles:
            _local.handles[source.device] = _Handle()
        state = _local.handles[source.device]
        stream = torch.flagos.current_stream(source.device).cuda_stream
        _check(state.lib.rocblas_set_stream(state.handle, stream), "set_stream")
        width = rows.size(-1)
        _check(
            state.lib.rocblas_dnrm2_strided_batched_64(
                state.handle,
                width,
                rows.data_ptr(),
                1,
                width,
                result.numel(),
                result.data_ptr(),
            ),
            "dnrm2_strided_batched",
        )
        return result
