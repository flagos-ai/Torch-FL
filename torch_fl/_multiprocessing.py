# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""PyTorch multiprocessing integration for FlagOS storage and tensors."""

import os
from multiprocessing.reduction import ForkingPickler

import torch
from torch._namedtensor_internals import check_serializing_named_tensor
from torch.multiprocessing.reductions import reduce_storage, reduce_tensor

from . import _C


_FLAGOS_ERROR = (
    "torch.multiprocessing cannot share FlagOS storage across processes. "
    "Move the tensor to CPU before sending it and back to FlagOS in the child."
)


def _reduce_storage(storage):
    if storage.device.type == "flagos":
        raise RuntimeError(_FLAGOS_ERROR)
    return reduce_storage(storage)


def _reduce_hygon_tensor(tensor):
    if tensor.device.type != "flagos":
        return reduce_tensor(tensor)
    if tensor.requires_grad and not tensor.is_leaf:
        raise RuntimeError(
            "Cannot send a non-leaf FlagOS tensor requiring gradients. Detach it first."
        )
    check_serializing_named_tensor(tensor)
    torch.utils.hooks.warn_if_has_hooks(tensor)
    if (
        tensor.layout != torch.strided
        or tensor.is_nested
        or tensor.is_quantized
        or tensor.is_conj()
        or tensor.is_neg()
    ):
        raise RuntimeError(
            "This FlagOS tensor layout or view cannot be sent through HIP IPC."
        )
    payload, allocation = _C._export_hygon_ipc(tensor)
    lease = _keep_allocation(allocation) if allocation is not None else None
    return _rebuild_hygon_tensor, (
        payload,
        tuple(tensor.shape),
        tensor.stride(),
        tensor.dtype,
        tensor.storage_offset(),
        tensor.requires_grad,
        isinstance(tensor, torch.nn.Parameter),
        lease,
    )


def _rebuild_hygon_tensor(
    payload, shape, strides, dtype, offset, requires_grad, parameter, lease
):
    fd = lease.detach() if lease is not None else -1
    try:
        tensor = _C._import_hygon_ipc(payload, shape, strides, dtype, offset, fd)
    finally:
        if fd >= 0:
            os.close(fd)
    if parameter:
        return torch.nn.Parameter(tensor, requires_grad=requires_grad)
    return tensor.requires_grad_(requires_grad)


def _keep_allocation(allocation):
    from multiprocessing.resource_sharer import DupFd

    from ._ipc_leases import keep_until_closed

    # DupFd's resource-sharer server owns the peer until the receiver detaches it.
    # After detach, the receiver's Storage owns the only remaining peer descriptor.
    import socket

    monitor, peer = socket.socketpair()
    try:
        with peer:
            lease = DupFd(peer.fileno())
        keep_until_closed(monitor, allocation)
    except BaseException:
        monitor.close()
        raise
    return lease


def register_reducers(*, hygon_ipc):
    ForkingPickler.register(torch.UntypedStorage, _reduce_storage)
    if hygon_ipc:
        for tensor_type in (*torch._tensor_classes, torch.Tensor, torch.nn.Parameter):
            ForkingPickler.register(tensor_type, _reduce_hygon_tensor)
