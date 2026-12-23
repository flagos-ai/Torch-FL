# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NCCL transport for one NVIDIA Native Host device per rank."""

import ctypes as c
import time
import weakref

import torch
import torch.distributed as dist

from .process_group import (
    _allgather_into_tensor_coalesced,
    _completed_work,
    _reduce_scatter_tensor_coalesced,
)


class _Uid(c.Structure):
    _fields_ = [("internal", c.c_char * 128)]


_TYPES = {
    torch.int8: 0,
    torch.uint8: 1,
    torch.bool: 1,
    torch.int32: 2,
    torch.int64: 4,
    torch.float16: 6,
    torch.float32: 7,
    torch.float64: 8,
    torch.bfloat16: 9,
}
_OPS = {
    dist.ReduceOp.SUM: 0,
    dist.ReduceOp.PRODUCT: 1,
    dist.ReduceOp.MAX: 2,
    dist.ReduceOp.MIN: 3,
    dist.ReduceOp.AVG: 4,
}


def nccl_version():
    """Return the actual SDK version for c10d logging on CPU PyTorch."""
    value = c.c_int()
    rc = c.CDLL("libnccl.so.2").ncclGetVersion(c.byref(value))
    if rc:
        raise RuntimeError(f"ncclGetVersion returned {rc}")
    major, tail = divmod(value.value, 10000 if value.value >= 20900 else 1000)
    return (major, *divmod(tail, 100))


class _StreamWork(dist.Work):
    """Order a consumer stream after an FSDP collective without blocking the CPU."""

    def __init__(self, stream, source, output):
        super().__init__()
        self.device = output.device
        self.done = torch.Event(device=self.device)
        self.done.record(stream)
        self.buffers = (output,) if source is output else (source, output)
        for tensor in self.buffers:
            tensor.record_stream(stream)

    def wait(self, timeout=None):
        if timeout is not None and timeout.total_seconds() > 0:
            deadline = time.monotonic() + timeout.total_seconds()
            while not self.done.query():
                if time.monotonic() >= deadline:
                    raise TimeoutError("NCCL stream wait timed out")
                time.sleep(0.001)
        self.done.wait(torch.flagos.current_stream(self.device))
        return True

    def is_completed(self):
        return self.done.query()

    def result(self):
        self.wait()
        return [self.buffers[-1]]

    def get_future(self):
        # CPU-backed Futures cannot fence a callback's device stream. Only
        # callers asking for a Future need the event to complete on the host.
        self.done.synchronize()
        future = torch.futures.Future()
        future.set_result([self.buffers[-1]])
        return future


class NativeNccl:
    allgather_into_tensor_coalesced = _allgather_into_tensor_coalesced
    reduce_scatter_tensor_coalesced = _reduce_scatter_tensor_coalesced

    def __init__(self, store, rank, world_size, timeout):
        self.size = world_size
        self.device = torch.device("flagos", torch.flagos.current_device())
        # Private, single-member group holds c10d's group identity only.
        identity = dist.PrefixStore(f"identity/{rank}", store)
        self.c10d_backend = dist.ProcessGroupGloo(
            identity, 0, 1, **({"timeout": timeout} if timeout else {})
        )
        self.lib = c.CDLL("libnccl.so.2")
        self.lib.ncclGetErrorString.restype = c.c_char_p
        self.comm = c.c_void_p()
        uid = _Uid()
        if rank == 0:
            self._check(self.lib.ncclGetUniqueId(c.byref(uid)))
            store.set("nccl_uid", bytes(uid))
        else:
            uid = _Uid.from_buffer_copy(store.get("nccl_uid"))
        self._check(
            self.lib.ncclCommInitRank(c.byref(self.comm), world_size, uid, rank)
        )
        self._close = weakref.finalize(self, self.lib.ncclCommDestroy, self.comm)

    def _check(self, rc):
        if rc:
            raise RuntimeError(self.lib.ncclGetErrorString(rc).decode())

    def _validate(self, t):
        if (
            t.device != self.device
            or t.layout != torch.strided
            or not t.is_contiguous()
            or t.is_conj()
            or t.is_neg()
        ):
            raise ValueError(f"NCCL requires contiguous storage on {self.device}")
        if t.dtype not in _TYPES:
            raise TypeError(f"Unsupported NCCL dtype: {t.dtype}")

    def _run(self, name, x, y, *options, stream_ordered=False):
        self._validate(x)
        self._validate(y)
        if torch.flagos.current_device() != self.device.index:
            raise RuntimeError("NCCL communicator device changed")
        count = y.numel() if name == "ReduceScatter" else x.numel()
        if (
            x.dtype != y.dtype
            or x.numel() != count * (self.size if name == "ReduceScatter" else 1)
            or y.numel() != count * (self.size if name == "AllGather" else 1)
        ):
            raise ValueError("Incompatible NCCL buffer sizes or dtypes")
        stream = torch.flagos.current_stream(self.device)
        self._check(
            getattr(self.lib, "nccl" + name)(
                c.c_void_p(x.data_ptr()),
                c.c_void_p(y.data_ptr()),
                c.c_size_t(count),
                _TYPES[x.dtype],
                *options,
                self.comm,
                c.c_void_p(torch.flagos.get_raw_stream(self.device)),
            )
        )
        if stream_ordered or name in ("AllGather", "ReduceScatter"):
            return _StreamWork(stream, x, y)
        stream.synchronize()
        return _completed_work([y])

    @staticmethod
    def _op(opts, tensor):
        op = getattr(opts.reduceOp, "op", opts.reduceOp)
        if tensor.dtype == torch.bool:
            # NCCL sees bytes. Keep boolean SUM canonical even for >255 ranks.
            if op == dist.ReduceOp.SUM:
                op = dist.ReduceOp.MAX
            elif op == dist.ReduceOp.AVG:
                raise ValueError("Cannot use ReduceOp.AVG with bool")
        return _OPS[op]

    def allreduce(self, tensors, opts):
        # FSDP launches reductions on its own stream. Work.wait orders the
        # consumer without making the host wait for the whole gradient bucket.
        # The barrier's direct call to _run must still block the host.
        if len(tensors) == 1:
            (tensor,) = tensors
            return self._run(
                "AllReduce", tensor, tensor, self._op(opts, tensor), stream_ordered=True
            )
        for tensor in tensors:
            self._run("AllReduce", tensor, tensor, self._op(opts, tensor))
        return _completed_work(tensors)

    allreduce_coalesced = allreduce

    def broadcast(self, tensors, opts):
        (x,) = tensors
        if opts.rootTensor != 0:
            raise ValueError("Expected one tensor per rank")
        return self._run("Broadcast", x, x, opts.rootRank)

    def reduce(self, tensors, opts):
        (x,) = tensors
        return self._run("Reduce", x, x, self._op(opts, x), opts.rootRank)

    def _allgather_base(self, output, source, opts):
        return self._run("AllGather", source, output)

    def _reduce_scatter_base(self, output, source, opts):
        return self._run("ReduceScatter", source, output, self._op(opts, source))

    def _validate_list(self, parts, example):
        self._validate(example)
        if len(parts) != self.size:
            raise ValueError("Expected one tensor per rank")
        for part in parts:
            self._validate(part)
            if part.shape != example.shape or part.dtype != example.dtype:
                raise ValueError("NCCL requires matching shapes and dtypes")

    @torch.no_grad()
    def allgather(self, outputs, inputs, opts):
        (source,) = inputs
        (parts,) = outputs
        self._validate_list(parts, source)
        result = source.new_empty((self.size, *source.shape))
        self._allgather_base(result, source, opts)
        for dst, src in zip(parts, result, strict=True):
            dst.copy_(src)
        torch.flagos.current_stream(self.device).synchronize()
        return _completed_work(outputs)

    def reduce_scatter(self, outputs, inputs, opts):
        (dst,) = outputs
        (parts,) = inputs
        self._validate_list(parts, dst)
        return self._reduce_scatter_base(dst, torch.stack(parts), opts)

    def barrier(self, opts):
        x = torch.zeros(1, device=self.device, dtype=torch.int32)
        return self._run("AllReduce", x, x, 0)
