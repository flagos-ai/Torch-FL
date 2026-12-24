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

"""Eager operator dispatch through the s600-ops VPU kernel library.

This is the alternative to the hbdk4/hbm operator library behind
`FLAGOS_BPU_BACKEND=s600ops`. It has no dependency on hbdk, hbm or hbrt4 at
build time or at run time: the kernels are VPU images and task blobs embedded
in `libs600ops.so`, an aarch64-native library that submits them to libbpu
directly. Only the C ABI in `include/s600ops.h` and `include/s600vpu.h` is
used here, through ctypes, so the Python package of s600-ops is not required.

Shape bucketing works the same way as `eager.KernelLibrary`: a request is
rounded up to the smallest bucket that holds it, the kernel runs on the whole
bucket and the response is cropped back to the request's shape. Elementwise
ops are independent per lane, so the zero padding past the request cannot
change the lanes inside it. A request larger than the largest bucket, or for
an op/dtype the library does not implement, falls back to the NumPy reference
instead of failing.

Data path: `s600_run` (copy) rather than `s600_run_ext` (zero copy). The
zero-copy entry point requires pointers that `hb_bpu_mem_device_iova` can
resolve, which means buffers from `hb_bpu_mem_alloc` or a registered region.
flagos device tensors are `hbUCPMallocCached` allocations from the UCP
allocator, and handing one to `s600_run_ext` on the board returned success
with garbage output (libbpu logs "Can't get record bpu map" for every buffer
and the patched device addresses are zero). Each call therefore copies the
request into a bucket-sized host buffer, lets s600_run transfer it to its own
BPU buffers, and copies back. The dispatch is still zero-copy on the Python
side: inputs are read through the `as_array` view over the tensor's storage.
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
from pathlib import Path

import numpy as np

from .eager import _BINARY, _UNARY, reference

log = logging.getLogger("torch_fl.bpu")

# Writable image size the VPU builders need (include/s600vpu.h).
S600_VPU_IMAGE_LEN = 0x28000

_F32 = np.dtype(np.float32)
_F16 = np.dtype(np.float16)


class S600OpsError(RuntimeError):
    """Raised when libs600ops reports a failure."""


# ---------------------------------------------------------------------------
# C ABI (include/s600ops.h, include/s600vpu.h)
# ---------------------------------------------------------------------------

# Struct layouts mirror the C headers exactly. The sizes are asserted at
# import time below, so a layout drift fails loudly rather than corrupting a
# struct through ctypes.
class _BufDesc(ctypes.Structure):
    _fields_ = [
        ("idx", ctypes.c_uint32),
        ("size", ctypes.c_uint64),
        ("usage", ctypes.c_int),
    ]


class _PatchDesc(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint8),
        ("off", ctypes.c_uint32),
        ("buf", ctypes.c_int32),
        ("delta", ctypes.c_uint64),
    ]


class _KernelStruct(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("blob", ctypes.POINTER(ctypes.c_uint8)),
        ("blob_len", ctypes.c_size_t),
        ("image", ctypes.POINTER(ctypes.c_uint8)),
        ("image_len", ctypes.c_size_t),
        ("bufs", ctypes.POINTER(_BufDesc)),
        ("nbufs", ctypes.c_size_t),
        ("patches", ctypes.POINTER(_PatchDesc)),
        ("npatches", ctypes.c_size_t),
    ]


assert ctypes.sizeof(_BufDesc) == 24
assert ctypes.sizeof(_PatchDesc) == 24
assert ctypes.sizeof(_KernelStruct) == 72


def find_library(path: str | Path | None = None) -> Path:
    """Locate `libs600ops.so`.

    Resolution order: an explicit `path`, then `S600OPS_LIB` (a .so file or a
    directory holding one), then `S600OPS_ROOT` (the s600-ops checkout, whose
    `make` writes the library at the root), then the current directory. An
    explicitly named library that does not exist is an error; only the root
    and cwd searches are best-effort.
    """
    explicit = path if path is not None else os.environ.get("S600OPS_LIB", "").strip()
    if explicit:
        candidate = Path(explicit).expanduser()
        if candidate.is_dir():
            candidate = candidate / "libs600ops.so"
        if not candidate.is_file():
            raise FileNotFoundError(
                f"s600ops: libs600ops.so not found at {candidate} "
                "(from S600OPS_LIB or the explicit path)"
            )
        return candidate.resolve()

    candidates: list[Path] = []
    root = os.environ.get("S600OPS_ROOT", "").strip()
    if root:
        base = Path(root).expanduser()
        candidates += [
            base / "libs600ops.so",
            base / "build" / "libs600ops.so",
            base / "lib" / "libs600ops.so",
        ]
    candidates.append(Path.cwd() / "libs600ops.so")
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "s600ops: libs600ops.so not found; set S600OPS_LIB to the built "
        "library or S600OPS_ROOT to the s600-ops checkout (searched: "
        + ", ".join(str(c) for c in candidates)
        + ")"
    )


class S600OpsRuntime:
    """Thin ctypes wrapper around one `s600_ctx`.

    The context caches the open BPU core and the last prepared task, so one
    instance lives for the whole process. `run` is synchronous and the C
    context is not reentrant; callers serialise through `lock`.
    """

    def __init__(self, lib_path: str | Path | None = None):
        self.path = find_library(lib_path)
        self._lib = ctypes.CDLL(str(self.path))
        self._bind()
        self._ctx = self._lib.s600_open()
        if not self._ctx:
            raise S600OpsError(f"s600_open failed (library {self.path})")
        self.lock = threading.RLock()
        # Every kernel ever built on this context is kept alive here. The C
        # session cache keys on the blob/image/table *pointers*, so a kernel
        # that was freed and whose image buffer address was reused would look
        # like a cache hit and silently run the previous kernel's image. The
        # dispatcher's own cache is enough in production; this also covers
        # short-lived dispatchers sharing one runtime (tests, re-registration).
        self._keepalive: list = []

    def _bind(self) -> None:
        lib = self._lib
        lib.s600_open.argtypes = []
        lib.s600_open.restype = ctypes.c_void_p
        lib.s600_close.argtypes = [ctypes.c_void_p]
        lib.s600_close.restype = None
        lib.s600_reset.argtypes = [ctypes.c_void_p]
        lib.s600_reset.restype = None
        lib.s600_run.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_KernelStruct),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.s600_run.restype = ctypes.c_int
        lib.s600_run_ext.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_KernelStruct),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.s600_run_ext.restype = ctypes.c_int
        str4 = ctypes.POINTER(ctypes.c_char_p)
        lib.s600_vpu_kernel_make_n.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            str4,
            str4,
            ctypes.POINTER(_KernelStruct),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.s600_vpu_kernel_make_n.restype = ctypes.c_int
        lib.s600_vpu_bucket_n.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.s600_vpu_bucket_n.restype = ctypes.c_int
        lib.s600_vpu_buffer_size.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.s600_vpu_buffer_size.restype = ctypes.c_size_t
        lib.s600_vpu_leaky_relu_make_n_slope.argtypes = [
            ctypes.c_float,
            ctypes.c_int,
            ctypes.POINTER(_KernelStruct),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.s600_vpu_leaky_relu_make_n_slope.restype = ctypes.c_int

    def close(self) -> None:
        ctx, self._ctx = self._ctx, None
        if ctx:
            self._lib.s600_close(ctx)

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass

    def bucket_n(self, kind: str, n: int) -> int:
        """Selected bucket's element count in `kind`'s own unit, or -1."""
        return int(self._lib.s600_vpu_bucket_n(kind.encode(), int(n)))

    def buffer_size(self, kind: str, n: int) -> int:
        """Per-buffer byte size of the selected bucket, or 0."""
        return int(self._lib.s600_vpu_buffer_size(kind.encode(), int(n)))

    def make_kernel(
        self, kind: str, op: str, unys: str | None, n: int, slope: float | None = None
    ):
        """Build a VPU kernel: kind, slot op(s), and bucket element count `n`.

        `kind` is either a legacy slot family ("binary", "unary560", ...) or an
        elementwise op name ("log", "sigmoid", ...). The elementwise builders
        ignore the slot names; leaky_relu has a separate entry point because
        its negative slope is written into the image at build time.
        """
        img = (ctypes.c_uint8 * S600_VPU_IMAGE_LEN)()
        struct = _KernelStruct()
        ops = None
        unys_arr = None
        if kind == "leaky_relu":
            rc = self._lib.s600_vpu_leaky_relu_make_n_slope(
                ctypes.c_float(0.01 if slope is None else float(slope)),
                int(n),
                ctypes.byref(struct),
                img,
            )
        else:
            ops = (ctypes.c_char_p * 4)(*[op.encode()] * 4)
            unys_arr = (
                (ctypes.c_char_p * 4)(*[unys.encode()] * 4)
                if unys is not None
                else None
            )
            rc = self._lib.s600_vpu_kernel_make_n(
                kind.encode(),
                int(n),
                ops,
                unys_arr,
                ctypes.byref(struct),
                img,
            )
        if rc != 0:
            raise S600OpsError(
                f"s600_vpu kernel build failed ({kind!r}, {op!r}, n={n}, "
                f"slope={slope}): rc={rc}"
            )
        return struct, img, ops, unys_arr

    def run(self, kernel, inputs: list[np.ndarray], output: np.ndarray) -> float:
        """Run `kernel` once; copy `inputs` in and the full output out."""
        struct, _img, _ops, _unys = kernel
        ctx = self._ctx
        if not ctx:
            raise S600OpsError("context is closed")
        in_ptrs = (ctypes.c_void_p * len(inputs))(
            *[ctypes.c_void_p(int(a.ctypes.data)) for a in inputs]
        )
        t_us = ctypes.c_double(0.0)
        rc = self._lib.s600_run(
            ctx,
            ctypes.byref(struct),
            in_ptrs,
            len(inputs),
            ctypes.c_void_p(int(output.ctypes.data)),
            int(output.nbytes),
            ctypes.byref(t_us),
        )
        if rc != 0:
            raise S600OpsError(f"s600_run failed: rc={rc}")
        return float(t_us.value)


# ---------------------------------------------------------------------------
# op tables
# ---------------------------------------------------------------------------

# op -> (kind, slot op, second slot op for the 736 mixed family). Legacy
# families still use their VPU slot names; the 21 elementwise program ops use
# the op name as the kind (s600_vpu_kernel_make_n forwards unknown kinds to
# s600_vpu_op_make_n).
_F32_UNARY = {
    # legacy slot families (kept from the first integration)
    "relu": ("unary528", "relu", None),
    "neg": ("unary528", "neg", None),
    "exp": ("unary560", "exp", None),
    "sin": ("unary560", "sin", None),
    "cos": ("unary560", "cos", None),
    "sqrt": ("unary560", "sqrt", None),
    "reciprocal": ("unary560", "rec", None),
    # elementwise program ops (f32, buckets 8..1024)
    "log": ("log", "log", None),
    "sigmoid": ("sigmoid", "sigmoid", None),
    "rsqrt": ("rsqrt", "rsqrt", None),
    "abs": ("abs", "abs", None),
    "tanh": ("tanh", "tanh", None),
    "swish": ("swish", "swish", None),
    "leaky_relu": ("leaky_relu", "leaky_relu", None),
    "elu": ("elu", "elu", None),
    "gelu": ("gelu", "gelu", None),
    "softplus": ("softplus", "softplus", None),
    "erf": ("erf", "erf", None),
    "sinh": ("sinh", "sinh", None),
    "cosh": ("cosh", "cosh", None),
    "sign": ("sign", "sign", None),
    "ceil": ("ceil", "ceil", None),
    "floor": ("floor", "floor", None),
    "round": ("round", "round", None),
    "tan": ("tan", "tan", None),
}
_F32_BINARY = {
    "add": ("binary", "add", None),
    "sub": ("binary", "sub", None),
    "mul": ("binary", "mul", None),
    "max": ("binary", "max", None),
    "min": ("binary", "min", None),
    "div": ("736", "mul", "rec"),
    "pow": ("pow", "pow", None),
    # floor-mod (torch.remainder semantics); torch.fmod is intentionally not
    # mapped here -- it is a different function and stays on the reference.
    "mod": ("mod", "mod", None),
}

# Unary ops that carry a scalar parameter. The eager launcher appends it after
# the tensor operand. leaky_relu's slope is a runtime image parameter; the
# others are fixed in the s600-ops kernels and decline non-default values.
_PARAM_UNARY = ("leaky_relu", "elu", "gelu", "softplus")

# The 560 f16 unary family is accurate to a few 1e-3, not to one f16 ulp, so
# sin/cos/exp miss the 1e-3 contract against a CPU f16 reference (measured:
# sin/cos wrong by ~3.5e-3 absolute, exp by up to 2 ulp near 42). They stay on
# the reference by default; sqrt and reciprocal round to the f16 result and
# pass. FLAGOS_S600OPS_F16_APPROX=1 trades the contract for those three ops.
# The 21 new elementwise families are f32-only, so every other f16 op falls
# back to the reference as well.
_F16_UNARY_STRICT = {
    "sqrt": ("f16.unary560", "sqrt", None),
    "reciprocal": ("f16.unary560", "rec", None),
}
_F16_UNARY_APPROX = {
    "exp": ("f16.unary560", "exp", None),
    "sin": ("f16.unary560", "sin", None),
    "cos": ("f16.unary560", "cos", None),
}
_F16_BINARY = {
    "add": ("f16.binary", "add", None),
    "sub": ("f16.binary", "sub", None),
    "mul": ("f16.binary", "mul", None),
    "max": ("f16.binary", "max", None),
    "min": ("f16.binary", "min", None),
}


class _Plan:
    """How one op/dtype/width request maps onto a kernel."""

    __slots__ = ("kind", "op", "unys", "derived")

    def __init__(self, kind: str, op: str, unys: str | None, derived: str | None):
        self.kind = kind
        self.op = op
        self.unys = unys
        # "relu"/"neg" for f16, which has no unary528 family: relu is max(x, 0)
        # and neg is sub(0, x) through the bit-exact f16 binary family.
        self.derived = derived


def _plan_for(op: str, nargs: int, dtype: np.dtype, approximate_f16: bool) -> _Plan | None:
    """Pick a kernel family for `op` at `dtype`, or None if unsupported.

    `nargs` is the number of tensor operands (not including a trailing
    parameter for the `_PARAM_UNARY` ops).
    """
    if dtype == _F32:
        table = _F32_BINARY if nargs == 2 else _F32_UNARY
        entry = table.get(op)
        if entry is None:
            return None
        return _Plan(entry[0], entry[1], entry[2], None)
    if dtype == _F16:
        if op in _PARAM_UNARY:
            return None
        if nargs == 2:
            entry = _F16_BINARY.get(op)
            if entry is None:
                return None
            return _Plan(entry[0], entry[1], entry[2], None)
        if op == "relu":
            return _Plan("f16.binary", "max", None, "relu")
        if op == "neg":
            return _Plan("f16.binary", "sub", None, "neg")
        entry = _F16_UNARY_STRICT.get(op)
        if entry is None and approximate_f16:
            entry = _F16_UNARY_APPROX.get(op)
        if entry is None:
            return None
        return _Plan(entry[0], entry[1], entry[2], None)
    return None


# Every op any s600ops family (or the derived f16 relu/neg) can serve. Used to
# tell "this backend has no kernel for the op" (miss_op) apart from "it has one
# for another dtype" (miss_dtype) and "only for other parameters" (miss_param).
_S600_OPS = frozenset(
    set(_F32_UNARY)
    | set(_F32_BINARY)
    | set(_F16_UNARY_STRICT)
    | set(_F16_UNARY_APPROX)
    | set(_F16_BINARY)
)


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for dim in shape:
        n *= int(dim)
    return n


# ---------------------------------------------------------------------------
# dispatcher
# ---------------------------------------------------------------------------


class S600OpsDispatcher:
    """Routes aten calls to s600-ops VPU kernels, falling back to NumPy.

    Implements the same surface as `eager.EagerDispatcher` so `register_eager`
    can install it, but keeps its own counter set: `miss_dtype` is separate
    from `miss_shape` because the f16 families deliberately do not cover every
    op.
    """

    backend = "s600ops"
    # Its output is a host numpy array, not a UCP mapping owned by a runtime;
    # `register_eager` therefore lets torch allocate the device tensor.
    adopts_output = False

    def __init__(
        self,
        lib_path: str | Path | None = None,
        enabled: bool = True,
        runtime=None,
    ):
        self.enabled = enabled
        if runtime is not None:
            self.runtime = runtime
        else:
            self.runtime = S600OpsRuntime(lib_path) if enabled else None
        self.approximate_f16 = os.environ.get("FLAGOS_S600OPS_F16_APPROX") == "1"
        self.stats = {
            "hit": 0,
            "miss_shape": 0,
            "miss_op": 0,
            "miss_dtype": 0,
            "miss_param": 0,
            "disabled": 0,
        }
        self._lock = threading.Lock()
        self._kernels: dict[tuple, tuple] = {}

    def _tally(self, key: str) -> None:
        with self._lock:
            self.stats[key] += 1

    def supported(self, target: str) -> str | None:
        return _UNARY.get(target) or _BINARY.get(target)

    def _kernel(self, plan: _Plan, bucket: int, slope: float | None = None):
        key = (plan.kind, plan.op, plan.unys, bucket, slope)
        kernel = self._kernels.get(key)
        if kernel is None:
            # Build at the bucket width so two requests that round to the same
            # bucket share one kernel (and one cached task on the BPU).
            if slope is None:
                kernel = self.runtime.make_kernel(
                    plan.kind, plan.op, plan.unys, bucket
                )
            else:
                kernel = self.runtime.make_kernel(
                    plan.kind, plan.op, plan.unys, bucket, slope=slope
                )
            keepalive = getattr(self.runtime, "_keepalive", None)
            if keepalive is not None:
                keepalive.append(kernel)
            self._kernels[key] = kernel
        return kernel

    @staticmethod
    def _pack(array, shape: tuple[int, ...], dtype: np.dtype, nbytes: int):
        """A bucket-sized contiguous buffer holding `array` zero-padded."""
        buf = np.zeros(nbytes, dtype=np.uint8)
        view = buf.view(dtype)
        if isinstance(array, np.ndarray):
            flat = np.ascontiguousarray(array, dtype=dtype).reshape(-1)
            view[: flat.size] = flat
        else:
            # A Python scalar (`t * 2.0`): fill the request's lanes, leave the
            # padding zero. The padding lanes are cropped off either way.
            view[: _numel(shape)] = array
        return buf

    @staticmethod
    def _operand_shape(arrays: list) -> tuple[int, ...] | None:
        for a in arrays:
            if isinstance(a, np.ndarray):
                return tuple(int(d) for d in a.shape)
        return None

    def dispatch(self, target: str, arrays: list) -> np.ndarray:
        op = self.supported(target)
        if not self.enabled or self.runtime is None:
            self._tally("disabled")
            return reference(op, arrays)
        if op is None:
            self._tally("miss_op")
            return reference(None, arrays)

        shape = self._operand_shape(arrays)
        if shape is None:
            # Nothing to take a shape or dtype from; the reference handles it.
            self._tally("miss_op")
            return reference(op, arrays)

        first = next(a for a in arrays if isinstance(a, np.ndarray))
        if op not in _S600_OPS:
            self._tally("miss_op")
            return reference(op, arrays)

        # Separate tensor operands from the trailing scalar parameter the
        # eager launcher appends for leaky_relu/elu/gelu/softplus.
        operands = arrays
        slope = None
        unsupported_param = False
        if op in _PARAM_UNARY:
            operands = arrays[:1]
            if op == "leaky_relu":
                slope = (
                    float(arrays[1])
                    if len(arrays) > 1 and arrays[1] is not None
                    else 0.01
                )
            elif op == "elu":
                alpha = (
                    float(arrays[1])
                    if len(arrays) > 1 and arrays[1] is not None
                    else 1.0
                )
                unsupported_param = alpha != 1.0
            elif op == "gelu":
                approximate = arrays[1] if len(arrays) > 1 else "none"
                unsupported_param = approximate not in (None, "none")
            elif op == "softplus":
                params = (
                    arrays[1]
                    if len(arrays) > 1 and arrays[1] is not None
                    else (1.0, 20.0)
                )
                beta, threshold = float(params[0]), float(params[1])
                unsupported_param = beta != 1.0 or threshold != 20.0

        plan = _plan_for(op, len(operands), first.dtype, self.approximate_f16)
        if plan is None:
            self._tally("miss_dtype")
            return reference(op, arrays)
        if unsupported_param:
            # The s600-ops kernel hard-codes this op's parameter; the reference
            # implements the requested variant.
            self._tally("miss_param")
            return reference(op, arrays)

        n = _numel(shape)
        if n == 0:
            # No bucket is smaller than 8; an empty result is trivially right.
            self._tally("miss_shape")
            return reference(op, arrays)

        runtime = self.runtime
        bucket = runtime.bucket_n(plan.kind, n)
        if bucket <= 0:
            self._tally("miss_shape")
            return reference(op, arrays)
        nbytes = runtime.buffer_size(plan.kind, n)
        if nbytes <= 0:
            self._tally("miss_shape")
            return reference(op, arrays)

        dtype = first.dtype
        try:
            with runtime.lock:
                kernel = self._kernel(plan, bucket, slope)
                if plan.derived == "relu":
                    ops = [
                        self._pack(operands[0], shape, dtype, nbytes),
                        self._pack(0, shape, dtype, nbytes),
                    ]
                elif plan.derived == "neg":
                    ops = [
                        self._pack(0, shape, dtype, nbytes),
                        self._pack(operands[0], shape, dtype, nbytes),
                    ]
                else:
                    ops = [self._pack(a, shape, dtype, nbytes) for a in operands]
                out_buf = np.zeros(nbytes, dtype=np.uint8)
                runtime.run(kernel, ops, out_buf)
            out = out_buf.view(dtype)[:n].reshape(shape).copy()
        except Exception as exc:  # noqa: BLE001 - a bad kernel must not kill the graph
            log.warning("bpu s600ops %s failed, falling back: %s", op, exc)
            self._tally("miss_op")
            return reference(op, arrays)

        self._tally("hit")
        return out

    def summary(self) -> str:
        total = sum(self.stats.values())
        if not total:
            return "bpu s600ops: no calls"
        hit = self.stats["hit"]
        return (
            f"bpu s600ops: {hit}/{total} on device "
            f"(miss_shape={self.stats['miss_shape']} "
            f"miss_op={self.stats['miss_op']} "
            f"miss_dtype={self.stats['miss_dtype']} "
            f"miss_param={self.stats['miss_param']} "
            f"disabled={self.stats['disabled']})"
        )


# Expose the reference implementation for tests and for callers that want to
# compare a device result with the fallback.
__all__ = [
    "S600OpsDispatcher",
    "S600OpsError",
    "S600OpsRuntime",
    "find_library",
    "_plan_for",
]
