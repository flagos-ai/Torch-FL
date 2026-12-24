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

"""Eager operator dispatch over a prebuilt per-operator .hbm library.

The BPU has no per-operator entry point of its own: `hbDNNInferV2` takes a
compiled artifact. This module supplies the missing layer by treating a
directory of single-operator artifacts as an operator library -- built once on
a host with hbdk4 (`scripts/vendor/build_bpu_oplib.py`), loaded here with the
board's native runtime and nothing compiled on the device.

Shapes are bucketed. The alternative, a truly dynamic artifact, does not work
on HBRT 4.7.5: the loader declares a dynamic axis with stride 0, while the
task validator requires at least 64 and separately rejects any buffer that is
not exactly the stride extent, so no caller can satisfy both. See
`docs/vendors/bpu/dynamic-shape-probe.md`. A request that misses every bucket
falls back to the reference implementation instead of failing.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

try:  # torch is absent on the reference-only path
    import torch
except ImportError:  # pragma: no cover - the board always has torch
    torch = None

from ._hostmem import as_array, wrap_in_place  # noqa: E402

log = logging.getLogger("torch_fl.bpu")

# The one-input ops, by short name. Every entry has an artifact family in the
# operator library and a reference implementation below.
_UNARY_OPS = (
    "relu",
    "neg",
    "abs",
    "exp",
    "tanh",
    "sigmoid",
    "sqrt",
    "rsqrt",
    "log",
    "ceil",
    "floor",
    "round",
    "sign",
    "sin",
    "cos",
    "tan",
    "sinh",
    "cosh",
    "asin",
    "acos",
    "atan",
    "asinh",
    "acosh",
    "atanh",
    "erf",
    "reciprocal",
    "mish",
    "swish",
    "gelu",
    "softplus",
    "elu",
    "leaky_relu",
)

# The broadcast-free two-input ops. Broadcasting is not part of the library:
# a graph is compiled at one shape, so both operands must already match it.
_BINARY_OPS = ("add", "sub", "mul", "max", "min", "div", "pow", "mod")

# aten target -> operator name. Targets are spelled the way a dispatcher sees
# them; `Library.impl` takes the same names minus the "aten." prefix. Both the
# bare name and the ".default" overload appear because callers reach for
# either, and a few ops have their own target names (torch spells negation
# "negative", and the two-input forms of pow/remainder carry an overload).
_UNARY = {f"aten.{n}": n for n in _UNARY_OPS}
_UNARY.update({f"aten.{n}.default": n for n in _UNARY_OPS})
_UNARY.update(
    {
        "aten.negative": "neg",
        "aten.negative.default": "neg",
        "aten.erf.default": "erf",
        # torch spells SiLU's op `silu`; the operator table calls it swish.
        "aten.silu": "swish",
        "aten.silu.default": "swish",
        "aten.leaky_relu": "leaky_relu",
        "aten.leaky_relu.default": "leaky_relu",
    }
)
# The inplace spellings. nn.ReLU(inplace=True) reaches aten::relu_, a
# distinct op from aten::relu, and a model's activations are usually
# written that way.
_UNARY.update(
    {
        f"aten.{name}_": op
        for name, op in (
            ("relu", "relu"),
            ("sigmoid", "sigmoid"),
            ("tanh", "tanh"),
            ("neg", "neg"),
            ("abs", "abs"),
        )
    }
)

# Ops whose inplace spelling is worth claiming alongside the functional one.
_INPLACE_OPS = ("relu", "sigmoid", "tanh", "neg", "abs")

_BINARY = {
    "aten.add.Tensor": "add",
    "aten.sub.Tensor": "sub",
    "aten.mul.Tensor": "mul",
    "aten.div.Tensor": "div",
    "aten.maximum": "max",
    "aten.maximum.default": "max",
    "aten.minimum": "min",
    "aten.minimum.default": "min",
    "aten.pow.Tensor_Tensor": "pow",
    "aten.pow.Tensor_Scalar": "pow",
    "aten.remainder.Tensor": "mod",
    # torch.remainder is floor-mod (sign of the divisor), which is what the
    # s600ops `mod` kernel computes; fmod truncates towards zero and needs a
    # separate reference entry so the two never share a kernel.
    "aten.fmod.Tensor": "fmod",
}

# The inplace spellings of the binary ops, mapped to the functional target.
# `x.add_(y)` and `x.mul_(2.0)` are a distinct aten name from `aten.add`; the
# dispatcher computes the functional result and `_write_back` stores it into
# the first operand.
_BINARY_INPLACE = {
    "aten.add_.Tensor": "aten.add.Tensor",
    "aten.sub_.Tensor": "aten.sub.Tensor",
    "aten.mul_.Tensor": "aten.mul.Tensor",
    "aten.div_.Tensor": "aten.div.Tensor",
}


# The reference path, used whenever no bucket matches. It is deliberately the
# plain NumPy implementation: correct for any shape and dtype, and what the
# artifacts above were verified against.
def _erf(x):
    # np has no erf; math.erf vectorized is accurate and only runs on a miss.
    return np.vectorize(math.erf, otypes=[x.dtype])(x)


def _np_gelu(a, approximate=None):
    # math.sqrt is a Python float, so the f32/f16 dtype of `a` is preserved
    # (a numpy float64 scalar would promote the result to float64).
    if approximate in (None, "none"):
        result = 0.5 * a * (1.0 + _erf(a / math.sqrt(2.0)))
    else:
        # torch's tanh approximation for F.gelu(..., approximate="tanh").
        inner = math.sqrt(2.0 / math.pi) * (a + 0.044715 * a * a * a)
        result = 0.5 * a * (1.0 + np.tanh(inner))
    return np.asarray(result, dtype=a.dtype)


def _np_softplus(a, params=None):
    """softplus with optional (beta, threshold), torch's defaults when None."""
    beta, threshold = (1.0, 20.0) if params is None else params
    x = beta * a
    # The threshold branch avoids exp overflow for large x, matching torch.
    result = np.where(
        x > threshold, a, np.log1p(np.exp(np.minimum(x, threshold))) / beta
    )
    return np.asarray(result, dtype=a.dtype)


def _np_elu(a, alpha=None):
    alpha = 1.0 if alpha is None else alpha
    return np.asarray(np.where(a > 0, a, alpha * np.expm1(a)), dtype=a.dtype)


def _np_leaky_relu(a, slope=None):
    slope = 0.01 if slope is None else slope
    return np.asarray(np.where(a > 0, a, slope * a), dtype=a.dtype)


_REFERENCE = {
    "relu": lambda a, b: np.maximum(a, 0),
    "neg": lambda a, b: -a,
    "abs": lambda a, b: np.abs(a),
    "exp": lambda a, b: np.exp(a),
    "tanh": lambda a, b: np.tanh(a),
    "sigmoid": lambda a, b: 1.0 / (1.0 + np.exp(-a)),
    "sqrt": lambda a, b: np.sqrt(a),
    "rsqrt": lambda a, b: 1.0 / np.sqrt(a),
    "log": lambda a, b: np.log(a),
    "ceil": lambda a, b: np.ceil(a),
    "floor": lambda a, b: np.floor(a),
    "round": lambda a, b: np.round(a),
    "sign": lambda a, b: np.sign(a),
    "sin": lambda a, b: np.sin(a),
    "cos": lambda a, b: np.cos(a),
    "tan": lambda a, b: np.tan(a),
    "sinh": lambda a, b: np.sinh(a),
    "cosh": lambda a, b: np.cosh(a),
    "asin": lambda a, b: np.arcsin(a),
    "acos": lambda a, b: np.arccos(a),
    "atan": lambda a, b: np.arctan(a),
    "asinh": lambda a, b: np.arcsinh(a),
    "acosh": lambda a, b: np.arccosh(a),
    "atanh": lambda a, b: np.arctanh(a),
    "erf": lambda a, b: _erf(a),
    "reciprocal": lambda a, b: 1.0 / a,
    "mish": lambda a, b: a * np.tanh(np.log1p(np.exp(a))),
    "swish": lambda a, b: a / (1.0 + np.exp(-a)),
    "gelu": lambda a, b: _np_gelu(a, b),
    "softplus": _np_softplus,
    "elu": _np_elu,
    "leaky_relu": _np_leaky_relu,
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "max": lambda a, b: np.maximum(a, b),
    "min": lambda a, b: np.minimum(a, b),
    "div": lambda a, b: a / b,
    "pow": lambda a, b: np.power(a, b),
    # remainder/floor-mod: result takes the sign of the divisor. np.mod
    # matches torch.remainder; torch.fmod is the truncating variant below.
    "mod": lambda a, b: np.mod(a, b),
    "fmod": lambda a, b: np.fmod(a, b),
}


class KernelLibrary:
    """The artifacts in one oplib directory, indexed for lookup by shape."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"{manifest_path} not found")
        manifest = json.loads(manifest_path.read_text())

        self.march = manifest.get("march")
        self.dtype = manifest.get("dtype", "f32")
        self.numpy_dtype = np.dtype(manifest.get("numpy_dtype", "float32"))
        self._by_op: dict[tuple[str, int], dict[int, dict]] = {}
        for k in manifest.get("kernels", []):
            dims = tuple(int(d) for d in k["shape"])
            if len(dims) != 2 or dims[0] != 1:
                # Only the [1, N] family is generated today; anything else in
                # the manifest is ignored rather than guessed at.
                continue
            key = (k["op"], k["nargs"])
            self._by_op.setdefault(key, {})[dims[1]] = k
        self._models: OrderedDict[str, object] = OrderedDict()
        self._lock = threading.Lock()
        self._max_cached = 32
        self._direct_cache: dict[str, object] = {}
        self._pool = None
        self.hits_cpp = 0
        # The C++ oplib is the fastest route once it is reachable: it keeps the
        # buffers and descriptors open per artifact and skips the Python layer
        # below it. None when the extension does not export the C ABI.
        self._cpp = None
        if os.environ.get("FLAGOS_BPU_CPP_OPLIB", "1") != "0":
            from .submit import cpp_oplib

            self._cpp = cpp_oplib()
        # Cache maintenance is opt-in: the host-mapped allocation this board
        # hands out is visible to the device without the two hbUCPMemFlush
        # calls, and skipping them was measured at 0.408 -> 0.293 ms on a
        # 262144-lane relu and 0.181 -> 0.073 ms on a 32768-lane one, with
        # bit-identical results. A platform whose cache behaviour differs can
        # set FLAGOS_BPU_FLUSH=1.
        # Off by default: the flush is what makes a device-written output
        # visible, and without it a graph whose output lands in a CPU node
        # returns the previous request's values (measured on neg_1x4096).
        # FLAGOS_BPU_NOFLUSH=1 skips it, which was correct for the conv and
        # relu artifacts tested but is not safe in general.
        self._flush = os.environ.get("FLAGOS_BPU_NOFLUSH") != "1"
        self.hits_direct = 0

    @property
    def ops(self) -> list[str]:
        return sorted({op for op, _ in self._by_op})

    def buckets(self, op: str, nargs: int) -> list[int]:
        return sorted(self._by_op.get((op, nargs), {}))

    def lookup(self, op: str, nargs: int, shape: tuple[int, ...]) -> dict | None:
        """Smallest bucket that can hold `shape`, or None.

        Buckets are inclusive-upward: a request is padded into the next bucket
        at or above its width and the result is truncated back. Padding is safe
        because every op in the library is elementwise, so the extra lanes
        cannot affect the ones before them -- verified on the board for all 15
        ops, with the padded tail coming back as the op's own result for zeros.

        Exact matching was the earlier rule and it was needlessly strict: the
        BPU's cost is flat in width (0.141 ms at 64 lanes, 0.152 ms at 512), so
        a lightly over-wide bucket costs one graph's latency, while exact
        matching sent every off-bucket shape to the host.
        """
        # Rank does not matter to an elementwise op -- only the element count
        # does -- so [1, 3, 32, 32] is served by the artifact built for 3072
        # lanes. Requiring a 2-D [1, N] shape sent every tensor in a real model
        # to the host, since a conv net carries 4-D activations throughout.
        width = 1
        for dim in shape:
            width *= int(dim)
        buckets = self._by_op.get((op, nargs), {})
        for size in sorted(buckets):
            if size >= width:
                return buckets[size]
        return None

    @staticmethod
    def bucket_width(entry: dict) -> int:
        return int(entry["shape"][1])

    def _direct(self, entry: dict):
        """A cached-buffer executor for this artifact, or None if unavailable.

        `HB_HBMRuntime.run()` allocates and frees both device buffers on every
        call. On the board that malloc/free pair costs 0.025 ms against a
        whole-op budget of ~0.14 ms, and the C-level equivalent with the
        buffers held open runs the same work in 0.045 ms. This keeps them open.
        """
        nargs = int(entry.get("nargs", 1))
        key = str(self.root / entry["file"])
        with self._lock:
            cached = self._direct_cache.get(key)
        if cached is not None:
            return cached

        try:
            from .submit import FlatKernel

            # The artifact's filename carries the dtype, the model name inside
            # it does not: relu_1x3072_f32.hbm declares a model called
            # "relu_1x3072". hbDNNGetModelHandle looks the name up, so passing
            # the filename stem fails and every call silently takes the slow
            # hbm_runtime path (a malloc/free pair per call, 0.97 ms against
            # 0.15 ms with the buffers held open).
            kernel = FlatKernel(
                str(self.root / entry["file"]),
                str(entry["name"]).removesuffix(f"_{self.dtype}"),
                self.bucket_width(entry),
                self.numpy_dtype,
                flush=self._flush,
                nargs=nargs,
            )
        except Exception as exc:  # noqa: BLE001 - fall back to hbm_runtime
            log.debug(
                "bpu oplib direct path unavailable for %s: %s", entry["name"], exc
            )
            return None

        with self._lock:
            self._direct_cache[key] = kernel
        return kernel

    def _runtime(self, entry: dict):
        path = str(self.root / entry["file"])
        with self._lock:
            rt = self._models.get(path)
            if rt is None:
                from hbm_runtime import HB_HBMRuntime

                rt = HB_HBMRuntime(path)
                self._models[path] = rt
                if len(self._models) > self._max_cached:
                    self._models.popitem(last=False)
            else:
                self._models.move_to_end(path)
        return rt

    def run(self, entry: dict, arrays: list[np.ndarray]) -> np.ndarray:
        """Execute `entry`, padding each array up to the bucket and cropping back.

        Returns an array shaped like the request, not like the bucket.
        """
        width = self.bucket_width(entry)

        # DirectKernel is deliberately not used: measured on the board it costs
        # 2.81 ms per call against hbm_runtime.run()'s 0.149 ms for the same
        # 3072-lane relu. Keeping the buffers open across calls was supposed to
        # avoid a malloc/free pair per call, but the hand-rolled submit path
        # pays more elsewhere -- the Python-side argument marshalling and
        # per-call tensor struct construction dominate. The class is kept in
        # submit.py for the C++ side to mirror, but the Python dispatch goes
        # through the runtime.

        # The C++ path is tried before anything below it: it needs neither the
        # cached runtime nor the feed dict, and the lookup that builds them
        # measured 0.008 ms against a whole call of 0.13 ms.
        cpp = self._cpp
        op_name = entry.get("op")
        if cpp is not None and op_name:
            result = np.empty(int(np.prod(arrays[0].shape)), self.numpy_dtype)
            try:
                if cpp.run(op_name, arrays, result):
                    self.hits_cpp += 1
                    return result.reshape(arrays[0].shape)
            except Exception as exc:  # noqa: BLE001 - fall through to the next path
                log.debug("bpu oplib C ABI failed for %s: %s", entry["name"], exc)

        rt = self._runtime(entry)
        model = rt.model_names[0]
        names = rt.input_names[model]

        direct = self._direct(entry)
        if direct is not None:
            try:
                result = direct.run(arrays[0] if len(arrays) == 1 else list(arrays))
                self.hits_direct += 1
                return result[: int(np.prod(arrays[0].shape))]
            except Exception as exc:  # noqa: BLE001 - fall back to the runtime
                log.debug("bpu oplib direct path failed for %s: %s", entry["name"], exc)

        feed = {model: {}}
        for name, a in zip(names, arrays):
            flat = np.ascontiguousarray(a, dtype=self.numpy_dtype).reshape(-1)
            if flat.size == width:
                feed[model][name] = flat.reshape(1, width)
            elif flat.size < width:
                # Zero padding. Every library op is elementwise, so the lanes
                # past the request cannot influence the ones inside it.
                padded = np.zeros(width, self.numpy_dtype)
                padded[: flat.size] = flat
                feed[model][name] = padded.reshape(1, width)
            else:
                raise ValueError(
                    f"{entry['name']}: request of {flat.size} does not fit "
                    f"bucket {width}; lookup() should have ruled this out"
                )

        if self._pool is not None:
            out = self._pool.run((str(self.root / entry["file"]),), feed)[model]
        else:
            out = rt.run(feed)[model]
        result = out[rt.output_names[model][0]].reshape(-1)
        return result[: int(np.prod(arrays[0].shape))]


def reference(op: str | None, arrays: list) -> np.ndarray:
    """Run the plain-NumPy reference for `op` over `arrays`.

    A scalar operand is left as a Python number: numpy broadcasts it, which
    is both correct and cheaper than materialising it at the tensor's shape
    for a request the device would have refused anyway.
    """
    if op is None or op not in _REFERENCE:
        raise NotImplementedError(f"no reference for {op}")
    fn = _REFERENCE[op]
    return fn(*arrays) if len(arrays) == 2 else fn(arrays[0], None)


class EagerDispatcher:
    """Routes aten calls to the operator library, falling back to NumPy.

    The counter is the point of the class as much as the dispatch is: an eager
    path that silently degrades to the reference implementation is
    indistinguishable from one that works, so every call is tallied as a hit or
    a miss.
    """

    backend = "oplib"
    # The oplib runtime hands back a view over its own UCP allocation, which
    # `wrap_in_place` can adopt without a copy. Dispatchers whose output is a
    # plain host array override this.
    adopts_output = True

    def __init__(self, root: str | Path | None, enabled: bool = True):
        self.enabled = enabled and root is not None
        self.library = KernelLibrary(root) if self.enabled else None
        if self.library is not None and os.environ.get("FLAGOS_BPU_CORES"):
            self._enable_core_pool(os.environ["FLAGOS_BPU_CORES"])
        self.params = None
        if self.enabled:
            # Imported lazily: the s600ops backend must not even load the
            # hbdk4-facing module tree.
            from .param_ops import ParamKernelCache

            self.params = ParamKernelCache()
        self.stats = {
            "hit": 0,
            "hit_param": 0,
            "miss_shape": 0,
            "miss_op": 0,
            "disabled": 0,
        }
        self._lock = threading.Lock()

    def _tally(self, key: str) -> None:
        with self._lock:
            self.stats[key] += 1

    def _enable_core_pool(self, spec: str) -> None:
        """Spread dispatches over several BPU cores.

        `spec` is `cores` or `cores:lanes`, e.g. `0,1` or `0,1:2`. A serial
        caller leaves the second core idle -- `run()` waits inline, so the
        driver only ever sees one submission at a time -- while pinned
        runtimes driven from separate lanes overlap (measured 4.3x at three
        threads on this board). Opt-in because it costs one extra runtime per
        lane, and the artifacts are large.
        """
        from .submit import CorePool

        core_part, _, lane_part = spec.partition(":")
        cores = [int(c) for c in core_part.split(",") if c.strip()]
        if not cores:
            raise ValueError(f"FLAGOS_BPU_CORES={spec!r} names no cores")
        lanes = int(lane_part) if lane_part else 1
        self.library._pool = CorePool(cores=cores, lanes_per_core=lanes)

    def run_module(self, module, tensor):
        """Run one parameterised module on the BPU, or None if it cannot.

        conv, batch norm and pooling carry weights, so each module instance
        gets its own artifact; ParamKernelCache builds it on first use and
        keeps it. None means hbdk4 is unreachable or the graph did not compile,
        and the caller falls back to its own CPU path.
        """
        if not self.enabled or self.params is None or torch is None:
            return None
        if tensor.dtype is not torch.float32:
            return None
        weight = getattr(module, "weight", None)
        if weight is not None and weight.dtype is not torch.float32:
            return None
        kernel = self.params.get(module, tuple(tensor.shape))
        if kernel is None:
            return None
        # Submit from C++ when the artifact is already compiled and the input
        # is a device tensor: that is the path an eager forward repeats, and it
        # skips the interpreter, the numpy view and the runtime's Python
        # wrapper. Falls through to the numpy path below when it cannot, which
        # keeps one implementation of the transfer rather than two.
        direct = kernel.run_tensor(tensor)
        if direct is not None:
            self._tally("hit_param")
            return direct
        try:
            # Read the input where it already lives. The BPU's device memory is
            # host-mapped, so this is a pointer wrap rather than a transfer --
            # 0.012 ms against the 0.586 ms tensor.cpu().numpy() costs for the
            # same 3.2 MB.
            out = kernel.run(as_array(tensor))
        except Exception as exc:  # noqa: BLE001 - a bad artifact must not fail the op
            log.warning(
                "bpu eager: %s failed on the device: %s", type(module).__name__, exc
            )
            return None
        self._tally("hit_param")
        # The kernel returns a fresh host array; hand it to the device once.
        # The next op reads that tensor in place, so there is no second hop.
        # The runtime hands back a view over its own UCP allocation, so
        # adopt that memory instead of copying it onto the device.
        # tensor.to() costs 0.83 ms per 3.2 MB activation; wrapping is
        # 0.004 ms. Falls back to the copy if the pointer is not UCP.
        try:
            return wrap_in_place(out)
        except (TypeError, RuntimeError) as exc:
            log.debug("bpu eager: could not adopt output (%s); copying", exc)
            return torch.from_numpy(np.ascontiguousarray(out)).to(tensor.device)

    def supported(self, target: str) -> str | None:
        return _UNARY.get(target) or _BINARY.get(target)

    def dispatch(self, target: str, arrays: list[np.ndarray]) -> np.ndarray:
        """Run `target` on the BPU when a bucket exists, else on the reference."""
        op = self.supported(target)
        if not self.enabled or self.library is None:
            self._tally("disabled")
            return self._fallback(op, arrays)
        if op is None:
            self._tally("miss_op")
            return self._fallback(None, arrays)

        shape = tuple(arrays[0].shape)
        nargs = len(arrays)
        entry = self.library.lookup(op, nargs, shape)
        if entry is None:
            self._tally("miss_shape")
            return self._fallback(op, arrays)

        try:
            # A Python scalar (`t * 2.0`) reaches the aten.Tensor overload as a
            # number in the operand list. The artifact is a flat, same-width
            # family with no broadcast, so the scalar has to be materialised
            # at the operand's shape -- once the bucket lookup has succeeded,
            # so a shape miss does not allocate a tensor-sized array.
            dense = []
            for a in arrays:
                if isinstance(a, np.ndarray):
                    dense.append(
                        np.ascontiguousarray(a, dtype=self.library.numpy_dtype)
                    )
                else:
                    dense.append(
                        np.full(
                            tuple(int(d) for d in arrays[0].shape),
                            a,
                            dtype=self.library.numpy_dtype,
                        )
                    )
            out = self.library.run(entry, dense)
        except Exception as exc:  # noqa: BLE001 - a broken artifact must not crash the graph
            log.warning("bpu oplib %s failed, falling back: %s", entry["name"], exc)
            self._tally("miss_op")
            return self._fallback(op, arrays)
        self._tally("hit")
        # run() returns the request's flat extent; restore the caller's shape.
        return out.astype(arrays[0].dtype, copy=False).reshape(arrays[0].shape)

    @staticmethod
    def _fallback(op: str | None, arrays: list[np.ndarray]) -> np.ndarray:
        return reference(op, arrays)

    def summary(self) -> str:
        total = sum(self.stats.values())
        if not total:
            return "bpu eager: no calls"
        hit = self.stats["hit"]
        return (
            f"bpu eager: {hit}/{total} on device "
            f"(miss_shape={self.stats['miss_shape']} "
            f"miss_op={self.stats['miss_op']} "
            f"disabled={self.stats['disabled']})"
        )


# The dispatcher `register_eager()` installs, so callers can read its counters.
_ACTIVE: EagerDispatcher | None = None


def oplib_root() -> str | None:
    """Directory named by FLAGOS_BPU_OPLIB, or None.

    Unset means eager stays off: the operator library is an opt-in artifact a
    deployment has to ship, and a missing directory must not turn into a
    confusing import-time failure.
    """
    root = os.environ.get("FLAGOS_BPU_OPLIB", "").strip()
    return root or None


def active() -> EagerDispatcher | None:
    """The dispatcher installed into PrivateUse1, if any."""
    return _ACTIVE


def eager_backend() -> str | None:
    """Which eager backend is requested, or None for the CPU fallback.

    `FLAGOS_BPU_BACKEND` names one explicitly (`oplib` or `s600ops`). When it
    is unset, `FLAGOS_BPU_OPLIB` still means the original oplib backend, so a
    board that sets only that variable keeps its previous behaviour.
    """
    kind = os.environ.get("FLAGOS_BPU_BACKEND", "").strip().lower()
    if kind:
        return kind
    if oplib_root() is not None:
        return "oplib"
    return None


def register_eager(
    root: str | Path | None = None, backend: str | None = None
) -> EagerDispatcher | None:
    """Route the library's aten ops on PrivateUse1 through an eager backend.

    Called by `torch_fl` on a BPU build when `FLAGOS_BPU_BACKEND` names one
    (`s600ops`, or `oplib` for the hbdk4 artifact library) or, for backwards
    compatibility, when `FLAGOS_BPU_OPLIB` is set. Without either every op
    keeps reaching `cpu_fallback`, which is the previous behaviour, so a board
    that ships no operator library is unaffected.

    `s600ops` substitutes `S600OpsDispatcher` and skips the parameterised
    impls: those compile artifacts with hbdk4, and this backend must not touch
    hbdk or the hbm runtime at all.

    The registration is deliberately narrow: only the ops this module knows how
    to serve *and* has a reference for are claimed. Claiming an op and then
    raising would turn a working CPU fallback into an error, and claiming one
    with no reference would do the same on the first shape miss.
    """
    global _ACTIVE

    kind = (backend or "").strip().lower()
    if not kind:
        kind = os.environ.get("FLAGOS_BPU_BACKEND", "").strip().lower()
    if kind and kind not in ("oplib", "s600ops"):
        raise ValueError(
            f"unknown FLAGOS_BPU_BACKEND={kind!r}; expected 'oplib' or 's600ops'"
        )
    if not kind and (root is not None or oplib_root() is not None):
        kind = "oplib"
    if not kind:
        return None
    if _ACTIVE is not None:
        installed = getattr(_ACTIVE, "backend", "oplib")
        if installed != kind:
            log.warning(
                "bpu eager: %s backend already installed; ignoring request for %s",
                installed,
                kind,
            )
        return _ACTIVE

    import torch

    if kind == "s600ops":
        from .s600ops import S600OpsDispatcher

        dispatcher = S600OpsDispatcher(root)
    else:
        resolved = root if root is not None else oplib_root()
        if resolved is None:
            return None
        dispatcher = EagerDispatcher(resolved)
    library = torch.library.Library("aten", "IMPL")

    def _write_back(tensor, out):
        """Store `out` into `tensor`'s own memory without a device round trip.

        Device memory is host-mapped, so a contiguous operand is updated
        through the same numpy view the functional path reads. A strided one
        falls back to `copy_`, which knows how to scatter.
        """
        out_arr = np.ascontiguousarray(out)
        if tensor.is_contiguous():
            try:
                view = as_array(tensor)
            except (TypeError, ValueError):
                view = None
            if view is not None and view.shape == out_arr.shape:
                view[...] = out_arr
                return tensor
        return tensor.copy_(torch.from_numpy(out_arr))

    def _param(args, kwargs, index, name, default):
        """One scalar keyword/positional argument, unwrapped to a float."""
        value = args[index] if len(args) > index else kwargs.get(name, default)
        if value is None:
            value = default
        item = getattr(value, "item", None)
        if callable(item):
            try:
                value = item()
            except Exception:  # noqa: BLE001 - unusual scalar carrier
                pass
        return float(value)

    def _make(target: str, nargs: int, inplace: bool = False):
        def _impl(*args, **kwargs):
            # Read the operands where they already live. `detach().cpu().numpy()`
            # and `.to(device)` on the way back cost two device copies per op,
            # and an eager forward issues dozens of ops per layer: profiling a
            # single conv block counted 45 aten::_to_copy calls, 3.7 ms of the
            # 23 ms it took. The device memory is host-mapped, so a pointer wrap
            # replaces both directions. A python scalar (`t * 2.0` arrives as
            # the second operand of aten.mul.Tensor) is passed through as a
            # number; each dispatcher materialises it only if it can run the op.
            tensors = [a for a in args[:nargs] if isinstance(a, torch.Tensor)]
            device = tensors[0].device if tensors else torch.device("cpu")
            arrays = []
            for a in args[:nargs]:
                if not isinstance(a, torch.Tensor):
                    arrays.append(a)
                    continue
                try:
                    arrays.append(as_array(a))
                except (TypeError, ValueError):
                    arrays.append(a.detach().cpu().numpy())
            alpha = kwargs.get("alpha", 1)
            if alpha != 1 and target in ("aten.add.Tensor", "aten.sub.Tensor"):
                # aten::add/sub carry a scaling factor for the second operand.
                arrays[1] = arrays[1] * alpha
            # These unary ops take parameters the kernel families cannot all
            # express: leaky_relu's slope is runtime-settable, while s600ops'
            # elu is fixed at alpha=1, gelu at approximate="none" and softplus
            # at beta=1/threshold=20. Pass the parameter as a second element
            # so the dispatcher can either apply it (leaky_relu, softplus and
            # elu in the reference) or decline a variant it cannot compute.
            if target == "aten.leaky_relu":
                arrays.append(_param(args, kwargs, 1, "negative_slope", 0.01))
            elif target == "aten.elu":
                arrays.append(_param(args, kwargs, 1, "alpha", 1.0))
            elif target == "aten.gelu":
                arrays.append(kwargs.get("approximate", "none"))
            elif target == "aten.softplus":
                arrays.append(
                    (
                        _param(args, kwargs, 1, "beta", 1.0),
                        _param(args, kwargs, 2, "threshold", 20.0),
                    )
                )
            out = dispatcher.dispatch(target, arrays)
            if inplace:
                # aten::relu_ and friends must leave the result in the operand
                # the caller handed over: the dispatcher returns a new array,
                # so without this the result is computed and then dropped and
                # self keeps its old values (every ResNet ReLU is inplace).
                return _write_back(tensors[0], out)
            if getattr(dispatcher, "adopts_output", True) and device.type == "flagos":
                try:
                    # Already a flagos tensor: `.to(device)` on it would copy.
                    return wrap_in_place(out)
                except (TypeError, RuntimeError):
                    pass
            return torch.from_numpy(np.ascontiguousarray(out)).to(device)

        return _impl

    # Library.impl rejects the explicit ".default" overload name ("default is
    # not a legal overload name for aten operators"), so the registrations use
    # the bare names the dispatcher actually keys on. The ".default" entries in
    # the tables are for dispatch(), which does see that spelling.
    def _claim(
        schema_name: str, nargs: int, target: str, inplace: bool = False
    ) -> None:
        """Register one aten name, skipping it if something already claimed it.

        nn.ReLU(inplace=True) calls the trailing-underscore variant, a distinct
        aten op from aten::relu; without it every inplace activation in a model
        bypasses this path and is not even counted as a miss. Some inplace
        spellings are already registered elsewhere in this build, and a
        duplicate raises, so each claim is attempted independently.
        """
        try:
            library.impl(
                schema_name, _make(target, nargs, inplace), "PrivateUse1"
            )
        except RuntimeError as exc:
            log.debug("bpu eager: leaving aten::%s alone (%s)", schema_name, exc)

    for target in _UNARY:
        if target.endswith(".default"):
            continue
        name = target[len("aten.") :]
        _claim(name, 1, target)
        op = _UNARY[target]
        if op in _INPLACE_OPS:
            _claim(f"{op}_", 1, target, inplace=True)
    for target in _BINARY:
        if not target.endswith(".default"):
            _claim(target[len("aten.") :], 2, target)
    for schema_name, target in _BINARY_INPLACE.items():
        _claim(schema_name[len("aten.") :], 2, target, inplace=True)

    # Keep the Library alive: it unregisters on garbage collection.
    dispatcher._torch_library = library  # noqa: SLF001
    _ACTIVE = dispatcher

    if kind == "oplib":
        # conv, batch norm and pooling carry weights, so they cannot be bucketed
        # the way the elementwise table is: the artifact bakes the parameters in.
        # param_impls rebuilds a module per call and compiles it on first use.
        # Installed after _ACTIVE is set so a nested dispatch sees a live one.
        from .param_impls import build_impls

        build_impls(library, dispatcher)
    log.info(
        "bpu eager: %d ops from the %s backend (%s)",
        len(_UNARY) + len(_BINARY) + len(_BINARY_INPLACE),
        kind,
        getattr(dispatcher, "runtime", None).path
        if kind == "s600ops"
        else dispatcher.library.root,
    )
    return dispatcher
