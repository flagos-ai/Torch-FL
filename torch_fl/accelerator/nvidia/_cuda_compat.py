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

"""
Generic NVIDIA CUDA compatibility layer for torch.cuda under the flagos backend.

Under the external-libtorch scheme the pip torch is CPU-only
(``torch.__version__`` ends with ``+cpu``): its ``torch.cuda`` Python bindings
were compiled WITHOUT CUDA, so ``torch.cuda.is_available()`` is ``False`` and
``torch.cuda._lazy_init()`` raises "Torch not compiled with CUDA enabled". That
cannot be fixed by ``LD_PRELOAD``-ing ``libtorch_cuda.so`` -- the Python layer
was frozen at compile time.

Triton, however, does NOT use torch's CUDA Python layer to compile/launch
kernels: it uses its own C extension plus the system ``libcuda.so`` (the NVIDIA
driver). So FlagGems' Triton kernels can run correctly as long as we make
torch.cuda's *probe* functions report a real device. This module monkey-patches
those probes, sourcing real values from the CUDA Driver API (``libcuda.so``,
always present alongside an NVIDIA driver) via ctypes -- no CUDA runtime, no
torch CUDA build required.

Reporting a real device is necessary but not sufficient: FlagGems also compares
the *name* of the device on its inputs against the name its own nvidia backend
declares (``"cuda"``), while torch_fl registers the accelerator as ``flagos``.
The ops that make that comparison fell back to ATen instead of running their
kernel -- see ``patch_flaggems_device_name``, which realigns the two.

Enabled by default from ``torch_fl.__init__`` when a generic NVIDIA GPU is
detected (not MetaX, not Ascend). Disable with ``FLAGOS_DISABLE_CUDA_SHIM=1``.

Modeled on ``torch_fl/accelerator/metax/_metax_compat.py``.
"""

import ctypes
import functools
import os
import sys
import warnings
from dataclasses import dataclass
from typing import Union

import torch


_patched = False
_cuda = None  # cached libcuda.so handle
_cudart = None  # cached libcudart.so handle (for synchronize)
_props_cache = {}

# device_index -> torch.Generator(device="cuda"), one per device. See
# _get_cuda_generator / _CudaDefaultGenerators below.
_cuda_generators = {}

_UINT64_MASK = (1 << 64) - 1


def _boxing_built():
    """True when this wheel carries the CUDA boxing kernel set.

    ``FLAGOS_BUILD_BOXING=ON`` is what makes ``torch.Generator(device="cuda")``
    constructible: ATen's CUDA generator lives in the vendor
    ``libtorch_cuda.so``. The default FlagGems-primary wheel links the CPU-only
    pip torch instead (no ``libtorch_cuda.so``), so asking ATen for a CUDA
    generator raises "Cannot get CUDA generator without ATen_cuda library" and
    the RNG source has to be built in Python -- see ``_CudaPhiloxGenerator``.
    """
    try:
        from torch_fl import _env
    except Exception:
        return False
    return "boxing" in _env.build_kernels()


def _as_int64_bits(value):
    """Reinterpret a uint64 value as the signed one with the same bit pattern.

    ``torch.initial_seed()`` routinely exceeds ``int64`` max (it is the full
    unsigned 64-bit range), and ``torch.tensor(..., dtype=torch.int64)`` raises
    "Overflow when unpacking long long" on those values.
    """
    value &= _UINT64_MASK
    return value - (1 << 64) if value >= (1 << 63) else value


class _CudaPhiloxGenerator:
    """CUDA generator stand-in for wheels built without the boxing kernels.

    FlagGems' ``philox_backend_seed_offset`` only ever calls ``get_state()``,
    ``set_state()`` and (via ``torch.cuda.manual_seed*``) ``manual_seed()`` on a
    default generator, and it only ever interprets the 16-byte state blob as two
    int64 words ``(seed, offset)``. A Python object that speaks exactly that
    protocol is therefore a complete substitute for ``torch.Generator`` on the
    RNG path, and it is the only option when ATen has no CUDA library to build a
    real generator from. Same shape as ``_GcuPhiloxGenerator``.
    """

    def __init__(self, seed):
        from torch_fl import _C

        self._check_graph_rng = getattr(_C, "_check_cuda_graph_rng", None)
        self._seed = int(seed) & _UINT64_MASK
        self._offset = 0

    def get_state(self):
        if self._check_graph_rng is not None:
            self._check_graph_rng()
        # 16 bytes of seed+offset, the layout a CUDA generator exposes.
        return torch.tensor(
            [_as_int64_bits(self._seed), _as_int64_bits(self._offset)],
            dtype=torch.int64,
            device="cpu",
        ).view(torch.uint8)

    def set_state(self, state):
        values = state.reshape(-1)
        if values.dtype != torch.int64:
            values = values.view(torch.int64)
        if values.numel() != 2:
            raise ValueError("CUDA philox state must contain seed and offset")
        # The state carries the unsigned bit pattern in a signed container.
        self._seed, self._offset = (
            int(values[0].item()) & _UINT64_MASK,
            int(values[1].item()) & _UINT64_MASK,
        )

    def manual_seed(self, seed):
        self._seed = int(seed) & _UINT64_MASK
        self._offset = 0
        return self

    def initial_seed(self):
        return self._seed


def _get_cuda_generator(idx):
    """Lazily build one CUDA generator per device (the flaggems RNG source).

    flag_gems' ``philox_backend_seed_offset`` (nvidia ``device_name="cuda"``)
    reads ``torch.cuda.default_generators[device]`` and unpacks its 16-byte
    state as 2x int64 ``(seed, offset)`` -- the CUDA generator's philox layout.
    We install these as ``torch.cuda.default_generators`` so gems' generator-less
    RNG ops find a real, seedable generator instead of the empty tuple the
    CPU-torch wheel ships (which used to force the philox monkeypatch).

    Lazy because at import time the external ``libtorch_cuda.so`` is not yet
    wired into ATen -- ``torch.Generator(device="cuda")`` raises "Cannot get
    CUDA generator without ATen_cuda library". By the time any RNG op runs, cuda
    is live and construction succeeds. Seeded from ``torch.initial_seed()`` so a
    ``torch.manual_seed(...)`` issued before first use is honoured.

    On a boxing wheel the real ATen generator is used (it is the object the CUDA
    kernels and the C++ bridge share). On the default FlagGems-primary wheel
    there is no ATen CUDA library to build one from, so the Python
    ``_CudaPhiloxGenerator`` above stands in for it.
    """
    gen = _cuda_generators.get(idx)
    if gen is None:
        if _boxing_built():
            gen = torch.Generator(device="cuda")
            gen.manual_seed(torch.initial_seed())
        else:
            gen = _CudaPhiloxGenerator(torch.initial_seed())
        _cuda_generators[idx] = gen
    return gen


class _CudaDefaultGenerators:
    """list-like stand-in for ``torch.cuda.default_generators``.

    Indexing yields a real (lazily created) per-device CUDA generator; ``len``
    reports the device count so flag_gems' ``len(default_generators) == 0``
    guard is False and it uses the generator instead of erroring.

    Upstream declares ``default_generators`` as a *tuple*, so callers are
    entitled to iterate it, slice it or wrap it in ``list()``. Bounds-checking
    ``__getitem__`` is what makes that safe: with no ``__iter__``, Python falls
    back to the legacy protocol of calling ``__getitem__(0, 1, 2, ...)`` until
    IndexError, so an unchecked index turned ``for g in default_generators``
    into an infinite loop that allocated a fresh CUDA generator per step.
    """

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __getitem__(self, idx):
        n = len(self)
        if isinstance(idx, slice):
            return tuple(self[i] for i in range(*idx.indices(n)))
        idx = int(idx)
        if idx < 0:  # negative indices wrap, as on the tuple this replaces
            idx += n
        if not 0 <= idx < n:
            raise IndexError(f"device index {idx} out of range for {n} device(s)")
        return _get_cuda_generator(idx)

    def __len__(self):
        try:
            n = torch.cuda.device_count()
        except Exception:
            n = 0
        return max(n, 1)


# ---- CUDA Driver API (libcuda.so) constants ----
# CUdevice_attribute enum values (cuda.h). Confirmed against A100 (sm_80).
_ATTR_CC_MAJOR = 75
_ATTR_CC_MINOR = 76
_ATTR_MP_COUNT = 16
_ATTR_L2_CACHE_SIZE = 38
_ATTR_MAX_THREADS_PER_MP = 39
_ATTR_WARP_SIZE = 10
_ATTR_MAX_THREADS_PER_BLOCK = 1
_ATTR_MAX_REGS_PER_MP = 82
_ATTR_MAX_SHARED_MEM_PER_MP = 81


@dataclass
class _CudaDeviceProperties:
    """Minimal stand-in for torch.cuda._CudaDeviceProperties.

    Exposes the fields FlagGems reads: ``name``, ``major``, ``minor``,
    ``multi_processor_count``, ``L2_cache_size``, ``total_memory``,
    ``warp_size``, ``max_threads_per_multi_processor`` -- and
    ``max_threads_per_block``, which Inductor reads.

    The last one is not a FlagGems field. ``torch._inductor.utils.get_max_numwarps``
    takes it off whatever ``torch.cuda.get_device_properties()`` returns, so on a
    wheel whose ``torch.cuda`` is this shim the coordinate-descent tuner used by
    ``mode="max-autotune"`` dies with ``AttributeError`` instead of compiling. A
    CUDA-enabled torch answers it from ``cudaDeviceProp``; here it comes from the
    same Driver API attribute, which reports 1024 on every device this shim
    describes -- including the A100 CI lane.
    """

    name: str = ""
    major: int = 8
    minor: int = 0
    total_memory: int = 0
    multi_processor_count: int = 108
    L2_cache_size: int = 40 * 1024 * 1024
    warp_size: int = 32
    max_threads_per_multi_processor: int = 2048
    # CUDA's documented ceiling for one block of threads. Every device this shim
    # describes reports 1024, so the default and the queried value agree.
    max_threads_per_block: int = 1024
    regs_per_multiprocessor: int | None = None
    shared_memory_per_multiprocessor: int | None = None
    is_integrated: bool = False
    is_multi_gpu_board: bool = False
    gcnArchName: str = ""

    def __repr__(self):
        return (
            f"_CudaDeviceProperties(name='{self.name}', "
            f"major={self.major}, minor={self.minor}, "
            f"total_memory={self.total_memory // (1024 * 1024)}MB, "
            f"multi_processor_count={self.multi_processor_count})"
        )


def _load_libcuda():
    """Load the NVIDIA driver library (libcuda.so) via ctypes, cached."""
    global _cuda
    if _cuda is not None:
        return _cuda
    for name in ("libcuda.so", "libcuda.so.1"):
        try:
            _cuda = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if _cuda is not None:
        # cuInit(0) is idempotent and required before other Driver API calls.
        try:
            _cuda.cuInit(0)
        except Exception:
            _cuda = None
    return _cuda


def is_nvidia_cuda_available() -> bool:
    """True if a generic NVIDIA GPU is reachable via the driver API."""
    cuda = _load_libcuda()
    if cuda is None:
        return False
    count = ctypes.c_int(0)
    try:
        if cuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return False
    except Exception:
        return False
    return count.value > 0


def cuda_shim_active() -> bool:
    """True once ``patch_torch_cuda_for_flagos`` has wired torch.cuda to the driver.

    Callers that need to know whether a real CUDA runtime backs this build cannot
    test ``torch._C._cuda_getCurrentStream`` for it: that symbol exists only when
    torch itself was compiled with CUDA, and the CPU torch wheel this shim exists
    for does not have it. The shim's own state is the accurate signal.
    """
    return _patched


def cuda_graph_supported() -> bool:
    """True when torch can capture and replay CUDA graphs on this build.

    ``torch.cuda.graphs`` binds ``_CUDAGraph`` as a dummy base class when the
    wheel has no CUDA graph binding, and the dummy raises ``RuntimeError: Tried to
    instantiate dummy base class CUDAGraph`` on construction. A CPU torch wheel
    driving an external libtorch_cuda.so is that case: the CUDA runtime underneath
    is real, but no C++ graph object is reachable from Python.

    ``hasattr`` cannot be the test. torch injects the placeholders into
    ``torch._C.__dict__`` as soon as ``torch.cuda.streams`` is imported -- ``cuda``
    is not part of any real API surface -- so the attribute exists on the CPU wheel
    too. What separates them is where the class came from: ``_dummy_type`` builds
    its placeholders with a bare ``type()`` call inside ``torch._utils``, while a
    real binding is a built-in type whose ``__module__`` is ``torch._C``.
    """
    try:
        # Importing the module is what defines torch._C._CUDAGraph.
        import torch.cuda.graphs  # noqa: F401
    except Exception:
        return False
    graph_cls = getattr(torch._C, "_CUDAGraph", None)
    return graph_cls is not None and graph_cls.__module__ == "torch._C"


def _device_index(device: Union[torch.device, int, str, None]) -> int:
    if device is None:
        return 0
    if isinstance(device, torch.cuda.device):
        return device.idx
    if isinstance(device, torch.device):
        return device.index if device.index is not None else 0
    if isinstance(device, str):
        return int(device.split(":")[-1]) if ":" in device else 0
    return int(device)


def _resolve_rng_device_index(device, current_device_fn, device_count_fn) -> int:
    """Resolve and bounds-check a flagos RNG device argument."""
    if device is None:
        idx = current_device_fn()
    elif isinstance(device, int) and not isinstance(device, bool):
        if device < 0:
            raise RuntimeError(f"Device index must not be negative, got {device}")
        idx = device
    elif isinstance(device, torch.device):
        if device.type not in ("flagos", "privateuseone", "cuda"):
            raise ValueError(f"Expected a 'flagos' device, but got {device}")
        idx = current_device_fn() if device.index is None else device.index
    elif isinstance(device, str):
        dev = torch.device(device)
        if dev.type not in ("flagos", "privateuseone", "cuda"):
            raise ValueError(f"Expected a 'flagos' device, but got {dev}")
        idx = current_device_fn() if dev.index is None else dev.index
    else:
        dev = torch.device("flagos", device)
        idx = current_device_fn() if dev.index is None else dev.index

    count = int(device_count_fn())
    if count <= 0:
        raise RuntimeError(
            "Cannot get default flagos generator when no flagos devices are available."
        )
    if idx < 0 or idx >= count:
        raise RuntimeError(f"Invalid device index {idx} for {count} flagos device(s).")
    return idx


def _query_device_properties(device_index: int) -> _CudaDeviceProperties:
    """Query device properties from the CUDA Driver API."""
    props = _CudaDeviceProperties()
    cuda = _load_libcuda()
    if cuda is None:
        return props

    dev = ctypes.c_int(0)
    if cuda.cuDeviceGet(ctypes.byref(dev), device_index) != 0:
        return props

    # Name
    name_buf = ctypes.create_string_buffer(256)
    if cuda.cuDeviceGetName(name_buf, 256, dev) == 0:
        props.name = name_buf.value.decode("utf-8", errors="replace")

    val = ctypes.c_int(0)

    def attr(attr_id, default):
        if cuda.cuDeviceGetAttribute(ctypes.byref(val), attr_id, dev) == 0:
            return val.value
        return default

    props.major = attr(_ATTR_CC_MAJOR, props.major)
    props.minor = attr(_ATTR_CC_MINOR, props.minor)
    props.multi_processor_count = attr(_ATTR_MP_COUNT, props.multi_processor_count)
    props.L2_cache_size = attr(_ATTR_L2_CACHE_SIZE, props.L2_cache_size)
    props.warp_size = attr(_ATTR_WARP_SIZE, props.warp_size)
    props.max_threads_per_multi_processor = attr(
        _ATTR_MAX_THREADS_PER_MP, props.max_threads_per_multi_processor
    )
    props.max_threads_per_block = attr(
        _ATTR_MAX_THREADS_PER_BLOCK, props.max_threads_per_block
    )
    props.regs_per_multiprocessor = attr(_ATTR_MAX_REGS_PER_MP, None)
    props.shared_memory_per_multiprocessor = attr(_ATTR_MAX_SHARED_MEM_PER_MP, None)
    props.gcnArchName = props.name

    total = ctypes.c_size_t(0)
    try:
        if cuda.cuDeviceTotalMem_v2(ctypes.byref(total), dev) == 0:
            props.total_memory = total.value
    except Exception:
        pass

    return props


def _get_props(device=None) -> _CudaDeviceProperties:
    idx = _device_index(device)
    if idx not in _props_cache:
        _props_cache[idx] = _query_device_properties(idx)
    return _props_cache[idx]


def _load_cudart():
    """Load the CUDA runtime from the loader or the toolkit, cached."""
    global _cudart
    if _cudart is not None:
        return _cudart
    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    for path in (
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so",
        f"{cuda_home}/lib64/libcudart.so",
        f"{cuda_home}/lib64/libcudart.so.13",
        f"{cuda_home}/lib64/libcudart.so.12",
        "libcudart.so.11.0",
        f"{cuda_home}/lib64/libcudart.so.11.0",
    ):
        try:
            _cudart = ctypes.CDLL(path)
        except OSError:
            continue
        break
    return _cudart


def cuda_runtime_version() -> str | None:
    """Return the CUDA Toolkit runtime version available to the NVIDIA shim."""
    runtime = _load_cudart()
    version = ctypes.c_int()
    if runtime is None or runtime.cudaRuntimeGetVersion(ctypes.byref(version)) != 0:
        return None
    return f"{version.value // 1000}.{version.value % 1000 // 10}"


def _real_stream(device_index=0):
    """Resolve the true current stream as a real ``torch.cuda.Stream``.

    ``torch.flagos.current_stream`` reads the stream tuple from the C++ runtime
    (``_cuda_getCurrentStream``), which the shim below never overwrote, so it
    denotes the same physical stream the boxing kernels submit to. Returns
    ``None`` on a runtime with no CUDA stream API to read from.
    """
    # A CPU wheel cannot construct a real CUDA stream. Reentering flagos here
    # would construct another _StreamShim and recurse until RecursionError.
    if not hasattr(torch._C, "_cuda_getCurrentStream"):
        return None
    flagos = getattr(torch, "flagos", None)
    if flagos is None:
        return None
    try:
        real = flagos.current_stream(device_index)
    except Exception:
        return None
    return real if isinstance(real, torch.cuda.Stream) else None


class _StreamShim:
    """Stream stand-in for the CPU torch wheel, where ``torch.cuda.Stream`` is a
    dummy base class that raises on construction.

    Triton's launcher reads ``.cuda_stream`` to pick the launch stream. Native
    NVIDIA builds read the runtime's stream registry; legacy boxing uses its
    null stream when a real CUDA stream object is unavailable.

    The event/ordering half of the stream API delegates to the real stream
    (``_real_stream``) rather than being stubbed out. ``torch.cuda.Stream``
    implements ``wait_stream`` as ``self.wait_event(stream.record_event())``, and
    ``torch.cuda.StreamContext`` compares ``current_stream().device`` on entry
    while restoring through ``current_stream().stream_id`` on exit -- so a shim
    missing any of those makes the whole ``with torch.cuda.stream(...)`` protocol
    unusable. FlagTree's Triton benchmarks every autotuned FlagGems kernel that
    way (``triton.testing.do_bench_cudagraph``), and it is what the shim's own
    ``_synchronize``-only, `.cuda_stream`-only surface broke on PPU.
    """

    def __init__(self, index=0, *, use_default=False):
        self.cuda_stream = 0
        self.device_index = index
        self._real = None
        core = getattr(sys.modules.get("torch_fl"), "_C", None)
        name = (
            "_get_nvidia_default_raw_stream"
            if use_default
            else "_get_nvidia_current_raw_stream"
        )
        native = getattr(core, name, None)
        if native is not None:
            self.cuda_stream = native(index)
            return
        # Snapshot the stream that is current *now*, rather than reading it on
        # every attribute access. A stream object has to keep denoting the same
        # stream for as long as it is held: torch.cuda.StreamContext saves
        # current_stream() on entry and restores it on exit, so a live view would
        # restore whatever became current in between -- i.e. never restore at all.
        self._real = _real_stream(index)
        if self._real is not None:
            self.cuda_stream = self._real.cuda_stream

    @property
    def device(self):
        """The device this stream belongs to, spelled as torch.cuda spells it.

        ``torch.cuda.StreamContext.__enter__`` compares ``current_stream().device``
        against the target stream's, so a shim without this attribute breaks every
        ``with torch.cuda.stream(...)`` block.
        """
        return torch.device("cuda", self.device_index)

    @property
    def stream_id(self):
        if self._real is not None:
            return self._real.stream_id
        # c10::cuda::CUDAStream encodes the legacy default stream as StreamId=0,
        # whereas libflagos returns cudaStreamLegacy (0x1) so nullptr remains
        # reserved for lookup failures. Passing StreamId=1 into
        # torch._C._cuda_setStream (e.g. via torch.cuda.StreamContext during
        # torch.distributed.checkpoint.save) corrupts c10::cuda current stream
        # and triggers `RuntimeError: invalid StreamId1` on the next NCCL/CUDA op.
        # Keep cudaStreamPerThread (0x2) distinct from the legacy default stream.
        if self.cuda_stream in (0, 1):
            return 0
        return self.cuda_stream

    @property
    def handle(self):
        """Raw stream handle, under the name the vendor stream classes use.

        ``torch_fl.flagos.Stream`` reads ``.handle`` off whatever it wraps, so
        accepting this shim as a delegate needs the alias to exist. It is the
        same value as ``cuda_stream``.
        """
        return self.cuda_stream

    @property
    def device_type(self):
        # DeviceType::CUDA; only meaningful when there is a real CUDA stream.
        return 1 if self._real is None else self._real.device_type

    def record_event(self, event=None):
        if self._real is None:
            raise RuntimeError(
                "cannot record an event on the cuda stream shim: "
                "torch.flagos is not initialized"
            )
        if event is None:
            # Not ``real.record_event(None)``: that allocates the ``Event`` bound
            # inside torch/cuda/streams.py, which is the dummy base class on the
            # CPU torch wheel. ``torch.cuda.Event`` is the working flagos wrapper.
            event = torch.cuda.Event()
        event.record(self._real)
        return event

    def wait_event(self, event):
        if self._real is None:
            return None
        return self._real.wait_event(event)

    def wait_stream(self, other):
        if self._real is None:
            return None
        return self._real.wait_stream(other)

    def query(self):
        return True if self._real is None else self._real.query()

    def synchronize(self):
        _synchronize()


def _synchronize(device=None):
    cudart = _load_cudart()
    if cudart is not None:
        try:
            cudart.cudaDeviceSynchronize()
            return
        except Exception:
            pass
    # Fall back to driver API context sync.
    cuda = _load_libcuda()
    if cuda is not None:
        try:
            cuda.cuCtxSynchronize()
        except Exception:
            pass


def _current_device():
    flagos = getattr(torch, "flagos", None)
    if flagos is not None:
        try:
            if not flagos.is_initialized() and not torch.compiler.is_dynamo_compiling():
                core = getattr(sys.modules.get("torch_fl"), "_C", None)
                probe = getattr(core, "_get_nvidia_current_device", None)
                if probe is not None:
                    return probe()
            return flagos.current_device()
        except Exception:
            pass
    return 0


def patch_torch_cuda_for_flagos():
    """Monkey-patch torch.cuda probes to report a real NVIDIA GPU.

    Must be called before importing flag_gems (which reads
    ``torch.cuda.get_device_name()`` at import).
    """
    global _patched
    if _patched:
        return True

    if not is_nvidia_cuda_available():
        warnings.warn(
            "torch_fl: no NVIDIA GPU reachable via libcuda.so; skipping torch.cuda shim"
        )
        return False

    _flagos = torch.flagos if hasattr(torch, "flagos") else None

    def _device_count():
        cuda = _load_libcuda()
        if cuda is None:
            return 0
        count = ctypes.c_int(0)
        if cuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return 0
        return count.value

    def _set_device(device):
        idx = _device_index(device)
        if _flagos is not None:
            try:
                _flagos.set_device(idx)
            except Exception:
                pass

    # --- probes ---
    torch.cuda.is_available = lambda: True
    torch.cuda.device_count = _device_count
    torch.cuda.current_device = _current_device
    torch.cuda.set_device = _set_device
    torch.cuda.get_device_properties = _get_props
    torch.cuda.get_device_name = lambda device=None: _get_props(device).name
    torch.cuda.get_device_capability = lambda device=None: (
        _get_props(device).major,
        _get_props(device).minor,
    )
    torch.cuda.synchronize = _synchronize

    # _lazy_init must be a no-op; the real one raises on CPU torch.
    torch.cuda._lazy_init = lambda: None
    if hasattr(torch.cuda, "_initialized"):
        torch.cuda._initialized = True
    if hasattr(torch.cuda, "_queued_calls"):
        torch.cuda._queued_calls.clear()

    # Device context: extract index for flagos/privateuseone; forward to driver.
    _orig_device_init = torch.cuda.device.__init__

    def _patched_device_init(self, device):
        if hasattr(device, "type") and hasattr(device, "index"):
            if device.type in ("privateuseone", "flagos"):
                device = device.index if device.index is not None else 0
        try:
            return _orig_device_init(self, device)
        except Exception:
            # CPU torch's device ctx may reject; store index for our exchange.
            self.idx = _device_index(device)
            self.prev_idx = -1

    torch.cuda.device.__init__ = _patched_device_init

    def _exchange_device(idx):
        if idx < 0:
            return -1
        prev = _current_device()
        _set_device(idx)
        return prev

    torch.cuda._exchange_device = _exchange_device
    torch.cuda._maybe_exchange_device = _exchange_device

    # Streams for triton raw-stream lookup.
    torch.cuda.current_stream = lambda device=None: _StreamShim(
        _current_device() if device is None else _device_index(device)
    )
    torch.cuda.default_stream = lambda device=None: _StreamShim(
        _current_device() if device is None else _device_index(device), use_default=True
    )

    # CPU wheels have no CUDA stream setter. These compatibility objects expose
    # handles for launchers; native stream selection uses torch.Stream on the
    # flagos device. Legacy autotuning contexts keep their no-op setter.
    if not hasattr(torch._C, "_cuda_setStream"):
        torch.cuda.set_stream = lambda stream: None

    from torch_fl import _C

    if (
        _flagos is not None
        and torch.version.cuda is None
        and hasattr(_C, "_is_current_cuda_stream_capturing")
        and hasattr(_flagos, "is_current_stream_capturing")
    ):
        torch.cuda.is_current_stream_capturing = _flagos.is_current_stream_capturing

    # torch.cuda.Event/Stream are dummy base classes in the CPU wheel and raise
    # on construction. flagos ships working ones over the same physical GPU
    # (its Event does real elapsed_time), so hand those out instead. inductor's
    # kernel benchmarking constructs torch.cuda.Event(enable_timing=True).
    if _flagos is not None:
        if getattr(_flagos, "Event", None) is not None:
            torch.cuda.Event = _flagos.Event
        if getattr(_flagos, "Stream", None) is not None:
            torch.cuda.Stream = _flagos.Stream

    # Memory stats. Every torch.cuda.memory_* query goes through
    # torch._C._cuda_memoryStats, which the CPU wheel does not build, so they all
    # raise AttributeError. flagos delegates its allocator to
    # c10::cuda::CUDACachingAllocator, so its own stats describe the very same
    # pool -- route the CUDA queries there. inductor's autotuner needs these to
    # size its benchmark scratch budget (copy_args_to_cpu_if_needed).
    if _flagos is not None:
        torch.cuda.memory_allocated = lambda device=None: _flagos.memory_allocated(
            _device_index(device)
        )
        torch.cuda.memory_reserved = lambda device=None: _flagos.memory_reserved(
            _device_index(device)
        )

        def _memory_stats(device=None):
            """flagos stats under the nested keys torch.cuda callers expect.

            flagos reports flat names (``peak_allocated_bytes``); torch.cuda's
            schema is ``allocated_bytes.all.peak``. Emit both so either style of
            lookup resolves.
            """
            stats = dict(_flagos.memory_stats(_device_index(device)))
            for flat, nested in (
                ("allocated_bytes", "allocated_bytes.all.current"),
                ("peak_allocated_bytes", "allocated_bytes.all.peak"),
                ("reserved_bytes", "reserved_bytes.all.current"),
                ("peak_reserved_bytes", "reserved_bytes.all.peak"),
            ):
                if flat in stats:
                    stats[nested] = stats[flat]
            return stats

        torch.cuda.memory_stats = _memory_stats
        torch.cuda.max_memory_allocated = lambda device=None: _memory_stats(device).get(
            "peak_allocated_bytes", 0
        )
        torch.cuda.max_memory_reserved = lambda device=None: _memory_stats(device).get(
            "peak_reserved_bytes", 0
        )

        # Emptying and resetting go through the same C++ module as the stats
        # above, for the same reason: the CPU wheel builds neither
        # torch._C._cuda_emptyCache nor torch._C._cuda_resetPeakMemoryStats, so
        # every diffusers call site (``empty_device_cache`` at the end of each
        # ``from_pretrained``) and every ``torch.cuda.reset_peak_memory_stats``
        # raised AttributeError. flagos has a single reset that clears both
        # peaks; torch.cuda splits it into reset_peak_memory_stats (both) and
        # reset_max_memory_allocated (allocation peak only), so the narrower name
        # is mapped to the same call rather than left undefined.
        torch.cuda.empty_cache = _flagos.empty_cache
        torch.cuda.reset_peak_memory_stats = lambda device=None: (
            _flagos.reset_peak_memory_stats(_device_index(device))
        )
        torch.cuda.reset_max_memory_allocated = torch.cuda.reset_peak_memory_stats

    # triton reads torch._C._cuda_getCurrentRawStream(idx) -> raw handle.
    core = getattr(_flagos, "_C", None) or getattr(
        sys.modules.get("torch_fl"), "_C", None
    )
    native_stream = getattr(core, "_get_native_current_raw_stream", None) or getattr(
        core, "_get_nvidia_current_raw_stream", None
    )

    def _current_raw_stream(idx=0):
        return native_stream(idx) if native_stream is not None else 0

    try:
        torch._C._cuda_getCurrentRawStream = _current_raw_stream
    except Exception:
        pass
    try:
        torch._C._cuda_synchronize = lambda: _synchronize()
    except Exception:
        pass

    def _is_current_stream_capturing() -> bool:
        if _flagos is not None:
            is_init = getattr(_flagos, "is_initialized", None)
            if callable(is_init) and not is_init():
                return False
        try:
            raw = _current_raw_stream(_current_device())
        except Exception:
            return False
        status = ctypes.c_int(0)
        cudart = _load_cudart()
        if cudart is not None:
            try:
                if (
                    cudart.cudaStreamIsCapturing(
                        ctypes.c_void_p(raw), ctypes.byref(status)
                    )
                    == 0
                ):
                    return status.value != 0
            except (AttributeError, OSError):
                pass
        cuda = _load_libcuda()
        if cuda is not None:
            try:
                if (
                    cuda.cuStreamIsCapturing(ctypes.c_void_p(raw), ctypes.byref(status))
                    == 0
                ):
                    return status.value != 0
            except (AttributeError, OSError):
                pass
        return False

    # Note: ``hasattr(torch._C, "_CudaStreamBase")`` is True on CPU torch wheels
    # too because ``torch.cuda.streams`` injects a ``torch._utils._dummy_type``
    # placeholder at import time. Import ``torch.cuda.graphs`` via importlib
    # first so its module-level placeholder bindings exist without shadowing the
    # module-scope ``torch`` binding inside this function.
    import importlib

    try:
        importlib.import_module("torch.cuda.graphs")
    except Exception:
        pass
    graphs_mod = getattr(torch.cuda, "graphs", None)
    c_capture = getattr(torch._C, "_cuda_isCurrentStreamCapturing", None)
    graphs_capture = (
        getattr(graphs_mod, "_cuda_isCurrentStreamCapturing", None)
        if graphs_mod is not None
        else None
    )
    if (
        not cuda_graph_supported()
        or c_capture is None
        or isinstance(c_capture, type)
        or getattr(c_capture, "__module__", None) == "torch._utils"
        or isinstance(graphs_capture, type)
        or getattr(graphs_capture, "__module__", None) == "torch._utils"
    ):
        torch.cuda.is_current_stream_capturing = _is_current_stream_capturing
        if graphs_mod is not None:
            graphs_mod.is_current_stream_capturing = _is_current_stream_capturing
            graphs_mod._cuda_isCurrentStreamCapturing = _is_current_stream_capturing
        try:
            torch._C._cuda_isCurrentStreamCapturing = _is_current_stream_capturing
        except Exception:
            pass
        if _flagos is not None and not hasattr(_flagos, "is_current_stream_capturing"):
            _flagos.is_current_stream_capturing = _is_current_stream_capturing

    # Seeding / RNG source:
    # - On non-boxing wheels, both native kernels and FlagGems RNG ops (via
    #   compat.flaggems.random.patch_philox) reserve per-op 64-bit seeds from
    #   the single C++ flagos generator. Keep flagos.get_rng_state/set_rng_state
    #   on that generator and route torch.cuda seeding and RNG state helpers to
    #   it as well.
    # - On boxing wheels, ATen's CUDA generator is live and shared with boxing
    #   kernels, so keep the CUDA generator path.
    native_manual_seed = (
        getattr(_flagos, "manual_seed", None) if _flagos is not None else None
    )
    native_manual_seed_all = (
        getattr(_flagos, "manual_seed_all", None) if _flagos is not None else None
    )
    native_get_rng_state = (
        getattr(_flagos, "get_rng_state", None) if _flagos is not None else None
    )
    native_set_rng_state = (
        getattr(_flagos, "set_rng_state", None) if _flagos is not None else None
    )
    use_flagos_generator = (
        _flagos is not None
        and not _boxing_built()
        and native_get_rng_state is not None
        and native_set_rng_state is not None
    )

    def _rng_device_count():
        if _flagos is not None and hasattr(_flagos, "device_count"):
            return _flagos.device_count()
        return _device_count()

    def _manual_seed(seed):
        seed = int(seed)
        count = _rng_device_count()
        if count <= 0:
            return
        idx = _current_device()
        if use_flagos_generator and native_manual_seed is not None:
            try:
                native_manual_seed(seed)
            except Exception:
                pass
        if 0 <= idx < count:
            try:
                _get_cuda_generator(idx).manual_seed(seed)
            except Exception:
                pass

    def _manual_seed_all(seed):
        seed = int(seed)
        count = _rng_device_count()
        if count <= 0:
            return
        if use_flagos_generator and native_manual_seed_all is not None:
            try:
                native_manual_seed_all(seed)
            except Exception:
                pass
        try:
            for i in range(count):
                _get_cuda_generator(i).manual_seed(seed)
        except Exception:
            pass

    torch.cuda.manual_seed = _manual_seed
    torch.cuda.manual_seed_all = _manual_seed_all
    try:
        torch.cuda.default_generators = _CudaDefaultGenerators()
    except Exception:
        pass

    if _flagos is not None:
        if use_flagos_generator:
            if native_get_rng_state is not None:

                def _cuda_get_rng_state(device="cuda"):
                    idx = _resolve_rng_device_index(
                        device, _current_device, _rng_device_count
                    )
                    return native_get_rng_state(idx)

                torch.cuda.get_rng_state = _cuda_get_rng_state

            if native_set_rng_state is not None:

                def _cuda_set_rng_state(new_state, device="cuda"):
                    idx = _resolve_rng_device_index(
                        device, _current_device, _rng_device_count
                    )
                    native_set_rng_state(new_state, idx)

                torch.cuda.set_rng_state = _cuda_set_rng_state

            def _flagos_manual_seed(seed):
                native_manual_seed(seed)
                count = _rng_device_count()
                idx = _current_device()
                if 0 <= idx < count:
                    try:
                        _get_cuda_generator(idx).manual_seed(int(seed))
                    except Exception:
                        pass

            def _flagos_manual_seed_all(seed):
                native_manual_seed_all(seed)
                count = _rng_device_count()
                if count <= 0:
                    return
                try:
                    for i in range(count):
                        _get_cuda_generator(i).manual_seed(int(seed))
                except Exception:
                    pass

            _flagos.manual_seed = _flagos_manual_seed
            _flagos.manual_seed_all = _flagos_manual_seed_all
        else:

            def _flagos_manual_seed(seed):
                native_manual_seed(seed)
                _manual_seed(seed)

            def _flagos_manual_seed_all(seed):
                native_manual_seed_all(seed)
                _manual_seed_all(seed)

            def _flagos_get_rng_state(device="flagos"):
                idx = _resolve_rng_device_index(
                    device, _current_device, _rng_device_count
                )
                return _get_cuda_generator(idx).get_state()

            def _flagos_set_rng_state(state, device="flagos"):
                idx = _resolve_rng_device_index(
                    device, _current_device, _rng_device_count
                )
                _get_cuda_generator(idx).set_state(state)

            _flagos.manual_seed = _flagos_manual_seed
            _flagos.manual_seed_all = _flagos_manual_seed_all
            _flagos.get_rng_state = _flagos_get_rng_state
            _flagos.set_rng_state = _flagos_set_rng_state

    _patch_triton_do_bench()

    _patched = True
    return True


# FlagGems' own name for this accelerator, and the one its nvidia and hygon
# backends declare. See patch_flaggems_device_name for why they have to agree.
_FLAGGEMS_DEVICE_NAME = "flagos"
_VENDOR_DEVICE_NAME = "cuda"

# The vendors whose descriptor names this accelerator "cuda" and whose FlagGems
# kernels have been measured against the realignment. The AMD, Iluvatar,
# Kunlunxin, MetaX and Thead descriptors declare the same name and carry the
# same guards, so they have the defect too; they are left out because the
# remedy newly enables every guarded FlagGems kernel on a platform this change
# was not measured on. Add a vendor here only with a survey run on its hardware.
_ALIGNED_VENDORS = ("nvidia", "hygon")
# CPU-Torch compiled hosts have their own measured launch/layout cohort.
_ALIGNED_NATIVE_HOST_VENDORS = ("metax",)


def _flag_gems_package_root():
    """Absolute path of the installed flag_gems package directory, or None."""
    try:
        import flag_gems
    except Exception:
        return None
    paths = getattr(flag_gems, "__path__", None)
    if not paths:
        return None
    return os.path.abspath(paths[0]) + os.sep


def _is_flag_gems_module(module, root) -> bool:
    """True for anything loaded out of the flag_gems tree.

    The name test alone is not enough: FlagGems appends its backend directory to
    ``sys.path`` and imports architecture overrides under bare names (``ampere``,
    ``hopper``, ``turing`` for nvidia), so those carry no ``flag_gems`` prefix in
    ``__name__``. They still live inside the tree, which the ``__file__`` test
    catches.
    """
    name = getattr(module, "__name__", "")
    if name == "flag_gems" or name.startswith("flag_gems."):
        return True
    path = getattr(module, "__file__", None)
    return bool(root and path and os.path.abspath(path).startswith(root))


def _plugin_device_index(device):
    """The index behind a flagos device specifier, or None if it is not one.

    ``"flagos"`` and ``torch.device("flagos")`` name the current device, the way
    a bare ``"cuda"`` does, so they resolve the same way ``torch.cuda`` resolves
    its own: through ``current_device()``.
    """
    if isinstance(device, str):
        name, _, index = device.partition(":")
        if name != _FLAGGEMS_DEVICE_NAME:
            return None
        if index:
            return int(index)
    elif isinstance(device, torch.device) and device.type == _FLAGGEMS_DEVICE_NAME:
        if device.index is not None:
            return device.index
    else:
        return None
    try:
        return torch.cuda.current_device()
    except Exception:
        return 0


def _accept_plugin_device(fn):
    """Wrap a device-properties lookup so it also takes flagos specifiers.

    Anything that is not a flagos specifier is handed to ``fn`` untouched, so
    the wrapped call keeps torch's own semantics for its own device type.
    """

    # Native Host identifies this closure by its module and qualified name.
    # Keep the wrapper's identity and bind the active device query at runtime.
    @functools.wraps(fn, assigned=("__name__", "__doc__", "__annotations__"))
    def lookup(device=None, *args, **kwargs):
        index = _plugin_device_index(device)
        if index is not None:
            device = index
        return fn(device, *args, **kwargs)

    return lookup


def patch_flaggems_device_name(*, native_hosts=False) -> bool:
    """Point FlagGems' device identity at the name torch_fl registered.

    FlagGems decides per op between running its Triton kernel and handing the
    call back to ATen by comparing the input's device type against its own
    backend's device string::

        device = _select_device(a, b)
        if device.type != _DEVICE_NAME:
            return torch.ops.aten.mul.Tensor.redispatch(_FALLBACK_KEYSET, a, b)

    For nvidia that string is ``"cuda"``, because its VendorDescriptor declares
    ``device_name="cuda"``, while a flagos tensor reports ``"flagos"``. The two
    never compare equal, so a module that makes that comparison takes the
    fallback branch for every flagos input rather than only for the ones it means
    to exclude, and its Triton kernel never runs. Eleven of the ``flaggems``
    routes in ``backends_nvidia.conf`` land on such a module. The fallback is also
    where the CUDA test failure came from: it redispatches to the ``Tensor``
    overload, which cannot accept the Python scalar that wrapped numbers are now
    handed over as, so ``mask * 1.3333333333333333`` raised "Expected a value of
    type 'Tensor' for argument 'other' but instead found type 'float'".

    Hygon's descriptor (``flag_gems/runtime/backend/_hygon/__init__.py``)
    declares the same ``device_name="cuda"``, so DCU has the same defect with a
    louder failure mode: the guarded modules there raise instead of falling
    back, as ``ValueError: i0: input tensor must be on cuda device``. Nine of
    ``backends_hygon.conf``'s ``flaggems`` ops are guarded that way, over fourteen
    routes: ``i0`` and its ``.out``, ``special_i0e``, ``special_i1``,
    ``special_scaled_modified_bessel_k1`` and its ``.out``, ``soft_margin_loss``,
    ``reflection_pad2d`` and its ``.out``, ``reflection_pad3d`` and its ``.out``,
    ``_embedding_bag_dense_backward``, and ``eq``'s ``Scalar`` and ``Tensor``
    overloads. Seven of the fourteen raised on the DCU survey's profiles; the
    four ``reflection_pad`` routes and ``_embedding_bag_dense_backward`` carry no
    verdict there because the survey's synthesized arguments do not satisfy
    ATen's schema for them, and the ``eq`` pair passed either way because the
    comparison sits on a path a two-operand call does not reach. Re-running that
    survey on DCU with this change moved all seven off ``FAILED`` -- four to
    ``STRICT`` and three to ``BASIC_ONLY`` -- with ``backends_hygon.conf`` byte for
    byte unchanged.

    A second guard class is out of reach and is not claimed here. Five of the
    configuration's ops read ``tensor.is_cuda`` instead
    (``special_modified_bessel_k0``, ``nanmedian``, ``roll``, ``topk``,
    ``upsample_bicubic2d``), and ``is_cuda`` is a property of the tensor rather
    than of the name, so no realignment reaches it. Only
    ``special_modified_bessel_k0`` and its ``.out`` assert on it and so fail for
    that reason; the rest use it to choose between paths and pass in both arms.
    Ordinary builds realign only ``_ALIGNED_VENDORS``. The native-host build
    additionally admits ``_ALIGNED_NATIVE_HOST_VENDORS`` from its measured
    compiled-host cohort.

    Those two classes are what the rewrite is *for*; a third thing it reaches is
    not a guard at all. A module global holding the name is not always compared:
    ``flag_gems.ops.cumsum`` also hands its copy to ``get_device_properties`` to
    size a grid (``num_sms = get_device_properties(device).multi_processor_count``),
    and ``torch.cuda`` accepts no name but its own -- ``ValueError: Expected a
    cuda device, but got: flagos``. Correcting the name alone therefore broke a
    route the survey cannot build: ``multinomial`` with ``replacement=True``,
    which reaches that line through ``normed_cumsum``, answered on a non-current
    device before this change and raised after it, and the DCU integration run
    moved ``test_multinomial_on_second_device`` from xpass to xfail. The lookup
    is wrapped once, below, to resolve ``"flagos"``, ``"flagos:N"`` and
    ``torch.device("flagos"[, N])`` to the index ``torch.cuda`` would have used
    for the ``"cuda"`` spelling of the same specifier, forwarding everything else
    untouched. The same wrapper also takes a flagos *tensor* device, because the
    parameter is the same one -- ``masked_select`` and ``masked_scatter`` pass
    ``mask.device`` that way above 4096 elements, and that lookup raised on DCU
    independently of the name.

    Renaming the device is preferable to rewriting the comparison because it
    leaves FlagGems' own bookkeeping intact: ``torch_device_fn`` stays
    ``torch.cuda``, which the rest of this module already points at the flagos
    device, and every ``torch.empty(..., device=device)`` inside FlagGems then
    allocates through the same registered device as the inputs it was handed.
    GCU applies the same remedy in
    ``torch_fl.accelerator.gcu._gcu_compat.patch_flaggems_device_name``.

    Must run after ``import flag_gems``: ``DeviceDetector`` is a singleton and
    copies the name out of the vendor descriptor at construction, and the op
    modules capture it into a module global as they are imported (``device =
    device.name`` in 13 of the generic-path modules, ``_DEVICE_NAME`` in
    ``ops/mul.py``). Correcting the singleton alone would leave each of those
    literals stale, so every already-loaded flag_gems module is rewritten as
    well. Idempotent, and a no-op outside the applicable measured vendor set.
    """
    import importlib.util
    import sys

    if importlib.util.find_spec("flag_gems") is None:
        return False
    try:
        from flag_gems.runtime.backend.device_finder import DeviceDetector
    except ImportError:
        try:
            from flag_gems.runtime.backend.device import DeviceDetector
        except ImportError:
            return False

    detector = DeviceDetector()
    aligned = _ALIGNED_VENDORS + (_ALIGNED_NATIVE_HOST_VENDORS if native_hosts else ())
    if detector.vendor_name not in aligned:
        return False

    stale = detector.name
    if stale == _FLAGGEMS_DEVICE_NAME:
        return True
    if stale != _VENDOR_DEVICE_NAME:
        # Another descriptor is in charge; not ours to rewrite.
        return False

    detector.name = _FLAGGEMS_DEVICE_NAME

    # The rewrite below also reaches the globals a module passes to
    # ``get_device_properties`` as a *specifier* rather than compares against
    # ``tensor.device.type`` -- ``flag_gems.ops.cumsum`` does both. See
    # _accept_plugin_device for why the lookup has to take the new name.
    original = getattr(torch.cuda, "get_device_properties", None)
    lookup = _accept_plugin_device(original) if callable(original) else None

    root = _flag_gems_package_root()
    for module in list(sys.modules.values()):
        if module is None or not _is_flag_gems_module(module, root):
            continue
        for attr in ("device", "_DEVICE_NAME"):
            if getattr(module, attr, None) == stale:
                setattr(module, attr, _FLAGGEMS_DEVICE_NAME)
        # `from flag_gems.utils import get_device_properties` bound the function
        # into the importing module, so rebinding it there is the only way to
        # reach that copy; modules imported later pick the wrapper up from
        # flag_gems.utils instead.
        if (
            lookup is not None
            and getattr(module, "get_device_properties", None) is original
        ):
            setattr(module, "get_device_properties", lookup)
    if lookup is not None:
        # attribute-style call sites (`torch_device_fn.get_device_properties`)
        # resolve through this one object, which several modules share.
        torch.cuda.get_device_properties = lookup
    return True


def _summarize_bench(times, quantiles, return_mode):
    import statistics

    if quantiles is not None:
        times_sorted = sorted(times)

        def quantile(q):
            pos = q * (len(times_sorted) - 1)
            lo = int(pos)
            hi = min(lo + 1, len(times_sorted) - 1)
            frac = pos - lo
            return times_sorted[lo] * (1 - frac) + times_sorted[hi] * frac

        result = [quantile(q) for q in quantiles]
        return result[0] if len(result) == 1 else result

    if return_mode == "min":
        return min(times)
    if return_mode == "max":
        return max(times)
    if return_mode == "median":
        return statistics.median(times)
    if return_mode == "all":
        return times
    return statistics.mean(times)


def _do_bench_native_cudagraph(
    fn, rep=20, grad_to_none=None, quantiles=None, return_mode="mean", n_retries=10
):
    """Measure GPU execution per call using the Native Host CUDA Graph API."""
    if type(n_retries) is not int or n_retries <= 0:
        raise ValueError("n_retries must be a positive integer")
    if return_mode not in ("min", "max", "median", "mean", "all"):
        raise ValueError(f"Unsupported benchmark return mode {return_mode!r}")

    device = torch.device("flagos", torch.flagos.current_device())
    stream = torch.Stream(device=device)
    stream.wait_stream(torch.flagos.current_stream(device))
    start = torch.Event(device=device, enable_timing=True)
    end = torch.Event(device=device, enable_timing=True)
    graph = torch.flagos.CUDAGraph()

    def call():
        if grad_to_none is not None:
            for tensor in grad_to_none:
                tensor.grad = None
        fn()

    times = []
    with stream:
        try:
            call()
            start.record(stream)
            for _ in range(5):
                call()
            end.record(stream)
            end.synchronize()
            estimate_ms = start.elapsed_time(end) / 5
            repeats = max(1, int(rep / estimate_ms)) if estimate_ms > 0 else 1000

            def capture():
                for _ in range(repeats):
                    call()

            graph.capture(capture)
            for _ in range(n_retries):
                start.record(stream)
                graph.replay()
                end.record(stream)
                end.synchronize()
                times.append(start.elapsed_time(end) / repeats)
        finally:
            stream.synchronize()
            graph.reset()

    return _summarize_bench(times, quantiles, return_mode)


def _patch_triton_do_bench():
    """Replace triton.testing.do_bench to avoid CUDA Event timing.

    triton's autotuner benchmarks kernels with ``torch.cuda.Event(
    enable_timing=True)`` and ``torch.empty(device='cuda')``, both of which fail
    on CPU torch. We time with a wall clock instead. Timing only affects
    autotune config *selection*, not kernel correctness -- kernels still run on
    the real GPU via the system libcuda.so.
    """
    try:
        import triton
        import triton.testing
    except ImportError:
        return

    import time

    def _do_bench(
        fn,
        warmup=25,
        rep=100,
        grad_to_none=None,
        quantiles=None,
        return_mode="mean",
        **kwargs,
    ):
        # Warmup
        fn()
        _synchronize()
        # A few timed reps with a wall clock.
        n_rep = 5
        times = []
        for _ in range(n_rep):
            if grad_to_none is not None:
                for x in grad_to_none:
                    x.grad = None
            t0 = time.perf_counter()
            fn()
            _synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)  # ms

        return _summarize_bench(times, quantiles, return_mode)

    triton.testing.do_bench = _do_bench
    # Some triton versions cache the benchmarker on the driver; refresh it.
    try:
        triton.runtime.driver.active.get_benchmarker = lambda: _do_bench
    except Exception:
        pass

    # FlagGems' replay protocol resolves this entry point for each candidate.
    # CPU PyTorch exposes a dummy CUDA graph class, so choose a runtime that
    # supports replay or keep the existing wall-clock measurement.
    if not cuda_graph_supported():
        from torch_fl import _C, _env

        if hasattr(_C, "_capture_cuda_graph") and _env.flag(
            "FLAGOS_USE_CACHING_ALLOCATOR", default=True
        ):
            triton.testing.do_bench_cudagraph = _do_bench_native_cudagraph
        else:
            triton.testing.do_bench_cudagraph = _do_bench
