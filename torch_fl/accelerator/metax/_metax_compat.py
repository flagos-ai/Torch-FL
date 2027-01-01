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
MetaX compatibility layer for torch.cuda on MetaX (MetaX) hardware.

On MetaX systems, PyTorch's bundled libcudart.so.12 (CUDA 12.x) is ABI-incompatible
with MetaX's cu-bridge (CUDA 11.6 compat). Basic CUDA calls (device_count, is_available)
work via LD_PRELOAD of libsymbol_cu.so, but get_device_properties fails because
PyTorch calls cudaGetDeviceProperties_v2 (CUDA 12 API) which MetaX doesn't provide.

This module monkey-patches torch.cuda.get_device_properties and get_device_name
to use MetaX's native mcruntime API via ctypes, bypassing the incompatible C++ path.

Usage:
    Before importing flag_gems or any code that calls torch.cuda.get_device_properties:

        from torch_fl._metax_compat import patch_torch_cuda_for_metax
        patch_torch_cuda_for_metax()

Environment:
    Requires LD_PRELOAD=/opt/maca/lib/libsymbol_cu.so and MetaX SDK installed.
    Set MACA_PATH env var if MetaX is not at /opt/maca.
"""

import ctypes
import os
import warnings
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Union

import torch


def _find_metax_path():
    """Find the MetaX SDK root path.

    Same candidate order as the rest of the tree (setup.py, the cudart shim,
    bundle_metax_libtorch.sh): the vendor's MACA_PATH, then MACA_HOME, then the
    default installs.
    """
    for env_var in ("MACA_PATH", "MACA_HOME"):
        path = os.environ.get(env_var)
        if path and os.path.isdir(path):
            return path
    for default in ("/opt/maca", "/opt/maca-3.3.0"):
        if os.path.isdir(default):
            return default
    return None


def _load_mcruntime(metax_path):
    """Load MetaX mcruntime library via ctypes."""
    lib_path = os.path.join(metax_path, "lib", "libmcruntime.so")
    if not os.path.isfile(lib_path):
        return None
    try:
        # Expose libmcruntime.so globally so Triton's dynamically loaded launcher
        # DSOs can resolve mcModuleLaunchKernel under CPU Torch.
        return ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
    except OSError:
        return None


@dataclass
class _MetaxDeviceProperties:
    """Minimal device properties matching torch.cuda._CudaDeviceProperties interface."""

    name: str = ""
    major: int = 0
    minor: int = 0
    total_memory: int = 0
    multi_processor_count: int = 0
    is_integrated: bool = False
    is_multi_gpu_board: bool = False
    warp_size: int = 64
    max_threads_per_multi_processor: int = 0
    max_threads_per_block: int = 0
    regs_per_multiprocessor: int = 0
    shared_memory_per_block: int = 0
    shared_memory_per_block_optin: int = 0
    shared_memory_per_multiprocessor: int = 0
    L2_cache_size: int = 0
    pci_bus_id: str = ""
    pci_device_id: str = ""
    pci_domain_id: str = ""
    uuid: str = ""
    gcnArchName: str = ""


def _query_metax_device_properties(mcruntime, device_index):
    """Query device properties from MetaX native API."""
    props = _MetaxDeviceProperties()

    # mcDeviceGetName(char *name, int len, int device)
    name_buf = ctypes.create_string_buffer(256)
    ret = mcruntime.mcDeviceGetName(name_buf, 256, device_index)
    if ret == 0:
        props.name = name_buf.value.decode("utf-8", errors="replace")

    # mcDeviceGetAttribute(int *value, int attr, int device)
    mcDeviceGetAttribute = mcruntime.mcDeviceGetAttribute
    mcDeviceGetAttribute.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
    ]
    mcDeviceGetAttribute.restype = ctypes.c_int

    val = ctypes.c_int(0)

    def get_attr(attr_id):
        ret = mcDeviceGetAttribute(ctypes.byref(val), attr_id, device_index)
        return val.value if ret == 0 else 0

    props.multi_processor_count = get_attr(16)
    props.L2_cache_size = get_attr(38)
    props.warp_size = get_attr(10)
    props.max_threads_per_multi_processor = get_attr(39)
    props.max_threads_per_block = get_attr(1)
    props.shared_memory_per_block = get_attr(8)
    props.shared_memory_per_multiprocessor = get_attr(81)

    # mcDeviceAttributeComputeCapabilityMajor/Minor in mc_runtime_types.h.
    # Attributes 21/22 are texture limits, not architecture identifiers.
    props.major = get_attr(75)
    props.minor = get_attr(76)

    # Get total memory. mcMemGetInfo reports the *current* device's memory, so
    # the query has to move the maca runtime to device_index first -- but it has
    # to move it back afterwards. The maca runtime's current device is process
    # state torch's own device counter does not track (see the set_device note
    # below), so leaving it moved makes every later operation meant for device 0
    # run on the last device probed: DataParallel's _check_balance walks every
    # device id, and the .to(0) that follows it then lands on device N-1.
    mcGetDevice = getattr(mcruntime, "mcGetDevice", None)
    previous_device = ctypes.c_int(0)
    have_previous = False
    if mcGetDevice is not None:
        mcGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
        mcGetDevice.restype = ctypes.c_int
        have_previous = mcGetDevice(ctypes.byref(previous_device)) == 0

    mcruntime.mcSetDevice(device_index)
    free_mem = ctypes.c_size_t(0)
    total_mem = ctypes.c_size_t(0)
    mcMemGetInfo = mcruntime.mcMemGetInfo
    mcMemGetInfo.argtypes = [
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    mcMemGetInfo.restype = ctypes.c_int
    try:
        ret = mcMemGetInfo(ctypes.byref(free_mem), ctypes.byref(total_mem))
    finally:
        # Restore only once the previous index is actually known. Without a
        # successful read-back there is no index to restore, and calling
        # mcSetDevice with a placeholder would move the runtime somewhere
        # arbitrary -- so a runtime that cannot report its current device keeps
        # the previous behaviour of leaving the probe's device in place.
        if have_previous:
            mcruntime.mcSetDevice(previous_device.value)
    if ret == 0:
        props.total_memory = total_mem.value  # PyTorch reports bytes.

    return props


# Cache for device properties
_metax_props_cache = {}
_mcruntime = None
_patched = False

# device_index -> torch.Generator(device="cuda"), the flaggems RNG source.
_cuda_generators = {}


def _get_cuda_generator(idx):
    """Keep one Philox state per device without an ATen CUDA generator."""
    import torch

    gen = _cuda_generators.get(idx)
    if gen is None:
        from torch_fl.accelerator.nvidia._cuda_compat import _CudaPhiloxGenerator

        gen = _CudaPhiloxGenerator(torch.initial_seed())
        _cuda_generators[idx] = gen
    return gen


class _CudaDefaultGenerators:
    """list-like stand-in for ``torch.cuda.default_generators`` (see
    _get_cuda_generator). Indexing yields a per-device CUDA generator; ``len``
    reports the device count so flag_gems' empty-tuple guard is False.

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
            raise IndexError(
                f"device index {idx} out of range for {n} flagos device(s)"
            )
        return _get_cuda_generator(idx)

    def __len__(self):
        try:
            _flagos = torch.flagos if hasattr(torch, "flagos") else None
            n = _flagos.device_count() if _flagos is not None else 0
        except Exception:
            n = 0
        return max(n, 1)


def _device_index(device: Union[torch.device, int, str, None]) -> int:
    """Extract a device index from the various forms torch.cuda accepts."""
    if device is None:
        return 0
    if isinstance(device, int):
        return device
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


def _real_stream(device_index=0):
    """Resolve the true default stream as a real ``torch.cuda.Stream``.

    ``torch.flagos.current_stream`` reads the stream tuple from the C++ runtime
    (``_cuda_getCurrentStream``), which the shim below never overwrote, so it is
    the same physical MetaX stream the boxing kernels submit to.
    """
    flagos = getattr(torch, "flagos", None)
    if flagos is None:
        return None
    try:
        return flagos.current_stream(device_index)
    except Exception:
        return None


class _MetaxStreamShim:
    """Stream stand-in for the CPU torch wheel, where torch.cuda.Stream is a
    dummy base class that raises on construction.

    FlagGems' Triton launcher reads ``.cuda_stream`` (and
    ``torch._C._cuda_getCurrentRawStream``) to pick the launch stream; that is 0,
    the null/default stream, until something selects another one, matching the
    boxing path where the caching allocator is given ``stream=nullptr``.

    The event/ordering half of the stream API is delegated to the real stream
    (``_real_stream``) rather than stubbed out. Inductor's cudagraph manager runs
    ``torch.cuda.Stream().wait_stream(torch.cuda.current_stream())``, and
    ``torch.cuda.Stream.wait_stream`` is implemented as
    ``self.wait_event(stream.record_event())`` -- so a stream object that cannot
    record an event makes ``torch.compile`` fail outright, and one that records
    on the wrong stream would order the capture against work that is not there.
    """

    def __init__(self, index=0):
        self.device_index = index
        # Snapshot the stream that is current *now*, rather than reading it on
        # every attribute access. A stream object has to keep denoting the same
        # stream for as long as it is held: torch.cuda.StreamContext saves
        # current_stream() on entry and restores it on exit, so a live view would
        # restore whatever became current in between -- i.e. never restore at all.
        self._real = _real_stream(index)
        # Guard streams unwrap this field before calling torch.Stream.wait_stream.
        self._stream = self._real

    @property
    def cuda_stream(self):
        """Raw handle of the stream this object denotes.

        0 (the null/default stream) when nothing else has been selected, which is
        the boxing default and what the maca cu-bridge expects. It has to reflect
        ``torch.cuda.set_stream`` rather than stay pinned at 0, because this is the
        handle FlagGems' Triton launcher submits kernels on: inside a
        ``torch.cuda.stream(...)`` block a constant 0 would launch onto the default
        stream while the caller believes it selected another one -- unordered
        against the surrounding work, which corrupts results silently.
        """
        return 0 if self._real is None else self._real.cuda_stream

    @property
    def device(self):
        """The device this stream belongs to, spelled as torch.cuda spells it.

        ``torch.cuda.StreamContext.__enter__`` compares ``current_stream().device``
        against the target stream's, so a shim without this attribute breaks every
        ``with torch.cuda.stream(...)`` block (that is what ``torch.cuda.graph()``
        enters before capture).
        """
        return torch.device("cuda", self.device_index)

    @property
    def stream_id(self):
        return 0 if self._real is None else self._real.stream_id

    @property
    def device_type(self):
        # DeviceType::CUDA; only reachable when there is a real CUDA stream.
        return 1 if self._real is None else self._real.device_type

    def record_event(self, event=None):
        if self._real is None:
            raise RuntimeError(
                "cannot record an event on the MetaX stream shim: "
                "torch.flagos is not initialized"
            )
        if event is None:
            # Not `real.record_event(None)`: that allocates the `Event` bound
            # inside torch/cuda/streams.py, which is the dummy base class on the
            # CPU torch wheel. `torch.cuda.Event` is the one _patch_registered_device
            # points at the working flagos wrapper.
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
        _metax_synchronize()


def _metax_synchronize(device=None):
    """Synchronize the current MetaX device via cu-bridge cudaDeviceSynchronize."""
    cudart = _get_cudart()
    if cudart is not None:
        try:
            cudart.cudaDeviceSynchronize()
        except Exception:
            pass


def is_metax_available():
    """Check if MetaX runtime is available."""
    metax_path = _find_metax_path()
    if metax_path is None:
        return False
    return _load_mcruntime(metax_path) is not None


def _patch_extension_toolchain():
    from ._jit_compat import install

    return install(_find_metax_path())


def _patch_memory_api(flagos):
    """Expose real allocator statistics on CPU Torch's CUDA API facade."""
    if getattr(getattr(torch, "version", None), "cuda", None) is not None:
        return
    names = (
        "empty_cache",
        "memory_allocated",
        "memory_reserved",
        "mem_get_info",
        "max_memory_allocated",
        "max_memory_reserved",
        "reset_peak_memory_stats",
    )
    # Registration can precede initialization of the public allocator module.
    if not all(
        callable(getattr(flagos, name, None))
        for name in (*names, "memory_stats", "_device_index")
    ):
        return

    def index(device):
        kind = (
            device.partition(":")[0]
            if isinstance(device, str)
            else getattr(device, "type", None)
        )
        if kind is not None and kind not in {"cuda", "flagos"}:
            raise ValueError("Expected a CUDA-ABI or flagos device")
        return flagos._device_index(device)

    def stats(device=None):
        values = dict(flagos.memory_stats(index(device)))
        aliases = {
            "allocated_bytes": "allocated_bytes.all.current",
            "reserved_bytes": "reserved_bytes.all.current",
            "peak_allocated_bytes": "allocated_bytes.all.peak",
            "peak_reserved_bytes": "reserved_bytes.all.peak",
        }
        for original, canonical in aliases.items():
            if original in values:
                values.setdefault(canonical, values[original])
        return values

    def with_device(provider):
        def call(device=None):
            return provider(index(device))

        return call

    for name in names:
        provider = getattr(flagos, name)
        function = provider if name == "empty_cache" else with_device(provider)
        setattr(torch.cuda, name, function)
        setattr(torch.cuda.memory, name, function)
    torch.cuda.memory_stats = torch.cuda.memory.memory_stats = stats
    return True


def _select_pinned_triton_lowering():
    """Keep the verified lowering baseline for the pinned MetaX compiler."""
    if os.environ.get("TRITON_OVERRIDE_ARCH"):
        return
    for distribution in ("flagtree", "flagtree-metax"):
        try:
            installed = version(distribution)
        except PackageNotFoundError:
            continue
        if installed in {"0.7.0.post2+metax3.6", "0.8.0rc1.post20261217+metax3.6"}:
            break
    else:
        return
    if any(
        major * 10 + minor > 100
        for major, minor in (
            torch.cuda.get_device_capability(index)
            for index in range(torch.cuda.device_count())
        )
    ):
        # The pinned matmul lowering rejects capabilities above 100. Keep the
        # device property and the cucc JIT target as reported by MACA.
        os.environ["TRITON_OVERRIDE_ARCH"] = "sm80"


def _patch_registered_device():
    """Bind device queries, events, streams and memory stats after registration."""
    flagos = getattr(torch, "flagos", None)
    if flagos is None:
        return
    # CPU Torch reports zero CUDA devices. FlagGems snapshots this count before
    # allocating its per-device kernel caches, so it must use MACA's count.
    device_count = getattr(flagos, "device_count", None)
    if device_count is not None:
        torch.cuda.device_count = device_count
    if getattr(flagos, "Event", None) is not None:
        torch.cuda.Event = flagos.Event
    if getattr(flagos, "Stream", None) is not None:
        torch.cuda.Stream = flagos.Stream
    # Only the native guard can select streams without calling back into CUDA.
    if (
        not hasattr(getattr(torch, "_C", None), "_cuda_setStream")
        and hasattr(getattr(flagos, "_C", None), "_get_native_current_raw_stream")
        and getattr(flagos, "set_stream", None) is not None
    ):
        torch.cuda.set_stream = flagos.set_stream

    _select_pinned_triton_lowering()
    _patch_extension_toolchain()
    if getattr(getattr(torch, "version", None), "cuda", None) is not None:
        return
    if _patch_memory_api(flagos):
        return

    # A partially initialized runtime may expose only the statistics provider.
    memory_stats = getattr(flagos, "memory_stats", None)
    if memory_stats is not None:

        def _device_arg(device):
            return None if device is None else _device_index(device)

        def _metax_memory_stats(device=None):
            stats = dict(memory_stats(_device_arg(device)))
            stats["allocated_bytes.all.current"] = stats["allocated_bytes"]
            stats["allocated_bytes.all.peak"] = stats["peak_allocated_bytes"]
            stats["reserved_bytes.all.current"] = stats["reserved_bytes"]
            stats["reserved_bytes.all.peak"] = stats["peak_reserved_bytes"]
            return stats

        def _memory_allocated(device=None):
            stats = dict(memory_stats(_device_arg(device)))
            return stats["allocated_bytes"]

        def _max_memory_allocated(device=None):
            stats = dict(memory_stats(_device_arg(device)))
            return stats["peak_allocated_bytes"]

        def _memory_reserved(device=None):
            stats = dict(memory_stats(_device_arg(device)))
            return stats["reserved_bytes"]

        def _max_memory_reserved(device=None):
            stats = dict(memory_stats(_device_arg(device)))
            return stats["peak_reserved_bytes"]

        torch.cuda.memory_stats = _metax_memory_stats
        torch.cuda.memory_allocated = _memory_allocated
        torch.cuda.max_memory_allocated = _max_memory_allocated
        torch.cuda.memory_reserved = _memory_reserved
        torch.cuda.max_memory_reserved = _max_memory_reserved


def patch_torch_cuda_for_metax():
    """
    Monkey-patch torch.cuda functions to work on MetaX hardware.

    This patches:
    - torch.cuda.get_device_properties: uses MetaX native API
    - torch.cuda.get_device_name: uses MetaX native API
    - torch.cuda._lazy_init: skips capability check
    - torch.cuda.get_device_capability: uses native MACA attributes

    Must be called before importing flag_gems or other code that uses
    torch.cuda.get_device_properties.
    """
    global _mcruntime, _patched

    if _patched:
        # FLAGOS_METAX_COMPAT can call us once before torch.flagos is registered
        # and again afterward. Keep this late-bound patch outside the one-time
        # runtime setup so the second call can bind device queries and events.
        _patch_registered_device()
        return True

    metax_path = _find_metax_path()
    if metax_path is None:
        warnings.warn("MetaX SDK not found, skipping torch.cuda patches")
        return False

    _mcruntime = _load_mcruntime(metax_path)
    if _mcruntime is None:
        warnings.warn(f"Cannot load libmcruntime.so from {metax_path}/lib/")
        return False

    # Skip PyTorch's CUDA capability check (it fails because MetaX reports
    # CUDA 11.6 but PyTorch expects CUDA 12.0+ runtime)
    if hasattr(torch.cuda, "_queued_calls"):
        torch.cuda._queued_calls.clear()

    def _patched_get_device_properties(
        device: Union[torch.device, int, str, None] = None,
    ):
        """Get device properties from MetaX native API."""
        if device is None:
            device_index = torch.cuda.current_device()
        elif isinstance(device, torch.device):
            device_index = device.index if device.index is not None else 0
        elif isinstance(device, str):
            device_index = int(device.split(":")[-1]) if ":" in device else 0
        else:
            device_index = int(device)

        if device_index not in _metax_props_cache:
            _metax_props_cache[device_index] = _query_metax_device_properties(
                _mcruntime, device_index
            )
        return _metax_props_cache[device_index]

    def _patched_get_device_name(
        device: Union[torch.device, int, str, None] = None,
    ) -> str:
        """Get device name from MetaX native API."""
        props = _patched_get_device_properties(device)
        return props.name

    def _patched_get_device_capability(
        device: Union[torch.device, int, str, None] = None,
    ):
        """Return the MACA runtime compute capability."""
        props = _patched_get_device_properties(device)
        return (props.major, props.minor)

    torch.cuda.get_device_properties = _patched_get_device_properties
    torch.cuda.get_device_name = _patched_get_device_name
    torch.cuda.get_device_capability = _patched_get_device_capability

    # Patch basic CUDA tensor operations that use NVIDIA-specific kernels.
    # On MetaX, PyTorch's built-in CUDA kernels (fill_, zero_, copy_) fail
    # because they are compiled for NVIDIA GPUs. We replace them with
    # implementations using MetaX's cu-bridge runtime API (cudaMemset, cudaMemcpy).
    _patch_cuda_tensor_ops(metax_path)

    # Availability + stream shims (mirrors cuda/_cuda_compat.py). The pip
    # torch+cpu wheel is compiled WITHOUT CUDA, so torch.cuda.is_available() is
    # False and _lazy_init() raises. FlagGems' Triton path needs these to report
    # a usable device and hand out a launch stream; the actual compute still runs
    # through maca's libtorch_cuda.so via the boxing kernels.
    _flagos = torch.flagos if hasattr(torch, "flagos") else None

    def _current_device():
        if _flagos is not None:
            try:
                return _flagos.current_device()
            except Exception:
                pass
        return 0

    def _set_device(device):
        if _flagos is not None:
            try:
                _flagos.set_device(_device_index(device))
            except Exception:
                pass

    torch.cuda.is_available = lambda: True
    torch.cuda._lazy_init = lambda: None
    if hasattr(torch.cuda, "_initialized"):
        torch.cuda._initialized = True
    if hasattr(torch.cuda, "_queued_calls"):
        torch.cuda._queued_calls.clear()

    # Route torch.cuda.set_device / current_device to the maca runtime.
    #
    # Stock torch.cuda.set_device calls torch._C._cuda_setDevice, which on the
    # CPU wheel only bumps torch's own device counter and never reaches maca's
    # mcSetDevice -- so torch.cuda.set_device(rank) leaves the maca runtime on
    # device 0. NCCL(mccl) hides this because ProcessGroupNCCL wraps every op in
    # a CUDAGuard(tensor.device()); FlagCX does NOT -- it creates its collective
    # stream (mcStreamCreateWithFlags) on the *current* maca device before
    # setting the tensor's device, so on rank!=0 the stream lands on device 0
    # while the communicator/tensor are on device r, giving
    # "CUDA error: invalid resource handle". Make set_device actually move the
    # maca runtime (via _flagos.set_device) and read the true current device
    # back from it, so the FlagCX path binds a consistent device.
    _orig_cuda_setDevice = getattr(torch._C, "_cuda_setDevice", None)

    def _patched_set_device(device):
        idx = _device_index(device)
        if _orig_cuda_setDevice is not None:
            try:
                _orig_cuda_setDevice(idx)  # keep torch's own counter aligned
            except Exception:
                pass
        _set_device(idx)  # actually move the maca runtime (mcSetDevice)

    torch.cuda.set_device = _patched_set_device
    torch.cuda.current_device = _current_device

    torch.cuda.synchronize = _metax_synchronize
    torch.cuda.current_stream = lambda device=None: _MetaxStreamShim(
        _current_device() if device is None else _device_index(device)
    )
    torch.cuda.default_stream = lambda device=None: _MetaxStreamShim(
        _current_device() if device is None else _device_index(device)
    )

    # Inductor's autotuner constructs torch.cuda.Event directly. Its default
    # record path rejects the lightweight stream shim above, while flagos.Event
    # resolves the real underlying stream before recording the same MetaX event.
    _patch_registered_device()

    # Device context exchange: extract index for flagos/privateuseone tensors.
    def _exchange_device(idx):
        if idx < 0:
            return -1
        prev = _current_device()
        _set_device(idx)
        return prev

    torch.cuda._exchange_device = _exchange_device
    torch.cuda._maybe_exchange_device = _exchange_device

    # triton reads torch._C._cuda_getCurrentRawStream(idx) -> raw handle.
    #
    # Ask the C++ runtime first and only fall back to the default stream when it
    # cannot answer. Returning a hardcoded 0 is wrong as soon as a non-default
    # stream is current: generated Inductor code launches every kernel on
    # `get_raw_stream(idx)`, so under `torch.cuda.graph()` (which makes its capture
    # stream current) the kernels would go to the default stream and be left out of
    # the captured graph instead of failing visibly.
    _orig_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)

    def _current_raw_stream(idx=0):
        # The optional MetaX shim can be installed before _C is loaded.
        native_stream = getattr(
            getattr(getattr(torch, "flagos", None), "_C", None),
            "_get_native_current_raw_stream",
            None,
        )
        if native_stream is not None:
            return native_stream(idx)
        if _orig_raw_stream is not None:
            try:
                return _orig_raw_stream(idx)
            except Exception:
                pass
        return 0  # null/default stream, which the maca cu-bridge accepts

    try:
        torch._C._cuda_getCurrentRawStream = _current_raw_stream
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
        if _mcruntime is not None:
            try:
                if (
                    _mcruntime.mcStreamIsCapturing(
                        ctypes.c_void_p(raw), ctypes.byref(status)
                    )
                    == 0
                ):
                    return status.value != 0
            except (AttributeError, OSError):
                pass
        cudart = _get_cudart()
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
        return False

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
    graph_cls = getattr(torch._C, "_CUDAGraph", None)
    if (
        graph_cls is None
        or getattr(graph_cls, "__module__", None) != "torch._C"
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

    # Seeding: with is_available()=True, torch.manual_seed() calls
    # torch.cuda.manual_seed_all(), which walks torch.cuda.default_generators
    # -- an empty tuple on the CPU wheel -> IndexError. Install per-device CUDA
    # generators (philox 2x int64 state, exactly what MetaX's cuda-named
    # flag_gems philox_backend_seed_offset unpacks) and route cuda seeding to
    # them, so torch.manual_seed() makes flaggems RNG reproducible. NOTE: this
    # must be CUDA generators, NOT flagos.default_generators (CPUGeneratorImpl,
    # ~5KB mt19937 state) -- pointing default_generators at those would make
    # gems' `c0, c1 = state.view(int64)` fail with "too many values to unpack".
    def _rng_device_count():
        flagos_mod = getattr(torch, "flagos", _flagos)
        if flagos_mod is not None and hasattr(flagos_mod, "device_count"):
            return flagos_mod.device_count()
        return 1

    def _manual_seed_all(seed):
        seed = int(seed)
        count = _rng_device_count()
        if count <= 0:
            return
        try:
            for i in range(count):
                _get_cuda_generator(i).manual_seed(seed)
        except Exception:
            pass

    def _manual_seed(seed):
        seed = int(seed)
        count = _rng_device_count()
        if count <= 0:
            return
        idx = _current_device()
        if 0 <= idx < count:
            try:
                _get_cuda_generator(idx).manual_seed(seed)
            except Exception:
                pass

    torch.cuda.manual_seed_all = _manual_seed_all
    torch.cuda.manual_seed = _manual_seed
    try:
        torch.cuda.default_generators = _CudaDefaultGenerators()
    except Exception:
        pass

    # The public backend is flagos. Keep its seed/state API synchronized with
    # the CUDA-shaped Philox generators required by the MetaX FlagGems path.
    if _flagos is not None:
        native_manual_seed = _flagos.manual_seed
        native_manual_seed_all = _flagos.manual_seed_all

        def _flagos_manual_seed(seed):
            native_manual_seed(seed)
            _manual_seed(seed)

        def _flagos_manual_seed_all(seed):
            native_manual_seed_all(seed)
            _manual_seed_all(seed)

        def _flagos_get_rng_state(device="flagos"):
            from torch_fl.accelerator.nvidia._cuda_compat import (
                _get_flagos_generator_state,
            )

            idx = _resolve_rng_device_index(device, _current_device, _rng_device_count)
            return _get_flagos_generator_state(idx, _get_cuda_generator(idx))

        def _flagos_set_rng_state(state, device="flagos"):
            from torch_fl.accelerator.nvidia._cuda_compat import (
                _set_flagos_generator_state,
            )

            idx = _resolve_rng_device_index(device, _current_device, _rng_device_count)
            _set_flagos_generator_state(idx, _get_cuda_generator(idx), state)

        _flagos.manual_seed = _flagos_manual_seed
        _flagos.manual_seed_all = _flagos_manual_seed_all
        _flagos.get_rng_state = _flagos_get_rng_state
        _flagos.set_rng_state = _flagos_set_rng_state

    # FlagGems/Triton autotuners benchmark kernels with torch.cuda.Event, which
    # fails on the CPU torch wheel ("invalid device ordinal"). Time with a wall
    # clock instead -- affects only autotune config selection, not correctness.
    _patch_triton_do_bench()

    _patched = True
    return True


def _patch_triton_do_bench():
    """Replace triton.testing.do_bench to avoid CUDA Event timing (metax).

    Mirrors cuda/_cuda_compat._patch_triton_do_bench: triton's autotuner uses
    torch.cuda.Event(enable_timing=True), which raises on the CPU torch wheel.
    We use a wall clock; kernels still run on the real MetaX GPU.
    """
    try:
        import triton
        import triton.testing
    except ImportError:
        return

    import statistics
    import time

    def _do_bench(
        fn,
        warmup=25,
        rep=100,
        grad_to_none=None,
        quantiles=None,
        return_mode="mean",
        n_retries=5,
        **kwargs,
    ):
        fn()
        _metax_synchronize()
        times = []
        for _ in range(n_retries):
            if grad_to_none is not None:
                for x in grad_to_none:
                    x.grad = None
            t0 = time.perf_counter()
            fn()
            _metax_synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)  # ms

        if quantiles is not None:
            times_sorted = sorted(times)

            def _quantile(q):
                pos = q * (len(times_sorted) - 1)
                lo = int(pos)
                hi = min(lo + 1, len(times_sorted) - 1)
                frac = pos - lo
                return times_sorted[lo] * (1 - frac) + times_sorted[hi] * frac

            ret = [_quantile(q) for q in quantiles]
            return ret[0] if len(ret) == 1 else ret

        if return_mode == "min":
            return min(times)
        if return_mode == "max":
            return max(times)
        if return_mode == "median":
            return statistics.median(times)
        if return_mode == "all":
            return times
        return statistics.mean(times)

    def _bench_without_graph(
        fn, rep=20, grad_to_none=None, quantiles=None, return_mode="mean", n_retries=10
    ):
        # The replay API has no positional warmup argument.
        if (
            not isinstance(n_retries, int)
            or isinstance(n_retries, bool)
            or n_retries <= 0
        ):
            raise ValueError("n_retries must be a positive integer")
        return _do_bench(
            fn,
            rep=rep,
            grad_to_none=grad_to_none,
            quantiles=quantiles,
            return_mode=return_mode,
            n_retries=n_retries,
        )

    triton.testing.do_bench = _do_bench
    # FlagGems times candidates through this separate entry point. On CPU
    # wheels the placeholder raises after warmup, marking every timing infinite.
    graph_cls = getattr(torch._C, "_CUDAGraph", None)
    if getattr(graph_cls, "__module__", None) != "torch._C":
        triton.testing.do_bench_cudagraph = _bench_without_graph
    # Some triton versions cache the benchmarker on the driver; refresh it.
    try:
        triton.runtime.driver.active.get_benchmarker = lambda: _do_bench
    except Exception:
        pass


_cudaMemcpyHostToDevice = 1

# Cached cudart handle
_cudart = None


def _get_cudart():
    """Get the MetaX-compatible CUDA runtime library (cached)."""
    global _cudart
    if _cudart is not None:
        return _cudart
    # libsymbol_cu.so provides cuda* API functions compatible with MetaX
    try:
        _cudart = ctypes.CDLL("libsymbol_cu.so")
    except OSError:
        metax_path = _find_metax_path()
        if metax_path:
            _cudart = ctypes.CDLL(os.path.join(metax_path, "lib", "libsymbol_cu.so"))
    return _cudart


def _patch_cuda_tensor_ops(metax_path):
    """
    Patch PyTorch's CUDA tensor ops to use MetaX runtime API instead of
    NVIDIA-specific CUDA kernels.

    Patched operations:
    - Tensor.zero_(): uses cudaMemsetAsync (contiguous only)
    - Tensor.fill_(scalar): uses cudaMemsetAsync for 0, cudaMemcpy for others (contiguous only)
    """
    cudart = _get_cudart()
    if cudart is None:
        return

    # Setup cudaMemsetAsync
    cudaMemsetAsync = cudart.cudaMemsetAsync
    cudaMemsetAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    cudaMemsetAsync.restype = ctypes.c_int

    # Setup cudaMemcpyAsync
    cudaMemcpyAsync = cudart.cudaMemcpyAsync
    cudaMemcpyAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    cudaMemcpyAsync.restype = ctypes.c_int

    # Setup cudaStreamSynchronize
    cudaStreamSynchronize = cudart.cudaStreamSynchronize
    cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    cudaStreamSynchronize.restype = ctypes.c_int

    def _metax_copy_to_cuda(dst, src):
        """Copy src (CPU, contiguous) into dst (CUDA, contiguous) via cudaMemcpyAsync."""
        nbytes = src.nelement() * src.element_size()
        ret = cudaMemcpyAsync(
            dst.data_ptr(), src.data_ptr(), nbytes, _cudaMemcpyHostToDevice, None
        )
        if ret != 0:
            warnings.warn(f"cudaMemcpyAsync failed with error {ret}")
        cudaStreamSynchronize(None)

    _orig_zero = torch.Tensor.zero_

    def _is_metax_device_tensor(tensor):
        # Fake and functional tensors can advertise a real device during
        # lowering. Keep storage access out of tracing and subclass dispatch.
        if torch.compiler.is_compiling() or type(tensor) not in (
            torch.Tensor,
            torch.nn.Parameter,
        ):
            return False
        return tensor.is_cuda or tensor.device.type in ("flagos", "privateuseone")

    def _metax_zero_(self):
        """zero_() using cudaMemsetAsync for MetaX-backed tensors."""
        if not _is_metax_device_tensor(self):
            return _orig_zero(self)
        if not self.is_contiguous():
            if self.device.type in ("flagos", "privateuseone"):
                # The generated zero kernel aliases complex storage as real
                # components. A direct FlagGems fill cannot bind complex pointers.
                if self.is_complex():
                    return _orig_zero(self)
                return _orig_fill(self, 0)
            raise NotImplementedError(
                "MetaX compat: zero_() on non-contiguous CUDA tensors is not supported. "
                "Call .contiguous() first."
            )
        ptr = self.data_ptr()
        nbytes = self.nelement() * self.element_size()
        ret = cudaMemsetAsync(ptr, 0, nbytes, None)
        if ret != 0:
            cpu_zeros = torch.zeros(self.shape, dtype=self.dtype, device="cpu")
            _metax_copy_to_cuda(self, cpu_zeros)
        return self

    torch.Tensor.zero_ = _metax_zero_

    _orig_fill = torch.Tensor.fill_

    def _metax_fill_(self, value):
        """fill_() for MetaX-backed tensors."""
        if not _is_metax_device_tensor(self):
            return _orig_fill(self, value)
        if not self.is_contiguous() and self.device.type in ("flagos", "privateuseone"):
            # The FlagOS dispatcher can fill a strided view in place.
            return _orig_fill(self, value)
        if value == 0 and self.is_contiguous():
            return _metax_zero_(self)
        # Create on CPU and copy to CUDA
        cpu_t = torch.full(self.shape, value, dtype=self.dtype, device="cpu")
        if not self.is_contiguous():
            raise NotImplementedError(
                "MetaX compat: fill_() on non-contiguous CUDA tensors is not supported. "
                "Call .contiguous() first."
            )
        _metax_copy_to_cuda(self, cpu_t)
        return self

    torch.Tensor.fill_ = _metax_fill_
