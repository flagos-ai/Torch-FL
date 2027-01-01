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

"""torch.cuda + RNG compatibility for Hygon DCU (DTK).

DCU uses DTK's hipified libtorch.  Its CUDA kernels therefore consume the
CUDA-shaped generators exposed by ``torch.cuda.default_generators``, while the
PrivateUse1 device module created by torch_fl owns a separate generator set.
Keep the public ``torch.flagos`` seed/state API synchronized with the generators
that the kernels actually consume.

Two entry points:

``install_dcu_rng_bridge()``
    Points ``torch.flagos``'s seed/state API at ``torch.cuda``'s generators.
    Correct on its own when DTK's own torch wheel is in front, because there
    ``torch.cuda`` is fully functional.

``patch_torch_cuda_for_dcu()``
    Needed for a decoupled DCU wheel, where the Python-visible ``torch.cuda`` API
    comes from the official ``torch+cpu`` wheel and reports
    ``is_available() == False``: its ``libtorch_python.so`` was compiled without
    CUDA, so ``torch._C._cuda_*`` does not exist and ``_lazy_init()`` raises
    "Torch not compiled with CUDA enabled".  The *kernels* are fine -- they live
    in DTK's ``libtorch_hip.so`` under the CUDA dispatch key, which the boxing
    path reaches through C++ without going near ``torch.cuda``.  What breaks is
    everything that asks Python whether a CUDA device exists: triton's hcu
    backend (``is_active()``: ``torch.cuda.is_available() and torch.version.hip
    is not None``), hence all of FlagGems, and inductor's device-property probes.
    This shim answers those questions from the flagos runtime and the HIP driver
    instead, mirroring ``metax/_metax_compat.py`` and ``cuda/_cuda_compat.py``.
"""

import ctypes
import importlib.metadata
import glob
import os
from dataclasses import dataclass, field

from torch_fl import _env

_patched = False
_cuda_patched = False
_hip = None
_props_cache = {}
_cuda_generators = {}

# HIP driver candidates, in DTK's own preference order. libgalaxyhip.so.5 is what
# DTK's libtorch_hip.so links against (measured DT_NEEDED); the amdhip64 name is
# the upstream ROCm spelling and exists on some DTK layouts.
_HIP_LIBS = ("libgalaxyhip.so.5", "libamdhip64.so", "libamdhip64.so.6")

# hipDeviceAttribute_t values from
# /opt/dtk/hip/include/hip/hip_runtime_defines.h. Passing the id rather than
# parsing hipDeviceProp_t keeps this independent of the struct layout, which is
# not stable across DTK releases. Verified against DTK 2604's own
# torch.cuda.get_device_properties(0) on a BW card: every value below matches.
_ATTR_MAX_SHARED_MEMORY_PER_BLOCK = 25
_ATTR_WARP_SIZE = 27
_ATTR_MAX_REGISTERS_PER_BLOCK = 28
_ATTR_MULTIPROCESSOR_COUNT = 32
_ATTR_L2_CACHE_SIZE = 34
_ATTR_MAX_THREADS_PER_MULTIPROCESSOR = 35
_ATTR_COMPUTE_CAPABILITY_MAJOR = 36
_ATTR_COMPUTE_CAPABILITY_MINOR = 37
_ATTR_IS_MULTI_GPU_BOARD = 41
_ATTR_INTEGRATED = 42
_ATTR_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR = 10002  # AmdSpecificBegin + 2


def _device_index(device) -> int:
    import torch

    if isinstance(device, torch.device):
        return 0 if device.index is None else device.index
    if isinstance(device, str):
        return int(device.rsplit(":", 1)[1]) if ":" in device else 0
    if device is None:
        return 0
    return int(device)


def _resolve_rng_device_index(device, current_device_fn, device_count_fn) -> int:
    """Resolve and bounds-check a flagos RNG device argument."""
    import torch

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


def _load_hip():
    """The HIP driver, for device queries torch.cuda cannot answer here."""
    global _hip
    if _hip is not None:
        return _hip
    for name in _HIP_LIBS:
        try:
            _hip = ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
            return _hip
        except OSError:
            continue
    return None


def _hip_attribute(hip, attr, device_index, default=0):
    value = ctypes.c_int()
    try:
        if hip.hipDeviceGetAttribute(ctypes.byref(value), attr, device_index) != 0:
            return default
    except (AttributeError, OSError):
        return default
    return value.value


def _hip_device_name(hip, device_index):
    buf = ctypes.create_string_buffer(256)
    try:
        if hip.hipDeviceGetName(buf, 256, device_index) != 0:
            return ""
    except (AttributeError, OSError):
        return ""
    return buf.value.decode("utf-8", "replace")


def _hip_gcn_arch_name(hip, device_index):
    """The gfx target string, e.g. "gfx936:sramecc+:xnack-".

    hipDeviceGetAttribute(hipDeviceAttributeGcnArchName) returns hipErrorInvalidValue
    on DTK 2604, so read it out of the hipDeviceProp_t blob instead. We do not
    know the struct layout (it changes between DTK releases and the field is not
    at a fixed offset), but the value is a NUL-terminated "gfx*" string inside an
    over-allocated buffer, so a regex over the raw bytes finds it safely. Used
    only as a cache-key/target string, so a miss is not fatal.
    """
    import re

    buf = ctypes.create_string_buffer(8192)
    try:
        if hip.hipGetDeviceProperties(buf, device_index) != 0:
            return ""
    except (AttributeError, OSError):
        return ""
    match = re.search(rb"gfx[0-9a-zA-Z:+\-]*", bytes(buf))
    return match.group(0).decode("ascii", "replace") if match else ""


def _hip_total_memory(hip, device_index):
    total = ctypes.c_size_t()
    try:
        # Inductor probes every visible device while warming the caller's stream.
        if hip.hipDeviceTotalMem(ctypes.byref(total), device_index) != 0:
            return 0
    except (AttributeError, OSError):
        return 0
    return total.value


def _hip_is_stream_capturing(hip, raw_stream: int) -> bool:
    """Query ``hipStreamIsCapturing`` on ``raw_stream`` without raising.

    ``hipStreamCaptureStatusNone`` is 0; ``Active`` (1) and ``Invalidated`` (2)
    report an active capture sequence. Returns ``False`` when no driver is
    loaded or when the stream is not capturing.
    """
    if hip is None:
        return False
    status = ctypes.c_int(0)
    try:
        if (
            hip.hipStreamIsCapturing(ctypes.c_void_p(raw_stream), ctypes.byref(status))
            != 0
        ):
            return False
    except (AttributeError, OSError):
        return False
    return status.value != 0


def _is_native_c_capture_binding(obj) -> bool:
    """True only for a genuine C++ ``torch._C._cuda_isCurrentStreamCapturing`` builtin."""
    import types

    return (
        isinstance(obj, types.BuiltinFunctionType)
        and getattr(obj, "__module__", None) == "torch._C"
    )


def _bind_cuda_stream_capture_query(torch_mod, query_fn) -> None:
    """Install ``query_fn`` across ``torch.cuda``, ``torch.cuda.graphs``, and ``torch._C``."""
    import importlib

    try:
        importlib.import_module("torch.cuda.graphs")
    except Exception:
        pass
    torch_mod.cuda.is_current_stream_capturing = query_fn
    graphs_mod = getattr(torch_mod.cuda, "graphs", None)
    if graphs_mod is not None:
        graphs_mod.is_current_stream_capturing = query_fn
        if not _is_native_c_capture_binding(
            getattr(graphs_mod, "_cuda_isCurrentStreamCapturing", None)
        ):
            graphs_mod._cuda_isCurrentStreamCapturing = query_fn
    if not _is_native_c_capture_binding(
        getattr(torch_mod._C, "_cuda_isCurrentStreamCapturing", None)
    ):
        try:
            torch_mod._C._cuda_isCurrentStreamCapturing = query_fn
        except Exception:
            pass


@dataclass
class _DcuDeviceProperties:
    """torch.cuda._CudaDeviceProperties stand-in, filled from the HIP driver.

    Field set follows metax/_metax_compat.py: inductor and FlagGems read these to
    size Triton launch grids, pick autotune configs and build cache keys, so the
    values have to be the device's real ones rather than CUDA-shaped guesses (a
    zero L2_cache_size, for instance, gives inductor's benchmark path an empty
    flush buffer).
    """

    name: str = ""
    major: int = 9
    minor: int = 3
    total_memory: int = 0
    multi_processor_count: int = 0
    warp_size: int = 64
    L2_cache_size: int = 0
    max_threads_per_multi_processor: int = 2560
    # Inductor's coordinate-descent tuner (`get_max_numwarps`) reads this off
    # `torch.cuda.get_device_properties()` under `mode="max-autotune"`. Every
    # Hygon/ROCm wavefront architecture caps one workgroup at 1024 threads.
    max_threads_per_block: int = 1024
    regs_per_multiprocessor: int = 196608
    shared_memory_per_block: int = 65536
    shared_memory_per_block_optin: int = 65536
    shared_memory_per_multiprocessor: int = 65536
    is_integrated: bool = False
    is_multi_gpu_board: bool = False
    # Inductor's cache fingerprint (codecache.py CacheBase.get_system) reads
    # gcnArchName whenever torch.version.cuda is None -- upstream only reaches
    # that branch on ROCm, where the attribute exists. Without it every
    # compile_fx dies with AttributeError while hashing the graph.
    gcnArchName: str = ""
    uuid: str = field(default="")


def _query_device_properties(device_index):
    hip = _load_hip()
    if hip is None:
        # No driver reachable: return CUDA-shaped defaults rather than failing, so
        # a properties probe cannot take down an otherwise working process.
        return _DcuDeviceProperties(name=f"Hygon DCU {device_index}")

    name = _hip_device_name(hip, device_index) or f"Hygon DCU {device_index}"
    arch = _hip_gcn_arch_name(hip, device_index) or name
    props = _DcuDeviceProperties(name=name, gcnArchName=arch)
    props.major = _hip_attribute(
        hip, _ATTR_COMPUTE_CAPABILITY_MAJOR, device_index, props.major
    )
    props.minor = _hip_attribute(
        hip, _ATTR_COMPUTE_CAPABILITY_MINOR, device_index, props.minor
    )
    props.total_memory = _hip_total_memory(hip, device_index)
    props.multi_processor_count = _hip_attribute(
        hip, _ATTR_MULTIPROCESSOR_COUNT, device_index, props.multi_processor_count
    )
    props.warp_size = _hip_attribute(
        hip, _ATTR_WARP_SIZE, device_index, props.warp_size
    )
    props.L2_cache_size = _hip_attribute(
        hip, _ATTR_L2_CACHE_SIZE, device_index, props.L2_cache_size
    )
    props.max_threads_per_multi_processor = _hip_attribute(
        hip,
        _ATTR_MAX_THREADS_PER_MULTIPROCESSOR,
        device_index,
        props.max_threads_per_multi_processor,
    )
    props.regs_per_multiprocessor = _hip_attribute(
        hip,
        _ATTR_MAX_REGISTERS_PER_BLOCK,
        device_index,
        props.regs_per_multiprocessor,
    )
    shared = _hip_attribute(
        hip,
        _ATTR_MAX_SHARED_MEMORY_PER_BLOCK,
        device_index,
        props.shared_memory_per_block,
    )
    props.shared_memory_per_block = shared
    props.shared_memory_per_block_optin = shared
    props.shared_memory_per_multiprocessor = _hip_attribute(
        hip,
        _ATTR_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
        device_index,
        shared,
    )
    props.is_multi_gpu_board = bool(
        _hip_attribute(hip, _ATTR_IS_MULTI_GPU_BOARD, device_index, 0)
    )
    props.is_integrated = bool(_hip_attribute(hip, _ATTR_INTEGRATED, device_index, 0))
    return props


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
    """list-like stand-in for ``torch.cuda.default_generators``.

    Upstream declares it as a *tuple*, so callers may iterate, slice or wrap it in
    ``list()``. Bounds-checking ``__getitem__`` is what makes that safe: with no
    ``__iter__``, Python falls back to calling ``__getitem__(0, 1, 2, ...)`` until
    IndexError, so an unchecked index turns ``for g in default_generators`` into
    an infinite loop allocating a generator per step.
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
        import torch

        try:
            return max(torch.flagos.device_count(), 1)
        except Exception:
            return 1


class _DcuStreamShim:
    """Stream stand-in exposing the ``torch.cuda.Stream`` surface on DCU.

    Native builds read the device runtime's queue; boxing uses the null queue.
    Triton's GPUDriver reads ``.cuda_stream`` or
    ``torch._C._cuda_getCurrentRawStream(idx)``, while ``torch.cuda.stream(...)``
    (``StreamContext``) and ``torch_fl.flagos.Stream`` read ``.device``,
    ``.stream_id``, ``.handle``, ``.device_type``, and the event/wait methods.
    """

    def __init__(self, index=0, handle=0):
        self.cuda_stream = handle
        self.device_index = index

    @property
    def device(self):
        import torch

        return torch.device("cuda", self.device_index)

    @property
    def stream_id(self):
        return self.cuda_stream

    @property
    def handle(self):
        return self.cuda_stream

    @property
    def device_type(self):
        # DeviceType::CUDA, matching torch.cuda.Stream on CUDA-ABI shims.
        return 1

    def synchronize(self):
        import torch

        if self.cuda_stream != 0:
            hip = _load_hip()
            if hip is not None:
                try:
                    if hip.hipStreamSynchronize(ctypes.c_void_p(self.cuda_stream)) == 0:
                        return
                except (AttributeError, OSError):
                    pass
        torch.flagos.synchronize(self.device_index)

    def record_event(self, event=None):
        import torch

        if event is None:
            event = torch.cuda.Event()
        event.record(self)
        return event

    def wait_event(self, event):
        if event is None:
            return None
        return event.wait(self)

    def wait_stream(self, other):
        if other is None:
            return None
        return self.wait_event(other.record_event())

    def query(self):
        if self.cuda_stream != 0:
            hip = _load_hip()
            if hip is not None:
                try:
                    return hip.hipStreamQuery(ctypes.c_void_p(self.cuda_stream)) == 0
                except (AttributeError, OSError):
                    pass
        return True

    def __eq__(self, other):
        if not hasattr(other, "cuda_stream") or not hasattr(other, "device_index"):
            return NotImplemented
        return (
            self.device_index == other.device_index
            and self.cuda_stream == other.cuda_stream
        )


def is_dcu_available() -> bool:
    """True when a DCU device is reachable through the flagos runtime."""
    import torch

    try:
        return torch.flagos.device_count() > 0
    except Exception:
        return False


def _dtk_hip_lib_path():
    """Path of the DTK ``libtorch_hip.so`` this process mapped, or None."""
    try:
        with open("/proc/self/maps", encoding="utf-8") as handle:
            for line in handle:
                fields = line.split()
                if len(fields) >= 6 and fields[-1].endswith("/libtorch_hip.so"):
                    return fields[-1]
    except OSError:
        pass
    return None


def _dtk_flash_attn_lib():
    """The flash-attn library DTK's CUTLASS adapter would dlopen, if present.

    Mirrors ``get_so_path()`` in DTK's ``cutlassfa_adapter.h``: ``FA_SO_PATH``
    wins, otherwise ``flash_attn_2_cuda*.so`` is looked up three directories
    above the library that carries the adapter, which for DTK's
    ``torch/lib/libtorch_hip.so`` means the parent of the ``torch`` package.
    The adapter's own ``dlopen`` is a hard ``TORCH_CHECK`` rather than a
    decline, so a stack without this file must not enable the fused backends.
    """
    explicit = os.environ.get("FA_SO_PATH")
    if explicit:
        return explicit if os.path.exists(explicit) else None

    hip_lib = _dtk_hip_lib_path()
    if not hip_lib:
        return None
    root = os.path.dirname(os.path.dirname(os.path.dirname(hip_lib)))
    matches = sorted(glob.glob(os.path.join(root, "flash_attn_2_cuda*.so")))
    return matches[0] if matches else None


def _prefer_dtk_cutlass_flash():
    """Point DTK's SDPA selector at its CUTLASS flash adapter.

    Returns True when the ROCm FA backend was written. ``at::ROCmFABackend`` is
    DTK's to define and it does not match upstream's: DTK's is
    ``{Default, Cutlass, AOTriton, Ck}`` while upstream's is
    ``{Default, AOTriton, Ck}``. The member lives on the ``at::Context``
    singleton, which the official CPU wheel constructs here, so what DTK's
    hipified ``flash_api.h`` compares against is DTK's ordinal -- the literal 1,
    which upstream's enum happens to spell ``AOTriton``. Resolve by ordinal when
    the binding is upstream's, and by name when it is DTK's own (legacy
    vendor-core mode, where the name means what DTK's headers mean by it).
    """
    import torch

    setter = getattr(torch._C, "_set_rocm_fa_preferred_backend", None)
    enum = getattr(torch._C, "_ROCmFABackend", None)
    if setter is None or enum is None:
        return False
    _CUTLASS_ORDINAL = 1
    value = getattr(enum, "Cutlass", None)
    if value is None:
        try:
            value = enum(_CUTLASS_ORDINAL)
        except ValueError:
            return False
    try:
        setter(value)
    except Exception:
        return False
    return True


def _configure_dcu_sdpa_backends(*, flaggems_flash=False):
    """Select which SDPA backends the boxed composite may use.

    Called from ``patch_torch_cuda_for_dcu()``; see the comment there for the
    measurement behind the choice.
    """
    import torch

    enabled = _env.flag("FLAGOS_DCU_SDPA_FLASH", default=True)
    if enabled:
        fused = _dtk_flash_attn_lib() is not None and _prefer_dtk_cutlass_flash()
    else:
        fused = False
    try:
        # The FlagGems forward kernel is independent of DTK's CUTLASS adapter.
        torch.backends.cuda.enable_flash_sdp(fused or (enabled and flaggems_flash))
        # Not compiled in DTK at all: "USE_MEM_EFF_ATTENTION was not enabled for
        # build." Leaving it on costs a warning and nothing else, but the
        # selector is easier to reason about with only the working backends on.
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        # Kept as the fallback for every shape and dtype flash declines; with a
        # single fused backend available this is what makes the choice robust.
        torch.backends.cuda.enable_math_sdp(True)
    except Exception:
        pass


def _patch_benchmark_cache():
    """Keep FlagTree's HCU autotuning buffer on the current FlagOS device."""
    try:
        from triton.backends.hcu.driver import HIPDriver
    except ImportError:
        return

    import torch

    def get_empty_cache_for_benchmark(self):
        # Match FlagTree's 256 MiB int32 buffer without requiring CUDA ATen.
        return torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="flagos")

    HIPDriver.get_empty_cache_for_benchmark = get_empty_cache_for_benchmark


def needs_buffer_ops_workaround(hip_version):
    """DTK 2604 clang rejects FlagTree's llvm.amdgcn.make.buffer.rsrc signature."""
    if hip_version != "6.3.26113":
        return False
    try:
        return importlib.metadata.version("flagtree") == "0.8.0+hcu3.6"
    except importlib.metadata.PackageNotFoundError:
        return False


def patch_torch_cuda_for_dcu(*, flaggems_flash=False) -> bool:
    """Make the official wheel's ``torch.cuda`` usable on DCU.

    Idempotent. Returns False when no DCU device is reachable, or when a real DTK
    torch is in front (``torch.cuda.is_available()`` already True), in which case
    the native implementation is strictly better and must not be shadowed.

    Must be called before FlagGems / triton import anything that captures
    ``torch.cuda`` attributes, which is why ``configure_vendor()``
    in ``torch_fl/__init__.py`` calls it ahead of ``install_dcu_rng_bridge()``.
    """
    global _cuda_patched
    if _cuda_patched:
        return True

    import torch

    try:
        if torch.cuda.is_available():
            return False  # a real DTK torch: leave its native torch.cuda alone.
    except Exception:
        pass

    if not is_dcu_available():
        return False

    def _device_index(device=None):
        # An unindexed device follows the live guard, even when the same
        # descriptor is reused across devices during Native Host warmup.
        if isinstance(device, torch.device):
            device = device.index
        elif isinstance(device, str):
            device = device.rpartition(":")[2] if ":" in device else None
        return _current_device() if device is None else int(device)

    def _current_device():
        try:
            return torch.flagos.current_device()
        except Exception:
            return 0

    def _get_device_properties(device=None):
        idx = _device_index(device)
        if idx not in _props_cache:
            _props_cache[idx] = _query_device_properties(idx)
        return _props_cache[idx]

    torch.cuda.get_device_properties = _get_device_properties
    torch.cuda.get_device_name = lambda device=None: _get_device_properties(device).name
    torch.cuda.get_device_capability = lambda device=None: (
        _get_device_properties(device).major,
        _get_device_properties(device).minor,
    )

    # Availability. The +cpu wheel's torch.cuda.is_available() is False and
    # _lazy_init() raises AssertionError("Torch not compiled with CUDA enabled"),
    # which is what triton's hcu is_active() and torch.cuda.init() trip over. The
    # compute itself never needs these -- it goes through the C++ boxing path into
    # DTK's CUDA-key kernels.
    torch.cuda.is_available = lambda: True

    # The CPU wheel leaves torch.cuda.Event as a dummy base class. Triton's
    # autotuner constructs Event(enable_timing=True) while selecting a kernel,
    # so merely making is_available() true is not enough: construction otherwise
    # raises "Tried to instantiate dummy base class Event". flagos.Event provides
    # the host-timed fallback when no native CUDA event is available (and uses the
    # native event in legacy DTK mode), so expose it through the CUDA namespace.
    flagos_mod = getattr(torch, "flagos", None)
    flagos_event = getattr(flagos_mod, "Event", None)
    if flagos_event is not None:
        torch.cuda.Event = flagos_event
    flagos_stream = getattr(flagos_mod, "Stream", None)
    if flagos_stream is not None:
        torch.cuda.Stream = flagos_stream
    torch.cuda._lazy_init = lambda: None
    torch.cuda.device_count = lambda: max(torch.flagos.device_count(), 1)
    if hasattr(torch.cuda, "_initialized"):
        torch.cuda._initialized = True
    if hasattr(torch.cuda, "_queued_calls"):
        torch.cuda._queued_calls.clear()

    # Accept flagos/privateuseone torch.device objects in torch.cuda.device(...),
    # which StreamContext enters when switching to a flagos-typed guard stream.
    _orig_device_ctx_init = torch.cuda.device.__init__

    def _patched_device_ctx_init(self, device):
        if hasattr(device, "type") and hasattr(device, "index"):
            if device.type in ("privateuseone", "flagos"):
                device = 0 if device.index is None else device.index
        try:
            return _orig_device_ctx_init(self, device)
        except Exception:
            self.idx = _device_index(device)
            self.prev_idx = -1

    torch.cuda.device.__init__ = _patched_device_ctx_init

    # Route set_device/current_device to the flagos runtime. Stock
    # torch.cuda.set_device calls torch._C._cuda_setDevice, which does not exist
    # on the CPU wheel; without this, torch.cuda.set_device(rank) either raises or
    # silently leaves the DTK runtime on device 0 while the tensors live on device
    # r -- the failure mode measured on MetaX as FlagCX "invalid resource handle".
    _orig_cuda_set_device = getattr(torch._C, "_cuda_setDevice", None)

    def _set_device(device):
        idx = _device_index(device)
        if _orig_cuda_set_device is not None:
            try:
                _orig_cuda_set_device(idx)  # keep torch's own counter aligned
            except Exception:
                pass
        try:
            torch.flagos.set_device(idx)
        except Exception:
            pass

    torch.cuda.set_device = _set_device
    torch.cuda.current_device = _current_device
    torch.cuda.synchronize = lambda device=None: torch.flagos.synchronize(device)

    def _exchange_device(idx):
        if idx < 0:
            return -1
        prev = _current_device()
        _set_device(idx)
        return prev

    torch.cuda._exchange_device = _exchange_device
    torch.cuda._maybe_exchange_device = _exchange_device

    core = getattr(torch.flagos, "_C", None)
    current_stream = getattr(core, "_get_native_current_raw_stream", lambda index: 0)
    default_stream = getattr(core, "_get_native_default_raw_stream", lambda index: 0)

    def _stream_view(device, get_handle):
        index = _device_index(device)
        return _DcuStreamShim(index, get_handle(index))

    torch.cuda.current_stream = lambda device=None: _stream_view(device, current_stream)
    torch.cuda.default_stream = lambda device=None: _stream_view(device, default_stream)

    if not hasattr(torch._C, "_cuda_setStream"):
        # CPU wheels omit torch._C._cuda_setStream, which StreamContext calls on
        # entry and exit via torch.cuda.set_stream / _set_stream_by_id. Route
        # non-null handles through the flagos stream registry so `with
        # torch.cuda.stream(s):` genuinely switches and restores the DCU queue.
        def _set_stream_by_id(stream_id=0, device_index=0, device_type=1):
            del device_type
            if not stream_id:
                return
            streams_mod = getattr(getattr(torch, "flagos", None), "_streams", None)
            if streams_mod is None:
                return
            try:
                cur = streams_mod.current_stream(device_index)
                flagos_dev_type = getattr(cur, "device_type", None)
                if isinstance(flagos_dev_type, int):
                    streams_mod.set_stream_by_id(
                        stream_id, device_index, flagos_dev_type
                    )
            except Exception:
                pass

        def _set_stream(stream):
            if stream is None:
                return
            streams_mod = getattr(getattr(torch, "flagos", None), "_streams", None)
            dev = getattr(stream, "device", None)
            if streams_mod is not None and getattr(dev, "type", None) in (
                "flagos",
                "privateuseone",
            ):
                try:
                    streams_mod.set_stream(stream)
                    return
                except Exception:
                    pass
            _set_stream_by_id(
                stream_id=getattr(
                    stream, "stream_id", getattr(stream, "cuda_stream", 0)
                ),
                device_index=getattr(stream, "device_index", _current_device()),
                device_type=getattr(stream, "device_type", 1),
            )

        torch.cuda._set_stream_by_id = _set_stream_by_id
        torch.cuda.set_stream = _set_stream

    # Both Triton entry points resolve the same current queue.
    try:
        torch._C._cuda_getCurrentRawStream = lambda idx=None: current_stream(
            _current_device() if idx is None else idx
        )
    except Exception:
        pass

    # Stream-capture query (issue #661). On the +cpu wheel,
    # torch.cuda.is_current_stream_capturing() calls the dummy base class
    # _cuda_isCurrentStreamCapturing and raises RuntimeError inside callers such
    # as SyncBatchNorm.forward. Answer from hipStreamIsCapturing when the flagos
    # runtime has initialized a context, and False before any context exists.
    flagos_capture_mod = getattr(torch, "flagos", None)

    def _is_current_stream_capturing() -> bool:
        if flagos_capture_mod is not None:
            is_init = getattr(flagos_capture_mod, "is_initialized", None)
            if callable(is_init) and not is_init():
                return False
        try:
            raw = current_stream(_current_device())
        except Exception:
            return False
        return _hip_is_stream_capturing(_load_hip(), raw)

    _bind_cuda_stream_capture_query(torch, _is_current_stream_capturing)
    if flagos_capture_mod is not None and not hasattr(
        flagos_capture_mod, "is_current_stream_capturing"
    ):
        flagos_capture_mod.is_current_stream_capturing = _is_current_stream_capturing

    # Memory queries. Every torch.cuda.memory_* entry point, plus empty_cache and
    # the peak resets, reaches torch._C._cuda_*/_cuda_memoryStats, none of which
    # the CPU wheel builds -- they live in libtorch_cuda. flagos owns a caching
    # allocator over the same DTK pool, so route the CUDA names there. Without
    # this, diffusers' empty_device_cache() -- called at the end of every
    # _load_pretrained_model -- raises AttributeError on the first
    # from_pretrained, before any model work happens.
    flagos_mod = getattr(torch, "flagos", None)
    if flagos_mod is not None and hasattr(flagos_mod, "memory_stats"):
        torch.cuda.memory_allocated = lambda device=None: flagos_mod.memory_allocated(
            _device_index(device)
        )
        torch.cuda.memory_reserved = lambda device=None: flagos_mod.memory_reserved(
            _device_index(device)
        )

        def _memory_stats(device=None):
            """flagos stats under the nested keys torch.cuda callers expect.

            flagos reports flat names (``peak_allocated_bytes``); torch.cuda's
            schema is ``allocated_bytes.all.peak``. Emit both so either style of
            lookup resolves.
            """
            stats = dict(flagos_mod.memory_stats(_device_index(device)))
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
        torch.cuda.empty_cache = flagos_mod.empty_cache
        torch.cuda.reset_peak_memory_stats = lambda device=None: (
            flagos_mod.reset_peak_memory_stats(_device_index(device))
        )
        torch.cuda.reset_max_memory_allocated = torch.cuda.reset_peak_memory_stats

    # SDPA fused backends. aten's composite scaled_dot_product_attention picks a
    # backend through DTK's own selector (at::cuda::_fused_sdp_choice, reached by
    # the boxing path in csrc/aten/sdp_choice_stub.cc), and the only fused leaf
    # DTK compiled is its CUTLASS flash adapter. DTK's hipified flash_api.h
    # reaches that adapter only when
    # at::globalContext().getROCmFAPreferredBackend() == at::ROCmFABackend::Cutlass,
    # and the member belongs to the Context singleton -- which on a decoupled
    # wheel the *official* libtorch_cpu.so constructs, without DTK's enum, so it
    # initialises to Default. Every fused call then lands in the aotriton branch
    # DTK did not compile:
    #   RuntimeError: Non't compile aotrition fa, please compile aotriton fa
    # Writing DTK's ordinal for Cutlass into that one member is the whole fix.
    #
    # Measured on DTK 2604 / torch 2.10.0, flagos:7, bf16 (1, 24, 12576, 128) --
    # the shape Qwen-Image's 1664x928 pass runs:
    #   math            102.1 ms/iter    33,865 MiB
    #   CUTLASS flash     6.1 ms/iter       463 MiB
    # with max|diff| 4.9e-4 against max|ref| 0.109, i.e. bf16 rounding. Peak VRAM
    # is the card's own figure, sampled off the device with rocm-smi: the
    # allocator's reserved/peak counters do not cover everything mapped there.
    #
    # torch.backends.cuda.is_flash_attention_available() and
    # torch._C._can_use_flash_attention() both answer False here and are not part
    # of the decision -- they are the official wheel's CPU-only bindings, while
    # the selector inside the composite is DTK's. Both were observed False in the
    # same process that ran the CUTLASS adapter and warned from
    # cutlassfa_adapter.h, so neither is worth patching.
    #
    # FlagGems can serve FP32 on a stack without DTK's flash-attn library.
    _configure_dcu_sdpa_backends(flaggems_flash=flaggems_flash)

    # Seeding. With is_available()=True, torch.manual_seed() now calls
    # torch.cuda.manual_seed_all(), which walks torch.cuda.default_generators --
    # an empty tuple on the CPU wheel, so IndexError. Install real per-device CUDA
    # generators (16-byte philox state, exactly what FlagGems unpacks) and route
    # CUDA seeding to them.
    def _manual_seed_all(seed):
        seed = int(seed)
        for i in range(torch.flagos.device_count()):
            try:
                _get_cuda_generator(i).manual_seed(seed)
            except Exception:
                pass

    def _manual_seed(seed):
        seed = int(seed)
        count = torch.flagos.device_count()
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

    _patch_benchmark_cache()
    _cuda_patched = True
    return True


def install_dcu_rng_bridge() -> bool:
    """Make ``torch.flagos`` expose DTK's real CUDA RNG streams.

    The PrivateUse1 generator remains available for explicit ``flagos``
    generators, but generator-less DCU kernels use the CUDA generator injected
    by the boxing/codegen path.  Delegating state and seeding here makes both
    paths observe one public stream without replacing DTK's CUDA generator
    collection or its native ``torch.cuda`` methods.
    """
    global _patched
    if _patched:
        return True

    import torch

    from torch_fl import flagos

    generators = getattr(torch.cuda, "default_generators", None)
    if generators is None:
        return False
    try:
        if len(generators) == 0:
            # Native path (a DTK torch in front): torch.cuda.init() populates the
            # collection. Decoupled path: patch_torch_cuda_for_dcu() already
            # replaced it with _CudaDefaultGenerators, whose len() is the device
            # count, so this branch is not reached -- and torch.cuda.init() would
            # be a no-op there anyway.
            torch.cuda.init()
            generators = torch.cuda.default_generators
    except (AssertionError, AttributeError, RuntimeError, TypeError):
        return False
    if len(generators) == 0:
        return False

    native_manual_seed = flagos.manual_seed
    native_manual_seed_all = flagos.manual_seed_all

    def manual_seed(seed):
        seed = int(seed)
        native_manual_seed(seed)
        torch.cuda.manual_seed(seed)

    def manual_seed_all(seed):
        seed = int(seed)
        native_manual_seed_all(seed)
        torch.cuda.manual_seed_all(seed)

    def _rng_current_device():
        try:
            cur = flagos.current_device()
        except Exception:
            return 0
        return cur if cur >= 0 else 0

    def get_rng_state(device="flagos"):
        idx = _resolve_rng_device_index(
            device, _rng_current_device, lambda: len(generators)
        )
        return generators[idx].get_state()

    def set_rng_state(state, device="flagos"):
        idx = _resolve_rng_device_index(
            device, _rng_current_device, lambda: len(generators)
        )
        generators[idx].set_state(state)

    # Keep the native PrivateUse1 seed bookkeeping in sync while exposing the
    # state object that the actual DCU CUDA kernels consume.
    flagos.manual_seed = manual_seed
    flagos.manual_seed_all = manual_seed_all
    flagos.get_rng_state = get_rng_state
    flagos.set_rng_state = set_rng_state
    flagos.default_generators = generators

    _patched = True
    return True
