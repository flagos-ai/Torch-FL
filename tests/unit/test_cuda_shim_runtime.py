# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate the NVIDIA CUDA shim against its driver and RNG contracts."""

import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch

from native_host_test_utils import torch_fl_source


@pytest.fixture
def shim(monkeypatch):
    path = torch_fl_source("accelerator/nvidia/_cuda_compat.py")
    spec = importlib.util.spec_from_file_location("_nvidia_cuda_shim_test", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_philox_round_trips_full_width_seed_and_offset(shim):
    generator = shim._CudaPhiloxGenerator((1 << 64) - 2)
    state = generator.get_state()
    assert state.dtype == torch.uint8
    assert state.tolist() == [254] + [255] * 7 + [0] * 8

    generator.set_state(torch.tensor([-3, -4], dtype=torch.int64).view(torch.uint8))
    assert generator.initial_seed() == (1 << 64) - 3
    assert generator.get_state().view(torch.int64).tolist() == [-3, -4]
    assert generator.manual_seed(5) is generator
    assert generator.get_state().view(torch.int64).tolist() == [5, 0]
    with pytest.raises(ValueError, match="seed and offset"):
        generator.set_state(torch.zeros(8, dtype=torch.uint8))


def test_default_generators_follow_device_indices_and_keep_state(shim, monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(shim, "_boxing_built", lambda: False)
    monkeypatch.setattr(torch, "initial_seed", lambda: 123)
    generators = shim._CudaDefaultGenerators()
    first, second = generators
    assert first is not second
    assert first.initial_seed() == second.initial_seed() == 123
    assert generators[:] == (first, second)
    assert generators[-1] is second
    first.manual_seed(456)
    assert generators[0].initial_seed() == 456
    with pytest.raises(IndexError, match="out of range"):
        _ = generators[2]

    def unavailable():
        raise RuntimeError("device count unavailable")

    monkeypatch.setattr(torch.cuda, "device_count", unavailable)
    assert len(generators) == 1
    assert generators[-1] is first


@pytest.mark.parametrize(
    "driver_result, expected", [(0, True), (5, False), (None, False)]
)
def test_driver_availability_checks_the_device_count(
    shim, monkeypatch, driver_result, expected
):
    def count(output):
        if driver_result is None:
            raise OSError("device query failed")
        output._obj.value = 2
        return driver_result

    monkeypatch.setattr(
        shim, "_load_libcuda", lambda: SimpleNamespace(cuDeviceGetCount=count)
    )
    assert shim.is_nvidia_cuda_available() is expected
    monkeypatch.setattr(shim, "_load_libcuda", lambda: None)
    assert not shim.is_nvidia_cuda_available()


def test_device_properties_cache_keeps_driver_values_and_defaults(shim, monkeypatch):
    device_queries = []

    def device(output, index):
        device_queries.append(index)
        output._obj.value = index
        return 0 if index < 2 else 1

    def name(output, size, device_handle):
        output.value = b"Test CUDA Device"
        return 0

    def attribute(output, key, device_handle):
        if key == shim._ATTR_CC_MAJOR:
            output._obj.value = 9
            return 0
        return 1

    def memory(output, device_handle):
        if device_handle.value == 1:
            raise OSError("memory query unavailable")
        output._obj.value = 8 << 30
        return 0

    driver = SimpleNamespace(
        cuDeviceGet=device,
        cuDeviceGetName=name,
        cuDeviceGetAttribute=attribute,
        cuDeviceTotalMem_v2=memory,
    )
    monkeypatch.setattr(shim, "_load_libcuda", lambda: driver)

    props = shim._get_props(torch.device("cuda", 0))
    assert props.name == "Test CUDA Device"
    assert props.total_memory == 8 << 30
    assert props.major == 9
    assert props.warp_size == shim._CudaDeviceProperties().warp_size
    assert shim._get_props("cuda:0") is props
    assert shim._get_props(1).total_memory == shim._CudaDeviceProperties().total_memory
    assert shim._get_props(2) == shim._CudaDeviceProperties()
    assert device_queries == [0, 1, 2]


@pytest.mark.parametrize("runtime_status", ["ok", "unavailable", "raises"])
def test_synchronize_falls_back_to_the_driver(shim, monkeypatch, runtime_status):
    calls = []

    def runtime_sync():
        calls.append("runtime")
        if runtime_status == "raises":
            raise OSError("runtime synchronization failed")

    monkeypatch.setattr(
        shim,
        "_load_cudart",
        lambda: (
            None
            if runtime_status == "unavailable"
            else SimpleNamespace(cudaDeviceSynchronize=runtime_sync)
        ),
    )
    monkeypatch.setattr(
        shim,
        "_load_libcuda",
        lambda: SimpleNamespace(cuCtxSynchronize=lambda: calls.append("driver")),
    )
    shim._synchronize()

    expected = {
        "ok": ["runtime"],
        "unavailable": ["driver"],
        "raises": ["runtime", "driver"],
    }
    assert calls == expected[runtime_status]


def test_install_exposes_device_state_and_rng_through_cuda(shim, monkeypatch):
    current = [1]
    calls = []

    class DeviceContext:
        def __init__(self, index):
            self.idx = index

    def count(output):
        output._obj.value = 2
        return 0

    native = SimpleNamespace(
        current_device=lambda: current[0],
        set_device=lambda index: current.__setitem__(0, index),
        memory_allocated=lambda index: index + 100,
        memory_reserved=lambda index: index + 200,
        memory_stats=lambda index: {
            "allocated_bytes": index,
            "peak_allocated_bytes": 14,
        },
        empty_cache=lambda: calls.append("empty"),
        reset_peak_memory_stats=lambda index: calls.append(("reset", index)),
        manual_seed=lambda seed: calls.append(("seed", seed)),
        manual_seed_all=lambda seed: calls.append(("seed_all", seed)),
        _C=SimpleNamespace(_get_native_current_raw_stream=lambda index: index + 300),
    )
    cuda = SimpleNamespace(device=DeviceContext)
    monkeypatch.setattr(
        shim,
        "torch",
        SimpleNamespace(
            cuda=cuda,
            flagos=native,
            _C=SimpleNamespace(),
            initial_seed=lambda: 13,
            device=torch.device,
            tensor=torch.tensor,
            int64=torch.int64,
            uint8=torch.uint8,
        ),
    )
    monkeypatch.setattr(
        shim, "_load_libcuda", lambda: SimpleNamespace(cuDeviceGetCount=count)
    )
    monkeypatch.setattr(shim, "_boxing_built", lambda: False)
    monkeypatch.setattr(shim, "_patch_triton_do_bench", lambda: None)

    assert shim.patch_torch_cuda_for_flagos()
    assert shim.cuda_shim_active()
    assert cuda.is_available() and cuda.device_count() == 2
    assert cuda.device(SimpleNamespace(type="flagos", index=1)).idx == 1
    assert cuda._exchange_device(0) == 1
    assert cuda.current_device() == 0
    assert cuda.memory_allocated("cuda:1") == 101
    assert cuda.memory_reserved("cuda:1") == 201
    assert cuda.memory_stats("cuda:1")["allocated_bytes.all.current"] == 1
    assert cuda.max_memory_allocated(1) == 14
    assert cuda.max_memory_reserved(1) == 0
    assert shim.torch._C._cuda_getCurrentRawStream(1) == 301

    native.manual_seed_all(29)
    native.manual_seed(31)
    assert cuda.default_generators[0].initial_seed() == 31
    assert cuda.default_generators[1].initial_seed() == 29
    state = native.get_rng_state("cuda:1")
    assert state.view(torch.int64).tolist() == [29, 0]
    native.set_rng_state(state, "cuda:0")
    assert cuda.default_generators[0].initial_seed() == 29

    cuda.reset_max_memory_allocated(1)
    cuda.empty_cache()
    assert calls == [("seed_all", 29), ("seed", 31), ("reset", 1), "empty"]
    original_device_count = cuda.device_count
    assert shim.patch_torch_cuda_for_flagos()
    assert cuda.device_count is original_device_count


def test_driver_loader_tries_versioned_library_and_caches_initialized_handle(
    shim, monkeypatch
):
    attempts = []
    initialized = []
    driver = SimpleNamespace(cuInit=initialized.append)

    def load(name):
        attempts.append(name)
        if name == "libcuda.so":
            raise OSError("unversioned driver library is unavailable")
        assert name == "libcuda.so.1"
        return driver

    monkeypatch.setattr(shim.ctypes, "CDLL", load)
    assert shim._load_libcuda() is driver
    assert shim._load_libcuda() is driver
    assert attempts == ["libcuda.so", "libcuda.so.1"]
    assert initialized == [0]


@pytest.mark.parametrize("has_delegate", [False, True])
def test_compatibility_stream_has_a_stable_handle_and_delegates_ordering(
    shim, monkeypatch, has_delegate
):
    calls = []

    class NativeStream:
        def __init__(self, raw):
            self.cuda_stream = raw
            self.stream_id = raw + 100
            self.device_type = 1

        def wait_event(self, event):
            calls.append(("wait_event", event))

        def wait_stream(self, stream):
            calls.append(("wait_stream", stream))

        def query(self):
            return False

    class Event:
        def record(self, stream):
            calls.append(("record", stream))

    current = [NativeStream(42)]
    monkeypatch.setitem(sys.modules, "torch_fl", SimpleNamespace())
    monkeypatch.setattr(
        shim,
        "torch",
        SimpleNamespace(
            _C=SimpleNamespace(_cuda_getCurrentStream=object())
            if has_delegate
            else SimpleNamespace(),
            cuda=SimpleNamespace(Stream=NativeStream, Event=Event),
            flagos=SimpleNamespace(current_stream=lambda index: current[0]),
            device=torch.device,
        ),
    )
    monkeypatch.setattr(shim, "_synchronize", lambda: calls.append("synchronize"))
    stream = shim._StreamShim(1)
    saved = current[0]
    current[0] = NativeStream(77)
    other = shim._StreamShim(1)
    assert stream.device == torch.device("cuda", 1)
    assert stream.device_type == 1
    if has_delegate:
        assert stream.handle == 42 and stream.stream_id == 142
        assert other.handle == 77 and other.stream_id == 177
        event = stream.record_event()
        stream.wait_event(event)
        stream.wait_stream(other)
        assert not stream.query()
        assert calls == [
            ("record", saved),
            ("wait_event", event),
            ("wait_stream", other),
        ]
    else:
        assert stream.handle == stream.stream_id == 0
        assert stream.query()
        with pytest.raises(RuntimeError, match="cannot record an event"):
            stream.record_event()
        assert stream.wait_event(Event()) is None
        assert stream.wait_stream(other) is None
        assert calls == []
    stream.synchronize()
    assert calls[-1] == "synchronize"
