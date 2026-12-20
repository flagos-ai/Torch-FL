# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ctypes
import ctypes.util
from functools import cache

import pytest
import torch

import torch_fl  # noqa: F401
from torch_fl._platform import build_info

DEVICE = torch.device("flagos:0")
_STREAM_NON_BLOCKING = 1


pytestmark = pytest.mark.skipif(
    not build_info().uses_nvidia_sdk or not torch.flagos.is_available(),
    reason="requires NVIDIA SDK Native Host with a flagos device",
)


def _raw(stream):
    return int(stream.stream_id)


@cache
def _cuda_stream_get_flags():
    paths = []
    try:
        with open("/proc/self/maps", encoding="utf-8") as maps:
            for line in maps:
                path = line.split(maxsplit=5)[-1].strip()
                if path.startswith("/") and "libcudart.so" in path:
                    paths.append(path)
    except OSError:
        pass
    found = ctypes.util.find_library("cudart")
    if found:
        paths.append(found)
    paths += ["libcudart.so.13", "libcudart.so.12", "libcudart.so"]
    for path in dict.fromkeys(paths):
        try:
            lib = ctypes.CDLL(path)
            fn = lib.cudaStreamGetFlags
        except (OSError, AttributeError):
            continue
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
        fn.restype = ctypes.c_int
        return lib, fn
    return None


def _flags(loaded, handle):
    _, fn = loaded
    flags = ctypes.c_uint()
    with torch.flagos.device(0):
        error = fn(ctypes.c_void_p(handle), ctypes.byref(flags))
    assert error == 0
    return flags.value


def test_public_streams_are_new_independent_and_nonblocking():
    with torch.flagos.device(0):
        current = torch.flagos.current_stream(DEVICE)
        stream = torch.flagos.Stream()
        high = torch.flagos.Stream(priority=-1)
        loaded = _cuda_stream_get_flags()
        for candidate in (stream, high):
            assert isinstance(candidate, torch.Stream)
            assert candidate.device == DEVICE
            if loaded is not None:
                assert _flags(loaded, _raw(candidate)) & _STREAM_NON_BLOCKING
        assert len({_raw(current), _raw(stream), _raw(high)}) == 3
        assert _raw(torch.flagos.current_stream(DEVICE)) == _raw(current)


def test_sdk_synchronize_reports_the_timed_kernel_failure(monkeypatch):
    from torch_fl.accelerator.nvidia import _cuda_compat

    def failed(device=None):
        assert device is None
        raise RuntimeError("simulated device synchronization failure")

    monkeypatch.setattr(torch.flagos, "synchronize", failed)
    with pytest.raises(RuntimeError, match="simulated device synchronization failure"):
        _cuda_compat._synchronize()


def test_sdk_synchronize_restores_device(monkeypatch):
    from torch_fl.accelerator.nvidia import _cuda_compat

    if torch.flagos.device_count() < 2:
        pytest.skip("requires two GPUs")
    seen = []
    sync = torch.flagos._C._synchronize

    def record():
        seen.append(torch.flagos.current_device())
        sync()

    monkeypatch.setattr(torch.flagos._C, "_synchronize", record)
    with torch.flagos.device(1):
        _cuda_compat._synchronize("cuda:0")
        assert torch.flagos.current_device() == 1
        _cuda_compat._synchronize("flagos")
        assert torch.flagos.current_device() == 1
    assert seen == [0, 1]


def test_stream_scope_nests_and_restores_raw_stream():
    with torch.flagos.device(0):
        original = torch.flagos.current_stream(DEVICE)
        outer = torch.flagos.Stream()
        inner = torch.flagos.Stream(priority=-1)
        with torch.flagos.stream(outer):
            assert _raw(torch.flagos.current_stream(DEVICE)) == _raw(outer)
            assert torch.flagos.get_raw_stream(DEVICE) == _raw(outer)
            with torch.flagos.stream(inner):
                assert _raw(torch.flagos.current_stream(DEVICE)) == _raw(inner)
                assert torch.flagos.get_raw_stream(DEVICE) == _raw(inner)
            assert _raw(torch.flagos.current_stream(DEVICE)) == _raw(outer)
            assert torch.flagos.get_raw_stream(DEVICE) == _raw(outer)
        assert _raw(torch.flagos.current_stream(DEVICE)) == _raw(original)
        assert torch.flagos.get_raw_stream(DEVICE) == _raw(original)
        with pytest.raises(RuntimeError):
            with torch.flagos.stream(inner):
                raise RuntimeError("leave scope")
        assert _raw(torch.flagos.current_stream(DEVICE)) == _raw(original)


def test_cross_stream_events_wait_stream_and_record_stream():
    with torch.flagos.device(0):
        producer = torch.flagos.Stream()
        consumer = torch.flagos.Stream(priority=-1)
        ready = torch.flagos.Event()
        with torch.flagos.stream(producer):
            work = torch.empty(8, dtype=torch.float32, device=DEVICE)
            work.fill_(1.0)
            ready.record(producer)
        with torch.flagos.stream(consumer):
            work.record_stream(consumer)
            consumer.wait_event(ready)
            work.add_(2.0)
        with torch.flagos.stream(producer):
            work.record_stream(producer)
            producer.wait_stream(consumer)
            work.mul_(3.0)
        torch.flagos.synchronize()
        assert work.device == DEVICE
        assert work.cpu().tolist() == [9.0] * 8
