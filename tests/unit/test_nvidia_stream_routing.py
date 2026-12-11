# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check CUDA stream selection and restoration at the Python device boundary."""

from importlib.util import module_from_spec, spec_from_file_location
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from native_host_test_utils import torch_fl_source


@pytest.fixture
def streams(monkeypatch):
    path = torch_fl_source("flagos/_streams.py")
    root = ModuleType("_nvidia_stream_test")
    root._C = SimpleNamespace()
    parent = ModuleType(root.__name__ + ".flagos")
    parent._device_index = lambda device: 0 if device is None else device
    parent._platform = lambda: "cuda"
    parent._has_cuda_runtime = lambda: False
    parent._cuda_stream_shim = Mock(side_effect=AssertionError("unexpected CUDA shim"))
    monkeypatch.setitem(sys.modules, root.__name__, root)
    monkeypatch.setitem(sys.modules, parent.__name__, parent)
    spec = spec_from_file_location(parent.__name__ + "._streams", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, parent, root._C


def test_cuda_scope_restores_the_original_stream_even_on_exception(
    streams, monkeypatch
):
    adapter, _, _ = streams
    current = (21, 2, 1)
    calls = []

    def set_stream(**metadata):
        nonlocal current
        current = (
            metadata["stream_id"],
            metadata["device_index"],
            metadata["device_type"],
        )
        calls.append(current)

    def make_stream(**metadata):
        return SimpleNamespace(
            **metadata, device=torch.device("cuda", metadata["device_index"])
        )

    monkeypatch.setattr(
        torch._C, "_cuda_getCurrentStream", lambda index: current, raising=False
    )
    monkeypatch.setattr(torch._C, "_cuda_setStream", set_stream, raising=False)
    monkeypatch.setattr(torch.cuda, "Stream", make_stream)
    selected = make_stream(stream_id=82, device_index=2, device_type=1)
    wrapper = SimpleNamespace(_stream=selected)
    with pytest.raises(RuntimeError, match="inner operation"):
        with adapter.stream_scope(wrapper):
            assert adapter.current_stream(2).stream_id == 82
            raise RuntimeError("inner operation")
    assert calls == [(82, 2, 1), (21, 2, 1)]
    assert adapter.current_stream(2).stream_id == 21

    monkeypatch.setattr(torch.cuda, "_set_stream_by_id", set_stream, raising=False)
    adapter.set_stream_by_id(37, 2, 1)
    assert current == (37, 2, 1)


def test_legacy_cuda_stream_proxy_preserves_device_index(streams, monkeypatch):
    adapter, parent, core = streams
    monkeypatch.delattr(torch._C, "_cuda_getCurrentStream", raising=False)
    monkeypatch.setattr(
        torch._C, "_cuda_getCurrentRawStream", lambda index: index + 32, raising=False
    )
    stream = adapter.current_stream(3)
    assert stream.handle == 35 and stream.device_index == 3
    assert adapter.create_stream(3, 0).handle == 35
    assert adapter.get_raw_stream(3) == 35

    core._get_current_raw_stream = lambda index: index + 64
    assert adapter.get_raw_stream(3) == 67
    shim = Mock()
    parent._has_cuda_runtime = lambda: True
    parent._cuda_stream_shim = shim
    assert adapter.current_stream(3) is shim.return_value
    assert adapter.create_stream(2, 0) is shim.return_value
    assert shim.call_args_list == [call(3), call(2)]


def test_cuda_event_bridge_handles_native_streams_and_precedes_fallback(
    streams, monkeypatch
):
    adapter, _, core = streams

    class GuardStream:
        device = torch.device("cpu")
        device_index = 2
        stream_id = 71

    class FlagOSStream(GuardStream):
        device = SimpleNamespace(type="flagos")

    external = Mock()
    monkeypatch.setattr(torch, "Stream", GuardStream)
    monkeypatch.setattr(torch.cuda, "ExternalStream", external)
    wrapped = SimpleNamespace(_stream=FlagOSStream())
    assert adapter.cuda_event_stream(wrapped) is wrapped._stream

    core._get_native_current_raw_stream = lambda index: index + 42
    assert adapter.get_raw_stream(3) == 45
    assert adapter.cuda_event_stream(wrapped) is external.return_value
    external.assert_called_once_with(71, device=2)
    ordinary = GuardStream()
    assert adapter.cuda_event_stream(ordinary) is ordinary
