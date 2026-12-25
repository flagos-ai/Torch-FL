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

"""Stream and event contracts, expressed through their methods only.

The stream object carries vendor-shaped attributes (``cuda_stream``,
``gcu_stream``, ``musa_stream``, ...) that differ per backend, so nothing here
touches an attribute: the contract is the protocol -- ``record``, ``wait``,
``synchronize``, ``query``, ``wait_stream``, ``record_event``, ``wait_event``,
``elapsed_time``. A computation on a non-default stream must, after
synchronize, equal the same computation on the default stream, and an event's
elapsed time must be non-negative. Both are hardware-agnostic invariants.
"""

import pytest
import torch

import torch_fl

DEVICE = "flagos:0"

_STREAM_METHODS = (
    "synchronize",
    "query",
    "wait_stream",
    "wait_event",
    "record_event",
)


def _operands(size: int = 64):
    torch.manual_seed(0)
    return torch.randn(size, size), torch.randn(size, size)


@pytest.mark.anyplatform
def test_current_stream_exposes_the_protocol():
    stream = torch_fl.flagos.current_stream()
    for name in _STREAM_METHODS:
        assert callable(getattr(stream, name)), f"stream lacks {name}()"
    assert stream.query() in (True, False)
    stream.synchronize()


@pytest.mark.anyplatform
def test_set_stream_selects_current_stream():
    flagos = torch.flagos
    previous = flagos.current_stream(DEVICE)
    side = flagos.Stream(device=0)
    with flagos.stream(side):
        expected = flagos.current_stream(DEVICE).stream_id

    try:
        flagos.set_stream(side)
        assert flagos.current_stream(DEVICE).stream_id == expected
        flagos.set_stream(None)
        assert flagos.current_stream(DEVICE).stream_id == expected
    finally:
        flagos.set_stream(previous)
    assert flagos.current_stream(DEVICE).stream_id == previous.stream_id


@pytest.mark.anyplatform
def test_matmul_on_non_default_stream_matches_default():
    a, b = _operands()
    reference = torch.mm(a, b)
    device_a = a.to(DEVICE)
    device_b = b.to(DEVICE)
    on_default = torch.mm(device_a, device_b)
    on_other = None
    stream = torch_fl.flagos.Stream()
    with torch_fl.flagos.stream(stream):
        on_other = torch.mm(device_a, device_b)
    torch_fl.flagos.synchronize()
    torch.testing.assert_close(on_other.cpu(), on_default.cpu(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(on_other.cpu(), reference, rtol=1e-3, atol=1e-3)


@pytest.mark.anyplatform
@pytest.mark.parametrize("op", [torch.sin, torch.neg])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_rotary_unary_on_non_default_stream(op, dtype):
    from torch_fl._platform import build_info

    device = torch.device(DEVICE)
    host = torch.linspace(-3.0, 3.0, 73, dtype=dtype)
    apple = build_info().vendor == "apple"
    if apple:
        runtime = torch_fl.native_host._model_runtime()
        previous = runtime.current_stream(device.index)
    side = torch.Stream(device=device)
    with side, torch.no_grad():
        # Contiguous, but not at the beginning of the allocation.
        value = host.to(device)[8:]
        if apple:
            # The Apple dispatcher slot also accepts a CPU round trip.
            # Require an actual native submission on this queue instead.
            handle = runtime.current_stream(device.index)
            assert handle != previous
            result, events = runtime.capture_enqueues(lambda: op(value))
            assert events == [(handle, True)]
        else:
            result = op(value)
    side.synchronize()
    assert result.device == device
    torch.testing.assert_close(result.cpu(), op(host[8:]))


@pytest.mark.anyplatform
def test_event_elapsed_time_is_non_negative():
    torch_fl.flagos.synchronize()
    start = torch_fl.flagos.Event(enable_timing=True)
    end = torch_fl.flagos.Event(enable_timing=True)
    start.record()
    x = torch.ones(64, 64, device=DEVICE)
    torch.mm(x, x)
    end.record()
    end.synchronize()
    assert start.elapsed_time(end) >= 0.0


@pytest.mark.anyplatform
def test_event_wait_orders_work_across_streams():
    a, b = _operands()
    reference = torch.mm(a, b)
    device_a = a.to(DEVICE)
    device_b = b.to(DEVICE)
    stream = torch_fl.flagos.Stream()
    with torch_fl.flagos.stream(stream):
        out = torch.mm(device_a, device_b)
        event = torch_fl.flagos.Event()
        event.record()
    torch_fl.flagos.current_stream().wait_event(event)
    torch_fl.flagos.synchronize()
    torch.testing.assert_close(out.cpu(), reference, rtol=1e-3, atol=1e-3)


def _assert_compiled_stream_chain():
    from torch._inductor import metrics

    from torch_fl.compile.device_interface import FlagOSDeviceInterface
    from torch_fl.flagos._streams import get_raw_stream

    runtime = torch_fl.native_host._model_runtime()
    assert runtime is not None
    device = torch.device(DEVICE)
    reference = torch.linspace(-1.0, 1.0, 2048, dtype=torch.float32)
    value = reference.to(device)
    side = torch.Stream(device=device)
    default = torch.accelerator.current_stream(device)
    default_handle = get_raw_stream(device)
    assert side != default

    def fused(x):
        return x.square() * 1.25 + 0.5

    compiled = torch.compile(
        fused,
        backend="flagos",
        fullgraph=True,
        options={
            # HCU must benchmark candidates without allocating CUDA storage.
            "triton.autotune_pointwise": torch_fl._platform.build_info().vendor
            == "hygon",
            "max_autotune": False,
            "max_autotune_pointwise": False,
            "fx_graph_cache": False,
        },
    )
    model = torch_fl.native_host.compile(lambda x: torch.cos(x), dynamic=False)
    capture = runtime.capture_enqueues

    with side, torch.no_grad():
        handle = get_raw_stream(device)
        assert torch.accelerator.current_stream(device) == side
        assert handle != default_handle
        assert FlagOSDeviceInterface.get_raw_stream(device.index) == handle
        assert runtime.current_stream(device.index) == handle

        # Compile and specialize before measuring the asynchronous chain.
        generated = metrics.generated_kernel_count
        model(compiled(value))
        assert metrics.generated_kernel_count > generated
        side.synchronize()

        eager, eager_streams = capture(lambda: torch.cos(value))
        result, compiled_streams = capture(lambda: compiled(eager))
        actual, host_streams = capture(lambda: model(result))

    assert set(eager_streams) == {(handle, True)}
    assert set(compiled_streams) == {(handle, False)}
    assert set(host_streams) == {(handle, True)}
    assert torch.accelerator.current_stream(device) == default
    assert get_raw_stream(device) == default_handle
    assert model._flagos_host_backend.graphs[0]["execution_sha256"]
    for output in (eager, result, actual):
        assert output.device == device
        assert output.dtype == reference.dtype
        assert output.shape == reference.shape
    side.synchronize()
    torch.testing.assert_close(actual.cpu(), torch.cos(fused(torch.cos(reference))))


@pytest.mark.anyplatform
def test_compiled_stream_chain(pytestconfig):
    from ._native_host import run_native_host_case

    run_native_host_case(_assert_compiled_stream_chain, pytestconfig)
