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
        if hasattr(torch_fl._C, "_get_native_default_raw_stream"):
            default = flagos.default_stream(DEVICE)
            assert default.device == torch.device(DEVICE)
            assert default.stream_id == torch_fl._C._get_native_default_raw_stream(0)
            assert flagos.current_stream(DEVICE).stream_id == expected
            torch.empty(1, device=DEVICE).record_stream(default)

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
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("op", ["index_select", "index_add"])
def test_indexing_reads_indices_produced_on_current_stream(dtype, op):
    source = torch.arange(64, dtype=torch.float32).reshape(16, 4)
    indices = torch.tensor([8, 2, 8, 0], dtype=dtype)
    updates = torch.ones((4, 4))
    device_source = source.to(DEVICE)
    device_indices = indices.to(DEVICE)
    device_updates = updates.to(DEVICE)
    stream = torch_fl.flagos.Stream()
    with torch_fl.flagos.stream(stream):
        shifted = device_indices + 1
        if op == "index_select":
            actual = device_source.index_select(0, shifted)
            expected = source.index_select(0, indices + 1)
        else:
            actual = device_source.index_add(0, shifted, device_updates)
            expected = source.index_add(0, indices + 1, updates)
    stream.synchronize()

    assert actual.device == device_source.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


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


@pytest.mark.anyplatform
def test_event_rerecord_orders_repeated_stream_handoffs():
    first, second = torch_fl.flagos.Stream(), torch_fl.flagos.Stream()
    event = torch_fl.flagos.Event()
    host = torch.linspace(-2.0, 2.0, 4097)
    with torch_fl.flagos.stream(first):
        value = host.to(DEVICE)
        event.record()
        x = torch.cos(value)
        event.record()
    with torch_fl.flagos.stream(second):
        event.wait()
        y = torch.cos(x)
        event.record()
    with torch_fl.flagos.stream(first):
        event.wait()
        result = torch.cos(y)
        event.record()
    event.synchronize()
    assert event.query()
    assert result.device == value.device
    torch.testing.assert_close(result.cpu(), torch.cos(torch.cos(torch.cos(host))))


@pytest.mark.anyplatform
@pytest.mark.parametrize("release_stream_first", [False, True])
def test_record_stream_covers_later_consumer_work(release_stream_first):
    producer, consumer = torch.flagos.Stream(), torch.flagos.Stream()
    ready, done = torch.flagos.Event(), torch.flagos.Event()
    host = (torch.arange(256 * 256).reshape(256, 256) % 13).float()
    with torch.flagos.stream(producer):
        source = host.to(DEVICE)
        ready.record(producer)

    with torch.flagos.stream(consumer):
        weight = torch.eye(256).to(DEVICE)
        ready.wait(consumer)
        source.record_stream(consumer)
        source.record_stream(consumer)
        # The consumer reads the source after both registrations.
        for _ in range(4):
            weight = torch.mm(weight, weight)
        # Keep the consumer busy, but check the copy without matmul roundoff.
        result = source.clone()
        done.record(consumer)

    if release_stream_first:
        del consumer
    del source
    with torch.flagos.stream(producer):
        replacement = torch.full_like(host, -1).to(DEVICE)
    done.synchronize()
    assert result.device == torch.device(DEVICE)
    torch.testing.assert_close(result.cpu(), host, rtol=0, atol=0)
    torch.testing.assert_close(replacement.cpu(), torch.full_like(host, -1))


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
