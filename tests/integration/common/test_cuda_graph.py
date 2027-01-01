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

"""Native CUDA Graphs keep captured allocations private through replay."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

import torch_fl
from tests.integration.common._native_host import run_native_host_case
from torch_fl._platform import build_info, detect_platform


@pytest.mark.anyplatform
@pytest.mark.parametrize("native_graph", [False, True])
def test_metax_tuner_graph_capability(monkeypatch, native_graph):
    from torch_fl.accelerator.metax import _metax_compat as compat

    # Exercise the replay protocol even on wheels without Triton.
    triton = ModuleType("triton")
    triton.testing = ModuleType("triton.testing")
    original = object()
    triton.testing.do_bench_cudagraph = original
    binding = SimpleNamespace(__module__="torch._C" if native_graph else "torch._utils")
    syncs = []
    monkeypatch.setattr(compat, "_metax_synchronize", lambda: syncs.append(True))
    with monkeypatch.context() as modules:
        modules.setitem(sys.modules, "triton", triton)
        modules.setitem(sys.modules, "triton.testing", triton.testing)
        modules.setattr(
            compat, "torch", SimpleNamespace(_C=SimpleNamespace(_CUDAGraph=binding))
        )
        compat._patch_triton_do_bench()
    bench = triton.testing.do_bench_cudagraph
    if native_graph:
        assert bench is original
        return

    counter = torch.zeros(8, device="flagos:0")
    samples = bench(lambda: counter.add_(1), 1, None, None, "all", 3)
    assert len(samples) == 3
    assert all(0 <= ms < float("inf") for ms in samples)
    assert len(syncs) == 4
    torch.testing.assert_close(counter.cpu(), torch.full((8,), 4.0))
    assert len(bench(lambda: None, quantiles=[0.5, 0.25, 0.75])) == 3
    with pytest.raises(ValueError, match="positive integer"):
        bench(lambda: None, n_retries=0)


@pytest.fixture
def graph_device():
    if detect_platform() in {"dcu", "metax"} or (
        detect_platform() in {"cuda", "ppu", "musa", "iluvatar"}
        and build_info().native_hosts
    ):
        return torch.device("flagos", torch.flagos.current_device())
    with pytest.raises(
        NotImplementedError, match="NVIDIA Native Host or T-Head Native Host"
    ):
        torch.flagos.CUDAGraph()
    return None


@pytest.fixture
def nvidia_graph_device(graph_device):
    return graph_device if detect_platform() == "cuda" else None


@pytest.fixture
def graph_lifetime_device(graph_device):
    return graph_device if detect_platform() in {"cuda", "musa"} else None


def _check_musa_wide_pointwise_capture():
    torch_fl.native_host.require_native_enqueues()
    device = torch.device("flagos", torch.flagos.current_device())
    stream = torch.Stream(device=device)
    graph = torch.flagos.CUDAGraph()
    try:
        with stream:
            values = torch.zeros((9, 4096), dtype=torch.bfloat16, device=device)
            updated = torch.ones_like(values)
            torch.cos(values)
            expected = torch.cos(updated).cpu()
            stream.synchronize()
            torch.flagos.empty_cache()
            hits = torch.ops.flagos.native_source_typed_hits("aten::cos")
            result = graph.capture(lambda: torch.cos(values))
            assert torch.ops.flagos.native_source_typed_hits("aten::cos") > hits
            values.copy_(updated)
            graph.replay()
        graph.reset()
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        assert not torch_fl.native_host.enqueue_origins()["python"]
    finally:
        graph.reset()


@pytest.mark.anyplatform
def test_musa_wide_pointwise_capture(pytestconfig):
    if detect_platform() == "musa" and build_info().native_hosts:
        run_native_host_case(_check_musa_wide_pointwise_capture, pytestconfig)


@pytest.mark.anyplatform
def test_cuda_graph_pool_isolates_temporary_storage(graph_device):
    if graph_device is None:
        return
    expected = torch.arange(32, dtype=torch.bfloat16)
    stream = torch.Stream(device=graph_device)
    graph = torch.flagos.CUDAGraph()
    with stream:
        inputs = expected.to(graph_device)

        def inference():
            temporary = inputs + inputs
            return temporary + inputs

        inference()
        stream.synchronize()
        output = graph.capture(inference)
        eager = expected.neg().to(graph_device)
        graph.replay()

    graph.reset()
    torch.testing.assert_close(output.cpu(), expected * 3, rtol=0, atol=0)
    torch.testing.assert_close(eager.cpu(), -expected, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_cuda_graph_benchmarks_actual_replays(nvidia_graph_device):
    graph_device = nvidia_graph_device
    if graph_device is None or torch.version.cuda is not None:
        return
    from triton.testing import do_bench_cudagraph

    from torch_fl.accelerator.nvidia._cuda_compat import _do_bench_native_cudagraph

    assert do_bench_cudagraph is _do_bench_native_cudagraph
    caller = torch.Stream(device=graph_device)
    with caller:
        counter = torch.ones(8, device=graph_device)
        counter.add_(1)
        calls = 0

        def increment():
            nonlocal calls
            calls += 1
            counter.add_(1)

        samples = do_bench_cudagraph(
            increment, rep=0.01, n_retries=3, return_mode="all"
        )
        assert torch.flagos.current_stream(graph_device).stream_id == caller.stream_id
        assert len(samples) == 3
        assert all(0 < ms < float("inf") for ms in samples)
        # One warmup plus five estimation calls execute eagerly. Each captured
        # call executes once per replay while the Python callable runs only once.
        assert calls > 6
        torch.testing.assert_close(
            counter.cpu(), torch.full((8,), 8.0 + 3 * (calls - 6))
        )


@pytest.mark.anyplatform
def test_cuda_graph_replay_and_allocator_lifetime(graph_lifetime_device):
    graph_device = graph_lifetime_device
    if graph_device is None:
        return
    expected = torch.arange(257, dtype=torch.float32)
    capture_stream = torch.Stream(device=graph_device)
    replay_stream = torch.Stream(device=graph_device)
    graph_a, graph_b = torch.flagos.CUDAGraph(), torch.flagos.CUDAGraph()
    with capture_stream:
        inputs = expected.to(graph_device)
        # Materialize any lazy operator resources before recording.
        (inputs + 1) * 3
        (inputs + 4) * 2
        capture_stream.synchronize()
        output_a = graph_a.capture(lambda: (inputs + 1) * 3)
        output_b = graph_b.capture(lambda: (inputs + 4) * 2)
        assert output_a.data_ptr() != output_b.data_ptr()

    torch.flagos.empty_cache()
    replay_stream.wait_stream(capture_stream)
    with replay_stream:
        inputs.add_(5)
        graph_a.replay()
        graph_b.replay()
    replay_stream.synchronize()
    torch.testing.assert_close(output_a.cpu(), (expected + 6) * 3)
    torch.testing.assert_close(output_b.cpu(), (expected + 9) * 2)

    with capture_stream:
        inputs.add_(3)
        graph_a.replay()
    # reset orders pool release after the launch, and the output remains live.
    graph_a.reset()
    torch.testing.assert_close(output_a.cpu(), (expected + 9) * 3)
    with pytest.raises(RuntimeError, match="before replay"):
        graph_a.replay()
    graph_b.reset()


@pytest.mark.anyplatform
def test_cuda_graph_aborts_and_can_capture_again(graph_lifetime_device):
    graph_device = graph_lifetime_device
    if graph_device is None:
        return
    expected = torch.arange(64, dtype=torch.float32)
    capture_stream = torch.Stream(device=graph_device)
    graph = torch.flagos.CUDAGraph()
    with capture_stream:
        inputs = expected.to(graph_device)

        def inference():
            return torch.nn.functional.dropout(inputs, p=0.5, training=False) + 2

        inputs + 1
        inference()
        capture_stream.synchronize()
        torch.flagos.empty_cache()
        reserved = torch.flagos.memory_reserved()

        def fail():
            inputs + 1
            raise ValueError("capture body failed")

        with pytest.raises(ValueError, match="capture body failed"):
            graph.capture(fail)
        torch.flagos.empty_cache()
        assert torch.flagos.memory_reserved() <= reserved

        with pytest.raises(RuntimeError, match="generator state"):
            graph.capture(lambda: torch.rand_like(inputs))
        with pytest.raises(RuntimeError, match="generator state"):
            graph.capture(lambda: torch.empty_like(inputs, dtype=torch.int32).random_())

        if detect_platform() == "musa":
            with pytest.raises(RuntimeError, match="Blocking copies.*MUSA Graph"):
                graph.capture(inputs.cpu)

        with torch.library._scoped_library("cuda_graph_regression", "DEF") as library:
            library.define("cpu_only(Tensor tensor) -> Tensor")
            library.impl("cpu_only", lambda tensor: tensor.clone(), "CPU")
            with pytest.raises(RuntimeError, match="CPU fallback.*CUDA Graph capture"):
                graph.capture(lambda: torch.ops.cuda_graph_regression.cpu_only(inputs))

        output = graph.capture(inference)
        graph.replay()
    graph.reset()
    torch.testing.assert_close(output.cpu(), expected + 2)


@pytest.mark.anyplatform
def test_cuda_graph_captures_joined_stream_allocations(graph_lifetime_device):
    graph_device = graph_lifetime_device
    if graph_device is None:
        return
    expected = torch.arange(33, dtype=torch.float32)
    primary = torch.Stream(device=graph_device)
    secondary = torch.Stream(device=graph_device)
    fork = torch.Event(device=graph_device)
    join = torch.Event(device=graph_device)
    graph = torch.flagos.CUDAGraph()

    with primary:
        inputs = expected.to(graph_device)

        def work():
            first = inputs + 1
            fork.record(primary)
            with secondary:
                secondary.wait_event(fork)
                second = first * 2
                join.record(secondary)
            primary.wait_event(join)
            return second + 3

        work()
        primary.synchronize()
        output = graph.capture(work)
    torch.flagos.empty_cache()
    with secondary:
        graph.replay()
    graph.reset()
    torch.testing.assert_close(output.cpu(), (expected + 1) * 2 + 3)


@pytest.mark.anyplatform
def test_cuda_graph_copy_keeps_buffers_from_another_stream(graph_device):
    if graph_device is None or not build_info().native_hosts:
        return
    expected = torch.arange(257, dtype=torch.float32)
    buffers = [expected.to(graph_device)]
    buffers.append(torch.empty_like(buffers[0]))
    updated = (expected + 5).to(graph_device)
    capture_stream = torch.Stream(device=graph_device)
    capture_stream.wait_stream(torch.accelerator.current_stream(graph_device))
    graph = torch.flagos.CUDAGraph()
    storage_refs = [tensor.untyped_storage()._weak_ref() for tensor in buffers]

    def work(capturing=False):
        from torch_fl.native_host import _model_runtime

        stream = _model_runtime().current_stream(graph_device.index)
        assert (
            torch.ops.flagos_source_native._has_active_cuda_graph_pool(
                graph_device.index, stream
            )
            == capturing
        )
        source, staging = buffers
        staging.copy_(source)
        return staging.clone()

    try:
        with capture_stream:
            work()
            capture_stream.synchronize()
            output = graph.capture(lambda: work(capturing=True))
            buffers[0].copy_(updated)
        buffers.clear()
        torch.flagos.empty_cache()
        assert all(not torch.UntypedStorage._expired(ref) for ref in storage_refs)
        with capture_stream:
            graph.replay()
        graph.reset()
        torch.testing.assert_close(output.cpu(), expected + 5, rtol=0, atol=0)
        assert all(torch.UntypedStorage._expired(ref) for ref in storage_refs)
    finally:
        for ref in storage_refs:
            torch.UntypedStorage._free_weak_ref(ref)


def _check_hygon_graph_replays_native_bf16_pointwise():
    from torch_fl.native_host import enqueue_origins, require_native_enqueues

    require_native_enqueues()
    device = torch.device("flagos", torch.flagos.current_device())
    capture_stream = torch.Stream(device=device)
    replay_stream = torch.Stream(device=device)
    expected = torch.arange(257, dtype=torch.bfloat16)
    graph = torch.flagos.CUDAGraph()

    with capture_stream:
        inputs = expected.to(device)

        def forward():
            return inputs.neg().neg()

        forward()
        capture_stream.synchronize()
        output = graph.capture(forward)

    torch.flagos.empty_cache()
    for index, stream in enumerate((replay_stream, capture_stream) * 2, start=1):
        values = expected + index
        with stream:
            inputs.copy_(values)
            graph.replay()
            stream.synchronize()
        torch.testing.assert_close(output.cpu(), values, rtol=0, atol=0)
    graph.reset()

    origins = enqueue_origins()
    assert origins["native"]
    assert not origins["python"]


@pytest.mark.anyplatform
def test_hygon_graph_replays_native_bf16_pointwise(pytestconfig):
    from ._native_host import run_native_host_case

    if detect_platform() == "dcu" and build_info().native_hosts:
        run_native_host_case(
            _check_hygon_graph_replays_native_bf16_pointwise, pytestconfig
        )


@pytest.mark.anyplatform
def test_graph_context_replays_and_recovers(graph_device):
    if detect_platform() not in {"dcu", "metax"}:
        return
    assert torch.cuda.CUDAGraph is torch.flagos.CUDAGraph
    stream = torch.Stream(device=graph_device)
    original = torch.flagos.get_raw_stream(graph_device)
    graph = torch.cuda.CUDAGraph()
    a = torch.ones((16, 16), device=graph_device)
    b = torch.ones_like(a)
    with stream:
        a @ b
        stream.synchronize()
    with pytest.raises(ValueError, match="abort"):
        with torch.cuda.graph(graph, stream=stream):
            raise ValueError("abort")
    assert torch.flagos.get_raw_stream(graph_device) == original
    assert not torch.cuda.is_current_stream_capturing()
    with torch.cuda.graph(graph):
        assert torch.cuda.is_current_stream_capturing()
        result = a @ b
    assert torch.flagos.get_raw_stream(graph_device) == original
    for value in (2, 3):
        a.fill_(value)
        graph.replay()
        torch.flagos.synchronize()
        torch.testing.assert_close(result.cpu(), torch.full((16, 16), 16.0 * value))
    graph.reset()


@pytest.mark.anyplatform
def test_metax_graph_replays_mutations_and_constant(graph_device):
    if detect_platform() != "metax":
        return
    graph = torch.cuda.CUDAGraph()
    source = torch.ones(16, device=graph_device)
    output = torch.empty_like(source)
    index = torch.tensor([0], device=graph_device)
    cache = torch.zeros((1, 8, 4, 8), dtype=torch.float16, device=graph_device)
    row = torch.ones_like(cache[:, :, :1, :])

    def update():
        output.copy_(source)
        output.add_(1.0)
        cache.zero_()
        cache.index_copy_(2, index, row)
        return torch.tensor(3.0, device=graph_device)

    update()
    with torch.cuda.graph(graph):
        constant = update()
    source.fill_(4)
    row.fill_(2)
    graph.replay()
    graph.reset()
    torch.testing.assert_close(output.cpu(), torch.full((16,), 5.0))
    expected = torch.zeros(cache.shape, dtype=cache.dtype, device="cpu")
    expected[:, :, 0, :] = 2
    torch.testing.assert_close(cache.cpu(), expected)
    assert constant.item() == 3.0


@pytest.mark.anyplatform
def test_metax_graph_replays_rotary_and_reduction(graph_device):
    if detect_platform() != "metax" or build_info().native_hosts:
        return
    positions = torch.arange(8, device=graph_device, dtype=torch.int64).view(1, 1, 8)
    graph = torch.cuda.CUDAGraph()

    def decode():
        values = positions.float()
        pair = torch.cat((values, values.neg()), dim=-1)
        return pair, pair.square().mean(dim=-1, keepdim=True)

    decode()
    with torch.cuda.graph(graph):
        pair, mean = decode()
    host = torch.arange(8, 16).view(1, 1, 8)
    positions.copy_(host)
    graph.replay()
    graph.reset()
    expected = torch.cat((host.float(), -host.float()), dim=-1)
    torch.testing.assert_close(pair.cpu(), expected)
    torch.testing.assert_close(mean.cpu(), expected.square().mean(dim=-1, keepdim=True))


@pytest.mark.anyplatform
def test_cuda_graph_orders_replays_on_alternating_streams(graph_device):
    """The next replay consumes the previous replay's writes, not fresh inputs."""
    if graph_device is None:
        return
    first, second = (torch.Stream(device=graph_device) for _ in range(2))
    graph = torch.flagos.CUDAGraph()
    expected = torch.arange(4096, dtype=torch.float32).reshape(2, -1)
    calls = 0
    with first:
        left, right = (row.to(graph_device) for row in expected)
        left.clone()
        first.synchronize()

        def swap():
            nonlocal calls
            calls += 1
            assert torch.flagos.is_current_stream_capturing()
            saved = left.clone()
            left.copy_(right)
            right.copy_(saved)

        graph.capture(swap)
        assert not torch.flagos.is_current_stream_capturing()

    # No host or stream waits between replays. A single executable must keep
    # its own writes ordered, even when its launch stream changes.
    for stream in (first, second, first, second, first):
        with stream:
            graph.replay()
    graph.reset()
    assert calls == 1
    torch.testing.assert_close(left.cpu(), expected[1], rtol=0, atol=0)
    torch.testing.assert_close(right.cpu(), expected[0], rtol=0, atol=0)


@pytest.mark.anyplatform
def test_corex_graph_rejects_host_work_and_recovers(graph_device):
    if graph_device is None or detect_platform() != "iluvatar":
        return
    graph = torch.flagos.CUDAGraph()
    with pytest.raises(RuntimeError, match="non-default"):
        graph.capture(lambda: None)
    side = torch.Stream(device=graph_device)
    expected = torch.arange(257, dtype=torch.float32)
    with side:
        source = expected.to(graph_device)
        source.clone()
        side.synchronize()
        with pytest.raises(RuntimeError, match="Blocking copies"):
            graph.capture(source.cpu)
        assert not torch.flagos.is_current_stream_capturing()
        with torch.library._scoped_library("corex_graph_regression", "DEF") as lib:
            lib.define("cpu_only(Tensor tensor) -> Tensor")
            lib.impl("cpu_only", lambda tensor: tensor.clone(), "CPU")
            with pytest.raises(RuntimeError, match="CPU fallback.*CUDA Graph capture"):
                graph.capture(lambda: torch.ops.corex_graph_regression.cpu_only(source))
        assert not torch.flagos.is_current_stream_capturing()
        result = graph.capture(source.clone)
        source.copy_((expected + 1).to(graph_device))
        graph.replay()
    graph.reset()
    torch.testing.assert_close(result.cpu(), expected + 1, rtol=0, atol=0)
