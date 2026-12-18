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

import pytest
import torch

from torch_fl._platform import build_info, detect_platform


@pytest.fixture
def graph_device():
    # Require graph support on the pinned CoreX Native Host test lane. Do not
    # silently skip a missing binding when the ABI probe should have passed.
    if detect_platform() in {"cuda", "ppu", "iluvatar"} and build_info().native_hosts:
        return torch.device("flagos", torch.flagos.current_device())
    with pytest.raises(NotImplementedError, match="graph-capable Native Host"):
        torch.flagos.CUDAGraph()
    return None


@pytest.fixture
def nvidia_graph_device(graph_device):
    return graph_device if detect_platform() == "cuda" else None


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
def test_cuda_graph_replay_and_allocator_lifetime(nvidia_graph_device):
    graph_device = nvidia_graph_device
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
def test_cuda_graph_aborts_and_can_capture_again(nvidia_graph_device):
    graph_device = nvidia_graph_device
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
            graph.capture(lambda: torch.empty_like(inputs).random_())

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
def test_cuda_graph_captures_joined_stream_allocations(nvidia_graph_device):
    graph_device = nvidia_graph_device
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
    if graph_device is None:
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
