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

"""NVIDIA-specific multi-stream, allocator, VMM, graph-pool, and RNG tests."""

import pytest
import torch
import torch.distributed as dist

import torch_fl
from torch_fl._platform import detect_platform

pytestmark = [
    pytest.mark.skipif(
        detect_platform() != "cuda",
        reason="requires NVIDIA CUDA backend",
    ),
]


def _make_delay_operand(device: torch.device) -> torch.Tensor:
    return torch.full((4096, 4096), 1.0 / 4096.0, device=device, dtype=torch.float32)


def _enqueue_gpu_delay(operand: torch.Tensor, iters: int = 16) -> torch.Tensor:
    """Queue compute-heavy matmuls on the current stream so it stays pending."""
    work = operand
    for _ in range(iters):
        work = torch.mm(work, operand)
    return work


def test_separate_streams_and_default_stream_event_mapping():
    default = torch.flagos.current_stream(0)
    side = torch.flagos.Stream(device=0)
    assert side.stream_id != default.stream_id

    # Entering a CUDA stream context on the default stream must not raise
    # `invalid StreamId1` when libflagos uses cudaStreamLegacy (0x1).
    cuda_default = torch.cuda.current_stream(0)
    assert cuda_default.stream_id == 0

    with torch.flagos.stream(side):
        assert torch.flagos.current_stream(0).stream_id == side.stream_id
        mirrored = torch.cuda.current_stream(0)
        assert mirrored.cuda_stream == side.cuda_stream
        if hasattr(torch._C, "_cuda_getCurrentStream"):
            c10_id, c10_dev, _ = torch._C._cuda_getCurrentStream(0)
            assert (c10_id, c10_dev) == (side.stream_id, 0)

    assert torch.flagos.current_stream(0).stream_id == default.stream_id
    if hasattr(torch._C, "_cuda_getCurrentStream"):
        assert torch._C._cuda_getCurrentStream(0)[0] == 0

    # Setting cudaStreamPerThread (0x2) must not be silently collapsed onto
    # the legacy default stream (StreamId 0).
    if hasattr(torch._C, "_cuda_getCurrentStream"):
        per_thread = torch.Stream(
            stream_id=2,
            device_index=0,
            device_type=default.device_type,
        )
        with torch.flagos.stream(per_thread):
            assert torch._C._cuda_getCurrentStream(0)[0] == 2
        assert torch._C._cuda_getCurrentStream(0)[0] == 0


def test_nccl_wait_uses_mirrored_c10_side_stream():
    """Verify c10::cuda current stream mirroring via an actual NCCL work.wait()."""
    nccl_cls = getattr(dist, "ProcessGroupNCCL", None)
    if nccl_cls is None or not hasattr(torch._C, "_cuda_getCurrentStream"):
        pytest.skip("requires CUDA-enabled PyTorch with ProcessGroupNCCL")
    if not hasattr(torch_fl._C, "_flagos_to_cuda_view"):
        pytest.skip("requires zero-copy CUDA view helper")

    device = torch.device("flagos:0")
    side = torch.flagos.Stream(device=0)
    pg = nccl_cls(dist.HashStore(), 0, 1, nccl_cls.Options())

    x = torch.full((4096,), 2.0, device=device, dtype=torch.float32)
    torch.flagos.synchronize(0)

    with torch.flagos.stream(side):
        assert torch._C._cuda_getCurrentStream(0)[0] == side.stream_id
        x.add_(1.0)
        work = pg.allreduce([torch_fl._C._flagos_to_cuda_view(x)])
        # ProcessGroupNCCL::WorkNCCL::wait() reads c10::cuda::getCurrentCUDAStream()
        # directly in C++ and enqueues cudaStreamWaitEvent onto that stream.
        work.wait()
        out = x * 2.0

    side.synchronize()
    assert torch._C._cuda_getCurrentStream(0)[0] == 0
    torch.testing.assert_close(out.cpu(), torch.full((4096,), 6.0), rtol=0, atol=0)


def test_per_stream_record_stream_and_expandable_segment_empty_cache():
    device = torch.device("flagos:0")
    s1 = torch.flagos.Stream(device=0)
    s2 = torch.flagos.Stream(device=0)
    delay_op = _make_delay_operand(device)

    # Warm up matmul and sum kernels before timing-sensitive cross-stream reuse
    # checks so JIT compilation does not drain s2 before del buf.
    with torch.flagos.stream(s2):
        _enqueue_gpu_delay(delay_op, iters=1)
        torch.ones((4096, 2048), device=device, dtype=torch.float32).sum()
    s2.synchronize()

    # Large allocations (> 1 MiB) exercise expandable segments when enabled.
    with torch.flagos.stream(s1):
        buf = torch.ones((4096, 2048), device=device, dtype=torch.float32)  # 32 MiB
        buf_ptr = buf.data_ptr()
        buf.mul_(2.0)
        # Call record_stream BEFORE consumer work is enqueued on s2.
        buf.record_stream(s2)
        ready = s1.record_event()

    with torch.flagos.stream(s2):
        # Order s2 after s1's mul_() before reading buf.
        s2.wait_event(ready)
        delay = _enqueue_gpu_delay(delay_op, iters=16)
        res = buf.sum()

    # Freeing buf while s2 is still pending must record an event on s2 AFTER
    # delay + sum() and prevent s1 from reusing buf's memory prematurely.
    del buf
    assert not s2.query()

    with torch.flagos.stream(s1):
        concurrent = torch.full((4096, 2048), 9.0, device=device, dtype=torch.float32)
        assert concurrent.data_ptr() != buf_ptr

    s1.synchronize()
    s2.synchronize()
    assert float(res.cpu()) == pytest.approx(4096 * 2048 * 2.0, rel=1e-5)
    assert float(concurrent[0, 0].cpu()) == pytest.approx(9.0)

    del concurrent, delay, res
    torch.flagos.synchronize(0)

    # Releasing cached blocks should unmap expandable chunks cleanly, and
    # reallocating on s1 exercises the same per-stream VMM segment.
    torch.flagos.empty_cache()
    with torch.flagos.stream(s1):
        reused = torch.zeros((4096, 2048), device=device, dtype=torch.float32)
        reused.add_(3.0)
    s1.synchronize()
    assert float(reused[0, 0].cpu()) == pytest.approx(3.0)


@pytest.mark.skipif(
    not hasattr(torch_fl._C, "_is_current_cuda_stream_capturing"),
    reason="requires native CUDA Graph support",
)
def test_cuda_graph_pool_release_migrates_pending_stream_events():
    """Releasing a graph pool with a pending side-stream event must not leave
    block->pool dangling when process_events() later returns the block."""
    device = torch.device("flagos:0")
    capture_stream = torch.flagos.Stream(device=0)
    side_stream = torch.flagos.Stream(device=0)
    graph = torch.flagos.CUDAGraph()
    delay_op = _make_delay_operand(device)

    # Warm up compute and sum kernels on side_stream so delay stays GPU-bound.
    with torch.flagos.stream(side_stream):
        _enqueue_gpu_delay(delay_op, iters=1)
        torch.ones((1024, 1024), device=device, dtype=torch.float32).sum()
    side_stream.synchronize()

    with torch.flagos.stream(capture_stream):
        seed_in = torch.ones((1024, 1024), device=device, dtype=torch.float32)
        (seed_in + 1.0) * 2.0
        capture_stream.synchronize()
        graph_out = graph.capture(lambda: (seed_in + 1.0) * 2.0)
        graph.replay()
        graph_out.record_stream(side_stream)
        ready = capture_stream.record_event()

    with torch.flagos.stream(side_stream):
        side_stream.wait_event(ready)
        delay = _enqueue_gpu_delay(delay_op, iters=16)
        side_sum = graph_out.sum()

    # Freeing graph_out removes it from active_blocks; its block now lives only
    # in state.stream_events[side_stream] until side_stream completes.
    del graph_out
    assert not side_stream.query()

    # Destroy the graph pool while side_stream's event is still pending.
    graph.reset()

    # Complete the side-stream event and allocate on capture_stream to drive
    # process_events() and pool insertion/reuse of the migrated block.
    side_stream.synchronize()
    assert float(side_sum.cpu()) == pytest.approx(1024 * 1024 * 4.0, rel=1e-4)

    with torch.flagos.stream(capture_stream):
        reused = torch.full((1024, 1024), 5.0, device=device, dtype=torch.float32)
        reused.add_(1.0)
    capture_stream.synchronize()
    assert float(reused[0, 0].cpu()) == pytest.approx(6.0)
    assert delay.device == device


@pytest.mark.multi_device
def test_empty_cache_preserves_current_device_across_two_gpus():
    if torch.flagos.device_count() < 2:
        pytest.skip("requires at least 2 NVIDIA GPUs")

    saved_device = torch.flagos.current_device()
    try:
        for expected_device in (0, 1):
            # Allocate and free VMM-backed large blocks on both GPUs so
            # empty_cache() unmaps chunks across multiple device states.
            for dev in (0, 1):
                with torch.flagos.device(dev):
                    buf = torch.ones(
                        (4096, 2048),
                        device=f"flagos:{dev}",
                        dtype=torch.float32,
                    )
                    buf.mul_(2.0)
                    torch.flagos.synchronize(dev)
                    del buf

            torch.flagos.set_device(expected_device)
            assert torch.flagos.current_device() == expected_device
            torch.flagos.empty_cache()
            assert torch.flagos.current_device() == expected_device
            assert torch.cuda.current_device() == expected_device
    finally:
        torch.flagos.set_device(saved_device)


def test_rng_state_roundtrip_and_fork_rng_on_nvidia():
    device = torch.device("flagos:0")
    torch.flagos.manual_seed(1234)
    saved = torch.flagos.get_rng_state(device)
    first = torch.randn(4096, device=device).cpu()

    with torch.random.fork_rng(devices=[0], device_type="flagos"):
        fork_next = torch.randn(4096, device=device).cpu()
        torch.flagos.manual_seed(9999)
        fork_reseeded = torch.randn(4096, device=device).cpu()
        assert not torch.equal(fork_next, fork_reseeded)

    # Exiting fork_rng must restore the exact generator state from before entry.
    after_fork = torch.randn(4096, device=device).cpu()
    torch.testing.assert_close(after_fork, fork_next, rtol=0, atol=0)
    assert not torch.equal(first, after_fork)

    torch.flagos.set_rng_state(saved, device)
    replay_first = torch.randn(4096, device=device).cpu()
    replay_second = torch.randn(4096, device=device).cpu()
    torch.testing.assert_close(replay_first, first, rtol=0, atol=0)
    torch.testing.assert_close(replay_second, after_fork, rtol=0, atol=0)
