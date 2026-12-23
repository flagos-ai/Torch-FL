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

"""Run with torchrun on a Native Host NVIDIA installation, >=2 visible GPUs."""

import io
import os
from pathlib import Path

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    assert not torch._C._has_cuda and device.type == "flagos"
    assert not torch.ops.flagos.cpu_fallback_allowed()
    assert torch.empty(0, device="cuda").device == device
    assert torch.nn.Linear(1, 1).to("cuda").weight.device == device
    assert torch.ones(1).cuda().device == device
    current = torch.cuda.current_stream()
    start = current.record_event(torch.cuda.Event(enable_timing=True))
    with torch.cuda.stream(torch.Stream(device=device)):
        assert torch.cuda.current_stream().stream_id != current.stream_id
        torch.cuda.current_stream().wait_event(start)
    assert torch.cuda.current_stream().stream_id == current.stream_id
    end = current.record_event(torch.cuda.Event(enable_timing=True))
    end.synchronize()
    assert start.elapsed_time(end) >= 0
    dist.init_process_group("nccl")
    try:
        n = dist.get_world_size()
        i = dist.get_rank()
        assert n >= 2
        assert dist.get_backend() == "flagos"
        host = dist.new_group(backend="gloo")
        assert dist.get_backend(host) == "gloo"
        mask = torch.tensor([i == 0, i != 0], device=device)
        dist.broadcast(mask, 0)
        assert mask.cpu().tolist() == [True, False]
        dist.all_reduce(mask)
        assert mask.cpu().view(torch.uint8).tolist() == [1, 0]
        for op, expected in [
            (dist.ReduceOp.MIN, 1),
            (dist.ReduceOp.MAX, n),
            (dist.ReduceOp.SUM, n * (n + 1) // 2),
        ]:
            x = torch.tensor([i + 1.0], device=device)
            dist.all_reduce(x, op=op, async_op=True).wait()
            assert x.item() == expected
        producer = torch.flagos.Stream()
        consumer = torch.flagos.Stream(priority=-1)
        with torch.flagos.stream(producer):
            value = torch.full((1 << 18,), float(i + 1), device=device)
            work = dist.all_reduce(value, async_op=True)
        with torch.flagos.stream(consumer):
            assert work.wait()
            observed = value.clone()
            value.record_stream(consumer)
            assert torch.equal(
                observed.cpu(), torch.full((1 << 18,), float(n * (n + 1) // 2))
            )
        assert work.is_completed()
        value = torch.full((1,), float(i + 1), device=device)
        future = dist.all_reduce(value, async_op=True).get_future()
        assert future.wait()[0].item() == n * (n + 1) // 2
        x = torch.tensor([i + 1.0], device=device)
        y = x.new_empty(n)
        dist.all_gather_into_tensor(y, x)
        assert y.cpu().tolist() == list(range(1, n + 1))
        dist.reduce_scatter_tensor(x, y)
        assert x.item() == (i + 1) * n
        dist.broadcast(x, 0)
        assert x.item() == n
        parts = [torch.empty_like(x) for _ in range(n)]
        dist.all_gather(parts, x)
        assert all(t.item() == n for t in parts)
        dist.barrier()
        print("collectives passed", i, flush=True)
        buf = io.BytesIO()
        torch.save(torch.ones(1), buf)
        for loc in ("cuda", f"cuda:{rank}", device):
            out = torch.load(io.BytesIO(buf.getvalue()), map_location=loc)
            assert out.device == device and out.item() == 1
        from torch.distributed.checkpoint import filesystem

        loader = filesystem._OverlappingCpuLoader(lambda _: x)
        assert loader.device_type == device.type
        if root := os.environ.get("TEST_DCP_ROOT"):
            import torch.distributed.checkpoint as dcp

            path = Path(root) / os.environ["TORCHELASTIC_RUN_ID"]
            dcp.save({"x": x}, checkpoint_id=path, process_group=host)
            restored = torch.zeros_like(x)
            dcp.load({"x": restored}, checkpoint_id=path, process_group=host)
            assert restored.item() == n and restored.device == device
        assert "libtorch_cuda.so" not in Path("/proc/self/maps").read_text()
        print("passed", i, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
