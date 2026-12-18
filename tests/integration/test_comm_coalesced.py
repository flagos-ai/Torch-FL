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

"""The coalesced all-gather/reduce-scatter virtuals on two real ranks.

DTensor's functional path dispatches to the coalesced collectives.
``ProcessGroupFlagOS`` now synthesises them from the per-tensor base calls when
the inner backend lacks them (flagcx). The unit cases pin that dispatch with a
fake group; this one runs the real collectives over two ``flagos`` ranks and
checks the values, so the fallback is also proven against the device runtime.

Selected by the manifests' shared ``Multi-device contracts`` step (issue #391);
it skips on a lane with fewer than two devices.
"""

import multiprocessing
import socket

import pytest
import torch_fl  # noqa: F401  -- preloads the device assets

pytestmark = pytest.mark.multi_device

_WORLD_SIZE = 2
_TIMEOUT_S = 300


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _worker(rank: int, world_size: int, port: int, results) -> None:
    import torch_fl  # noqa: F401  -- must precede torch: preloads the device assets
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    device = torch.device("flagos", rank)
    dist.init_process_group(
        "flagos",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        group = dist.distributed_c10d._get_default_group()

        # all_gather_into_tensor: rank r contributes [r+1, r+1].
        gathered = torch.empty(2 * world_size, device=device)
        source = torch.full((2,), float(rank + 1), device=device)
        group.allgather_into_tensor_coalesced([gathered], [source]).wait()

        # reduce_scatter_tensor: the sum of every rank's 2*world_size values,
        # scattered into world_size pieces of 2.
        reduced = torch.empty(2, device=device)
        scatter_source = torch.full((2 * world_size,), float(rank + 1), device=device)
        group.reduce_scatter_tensor_coalesced([reduced], [scatter_source]).wait()

        results.put(
            (
                rank,
                [float(value) for value in gathered.cpu().tolist()],
                [float(value) for value in reduced.cpu().tolist()],
            )
        )
    finally:
        dist.destroy_process_group()


def test_coalesced_collectives_on_two_flagos_ranks():
    if torch_fl.flagos.device_count() < _WORLD_SIZE:
        pytest.skip("needs two flagos devices")

    port = _free_port()
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    workers = [
        context.Process(target=_worker, args=(rank, _WORLD_SIZE, port, results))
        for rank in range(_WORLD_SIZE)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(_TIMEOUT_S)
    try:
        for worker in workers:
            assert worker.exitcode == 0, f"rank exited with {worker.exitcode}"
        received = {
            rank: (gathered, reduced)
            for rank, gathered, reduced in (
                results.get(timeout=10) for _ in range(_WORLD_SIZE)
            )
        }
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()

    # Each rank contributes [r+1, r+1]; the gather concatenates rank order.
    expected_gather = [1.0, 1.0, 2.0, 2.0]
    # Every rank's values sum to 1 + 2 = 3.
    expected_reduce = [3.0, 3.0]
    for rank in range(_WORLD_SIZE):
        gathered, reduced = received[rank]
        assert gathered == expected_gather, (rank, gathered)
        assert reduced == expected_reduce, (rank, reduced)
