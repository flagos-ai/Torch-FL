# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check collective results and work completion without a GPU communicator."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch

from torch_fl.comm import process_group as pg


@pytest.fixture
def gloo_store(monkeypatch):
    if not pg.dist.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    return pg.dist.HashStore()


@pytest.fixture
def single_rank(monkeypatch, gloo_store):
    if not hasattr(pg, "_SingleRankCollectives"):
        pytest.skip("NVIDIA Native Host single-rank collectives are unavailable")
    monkeypatch.setenv("GEMS_VENDOR", "nvidia")
    monkeypatch.setattr(
        pg._platform, "build_info", lambda: SimpleNamespace(uses_nvidia_sdk=True)
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    group = pg.ProcessGroupFlagOS(gloo_store, 0, 1, timedelta(seconds=5))
    group._set_group_name("single-rank")
    assert group.group_name == "single-rank"
    return group


@pytest.mark.parametrize("method", ["allreduce", "allreduce_coalesced", "reduce"])
def test_single_rank_reduction_preserves_values(single_rank, method):
    values = torch.tensor([1.5, -2.0])
    work = getattr(single_rank, method)([values])
    assert work.wait()
    assert work.get_future().value()[0] is values
    torch.testing.assert_close(values, torch.tensor([1.5, -2.0]))


def test_broadcast_uses_the_selected_root_tensor(single_rank):
    source = torch.arange(4)
    output = torch.empty_like(source)
    options = pg.dist.BroadcastOptions()
    options.rootTensor = 1
    assert single_rank.broadcast([output, source], options).wait()
    torch.testing.assert_close(output, source)


@pytest.mark.parametrize(
    "method, output_layout, input_layout",
    [
        ("allgather", "nested", "list"),
        ("allgather_coalesced", "nested", "list"),
        ("allgather_into_tensor_coalesced", "list", "list"),
        ("_allgather_base", "tensor", "tensor"),
        ("gather", "nested", "list"),
        ("reduce_scatter", "list", "nested"),
        ("_reduce_scatter_base", "tensor", "tensor"),
        ("reduce_scatter_tensor_coalesced", "list", "list"),
        ("scatter", "list", "nested"),
        ("alltoall", "list", "list"),
    ],
)
def test_single_rank_collective_copies_into_the_callers_buffer(
    single_rank, method, output_layout, input_layout
):
    values = torch.arange(6).reshape(2, 3).T
    output = torch.empty((3, 4), dtype=values.dtype)[:, ::2]
    layouts = {
        "tensor": lambda value: value,
        "list": lambda value: [value],
        "nested": lambda value: [[value]],
    }

    work = getattr(single_rank, method)(
        layouts[output_layout](output), layouts[input_layout](values)
    )

    assert work.wait()
    assert work.get_future().value()[0] is output
    torch.testing.assert_close(output, values)


def test_single_rank_all_to_all_checks_split_sizes(single_rank):
    source = torch.arange(4)
    output = torch.empty_like(source)
    assert single_rank.alltoall_base(output, source, [4], [4]).wait()
    torch.testing.assert_close(output, source)
    with pytest.raises(RuntimeError, match="one full split"):
        single_rank.alltoall_base(output, source, [2, 2], [4])


def test_single_rank_reports_incompatible_buffers_and_root(single_rank):
    source = torch.arange(2)
    with pytest.raises(RuntimeError, match="matching buffers"):
        single_rank._allgather_base(torch.empty(2), source)
    with pytest.raises(RuntimeError, match="single-rank collective buffer"):
        single_rank.allgather([[source, source]], [source])
    options = pg.dist.BroadcastOptions()
    options.rootRank = 1
    with pytest.raises(ValueError, match="root rank 0"):
        single_rank.broadcast([source], options)
    options.rootRank = 0
    options.rootTensor = 1
    with pytest.raises(ValueError, match="root tensor"):
        single_rank.broadcast([source], options)


def test_single_rank_barrier_synchronizes_the_requested_devices(
    single_rank, monkeypatch
):
    synchronized = []
    monkeypatch.setattr(torch.accelerator, "synchronize", synchronized.append)
    options = pg.dist.BarrierOptions()
    options.device_ids = [2, 3]
    assert single_rank.barrier(options).wait()
    assert synchronized == [2, 3]


def test_staged_gloo_preserves_cpu_tensor_collectives(gloo_store):
    backend = pg.dist.ProcessGroupGloo(gloo_store, 0, 1, timeout=timedelta(seconds=5))
    staged = pg._HostStagedGloo(backend)
    source = torch.arange(4)
    outputs = [torch.empty_like(source), torch.empty_like(source)]

    work = staged.allgather_into_tensor_coalesced(
        outputs, [source, source + 1], pg._c10d.AllgatherOptions()
    )

    assert work.wait()
    assert staged.c10d_backend is backend
    torch.testing.assert_close(outputs[0], source)
    torch.testing.assert_close(outputs[1], source + 1)


@pytest.fixture
def nvidia_gloo_groups(gloo_store, monkeypatch):
    """Use the NVIDIA routing fallback with a real two-rank Gloo backend."""
    monkeypatch.setenv("GEMS_VENDOR", "nvidia")
    monkeypatch.setenv("FLAGOS_DIST_STAGED_GLOO", "1")
    monkeypatch.setattr(pg.ProcessGroupFlagOS, "_try_build_flagcx", lambda *args: False)
    monkeypatch.setattr(pg.ProcessGroupFlagOS, "_try_build_nccl", lambda *args: False)
    monkeypatch.setattr(pg, "_STAGED_GLOO_WARNED", True)

    def create(rank):
        return pg.ProcessGroupFlagOS(gloo_store, rank, 2, timedelta(seconds=5))

    with ThreadPoolExecutor(max_workers=2) as executor:
        groups = list(executor.map(create, [0, 1]))
        assert all(group._view_fn is None for group in groups)
        yield groups, executor


def test_nvidia_gloo_allgather_into_tensor_coalesced(nvidia_gloo_groups):
    groups, executor = nvidia_gloo_groups

    def gather(rank):
        group = groups[rank]
        first = torch.full((2,), float(rank))
        second = first + 4
        outputs = [torch.empty(4), torch.empty(4)]
        assert group.allgather_into_tensor_coalesced(outputs, [first, second]).wait()
        return outputs

    for outputs in executor.map(gather, [0, 1]):
        torch.testing.assert_close(outputs[0], torch.tensor([0.0, 0.0, 1.0, 1.0]))
        torch.testing.assert_close(outputs[1], torch.tensor([4.0, 4.0, 5.0, 5.0]))


def test_nvidia_gloo_reduce_and_scatter_propagate_root(nvidia_gloo_groups):
    groups, executor = nvidia_gloo_groups

    def scatter_and_reduce(rank):
        group = groups[rank]
        options = pg._c10d.ScatterOptions()
        options.rootRank = 1
        scattered = torch.empty(2)
        chunks = [[torch.tensor([1.0, 2.0]), torch.tensor([4.0, 8.0])]]
        assert group.scatter([scattered], chunks if rank == 1 else [], options).wait()
        check = scattered.clone()
        reduce = pg._c10d.ReduceOptions()
        reduce.rootRank = 1
        assert group.reduce([check], reduce).wait()
        return scattered, check

    (first, _), (second, total) = executor.map(scatter_and_reduce, [0, 1])
    torch.testing.assert_close(first, torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(second, torch.tensor([4.0, 8.0]))
    torch.testing.assert_close(total, first + second)
