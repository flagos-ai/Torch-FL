# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import torch_fl  # noqa: F401
from torch_fl._platform import build_info

DEVICE = torch.device("flagos:0")
MIB = 1 << 20

pytestmark = pytest.mark.skipif(
    not build_info().uses_nvidia_sdk or not torch.flagos.is_available(),
    reason="requires NVIDIA SDK Native Host with a flagos device",
)


@pytest.fixture(autouse=True)
def _clean_cache():
    torch.flagos.empty_cache()
    yield
    torch.flagos.empty_cache()


@pytest.mark.parametrize(
    ("request_mib", "charged_mib"),
    [(224, 224), (192, 192), (112, 112), (254, 254), (255, 256)],
)
def test_large_segment_splits_only_for_reusable_tails(request_mib, charged_mib):
    with torch.flagos.device(0), torch.flagos.stream(torch.flagos.Stream()):
        before = torch.flagos.memory_stats()
        cached = torch.empty(256 * MIB, dtype=torch.uint8, device=DEVICE)
        ptr = cached.data_ptr()
        del cached
        baseline = torch.flagos.memory_stats()
        _assert_stats(baseline, before, allocated_delta=0, malloc_delta=1)
        assert baseline["reserved_bytes"] - before["reserved_bytes"] == 256 * MIB

        target = torch.empty(request_mib * MIB, dtype=torch.uint8, device=DEVICE)
        assert target.data_ptr() == ptr
        during = torch.flagos.memory_stats()
        assert during["reserved_bytes"] == baseline["reserved_bytes"]
        _assert_stats(during, baseline, allocated_delta=charged_mib * MIB)
        del target
        _assert_stats(torch.flagos.memory_stats(), baseline, allocated_delta=0)
        whole = torch.empty(256 * MIB, dtype=torch.uint8, device=DEVICE)
        assert whole.data_ptr() == ptr
        _assert_stats(torch.flagos.memory_stats(), baseline, allocated_delta=256 * MIB)


def test_large_segment_reuses_tail_and_coalesces():
    with torch.flagos.device(0), torch.flagos.stream(torch.flagos.Stream()):
        first = torch.empty(128 * MIB, dtype=torch.uint8, device=DEVICE)
        ptr = first.data_ptr()
        del first
        baseline = torch.flagos.memory_stats()
        head = torch.full((118 * MIB,), 41, dtype=torch.uint8, device=DEVICE)
        assert head.data_ptr() == ptr
        _assert_stats(torch.flagos.memory_stats(), baseline, allocated_delta=118 * MIB)
        tail = torch.full((10 * MIB,), 73, dtype=torch.uint8, device=DEVICE)
        assert tail.data_ptr() == ptr + 118 * MIB
        during = torch.flagos.memory_stats()
        _assert_stats(during, baseline, allocated_delta=128 * MIB)
        assert during["reserved_bytes"] == baseline["reserved_bytes"]
        assert (tail.cpu() == 73).all()
        del tail
        _assert_stats(torch.flagos.memory_stats(), baseline, allocated_delta=118 * MIB)
        assert (head.cpu() == 41).all()
        del head
        _assert_stats(torch.flagos.memory_stats(), baseline, allocated_delta=0)
        merged = torch.empty(128 * MIB, dtype=torch.uint8, device=DEVICE)
        assert merged.data_ptr() == ptr
        _assert_stats(torch.flagos.memory_stats(), baseline, allocated_delta=128 * MIB)


def test_nvidia_large_block_not_reused_across_streams():
    with torch.flagos.device(0):
        producer = torch.flagos.Stream()
        consumer = torch.flagos.Stream()
        with torch.flagos.stream(producer):
            before = torch.flagos.memory_stats()
            cached = torch.empty(256 * MIB, dtype=torch.uint8, device=DEVICE)
            cached_ptr = cached.data_ptr()
            del cached
            cached_stats = torch.flagos.memory_stats()

        with torch.flagos.stream(consumer):
            target = torch.empty(224 * MIB, dtype=torch.uint8, device=DEVICE)
            target_ptr = target.data_ptr()
            during = torch.flagos.memory_stats()
            del target

        assert target_ptr != cached_ptr
        assert during["num_device_malloc"] - cached_stats["num_device_malloc"] == 1
        assert during["num_alloc_retries"] == before["num_alloc_retries"]
        assert during["allocated_bytes"] - cached_stats["allocated_bytes"] == 224 * MIB


def test_default_stream_keeps_large_segments_when_memory_is_available():
    with torch.flagos.device(0):
        cached = torch.full((128 * MIB,), 19, dtype=torch.uint8, device=DEVICE)
        copy = cached.clone()
        ptr = cached.data_ptr()
        del cached
        with torch.flagos.stream(torch.flagos.Stream()):
            other = torch.full((128 * MIB,), 41, dtype=torch.uint8, device=DEVICE)
        torch.flagos.synchronize()
        assert other.data_ptr() != ptr
        assert torch.all(copy == 19).item()
        assert torch.all(other == 41).item()


def test_side_stream_segment_stays_local_without_pressure():
    with torch.flagos.device(0):
        side = torch.flagos.Stream()
        with torch.flagos.stream(side):
            source = torch.full((128 * MIB,), 3, dtype=torch.uint8, device=DEVICE)
            pending = source.clone()
            address = source.data_ptr()
            del source
        target = torch.full((128 * MIB,), 11, dtype=torch.uint8, device=DEVICE)
        torch.flagos.synchronize()
        assert target.data_ptr() != address
        assert torch.all(pending == 3).item()
        assert torch.all(target == 11).item()


@pytest.mark.parametrize("keep_live", [False, True])
def test_large_segment_reuse_preserves_all_recorded_reads(keep_live):
    size = 128 * MIB
    with torch.flagos.device(0):
        owner = torch.flagos.Stream()
        readers = [torch.flagos.Stream(), torch.flagos.Stream()]
        with torch.flagos.stream(owner):
            src = torch.full((size,), 23, dtype=torch.uint8, device=DEVICE)
            src_ptr = src.data_ptr()
        copies = []
        for reader in readers:
            with torch.flagos.stream(reader):
                reader.wait_stream(owner)
                copies.append(src.clone())
                src.record_stream(reader)
        if not keep_live:
            del src
        before = torch.flagos.memory_stats()
        with torch.flagos.stream(owner):
            target = torch.full((size,), 71, dtype=torch.uint8, device=DEVICE)
            during = torch.flagos.memory_stats()
        torch.flagos.synchronize()
        assert (target.data_ptr() != src_ptr) is keep_live
        if keep_live:
            assert torch.all(src == 23).item()
        assert during["reserved_bytes"] - before["reserved_bytes"] == size * keep_live
        _assert_stats(during, before, allocated_delta=size, malloc_delta=int(keep_live))
        assert all(torch.all(t == 23).item() for t in copies)
        assert torch.all(target == 71).item()


def _assert_stats(stats, baseline, *, allocated_delta, malloc_delta=0, free_delta=0):
    assert stats["allocated_bytes"] - baseline["allocated_bytes"] == allocated_delta
    assert stats["num_device_malloc"] - baseline["num_device_malloc"] == malloc_delta
    assert stats["num_device_free"] - baseline["num_device_free"] == free_delta
    assert stats["num_alloc_retries"] == baseline["num_alloc_retries"]


def test_larger_allocation_keeps_other_cached_segments():
    with torch.flagos.device(0), torch.flagos.stream(torch.flagos.Stream()):
        sizes = [64, 128, 192]
        cached = [torch.empty(n * MIB, dtype=torch.uint8, device=DEVICE) for n in sizes]
        addresses = [t.data_ptr() for t in cached]
        del cached
        before = torch.flagos.memory_stats()
        large = torch.empty(300 * MIB, dtype=torch.uint8, device=DEVICE)
        reused = [torch.empty(n * MIB, dtype=torch.uint8, device=DEVICE) for n in sizes]
        assert [t.data_ptr() for t in reused] == addresses
        _assert_stats(
            torch.flagos.memory_stats(),
            before,
            allocated_delta=large.numel() + sum(sizes) * MIB,
            malloc_delta=1,
        )


def test_nvidia_320mib_early_split_coalesce_and_merged_reuse():
    with torch.flagos.device(0):
        stream = torch.flagos.Stream()
        with torch.flagos.stream(stream):
            before = torch.flagos.memory_stats()
            cached = torch.empty(320 * MIB, dtype=torch.uint8, device=DEVICE)
            cached_ptr = cached.data_ptr()
            del cached
            cached_stats = torch.flagos.memory_stats()
            _assert_stats(cached_stats, before, allocated_delta=0, malloc_delta=1)

            first = torch.empty(192 * MIB, dtype=torch.uint8, device=DEVICE)
            first_ptr = first.data_ptr()
            assert first_ptr == cached_ptr
            _assert_stats(
                torch.flagos.memory_stats(), cached_stats, allocated_delta=192 * MIB
            )

            rest = torch.empty(128 * MIB, dtype=torch.uint8, device=DEVICE)
            rest_ptr = rest.data_ptr()
            assert rest_ptr == cached_ptr + 192 * MIB
            _assert_stats(
                torch.flagos.memory_stats(), cached_stats, allocated_delta=320 * MIB
            )

            del first
            del rest
            _assert_stats(torch.flagos.memory_stats(), cached_stats, allocated_delta=0)

            merged = torch.empty(320 * MIB, dtype=torch.uint8, device=DEVICE)
            merged_ptr = merged.data_ptr()
            assert merged_ptr == cached_ptr
            _assert_stats(
                torch.flagos.memory_stats(), cached_stats, allocated_delta=320 * MIB
            )
            del merged


def test_smallest_same_stream_fit_preserves_larger_segment():
    with torch.flagos.device(0), torch.flagos.stream(torch.flagos.Stream()):
        before = torch.flagos.memory_stats()
        small = torch.empty(256 * MIB, dtype=torch.uint8, device=DEVICE)
        large = torch.empty(320 * MIB, dtype=torch.uint8, device=DEVICE)
        small_ptr, large_ptr = small.data_ptr(), large.data_ptr()
        _assert_stats(
            torch.flagos.memory_stats(),
            before,
            allocated_delta=576 * MIB,
            malloc_delta=2,
        )
        del small, large
        baseline = torch.flagos.memory_stats()
        _assert_stats(baseline, before, allocated_delta=0, malloc_delta=2)
        assert baseline["reserved_bytes"] - before["reserved_bytes"] == 576 * MIB

        target = torch.empty(192 * MIB, dtype=torch.uint8, device=DEVICE)
        assert target.data_ptr() == small_ptr
        _assert_stats(torch.flagos.memory_stats(), baseline, allocated_delta=192 * MIB)
        tail = torch.empty(64 * MIB, dtype=torch.uint8, device=DEVICE)
        assert tail.data_ptr() == small_ptr + 192 * MIB
        _assert_stats(torch.flagos.memory_stats(), baseline, allocated_delta=256 * MIB)
        del tail, target
        _assert_stats(torch.flagos.memory_stats(), baseline, allocated_delta=0)

        merged = torch.empty(256 * MIB, dtype=torch.uint8, device=DEVICE)
        intact = torch.empty(320 * MIB, dtype=torch.uint8, device=DEVICE)
        assert merged.data_ptr() == small_ptr
        assert intact.data_ptr() == large_ptr
        after = torch.flagos.memory_stats()
        _assert_stats(after, baseline, allocated_delta=576 * MIB)
        assert after["reserved_bytes"] == baseline["reserved_bytes"]


def test_nvidia_suballocations_preserve_padding_and_merge():
    # Six non-aligned requests fit one 20 MiB segment at block granularity.
    n = 3 * MIB + 17
    with torch.flagos.device(0), torch.flagos.stream(torch.flagos.Stream()):
        before = torch.flagos.memory_stats()
        values = [torch.empty(n, dtype=torch.uint8, device=DEVICE) for _ in range(6)]
        first = values[0].data_ptr()
        live = torch.flagos.memory_stats()
        _assert_stats(live, before, allocated_delta=6 * (3 * MIB + 512), malloc_delta=1)
        assert live["reserved_bytes"] - before["reserved_bytes"] == 20 * MIB
        for i in range(6):
            values[i].fill_(i + 1)
        ptr = values[2].data_ptr()
        del values[2]
        recycled = torch.empty(n, device=DEVICE, dtype=torch.uint8)
        assert recycled.data_ptr() == ptr
        recycled.zero_()
        assert all((x.cpu() == i).all() for x, i in zip(values, [1, 2, 4, 5, 6]))
        del recycled, values
        merged = torch.empty(20 * MIB, device=DEVICE, dtype=torch.uint8)
        assert merged.data_ptr() == first
        _assert_stats(
            torch.flagos.memory_stats(),
            before,
            allocated_delta=20 * MIB,
            malloc_delta=1,
        )


def test_nvidia_split_tail_stays_on_its_stream():
    with torch.flagos.device(0):
        producer, consumer = torch.flagos.Stream(), torch.flagos.Stream()
        n = 3 * MIB - 17
        with torch.flagos.stream(producer):
            first = torch.empty(n, dtype=torch.uint8, device=DEVICE)
            first.fill_(31)
            second = torch.empty(n, dtype=torch.uint8, device=DEVICE)
            ptr = second.data_ptr()
            del second
        with torch.flagos.stream(consumer):
            other = torch.empty(n, dtype=torch.uint8, device=DEVICE)
            assert other.data_ptr() != ptr
            other.fill_(47)
        with torch.flagos.stream(producer):
            again = torch.empty(n, dtype=torch.uint8, device=DEVICE)
            assert again.data_ptr() == ptr
            again.fill_(73)
        torch.flagos.synchronize()
        for x, expected in [(first, 31), (other, 47), (again, 73)]:
            assert (x.cpu() == expected).all()


@pytest.mark.parametrize("mode", ["released", "live", "foreign"])
def test_pending_split_reuse_respects_readers_and_stream_ownership(mode):
    size = 32 * MIB
    with torch.flagos.device(0):
        owner = torch.flagos.Stream()
        readers = [torch.flagos.Stream(), torch.flagos.Stream()]
        with torch.flagos.stream(owner):
            whole = torch.empty(2 * size, dtype=torch.uint8, device=DEVICE)
            ptr = whole.data_ptr()
            del whole
            head = torch.full((size,), 23, dtype=torch.uint8, device=DEVICE)
            tail = torch.full((size,), 59, dtype=torch.uint8, device=DEVICE)
            assert head.data_ptr() == ptr
            assert tail.data_ptr() == ptr + size

        copies = []
        for reader in readers:
            with torch.flagos.stream(reader):
                reader.wait_stream(owner)
                copies.append(head.clone())
                head.record_stream(reader)
        if mode != "live":
            del head
        before = torch.flagos.memory_stats()
        stream = torch.flagos.Stream() if mode == "foreign" else owner
        with torch.flagos.stream(stream):
            target = torch.full((size,), 71, dtype=torch.uint8, device=DEVICE)
        during = torch.flagos.memory_stats()
        reused = mode == "released"
        assert (target.data_ptr() == ptr) is reused
        _assert_stats(
            during, before, allocated_delta=size, malloc_delta=int(not reused)
        )
        assert during["reserved_bytes"] - before["reserved_bytes"] == (
            0 if reused else size
        )
        torch.flagos.synchronize()
        assert all((copy.cpu() == 23).all() for copy in copies)
        assert (tail.cpu() == 59).all()
        assert (target.cpu() == 71).all()
        if mode == "live":
            assert (head.cpu() == 23).all()
            del head
        del target, tail
        before_merge = torch.flagos.memory_stats()
        with torch.flagos.stream(owner):
            merged = torch.empty(2 * size, dtype=torch.uint8, device=DEVICE)
        assert merged.data_ptr() == ptr
        _assert_stats(
            torch.flagos.memory_stats(), before_merge, allocated_delta=2 * size
        )


def test_host_memory_stats():
    assert torch.version.cuda is None
    memory = torch.cuda.memory
    host_memory_stats = memory.host_memory_stats
    memory.reset_accumulated_host_memory_stats()
    memory.reset_peak_host_memory_stats()
    initial = host_memory_stats()
    base = initial["allocated_bytes.current"]
    blocks = initial["allocations.current"]
    empty = torch.empty(0, pin_memory=True)
    assert empty.numel() == 0
    assert host_memory_stats() == initial

    pinned = torch.empty(4096, dtype=torch.uint8, pin_memory=True)
    assert pinned.is_pinned()
    view = pinned[:1]
    del pinned
    stats = memory.host_memory_stats_as_nested_dict()
    assert (
        stats["allocated_bytes"]
        == stats["active_bytes"]
        == {
            "current": base + 4096,
            "peak": base + 4096,
            "allocated": 4096,
            "freed": 0,
        }
    )
    assert stats["allocations"] == stats["active_requests"]
    assert stats["allocations"]["current"] == blocks + 1
    assert stats["host_alloc_time"]["count"] == stats["num_host_alloc"] == 1
    assert stats["host_alloc_time"]["avg"] == stats["host_alloc_time"]["total"]
    assert stats["host_free_time"]["count"] == stats["num_host_free"] == 0

    memory.reset_accumulated_host_memory_stats()
    assert host_memory_stats()["allocated_bytes.current"] == base + 4096
    del view
    released = host_memory_stats()
    assert released["allocated_bytes.current"] == base
    assert released["allocated_bytes.peak"] == base + 4096
    assert released["allocated_bytes.allocated"] == released["num_host_alloc"] == 0
    assert released["allocated_bytes.freed"] == 4096
    assert released["allocations.current"] == blocks
    assert released["host_free_time.count"] == released["num_host_free"] == 1
    memory.reset_peak_host_memory_stats()
    reset = host_memory_stats()
    assert reset["allocated_bytes.peak"] == base
    assert reset["allocations.peak"] == blocks
    assert reset["allocated_bytes.freed"] == 4096
    assert reset["host_free_time.max"] == 0
