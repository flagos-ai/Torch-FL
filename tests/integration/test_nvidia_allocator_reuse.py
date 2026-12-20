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
    ("request_mib", "reused"),
    [(224, True), (192, False), (112, False)],
)
def test_nvidia_large_block_reuse_bounds(request_mib, reused):
    with torch.flagos.device(0):
        stream = torch.flagos.Stream()
        with torch.flagos.stream(stream):
            before = torch.flagos.memory_stats()
            cached = torch.empty(256 * MIB, dtype=torch.uint8, device=DEVICE)
            cached_ptr = cached.data_ptr()
            del cached
            cached_stats = torch.flagos.memory_stats()
            assert cached_stats["allocated_bytes"] == before["allocated_bytes"]

            target = torch.empty(request_mib * MIB, dtype=torch.uint8, device=DEVICE)
            target_ptr = target.data_ptr()
            during = torch.flagos.memory_stats()
            del target

            assert (target_ptr == cached_ptr) is reused
            assert during["num_device_malloc"] - cached_stats["num_device_malloc"] == (
                0 if reused else 1
            )
            assert during["num_alloc_retries"] == before["num_alloc_retries"]
            expected = 256 * MIB if reused else request_mib * MIB
            assert (
                during["allocated_bytes"] - cached_stats["allocated_bytes"] == expected
            )


def test_large_segment_kept_for_large_request_without_pressure():
    with torch.flagos.device(0), torch.flagos.stream(torch.flagos.Stream()):
        first = torch.empty(128 * MIB, dtype=torch.uint8, device=DEVICE)
        ptr = first.data_ptr()
        del first
        smaller = torch.empty(118 * MIB, dtype=torch.uint8, device=DEVICE)
        assert smaller.data_ptr() != ptr
        again = torch.empty(128 * MIB, dtype=torch.uint8, device=DEVICE)
        assert again.data_ptr() == ptr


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


def test_large_segment_reuse_preserves_all_recorded_reads():
    with torch.flagos.device(0):
        owner = torch.flagos.Stream()
        readers = [torch.flagos.Stream(), torch.flagos.Stream()]
        with torch.flagos.stream(owner):
            src = torch.full((128 * MIB,), 23, dtype=torch.uint8, device=DEVICE)
        copies = []
        for reader in readers:
            with torch.flagos.stream(reader):
                reader.wait_stream(owner)
                copies.append(src.clone())
                src.record_stream(reader)
        del src
        with torch.flagos.stream(owner):
            target = torch.full((128 * MIB,), 71, dtype=torch.uint8, device=DEVICE)
        torch.flagos.synchronize()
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


def test_nvidia_dual_candidate_rejects_256mib_and_splits_320mib_in_order():
    with torch.flagos.device(0):
        stream = torch.flagos.Stream()
        with torch.flagos.stream(stream):
            before = torch.flagos.memory_stats()
            small = torch.empty(256 * MIB, dtype=torch.uint8, device=DEVICE)
            small_ptr = small.data_ptr()
            large = torch.empty(320 * MIB, dtype=torch.uint8, device=DEVICE)
            large_ptr = large.data_ptr()
            _assert_stats(
                torch.flagos.memory_stats(),
                before,
                allocated_delta=576 * MIB,
                malloc_delta=2,
            )
            del small
            del large
            cached_stats = torch.flagos.memory_stats()
            _assert_stats(cached_stats, before, allocated_delta=0, malloc_delta=2)

            target = torch.empty(192 * MIB, dtype=torch.uint8, device=DEVICE)
            target_ptr = target.data_ptr()
            assert target_ptr == large_ptr
            assert target_ptr != small_ptr
            _assert_stats(
                torch.flagos.memory_stats(), cached_stats, allocated_delta=192 * MIB
            )

            tail = torch.empty(128 * MIB, dtype=torch.uint8, device=DEVICE)
            tail_ptr = tail.data_ptr()
            assert tail_ptr == large_ptr + 192 * MIB
            _assert_stats(
                torch.flagos.memory_stats(), cached_stats, allocated_delta=320 * MIB
            )

            del tail
            del target
            _assert_stats(torch.flagos.memory_stats(), cached_stats, allocated_delta=0)

            reused = torch.empty(256 * MIB, dtype=torch.uint8, device=DEVICE)
            reused_ptr = reused.data_ptr()
            assert reused_ptr == small_ptr
            _assert_stats(
                torch.flagos.memory_stats(), cached_stats, allocated_delta=256 * MIB
            )
            del reused
