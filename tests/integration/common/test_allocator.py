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

"""Allocator contract: a documented stats key set and a working free/cache path.

The documented key set is the interface other tooling reads; this file asserts
it is a superset of the nine documented keys and that the byte counts obey the
invariants (peaks never trail the current counters). Whether a chip caches
memory or reports zero at start is a vendor detail and is not asserted.
"""

import pytest
import torch

import torch_fl

DEVICE = "flagos:0"

#: The nine keys torch_fl.flagos.memory_stats() documents.
DOCUMENTED_KEYS = (
    "allocated_bytes",
    "reserved_bytes",
    "peak_allocated_bytes",
    "peak_reserved_bytes",
    "num_alloc_calls",
    "num_free_calls",
    "num_device_malloc",
    "num_device_free",
    "num_alloc_retries",
)


@pytest.mark.anyplatform
def test_memory_stats_covers_the_documented_keys():
    stats = torch_fl.flagos.memory_stats()
    assert set(DOCUMENTED_KEYS) <= set(stats)
    for key in DOCUMENTED_KEYS:
        assert isinstance(stats[key], int), f"{key} is not an int"


@pytest.mark.anyplatform
def test_allocated_never_exceeds_reserved_peaks():
    stats = torch_fl.flagos.memory_stats()
    assert stats["peak_allocated_bytes"] >= stats["allocated_bytes"]
    assert stats["peak_reserved_bytes"] >= stats["reserved_bytes"]


@pytest.mark.anyplatform
def test_alloc_free_round_trip():
    torch_fl.flagos.empty_cache()
    base = torch_fl.flagos.memory_stats()["allocated_bytes"]
    buffer = torch.empty(4 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)
    allocated = torch_fl.flagos.memory_stats()["allocated_bytes"]
    assert allocated >= base
    assert torch_fl.flagos.memory_allocated() == allocated
    del buffer
    # empty_cache is idempotent and must be safe to call on an idle allocator.
    torch_fl.flagos.empty_cache()
    torch_fl.flagos.empty_cache()


@pytest.mark.anyplatform
def test_torch_accelerator_memory_api_uses_flagos_allocator():
    accelerator = torch.accelerator.current_accelerator(check_available=True)
    assert accelerator.type == "flagos"
    torch.accelerator.empty_cache()
    buffer = torch.empty(1024 * 1024, dtype=torch.uint8, device=DEVICE)
    allocated = torch_fl.flagos.memory_allocated()
    assert torch.accelerator.memory_allocated(accelerator) == allocated
    assert (
        torch.accelerator.memory_reserved(accelerator)
        == torch_fl.flagos.memory_reserved()
    )
    torch.accelerator.reset_peak_memory_stats(accelerator)
    assert torch.accelerator.max_memory_allocated(accelerator) == allocated
    torch.accelerator.reset_accumulated_memory_stats(accelerator)
    stats = torch.accelerator.memory_stats(accelerator)
    assert stats["allocation.all.allocated"] == stats["allocation.all.freed"] == 0
    if hasattr(torch.accelerator, "get_memory_info"):
        free, total = torch.accelerator.get_memory_info(accelerator)
        assert 0 <= free <= total
        assert total == torch_fl.flagos.mem_get_info()[1]
    del buffer
    torch.accelerator.empty_cache()


@pytest.mark.anyplatform
def test_reset_peak_memory_stats_flattens_the_peaks_to_current():
    torch_fl.flagos.reset_peak_memory_stats()
    stats = torch_fl.flagos.memory_stats()
    assert stats["peak_allocated_bytes"] == stats["allocated_bytes"]
    assert stats["peak_reserved_bytes"] == stats["reserved_bytes"]


@pytest.mark.anyplatform
def test_memory_reserved_matches_stats_after_a_live_allocation():
    buffer = torch.empty(1024 * 1024, dtype=torch.uint8, device=DEVICE)
    stats = torch_fl.flagos.memory_stats()
    assert torch_fl.flagos.memory_reserved() == stats["reserved_bytes"]
    assert stats["reserved_bytes"] >= stats["allocated_bytes"]
    del buffer


@pytest.mark.anyplatform
def test_record_stream_preserves_storage_lifetime_across_streams():
    """record_stream must protect storage for consumer work queued after the call."""
    producer = torch.Stream(device=DEVICE)
    consumer = torch.Stream(device=DEVICE)
    source = torch.ones((128, 128), dtype=torch.float32, device=DEVICE)
    torch.accelerator.synchronize(DEVICE)

    with producer:
        buf = source * 2.0
        # Register consumer before consumer kernels are enqueued; the allocator
        # must track stream usage until free rather than recording an early event.
        buf.record_stream(consumer)
        ready = producer.record_event()

    with consumer:
        consumer.wait_event(ready)
        busy = torch.ones((64, 64), dtype=torch.float32, device=DEVICE)
        for _ in range(4):
            busy = torch.mm(busy, busy) * (1.0 / 64.0)
        result = buf.sum()

    del buf

    with producer:
        overwrite = torch.full((128, 128), 9.0, dtype=torch.float32, device=DEVICE)

    producer.synchronize()
    consumer.synchronize()
    assert float(result.cpu()) == pytest.approx(128 * 128 * 2.0, rel=1e-4)
    assert float(overwrite[0, 0].cpu()) == pytest.approx(9.0)
    del busy, overwrite, result
