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

"""BPU stream identity, current-stream and synchronization contract (Phase 0).

The S600 stream registry lives in torch_fl (csrc/aten/backends/bpu/s600_stream.cc)
and is reached from the runtime layer through the guard. These tests pin down
what torch can observe: real non-zero, distinct stream handles; per-thread
current-stream selection; query/synchronize; events; and the async debug
hook counters. All work is still synchronous with FLAGOS_S600_ASYNC=0, which is
the default, so outputs must match the pre-stream implementation exactly.
"""

from __future__ import annotations

import time

import pytest
import torch

torch_fl = pytest.importorskip("torch_fl")

import torch_fl.flagos as flagos  # noqa: E402
from torch_fl import _C  # noqa: E402

on_bpu = pytest.mark.skipif(
    torch_fl._build_accelerator() not in ("bpu", "drobotics"),
    reason="requires a build with FLAGOS_ACCELERATOR=bpu",
)


@on_bpu
def test_default_stream_has_a_real_handle():
    default = flagos.current_stream()
    raw = flagos.get_raw_stream()
    assert int(default.stream_id) != 0
    assert raw != 0
    assert raw == int(default.stream_id)
    # torch.accelerator reads the same registry through the device guard.
    assert torch.accelerator.current_stream(0).stream_id == default.stream_id


@on_bpu
def test_new_stream_is_distinct_and_nonzero():
    default = flagos.current_stream()
    first = flagos.Stream(device=0)
    second = flagos.Stream(device=0)
    assert int(first.stream_id) != 0
    assert int(second.stream_id) != 0
    assert first.stream_id != default.stream_id
    assert second.stream_id != default.stream_id
    assert first.stream_id != second.stream_id
    assert first.device_index == 0


@on_bpu
def test_set_current_stream_and_raw_handle():
    previous = flagos.current_stream()
    old_raw = flagos.get_raw_stream()
    stream = flagos.Stream(device=0)
    try:
        flagos.set_stream(stream)
        assert flagos.current_stream().stream_id == stream.stream_id
        assert flagos.get_raw_stream() == int(stream.stream_id)
        assert torch.accelerator.current_stream(0).stream_id == stream.stream_id
    finally:
        flagos.set_stream(previous)
    assert flagos.current_stream().stream_id == previous.stream_id
    assert flagos.get_raw_stream() == old_raw


@on_bpu
def test_stream_context_manager_restores_previous():
    previous = flagos.current_stream()
    stream = flagos.Stream(device=0)
    with flagos.stream(stream):
        assert flagos.current_stream().stream_id == stream.stream_id
        assert flagos.get_raw_stream() == int(stream.stream_id)
    assert flagos.current_stream().stream_id == previous.stream_id


@on_bpu
def test_query_and_synchronize():
    stream = flagos.Stream(device=0)
    assert stream.query() is True
    stream.synchronize()
    flagos.synchronize()
    torch.accelerator.synchronize()
    assert stream.query() is True


@on_bpu
def test_stream_selection_applies_to_ops():
    stream = flagos.Stream(device=0)
    x = torch.ones(32, device="flagos")
    y = torch.ones(32, device="flagos")
    with flagos.stream(stream):
        out = x + y
        assert flagos.get_raw_stream() == int(stream.stream_id)
        torch.testing.assert_close(out.cpu(), torch.full((32,), 2.0))
    # The op result is independent of which stream produced it in Phase 0.
    torch.testing.assert_close(out.cpu(), torch.full((32,), 2.0))


@on_bpu
def test_event_record_sync_query_and_wait():
    stream = flagos.Stream(device=0)
    start = flagos.Event(enable_timing=True)
    end = flagos.Event(enable_timing=True)
    assert start.query() is False
    start.record(stream)
    assert start.query() is True
    time.sleep(0.001)
    end.record(stream)
    assert end.query() is True
    start.synchronize()
    end.synchronize()
    end.wait(stream)
    assert start.elapsed_time(end) >= 0.0
    # The default stream may also be recorded without an explicit stream.
    implicit = flagos.Event()
    implicit.record()
    assert implicit.query() is True
    implicit.synchronize()


@on_bpu
def test_record_stream_accepts_the_new_stream():
    stream = flagos.Stream(device=0)
    tensor = torch.ones(16, device="flagos")
    # Reaches GuardImpl::recordDataPtrOnStream -> torch_fl allocator's
    # record_stream. No exception and the value is still intact.
    tensor.record_stream(stream)
    torch.testing.assert_close(tensor.cpu(), torch.ones(16))


@on_bpu
def test_async_debug_stats_count_sync_points(monkeypatch):
    monkeypatch.setenv("FLAGOS_S600_ASYNC_DEBUG", "1")
    monkeypatch.delenv("FLAGOS_S600_ASYNC", raising=False)
    _C._s600_async_debug_reset()
    try:
        x = torch.ones(64, device="flagos")
        y = torch.ones(64, device="flagos")
        z = x + y
        total = z.sum()
        host = z.cpu()
        stats = _C._s600_async_debug_stats()
    finally:
        _C._s600_async_debug_reset()
    assert stats.get("elementwise", 0) >= 1
    assert stats.get("small_op:sum", 0) >= 1
    assert stats.get("blocking_copy", 0) >= 1
    torch.testing.assert_close(host, torch.full((64,), 2.0))
    assert float(total.cpu()) == 128.0


@on_bpu
def test_async_env_does_not_change_results_in_phase0(monkeypatch):
    # Phase 0 has no enqueued work: flipping the flag must be behaviorally
    # invisible. Later phases replace the synchronous path and this test grows
    # into an async-vs-sync comparison.
    monkeypatch.setenv("FLAGOS_S600_ASYNC", "1")
    x = torch.arange(32, dtype=torch.float32).to("flagos")
    y = torch.ones(32, dtype=torch.float32).to("flagos")
    out = (x + y) * 2.0
    torch.testing.assert_close(
        out.cpu(), (torch.arange(32, dtype=torch.float32) + 1) * 2
    )
