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

"""Completion queries for BPU streams and events under async execution.

With ``FLAGOS_S600_ASYNC=1`` elementwise submissions are enqueued on the
runtime stream and the copy path materialises its output only when the runtime
drains. ``StreamQuery`` and ``EventQuery`` must report that work as pending
until it has actually completed, and complete only after synchronisation; they
must never report success just because the submission call returned.

The copy path (``s600_run_async``) is used so the pending state is
deterministic: a queued job is not drained until an explicit stream/event/device
synchronisation (unless the ring or inflight queue overflows, which these tests
avoid by keeping the job count small).
"""

from __future__ import annotations

import pytest
import torch

torch_fl = pytest.importorskip("torch_fl")

import torch_fl.flagos as flagos  # noqa: E402

on_bpu = pytest.mark.skipif(
    torch_fl._build_accelerator() not in ("bpu", "drobotics"),
    reason="requires a build with FLAGOS_ACCELERATOR=bpu",
)

pytestmark = on_bpu

_ELEMS = 1024
_JOBS = 2


@pytest.fixture
def async_copy_env(monkeypatch):
    """Enable async submission and keep small tensors on the copy path."""
    monkeypatch.setenv("FLAGOS_S600_ASYNC", "1")
    # The runtime default is 16 KiB; make the intent explicit so a change to
    # the default does not silently move these tests to the zero-copy path.
    monkeypatch.setenv("FLAGOS_S600_COPY_MAX_BYTES", "65536")
    # A tiny-tensor host fast path would run the op synchronously and never
    # exercise the async completion query.
    monkeypatch.delenv("FLAGOS_S600_HOST_MAX_ELEMS", raising=False)
    flagos.synchronize()
    try:
        yield
    finally:
        flagos.synchronize()


def _copy_inputs():
    x = torch.ones(_ELEMS, device="flagos")
    y = torch.ones(_ELEMS, device="flagos")
    # Clear any setup work so the only pending work is what each test queues.
    flagos.synchronize()
    return x, y


def _enqueue_pending_copy(x, y, jobs=_JOBS):
    # Keep every output alive: releasing one could let the allocator reuse its
    # range while the copy-out is still pending.
    return [x + y for _ in range(jobs)]


def _new_event(enable_timing=True):
    return torch.Event(device="flagos", enable_timing=enable_timing)


def test_stream_query_reports_pending_then_complete(async_copy_env):
    stream = flagos.current_stream()
    x, y = _copy_inputs()
    assert stream.query() is True

    outputs = _enqueue_pending_copy(x, y)
    assert stream.query() is False
    # The guard query reads the same registry as flagos.current_stream().
    assert torch.accelerator.current_stream(0).query() is False

    stream.synchronize()
    assert stream.query() is True
    torch.testing.assert_close(outputs[0].cpu(), torch.full((_ELEMS,), 2.0))
    torch.testing.assert_close(outputs[-1].cpu(), torch.full((_ELEMS,), 2.0))


def test_disabling_async_does_not_drop_pending_copies(async_copy_env, monkeypatch):
    stream = flagos.current_stream()
    outputs = _enqueue_pending_copy(*_copy_inputs())
    monkeypatch.setenv("FLAGOS_S600_ASYNC", "0")
    assert not stream.query()
    stream.synchronize()
    assert stream.query()
    torch.testing.assert_close(outputs[-1].cpu(), torch.full((_ELEMS,), 2.0))


def test_event_query_reports_pending_then_complete(async_copy_env):
    stream = flagos.current_stream()
    x, y = _copy_inputs()
    event = _new_event()
    # An unrecorded torch.Event has no outstanding work. The FlagOS wrapper's
    # legacy pre-record behavior is covered separately below.
    assert event.query() is True

    outputs = _enqueue_pending_copy(x, y)
    event.record(stream)
    assert event.query() is False

    stream.synchronize()
    assert event.query() is True
    torch.testing.assert_close(outputs[0].cpu(), torch.full((_ELEMS,), 2.0))


def test_event_record_before_work_is_not_blocked_by_later_work(async_copy_env):
    stream = flagos.current_stream()
    x, y = _copy_inputs()
    event = _new_event()

    event.record(stream)
    assert event.query() is True

    outputs = _enqueue_pending_copy(x, y)
    # The event precedes the submissions: it must stay complete, while a
    # second record after them captures the pending point.
    assert event.query() is True
    event.record(stream)
    assert event.query() is False

    event.synchronize()
    assert event.query() is True
    torch.testing.assert_close(outputs[-1].cpu(), torch.full((_ELEMS,), 2.0))


def test_event_synchronize_drains_its_recorded_point(async_copy_env):
    stream = flagos.current_stream()
    x, y = _copy_inputs()
    event = _new_event()

    outputs = _enqueue_pending_copy(x, y)
    event.record(stream)
    assert event.query() is False

    event.synchronize()
    assert event.query() is True
    torch.testing.assert_close(outputs[0].cpu(), torch.full((_ELEMS,), 2.0))


def test_owned_stream_query_is_complete_with_default_pending(async_copy_env):
    default = flagos.current_stream()
    owned = flagos.Stream(device=0)
    x, y = _copy_inputs()
    try:
        outputs = _enqueue_pending_copy(x, y)
        assert default.query() is False
        # Async submissions are restricted to the default stream; an owned
        # stream with no queued work is complete.
        assert owned.query() is True
    finally:
        default.synchronize()
    torch.testing.assert_close(outputs[0].cpu(), torch.full((_ELEMS,), 2.0))


def test_flagos_event_query_tracks_pending_async_work(async_copy_env):
    stream = flagos.current_stream()
    x, y = _copy_inputs()
    event = flagos.Event(enable_timing=True)
    assert event.query() is False

    outputs = _enqueue_pending_copy(x, y)
    event.record(stream)
    assert event.query() is False

    event.synchronize()
    assert event.query() is True
    torch.testing.assert_close(outputs[0].cpu(), torch.full((_ELEMS,), 2.0))


def test_query_without_async_stays_complete(monkeypatch):
    monkeypatch.delenv("FLAGOS_S600_ASYNC", raising=False)
    monkeypatch.delenv("FLAGOS_S600_HOST_MAX_ELEMS", raising=False)
    stream = flagos.current_stream()
    x = torch.ones(_ELEMS, device="flagos")
    y = torch.ones(_ELEMS, device="flagos")
    assert stream.query() is True
    event = _new_event()
    event.record(stream)
    assert event.query() is True
    out = x + y
    assert stream.query() is True
    assert event.query() is True
    torch.testing.assert_close(out.cpu(), torch.full((_ELEMS,), 2.0))
