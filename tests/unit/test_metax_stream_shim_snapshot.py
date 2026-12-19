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

"""The MetaX stream shim snapshots its handle at construction time.

``torch.cuda.StreamContext`` saves ``torch.cuda.current_stream()`` on entry and
restores it on exit. The shim used to read the live per-thread/per-device
selection on every ``.cuda_stream`` / ``.stream_id`` access, so a shim saved as
``src_prev_stream`` by an outer ``with torch.cuda.stream(A)`` would report stream
B after an inner ``with torch.cuda.stream(B)`` selected it -- and the outer exit
would restore B instead of A.

This is a pure-logic regression: the shim is exercised with a fake "real" stream
and a mutable selection table, no MetaX device required.
"""

import torch_fl  # noqa: F401  -- must precede torch

from torch_fl.accelerator.metax import _metax_compat as compat


class _FakeReal:
    """A stand-in for the real torch.cuda.Stream the shim delegates to."""

    def __init__(self, handle):
        self.cuda_stream = handle
        self.stream_id = handle


def test_shim_snapshots_the_selected_handle(monkeypatch):
    # selection table keyed by device index, as _selected_handles returns
    selected = {0: 111}
    monkeypatch.setattr(compat, "_selected_handles", lambda: selected)
    monkeypatch.setattr(compat, "_real_stream", lambda index: _FakeReal(0))

    shim = compat._MetaxStreamShim(0)
    assert shim.cuda_stream == 111
    assert shim.stream_id == 111

    # An inner context selecting another stream must not change what the shim
    # denotes: the shim was snapshotted and keeps reporting the old handle.
    selected[0] = 222
    assert shim.cuda_stream == 111
    assert shim.stream_id == 111


def test_shim_falls_back_to_the_real_stream_when_nothing_selected(monkeypatch):
    monkeypatch.setattr(compat, "_selected_handles", lambda: {})
    monkeypatch.setattr(compat, "_real_stream", lambda index: _FakeReal(777))

    shim = compat._MetaxStreamShim(0)
    assert shim.cuda_stream == 777
    assert shim.stream_id == 777
