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

import pytest

import torch_fl
from torch_fl.accelerator.nvidia import _cuda_compat
from torch_fl.flagos import _streams


@pytest.mark.parametrize("raw_sentinel", [0, 1])
def test_stream_shim_maps_legacy_default_sentinels_to_zero(monkeypatch, raw_sentinel):
    monkeypatch.setattr(
        torch_fl._C,
        "_get_nvidia_current_raw_stream",
        lambda index: raw_sentinel,
        raising=False,
    )
    monkeypatch.setattr(_cuda_compat, "_real_stream", lambda index: None)
    shim = _cuda_compat._StreamShim(0)
    assert shim.cuda_stream == raw_sentinel
    assert shim.stream_id == 0


@pytest.mark.parametrize("raw_handle", [2, 0x7F001234])
def test_stream_shim_preserves_per_thread_and_non_default_handles(
    monkeypatch, raw_handle
):
    monkeypatch.setattr(
        torch_fl._C,
        "_get_nvidia_current_raw_stream",
        lambda index: raw_handle,
        raising=False,
    )
    monkeypatch.setattr(_cuda_compat, "_real_stream", lambda index: None)
    shim = _cuda_compat._StreamShim(0)
    assert shim.cuda_stream == raw_handle
    assert shim.stream_id == raw_handle


def test_guard_streams_create_allocates_separate_runtime_stream(monkeypatch):
    captured = []

    def fake_create(index, priority):
        captured.append((index, priority))
        return ("created", index, priority)

    monkeypatch.setattr(_streams, "create_guard_stream", fake_create)
    guard_streams = _streams._GuardStreams()
    assert guard_streams.create(0, -1) == ("created", 0, -1)
    assert captured == [(0, -1)]
