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

"""An invalid capture mode must be rejected before any state changes.

``CUDAGraph.capture_begin`` routes the stream and sets the C-side capture flag
before launching the HIP capture. Looking the mode up afterwards left both
changes in effect on an invalid name, so later ``DeviceSynchronize`` calls could
return without synchronizing. Validate first.
"""

import pytest

import torch_fl  # noqa: F401  -- must precede torch: relinks the vendor libtorch

from torch_fl.flagos import cuda_graph

pytestmark = pytest.mark.skipif(
    cuda_graph._cuda_graph_binding_available(),
    reason="validates the ctypes HIP implementation (non-CUDA-binding builds)",
)


def test_invalid_capture_mode_leaves_stream_state_untouched(monkeypatch):
    graph = cuda_graph.CUDAGraph()
    try:
        calls = []
        monkeypatch.setattr(
            graph, "_route_stream", lambda stream: calls.append("route")
        )
        monkeypatch.setattr(
            graph, "_set_capturing", lambda stream: calls.append("capture")
        )

        with pytest.raises(KeyError):
            graph.capture_begin("not-a-mode")

        assert calls == []
    finally:
        graph.reset()
