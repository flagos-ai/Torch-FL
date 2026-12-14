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

"""CUDA-compatible Graph capture through the Native Host runtime."""

from .. import _C


def is_current_stream_capturing() -> bool:
    """Return whether the current Native Host stream is in CUDA capture."""
    query = getattr(_C, "_is_current_cuda_stream_capturing", None)
    if query is None:
        raise NotImplementedError(
            "CUDA capture status requires NVIDIA or T-Head Native Host, or a graph-enabled TsingMicro build"
        )
    return query()


class CUDAGraph:
    """Capture deterministic operations on the current non-default FlagOS stream.

    Replay enqueues the recorded work on the current stream of the capture
    device. Keep the input tensors live at their original addresses and order
    producers and consumers on other streams with events or stream waits.
    Capture-time allocations are owned by a private allocator pool. TsingMicro
    Native Host requires preallocated buffers and warmed kernels; its runtime
    does not support relaxed capture. Keep work on one capture stream.
    """

    def __init__(self):
        if not hasattr(_C, "_capture_cuda_graph"):
            raise NotImplementedError(
                "CUDA Graphs require NVIDIA or T-Head Native Host, or a graph-enabled TsingMicro build"
            )
        self._executable = None

    def capture(self, operation):
        """Record a callable once and return its outputs for use after replay."""
        if self._executable is not None:
            raise RuntimeError("Reset the CUDA Graph before capturing again")
        self._executable, result = _C._capture_cuda_graph(operation)
        return result

    def replay(self):
        """Enqueue the graph without synchronizing the host."""
        if self._executable is None:
            raise RuntimeError("Capture a CUDA Graph before replay")
        _C._replay_cuda_graph(self._executable)

    def reset(self):
        """Wait for queued replays and release the executable and its pool."""
        if self._executable is not None:
            _C._reset_cuda_graph(self._executable)
            self._executable = None
