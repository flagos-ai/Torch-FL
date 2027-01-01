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

from contextlib import contextmanager

from .. import _C


def is_current_stream_capturing() -> bool:
    """Return whether the current Native Host stream is in CUDA capture."""
    query = getattr(_C, "_is_current_cuda_stream_capturing", None)
    if query is None:
        raise NotImplementedError(
            "CUDA capture status requires Hygon, MetaX, Iluvatar with CoreX graph support, Moore Threads Native Host, NVIDIA Native Host or T-Head Native Host"
        )
    return query()


class CUDAGraph:
    """Capture deterministic operations on the current non-default FlagOS stream.

    Replay enqueues the recorded work on the current stream of the capture
    device. Keep the input tensors live at their original addresses and order
    producers and consumers on other streams with events or stream waits.
    Capture-time allocations are owned by a private allocator pool.
    """

    def __init__(self):
        if not hasattr(_C, "_capture_cuda_graph"):
            raise NotImplementedError(
                "CUDA Graphs require Hygon, MetaX, Iluvatar with CoreX graph support, Moore Threads Native Host, NVIDIA Native Host or T-Head Native Host"
            )
        self._executable = None
        self._recording = False

    def capture(self, operation):
        """Record a callable once and return its outputs for use after replay."""
        if self._recording or self._executable is not None:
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


@contextmanager
def graph(cuda_graph, pool=None, stream=None, capture_error_mode="global"):
    """Capture deterministic work on a side stream with a private graph pool."""
    import torch

    if pool is not None:
        raise NotImplementedError("Sharing a capture pool is unsupported")
    if capture_error_mode not in ("global", "thread_local"):
        raise ValueError("Expected global or thread_local capture mode")
    if cuda_graph._recording or cuda_graph._executable is not None:
        raise RuntimeError("Reset the CUDA Graph before capturing again")
    if is_current_stream_capturing():
        raise RuntimeError("Nested CUDA Graph capture is unsupported")

    device = torch.device("flagos", torch.flagos.current_device())
    if stream is None:
        stream = torch.Stream(device=device)
    torch.flagos.synchronize()
    with stream:
        capsule = _C._begin_cuda_graph(capture_error_mode == "global")
        cuda_graph._recording = True
        try:
            yield
            _C._end_cuda_graph(capsule)
            cuda_graph._executable = capsule
        finally:
            # On an exception, the capsule destructor aborts the capture on
            # this thread before the previous stream is restored.
            del capsule
            cuda_graph._recording = False


def install_cuda_graph_aliases(torch):
    """Replace the CPU wheel's dummy graph API only on graph-enabled wheels."""
    binding = getattr(torch._C, "_CUDAGraph", None)
    if (
        not hasattr(_C, "_begin_cuda_graph")
        or getattr(binding, "__module__", None) != "torch._utils"
    ):
        return
    for namespace in (torch.cuda, torch.cuda.graphs):
        namespace.CUDAGraph = CUDAGraph
        namespace.graph = graph
        namespace.is_current_stream_capturing = is_current_stream_capturing
