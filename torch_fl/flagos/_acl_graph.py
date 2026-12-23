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

"""ACLGraph capture through Torch-FL's Ascend runtime."""

from .. import _C


class ACLGraph:
    """Record device work on a non-default FlagOS stream and replay there.

    Keep input tensors at their original addresses until reset. Order producers
    and consumers on another stream with stream waits. The graph holds the
    capture stream and any Torch-FL allocations made by the callable.
    """

    def __init__(self):
        if not hasattr(_C, "_capture_acl_graph"):
            raise NotImplementedError("ACLGraph requires the Ascend build of Torch-FL")
        self._executable = None
        self._stream = None
        self._capturing = False

    def capture(self, operation, *, stream):
        """Record a callable and return its outputs for use after replay."""
        from . import stream as select_stream

        if self._executable is not None:
            raise RuntimeError("Reset the ACLGraph before capturing again")
        if self._capturing:
            raise RuntimeError("ACLGraph capture is already running")
        self._capturing = True
        try:
            with select_stream(stream):
                executable, result = _C._capture_acl_graph(operation)
            self._executable = executable
            self._stream = stream
        finally:
            self._capturing = False
        return result

    def replay(self):
        """Enqueue the recorded work on the capture stream."""
        from . import stream as select_stream

        if self._executable is None:
            raise RuntimeError("Capture an ACLGraph before replay")
        with select_stream(self._stream):
            _C._replay_acl_graph(self._executable)

    def reset(self):
        """Wait for replays and release the model and retained storage."""
        if self._capturing:
            raise RuntimeError("Cannot reset an active ACLGraph capture")
        if self._executable is not None:
            _C._reset_acl_graph(self._executable)
            self._executable = None
            self._stream = None
