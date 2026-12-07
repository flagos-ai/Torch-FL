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

"""The raw-stream getter must follow ``torch.cuda.set_stream``.

Inductor's generated code launches every kernel on
``torch._C._cuda_getCurrentRawStream(idx)``. On MetaX the flagos runtime has no
stream setter of its own, so unless the compat layer tracks the stream selected
through ``torch.cuda.set_stream``, ``torch.cuda.graph()`` switches to its capture
stream while the kernels keep launching on the default one -- the capture is
recorded empty.

The selection has to be scoped like torch's own current stream: per thread and
per device. One process-wide handle would answer a query for another device or
from another thread with the wrong stream, and Inductor would submit work to it.
"""

import threading

import pytest
import torch_fl  # noqa: F401  -- must precede torch: relinks the vendor libtorch
import torch

from torch_fl import _build_config

pytestmark = pytest.mark.skipif(
    getattr(_build_config, "ACCELERATOR", "") != "metax"
    or torch_fl.flagos.device_count() == 0,
    reason="needs a MetaX device",
)


def test_raw_stream_getter_follows_set_stream():
    torch.cuda.set_device(0)
    previous = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    try:
        torch.cuda.set_stream(stream)
        assert torch._C._cuda_getCurrentRawStream(0) == stream.cuda_stream
    finally:
        torch.cuda.set_stream(previous)

    assert torch._C._cuda_getCurrentRawStream(0) != stream.cuda_stream


def test_stream_selection_is_per_device():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two devices")

    torch.cuda.set_device(0)
    previous = torch.cuda.current_stream()
    stream0 = torch.cuda.Stream(device=0)
    stream1 = torch.cuda.Stream(device=1)
    try:
        torch.cuda.set_stream(stream0)
        assert torch._C._cuda_getCurrentRawStream(0) == stream0.cuda_stream
        assert torch._C._cuda_getCurrentRawStream(1) != stream0.cuda_stream

        torch.cuda.set_stream(stream1)
        assert torch._C._cuda_getCurrentRawStream(1) == stream1.cuda_stream
        assert torch._C._cuda_getCurrentRawStream(0) == stream0.cuda_stream
    finally:
        torch.cuda.set_stream(previous)


def test_stream_selection_is_per_thread():
    torch.cuda.set_device(0)
    previous = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    observed = {}

    def query():
        observed["raw"] = torch._C._cuda_getCurrentRawStream(0)

    try:
        torch.cuda.set_stream(stream)
        thread = threading.Thread(target=query)
        thread.start()
        thread.join()
    finally:
        torch.cuda.set_stream(previous)

    assert observed["raw"] != stream.cuda_stream
