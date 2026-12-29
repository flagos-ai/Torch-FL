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

"""Installed-wheel coverage for Ascend graph capture and storage lifetime."""

import pytest
import torch

import torch_fl


@pytest.mark.anyplatform
def test_acl_graph_replays_after_temporary_storage_is_released():
    if not hasattr(torch_fl._C, "_capture_acl_graph"):
        with pytest.raises(NotImplementedError, match="Ascend"):
            torch.flagos.ACLGraph()
        return

    with torch.flagos.device(0):
        graph = torch.flagos.ACLGraph()
        capture_stream = torch.flagos.Stream()
        data = torch.ones(256, device="flagos:0")

        def run():
            temporary = data + 2.0
            return temporary * 3.0

        capture_stream.wait_stream(torch.flagos.current_stream())
        with torch.flagos.stream(capture_stream):
            run()
        capture_stream.synchronize()

        with pytest.raises(RuntimeError, match="Capture an ACLGraph"):
            graph.replay()
        result = graph.capture(run, stream=capture_stream)
        for value in (4.0, -1.0):
            with torch.flagos.stream(capture_stream):
                data.fill_(value)
                # Exercise the same allocation size while the graph owns its
                # intermediates. These eager writes must use distinct storage.
                torch.full_like(data, -999.0)
            graph.replay()
            capture_stream.synchronize()
            torch.testing.assert_close(
                result.cpu(), torch.full((256,), (value + 2) * 3)
            )

        graph.reset()
        result = graph.capture(run, stream=capture_stream)
        graph.replay()
        graph.reset()
        torch.testing.assert_close(result.cpu(), torch.full((256,), 3.0))


@pytest.mark.anyplatform
def test_acl_graph_recovers_after_callback_error():
    if not hasattr(torch_fl._C, "_capture_acl_graph"):
        with pytest.raises(NotImplementedError, match="Ascend"):
            torch.flagos.ACLGraph()
        return

    with torch.flagos.device(0):
        graph = torch.flagos.ACLGraph()
        capture_stream = torch.flagos.Stream()
        data = torch.ones(32, device="flagos:0")
        capture_stream.wait_stream(torch.flagos.current_stream())

        def fail_after_enqueuing():
            data + 1
            raise ValueError("from the capture callable")

        with pytest.raises(ValueError, match="from the capture callable"):
            graph.capture(fail_after_enqueuing, stream=capture_stream)
        result = graph.capture(lambda: data + 3, stream=capture_stream)
        graph.replay()
        graph.reset()
        torch.testing.assert_close(result.cpu(), torch.full((32,), 4.0))
