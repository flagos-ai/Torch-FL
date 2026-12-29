# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from torch_fl._platform import build_info


@pytest.mark.anyplatform
def test_ascend_rotary_position_embedding_on_acl_graph():
    if build_info().platform != "ascend":
        return

    shape = (1, 32, 4, 64)
    input_cpu = (torch.arange(8192).reshape(shape) % 251).bfloat16()
    cos_cpu = torch.zeros(1, 32, 1, 64, dtype=torch.bfloat16)
    cos_cpu[:, ::2] = 1
    sin_cpu = 1 - cos_cpu
    left, right = input_cpu.chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    expected = input_cpu * cos_cpu + rotated * sin_cpu

    value, cos, sin = (x.to("flagos:0") for x in (input_cpu, cos_cpu, sin_cpu))
    rotary = torch.ops.flagos.ascend_rotary_position_embedding
    torch.testing.assert_close(rotary(value, cos, sin).cpu(), expected, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="cos and sin"):
        rotary(value, cos[:, :1], sin)

    replacement = (-input_cpu).to(value.device)
    with torch.flagos.device(value.device):
        side = torch.flagos.Stream()
    side.wait_stream(torch.flagos.current_stream(value.device))
    graph = torch.flagos.ACLGraph()
    with torch.flagos.stream(side):
        rotary(value, cos, sin)
    side.synchronize()
    with torch.flagos.stream(side), torch.no_grad():
        out = graph.capture(lambda: rotary(value, cos, sin), stream=side)
        graph.replay()
        value.copy_(replacement)
        graph.replay()
    side.synchronize()
    torch.testing.assert_close(out.cpu(), -expected, rtol=0, atol=0)
    graph.reset()
