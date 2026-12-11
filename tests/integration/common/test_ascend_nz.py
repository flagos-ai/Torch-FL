# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from torch_fl._platform import build_info


@pytest.mark.anyplatform
def test_ascend_packed_bf16_nz_projection():
    if build_info().platform != "ascend":
        return

    generator = torch.Generator().manual_seed(42)
    weight_cpu = torch.randn(96, 128, generator=generator).bfloat16() / 8
    input_cpu = torch.randn(1, 8, 128, generator=generator).bfloat16() / 8
    bias_cpu = torch.randn(96, generator=generator).bfloat16() / 16
    weight = weight_cpu.to("flagos:0")
    pack = torch.classes.flagos.AscendPackedBf16NzWeight
    packed = pack(weight)
    with pytest.raises(RuntimeError, match="aligned to 16"):
        pack(weight[:, :127])

    value = input_cpu.to(weight.device)
    bias = bias_cpu.to(weight.device)
    for device_bias, host_bias in ((None, None), (bias, bias_cpu)):
        out = packed.linear(value, device_bias)
        expected = torch.nn.functional.linear(input_cpu, weight_cpu, host_bias)
        assert out.device == value.device
        assert out.dtype == torch.bfloat16
        torch.testing.assert_close(out.cpu(), expected, rtol=0.01, atol=0.001)
    torch.testing.assert_close(weight.cpu(), weight_cpu, rtol=0, atol=0)

    with torch.flagos.device(value.device):
        side = torch.flagos.Stream()
    side.wait_stream(torch.flagos.current_stream(value.device))
    graph = torch.flagos.ACLGraph()
    with torch.flagos.stream(side):
        packed.linear(value, bias)
    side.synchronize()
    out = graph.capture(lambda: packed.linear(value, bias), stream=side)
    graph.replay()
    graph.reset()
    expected = torch.nn.functional.linear(input_cpu, weight_cpu, bias_cpu)
    torch.testing.assert_close(out.cpu(), expected, rtol=0.01, atol=0.001)
