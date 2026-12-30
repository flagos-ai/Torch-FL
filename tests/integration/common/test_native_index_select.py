# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""PrivateUse1 index_select parity, including the CoreX typed launch route."""

import pytest
import torch

import torch_fl
from tests.integration.common._native_host import run_native_host_case
from torch_fl._platform import build_info


def _check_values(device, dtype, index_dtype):
    cpu = torch.arange(30, dtype=torch.float32).reshape(5, 6).to(dtype).T
    source = cpu.to(device)
    raw = torch.tensor([4, 1, 0, 2, 4], dtype=index_dtype)
    index = raw.to(device)[::2]
    expected = torch.index_select(cpu, -1, raw[::2])
    actual = torch.index_select(source, -1, index)
    assert actual.device == device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    backing = torch.full((6, 6), -1, dtype=dtype).to(device)
    out = backing[:, ::2]
    ptr, stride = out.data_ptr(), out.stride()
    assert torch.index_select(source, -1, index, out=out) is out
    assert out.data_ptr() == ptr and out.stride() == stride
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(
        backing.cpu()[:, 1::2], torch.full_like(expected, -1), rtol=0, atol=0
    )


def _check_native_launches():
    device = torch.device("flagos", torch.flagos.current_device())
    torch_fl.native_host.require_native_enqueues()
    origins = torch_fl.native_host.enqueue_origins
    hits = torch.ops.flagos.native_source_typed_hits
    before = origins()
    stream = torch.Stream(device=device)
    with stream, torch.no_grad():
        for dtype in (torch.float32, torch.bfloat16):
            for index_dtype in (torch.int32, torch.int64):
                previous = hits("aten::index_select")
                _check_values(device, dtype, index_dtype)
                assert hits("aten::index_select") == previous + 2

        source = torch.arange(6, dtype=torch.float32).reshape(2, 3).to(device)
        empty = torch.empty(0, dtype=torch.long, device=device)
        assert torch.index_select(source, 1, empty).shape == (2, 0)
        for value in (-1, 3):
            with pytest.raises(IndexError, match="index out of bounds"):
                torch.index_select(source, 1, torch.tensor([value]).to(device))
        with pytest.raises(RuntimeError, match="input dtype"):
            torch.index_select(source, 1, empty, out=empty.clone())
        with pytest.raises(RuntimeError, match="single memory location|refer to"):
            torch.index_select(
                source, 1, torch.tensor([0, 1, 2]).to(device), out=source
            )
    stream.synchronize()
    after = origins()
    assert after["python"] == before["python"]
    assert sum(after["native"].values()) > sum(before["native"].values())


@pytest.mark.anyplatform
def test_index_select_preserves_strided_out(pytestconfig):
    build = build_info()
    if build.vendor == "iluvatar" and build.native_hosts:
        run_native_host_case(_check_native_launches, pytestconfig)
    else:
        device = torch.device("flagos", torch.flagos.current_device())
        _check_values(device, torch.float32, torch.int64)
