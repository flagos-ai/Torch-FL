# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""T-Head indexing through the installed Native Host wheel."""

import pytest
import torch

import torch_fl
from tests.integration.common._native_host import run_native_host_case
from torch_fl._platform import build_info, detect_platform


def _check_indexing():
    device = torch.device("flagos", torch.flagos.current_device())
    origins = torch_fl.native_host.enqueue_origins
    before = origins()["python"]
    for dtype in (torch.float32, torch.bfloat16):
        reference = torch.arange(30, dtype=torch.float32).reshape(5, 6).to(dtype).T
        source = reference.to(device)
        cpu_index = torch.tensor([2, 4, 0, 3], dtype=torch.int32)[::2]
        index = torch.tensor([2, 4, 0, 3], dtype=torch.int32).to(device)[::2]
        selected = torch.index_select(source, -1, index)
        torch.testing.assert_close(
            selected.cpu(), torch.index_select(reference, -1, cpu_index), rtol=0, atol=0
        )

        cpu_positions = torch.tensor([[3, 0], [1, 2], [4, 4]], dtype=torch.int64)
        positions = cpu_positions.to(device)
        expected = torch.gather(reference, -1, cpu_positions)
        result = torch.gather(source, -1, positions)
        backing = torch.full((3, 4), -1, dtype=dtype).to(device)
        output = backing[:, ::2]
        written = torch.gather(source, -1, positions, out=output)
        assert written.data_ptr() == output.data_ptr()
        assert output.stride() == (4, 2)
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(
            backing.cpu()[:, 1::2], torch.full_like(expected, -1), rtol=0, atol=0
        )

    empty = torch.empty((2, 0), device=device)
    index = torch.empty(0, device=device, dtype=torch.long)
    assert torch.index_select(empty, 1, index).shape == (2, 0)
    with pytest.raises(IndexError, match="index out of bounds"):
        torch.index_select(source, 1, torch.tensor([-1]).to(device))
    assert origins()["python"] == before


@pytest.mark.anyplatform
def test_thead_native_indexing(pytestconfig):
    if detect_platform() == "ppu" and build_info().native_hosts:
        run_native_host_case(_check_indexing, pytestconfig)
