# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Cover eager L2 through the published MUSA Native Host."""

import pytest
import torch

import torch_fl
from tests.integration.common._native_host import run_native_host_case
from torch_fl._platform import build_info, detect_platform


def _check_musa_vector_norm():
    host = torch_fl.native_host
    host.require_native_enqueues()
    device = torch.device("flagos", torch.flagos.current_device())
    before = host.enqueue_origins()["native"].get("l2_norm_kernel", 0)
    widths = (512, 1003, 2049)
    for width in widths:
        cpu = (torch.arange(3 * width, dtype=torch.float32) % 37).reshape(3, width)
        result = torch.linalg.vector_norm(cpu.to(device), dim=-1)
        assert result.device == device
        torch.testing.assert_close(
            result.cpu(), torch.linalg.vector_norm(cpu, dim=-1), rtol=1e-6, atol=0
        )
    origins = host.enqueue_origins()
    assert origins["native"].get("l2_norm_kernel", 0) == before + len(widths), origins
    assert not origins["python"], origins


@pytest.mark.anyplatform
def test_mthreads_native_vector_norm(pytestconfig):
    if detect_platform() == "musa" and build_info().native_hosts:
        run_native_host_case(_check_musa_vector_norm, pytestconfig)
