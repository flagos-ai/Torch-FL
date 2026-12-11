# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""MUSA boolean masks stay on Native Host with CPU fallback disabled."""

import pytest
import torch

import torch_fl
from tests.integration.common._native_host import run_native_host_case
from torch_fl._platform import build_info, detect_platform


def _check_bool_mul():
    host = torch_fl.native_host
    host.require_native_enqueues()
    device = torch.device("flagos", torch.flagos.current_device())

    mask = torch.tensor([[True, False], [False, True]])
    mask_column = mask[:, :1]
    values = torch.tensor([[2.0, -3.0], [4.0, -5.0]], dtype=torch.bfloat16)
    for left, right in ((mask_column, mask), (mask, values), (values, values)):
        output = torch.ops.aten.mul.Tensor(left.to(device), right.to(device))
        assert output.device == device
        torch.testing.assert_close(output.cpu(), left * right, rtol=0, atol=0)

    before = host.enqueue_origins()["native"].get("mul_kernel", 0)
    values = torch.tensor([0.0, -1.0, float("nan"), float("inf"), -float("inf")])
    actual = torch.isfinite(values.to(device))
    assert actual.device == device
    torch.testing.assert_close(actual.cpu(), torch.isfinite(values), rtol=0, atol=0)
    torch.testing.assert_close(
        actual.all().cpu(), torch.isfinite(values).all(), rtol=0, atol=0
    )
    origins = host.enqueue_origins()
    assert origins["native"].get("mul_kernel", 0) > before, origins
    assert not origins["python"], origins


@pytest.mark.anyplatform
def test_mthreads_bool_mul_and_isfinite(pytestconfig, monkeypatch):
    if detect_platform() == "musa" and build_info().native_hosts:
        monkeypatch.setenv("FLAGOS_DISABLE_CPU_FALLBACK", "1")
        monkeypatch.delenv("FLAGOS_OP_mul__Tensor", raising=False)
        run_native_host_case(_check_bool_mul, pytestconfig)
