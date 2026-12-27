# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check Boolean mask multiplication and dtype promotion on the device."""

import os
import subprocess
import sys

import pytest
import torch

import torch_fl  # noqa: F401
from torch_fl._platform import detect_platform


def _check_bool_mul():
    device = torch.device("flagos", torch.flagos.current_device())
    mask = torch.tensor([[True, False], [False, True]])
    values = torch.tensor([[2.0, -3.0], [4.0, -5.0]], dtype=torch.bfloat16)
    for left, right in (
        (mask[:, :1], mask),
        (mask.t(), mask),
        (mask[:0], mask[:1]),
        (mask, values),
        (values, mask),
        (values, values),
    ):
        output = torch.ops.aten.mul.Tensor(left.to(device), right.to(device))
        assert output.device == device
        torch.testing.assert_close(output.cpu(), left * right, rtol=0, atol=0)

    values = torch.tensor([0.0, -1.0, float("nan"), float("inf"), -float("inf")])
    actual = torch.isfinite(values.to(device))
    assert actual.device == device
    torch.testing.assert_close(actual.cpu(), torch.isfinite(values), rtol=0, atol=0)
    torch.testing.assert_close(
        actual.all().cpu(), torch.isfinite(values).all(), rtol=0, atol=0
    )


@pytest.mark.anyplatform
def test_bool_mul_and_isfinite():
    if detect_platform() == "musa":
        subprocess.run(
            [
                sys.executable,
                "-c",
                'import runpy, sys; runpy.run_path(sys.argv[1])["_check_bool_mul"]()',
                __file__,
            ],
            env={
                **os.environ,
                "FLAGOS_DISABLE_CPU_FALLBACK": "1",
                "FLAGOS_OP_mul__Tensor": "mthreads",
            },
            timeout=180,
            check=True,
        )
    else:
        _check_bool_mul()
