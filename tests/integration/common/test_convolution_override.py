# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check conv2d with optional bias and the Hygon FlagGems override."""

import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

import torch_fl  # noqa: F401
from torch_fl._platform import detect_platform


def _check_convolution_override():
    device = torch.device("flagos", torch.flagos.current_device())
    input_cpu = torch.arange(1, 33, dtype=torch.float32).reshape(1, 2, 4, 4) / 10
    weight_cpu = torch.arange(1, 55, dtype=torch.float32).reshape(3, 2, 3, 3) / 10
    biases = (None, torch.tensor([-0.25, 0.0, 0.5], dtype=torch.float32))
    for bias in biases:
        expected = F.conv2d(input_cpu, weight_cpu, bias=bias, padding=1)
        output = F.conv2d(
            input_cpu.to(device),
            weight_cpu.to(device),
            bias=None if bias is None else bias.to(device),
            padding=1,
        )
        assert output.shape == expected.shape
        assert output.device == device
        assert output.dtype == torch.float32
        torch.testing.assert_close(output.cpu(), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.anyplatform
def test_convolution_override_flaggems():
    if detect_platform() != "dcu":
        _check_convolution_override()
        return

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            'import runpy, sys; runpy.run_path(sys.argv[1])["_check_convolution_override"]()',
            __file__,
        ],
        env={
            **os.environ,
            "FLAGOS_DISABLE_CPU_FALLBACK": "1",
            "FLAGOS_LOG": "dispatch",
            "FLAGOS_OP_convolution": "flaggems",
        },
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert "[flagos dispatch] convolution -> flagos_python" in result.stderr, (
        f"Expected FlagGems convolution dispatch, got:\n{result.stderr}"
    )
