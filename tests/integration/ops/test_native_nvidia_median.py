# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys

import pytest
import torch
import torch_fl  # noqa: F401


pytestmark = [pytest.mark.nvidia, pytest.mark.native_source_host]


@pytest.mark.parametrize("width", [16384, 16385, 127618, 127619])
@pytest.mark.parametrize("nan", [None, float("nan"), -float("nan")])
def test_flat_bf16_median(width, nan):
    # Even counts distinguish the lower median from the upper one.
    x = torch.ones((width, 2), dtype=torch.bfloat16)
    x[::2, 0] = -1
    if nan is not None:
        x[width // 3, 0] = nan
    actual = x.to("flagos:0")[:, 0].median()
    assert actual.device.type == "flagos"
    torch.testing.assert_close(
        actual.cpu(), x[:, 0].median(), rtol=0, atol=0, equal_nan=True
    )


@pytest.mark.parametrize("values", [[], [3.0], [-float("inf"), 8, float("inf")]])
def test_flat_bf16_median_edges(values):
    x = torch.tensor(values, dtype=torch.bfloat16)
    actual = x.to("flagos:0").median()
    torch.testing.assert_close(actual.cpu(), x.median(), rtol=0, atol=0, equal_nan=True)


def test_bf16_median_dispatch():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch, torch_fl; "
            "x = torch.ones(127618, dtype=torch.bfloat16).to('flagos:0'); "
            "assert x.median().item() == 1",
        ],
        env=dict(os.environ, FLAGOS_LOG="dispatch"),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "[flagos dispatch] median -> nvidia" in result.stderr, result.stderr
