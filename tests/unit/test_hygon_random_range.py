# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the signed launch ABI and validation before a Hygon RNG launch."""

from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.fixture
def sampler(monkeypatch):
    triton = ModuleType("triton")
    triton.jit = lambda fn: fn
    triton.language = ModuleType("triton.language")
    triton.language.constexpr = object
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", triton.language)
    monkeypatch.setitem(
        sys.modules, "triton.language.extra", SimpleNamespace(libdevice=None)
    )
    monkeypatch.setitem(sys.modules, "flag_gems", ModuleType("flag_gems"))
    monkeypatch.setitem(sys.modules, "torch_fl", SimpleNamespace(_C=None))
    path = Path(__file__).resolve().parents[2] / "torch_fl/compat/flaggems/hygon_rng.py"
    return runpy.run_path(str(path))


@pytest.mark.parametrize(
    "dtype,low,high,width",
    [
        (torch.int64, -(1 << 63), None, 0),
        (torch.int64, -(1 << 63), (1 << 63) - 1, -1),
        (torch.int64, 0, None, -(1 << 63)),
        (torch.int32, -7, 13, 20),
        (torch.int8, 0, None, 128),
        (torch.bool, 0, None, 2),
        (torch.float32, 0, None, (1 << 24) + 1),
    ],
)
def test_width_encoding(sampler, dtype, low, high, width):
    assert sampler["_integer_range"](dtype, low, high) == width


def test_validation_precedes_seed_reservation(sampler):
    draw = sampler["random_from"]
    empty = torch.empty(0, dtype=torch.int8)
    assert draw(empty, -128, 128) is empty
    with pytest.raises(RuntimeError, match="from=.*to="):
        draw(empty, 2, 1)
    for low, high in [(-129, 0), (0, 129)]:
        with pytest.raises(RuntimeError, match="bounds"):
            draw(empty, low, high)
    with pytest.raises(RuntimeError, match="overlapping"):
        draw(torch.empty(1).expand(2), 0, 2)
