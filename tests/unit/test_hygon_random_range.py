# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the Hygon random range call from the native ATen wrapper."""

from contextlib import nullcontext
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch


@pytest.fixture
def sampler(monkeypatch):
    triton = ModuleType("triton")
    triton.jit = lambda fn: MagicMock() if fn.__name__ == "_random_from" else fn
    triton.cdiv = lambda n, block: (n + block - 1) // block
    triton.language = ModuleType("triton.language")
    triton.language.constexpr = object
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", triton.language)
    monkeypatch.setitem(
        sys.modules, "triton.language.extra", SimpleNamespace(libdevice=None)
    )
    monkeypatch.setitem(sys.modules, "flag_gems", ModuleType("flag_gems"))
    monkeypatch.setitem(
        sys.modules,
        "flag_gems.utils.random_utils",
        SimpleNamespace(philox_backend_seed_offset=MagicMock(return_value=(41, 517))),
    )
    monkeypatch.setitem(sys.modules, "torch_fl", SimpleNamespace(_C=None))
    monkeypatch.setitem(
        sys.modules,
        "torch_fl.accelerator.nvidia._cuda_compat",
        SimpleNamespace(_CudaPhiloxGenerator=MagicMock()),
    )
    monkeypatch.setattr(
        torch, "flagos", SimpleNamespace(device=nullcontext), raising=False
    )
    path = Path(__file__).resolve().parents[2] / "torch_fl/compat/flaggems/hygon_rng.py"
    return runpy.run_path(str(path))


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize(
    "low,width,seed",
    [(-7, 20, 1), (-(1 << 63), -1, -3), (0, 0, -(1 << 63)), (1, 1, 0), (3, 8, None)],
)
def test_cpp_entry_passes_signed_width_and_reserved_seed(
    sampler, strided, low, width, seed
):
    storage = torch.full((514,), 71, dtype=torch.int64)
    out = storage[1::2] if strided else storage[:257]
    kernel = sampler["_random_from"]
    launch = kernel.__getitem__.return_value
    launch.side_effect = lambda target, *_: target.fill_(low)

    assert sampler["random_from"](out, low, width, seed) is out
    assert sampler["__all__"].count("random_from") == 1
    kernel.__getitem__.assert_called_once_with((2,))
    assert launch.call_count == 1
    target, *args = launch.call_args.args
    assert target.is_contiguous()
    reserve = sampler["philox_backend_seed_offset"]
    if seed is None:
        reserve.assert_called_once_with(out.numel())
        expected_seed, offset = reserve.return_value
    else:
        reserve.assert_not_called()
        expected_seed, offset = seed, 0
    assert args == [257, low, width, expected_seed, offset, width == 0, 256]
    assert torch.all(out == low)
    untouched = storage[::2] if strided else storage[257:]
    assert torch.all(untouched == 71)
