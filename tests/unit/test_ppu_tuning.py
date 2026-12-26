# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise PPU search pruning without an installed accelerator wheel."""

from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

patch = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "torch_fl/compat/flaggems/ppu_tuning.py")
)["patch_small_mm"]


def tile(m, n, k):
    return SimpleNamespace(kwargs=dict(BLOCK_M=m, BLOCK_N=n, BLOCK_K=k))


@pytest.fixture
def tuner():
    class Tuner:
        __name__ = "mm_kernel_general"
        _run_mode = "normal"
        nargs = dict(M=4, N=4, K=4)

        def prune_configs(self, kwargs):
            return kwargs["eligible"]

    patch(Tuner)
    first = Tuner.prune_configs
    patch(Tuner)
    assert Tuner.prune_configs is first
    return Tuner()


@pytest.mark.parametrize("size", [1, 4, 32])
def test_small_mm_uses_only_eligible_tiles(tuner, size):
    tuner.nargs = dict(M=size, N=size, K=size)
    configs = [tile(128, 128, 64), tile(16, 64, 64), tile(64, 64, 64), tile(64, 64, 64)]
    original = configs.copy()
    chosen = tuner.prune_configs({"eligible": configs})
    assert chosen[0] is configs[2] and chosen[1] is configs[3]
    assert len(chosen) == 2 and configs == original


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("__name__", "mm_narrow_n_kernel_ppu"),
        ("_run_mode", "exhaustive_collection"),
        ("_run_mode", "force_policy"),
        ("nargs", dict(M=33, N=4, K=4)),
        ("nargs", dict(M=4, N=0, K=4)),
        ("nargs", dict(M=4, N=4)),
    ],
)
def test_other_launches_keep_vendor_space(tuner, attribute, value):
    setattr(tuner, attribute, value)
    configs = [tile(64, 64, 64)] * 3
    assert tuner.prune_configs({"eligible": configs}) is configs


def test_small_mm_keeps_unrecognized_and_insufficient_spaces(tuner):
    for cfg in (tile(16, 64, 64), SimpleNamespace(kwargs={})):
        configs = [cfg, cfg, tile(64, 64, 64)]
        assert tuner.prune_configs({"eligible": configs}) is configs
