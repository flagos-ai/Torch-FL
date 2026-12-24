# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import runpy
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "ratios,expected",
    [
        ([0.70, 0.70], True),
        ([1.8, 0.699], False),
        ([0.699, 1.8], False),
        ([1.0], False),
        ([], False),
        ([1.8, float("nan")], False),
    ],
)
def test_scaled_mm_performance_floor_applies_to_every_shape(ratios, expected):
    bench = runpy.run_path(
        str(Path(__file__).parents[2] / "benchmarks/soft_lowp_scaled_mm.py")
    )
    rows = [
        {"shape_mkn": shape, "bf16_ms_over_software_fp8_ms": ratio}
        for shape, ratio in zip(bench["PERFORMANCE_SHAPES"], ratios)
    ]
    assert bench["passes_bf16_floor"](rows) is expected
