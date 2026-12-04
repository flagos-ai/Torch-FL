# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the shared reduction schedule without invoking a Triton device kernel."""

from contextlib import nullcontext
import importlib.util
from types import SimpleNamespace
import sys

import pytest
import torch

from native_host_test_utils import torch_fl_source


class Launcher:
    def __init__(self, run):
        self.run = run

    def __getitem__(self, grid):
        return lambda *args: self.run(grid, *args)


@pytest.fixture
def schedule(monkeypatch):
    path = torch_fl_source("compat/flaggems/reductions.py")
    spec = importlib.util.spec_from_file_location("_flaggems_reduction_schedule", path)
    module = importlib.util.module_from_spec(spec)
    triton = SimpleNamespace(
        jit=lambda fn: fn,
        cdiv=lambda numerator, denominator: (
            (numerator + denominator - 1) // denominator
        ),
        next_power_of_2=lambda width: 1 << (width - 1).bit_length(),
    )
    triton.language = SimpleNamespace(constexpr=int)
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", triton.language)
    flagos = SimpleNamespace(device=lambda _: nullcontext())
    monkeypatch.setitem(sys.modules, "torch_fl", SimpleNamespace(flagos=flagos))
    runtime = SimpleNamespace(device=SimpleNamespace(support_int64=True))
    monkeypatch.setitem(sys.modules, "flag_gems", SimpleNamespace(runtime=runtime))
    spec.loader.exec_module(module)
    stages = []
    selected = []

    def flatten(grid, inp, out, size, shape, strides, wide, block):
        assert shape == tuple(inp.shape) and strides == inp.stride()
        assert not wide
        out.copy_(inp.reshape(-1))
        stages.append(("flatten", grid))

    def select(
        grid,
        inp,
        indices,
        rows,
        width,
        shape,
        strides,
        col_stride,
        identity,
        minimum,
        wide,
        start,
        block_rows,
        block_cols,
    ):
        assert not wide and start == 0
        values = inp.as_strided((*shape, width), (*strides, col_stride)).reshape(
            rows, width
        )
        blocks = grid[1]
        winners = indices.view(rows, blocks)
        for block in range(blocks):
            begin = block * block_cols
            candidates = values[:, begin : begin + block_cols]
            extreme = candidates.min(dim=1) if minimum else candidates.max(dim=1)
            index = extreme.indices
            winners[:, block].copy_(index + begin)
        selected[:] = [values]
        stages.append(("select", width, blocks, identity))

    def gather(
        grid,
        inp,
        positions,
        previous,
        output,
        indices,
        rows,
        blocks,
        shape,
        strides,
        col_stride,
        write,
        carries_previous,
        wide,
        start,
        block_rows,
    ):
        positions = positions.view(rows, blocks).long()
        if write:
            output.view(rows, blocks).copy_(selected[0].gather(1, positions))
        if carries_previous:
            indices.view(rows, blocks).copy_(
                previous.view(rows, -1).gather(1, positions)
            )
        stages.append(("gather", carries_previous))

    monkeypatch.setattr(module, "_copy_flat", Launcher(flatten))
    monkeypatch.setattr(module, "_select_positions", Launcher(select))
    monkeypatch.setattr(module, "_gather_winners", Launcher(gather))
    return module, runtime, stages


@pytest.mark.parametrize("dtype", [torch.float32, torch.int16, torch.bool])
def test_strided_two_stage_reduction_preserves_values_indices_and_ties(schedule, dtype):
    module, _, stages = schedule
    if dtype == torch.bool:
        tensor = (torch.arange(390).reshape(130, 3) % 67 == 0).T
    else:
        tensor = (torch.arange(390).reshape(130, 3) % 67).T.to(dtype)
    # A width above one tile forces the second pass to map a winning partial
    # back to the original index, including equal extrema in other blocks.
    values, indices = module.max_dim(tensor, -1, True)
    reference = tensor.max(dim=-1, keepdim=True)
    torch.testing.assert_close(values, reference.values)
    torch.testing.assert_close(indices, reference.indices)
    assert [(stage[0], stage[1]) for stage in stages] == [
        ("select", 130),
        ("gather", False),
        ("select", 3),
        ("gather", True),
    ]


def test_noncontiguous_flatten_uses_logical_order(schedule):
    module, runtime, stages = schedule
    runtime.device.support_int64 = False
    tensor = torch.arange(30, dtype=torch.float32).reshape(5, 6).T
    result = module.argmin(tensor, keepdim=True)
    torch.testing.assert_close(result, tensor.argmin(keepdim=True))
    assert result.dtype == torch.int64
    assert result.shape == (1, 1)
    assert [stage[0] for stage in stages] == ["flatten", "select"]


def test_empty_and_scalar_reductions_match_public_shape_contracts(schedule):
    module, _, stages = schedule
    empty_rows = torch.empty(0, 5)
    values, indices = module.min_dim(empty_rows, 1, False)
    assert values.shape == indices.shape == (0,)
    assert indices.dtype == torch.int64
    assert stages == []
    with pytest.raises(IndexError, match=r"numel\(\) == 0"):
        module.argmin(empty_rows)
    with pytest.raises(IndexError, match="non-zero size"):
        module.argmin(empty_rows, 0)
    with pytest.raises(IndexError, match="Dimension out of range"):
        module.argmin(empty_rows, 2)
    scalar = torch.tensor(3)
    torch.testing.assert_close(
        module.argmin(scalar, 0, True), scalar.argmin(dim=0, keepdim=True)
    )
