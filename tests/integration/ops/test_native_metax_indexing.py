# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""ATen indexing through the published MetaX native host providers."""

import pytest
import torch

from tests.integration.common._native_host import run_native_host_case


pytestmark = [pytest.mark.metax, pytest.mark.native_source_host, pytest.mark.flaggems]


_DEVICE = torch.device("flagos:0")


def _check_index_dispatch():
    import flag_gems

    for dtype in (torch.float32, torch.bfloat16):
        reference = torch.arange(48, dtype=torch.float32).reshape(8, 6).to(dtype)
        indices_cpu = torch.tensor([7, 1, 4], dtype=torch.int64)
        side = torch.Stream(device=_DEVICE)
        with side:
            source = reference.to(_DEVICE)
            late_indices = indices_cpu.to(_DEVICE).add(1).sub(1)
            read = torch.index_select(source, 0, late_indices)
        side.synchronize()
        torch.testing.assert_close(read.cpu(), reference[indices_cpu], rtol=0, atol=0)
        value, indices = reference.to(_DEVICE), indices_cpu.to(_DEVICE)
        transposed = value.transpose(0, 1)
        strided_indices = torch.tensor([1, 5, 3, 0], device=_DEVICE)[::2]
        result = torch.index_select(transposed, -2, strided_indices)
        torch.testing.assert_close(result.cpu(), reference.T[[1, 3]], rtol=0, atol=0)
        expected = torch.index_select(reference, 0, indices_cpu)
        direct = flag_gems.index_select(value, 0, indices)
        selected = torch.index_select(value, 0, indices)
        advanced = torch.ops.aten.index.Tensor(value, [indices])
        for result in (direct, selected, advanced, flag_gems.index(value, [indices])):
            assert result.device == _DEVICE
            torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


def test_index_dispatch(pytestconfig):
    run_native_host_case(_check_index_dispatch, pytestconfig)


def _check_negative_advanced_indices():
    reference = torch.arange(2 * 3 * 4).reshape(2, 3, 4)
    value = reference.to(_DEVICE)
    mask = torch.tensor([[True, False, False], [False, False, True]])
    columns = torch.tensor([-1, -4])
    for inputs in (
        [torch.tensor([-1, -2])],
        [None, torch.tensor([-1, -3])],
        [mask, columns],
    ):
        positions = [slice(None) if index is None else index for index in inputs]
        device_inputs = [
            None if index is None else index.to(_DEVICE) for index in inputs
        ]
        actual = torch.ops.aten.index.Tensor(value, device_inputs)
        torch.testing.assert_close(
            actual.cpu(), reference[tuple(positions)], rtol=0, atol=0
        )
    for bad in (-3, 2):
        with pytest.raises(IndexError, match="out of bounds"):
            torch.ops.aten.index.Tensor(value, [torch.tensor([bad], device=_DEVICE)])


def test_negative_advanced_indices(pytestconfig):
    run_native_host_case(_check_negative_advanced_indices, pytestconfig)


def _check_empty_index_select():
    source = torch.empty((0, 2), device=_DEVICE)
    index = torch.empty(0, dtype=torch.long, device=_DEVICE)
    result = torch.index_select(source, 0, index)
    assert result.device == _DEVICE
    assert result.shape == (0, 2)


def test_empty_index_select(pytestconfig):
    run_native_host_case(_check_empty_index_select, pytestconfig)


def _check_nonzero_dispatch():
    import flag_gems

    for rank in range(1, 6):
        values = torch.arange(2**rank).reshape((2,) * rank).remainder(3)
        for reference in (values, values.eq(1), torch.zeros_like(values)):
            value = reference.to(_DEVICE)
            expected = torch.nonzero(reference)
            for result in (flag_gems.nonzero(value), torch.nonzero(value)):
                assert result.device == _DEVICE
                torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


def test_nonzero_dispatch(pytestconfig):
    run_native_host_case(_check_nonzero_dispatch, pytestconfig)


def _check_gather_dispatch():
    import flag_gems

    for dtype in (torch.float32, torch.bfloat16):
        cpu = torch.arange(30, dtype=torch.float32).reshape(5, 6).to(dtype)
        for reference in (cpu, cpu.transpose(0, 1)):
            # Transpose on the device preserves the noncontiguous source layout.
            value = cpu.to(_DEVICE)
            if reference.shape != cpu.shape:
                value = value.transpose(0, 1)
            indices = torch.tensor([0, reference.size(-1) - 1]).expand(
                reference.size(0), 2
            )
            index = indices.contiguous().to(_DEVICE)
            expected = torch.gather(reference, -1, indices)
            for result in (
                flag_gems.gather(value, -1, index),
                torch.gather(value, -1, index),
                torch.gather(value, -1, index, sparse_grad=True),
            ):
                assert result.device == _DEVICE and result.dtype == dtype
                torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        value = cpu.to(_DEVICE)
        empty = torch.empty((5, 0), dtype=torch.long, device=_DEVICE)
        assert torch.gather(value, 1, empty).shape == (5, 0)
        for position in (-1, 6):
            bad = torch.full((5, 1), position, dtype=torch.long, device=_DEVICE)
            with pytest.raises(IndexError, match="out of bounds"):
                torch.gather(value, 1, bad)
        with pytest.raises(RuntimeError, match="int32/int64"):
            torch.gather(
                value, 1, torch.zeros((5, 1), dtype=torch.float32, device=_DEVICE)
            )
        with pytest.raises(RuntimeError, match="Size does not match"):
            torch.gather(
                value, 1, torch.zeros((6, 1), dtype=torch.long, device=_DEVICE)
            )


def _check_gather_layout_and_shape():
    source = torch.arange(30, dtype=torch.float32).reshape(5, 6)
    device_source = source.to(_DEVICE)
    raw = torch.tensor([[0, 999, 4, 999]], dtype=torch.int32)
    for reference, actual in (
        (raw[:, ::2], raw.to(_DEVICE)[:, ::2]),
        (raw[:, ::2].expand(5, 2), raw.to(_DEVICE)[:, ::2].expand(5, 2)),
    ):
        got = torch.gather(device_source, -1, actual)
        torch.testing.assert_close(got.cpu(), torch.gather(source, -1, reference))
    for shape, dim, index in (
        ((), 0, torch.tensor(0, dtype=torch.int32)),
        ((), -1, torch.tensor([0])),
        ((2, 1, 1, 1, 1, 1, 1, 1, 3), 8, torch.full((2, 1, 1, 1, 1, 1, 1, 1, 2), 2)),
        ((5, 6), 0, torch.empty((0,), dtype=torch.float32)),
    ):
        value = torch.arange(6 if len(shape) == 9 else 30 if shape else 1).reshape(
            shape
        )
        got = torch.gather(value.to(_DEVICE), dim, index.to(_DEVICE))
        torch.testing.assert_close(got.cpu(), torch.gather(value, dim, index))


def test_gather_layout_and_shape(pytestconfig):
    run_native_host_case(_check_gather_layout_and_shape, pytestconfig)


def test_gather_dispatch(pytestconfig):
    run_native_host_case(_check_gather_dispatch, pytestconfig)


def _check_index_select_scalar_and_bounds():
    reference = torch.arange(12).reshape(3, 4)
    value = reference.to(_DEVICE)
    for source, actual_source, axis, index in (
        (reference, value, 0, torch.tensor(2, dtype=torch.int32)),
        (reference, value, -1, torch.tensor([3, 0])),
        (reference[0, 0], value[0, 0], 0, torch.tensor(0)),
    ):
        actual = torch.index_select(actual_source, axis, index.to(_DEVICE))
        assert actual.device == _DEVICE
        torch.testing.assert_close(
            actual.cpu(), torch.index_select(source, axis, index)
        )

    indices = torch.tensor([0, 99, 2, 99], device=_DEVICE)[::2]
    torch.testing.assert_close(
        torch.index_select(value, 0, indices).cpu(), reference[[0, 2]]
    )
    for index in (torch.tensor(-1), torch.tensor([0, 3])):
        with pytest.raises(IndexError, match="index_select.*out of bounds"):
            torch.index_select(value, 0, index.to(_DEVICE))


def test_index_select_scalar_and_bounds(pytestconfig):
    run_native_host_case(_check_index_select_scalar_and_bounds, pytestconfig)


def _check_advanced_index_outside_staged_ranks():
    low = torch.arange(2 * 3 * 4).reshape(2, 3, 4)
    high = torch.arange(2 * 3 * 2 * 4).reshape(2, 3, 1, 2, 4, 1)
    rank_three = torch.tensor([[[0, 1], [1, 0]]])
    for source, inputs in (
        (low, [torch.tensor(-1)]),
        (low, [None, torch.tensor(-1)]),
        (low, [torch.tensor(-1), None, torch.tensor([1, 3])]),
        (low, [rank_three]),
        (low, [rank_three, None, torch.tensor([1, 3])]),
        (low, [torch.empty((0, 2, 1), dtype=torch.long)]),
        (high, [None, torch.tensor([2, 0]), None, torch.tensor([1, 0])]),
        (high, [torch.ones((2, 3, 1, 2, 4, 1), dtype=torch.bool)]),
    ):
        value = source.to(_DEVICE)
        expected = torch.ops.aten.index.Tensor(source, inputs)
        actual = torch.ops.aten.index.Tensor(
            value,
            [index.to(_DEVICE) if index is not None else None for index in inputs],
        )
        assert actual.device == _DEVICE
        torch.testing.assert_close(actual.cpu(), expected)


def test_advanced_index_outside_staged_ranks(pytestconfig):
    run_native_host_case(_check_advanced_index_outside_staged_ranks, pytestconfig)


def _check_legacy_byte_mask():
    reference = torch.arange(6).reshape(2, 3)
    value = reference.to(_DEVICE)
    mask = torch.tensor([0, 2], dtype=torch.uint8)
    # Python indexing translates TORCH_WARN into a catchable UserWarning.
    device_mask = mask.to(_DEVICE)
    with pytest.warns(UserWarning, match="torch.uint8"):
        actual = value[device_mask]
    assert actual.device == _DEVICE
    torch.testing.assert_close(actual.cpu(), reference[mask.bool()])


def test_legacy_byte_mask(pytestconfig):
    run_native_host_case(_check_legacy_byte_mask, pytestconfig)
