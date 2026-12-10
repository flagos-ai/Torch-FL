# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared inference behavior on the lane's installed native host runtime."""

import pytest
import torch

import torch_fl
from tests.integration.common._native_host import LAYOUT_VIEWS

_DEVICE = torch.device("flagos:0")


def _capture_launch(runtime, op, *, nonempty=True, specialized=True):
    result, enqueues = runtime.capture_enqueues(op)
    handle = runtime.current_stream(_DEVICE.index)
    assert all(stream == handle for stream, _ in enqueues), enqueues
    if nonempty:
        assert enqueues, "the operation did not enqueue device work"
        if specialized:
            assert (handle, True) in enqueues, enqueues
    return result


def _read_layout(result):
    if result.is_contiguous() or result.numel() == 0:
        return result.cpu()
    # Transfer a contiguous view of the written storage and use the actual
    # output strides for the comparison on CPU.
    span = 1 + sum(
        (size - 1) * stride
        for size, stride in zip(result.shape, result.stride(), strict=True)
    )
    linear = result.as_strided((span,), (1,)).cpu()
    return linear.as_strided(result.shape, result.stride())


def _check_layout_and_storage():
    runtime = torch_fl.native_host._model_runtime()
    side = torch.Stream(device=_DEVICE)
    for dtype, tol in ((torch.float32, 1e-6), (torch.bfloat16, 1e-2)):
        cpu = torch.linspace(-2, 2, 105).reshape(3, 5, 7).to(dtype)
        changed = cpu + 0.25
        with side, torch.no_grad():
            first_device, second_device = cpu.to(_DEVICE), changed.to(_DEVICE)
            for layout, view in LAYOUT_VIEWS.items():
                first_value, second_value = view(first_device), view(second_device)
                reference = view(cpu)
                assert first_value.stride() == reference.stride(), layout
                nonempty = first_value.numel() > 0
                # The published launcher can submit the first call while the
                # native host records the specialization for the second one.
                first = _capture_launch(
                    runtime,
                    lambda: torch.cos(first_value),
                    nonempty=nonempty,
                    specialized=False,
                )
                second = _capture_launch(
                    runtime, lambda: torch.cos(second_value), nonempty=nonempty
                )
                side.synchronize()
                for result, expected in (
                    (first, torch.cos(reference)),
                    (second, torch.cos(view(changed))),
                ):
                    assert result.device == _DEVICE
                    torch.testing.assert_close(
                        _read_layout(result), expected, rtol=tol, atol=tol
                    )
                if nonempty:
                    assert first.data_ptr() != second.data_ptr(), layout


def _check_dynamic_shapes_and_stream_scope():
    runtime = torch_fl.native_host._model_runtime()
    original = torch.accelerator.current_stream(_DEVICE)
    side = torch.Stream(device=_DEVICE)

    def inference(x, output):
        return output.copy_(torch.cos(x))

    model = torch_fl.native_host.compile(inference)
    for size in (35, 57, 35):
        reference = torch.linspace(-2, 2, size)
        with side, torch.no_grad():
            value = reference.to(_DEVICE)
            output = torch.empty_like(value)
            first = _capture_launch(
                runtime, lambda: model(value, output), specialized=False
            )
            actual = _capture_launch(runtime, lambda: model(value, output))
        assert torch.accelerator.current_stream(_DEVICE) == original
        assert actual.device == _DEVICE
        assert first.data_ptr() == actual.data_ptr() == output.data_ptr()
        side.synchronize()
        torch.testing.assert_close(actual.cpu(), torch.cos(reference))
    with pytest.raises(RuntimeError, match=r"require torch.no_grad\(\)"):
        with side, torch.enable_grad():
            model(value, output)
    assert torch.accelerator.current_stream(_DEVICE) == original


@pytest.mark.anyplatform
def test_layout_and_storage(pytestconfig):
    from ._native_host import run_native_host_case

    run_native_host_case(_check_layout_and_storage, pytestconfig)


@pytest.mark.anyplatform
def test_dynamic_shapes_and_stream_scope(pytestconfig):
    from ._native_host import run_native_host_case

    run_native_host_case(_check_dynamic_shapes_and_stream_scope, pytestconfig)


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


@pytest.mark.anyplatform
def test_index_dispatch(pytestconfig):
    from ._native_host import run_native_host_case

    run_native_host_case(_check_index_dispatch, pytestconfig)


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


@pytest.mark.anyplatform
def test_nonzero_dispatch(pytestconfig):
    from ._native_host import run_native_host_case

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
        with pytest.raises(RuntimeError, match="int64"):
            torch.gather(
                value, 1, torch.zeros((5, 1), dtype=torch.int32, device=_DEVICE)
            )
        with pytest.raises(RuntimeError, match="shape"):
            torch.gather(
                value, 1, torch.zeros((6, 1), dtype=torch.long, device=_DEVICE)
            )


@pytest.mark.anyplatform
def test_gather_dispatch(pytestconfig):
    from ._native_host import run_native_host_case

    run_native_host_case(_check_gather_dispatch, pytestconfig)
