# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared inference behavior on the lane's installed native host runtime."""

from types import SimpleNamespace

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


def _check_strict_enqueues():
    runtime = torch_fl.native_host._model_runtime()
    if not hasattr(runtime, "Launcher") or runtime.backend_contract()["vendor"] not in (
        "thead",
        "nvidia",
        "hygon",
        "enflame",
    ):
        return

    metadata = SimpleNamespace(
        name="strict_enqueue_probe",
        num_warps=1,
        shared=0,
        warp_size=32,
        global_scratch_size=0,
        global_scratch_align=1,
        profile_scratch_size=0,
        profile_scratch_align=1,
    )
    if runtime.backend_contract()["vendor"] == "enflame":
        # The zero-grid test only constructs a launcher; use the S60 metadata ABI.
        metadata.arch = "gcu300"
    args = (1,)
    options = {"warmup": False}

    def prepared(kind):
        launcher = runtime.Launcher(
            SimpleNamespace(signature={"value": kind}), metadata
        )
        cache = runtime.KernelCache(("value",), {}, False)
        key = cache.run(args, options, (0,), _DEVICE.index)
        cache.prepare(key, args, options, (None, launcher, 0, None, {}, {}, {}, ()))
        return launcher, cache

    # The half scalar ABI always takes the Python-argument path. A zero grid
    # tests both entry points without submitting a device kernel.
    direct, fallback = prepared("fp16")
    direct(0, 1, 1, 0, 0, None, None, None, None, *args)
    assert fallback.run(args, options, (0,), _DEVICE.index) is None
    before = torch_fl.native_host.enqueue_origins()["python"]
    torch_fl.native_host.require_native_enqueues()
    error = r"Python-argument enqueue blocked: strict_enqueue_probe"
    with pytest.raises(RuntimeError, match=error):
        direct(0, 1, 1, 0, 0, None, None, None, None, *args)
    with pytest.raises(RuntimeError, match=error):
        fallback.run(args, options, (0,), _DEVICE.index)

    # A prepared integer scalar variant still uses native argument packing.
    _, native = prepared("i32")
    assert native.run(args, options, (0,), _DEVICE.index) is None
    assert torch_fl.native_host.enqueue_origins()["python"] == before


@pytest.mark.anyplatform
def test_layout_and_storage(pytestconfig):
    from ._native_host import run_native_host_case

    run_native_host_case(_check_layout_and_storage, pytestconfig)


@pytest.mark.anyplatform
def test_dynamic_shapes_and_stream_scope(pytestconfig):
    from ._native_host import run_native_host_case

    run_native_host_case(_check_dynamic_shapes_and_stream_scope, pytestconfig)


@pytest.mark.anyplatform
def test_strict_enqueues(pytestconfig):
    from ._native_host import run_native_host_case

    run_native_host_case(_check_strict_enqueues, pytestconfig)
