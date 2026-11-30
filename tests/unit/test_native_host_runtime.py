# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the Native Host launch contracts at the device and launcher boundary."""

from contextlib import nullcontext
import importlib.util
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from native_host_test_utils import torch_fl_source


@pytest.fixture
def runtime(monkeypatch):
    path = torch_fl_source("native_host/runtime.py")
    spec = importlib.util.spec_from_file_location("_native_host_runtime_test", path)
    module = importlib.util.module_from_spec(spec)

    core = SimpleNamespace(
        _get_device=Mock(return_value=0),
        _get_device_count=lambda: 2,
        _exchangeDevice=Mock(return_value=1),
        _set_device=Mock(),
    )
    launcher = SimpleNamespace(
        current_stream=Mock(return_value=75),
        KernelCache=Mock(),
        PointwiseSchedule=Mock(),
    )
    package = ModuleType("torch_fl")
    package._C = core
    monkeypatch.setitem(sys.modules, "torch_fl", package)
    monkeypatch.setitem(sys.modules, "fg_aot", SimpleNamespace(_launcher=launcher))
    spec.loader.exec_module(module)
    return module


def parameter(name, default=None):
    return SimpleNamespace(
        name=name,
        default=default,
        has_default=default is not None,
        is_constexpr=default is not None,
    )


@pytest.fixture
def kernel_entry(runtime):
    kernel = SimpleNamespace(run=Mock(), function=object(), packed_metadata=object())
    defaults = {"width": 4}
    hook = Mock()
    source = SimpleNamespace(
        arg_names=("x", "width"),
        jit_function=SimpleNamespace(
            params=[parameter("x"), parameter("width", 4)],
            run=Mock(return_value=kernel),
        ),
        run=Mock(return_value=(kernel, defaults)),
        warmup=Mock(),
        kernel_cache={
            0: {"specialization": (kernel, defaults, {}, {}, [("hook", {"width": 8})])}
        },
        lock=nullcontext(),
    )
    runtime.configure(lambda name: {"hook": hook}[name], None, None, {})
    entry = runtime.KernelEntry(source, source)
    entry.native_cache.run.return_value = None
    entry.native_cache.missing_key.return_value = None
    return entry, source, kernel, hook


def test_kernel_reuses_specialization_but_resolves_stream_and_grid_per_call(
    runtime, kernel_entry
):
    entry, source, kernel, hook = kernel_entry
    first = torch.arange(4)
    second = torch.arange(4) + 1
    assert entry[(1,)](first) == (kernel, {"width": 4})
    runtime._launcher.current_stream.return_value = 97
    assert entry[lambda values: (values["width"] + 1,)](second) == (
        kernel,
        {"width": 4},
    )
    source.run.assert_called_once_with(first, grid=(1,), warmup=False)
    hook.assert_called_once_with({"x": second, "warmup": False, "width": 8})
    args, kwargs = kernel.run.call_args
    assert args[:6] == (5, 1, 1, 97, kernel.function, kernel.packed_metadata)
    assert args[-2] is second and args[-1] == 4
    assert kwargs == {}
    assert entry[(1,)](first[::2]) == (kernel, {"width": 4})
    assert source.run.call_count == 2


def test_cached_native_submission_and_warmup_use_separate_entrypoints(kernel_entry):
    entry, source, _, _ = kernel_entry
    tensor = torch.ones(4)
    entry.native_cache.run.return_value = ("native result",)
    assert entry[(1,)](tensor) == ("native result",)
    source.run.assert_not_called()
    assert entry[(2,)](tensor, warmup=True) == source.run.return_value
    source.run.assert_called_once_with(tensor, grid=(2,), warmup=True)
    assert entry.warmup(tensor) is source.warmup.return_value
    source.warmup.assert_called_once_with(tensor)


def test_prepare_persists_tuned_launch_metadata_for_the_runtime(
    runtime, kernel_entry, monkeypatch
):
    entry, source, kernel, _ = kernel_entry
    triton = ModuleType("triton.runtime")
    triton.Heuristics = type("Heuristics", (), {})
    triton.Autotuner = type("Autotuner", (), {})
    monkeypatch.setitem(sys.modules, "triton.runtime", triton)
    heuristic = triton.Heuristics()
    heuristic.arg_names = ("x",)
    heuristic.values = {"BLOCK": lambda named: named["x"].numel()}
    heuristic.fn = source.jit_function
    source.fn = heuristic
    entry.power_of_two_heuristics = ("BLOCK",)
    entry.compile_before_enqueue = True
    entry.native_cache.run.side_effect = [b"miss", "submitted"]
    entry.native_cache.missing_key.return_value = b"key"
    tensor = torch.ones(5)

    assert entry[lambda values: (values["BLOCK"],)](tensor, num_warps=4) == "submitted"
    source.jit_function.run.assert_called_once_with(
        tensor, grid=(8,), warmup=True, BLOCK=8, num_warps=4
    )
    args, kwargs = entry.native_cache.prepare.call_args
    key, positional, options, variant = args
    assert key == b"key" and positional[0] is tensor
    assert options == {"num_warps": 4, "warmup": False}
    assert variant[0] is kernel
    assert variant[4:8] == (
        {"width": 4, "BLOCK": 8, "num_warps": 4},
        {},
        {"BLOCK": 8},
        (),
    )
    assert kwargs == {}
    assert entry.native_cache.run.call_count == 2


def test_pointwise_fallback_retains_output_strides_and_tile_arguments(runtime):
    launcher = runtime._launcher
    launcher.PointwiseSchedule.return_value.return_value = None
    provider = Mock()
    owner = SimpleNamespace(
        fx=SimpleNamespace(num_output_tensors=lambda: 1, is_tensor=lambda i: i == 0),
        config=SimpleNamespace(
            prefer_block_pointer=True,
            prefer_1d_tile=False,
            max_tile_size=16,
            max_grid_size=(4,),
            balance_grid=True,
        ),
        _scalar_fn=lambda x: x,
        overloads={},
    )
    runtime.configure(
        None,
        Mock(return_value=provider),
        (
            lambda maximum, *shape: (2, 2),
            lambda tile: 2,
            lambda strides: sorted(range(len(strides)), key=strides.__getitem__),
            lambda tiles, maximum: (2, 2),
            lambda schema: False,
            8,
        ),
        {},
    )
    adapter = runtime.pointwise_instantiate(owner, 2)
    assert runtime.pointwise_instantiate(owner, 2) is adapter
    value = torch.ones(3, 4)
    output = torch.empty(4, 3).T
    assert adapter(value, out0=output) is output
    args, options = provider.run.call_args
    assert args[0] is value and args[1] is output
    assert args[2:] == (4, 1, 1, 0, 1, 3, 0, 1, 3, 4, 12)
    assert options == {
        "grid": (2, 1, 1),
        "num_warps": 2,
        "tiles_per_cta": 2,
        "one_tile_per_cta": False,
        "tile_size0": 2,
        "tile_size1": 2,
    }
    with pytest.raises(ValueError, match="broadcasted inputs"):
        adapter(value[:, :2], out0=output)
    empty = torch.empty(0, 4)
    assert adapter(empty, out0=empty) is empty
    assert provider.run.call_count == 1


def test_tensor_argument_key_tracks_layout_and_dtype(runtime):
    x = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    assert runtime.argument_key(x) == (torch.float32, True, (4, 8), (8, 1))
    assert runtime.argument_key(x[:, 1:]) == (torch.float32, False, (4, 7), (8, 1))
    descriptor = SimpleNamespace(
        base=x, shape=[4, 8], strides=[8, 1], block_shape=[2, 4], padding="zero"
    )
    assert runtime.argument_key([descriptor, 3]) == (
        (runtime.argument_key(x), (4, 8), (8, 1), (2, 4), "zero"),
        (int, 3),
    )
