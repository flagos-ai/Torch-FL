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


@pytest.mark.parametrize(
    "levels,disabled,manager_threshold,emits",
    [
        ([0, 10], False, 0, True),
        ([0, 20], False, 0, False),
        ([0, 0], False, 0, True),
        ([10], True, 0, False),
        ([10], False, 10, False),
    ],
)
def test_native_logger_uses_the_first_explicit_effective_level(
    runtime, levels, disabled, manager_threshold, emits
):
    parent = None
    for level in reversed(levels):
        parent = SimpleNamespace(level=level, parent=parent)
    parent.disabled = disabled
    parent.manager = SimpleNamespace(_disable=manager_threshold)
    parent.debug = Mock()
    logger = runtime.Logger(parent)

    logger.debug("tile count %s", 12, stacklevel=2)

    if emits:
        parent.debug.assert_called_once_with("tile count %s", 12, stacklevel=2)
    else:
        parent.debug.assert_not_called()
    assert logger.level == levels[0]


def test_warmup_restores_only_declared_triton_dtype_constants(
    runtime, kernel_entry, monkeypatch
):
    class DType:
        pass

    dtype = DType()
    triton = ModuleType("triton")
    triton.language = SimpleNamespace(dtype=DType, int32=dtype)
    monkeypatch.setitem(sys.modules, "triton", triton)
    entry, source, _, _ = kernel_entry
    entry.params += (parameter("element_ty", "unused"),)
    marker = "__flagos_triton_dtype__:int32"

    entry[lambda values: (values["width"],)](marker, 4, marker, warmup=True)
    assert source.run.call_args.args == (marker, 4, dtype)
    source.run.reset_mock()
    entry[(2,)](marker, element_ty=marker, warmup=True)
    source.run.assert_called_once_with(marker, element_ty=dtype, grid=(2,), warmup=True)
    with pytest.raises(ValueError, match="unknown Triton dtype.*missing"):
        entry[(2,)](marker, element_ty="__flagos_triton_dtype__:missing", warmup=True)
    assert source.run.call_count == 1


def test_device_scope_restores_selection_and_exposes_capture_state(runtime):
    runtime._launcher.is_capturing = Mock(return_value=True)
    original = SimpleNamespace(get_device_properties=lambda index: index)
    device_api = runtime.DeviceAPI(original)
    assert device_api.is_current_stream_capturing()
    runtime._launcher.is_capturing.assert_called_once_with(0)
    assert device_api.get_device_properties(2) == 2

    with pytest.raises(ValueError, match="launch failure"):
        with device_api.device(torch.device("cuda:2")):
            runtime._C._exchangeDevice.assert_called_once_with(2)
            raise ValueError("launch failure")
    runtime._C._set_device.assert_called_once_with(1)


@pytest.mark.parametrize("mode", ["accepted", "overlap", "unresolved", "unknown"])
def test_compilation_reconciles_autotuned_and_explicit_options(
    kernel_entry, monkeypatch, mode
):
    class Autotuner(SimpleNamespace):
        pass

    class Heuristics(SimpleNamespace):
        pass

    entry, source, _, _ = kernel_entry
    monkeypatch.setitem(
        sys.modules,
        "triton.runtime",
        SimpleNamespace(Autotuner=Autotuner, Heuristics=Heuristics),
    )
    source.fn = Autotuner(fn=source.jit_function if mode != "unknown" else object())
    config = SimpleNamespace(
        kwargs={"width": 32}, all_kwargs=lambda: {"width": 32, "num_warps": 4}
    )
    monkeypatch.setattr(
        entry,
        "autotuner_config",
        lambda *args: None if mode == "unresolved" else config,
    )
    options = {"width": 16} if mode == "overlap" else {"warmup": False}
    grid = (3,)
    actual = entry.compile_metadata((torch.ones(4),), options, grid)
    if mode == "accepted":
        assert actual == (
            {"warmup": False, "grid": grid, "width": 32, "num_warps": 4},
            {"width": 32},
            {},
        )
    else:
        assert actual is None
    assert "grid" not in options


def test_cached_launch_rebinds_tuned_and_heuristic_arguments(kernel_entry):
    entry, source, kernel, _ = kernel_entry
    entry.native_cache.run.return_value = b"missing on native fast path"
    source.kernel_cache[0]["specialization"] = (
        kernel,
        source.run.return_value[1],
        {"TILE": 8},
        {"TAIL": True},
        (),
    )
    entry.params += (parameter("TILE"), parameter("TAIL"), parameter("STAGES", 2))
    entry.defaults["STAGES"] = 2
    value = torch.arange(4)

    assert entry[(1,)](value) == source.run.return_value
    assert entry[(1,)](value) == source.run.return_value

    assert kernel.run.call_args.args[-4:] == (4, 8, True, 2)
    assert entry.native_cache.prepare.call_count == 2
    source.run.assert_called_once_with(value, grid=(1,), warmup=False)
    del entry.defaults["STAGES"]
    with pytest.raises(RuntimeError, match="missing kernel argument: STAGES"):
        entry[(1,)](value)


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


def test_autotuner_metadata_matches_the_runtime_cache(
    runtime, kernel_entry, monkeypatch
):
    from enum import Enum

    class RunMode(Enum):
        NORMAL = "normal"
        CAPTURE = "capture"

    class TuningMode(Enum):
        COST_MODEL = "cost-model"

    class LibTuner:
        pass

    class Autotuner:
        pass

    calls = []
    candidate = SimpleNamespace(
        pre_hook=None,
        kwargs={"BLOCK": 32},
        all_kwargs=lambda: {"BLOCK": 32, "num_warps": 4},
    )
    other = SimpleNamespace(
        pre_hook=None,
        kwargs={"BLOCK": 16},
        all_kwargs=lambda: {"BLOCK": 16, "num_warps": 2},
    )

    def runtime_candidates(wrapper, operation, options):
        calls.append((wrapper, operation, options))
        return wrapper.configs

    modules = {
        "flag_gems.flagtune.inference": SimpleNamespace(
            cost_model=SimpleNamespace(runtime_candidates=runtime_candidates)
        ),
        "flag_gems.runtime": SimpleNamespace(TuningMode=TuningMode),
        "flag_gems.utils.libentry": SimpleNamespace(
            LibTuner=LibTuner, LibTunerRunMode=RunMode
        ),
        "triton.runtime": SimpleNamespace(Autotuner=Autotuner),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    entry, source, _, _ = kernel_entry
    source._has_flagtune_tuner = False
    tuner = LibTuner()
    tuner._run_mode = RunMode.NORMAL
    tuner._flagtune_mode = TuningMode.COST_MODEL
    tuner._flagtune_op_name = "relu"
    tuner.arg_names = ["x"]
    tuner.configs = [candidate]
    tuner.cache = {}
    tuner.get_key = lambda named: named["x"].shape
    tensor = torch.zeros(64)

    assert entry.autotuner_config(tuner, (tensor,), {}) is None
    entry.permit_single_config = True
    assert entry.autotuner_config(tuner, (tensor,), {}) is candidate
    assert calls == [(tuner, "relu", {})]
    tuner.cache[tensor.shape] = other
    assert entry.autotuner_config(tuner, (tensor,), {}) is None
    tuner.cache[tensor.shape] = candidate
    assert entry.autotuner_config(tuner, (tensor,), {}) is candidate
    tuner.configs.append(other)
    assert entry.autotuner_config(tuner, (tensor,), {}) is None

    entry.eager_config = candidate.all_kwargs()
    assert entry.autotuner_config(tuner, (tensor,), {}) is candidate
    tuner.user_defined_post_hook = True
    assert entry.autotuner_config(tuner, (tensor,), {}) is None
    tuner.user_defined_post_hook = False
    tuner._run_mode = RunMode.CAPTURE
    assert entry.autotuner_config(tuner, (tensor,), {}) is None


@pytest.mark.parametrize("major, expected_tile", [(8, 16), (9, 1024)])
def test_pointwise_fill_uses_the_expected_tile_for_the_device(
    runtime, major, expected_tile
):
    launcher = runtime._launcher
    launcher.PointwiseSchedule.return_value.return_value = None
    provider = Mock()

    def fill_scalar(value):
        return value

    config = SimpleNamespace(
        prefer_block_pointer=False,
        prefer_1d_tile=True,
        max_tile_size=16,
        max_grid_size=(4,),
    )
    schema = SimpleNamespace(num_output_tensors=lambda: 1, is_tensor=lambda i: False)
    owner = SimpleNamespace(
        fx=schema,
        config=config,
        _scalar_fn=fill_scalar,
        overloads={},
        _native_pointwise_module="flag_gems.ops.fill",
    )
    factory = Mock(return_value=provider)
    runtime.configure(
        None,
        factory,
        (
            lambda maximum, tasks: (maximum,),
            lambda tile: 4 if tile >= 1024 else 2,
            None,
            None,
            lambda schema: False,
            major,
        ),
        {},
    )
    output = torch.empty(1100)
    # The public source overload still carries a tensor device anchor even
    # when the actual arithmetic fills its storage from a scalar.
    schema.is_tensor = lambda index: index == 0
    adapter = runtime.pointwise_instantiate(owner, 1)
    assert adapter(output, 3, out0=output) is output
    _, options = provider.run.call_args
    assert options["tile_size"] == expected_tile
    assert options["grid"] == ((2, 1, 1) if major == 9 else (4, 1, 1))
    assert options["num_warps"] == (4 if major == 9 else 2)

    config.max_grid_size = (8,)
    assert runtime.pointwise_instantiate(owner, 1) is not adapter
    assert factory.call_count == 2
