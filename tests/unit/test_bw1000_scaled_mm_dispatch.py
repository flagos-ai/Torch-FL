# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call, sentinel

import pytest


@pytest.fixture
def launchers(monkeypatch):
    def stub(name, **attrs):
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    def load(name):
        spec = spec_from_file_location(
            f"{package.__name__}.{name}", source / f"{name}.py"
        )
        module = module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        return module

    source = Path(__file__).resolve().parents[2] / "torch_fl" / "quantization"
    stub("torch_fl", __path__=[])
    package = stub("torch_fl.quantization", __path__=[])
    platform = stub("torch_fl._platform", build_info=Mock())
    torch = stub(
        "torch",
        bfloat16=sentinel.bfloat16,
        cuda=SimpleNamespace(get_device_properties=Mock()),
    )
    stub(
        "triton",
        __path__=[],
        jit=lambda fn: fn,
        cdiv=lambda x, y: (x + y - 1) // y,
    )
    stub("triton.language", constexpr=object())
    generic = stub(
        f"{package.__name__}._scaled_mm_kernel",
        launch_software_scaled_mm=Mock(),
    )
    cached = stub(f"{package.__name__}._scaled_mm_launch", launch_with_cache=Mock())

    return SimpleNamespace(
        load=load,
        build_info=platform.build_info,
        torch=torch,
        generic=generic.launch_software_scaled_mm,
        cached=cached.launch_with_cache,
    )


def _tensor(shape, stride, *, contiguous=True, pointer=16, dtype=sentinel.bfloat16):
    return SimpleNamespace(
        shape=shape,
        size=lambda i: shape[i],
        stride=lambda i=None: stride if i is None else stride[i],
        is_contiguous=lambda: contiguous,
        data_ptr=lambda: pointer,
        dtype=dtype,
    )


def test_hygon_uses_the_operand_device_architecture(launchers):
    devices = ["gfx936:sramecc-:xnack-", "gfx938:sramecc+:xnack-", "gfx90a"]
    properties = launchers.torch.cuda.get_device_properties
    properties.side_effect = lambda index: SimpleNamespace(gcnArchName=devices[index])
    launchers.build_info.return_value = SimpleNamespace(vendor="hygon")
    bridge = launchers.load("_scaled_mm")
    bw1000 = launchers.load("_scaled_mm_bw1000")
    bw1000.launch_scaled_mm = Mock()

    for index, expected in [
        (1, launchers.generic),
        (0, bw1000.launch_scaled_mm),
        (2, launchers.generic),
        (1, launchers.generic),
    ]:
        a = SimpleNamespace(device=SimpleNamespace(index=index))
        args = (a, sentinel.b, sentinel.scale_a, sentinel.scale_b, None, sentinel.out)
        assert bridge.launch(*args, False) is sentinel.out
        expected.assert_called_with(*args, fp8_output=False)

    assert properties.call_args_list == [call(1), call(0), call(2)]
    assert launchers.generic.call_count == 3
    bw1000.launch_scaled_mm.assert_called_once()


@pytest.mark.parametrize(
    "m,kernel,grid,constants,warps,stages",
    [
        (1, "gemv_dot2", (2048, 1, 1), (4096, 2, 512), 1, 1),
        (128, "gemm", (64, 1, 1), (128, 4096, 4096, 128, 32, 128), 4, 2),
    ],
)
def test_bw1000_uses_measured_packed_launchers(
    launchers, m, kernel, grid, constants, warps, stages
):
    device_launcher = launchers.load("_scaled_mm_bw1000")
    a = _tensor((m, 4096), (4096, 1))
    b = _tensor((4096, 4096), (1, 4096))
    out = _tensor((m, 4096), (4096, 1))
    device_launcher.launch_scaled_mm(
        a, b, sentinel.scale_a, sentinel.scale_b, None, out, fp8_output=False
    )

    launchers.cached.assert_called_once_with(
        getattr(device_launcher, kernel),
        grid,
        (a, b, sentinel.scale_a, sentinel.scale_b, out),
        constants,
        num_warps=warps,
        num_stages=stages,
    )
    launchers.generic.assert_not_called()


@pytest.mark.parametrize(
    "unsupported",
    [
        "shape",
        "bias",
        "fp8",
        "f32",
        "a_layout",
        "b_layout",
        "out_layout",
        "a_align",
        "b_align",
    ],
)
def test_bw1000_falls_back_for_unhandled_operands(launchers, unsupported):
    device_launcher = launchers.load("_scaled_mm_bw1000")
    m = 2 if unsupported == "shape" else 128
    a = _tensor(
        (m, 4096),
        (8192, 2) if unsupported == "a_layout" else (4096, 1),
        contiguous=unsupported != "a_layout",
        pointer=17 if unsupported == "a_align" else 16,
    )
    b = _tensor(
        (4096, 4096),
        (4096, 1) if unsupported == "b_layout" else (1, 4096),
        pointer=17 if unsupported == "b_align" else 16,
    )
    out = _tensor(
        (m, 4096),
        (1, m) if unsupported == "out_layout" else (4096, 1),
        contiguous=unsupported != "out_layout",
        dtype=sentinel.f32 if unsupported == "f32" else sentinel.bfloat16,
    )
    bias = sentinel.bias if unsupported == "bias" else None
    args = (a, b, sentinel.scale_a, sentinel.scale_b, bias, out)

    device_launcher.launch_scaled_mm(*args, fp8_output=unsupported == "fp8")

    launchers.generic.assert_called_once_with(*args, fp8_output=unsupported == "fp8")
    launchers.cached.assert_not_called()
