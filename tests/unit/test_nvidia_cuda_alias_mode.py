# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check NVIDIA device argument routing when the CUDA driver is unavailable."""

import importlib.util
import sys
import types

import pytest

from native_host_test_utils import torch_fl_source

torch = pytest.importorskip("torch")
_SOURCE = torch_fl_source("compat/cuda.py")
_FLAGOS = "flagos"


def test_cuda_compatibility_mode_preserves_the_device_and_transfer_arguments(
    monkeypatch,
):
    if torch._C._get_privateuse1_backend_name() != "flagos":
        torch.utils.rename_privateuse1_backend("flagos")
    package = types.ModuleType("torch_fl")
    package._env = types.SimpleNamespace(flag=lambda name, default: default)
    package._platform = types.SimpleNamespace(
        build_info=lambda: types.SimpleNamespace(vendor="nvidia")
    )
    monkeypatch.setitem(sys.modules, "torch_fl", package)
    spec = importlib.util.spec_from_file_location("_test_cuda_mode", _SOURCE)
    aliases = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(aliases)
    modes = []

    class Tensor:
        def to(self, device, **kwargs):
            return device, kwargs

    real_device = torch.device
    facade = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        _C=types.SimpleNamespace(
            _get_privateuse1_backend_name=lambda: _FLAGOS,
            _push_on_torch_function_stack=modes.append,
        ),
        device=real_device,
        Tensor=Tensor,
        preserve_format=torch.preserve_format,
    )
    monkeypatch.setattr(aliases, "torch", facade)
    device_types = []
    monkeypatch.setattr(
        aliases,
        "_keep_device_identity_checks_working",
        lambda *args: device_types.append(args),
    )
    flagos = types.SimpleNamespace(
        device_count=lambda: 2,
        current_device=lambda: 1,
        set_device=lambda index: None,
        synchronize=lambda: None,
        get_device_properties=lambda index: index,
    )
    aliases.install_alias(flagos)

    assert aliases.is_active() and facade.cuda.is_available()
    assert not aliases.has_real_cuda()
    assert facade.cuda.get_device_properties is flagos.get_device_properties
    assert device_types == [(real_device, facade.device)]
    assert facade.device("cuda", 1) == real_device(_FLAGOS, 1)
    assert facade.device(device="cuda").index is None
    assert isinstance(real_device("cpu"), facade.device)
    assert facade.device("cpu").type == "cpu"
    (mode,) = modes
    kwargs = {"device": "cuda:1", "dtype": torch.float32}
    assert mode.__torch_function__(lambda **kw: kw, (), kwargs=kwargs) == {
        "device": "flagos:1",
        "dtype": torch.float32,
    }
    assert kwargs["device"] == "cuda:1"
    assert mode.__torch_function__(Tensor.to, (), (Tensor(), real_device("cuda"))) == (
        real_device(_FLAGOS),
        {},
    )
    assert mode.__torch_function__(Tensor.to, (), (Tensor(), "cpu")) == ("cpu", {})
