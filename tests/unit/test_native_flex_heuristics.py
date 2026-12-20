# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for Native Host flex-attention heuristic delegation."""

import sys
import types

import pytest
import torch

from torch_fl.compat import cuda, nvidia_runtime

_install = nvidia_runtime._install_flex_attention_heuristics


@pytest.fixture
def fake_choices(monkeypatch):
    class FakeChoices:
        def __init__(self):
            self.calls = []

        def get_config_heuristics(self, device_type="cuda"):
            return {"device_type": device_type}

        def get_flex_attention_fwd_configs(
            self, head_dim, dtype, device_type="cuda", *args, **kwargs
        ):
            call = (head_dim, dtype, device_type, args, kwargs)
            self.calls.append(("fwd", call))
            return call

        def get_flex_attention_bwd_configs(
            self, head_dim, dtype, *args, device_type="cpu", **kwargs
        ):
            call = (head_dim, dtype, device_type, args, kwargs)
            self.calls.append(("bwd", call))
            return call

    choices_module = types.ModuleType("torch._inductor.choices")
    choices_module.InductorChoices = FakeChoices
    inductor_package = types.ModuleType("torch._inductor")
    inductor_package.__path__ = []
    inductor_package.choices = choices_module
    monkeypatch.setitem(sys.modules, "torch._inductor", inductor_package)
    monkeypatch.setitem(sys.modules, "torch._inductor.choices", choices_module)
    monkeypatch.setattr(cuda, "is_active", lambda: True)
    return FakeChoices


def test_alias_off_leaves_original_and_installed_methods_unchanged(
    fake_choices, monkeypatch
):
    monkeypatch.setattr(cuda, "is_active", lambda: False)
    fwd, bwd = (
        fake_choices.get_flex_attention_fwd_configs,
        fake_choices.get_flex_attention_bwd_configs,
    )
    _install()
    assert fake_choices.get_flex_attention_fwd_configs is fwd
    assert fake_choices.get_flex_attention_bwd_configs is bwd
    monkeypatch.setattr(cuda, "is_active", lambda: True)
    _install()
    monkeypatch.setattr(cuda, "is_active", lambda: False)
    c = fake_choices()
    assert (
        c.get_flex_attention_fwd_configs(128, torch.bfloat16, "flagos")[2] == "flagos"
    )
    assert (
        c.get_flex_attention_bwd_configs(64, torch.float16, device_type="flagos")[2]
        == "flagos"
    )


@pytest.mark.parametrize(
    "dim, dtype", [(128, torch.bfloat16), (64, torch.float16), (256, torch.float32)]
)
@pytest.mark.parametrize(
    "req, exp", [("flagos", "cuda"), ("cuda", "cuda"), ("xpu", "xpu"), ("cpu", "cpu")]
)
def test_fwd_positional_translation_and_preserved_args(
    fake_choices, dim, dtype, req, exp
):
    _install()
    c = fake_choices()
    result = c.get_flex_attention_fwd_configs(dim, dtype, req, "extra", flag=True)
    assert result == (dim, dtype, exp, ("extra",), {"flag": True})


def test_keyword_keyword_only_and_omitted_defaults(fake_choices):
    _install()
    c = fake_choices()
    assert c.get_flex_attention_fwd_configs(
        head_dim=128, dtype=torch.bfloat16, device_type="flagos", extra="x"
    ) == (128, torch.bfloat16, "cuda", (), {"extra": "x"})
    assert c.get_flex_attention_bwd_configs(
        64, torch.float16, "extra", device_type="flagos", flag=True
    ) == (64, torch.float16, "cuda", ("extra",), {"flag": True})
    assert (
        c.get_flex_attention_bwd_configs(64, torch.float16, device_type="xpu")[2]
        == "xpu"
    )
    # No fallback default is injected: omitted device_type keeps upstream's own default.
    assert c.get_flex_attention_fwd_configs(128, torch.bfloat16) == (
        128,
        torch.bfloat16,
        "cuda",
        (),
        {},
    )
    assert c.get_flex_attention_bwd_configs(64, torch.float16) == (
        64,
        torch.float16,
        "cpu",
        (),
        {},
    )


@pytest.mark.parametrize(
    "missing",
    [
        "get_flex_attention_fwd_configs",
        "get_flex_attention_bwd_configs",
        "get_config_heuristics",
    ],
)
def test_missing_method_is_ignored(fake_choices, monkeypatch, missing):
    monkeypatch.delattr(fake_choices, missing)
    methods = (
        "get_flex_attention_fwd_configs",
        "get_flex_attention_bwd_configs",
        "get_config_heuristics",
    )
    before = {name: getattr(fake_choices, name, None) for name in methods}
    _install()
    assert all(getattr(fake_choices, name, None) is before[name] for name in methods)


def test_repeated_install_does_not_double_wrap(fake_choices):
    _install()
    fwd, bwd = (
        fake_choices.get_flex_attention_fwd_configs,
        fake_choices.get_flex_attention_bwd_configs,
    )
    _install()
    assert fake_choices.get_flex_attention_fwd_configs is fwd
    assert fake_choices.get_flex_attention_bwd_configs is bwd
    c = fake_choices()
    c.get_flex_attention_fwd_configs(128, torch.bfloat16, "flagos")
    assert c.calls == [("fwd", (128, torch.bfloat16, "cuda", (), {}))]
