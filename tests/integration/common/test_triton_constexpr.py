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

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch._inductor.codegen import wrapper


class _Constexpr:
    def __init__(self, value):
        self.value = value

    def __call__(self, *args):
        return self.value(*args)


@_Constexpr
def _double(x):
    return x * 2


def _increment(x):
    return x + 1


_DOUBLE_ALIAS = _double
_INCREMENT = _Constexpr(_increment)
_SCALE = _Constexpr(3)


def _helper(x):
    return _INCREMENT(_DOUBLE_ALIAS(x)) * _SCALE.value


def _kernel(x):
    return _helper(x)


def _jit_stub(fn):
    return SimpleNamespace(fn=fn, src=inspect.getsource(fn), __name__=fn.__name__)


@pytest.mark.anyplatform
def test_inductor_serializes_callable_triton_constexprs(monkeypatch):
    # Only the codegen interface to Triton is needed, including on Metal wheels.
    triton = ModuleType("triton")
    triton.JITFunction = SimpleNamespace
    triton.jit = lambda fn: fn
    triton.language = ModuleType("triton.language")
    triton.language.constexpr = _Constexpr
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", triton.language)
    monkeypatch.setitem(globals(), "_helper", _jit_stub(_helper))

    source = wrapper.user_defined_triton_kernel_transitive_closure_source_code(
        _jit_stub(_kernel)
    )
    namespace = {"triton": triton, "tl": triton.language}
    exec(compile(source, "<inductor-triton-kernel>", "exec"), namespace)

    values = torch.arange(8, dtype=torch.int32)
    torch.testing.assert_close(namespace["_kernel"](values), (values * 2 + 1) * 3)
    assert namespace["_DOUBLE_ALIAS"] is _double
    assert namespace["_INCREMENT"].value is _increment


@pytest.mark.anyplatform
def test_inductor_gammainc_lowering():
    def gammainc(x):
        return torch.special.gammainc(x, x + 1.0)

    host = torch.tensor([0.2, 0.4, 0.6, 0.8], dtype=torch.float32)
    data = host.to("flagos:0")
    result = torch.compile(gammainc, fullgraph=True)(data)
    assert result.device == data.device
    torch.testing.assert_close(result.cpu(), gammainc(host), rtol=1e-5, atol=1e-6)
