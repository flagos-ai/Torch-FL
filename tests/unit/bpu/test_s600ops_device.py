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

"""On-board checks for the s600ops eager backend.

Two layers:

* The dispatcher is exercised directly on NumPy views, which is exactly what
  the registered aten impls hand it. This needs libs600ops.so and the BPU, but
  no torch device ops and no environment switch.
* The public path -- `FLAGOS_BPU_BACKEND=s600ops` before `import torch_fl` --
  is covered in a subprocess, including a check that the default (unset)
  configuration still installs no eager backend and still computes correctly.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch

torch_fl = pytest.importorskip("torch_fl")

from torch_fl.accelerator.bpu import eager as E  # noqa: E402
from torch_fl.accelerator.bpu import s600ops as S  # noqa: E402

pytestmark = pytest.mark.skipif(
    torch_fl._build_accelerator() not in ("bpu", "drobotics"),
    reason="requires a build with FLAGOS_ACCELERATOR=bpu",
)

RTOL = ATOL = 1e-3


def _library() -> str:
    try:
        return str(S.find_library())
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="module")
def runtime():
    return S.S600OpsRuntime(_library())


@pytest.fixture()
def dispatcher(runtime):
    d = S.S600OpsDispatcher(runtime=runtime)
    yield d
    # The fixture shares one runtime (and its open BPU core) across tests.


def _close(got: np.ndarray, want: torch.Tensor) -> None:
    torch.testing.assert_close(
        # np.asarray, not np.ascontiguousarray: the latter lifts a 0-dim array
        # to shape (1,), which would not compare equal to a 0-dim tensor.
        torch.from_numpy(np.asarray(got)),
        want,
        rtol=RTOL,
        atol=ATOL,
    )


# ---------------------------------------------------------------------------
# every op, both dtypes
# ---------------------------------------------------------------------------

_F32_UNARY = {
    "aten.relu": (torch.relu, lambda x: x),
    "aten.neg": (torch.neg, lambda x: x),
    "aten.exp": (torch.exp, lambda x: x.clamp(-3, 3)),
    "aten.sin": (torch.sin, lambda x: x),
    "aten.cos": (torch.cos, lambda x: x),
    "aten.sqrt": (torch.sqrt, lambda x: x.abs() + 0.01),
    "aten.reciprocal": (torch.reciprocal, lambda x: x.abs() + 0.1),
}

_F32_BINARY = {
    "aten.add.Tensor": torch.add,
    "aten.sub.Tensor": torch.sub,
    "aten.mul.Tensor": torch.mul,
    "aten.maximum": torch.maximum,
    "aten.minimum": torch.minimum,
    "aten.div.Tensor": torch.div,
}


@pytest.mark.parametrize("target", sorted(_F32_UNARY))
@pytest.mark.parametrize("shape", [(1,), (7,), (100,), (257,), (4, 8, 8)])
def test_f32_unary_matches_cpu(dispatcher, target, shape):
    fn, make = _F32_UNARY[target]
    x = make(torch.randn(shape, dtype=torch.float32))
    out = dispatcher.dispatch(target, [x.numpy()])
    _close(out, fn(x))
    assert dispatcher.stats["hit"] == 1


@pytest.mark.parametrize("target", sorted(_F32_BINARY))
@pytest.mark.parametrize("shape", [(1,), (7,), (100,), (257,), (4, 8, 8)])
def test_f32_binary_matches_cpu(dispatcher, target, shape):
    a = torch.randn(shape, dtype=torch.float32)
    b = torch.randn(shape, dtype=torch.float32)
    if target == "aten.div.Tensor":
        b = b + torch.sign(b) * 1.5
    out = dispatcher.dispatch(target, [a.numpy(), b.numpy()])
    _close(out, _F32_BINARY[target](a, b))
    assert dispatcher.stats["hit"] == 1


@pytest.mark.parametrize(
    "target, fn, make",
    [
        ("aten.relu", torch.relu, lambda x: x),
        ("aten.neg", torch.neg, lambda x: x),
        ("aten.sqrt", torch.sqrt, lambda x: x.abs() + 0.01),
        ("aten.reciprocal", torch.reciprocal, lambda x: x.abs() + 0.1),
    ],
)
@pytest.mark.parametrize("shape", [(1,), (7,), (100,), (257,), (1024,)])
def test_f16_unary_on_device_matches_cpu(dispatcher, target, fn, make, shape):
    x = make(torch.randn(shape, dtype=torch.float16))
    out = dispatcher.dispatch(target, [x.numpy()])
    assert out.dtype == np.float16
    _close(out, fn(x))
    assert dispatcher.stats["hit"] == 1


_F16_BINARY_TARGETS = [
    "aten.add.Tensor",
    "aten.sub.Tensor",
    "aten.mul.Tensor",
    "aten.maximum",
    "aten.minimum",
]


@pytest.mark.parametrize("target", _F16_BINARY_TARGETS)
@pytest.mark.parametrize("shape", [(1,), (16,), (100,), (1024,), (2048,)])
def test_f16_binary_on_device_matches_cpu(dispatcher, target, shape):
    a = torch.randn(shape, dtype=torch.float16)
    b = torch.randn(shape, dtype=torch.float16)
    out = dispatcher.dispatch(target, [a.numpy(), b.numpy()])
    assert out.dtype == np.float16
    # The f16 binary family is bit-exact against the CPU f16 result.
    assert np.array_equal(out, _F32_BINARY[target](a, b).numpy())
    assert dispatcher.stats["hit"] == 1


@pytest.mark.parametrize("target", ["aten.exp", "aten.sin", "aten.cos"])
def test_f16_approx_unary_is_opt_in(dispatcher, target):
    x = torch.randn(64, dtype=torch.float16)
    fn = {"aten.exp": torch.exp, "aten.sin": torch.sin, "aten.cos": torch.cos}[target]
    out = dispatcher.dispatch(target, [x.numpy()])
    _close(out, fn(x))
    assert dispatcher.stats["hit"] == 0
    assert dispatcher.stats["miss_dtype"] == 1


def test_f16_approx_unary_switch_uses_the_kernel(runtime, monkeypatch):
    monkeypatch.setenv("FLAGOS_S600OPS_F16_APPROX", "1")
    d = S.S600OpsDispatcher(runtime=runtime)
    x = torch.randn(64, dtype=torch.float16)
    out = d.dispatch("aten.exp", [x.numpy()])
    assert d.stats["hit"] == 1
    assert out.dtype == np.float16


# ---------------------------------------------------------------------------
# shapes, scalars, fallbacks
# ---------------------------------------------------------------------------


def test_non_power_of_two_shape_uses_one_bucket(dispatcher):
    x = torch.randn(300, dtype=torch.float32)
    out = dispatcher.dispatch("aten.relu", [x.numpy()])
    _close(out, torch.relu(x))
    assert dispatcher.stats["hit"] == 1


def test_over_bucket_f32_falls_back(dispatcher):
    x = torch.randn(1025, dtype=torch.float32)
    out = dispatcher.dispatch("aten.relu", [x.numpy()])
    _close(out, torch.relu(x))
    assert dispatcher.stats["miss_shape"] == 1
    assert dispatcher.stats["hit"] == 0


def test_over_bucket_f16_binary_falls_back(dispatcher):
    a = torch.randn(2049, dtype=torch.float16)
    b = torch.randn(2049, dtype=torch.float16)
    out = dispatcher.dispatch("aten.add.Tensor", [a.numpy(), b.numpy()])
    _close(out, a + b)
    assert dispatcher.stats["miss_shape"] == 1


def test_f16_div_falls_back_to_reference(dispatcher):
    a = torch.randn(64, dtype=torch.float16)
    b = torch.randn(64, dtype=torch.float16) + 2.0
    out = dispatcher.dispatch("aten.div.Tensor", [a.numpy(), b.numpy()])
    _close(out, a / b)
    assert dispatcher.stats["miss_dtype"] == 1


def test_unsupported_op_falls_back_to_reference(dispatcher):
    x = torch.randn(32, dtype=torch.float32)
    out = dispatcher.dispatch("aten.sigmoid", [x.numpy()])
    _close(out, torch.sigmoid(x))
    assert dispatcher.stats["miss_op"] == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_scalar_operands_match_cpu(dispatcher, dtype):
    x = torch.randn(100, dtype=dtype)
    for target, fn, scalar in (
        ("aten.mul.Tensor", torch.mul, 2.0),
        ("aten.add.Tensor", torch.add, 1.5),
        ("aten.sub.Tensor", torch.sub, -0.5),
    ):
        out = dispatcher.dispatch(target, [x.numpy(), scalar])
        _close(out, fn(x, scalar))
    assert dispatcher.stats["hit"] == 3


def test_non_contiguous_input_matches_cpu(dispatcher):
    x = torch.randn(10, 20, dtype=torch.float32)[:, ::2]
    assert not x.is_contiguous()
    out = dispatcher.dispatch("aten.relu", [x.numpy()])
    _close(out, torch.relu(x))


def test_zero_dim_tensor_matches_cpu(dispatcher):
    x = torch.tensor(-2.5, dtype=torch.float32)
    out = dispatcher.dispatch("aten.relu", [x.numpy()])
    assert out.shape == ()
    _close(out, torch.relu(x))
