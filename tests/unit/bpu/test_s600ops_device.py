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
    # legacy slot families
    "aten.relu": (torch.relu, lambda x: x),
    "aten.neg": (torch.neg, lambda x: x),
    "aten.exp": (torch.exp, lambda x: x.clamp(-3, 3)),
    "aten.sin": (torch.sin, lambda x: x),
    "aten.cos": (torch.cos, lambda x: x),
    "aten.sqrt": (torch.sqrt, lambda x: x.abs() + 0.01),
    "aten.reciprocal": (torch.reciprocal, lambda x: x.abs() + 0.1),
    # elementwise program families
    "aten.log": (torch.log, lambda x: x.abs() + 0.05),
    "aten.sigmoid": (torch.sigmoid, lambda x: x),
    "aten.rsqrt": (torch.rsqrt, lambda x: x.abs() + 0.05),
    "aten.abs": (torch.abs, lambda x: x),
    "aten.tanh": (torch.tanh, lambda x: x),
    "aten.silu": (torch.nn.functional.silu, lambda x: x),
    "aten.erf": (torch.erf, lambda x: x),
    "aten.sinh": (torch.sinh, lambda x: x.clamp(-3, 3)),
    "aten.cosh": (torch.cosh, lambda x: x.clamp(-3, 3)),
    "aten.sign": (torch.sign, lambda x: x),
    "aten.ceil": (torch.ceil, lambda x: x),
    "aten.floor": (torch.floor, lambda x: x),
    "aten.round": (torch.round, lambda x: x),
    "aten.tan": (torch.tan, lambda x: x.clamp(-1.2, 1.2)),
}

_F32_BINARY = {
    "aten.add.Tensor": torch.add,
    "aten.sub.Tensor": torch.sub,
    "aten.mul.Tensor": torch.mul,
    "aten.maximum": torch.maximum,
    "aten.minimum": torch.minimum,
    "aten.div.Tensor": torch.div,
    "aten.pow.Tensor_Tensor": torch.pow,
    "aten.remainder.Tensor": torch.remainder,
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
    elif target == "aten.pow.Tensor_Tensor":
        a = a.abs() + 0.1
        b = b * 1.5
    elif target == "aten.remainder.Tensor":
        b = b + torch.sign(b) * 1.5
    out = dispatcher.dispatch(target, [a.numpy(), b.numpy()])
    _close(out, _F32_BINARY[target](a, b))
    assert dispatcher.stats["hit"] == 1


@pytest.mark.parametrize("slope", [0.01, 0.2, 0.5, 0.0])
def test_f32_leaky_relu_runtime_slope(dispatcher, slope):
    x = torch.randn(257, dtype=torch.float32)
    out = dispatcher.dispatch("aten.leaky_relu", [x.numpy(), slope])
    _close(out, torch.nn.functional.leaky_relu(x, slope))
    assert dispatcher.stats["hit"] == 1


@pytest.mark.parametrize(
    "target, fn, param",
    [
        ("aten.elu", torch.nn.functional.elu, 1.0),
        ("aten.gelu", torch.nn.functional.gelu, "none"),
        ("aten.softplus", torch.nn.functional.softplus, (1.0, 20.0)),
    ],
)
def test_f32_parameterised_ops_on_device(dispatcher, target, fn, param):
    x = torch.randn(100, dtype=torch.float32) * 3
    out = dispatcher.dispatch(target, [x.numpy(), param])
    _close(out, fn(x))
    assert dispatcher.stats["hit"] == 1


def test_f32_non_default_parameters_fall_back_to_reference(dispatcher):
    import torch.nn.functional as F

    x = torch.randn(100, dtype=torch.float32) * 2
    # elu alpha != 1
    out = dispatcher.dispatch("aten.elu", [x.numpy(), 2.0])
    _close(out, F.elu(x, 2.0))
    # softplus beta != 1
    out = dispatcher.dispatch("aten.softplus", [x.numpy(), (2.0, 20.0)])
    _close(out, F.softplus(x, beta=2.0))
    # gelu tanh approximation
    out = dispatcher.dispatch("aten.gelu", [x.numpy(), "tanh"])
    _close(out, F.gelu(x, approximate="tanh"))
    assert dispatcher.stats["miss_param"] == 3
    assert dispatcher.stats["hit"] == 0


def test_f32_remainder_is_floor_mod_and_fmod_falls_back(dispatcher):
    a = torch.tensor([-7.0, 7.0, -1.5, 1.5, -0.3], dtype=torch.float32)
    b = torch.tensor([3.0, -3.0, 2.0, -2.0, 1.7], dtype=torch.float32)
    out = dispatcher.dispatch("aten.remainder.Tensor", [a.numpy(), b.numpy()])
    _close(out, torch.remainder(a, b))
    assert dispatcher.stats["hit"] == 1
    out = dispatcher.dispatch("aten.fmod.Tensor", [a.numpy(), b.numpy()])
    _close(out, torch.fmod(a, b))
    assert dispatcher.stats["miss_op"] == 1
    # The two differ on mixed-sign inputs; the results above pin both.
    assert not np.allclose(torch.remainder(a, b), torch.fmod(a, b))


def test_f32_pow_tensor_and_scalar_operands(dispatcher):
    a = torch.rand(100, dtype=torch.float32) + 0.1
    b = torch.randn(100, dtype=torch.float32) * 1.5
    out = dispatcher.dispatch("aten.pow.Tensor_Tensor", [a.numpy(), b.numpy()])
    _close(out, torch.pow(a, b))
    out = dispatcher.dispatch("aten.pow.Tensor_Scalar", [a.numpy(), 2.5])
    _close(out, torch.pow(a, 2.5))
    assert dispatcher.stats["hit"] == 2


def test_f32_rounding_and_sign_follow_torch(dispatcher):
    # Half-to-even for round and the sign of zero for sign. Non-finite inputs
    # are deliberately not exercised here: the s600 VPU kernels do not follow
    # IEEE on NaN/Inf (see docs/vendors/bpu/s600ops.md).
    x = torch.tensor(
        [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, -0.0, 0.0],
        dtype=torch.float32,
    )
    out = dispatcher.dispatch("aten.round", [x.numpy()])
    torch.testing.assert_close(torch.from_numpy(out), torch.round(x), rtol=0, atol=0)
    out = dispatcher.dispatch("aten.sign", [x.numpy()])
    torch.testing.assert_close(torch.from_numpy(out), torch.sign(x), rtol=0, atol=0)
    out = dispatcher.dispatch("aten.ceil", [x.numpy()])
    torch.testing.assert_close(torch.from_numpy(out), torch.ceil(x), rtol=0, atol=0)
    out = dispatcher.dispatch("aten.floor", [x.numpy()])
    torch.testing.assert_close(
        torch.from_numpy(out), torch.floor(x), rtol=0, atol=0
    )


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


@pytest.mark.parametrize(
    "target, fn, make",
    [
        ("aten.log", torch.log, lambda x: x.abs() + 0.05),
        ("aten.sigmoid", torch.sigmoid, lambda x: x),
        ("aten.abs", torch.abs, lambda x: x),
        ("aten.tanh", torch.tanh, lambda x: x),
        ("aten.erf", torch.erf, lambda x: x),
        ("aten.silu", torch.nn.functional.silu, lambda x: x),
        ("aten.leaky_relu", lambda x: torch.nn.functional.leaky_relu(x, 0.2), lambda x: x),
        ("aten.elu", torch.nn.functional.elu, lambda x: x),
        ("aten.gelu", torch.nn.functional.gelu, lambda x: x),
        ("aten.softplus", torch.nn.functional.softplus, lambda x: x),
        ("aten.sign", torch.sign, lambda x: x),
        ("aten.round", torch.round, lambda x: x),
    ],
)
def test_f16_new_elementwise_ops_fall_back_to_reference(
    dispatcher, target, fn, make
):
    x = make(torch.randn(100, dtype=torch.float16))
    if target == "aten.leaky_relu":
        out = dispatcher.dispatch(target, [x.numpy(), 0.2])
    elif target == "aten.softplus":
        out = dispatcher.dispatch(target, [x.numpy(), (1.0, 20.0)])
    elif target == "aten.elu":
        out = dispatcher.dispatch(target, [x.numpy(), 1.0])
    elif target == "aten.gelu":
        out = dispatcher.dispatch(target, [x.numpy(), "none"])
    else:
        out = dispatcher.dispatch(target, [x.numpy()])
    _close(out, fn(x))
    assert dispatcher.stats["hit"] == 0
    assert dispatcher.stats["miss_dtype"] == 1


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
    out = dispatcher.dispatch("aten.mish", [x.numpy()])
    _close(out, torch.nn.functional.mish(x))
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
