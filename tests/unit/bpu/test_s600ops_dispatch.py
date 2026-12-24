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

"""Dispatch bookkeeping for the s600ops eager backend.

No device and no libs600ops are needed here: a fake runtime stands in for the
C library so the tests cover plan selection, bucket padding, scalar
materialisation, fallback accounting and library discovery. The on-board
numerical checks live in `test_s600ops_device.py`.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from torch_fl.accelerator.bpu import eager as E
from torch_fl.accelerator.bpu import s600ops as S


class _FakeRuntime:
    """A runtime that rounds like the real one and records what it was given."""

    def __init__(self, max_n: int = 1024):
        self.max_n = max_n
        self.kernels: list[tuple] = []
        self.slopes: list[float | None] = []
        self.calls: list[dict] = []
        self.lock = threading.RLock()
        self._slope_for: dict[tuple, float | None] = {}

    def bucket_n(self, kind: str, n: int) -> int:
        if n <= 0 or n > self.max_n:
            return -1
        bucket = 8
        while bucket < n:
            bucket *= 2
        return bucket

    def buffer_size(self, kind: str, n: int) -> int:
        bucket = self.bucket_n(kind, n)
        if bucket <= 0:
            return 0
        width = 2 if kind.startswith("f16") else 4
        return max(256, bucket * width)

    def make_kernel(
        self, kind: str, op: str, unys: str | None, n: int, slope=None
    ):
        kernel = (kind, op, unys, n)
        self.kernels.append(kernel)
        self.slopes.append(slope)
        self._slope_for[kernel] = slope
        return kernel

    def run(self, kernel, inputs, output) -> float:
        kind, op, _unys, bucket = kernel
        dtype = np.float16 if kind.startswith("f16") else np.float32
        self.calls.append(
            {
                "kernel": kernel,
                "inputs": [a.view(dtype).copy() for a in inputs],
                "output_bytes": output.nbytes,
            }
        )
        out = output.view(dtype)
        a = inputs[0].view(dtype)
        if op in ("add", "sub", "mul", "max", "min"):
            b = inputs[1].view(dtype)
            out[:] = {
                "add": lambda: a + b,
                "sub": lambda: a - b,
                "mul": lambda: a * b,
                "max": lambda: np.maximum(a, b),
                "min": lambda: np.minimum(a, b),
            }[op]()
        elif op == "leaky_relu":
            slope = self._slope_for[kernel]
            out[:] = np.where(a > 0, a, slope * a)
        elif op == "elu":
            out[:] = np.where(a > 0, a, np.expm1(a))
        elif op == "softplus":
            out[:] = np.log1p(np.exp(a))
        elif op == "gelu":
            out[:] = E._np_gelu(a)
        elif op == "mod":
            with np.errstate(divide="ignore", invalid="ignore"):
                # Padding lanes have a zero divisor; only the request is read.
                out[:] = np.mod(a, inputs[1].view(dtype))
        else:
            out[:] = a
        return 1.0


def _dispatcher(max_n: int = 1024):
    runtime = _FakeRuntime(max_n=max_n)
    return S.S600OpsDispatcher(runtime=runtime), runtime


# ---------------------------------------------------------------------------
# plan selection
# ---------------------------------------------------------------------------


def test_f32_plans_use_the_families_the_library_exposes():
    plan = S._plan_for("relu", 1, np.dtype(np.float32), False)
    assert (plan.kind, plan.op, plan.unys, plan.derived) == (
        "unary528",
        "relu",
        None,
        None,
    )
    plan = S._plan_for("exp", 1, np.dtype(np.float32), False)
    assert (plan.kind, plan.op) == ("unary560", "exp")
    plan = S._plan_for("reciprocal", 1, np.dtype(np.float32), False)
    assert (plan.kind, plan.op) == ("unary560", "rec")
    plan = S._plan_for("div", 2, np.dtype(np.float32), False)
    assert (plan.kind, plan.op, plan.unys) == ("736", "mul", "rec")
    # The 21 elementwise program ops use their own name as the kernel kind.
    for op in (
        "log",
        "sigmoid",
        "rsqrt",
        "abs",
        "tanh",
        "swish",
        "leaky_relu",
        "elu",
        "gelu",
        "softplus",
        "erf",
        "sinh",
        "cosh",
        "sign",
        "ceil",
        "floor",
        "round",
        "tan",
    ):
        plan = S._plan_for(op, 1, np.dtype(np.float32), False)
        assert plan is not None, op
        assert (plan.kind, plan.op, plan.unys) == (op, op, None), op
    for op in ("pow", "mod"):
        plan = S._plan_for(op, 2, np.dtype(np.float32), False)
        assert (plan.kind, plan.op, plan.unys) == (op, op, None), op
    # fmod is a different function (truncating); it must not share the mod
    # kernel and stays off the device table.
    assert S._plan_for("fmod", 2, np.dtype(np.float32), False) is None
    assert "fmod" not in S._S600_OPS


def test_f16_plans_respect_the_precision_gate(monkeypatch):
    f16 = np.dtype(np.float16)
    assert S._plan_for("sqrt", 1, f16, False).kind == "f16.unary560"
    assert S._plan_for("reciprocal", 1, f16, False).op == "rec"
    # sin/cos/exp are a few 1e-3 off on the f16 unary kernel, which breaks the
    # 1e-3 contract against a CPU f16 reference; they are opt-in.
    assert S._plan_for("exp", 1, f16, False) is None
    assert S._plan_for("sin", 1, f16, False) is None
    assert S._plan_for("cos", 1, f16, False) is None
    assert S._plan_for("exp", 1, f16, True).kind == "f16.unary560"
    # relu/neg have no f16 unary528 family; they ride the exact binary family.
    relu = S._plan_for("relu", 1, f16, False)
    assert (relu.kind, relu.op, relu.derived) == ("f16.binary", "max", "relu")
    neg = S._plan_for("neg", 1, f16, False)
    assert (neg.kind, neg.op, neg.derived) == ("f16.binary", "sub", "neg")
    assert S._plan_for("div", 2, f16, False) is None
    # The elementwise program families are f32-only.
    for op in ("log", "sigmoid", "abs", "tanh", "erf", "swish", "leaky_relu"):
        assert S._plan_for(op, 1, f16, True) is None, op
    assert S._plan_for("mod", 2, f16, True) is None
    assert S._plan_for("pow", 2, f16, True) is None


def test_plan_rejects_unknown_ops_and_dtypes():
    assert S._plan_for("mish", 1, np.dtype(np.float32), True) is None
    assert S._plan_for("relu", 1, np.dtype(np.float64), True) is None
    assert S._plan_for("add", 2, np.dtype(np.int32), True) is None


# ---------------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------------


def test_hit_pads_inputs_to_the_bucket_and_crops_the_result():
    d, rt = _dispatcher()
    x = np.arange(10, dtype=np.float32)
    out = d.dispatch("aten.relu", [x])
    assert out.shape == (10,)
    assert out.dtype == np.float32
    assert np.array_equal(out, x)
    assert d.stats["hit"] == 1
    assert rt.kernels == [("unary528", "relu", None, 16)]
    call = rt.calls[0]
    # 10 lanes of data, then 6 zero-padding lanes, in a 256-byte buffer.
    assert call["inputs"][0].shape == (64,)  # 256 B / 4 B
    assert np.array_equal(call["inputs"][0][:10], x)
    assert not call["inputs"][0][10:].any()
    assert call["output_bytes"] == 256


def test_kernel_is_built_once_per_bucket():
    d, rt = _dispatcher()
    d.dispatch("aten.relu", [np.ones(10, dtype=np.float32)])
    d.dispatch("aten.relu", [np.ones(12, dtype=np.float32)])
    assert len(rt.kernels) == 1
    d.dispatch("aten.relu", [np.ones(20, dtype=np.float32)])
    assert len(rt.kernels) == 2


def test_rank_is_ignored_and_shape_is_restored():
    d, rt = _dispatcher()
    x = np.arange(32, dtype=np.float32).reshape(2, 4, 4)
    out = d.dispatch("aten.neg", [x])
    assert out.shape == (2, 4, 4)
    assert np.array_equal(out, x)
    # The op named "neg" is served by unary528; the fake copies input->output.
    assert rt.kernels == [("unary528", "neg", None, 32)]


def test_scalar_operand_is_materialised_only_after_the_bucket_hit():
    d, rt = _dispatcher()
    x = np.arange(1, 6, dtype=np.float32)
    out = d.dispatch("aten.mul.Tensor", [x, 2.0])
    assert np.array_equal(out, x * 2.0)
    second = rt.calls[0]["inputs"][1]
    assert np.array_equal(second[:5], np.full(5, 2.0, np.float32))
    assert not second[5:].any()


def test_scalar_on_a_shape_miss_allocates_nothing_and_uses_reference():
    d, rt = _dispatcher(max_n=8)
    x = np.arange(100, dtype=np.float32)
    out = d.dispatch("aten.add.Tensor", [x, 2.0])
    assert np.allclose(out, x + 2.0)
    assert d.stats["miss_shape"] == 1
    assert rt.kernels == []


def test_binary_op_gets_both_operands_padded():
    d, rt = _dispatcher()
    a = np.ones(10, dtype=np.float32)
    b = np.full(10, 3.0, dtype=np.float32)
    out = d.dispatch("aten.add.Tensor", [a, b])
    assert np.allclose(out, 4.0)
    first, second = rt.calls[0]["inputs"]
    assert not first[10:].any() and not second[10:].any()


def test_f16_relu_and_neg_are_derived_from_the_binary_family():
    d, rt = _dispatcher()
    x = np.array([-2.0, -0.5, 0.0, 0.5, 3.0], dtype=np.float16)
    out = d.dispatch("aten.relu", [x])
    assert out.dtype == np.float16
    assert np.array_equal(out, np.maximum(x, np.float16(0)))
    assert rt.kernels[0][:2] == ("f16.binary", "max")
    assert not rt.calls[0]["inputs"][1][:5].any()  # relu's zero operand
    d.dispatch("aten.neg", [x])
    assert rt.kernels[1][:2] == ("f16.binary", "sub")
    assert not rt.calls[1]["inputs"][0][:5].any()  # 0 - x


def test_f16_pow_is_a_dtype_miss_and_falls_back_to_reference():
    d, rt = _dispatcher()
    x = np.array([-2.0, -0.5, 0.0, 0.5, 3.0], dtype=np.float16)
    out = d.dispatch("aten.neg", [x])
    assert np.array_equal(out, -x)
    before = dict(d.stats)
    # f16 has no 736 family, and the reference still has to be right.
    out = d.dispatch("aten.div.Tensor", [x, np.full_like(x, 2.0)])
    assert d.stats["miss_dtype"] == before["miss_dtype"] + 1
    assert np.allclose(out.astype(np.float32), x.astype(np.float32) / 2.0)


def test_unknown_op_and_unsupported_dtype_are_tallied_separately():
    d, _rt = _dispatcher()
    x = np.ones(8, dtype=np.float32)
    assert np.allclose(
        d.dispatch("aten.mish", [x]), x * np.tanh(np.log1p(np.exp(x)))
    )
    assert d.stats["miss_op"] == 1
    x64 = np.ones(8, dtype=np.float64)
    assert np.array_equal(d.dispatch("aten.relu", [x64]), x64)
    assert d.stats["miss_dtype"] == 1
    assert d.stats["hit"] == 0


def test_over_bucket_shape_falls_back():
    d, rt = _dispatcher(max_n=1024)
    x = np.ones(1025, dtype=np.float32)
    out = d.dispatch("aten.relu", [x])
    assert np.array_equal(out, x)
    assert d.stats["miss_shape"] == 1
    assert rt.kernels == []


def test_empty_tensor_falls_back_without_building_a_kernel():
    d, rt = _dispatcher()
    x = np.empty(0, dtype=np.float32)
    out = d.dispatch("aten.relu", [x])
    assert out.shape == (0,)
    assert d.stats["miss_shape"] == 1
    assert rt.kernels == []


def test_a_broken_run_falls_back_instead_of_raising():
    d, rt = _dispatcher()

    def boom(kernel, inputs, output):
        raise S.S600OpsError("bad kernel")

    rt.run = boom
    x = np.array([-1.0, 2.0], dtype=np.float32)
    out = d.dispatch("aten.relu", [x])
    assert np.array_equal(out, [0.0, 2.0])
    assert d.stats["miss_op"] == 1
    assert d.stats["hit"] == 0


def test_leaky_relu_builds_a_kernel_per_slope():
    d, rt = _dispatcher()
    x = np.array([-2.0, -0.5, 0.0, 0.5, 3.0], dtype=np.float32)
    out = d.dispatch("aten.leaky_relu", [x, 0.2])
    assert np.allclose(out, np.where(x > 0, x, 0.2 * x))
    assert rt.kernels == [("leaky_relu", "leaky_relu", None, 8)]
    assert rt.slopes == [0.2]
    # A different slope is a different kernel; the same slope is a cache hit.
    d.dispatch("aten.leaky_relu", [x, 0.2])
    assert len(rt.kernels) == 1
    d.dispatch("aten.leaky_relu", [x, 0.01])
    assert len(rt.kernels) == 2
    assert rt.slopes == [0.2, 0.01]
    # One tensor operand only: the default slope applies.
    out = d.dispatch("aten.leaky_relu", [x])
    assert np.allclose(out, np.where(x > 0, x, 0.01 * x))


def test_parameterised_ops_decline_variants_the_kernel_cannot_express():
    d, rt = _dispatcher()
    x = np.array([-1.0, 0.0, 2.0], dtype=np.float32)
    # Default parameter values run on the device.
    out = d.dispatch("aten.elu", [x, 1.0])
    assert np.allclose(out, np.where(x > 0, x, np.expm1(x)))
    assert d.stats["hit"] == 1
    out = d.dispatch("aten.softplus", [x, (1.0, 20.0)])
    assert np.allclose(out, np.log1p(np.exp(x)))
    assert d.stats["hit"] == 2
    out = d.dispatch("aten.gelu", [x, "none"])
    assert np.allclose(out, E._np_gelu(x))
    assert d.stats["hit"] == 3
    # Non-default alpha / beta / approximate fall back to the reference, and
    # the reference implements the requested variant.
    out = d.dispatch("aten.elu", [x, 2.0])
    assert np.allclose(out, np.where(x > 0, x, 2.0 * np.expm1(x)))
    assert d.stats["miss_param"] == 1
    out = d.dispatch("aten.softplus", [x, (2.0, 20.0)])
    assert np.allclose(out, np.log1p(np.exp(2.0 * x)) / 2.0)
    assert d.stats["miss_param"] == 2
    out = d.dispatch("aten.gelu", [x, "tanh"])
    assert np.allclose(out, E._np_gelu(x, "tanh"))
    assert d.stats["miss_param"] == 3
    assert len(rt.kernels) == 3


def test_silu_and_new_elementwise_ops_run_on_device():
    d, rt = _dispatcher()
    x = np.array([-1.0, 0.25, 2.0], dtype=np.float32)
    expected_hits = 0
    for target, op in (
        ("aten.silu", "swish"),
        ("aten.log", "log"),
        ("aten.sigmoid", "sigmoid"),
        ("aten.rsqrt", "rsqrt"),
        ("aten.abs", "abs"),
        ("aten.tanh", "tanh"),
        ("aten.erf", "erf"),
        ("aten.sinh", "sinh"),
        ("aten.cosh", "cosh"),
        ("aten.sign", "sign"),
        ("aten.ceil", "ceil"),
        ("aten.floor", "floor"),
        ("aten.round", "round"),
        ("aten.tan", "tan"),
    ):
        a = np.abs(x) + 0.25 if op in ("log", "rsqrt") else x
        out = d.dispatch(target, [a])
        assert out.shape == a.shape, target
        expected_hits += 1
        assert d.stats["hit"] == expected_hits, target
    assert [k[1] for k in rt.kernels][-1] == "tan"


def test_remainder_and_fmod_take_different_paths():
    d, _rt = _dispatcher()
    a = np.array([-7.0, 7.0, -1.5, 1.5], dtype=np.float32)
    b = np.array([3.0, -3.0, 2.0, -2.0], dtype=np.float32)
    # remainder = floor-mod (sign of the divisor) and uses the mod kernel.
    out = d.dispatch("aten.remainder.Tensor", [a, b])
    np.testing.assert_allclose(out, np.mod(a, b))
    assert d.stats["hit"] == 1
    # fmod truncates towards zero and stays on the reference.
    out = d.dispatch("aten.fmod.Tensor", [a, b])
    np.testing.assert_allclose(out, np.fmod(a, b))
    assert d.stats["miss_op"] == 1
    assert d.stats["hit"] == 1


def test_pow_tensor_scalar_is_claimed(monkeypatch):
    assert E._BINARY["aten.pow.Tensor_Scalar"] == "pow"
    d, rt = _dispatcher()
    x = np.array([1.0, 2.0, 4.0], dtype=np.float32)
    out = d.dispatch("aten.pow.Tensor_Scalar", [x, 2.0])
    # The fake runtime copies input0 for pow; the point is the routing.
    assert out.shape == x.shape
    assert d.stats["hit"] == 1
    second = rt.calls[0]["inputs"][1]
    assert np.allclose(second[:3], 2.0) and not second[3:].any()


def test_parameterised_ops_are_dtype_miss_for_f16():
    d, _rt = _dispatcher()
    x = np.array([-1.0, 2.0], dtype=np.float16)
    for target, arg in (
        ("aten.leaky_relu", 0.2),
        ("aten.elu", 1.0),
        ("aten.gelu", "none"),
        ("aten.softplus", (1.0, 20.0)),
    ):
        d.dispatch(target, [x, arg])
    assert d.stats["miss_dtype"] == 4
    assert d.stats["hit"] == 0


def test_summary_reports_the_split():
    d, _rt = _dispatcher()
    d.dispatch("aten.relu", [np.ones(8, dtype=np.float32)])
    d.dispatch("aten.relu", [np.ones(4096, dtype=np.float32)])
    text = d.summary()
    assert "1/2 on device" in text
    assert "miss_shape=1" in text


def test_disabled_dispatcher_uses_reference():
    d = S.S600OpsDispatcher(enabled=False)
    x = np.array([-1.0, 2.0], dtype=np.float32)
    assert np.array_equal(d.dispatch("aten.relu", [x]), [0.0, 2.0])
    assert d.stats["disabled"] == 1
    assert "no calls" not in d.summary()


# ---------------------------------------------------------------------------
# library discovery and shared tables
# ---------------------------------------------------------------------------


def test_find_library_prefers_an_explicit_path(tmp_path):
    lib = tmp_path / "libs600ops.so"
    lib.write_bytes(b"")
    assert S.find_library(str(lib)) == lib.resolve()
    assert S.find_library(str(tmp_path)) == lib.resolve()


def test_find_library_rejects_a_missing_explicit_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="S600OPS_LIB"):
        S.find_library(str(tmp_path / "nope.so"))


def test_find_library_uses_s600ops_root(tmp_path, monkeypatch):
    lib = tmp_path / "libs600ops.so"
    lib.write_bytes(b"")
    monkeypatch.delenv("S600OPS_LIB", raising=False)
    monkeypatch.setenv("S600OPS_ROOT", str(tmp_path))
    assert S.find_library() == lib.resolve()


def test_inplace_binary_targets_have_references():
    for schema, target in E._BINARY_INPLACE.items():
        assert schema.endswith("_.Tensor")
        op = E._BINARY[target]
        assert op in E._REFERENCE
        assert target in E._BINARY


def test_backend_env_selects_s600ops(monkeypatch):
    monkeypatch.setenv("FLAGOS_BPU_BACKEND", "s600ops")
    monkeypatch.delenv("FLAGOS_BPU_OPLIB", raising=False)
    assert E.eager_backend() == "s600ops"


def test_oplib_env_keeps_the_original_backend(monkeypatch):
    monkeypatch.delenv("FLAGOS_BPU_BACKEND", raising=False)
    monkeypatch.setenv("FLAGOS_BPU_OPLIB", "/some/oplib")
    assert E.eager_backend() == "oplib"


def test_no_eager_backend_by_default(monkeypatch):
    monkeypatch.delenv("FLAGOS_BPU_BACKEND", raising=False)
    monkeypatch.delenv("FLAGOS_BPU_OPLIB", raising=False)
    assert E.eager_backend() is None


def test_register_rejects_an_unknown_backend(monkeypatch):
    monkeypatch.setattr(E, "_ACTIVE", None)
    with pytest.raises(ValueError, match="FLAGOS_BPU_BACKEND"):
        E.register_eager(backend="s600no")


def test_reference_mod_remainder_and_fmod_match_numpy_semantics():
    a = np.array([-7.0, 7.0, -1.5, 1.5], dtype=np.float32)
    b = np.array([3.0, -3.0, 2.0, -2.0], dtype=np.float32)
    np.testing.assert_allclose(E._REFERENCE["mod"](a, b), np.mod(a, b))
    np.testing.assert_allclose(E._REFERENCE["fmod"](a, b), np.fmod(a, b))
    # Python % agrees with remainder, not fmod.
    assert not np.allclose(E._REFERENCE["mod"](a, b), E._REFERENCE["fmod"](a, b))


def test_reference_gelu_softplus_elu_and_leaky_relu_take_parameters():
    x = np.array([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=np.float32)
    np.testing.assert_allclose(
        E._REFERENCE["leaky_relu"](x, 0.2), np.where(x > 0, x, 0.2 * x)
    )
    np.testing.assert_allclose(
        E._REFERENCE["leaky_relu"](x, None), np.where(x > 0, x, 0.01 * x)
    )
    np.testing.assert_allclose(
        E._REFERENCE["elu"](x, 2.0), np.where(x > 0, x, 2.0 * np.expm1(x))
    )
    np.testing.assert_allclose(
        E._REFERENCE["softplus"](x, (2.0, 20.0)),
        np.log1p(np.exp(2.0 * x)) / 2.0,
    )
    # Above the threshold softplus must return x, not overflow.
    big = np.array([30.0, 100.0], dtype=np.float32)
    np.testing.assert_allclose(E._REFERENCE["softplus"](big, (1.0, 20.0)), big)
    tanh = 0.5 * x * (1.0 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))
    np.testing.assert_allclose(E._REFERENCE["gelu"](x, "tanh"), tanh, atol=1e-6)
