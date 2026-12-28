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

"""Native S600 eager kernels on the flagos device.

These tests run real torch programs on ``device="flagos"`` and compare against
the same CPU operation. There is no Python dispatcher and no numpy reference in
the backend: every covered op is a C++ kernel registered on PrivateUse1 that
calls libs600ops through s600_run_ext, and an unsupported dtype/shape/parameter
raises instead of falling back.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

torch_fl = pytest.importorskip("torch_fl")

DEV = "flagos"
RTOL = 1e-3
ATOL = 1e-3


def _dev(x: torch.Tensor) -> torch.Tensor:
    return x.to(DEV)


def _close(
    got: torch.Tensor, want: torch.Tensor, rtol: float = RTOL, atol: float = ATOL
) -> None:
    assert got.device.type in ("privateuseone", "flagos"), got.device
    torch.testing.assert_close(got.cpu(), want, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# generic elementwise coverage
# ---------------------------------------------------------------------------

_F32_UNARY = {
    "relu": (torch.relu, lambda x: x),
    "neg": (torch.neg, lambda x: x),
    "exp": (torch.exp, lambda x: x.clamp(-3, 3)),
    "sin": (torch.sin, lambda x: x),
    "cos": (torch.cos, lambda x: x),
    "sqrt": (torch.sqrt, lambda x: x.abs() + 0.01),
    "reciprocal": (torch.reciprocal, lambda x: x.abs() + 0.1),
    "log": (torch.log, lambda x: x.abs() + 0.05),
    "sigmoid": (torch.sigmoid, lambda x: x),
    "rsqrt": (torch.rsqrt, lambda x: x.abs() + 0.05),
    "abs": (torch.abs, lambda x: x),
    "tanh": (torch.tanh, lambda x: x),
    "silu": (F.silu, lambda x: x),
    "erf": (torch.erf, lambda x: x),
    "sinh": (torch.sinh, lambda x: x.clamp(-3, 3)),
    "cosh": (torch.cosh, lambda x: x.clamp(-3, 3)),
    "sign": (torch.sign, lambda x: x),
    "ceil": (torch.ceil, lambda x: x),
    "floor": (torch.floor, lambda x: x),
    "round": (torch.round, lambda x: x),
    "tan": (torch.tan, lambda x: x.clamp(-1.2, 1.2)),
}


@pytest.mark.parametrize("name", sorted(_F32_UNARY))
@pytest.mark.parametrize("shape", [(1,), (7,), (100,), (257,), (4, 8, 8), (1024,)])
def test_f32_unary_matches_cpu(name, shape):
    fn, make = _F32_UNARY[name]
    x = make(torch.randn(shape, dtype=torch.float32))
    out = fn(_dev(x))
    _close(out, fn(x))


_F32_BINARY = {
    "add": (torch.add, lambda a, b: (a, b)),
    "sub": (torch.sub, lambda a, b: (a, b)),
    "mul": (torch.mul, lambda a, b: (a, b)),
    "maximum": (torch.maximum, lambda a, b: (a, b)),
    "minimum": (torch.minimum, lambda a, b: (a, b)),
    "div": (torch.div, lambda a, b: (a, b + torch.sign(b) * 1.5)),
    "pow": (torch.pow, lambda a, b: (a.abs() + 0.1, b * 1.5)),
    "remainder": (torch.remainder, lambda a, b: (a, b + torch.sign(b) * 1.5)),
}


@pytest.mark.parametrize("name", sorted(_F32_BINARY))
@pytest.mark.parametrize("shape", [(1,), (7,), (100,), (257,), (4, 8, 8), (1024,)])
def test_f32_binary_matches_cpu(name, shape):
    fn, make = _F32_BINARY[name]
    a = torch.randn(shape, dtype=torch.float32)
    b = torch.randn(shape, dtype=torch.float32)
    a, b = make(a, b)
    out = fn(_dev(a), _dev(b))
    _close(out, fn(a, b))


def test_broadcast_matches_torch_and_keeps_the_broadcast_shape():
    torch.manual_seed(0)
    cases = [
        ((1, 16, 1), (64,), torch.mul),
        ((1, 16, 1), (64,), torch.add),
        ((1, 4, 32), (1, 4, 1), torch.mul),
        ((1, 2, 2, 8), (1, 1, 2, 8), torch.mul),
        ((1, 4, 4, 4), (4, 4), torch.add),
        ((1, 8), (8,), torch.add),
        ((), (3, 5), torch.add),
        ((3, 1), (1, 5), torch.sub),
    ]
    for sa, sb, fn in cases:
        a = torch.randn(sa, dtype=torch.float32)
        b = torch.randn(sb, dtype=torch.float32)
        out = fn(_dev(a), _dev(b))
        assert tuple(out.shape) == tuple(torch.broadcast_shapes(sa, sb))
        _close(out, fn(a, b))
        # 0-dim tensor result keeps its 0-dim shape
    a = torch.randn(8, dtype=torch.float32)
    out = a.to(DEV) * torch.tensor(2.0, dtype=torch.float32).to(DEV)
    _close(out, a * 2.0)


def test_scalar_operands_and_alpha_match_torch():
    x = torch.randn(64, dtype=torch.float32)
    dx = _dev(x)
    _close(dx * 2.0, x * 2.0)
    _close(dx + 1.5, x + 1.5)
    _close(dx - 0.25, x - 0.25)
    _close(dx / 2.0, x / 2.0)
    _close(2.0 - dx, 2.0 - x)
    _close(torch.add(dx, dx, alpha=0.5), torch.add(x, x, alpha=0.5))
    _close(torch.sub(dx, dx, alpha=-2.0), torch.sub(x, x, alpha=-2.0))
    # Python-scalar tensor on the other side of a broadcast
    _close(2.0 * dx, 2.0 * x)


def test_broadcast_with_small_bucket_reference_point():
    # (1,16,1) * (64,) is 1024 elements: exact f32 bucket, zero-copy path.
    a = torch.randn(1, 16, 1, dtype=torch.float32)
    b = torch.randn(64, dtype=torch.float32)
    out = _dev(a) * _dev(b)
    assert tuple(out.shape) == (1, 16, 64)
    _close(out, a * b)


def test_non_contiguous_operands_keep_their_shape():
    x = torch.randn(8, 16, dtype=torch.float32)
    dt = _dev(x).t()  # transpose view on the device, shape (16, 8)
    assert not dt.is_contiguous()
    out = torch.relu(dt)
    assert tuple(out.shape) == (16, 8)
    _close(out, torch.relu(x.t()))
    out = dt * dt
    assert tuple(out.shape) == (16, 8)
    _close(out, x.t() * x.t())
    # transposed activation multiplied by a broadcast row vector
    q = torch.randn(2, 8, 4, dtype=torch.float32)
    cos = torch.randn(2, 1, 8, dtype=torch.float32)
    dq = _dev(q).transpose(1, 2)
    dcos = _dev(cos)
    assert not dq.is_contiguous()
    out = dq * dcos
    assert tuple(out.shape) == (2, 4, 8)
    _close(out, q.transpose(1, 2) * cos)


def test_pow_small_integer_exponents_handle_negative_bases():
    x = torch.tensor([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0], dtype=torch.float32)
    dx = _dev(x)
    _close(dx.pow(2), x.pow(2))
    _close(dx**3, x**3)
    _close(dx**1, x**1)
    _close(dx**0, x**0)
    pos = x.abs() + 0.5
    dpos = _dev(pos)
    _close(dpos.pow(-1), pos.pow(-1))
    _close(dpos.pow(-2), pos.pow(-2))
    _close(dpos.pow(-3), pos.pow(-3))
    _close(dpos.pow(1.5), pos.pow(1.5))
    # Qwen3 RMSNorm shape
    r = torch.randn(1024, dtype=torch.float32)
    _close(_dev(r).pow(2), r.pow(2))


def test_parameterised_ops_defaults_and_errors():
    x = torch.randn(257, dtype=torch.float32)
    dx = _dev(x)
    for slope in (0.01, 0.2, 0.5, 0.0):
        _close(F.leaky_relu(dx, slope), F.leaky_relu(x, slope))
    _close(F.elu(dx), F.elu(x))
    _close(F.gelu(dx), F.gelu(x))
    _close(F.softplus(dx), F.softplus(x))
    with pytest.raises(RuntimeError, match="elu only implements alpha=1"):
        F.elu(dx, alpha=2.0)
    with pytest.raises(RuntimeError, match="gelu only implements approximate='none'"):
        F.gelu(dx, approximate="tanh")
    with pytest.raises(RuntimeError, match="softplus only implements beta=1"):
        F.softplus(dx, beta=2.0)
    with pytest.raises(RuntimeError, match="softplus only implements threshold=20"):
        F.softplus(dx, threshold=10.0)


def test_remainder_is_floor_mod_and_fmod_stays_unregistered():
    a = torch.tensor([-7.0, 7.0, -1.5, 1.5, -0.3], dtype=torch.float32)
    b = torch.tensor([3.0, -3.0, 2.0, -2.0, 1.7], dtype=torch.float32)
    _close(torch.remainder(_dev(a), _dev(b)), torch.remainder(a, b))
    # fmod is not registered on PrivateUse1; it still yields torch's result via
    # the boxed fallback, and it is deliberately absent from the drobotics conf.
    _close(torch.fmod(_dev(a), _dev(b)), torch.fmod(a, b))


# ---------------------------------------------------------------------------
# f16 subset
# ---------------------------------------------------------------------------

_F16_UNARY = [
    ("sqrt", torch.sqrt, lambda x: x.abs() + 0.01),
    ("reciprocal", torch.reciprocal, lambda x: x.abs() + 0.1),
    ("relu", torch.relu, lambda x: x),
    ("neg", torch.neg, lambda x: x),
    ("exp", torch.exp, lambda x: x.clamp(-3, 3)),
    ("sin", torch.sin, lambda x: x),
    ("cos", torch.cos, lambda x: x),
]


@pytest.mark.parametrize("name,fn,make", _F16_UNARY)
@pytest.mark.parametrize("shape", [(16,), (100,), (1024,)])
def test_f16_unary(name, fn, make, shape):
    x = make(torch.randn(shape, dtype=torch.float16))
    out = fn(_dev(x))
    assert out.dtype == torch.float16
    if name in ("exp", "sin", "cos"):
        # The f16 unary 560 hardware kernel is a few e-3 off; the f16 sin/cos/
        # exp accuracy caveat is documented in s600ops.md.
        _close(out, fn(x), rtol=1e-2, atol=5e-3)
    else:
        _close(out, fn(x))


_F16_BINARY = [
    ("add", torch.add),
    ("sub", torch.sub),
    ("mul", torch.mul),
    ("maximum", torch.maximum),
    ("minimum", torch.minimum),
]


@pytest.mark.parametrize("name,fn", _F16_BINARY)
@pytest.mark.parametrize("shape", [(16,), (100,), (1024,), (2048,)])
def test_f16_binary(name, fn, shape):
    a = torch.randn(shape, dtype=torch.float16)
    b = torch.randn(shape, dtype=torch.float16)
    out = fn(_dev(a), _dev(b))
    assert out.dtype == torch.float16
    assert torch.equal(out.cpu(), fn(a, b))


def test_f16_broadcast_and_pow_square():
    a = torch.randn(1, 16, 1, dtype=torch.float16)
    b = torch.randn(64, dtype=torch.float16)
    out = _dev(a) * _dev(b)
    assert tuple(out.shape) == (1, 16, 64)
    _close(out, a * b)
    x = torch.tensor([-3.0, -1.0, 0.0, 2.0], dtype=torch.float16)
    _close(_dev(x).pow(2), x.pow(2))


def test_f16_unsupported_ops_raise_instead_of_falling_back():
    x = torch.randn(64, dtype=torch.float16)
    dx = _dev(x)
    for fn in (torch.log, torch.abs, torch.tanh, F.gelu, F.elu):
        with pytest.raises(RuntimeError, match="does not support dtype"):
            fn(dx)
    with pytest.raises(RuntimeError, match="does not support dtype"):
        dx / _dev(x.abs() + 1.0)
    with pytest.raises(RuntimeError, match="does not support dtype"):
        F.leaky_relu(dx, 0.2)


# ---------------------------------------------------------------------------
# error contract and allocator smoke tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(49153,), (98304,), (1, 16, 151936)])
def test_half_scalar_add_tiles_cover_the_last_element(shape):
    # Exactly representable samples change at tile boundaries; a repeated
    # input or a dropped final tile cannot accidentally match the reference.
    host = torch.arange(torch.Size(shape).numel()).remainder(101).half().view(shape)
    data = _dev(host)
    _close(data + 1, host + 1, rtol=0, atol=0)
    _close(torch.ops.aten.add.Scalar(data, 2, 3), host + 6, rtol=0, atol=0)
    _close(data, host, rtol=0, atol=0)


@pytest.mark.parametrize("length", [49152, 98306])
def test_half_scalar_add_offset_view(length):
    host = torch.arange(length + 2).remainder(101).half()
    data = _dev(host)
    view = data[1:-1]
    assert view.is_contiguous() and view.storage_offset() == 1
    _close(view + 1, host[1:-1] + 1, rtol=0, atol=0)
    _close(torch.ops.aten.add.Scalar(view, 2), host[1:-1] + 2, rtol=0, atol=0)
    _close(data, host, rtol=0, atol=0)


def test_add_out_promotes_half_mask_and_preserves_alias():
    scores = torch.arange(32, dtype=torch.float32).view(2, 4, 4)
    mask = torch.tensor([0.0, -torch.inf, 0.5, 1.0], dtype=torch.float16)
    out = _dev(scores)
    ptr = out.data_ptr()
    assert torch.add(out, _dev(mask), out=out) is out
    assert out.data_ptr() == ptr
    _close(out, scores + mask, rtol=0, atol=0)
    half_out = _dev(torch.empty_like(scores, dtype=torch.float16))
    torch.add(_dev(scores), _dev(mask), out=half_out)
    _close(half_out, (scores + mask).half(), rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="cannot cast"):
        torch.add(out, out, out=_dev(torch.zeros_like(scores, dtype=torch.float64)))
    with pytest.raises(RuntimeError, match="cannot cast"):
        torch.add(out, out, out=_dev(torch.zeros_like(scores, dtype=torch.int32)))
    with pytest.raises(RuntimeError, match="single memory location"):
        torch.add(out, out, out=out[:1].expand_as(out))


@pytest.mark.parametrize("dtype", [torch.float16, torch.int64, torch.bool])
def test_prefill_mapped_cast_and_strided_copy(dtype):
    host = torch.arange(-35, 35).view(7, 10).to(dtype)
    src = _dev(host)
    converted = src.t().float()
    assert converted.stride() == host.t().stride()
    _close(converted, host.t().float(), rtol=0, atol=0)
    _close(converted.half(), host.t().half(), rtol=0, atol=0)
    _close(src[:, 1::2].contiguous(), host[:, 1::2], rtol=0, atol=0)


def test_shape_past_the_largest_bucket_raises():
    # s600-ops 5a9fde5 added a 131072 bucket for some kernels; stay well past
    # any current table so the test keeps exercising the strict bucket error
    # as tables grow.
    x = torch.randn(1 << 20, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="exceeds the largest"):
        torch.relu(_dev(x))
    with pytest.raises(RuntimeError, match="exceeds the largest"):
        torch.add(_dev(x), _dev(x))


def test_unsupported_dtype_raises():
    x = torch.randn(16, dtype=torch.float64).to(DEV)
    with pytest.raises(RuntimeError, match="does not support dtype"):
        torch.relu(x)
    y = torch.tensor([1, 2, 3], dtype=torch.int64).to(DEV)
    with pytest.raises(RuntimeError, match="does not support dtype"):
        torch.relu(y)


def test_empty_tensor_returns_empty_without_a_kernel_call():
    x = torch.empty(0, dtype=torch.float32, device=DEV)
    out = torch.relu(x)
    assert tuple(out.shape) == (0,)
    assert out.dtype == torch.float32
    out = torch.add(x, x)
    assert tuple(out.shape) == (0,)


def test_device_allocator_and_copy_round_trip():
    x = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    dx = _dev(x)
    assert torch.equal(dx.cpu(), x)
    y = torch.randn(4, 8, dtype=torch.float32)
    dy = y.to(DEV)
    dy.copy_(dx)
    assert torch.equal(dy.cpu(), x)
    # Reading a device tensor through the old UCP-style path is gone; a plain
    # numpy conversion must go through the copy machinery and still work.
    assert (dx.cpu().numpy() == x.numpy()).all()


# ---------------------------------------------------------------------------
# small native ops (embedding / cat / mask / sampling) and TAE mm
# ---------------------------------------------------------------------------


def _libs600ops():
    import ctypes
    import os

    path = os.environ.get("S600OPS_LIB")
    if path and os.path.isdir(path):
        path = os.path.join(path, "libs600ops.so")
    if not path:
        root = os.environ.get("S600OPS_ROOT")
        path = os.path.join(root, "libs600ops.so") if root else "libs600ops.so"
    try:
        return ctypes.CDLL(path)
    except OSError:
        return None


def _lib_has(name: str) -> bool:
    lib = _libs600ops()
    return lib is not None and hasattr(lib, name)


def _f16_silu_supported() -> bool:
    lib = _libs600ops()
    if lib is None or not hasattr(lib, "s600_vpu_bucket_n"):
        return False
    try:
        return lib.s600_vpu_bucket_n(b"f16.unary560", 3072) > 0
    except Exception:
        return False


def test_factories_and_arange():
    assert torch.equal(torch.arange(0, 16, device=DEV).cpu(), torch.arange(0, 16))
    assert torch.equal(torch.arange(3, 10, 2, device=DEV).cpu(), torch.arange(3, 10, 2))
    assert torch.equal(
        torch.arange(0, 3, 0.5, device=DEV).cpu(),
        torch.arange(0, 3, 0.5),
    )
    for dtype in (torch.float32, torch.int64):
        assert torch.equal(
            torch.ones((2, 3), dtype=dtype, device=DEV).cpu(),
            torch.ones((2, 3), dtype=dtype),
        )
        assert torch.equal(
            torch.zeros((2, 3), dtype=dtype, device=DEV).cpu(),
            torch.zeros((2, 3), dtype=dtype),
        )
    assert torch.equal(torch.full((2, 3), 7, device=DEV).cpu(), torch.full((2, 3), 7))
    s = torch.scalar_tensor(3, device=DEV)
    assert s.device.type in ("privateuseone", "flagos")
    assert s.cpu().item() == 3
    x = torch.arange(8, dtype=torch.int64, device=DEV)
    y = torch.ops.aten.lift_fresh(x)
    assert torch.equal(y.cpu(), x.cpu())
    x.fill_(5)
    assert torch.equal(x.cpu(), torch.full((8,), 5, dtype=torch.int64))
    x.zero_()
    assert torch.equal(x.cpu(), torch.zeros(8, dtype=torch.int64))


def test_embedding_and_index_select():
    w = torch.randn(64, 16, dtype=torch.float16)
    idx = torch.tensor([[1, 3, 5], [0, 7, 63]], dtype=torch.int64)
    i32 = idx.to(torch.int32)
    for weight, ind in ((w, idx), (w.float(), idx), (w, i32)):
        out = F.embedding(ind.to(DEV), weight.to(DEV))
        assert out.dtype == weight.dtype
        _close(out, F.embedding(ind, weight), rtol=1e-3, atol=1e-3)
        vec = torch.tensor([2, 4, 6], dtype=torch.int64)
        out2 = torch.index_select(weight.to(DEV), 0, vec.to(DEV))
        _close(out2, torch.index_select(weight, 0, vec), rtol=1e-3, atol=1e-3)
    with pytest.raises(RuntimeError, match="out of range"):
        F.embedding(torch.tensor([0, 64], device=DEV), w.to(DEV))


def test_cat_and_empty_cat():
    a = torch.randn(1, 8, 16, 128, dtype=torch.float16)
    b = torch.randn(1, 8, 1, 128, dtype=torch.float16)
    for dim in (2, -2):
        _close(
            torch.cat([a.to(DEV), b.to(DEV)], dim=dim),
            torch.cat([a, b], dim=dim),
            rtol=1e-3,
            atol=1e-3,
        )
    e0 = torch.empty(0, dtype=torch.float16, device=DEV)
    _close(torch.cat([e0, b.to(DEV)], dim=2), b, rtol=1e-3, atol=1e-3)
    x = torch.randn(3, 4, dtype=torch.float32)
    _close(
        torch.cat([x.to(DEV), x.to(DEV)], dim=0),
        torch.cat([x, x], dim=0),
        rtol=1e-6,
        atol=1e-6,
    )
    _close(
        torch.cat([x.to(DEV).t(), x.to(DEV).t()], dim=1),
        torch.cat([x.t(), x.t()], dim=1),
        rtol=1e-6,
        atol=1e-6,
    )


def test_mask_select_ops():
    cond = torch.randn(16, 16) > 0
    _close(torch.tril(cond.to(DEV)), torch.tril(cond), rtol=0, atol=0)
    v = torch.randn(16, 16)
    _close(
        torch.where(cond.to(DEV), v.to(DEV), torch.zeros((), device=DEV)),
        torch.where(cond, v, torch.zeros(())),
        rtol=1e-6,
        atol=1e-6,
    )
    m = torch.tril(torch.ones(16, 16, dtype=torch.bool))
    _close(
        torch.masked_fill(v.to(DEV), m.to(DEV), -1.0),
        torch.masked_fill(v, m, -1.0),
        rtol=1e-6,
        atol=1e-6,
    )
    inf = torch.tensor([-float("inf"), 0.0, float("inf")], dtype=torch.float32)
    assert torch.equal(torch.isneginf(inf.to(DEV)).cpu(), torch.isneginf(inf))


@pytest.mark.parametrize(
    "dtype", [torch.int64, torch.int32, torch.float16, torch.float32]
)
def test_comparisons(dtype):
    a = torch.randint(0, 6, (4, 5)).to(dtype)
    b = torch.randint(0, 6, (5,)).to(dtype)
    da, db = a.to(DEV), b.to(DEV)
    assert torch.equal(torch.le(da, db).cpu(), torch.le(a, b))
    assert torch.equal(torch.lt(da, db).cpu(), torch.lt(a, b))
    assert torch.equal(torch.eq(da, db).cpu(), torch.eq(a, b))
    assert torch.equal(torch.ne(da, db).cpu(), torch.ne(a, b))
    for op in (torch.le, torch.lt, torch.eq, torch.ne):
        assert torch.equal(op(da, 3).cpu(), op(a, 3))


def test_any_all_isin_bitwise_cumsum():
    b = torch.tensor([[True, False], [False, False]])
    for dim in (None, 0, 1, -1):
        if dim is None:
            assert torch.equal(torch.any(b.to(DEV)).cpu(), torch.any(b))
            assert torch.equal(torch.all(b.to(DEV)).cpu(), torch.all(b))
        else:
            assert torch.equal(
                torch.any(b.to(DEV), dim=dim).cpu(), torch.any(b, dim=dim)
            )
            assert torch.equal(
                torch.any(b.to(DEV), dim=dim, keepdim=True).cpu(),
                torch.any(b, dim=dim, keepdim=True),
            )
            assert torch.equal(
                torch.all(b.to(DEV), dim=dim).cpu(), torch.all(b, dim=dim)
            )
            assert torch.equal(
                torch.all(b.to(DEV), dim=dim, keepdim=True).cpu(),
                torch.all(b, dim=dim, keepdim=True),
            )
    x = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64)
    assert torch.equal(
        torch.isin(x.to(DEV), torch.tensor([2, 5, 9], device=DEV)).cpu(),
        torch.isin(x, torch.tensor([2, 5, 9])),
    )
    b1 = torch.tensor([True, False, True])
    b2 = torch.tensor([True, True, False])
    assert torch.equal(torch.bitwise_or(b1.to(DEV), b2.to(DEV)).cpu(), b1 | b2)
    assert torch.equal(torch.bitwise_and(b1.to(DEV), b2.to(DEV)).cpu(), b1 & b2)
    assert torch.equal(torch.bitwise_not(b1.to(DEV)).cpu(), ~b1)
    i1 = torch.tensor([1, 2, 4], dtype=torch.int64)
    i2 = torch.tensor([3, 1, 4], dtype=torch.int64)
    assert torch.equal(torch.bitwise_or(i1.to(DEV), i2.to(DEV)).cpu(), i1 | i2)
    assert torch.equal(torch.bitwise_and(i1.to(DEV), i2.to(DEV)).cpu(), i1 & i2)
    assert torch.equal(torch.bitwise_not(i1.to(DEV)).cpu(), ~i1)
    assert torch.equal(torch.cumsum(x.to(DEV), 1).cpu(), torch.cumsum(x, 1))
    assert torch.equal(torch.cumsum(x.to(DEV), 0).cpu(), torch.cumsum(x, 0))


def test_bool_binary_ops():
    a = torch.tensor([True, True, False, False])
    b = torch.tensor([True, False, True, False])
    assert torch.equal(torch.mul(a.to(DEV), b.to(DEV)).cpu(), a & b)
    assert torch.equal(torch.add(a.to(DEV), b.to(DEV)).cpu(), a | b)
    assert torch.equal(torch.maximum(a.to(DEV), b.to(DEV)).cpu(), a | b)
    assert torch.equal(torch.minimum(a.to(DEV), b.to(DEV)).cpu(), a & b)
    # 0-dim bool mul, the form HF generate uses for its stopping flags
    assert torch.equal(
        torch.mul(
            torch.tensor(True, device=DEV), torch.tensor(False, device=DEV)
        ).cpu(),
        torch.tensor(False),
    )


def test_mixed_int_bool_binary_promotion():
    # HF generate multiplies an int64 tensor by a 0-dim bool tensor.
    x = torch.arange(6, dtype=torch.int64).view(2, 3)
    b = torch.tensor(True, dtype=torch.bool)
    assert torch.equal(torch.mul(x.to(DEV), b.to(DEV)).cpu(), torch.mul(x, b))
    assert torch.equal(
        torch.mul(x.to(DEV), torch.tensor(False, dtype=torch.bool, device=DEV)).cpu(),
        torch.zeros_like(x),
    )


def test_mixed_int_bool_bitwise():
    x = torch.tensor([1, 2, 3], dtype=torch.int64)
    b = torch.tensor([True, False, True])
    assert torch.equal(
        torch.bitwise_and(x.to(DEV), b.to(DEV)).cpu(), torch.bitwise_and(x, b)
    )
    assert torch.equal(
        torch.bitwise_or(x.to(DEV), b.to(DEV)).cpu(), torch.bitwise_or(x, b)
    )


def test_sampling_reductions_and_int_binary():
    logits = torch.randn(1, 1000, dtype=torch.float32)
    dl = logits.to(DEV)
    for keepdim in (False, True):
        assert torch.equal(
            torch.argmax(dl, dim=-1, keepdim=keepdim).cpu(),
            torch.argmax(logits, dim=-1, keepdim=keepdim),
        )
    assert torch.equal(torch.argmax(dl).cpu(), torch.argmax(logits))
    _close(torch.max(dl), torch.max(logits), rtol=1e-5, atol=1e-5)
    for keepdim in (False, True):
        gv, gi = torch.max(dl, dim=-1, keepdim=keepdim)
        ev, ei = torch.max(logits, dim=-1, keepdim=keepdim)
        _close(gv, ev, rtol=1e-5, atol=1e-5)
        assert torch.equal(gi.cpu(), ei)
    _close(torch.sum(dl), torch.sum(logits), rtol=1e-4, atol=1e-4)
    x = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64)
    assert torch.equal(torch.sum(x.to(DEV), dim=1).cpu(), torch.sum(x, dim=1))
    assert torch.equal(
        torch.sum(x.to(DEV), dim=0, keepdim=True).cpu(),
        torch.sum(x, dim=0, keepdim=True),
    )
    y = torch.tensor([[6, 5, 4], [3, 2, 1]], dtype=torch.int64)
    assert torch.equal(torch.add(x.to(DEV), y.to(DEV)).cpu(), torch.add(x, y))
    assert torch.equal(torch.sub(x.to(DEV), y.to(DEV)).cpu(), torch.sub(x, y))
    assert torch.equal((x.to(DEV) + 3).cpu(), x + 3)
    assert torch.equal((x.to(DEV) - 3).cpu(), x - 3)
    assert torch.equal(
        (x.to(DEV) + torch.tensor([1, 0, -1], device=DEV)).cpu(),
        x + torch.tensor([1, 0, -1]),
    )


def test_f16_silu_when_the_vpu_kernel_is_available():
    if not _f16_silu_supported():
        pytest.skip("libs600ops has no f16 silu bucket at 3072 yet")
    for shape in ((1, 1, 3072), (1, 16, 1024), (1, 16, 3072)):
        x = torch.randn(shape, dtype=torch.float16)
        # keep values moderate so f16 exp does not overflow
        x = x.clamp(-8, 8)
        _close(F.silu(x.to(DEV)), F.silu(x), rtol=5e-3, atol=5e-3)


def test_clone_expanded_view_matches_cpu():
    # GQA repeat_kv pattern: [1,8,1,17,128].expand(1,8,2,17,128).clone().
    # The source's unique data is dense; the BPU strided copy fills the
    # contiguous result with 8.7 KB runs instead of a CPU round-trip.
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.float16):
        x = torch.randn(1, 8, 1, 17, 128, dtype=dtype)
        view = x.expand(1, 8, 2, 17, 128)
        got = view.to(DEV).clone()
        assert got.is_contiguous()
        assert torch.equal(got.cpu(), view.clone())
        # A transposed source still has to match (falls back to the generic
        # strided path, which is fine).
        t = torch.randn(1, 4, 16, 32, dtype=dtype)
        tv = t.transpose(2, 3).to(DEV)
        assert torch.equal(tv.clone().cpu(), t.transpose(2, 3).clone())


def test_mm_when_tae_symbols_are_available():
    if not _lib_has("s600_tae_mm_f16_supported"):
        pytest.skip("libs600ops has no s600_tae_mm_f16 symbols yet")
    torch.manual_seed(0)
    a = torch.randn(16, 1024, dtype=torch.float16)
    w = torch.randn(1024, 1024, dtype=torch.float16)  # N x K, like nn.Linear
    da = a.to(DEV)
    dw = w.to(DEV)
    out1 = torch.mm(da, dw.t())
    out2 = torch.mm(da, dw.t())  # weight cache hit
    ref = torch.mm(a, w.t())
    _close(out1, ref, rtol=2e-2, atol=2e-2)
    assert torch.equal(out1.cpu(), out2.cpu())
    # contiguous B (K x N) takes the b_nk=0 path
    b = torch.randn(1024, 1024, dtype=torch.float16)
    _close(torch.mm(da, b.to(DEV)), torch.mm(a, b), rtol=2e-2, atol=2e-2)
    # M=1 decode shape
    a1 = torch.randn(1, 1024, dtype=torch.float16)
    _close(torch.mm(a1.to(DEV), dw.t()), torch.mm(a1, w.t()), rtol=2e-2, atol=2e-2)
    with pytest.raises(RuntimeError, match="not in the TAE fp16 kernel table"):
        bad_w = torch.randn(1000, 1024, dtype=torch.float16, device=DEV)
        torch.mm(torch.randn(16, 1024, dtype=torch.float16, device=DEV), bad_w.t())
    with pytest.raises(RuntimeError, match="only supports float16"):
        torch.mm(torch.randn(16, 1024, device=DEV), torch.randn(1024, 1024, device=DEV))


def test_mm_chunks_m_greater_than_16():
    if not _lib_has("s600_tae_mm_f16_supported"):
        pytest.skip("libs600ops has no s600_tae_mm_f16 symbols yet")
    torch.manual_seed(1)
    w = torch.randn(1024, 1024, dtype=torch.float16)  # N x K
    dw = w.to(DEV)
    # M=2 pads to 16; 17 = 16 + M=1 tail; 32 = 2x16; 33 = 2x16 + M=1 tail.
    for m in (2, 17, 32, 33):
        a = torch.randn(m, 1024, dtype=torch.float16)
        got = torch.mm(a.to(DEV), dw.t())
        assert tuple(got.shape) == (m, 1024)
        _close(got, torch.mm(a, w.t()), rtol=2e-2, atol=2e-2)
        # contiguous B as well: the same M blocks must work for b_nk=0
        b = torch.randn(1024, 1024, dtype=torch.float16)
        _close(torch.mm(a.to(DEV), b.to(DEV)), torch.mm(a, b), rtol=2e-2, atol=2e-2)


def test_mean_dim_when_vpu_helpers_are_available():
    if not _lib_has("s600_vpu_reduce_f32"):
        pytest.skip("libs600ops has no s600_vpu_reduce_f32 yet")
    for shape, dim in (
        ((1, 16, 1024), -1),
        ((1, 16, 16, 128), -1),
        ((1, 16, 8, 128), -1),
        ((1, 1, 1024), -1),
    ):
        x = torch.randn(shape, dtype=torch.float32)
        for keepdim in (False, True):
            got = torch.mean(x.to(DEV), dim=dim, keepdim=keepdim)
            want = torch.mean(x, dim=dim, keepdim=keepdim)
            _close(got, want, rtol=1e-4, atol=1e-4)
    with pytest.raises(RuntimeError, match="only supports float32"):
        torch.mean(torch.randn(16, 64, dtype=torch.float16, device=DEV), dim=-1)
    with pytest.raises(RuntimeError, match="only supports the last dim"):
        torch.mean(torch.randn(4, 8, 16, device=DEV), dim=1)


def test_softmax_when_vpu_helpers_are_available():
    if not _lib_has("s600_vpu_row_softmax_f32"):
        pytest.skip("libs600ops has no s600_vpu_row_softmax_f32 yet")
    for shape in ((1, 16, 16, 16), (1, 16, 1, 17)):
        x = torch.randn(shape, dtype=torch.float32)
        _close(
            torch.softmax(x.to(DEV), dim=-1),
            torch.softmax(x, dim=-1),
            rtol=1e-4,
            atol=1e-4,
        )
        got = torch.ops.aten._safe_softmax(x.to(DEV), -1, None)
        want = torch.ops.aten._safe_softmax(x, -1, None)
        _close(got, want, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("mask_kind", ["boolean", "additive"])
def test_sdpa_fully_masked_row_is_zero(mask_kind):
    from torch_fl.accelerator.bpu.s600_sdpa import s600_sdpa_math

    gen = torch.Generator().manual_seed(1170)
    q, k, v = (torch.randn(1, 16, 16, 128, generator=gen) for _ in range(3))
    if mask_kind == "boolean":
        mask = torch.ones(16, 16, dtype=torch.bool)
        mask[4] = False
    else:
        mask = torch.zeros(16, 16, dtype=torch.float32)
        mask[4] = -torch.inf

    reference = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    result = s600_sdpa_math(_dev(q), _dev(k), _dev(v), attn_mask=_dev(mask))
    assert result.device == torch.device("flagos:0")
    actual = result.cpu()
    assert torch.isfinite(actual).all()
    assert torch.count_nonzero(actual[:, :, 4]) == 0
    # Compare all other rows, including both immediate neighbors.
    torch.testing.assert_close(actual, reference, rtol=RTOL, atol=ATOL)


def test_bmm_when_vpu_helpers_are_available(monkeypatch):
    if not _lib_has("s600_vpu_bmm_f32"):
        pytest.skip("libs600ops has no s600_vpu_bmm_f32 yet")
    for a_shape, b_shape in (
        ((16, 16, 128), (16, 128, 16)),
        ((16, 16, 16), (16, 16, 128)),
        ((16, 1, 128), (16, 128, 17)),
        ((16, 1, 17), (16, 17, 128)),
    ):
        a = torch.randn(a_shape, dtype=torch.float32)
        b = torch.randn(b_shape, dtype=torch.float32)
        got = torch.bmm(a.to(DEV), b.to(DEV))
        want = torch.bmm(a, b)
        # On s600-ops >= 8eae9a2 these four Qwen3 shapes use the TAE matrix
        # unit (3-term int8, relL2 ~2.3e-5); for N(0,1) inputs the elementwise
        # max error can reach ~2e-3, so allow 5e-3 here. The VPU fallback is
        # much tighter but shares the same test.
        _close(got, want, rtol=5e-3, atol=5e-3)
        rel_l2 = (got.cpu() - want).norm() / want.norm()
        assert rel_l2 < 1e-4, f"bmm relL2 {rel_l2:.2e}"
    # B != 16 is outside s600_tae_bmm_f32 (returns -1). Matrix ops must stay
    # on TAE, so the VPU bmm fallback is opt-in for debugging only.
    a = torch.randn(1, 16, 128, dtype=torch.float32)
    b = torch.randn(1, 128, 16, dtype=torch.float32)
    monkeypatch.delenv("FLAGOS_S600_ALLOW_VPU_BMM", raising=False)
    with pytest.raises(RuntimeError, match="FLAGOS_S600_ALLOW_VPU_BMM=1"):
        torch.bmm(a.to(DEV), b.to(DEV))
    monkeypatch.setenv("FLAGOS_S600_ALLOW_VPU_BMM", "1")
    _close(torch.bmm(a.to(DEV), b.to(DEV)), torch.bmm(a, b), rtol=1e-4, atol=1e-4)
    with pytest.raises(RuntimeError, match="only supports float32"):
        torch.bmm(
            torch.randn(2, 2, 2, dtype=torch.float16, device=DEV),
            torch.randn(2, 2, 2, dtype=torch.float16, device=DEV),
        )


def test_true_division_matches_cpu_values_and_dtypes():
    default_dtype = torch.get_default_dtype()
    for dtype in (torch.int64, torch.int32):
        x = torch.tensor([3, -3, 7, -7, 0], dtype=dtype)
        dx = x.to(DEV)
        # Scalar overloads: integer and floating divisors must not truncate.
        for divisor in (2, -2, 2.5, -0.5):
            got = torch.div(dx, divisor)
            want = torch.div(x, divisor)
            assert got.dtype == want.dtype == default_dtype
            _close(got, want, rtol=1e-6, atol=1e-6)
            got = torch.ops.aten.div.Scalar(dx, divisor)
            want = torch.ops.aten.div.Scalar(x, divisor)
            assert got.dtype == want.dtype == default_dtype
            _close(got, want, rtol=1e-6, atol=1e-6)
        # Tensor-divisor overloads, including a floating tensor divisor.
        y = torch.tensor([2, -2, 5, -5, 4], dtype=dtype)
        got = torch.div(dx, y.to(DEV))
        want = torch.div(x, y)
        assert got.dtype == want.dtype == default_dtype
        _close(got, want, rtol=1e-6, atol=1e-6)
        f = torch.tensor([2.0, -2.0, 2.5, -2.5, 4.0], dtype=torch.float32)
        got = torch.div(dx, f.to(DEV))
        want = torch.div(x, f)
        assert got.dtype == want.dtype == torch.float32
        _close(got, want, rtol=1e-6, atol=1e-6)
        # Zero divisors follow IEEE (inf/nan), not integer truncation/raise.
        z = torch.zeros_like(x)
        for got, want in (
            (torch.div(dx, z.to(DEV)), torch.div(x, z)),
            (torch.div(dx, 0), torch.div(x, 0)),
            (torch.div(dx, 0.0), torch.div(x, 0.0)),
            (torch.ops.aten.div.Scalar(dx, 0), torch.ops.aten.div.Scalar(x, 0)),
        ):
            assert got.dtype == want.dtype == default_dtype
            torch.testing.assert_close(
                got.cpu(), want, rtol=1e-6, atol=1e-6, equal_nan=True
            )
    # bool is promoted to the default floating dtype too.
    b = torch.tensor([True, False, True])
    got = torch.div(b.to(DEV), 2)
    want = torch.div(b, 2)
    assert got.dtype == want.dtype == default_dtype
    _close(got, want, rtol=1e-6, atol=1e-6)


def test_sum_and_cumsum_default_to_int64():
    for dtype in (torch.bool, torch.int32, torch.int64):
        x = torch.tensor([[1, 0, 1], [0, 1, 1]], dtype=dtype)
        dx = x.to(DEV)
        for kwargs in ({}, {"dim": 0}, {"dim": 1}):
            got = torch.sum(dx, **kwargs)
            want = torch.sum(x, **kwargs)
            assert got.dtype == want.dtype == torch.int64
            assert torch.equal(got.cpu(), want)
        got = torch.cumsum(dx, 0)
        want = torch.cumsum(x, 0)
        assert got.dtype == want.dtype == torch.int64
        assert torch.equal(got.cpu(), want)
        got = torch.cumsum(dx, 1)
        want = torch.cumsum(x, 1)
        assert got.dtype == want.dtype == torch.int64
        assert torch.equal(got.cpu(), want)
        # An explicit dtype keeps overriding the default.
        got = torch.sum(dx, dtype=torch.float32)
        want = torch.sum(x, dtype=torch.float32)
        assert got.dtype == want.dtype == torch.float32
        _close(got, want, rtol=1e-6, atol=1e-6)
        got = torch.cumsum(dx, 0, dtype=torch.int32)
        want = torch.cumsum(x, 0, dtype=torch.int32)
        assert got.dtype == want.dtype == torch.int32
        assert torch.equal(got.cpu(), want)


def test_readb_treats_fractional_floats_as_true():
    for dtype in (torch.float32, torch.float16):
        x = torch.tensor([0.5, -0.25, 0.0], dtype=dtype)
        assert torch.any(x.to(DEV)).item() == torch.any(x).item()
        assert torch.all(x.to(DEV)).item() == torch.all(x).item()
        y = torch.tensor([0.5, 2.0], dtype=dtype)
        assert torch.any(y.to(DEV)).item() == torch.any(y).item()
        assert torch.all(y.to(DEV)).item() == torch.all(y).item()


def test_large_buckets_up_to_49152():
    # Qwen3 prefill/decode activation sizes (new s600-ops buckets).
    for n in (16384, 32768):
        x = torch.randn(n, dtype=torch.float32)
        y = torch.randn(n, dtype=torch.float32)
        _close(torch.mul(x.to(DEV), y.to(DEV)), x * y, rtol=1e-5, atol=1e-5)
        _close(torch.add(x.to(DEV), y.to(DEV)), x + y, rtol=1e-5, atol=1e-5)
        _close(torch.pow(x.to(DEV), 2), x.pow(2), rtol=1e-5, atol=1e-5)
    for n in (3072, 16384, 49152):
        x = torch.randn(n, dtype=torch.float16)
        y = torch.randn(n, dtype=torch.float16)
        assert torch.equal(torch.add(x.to(DEV), y.to(DEV)).cpu(), x + y)
        assert torch.equal(torch.mul(x.to(DEV), y.to(DEV)).cpu(), x * y)
    x = torch.randn(1, 16, 128, dtype=torch.float32)
    _close(torch.cos(x.to(DEV)), torch.cos(x), rtol=1e-5, atol=1e-5)
    _close(torch.sin(x.to(DEV)), torch.sin(x), rtol=1e-5, atol=1e-5)
    q = torch.randn(1, 16, 16, 128, dtype=torch.float16)
    _close(torch.neg(q.to(DEV)), torch.neg(q), rtol=1e-3, atol=1e-3)


def test_scalar_overloads_native():
    for dtype in (torch.float32, torch.float16):
        x = torch.randn(1, 16, 1024, dtype=dtype)
        dx = x.to(DEV)
        tol = 1e-5 if dtype == torch.float32 else 1e-3
        _close(torch.mul(dx, 2.5), x * 2.5, rtol=tol, atol=tol)
        _close(torch.add(dx, 2.5), x + 2.5, rtol=tol, atol=tol)
        _close(torch.add(dx, 2.5, alpha=2), x + 5.0, rtol=tol, atol=tol)
        _close(torch.sub(dx, 2.5), x - 2.5, rtol=tol, atol=tol)
        _close(torch.sub(dx, 2.5, alpha=2), x - 5.0, rtol=tol, atol=tol)
        _close(torch.rsub(dx, 2.5), 2.5 - x, rtol=tol, atol=tol)
        _close(torch.rsub(dx, 2.5, alpha=2), 2.5 - 2.0 * x, rtol=tol, atol=tol)
        if dtype == torch.float32:
            _close(torch.div(dx, 2.0), x / 2.0, rtol=tol, atol=tol)
        # small bucket (<= 64KB) uses the copy path; large uses ext
        y = torch.randn(16384 * 2, dtype=dtype)
        dy = y.to(DEV)
        _close(torch.mul(dy, 2.5), y * 2.5, rtol=tol, atol=tol)
    i = torch.arange(1, 9, dtype=torch.int64)
    assert torch.equal(torch.mul(i.to(DEV), 3).cpu(), i * 3)
    assert torch.equal(torch.add(i.to(DEV), 2).cpu(), i + 2)
    assert torch.equal(torch.sub(i.to(DEV), 2).cpu(), i - 2)
    assert torch.equal(torch.rsub(i.to(DEV), 10).cpu(), 10 - i)
    assert torch.equal(torch.mul(i.to(DEV), True).cpu(), i)
