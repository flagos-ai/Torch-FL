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

"""Comprehensive dtype support validation across operator categories.

This test suite verifies that torch-fl backends correctly handle all major
PyTorch dtypes across representative operator categories: creation, unary,
binary, reduction, and indexing operations.

Most of it is portable: the assertions are about the dtype a call returns, which
every backend is expected to preserve. The handful that compare against the CPU
*implementation* rather than its dtype are marked per platform below, for one of
two reasons: a backend only matches the reference where it declines the operand
and reaches reference code -- a routing decision, not a dtype contract -- and a
backend that computes float32 in a reduced-precision format matches neither the
reference nor the precision the dtype names.
"""

import os

import pytest
import torch
import torch_fl
from platform_support import detect_platform


DEVICE = "flagos:0"

# Core floating-point dtypes for numerical computation
FLOAT_DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]

# Integer dtypes for indexing, counting, and discrete operations
INT_DTYPES = [torch.int8, torch.int16, torch.int32, torch.int64]

# Boolean dtype for masks and logical operations
BOOL_DTYPE = [torch.bool]

# All dtypes combined for exhaustive checks
ALL_DTYPES = FLOAT_DTYPES + INT_DTYPES + BOOL_DTYPE

# `neg` is the one op whose *reference* behaviour, rather than its dtype, the
# suite pins, and matching that behaviour is a routing decision the backends do
# not agree on.
#
# Ascend is the one that agrees. `FlagGemsRejectsOpDtype` in
# `csrc/aten/common.cc` routes bool `neg` away from FlagGems -- whose
# `flag_gems/ops/neg.py` is a bare pointwise `-x` that BiShengIR refuses to
# verify over `i1` -- and into the vendor slot, whose aclnn kernel falls back to
# `at::neg` on a CPU copy for the dtypes it does not cover. That fallback is the
# reference call, so it raises the reference error.
#
# Elsewhere the operand reaches FlagGems' kernel and comes back as a bool tensor
# (MetaX), or reaches a vendor kernel that rejects it in its own words (GCU's
# `topsatenNeg failed: NOT_SUPPORT`, which does not name the dtype and so does
# not match the reference message either). Both are backend gaps worth closing,
# not contracts worth asserting here, so the reference-error case is xfailed off
# Ascend instead of reddening the other platform jobs over a FlagGems
# divergence rather than a torch-fl one.
_REFERENCE_NEG_IS_ASCEND_ONLY = detect_platform() != "ascend"

# The other divergence the suite found is float64, which no two backends serve
# the same way. GCU's FlagGems mean kernel does not compile for it and MUSA's
# muDNN Binary has no float64 MUL mode, so those two cases are marked; the
# float64 `matmul` case is asserted with a tolerance instead, because there the
# disagreement is arithmetic rather than a missing kernel.
_GCU = detect_platform() == "gcu"
_MUSA = detect_platform() == "musa"
_HYGON = detect_platform() == "dcu"


# Two operations have no route at all on a wheel whose conf serves neither of
# them: `to.dtype` between two device dtypes and `masked_select`. Both then
# reach ATen's own dispatcher, which has no CUDA kernel for them in a CPU-only
# torch build:
#
#   RuntimeError: DispatchStub: missing kernel for cuda
#
# measured on the NVIDIA lane (run 40109182886, and again on 40123568695 for
# this same suite, 22 failures in the portable group). "No route" is asked of
# the dispatcher (`_routed_to_flagos`) rather than read off the build record,
# because a CUDA-ABI wheel can compile boxing and still measure `vendor` for
# these ops. The same-wheel clone (same dtype) passes, and
# `test_cpu_device_roundtrip` covers the host<->device direction.


def _routed_to_flagos(op) -> bool:
    """True when the dispatcher serves the op from this backend's kernels.

    The question the guards here ask is not "did the wheel compile boxing
    kernels" but "does the op land somewhere that computes it". A build record
    that names `boxing` does not answer that: on a CUDA-ABI platform a boxing
    wheel also compiles the vendor slot, and the default conf chooses one of
    them per op (NVIDIA lane, run 40123568695: 22 failures, every one
    `DispatchStub: missing kernel for cuda`, on a wheel whose build record says
    boxing).

    Answered by calling the kernel: a slot that does not serve the op either
    raises -- `NotImplementedError` for a conf route to `none`, or the
    CPU-only torch's `DispatchStub` error for a reference arm with no kernel --
    and a slot that does serve it returns a device tensor.
    """
    try:
        if op == "aten::to.dtype":
            return _probe_to_dtype()
        if op == "aten::masked_select":
            return _probe_masked_select()
        raise AssertionError(f"no probe for {op}")
    except (NotImplementedError, RuntimeError):
        return False


def _probe_masked_select() -> bool:
    """Route probe for masked_select, on shapes each arm can serve.

    Two shapes, because the FlagGems/Triton arm and the boxed CUDA arm disagree
    about which ones compute. One input element and one True mask element keeps
    the call tiny and makes the FlagGems arm compute something -- an empty input
    is the natural probe shape, but FlagGems' Ascend arm reads `prefix_sum[-1]`
    on an empty cumsum and raises from the kernel (Ascend lane, run
    40124915577: both suites errored at collection). The boxed CUDA kernel, for
    its part, refuses that shape and takes the case's own 4-element one: the PPU
    boxing lane's day-0 conf routes `masked_select` to FlagGems, but the PPU
    conf routes it to FlagGems on *both* builds, and this wheel imported without
    the FlagGems Python runtime, so the call fell through to the CUDA stub (run
    40171498946). A probe that answers "routed" for a shape the cases do not use
    is a guard that guards nothing.
    """
    shapes = (
        (1, torch.ones(1, dtype=torch.bool)),
        (4, torch.tensor([False, False, True, True])),
    )
    for length, mask in shapes:
        tensor = torch.ones(length, device=DEVICE)
        out = torch.ops.aten.masked_select(tensor, mask.to(DEVICE))
        if out.device.type != "flagos":
            return False
    return True


def _probe_to_dtype() -> bool:
    """Route probe for ``to.dtype``, on a conversion the kernel actually serves.

    The probe asks nothing of the dtype: ``torch.ops.aten.to.dtype(x, float32)``
    on an fp64 tensor is that op, but the conf routes the op a cast *dispatches
    to*, not the cast itself. ``_to_copy`` (the op a device cast lands on) is
    claimed unconditionally, and on a CUDA-ABI build its like-for-like cast
    boxes to CUDA's TensorIterator copy -- fine for any dtype -- while an fp64
    *conversion* boxes to CUDA's ``copy_``, whose bool/double kernel a CPU-only
    torch does not ship: "DispatchStub: missing kernel for cuda".

    The float32 -> float64 conversion below is what the guarded cases need and
    what the CUDA copy kernel serves, and it is asked through ``Tensor.to``
    exactly as the cases call it. Guarding on the fp32 cast therefore admitted
    a route the fp64 conversion could not take (NVIDIA lane, run 40142698275:
    all twelve mixed-precision pairs and ``test_float32_to_float64_on_device``).
    """
    try:
        out = torch.ones(4, device=DEVICE, dtype=torch.float32).to(torch.float64)
    except (NotImplementedError, RuntimeError):
        return False
    return out.device.type == "flagos" and out.dtype == torch.float64


def _to_dtype_is_routed() -> bool:
    if torch_fl._build_config.ACCELERATOR == "hygon" and getattr(
        torch_fl._build_config, "NATIVE_VENDOR", False
    ):
        return True
    return _probe_to_dtype()


def _masked_select_is_routed() -> bool:
    return _routed_to_flagos("aten::masked_select")


# The float32 counterpart of the float64 matmul case below: an fp32 product must
# be computed in fp32, not in a 10-bit-mantissa format that is only *stored* in
# fp32. The two are ~900x apart, whichever op and shape is measured, so a
# dimensionless bound separates them without a per-shape constant -- measured on
# a MetaX C550 over 5 shapes x 20 seeds: 6.0e-08 to 2.9e-07 relative to an fp64
# CPU reference when the computation is fp32, 2.6e-04 to 3.3e-04 when the GEMM
# takes its TF32 kernel. 1e-5 is ~35x above the worst faithful measurement and
# ~26x below the best reduced-precision one.
FP32_MATMUL_RELATIVE_ERROR = 1e-5


def _relative_error(got, reference):
    """Frobenius relative error of an fp32 device result over its fp64 CPU pair.

    Per-element relative error is not usable here, which is why this case does
    not use ``torch.testing.assert_close``. A random matmul's reference has
    entries near zero, so cancellation alone puts ~5.6e-01 between a *correct*
    fp32 product and its fp64 reference at 64x128 @ 128x32 -- larger than the
    reduced-precision gap the case is about, which would make the assertion
    vacuous. The norm ratio has neither that pole nor a shape-dependent scale:
    it is ~2e-07 for fp32 and ~3e-04 for a 10-bit input format at every shape
    measured, so one constant covers them all.
    """
    return float((got.double() - reference).norm() / reference.norm())


def _precision_failure(op, relative):
    """Name the numbers and both switches, so a failure reads on its own."""
    try:
        allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    except RuntimeError as error:
        # A process that set `fp32_precision` without `allow_tf32` is left in a
        # mixed-API state where the legacy accessor raises, and a failure message
        # must not turn a failed assertion into an error.
        allow_tf32 = f"unreadable ({error})"
    return (
        f"fp32 {op} differs from the fp64 CPU reference by {relative:.3e} "
        f"relative (limit {FP32_MATMUL_RELATIVE_ERROR:.0e}); a 10-bit-mantissa "
        f"matmul lands at ~3e-04 and fp32 at ~2e-07. "
        f"torch.backends.cuda.matmul.allow_tf32={allow_tf32}; "
        f"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="
        f"{os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')!r}"
    )


class TestFactoryDtypeSupport:
    """Tensor creation operations must preserve requested dtype."""

    @pytest.mark.parametrize("dtype", ALL_DTYPES)
    def test_empty_preserves_dtype(self, dtype):
        result = torch.empty(4, 4, device=DEVICE, dtype=dtype)
        assert result.dtype == dtype
        assert result.device.type == "flagos"

    @pytest.mark.parametrize("dtype", ALL_DTYPES)
    def test_zeros_preserves_dtype(self, dtype):
        result = torch.zeros(4, 4, device=DEVICE, dtype=dtype)
        assert result.dtype == dtype
        torch.testing.assert_close(result.cpu(), torch.zeros(4, 4, dtype=dtype))

    @pytest.mark.parametrize("dtype", ALL_DTYPES)
    def test_ones_preserves_dtype(self, dtype):
        result = torch.ones(4, 4, device=DEVICE, dtype=dtype)
        assert result.dtype == dtype
        torch.testing.assert_close(result.cpu(), torch.ones(4, 4, dtype=dtype))

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES)
    def test_randn_preserves_float_dtype(self, dtype):
        torch.manual_seed(42)
        result = torch.randn(16, device=DEVICE, dtype=dtype)
        assert result.dtype == dtype
        assert result.numel() == 16


class TestUnaryDtypeSupport:
    """Unary operations must handle all appropriate dtypes."""

    @pytest.mark.skipif(not _HYGON, reason="exercises the Hygon FP64 activation path")
    @pytest.mark.parametrize(
        "slope",
        [0.2, -0.2, float("inf"), float("nan")],
        ids=["pos", "neg", "inf", "nan"],
    )
    def test_leaky_relu_double_preserves_slope_and_layout(self, slope):
        storage = torch.tensor(
            [
                [-3.123456789, -1.234567891, -0.0, 0.0],
                [-float("inf"), float("inf"), 2**-1074, -(2**-1074)],
                [float("nan"), 1.0, -0.987654321, 0.123456789],
            ],
            dtype=torch.float64,
        )
        host = storage.T
        data = storage.to(DEVICE).as_strided(host.shape, host.stride())
        expected = torch.ops.aten.leaky_relu.default(host, slope)
        actual = torch.ops.aten.leaky_relu.default(data, slope)

        assert actual.device == data.device
        assert actual.stride() == expected.stride()
        actual = actual.cpu()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        zeros = expected == 0
        torch.testing.assert_close(actual[zeros].signbit(), expected[zeros].signbit())

    @pytest.mark.skipif(not _HYGON, reason="exercises the Hygon FP64 activation path")
    def test_leaky_relu_double_out_validates_and_preserves_destination(self):
        host = torch.tensor(
            [-3.123456789, -1.234567891, 0.123456789], dtype=torch.float64
        )
        data = host.to(DEVICE)
        expected = torch.ops.aten.leaky_relu.default(host, 0.2)
        op = torch.ops.aten.leaky_relu.out
        backing = torch.full((6,), 99.0, dtype=torch.float64)
        device_backing = backing.to(DEVICE)
        target = device_backing.as_strided((3,), (2,), 1)

        assert op(data, 0.2, out=target) is target
        backing[1::2] = expected
        torch.testing.assert_close(device_backing.cpu(), backing, rtol=0, atol=0)

        result = torch.empty(0, dtype=torch.float64, device=DEVICE)
        assert op(data, 0.2, out=result) is result
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
        empty = torch.empty(0, dtype=torch.float64, device=DEVICE)
        assert op(empty, 0.2, out=empty) is empty

        wrong_dtype = torch.empty(3, dtype=torch.float32, device=DEVICE)
        with pytest.raises(RuntimeError, match="expected Double"):
            op(data, 0.2, out=wrong_dtype)
        source = device_backing.as_strided((3,), (1,))
        overlapping = device_backing.as_strided((3,), (1,), 1)
        with pytest.raises(RuntimeError, match="single memory location"):
            op(source, 0.2, out=overlapping)

    @pytest.mark.dcu
    @pytest.mark.skipif(detect_platform() != "dcu", reason="Hygon FP64 reciprocal")
    @pytest.mark.parametrize("layout", ["reported", "strided", "scalar", "empty"])
    def test_reciprocal_float64_matches_cpu(self, layout):
        if layout == "reported":
            host = torch.linspace(0.1, 3.1, 257, dtype=torch.float64)
        elif layout == "strided":
            values = torch.tensor(
                [
                    0.0,
                    -0.0,
                    float("inf"),
                    float("-inf"),
                    float("nan"),
                    1.0 + 2**-40,
                    float.fromhex("0x0.cp-1022"),
                    float.fromhex("0x0.0000000000001p-1022"),
                    torch.finfo(torch.float64).max,
                ],
                dtype=torch.float64,
            )
            host = torch.stack((torch.full_like(values, 3), values, values, -values), 1)
        elif layout == "scalar":
            host = torch.tensor(-1.0 - 2**-40, dtype=torch.float64)
        else:
            host = torch.empty((0, 21), dtype=torch.float64)

        def view(tensor):
            if layout == "strided":
                return tensor[:, 1::2].t()
            if layout == "empty":
                return tensor.t()
            return tensor

        def check(actual, expected):
            assert actual.device == target.device
            assert actual.stride() == expected.stride()
            actual = actual.cpu()
            torch.testing.assert_close(
                actual, expected, rtol=1e-12, atol=0, equal_nan=True
            )
            zero = expected == 0
            assert torch.equal(actual.signbit()[zero], expected.signbit()[zero])

        target = host.to(DEVICE)
        source = view(target)
        reference = view(host)
        torch.ops.flagos.strict_host_routes(True)
        try:
            actual = source.reciprocal()
            assert not torch._C._is_alias_of(actual, source)
            check(actual, reference.reciprocal())
            check(target, host)

            version = source._version
            assert source.reciprocal_() is source
            assert source._version == version + 1
            reference.reciprocal_()
            # Copy the dense backing once, including the gaps in the view.
            assert source.stride() == reference.stride()
            assert source.storage_offset() == reference.storage_offset()
            assert torch._C._is_alias_of(source, target)
            check(target, host)
        finally:
            torch.ops.flagos.strict_host_routes(False)

    @pytest.mark.dcu
    @pytest.mark.skipif(detect_platform() != "dcu", reason="Hygon FP64 reciprocal")
    def test_reciprocal_float64_backward_and_expanded_output(self):
        host = torch.linspace(0.1, 3.1, 257, dtype=torch.float64).requires_grad_()
        source = host.detach().to(DEVICE).requires_grad_()
        grad = torch.linspace(-0.7, 0.9, 257, dtype=torch.float64)
        device_grad = grad.to(DEVICE)
        host_expanded = host.detach()[:1].expand(9)
        expanded = source.detach()[:1].expand(9)
        torch.ops.flagos.strict_host_routes(True)
        try:
            torch.testing.assert_close(
                expanded.reciprocal().cpu(),
                host_expanded.reciprocal(),
                rtol=1e-12,
                atol=0,
            )
            with pytest.raises(RuntimeError, match="single memory location"):
                expanded.reciprocal_()
            source.reciprocal().backward(device_grad)
        finally:
            torch.ops.flagos.strict_host_routes(False)
        host.reciprocal().backward(grad)
        assert source.grad.device == source.device
        torch.testing.assert_close(source.grad.cpu(), host.grad, rtol=1e-12, atol=0)

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES + INT_DTYPES)
    def test_neg_preserves_dtype(self, dtype):
        x = torch.ones(8, device=DEVICE, dtype=dtype)
        result = torch.neg(x)
        assert result.dtype == dtype

    @pytest.mark.xfail(
        _GCU,
        reason="GCU routes neg to topsatenNeg, which admits uint8 through the "
        "dtype gate and then rejects it with NOT_SUPPORT instead of computing "
        "the reference wraparound",
        strict=False,
    )
    def test_neg_uint8_matches_cpu_wraparound(self):
        values = torch.tensor([0, 1, 2, 200], dtype=torch.uint8)
        result = torch.neg(values.to(DEVICE)).cpu()
        torch.testing.assert_close(result, torch.neg(values))

    @pytest.mark.xfail(
        _REFERENCE_NEG_IS_ASCEND_ONLY,
        reason="bool neg only raises the reference error on a backend that "
        "declines the operand; elsewhere FlagGems' pointwise neg returns a bool "
        "tensor, and topsatenNeg rejects it without naming the dtype",
        strict=False,
    )
    def test_neg_bool_matches_cpu_error(self):
        with pytest.raises(RuntimeError, match="bool"):
            torch.neg(torch.ones(8, device=DEVICE, dtype=torch.bool))

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES + INT_DTYPES)
    def test_abs_preserves_dtype(self, dtype):
        if dtype.is_floating_point:
            x = torch.randn(8, device=DEVICE, dtype=dtype)
        else:
            x = torch.tensor([-1, -2, 3, 4], device=DEVICE, dtype=dtype)
        result = torch.abs(x)
        assert result.dtype == dtype

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES)
    def test_sin_preserves_float_dtype(self, dtype):
        x = torch.randn(8, device=DEVICE, dtype=dtype)
        result = torch.sin(x)
        assert result.dtype == dtype

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES)
    def test_exp_preserves_float_dtype(self, dtype):
        x = torch.randn(8, device=DEVICE, dtype=dtype)
        result = torch.exp(x)
        assert result.dtype == dtype


class TestBinaryDtypeSupport:
    """Binary operations must handle dtype promotion correctly."""

    @pytest.mark.parametrize("dtype", ALL_DTYPES)
    def test_add_same_dtype(self, dtype):
        a = torch.ones(4, device=DEVICE, dtype=dtype)
        b = torch.ones(4, device=DEVICE, dtype=dtype)
        result = torch.add(a, b)
        assert result.dtype == dtype

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES + INT_DTYPES)
    def test_mul_same_dtype(self, dtype):
        if dtype is torch.float64 and _MUSA:
            pytest.xfail(
                "MUSA routes mul to muDNN's Binary, which reports "
                "NOT_SUPPORTED for a float64 MUL; its ADD mode takes float64, "
                "which is why the add case above passes"
            )
        a = torch.ones(4, device=DEVICE, dtype=dtype)
        b = torch.ones(4, device=DEVICE, dtype=dtype) * 2
        result = torch.mul(a, b)
        assert result.dtype == dtype

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES)
    def test_matmul_preserves_float_dtype(self, dtype):
        a = torch.randn(4, 4, device=DEVICE, dtype=dtype)
        b = torch.randn(4, 4, device=DEVICE, dtype=dtype)
        result = torch.matmul(a, b)
        assert result.dtype == dtype

    def test_float64_matmul_matches_cpu_reference(self):
        """The product agrees with the CPU reference to float64 precision.

        Not bit-for-bit, which is what this used to assert. Ascend reaches the
        reference by construction -- aclnn takes matmul only up to float32, so
        `IsMatmulDtypeSupported` in `csrc/aten/backends/ascend/dtype_support.h`
        sends float64 through `at::matmul` on a CPU copy -- but off Ascend a
        real device float64 GEMM computes it (CUDA/DCU/MUSA all reach FlagGems'
        tiled Triton `mm`), and a different summation order over 4x4 inputs of
        order 1 lands 2 ulp away: the CI jobs measured 4.4e-16 absolute and
        4.1e-16 relative, identically on all three. That is reordering, not
        error, and requiring exactness here made the case a proxy for Ascend's
        routing decision. 1e-12 is ~2000x the observed deviation and still five
        orders of magnitude tighter than a silent float32 computation would be
        (~1e-7), so the claim this test is worth making -- the device answer is
        a float64 answer -- is kept.
        """
        a = torch.randn(4, 4, dtype=torch.float64)
        b = torch.randn(4, 4, dtype=torch.float64)
        result = torch.matmul(a.to(DEVICE), b.to(DEVICE)).cpu()
        torch.testing.assert_close(result, torch.matmul(a, b), rtol=1e-12, atol=1e-12)

    def test_float32_mm_is_computed_in_float32(self):
        """An fp32 `mm` is an fp32 computation, not a reduced-precision one.

        The float64 case above asks whether the device answer is a float64
        answer. This one asks the same of float32, and it is the case that
        notices when an accelerator replaces the fp32 arithmetic with a 10-bit
        input format: issue #253 is exactly that, one environment variable in
        the MetaX image away, silently turning every numeric assertion in the
        job into a TF32 assertion -- and issue #409 is the same loss chosen
        deliberately on Ascend. Shape is `tests/integration/test_ops.py`'s
        `TestMatrixOps::test_mm`, whose 1e-3/1e-2 bound is wide enough to admit
        either mode; this one is not.
        """
        torch.manual_seed(0)
        a = torch.randn(64, 128)
        b = torch.randn(128, 32)
        got = torch.mm(a.to(DEVICE), b.to(DEVICE)).cpu()
        relative = _relative_error(got, torch.mm(a.double(), b.double()))
        assert relative < FP32_MATMUL_RELATIVE_ERROR, _precision_failure("mm", relative)

    def test_float32_bmm_is_computed_in_float32(self):
        """The batched case, which is where attention loses the bits it needs.

        `bmm` is the op the issue's decoder models fail on: a forward pass that
        keeps every fp32 GEMM at ~2e-07 still diverges in `out.logits` at
        ~2e-04 once the attention `bmm` products run reduced-precision, and the
        accumulated error is the whole gap. Same bound and same shape as
        `tests/integration/test_ops.py`'s `test_bmm`, so the two files agree on
        what the batched product is measured against.
        """
        torch.manual_seed(0)
        a = torch.randn(4, 64, 128)
        b = torch.randn(4, 128, 32)
        got = torch.bmm(a.to(DEVICE), b.to(DEVICE)).cpu()
        relative = _relative_error(got, torch.bmm(a.double(), b.double()))
        assert relative < FP32_MATMUL_RELATIVE_ERROR, _precision_failure(
            "bmm", relative
        )

    def test_mixed_float_promotion(self):
        """Tensor-tensor arithmetic follows PyTorch promotion rules."""
        a = torch.ones(4, device=DEVICE, dtype=torch.float16)
        b = torch.ones(4, device=DEVICE, dtype=torch.float32)
        result = torch.add(a, b)
        assert result.dtype == torch.float32
        torch.testing.assert_close(result.cpu(), torch.add(a.cpu(), b.cpu()))

    def test_integer_promotion(self):
        a = torch.ones(4, device=DEVICE, dtype=torch.int16)
        b = torch.ones(4, device=DEVICE, dtype=torch.int64)
        assert torch.add(a, b).dtype == torch.int64

    def test_integer_true_division_promotes_to_default_float(self):
        a = torch.full((4,), 3, device=DEVICE, dtype=torch.int16)
        b = torch.full((4,), 2, device=DEVICE, dtype=torch.int64)
        result = torch.div(a, b)
        assert result.dtype == torch.float32
        torch.testing.assert_close(result.cpu(), torch.div(a.cpu(), b.cpu()))


class TestReductionDtypeSupport:
    """Reduction operations may change dtype for numerical stability."""

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES)
    def test_sum_float_dtype(self, dtype):
        x = torch.randn(8, 8, device=DEVICE, dtype=dtype)
        result = torch.sum(x)
        # Sum may upcast for accumulation, accept that
        assert result.dtype in (dtype, torch.float32, torch.float64)

    @pytest.mark.parametrize("dtype", INT_DTYPES)
    def test_sum_int_dtype(self, dtype):
        x = torch.ones(8, device=DEVICE, dtype=dtype)
        result = torch.sum(x)
        # Integer sum typically promotes to int64
        assert result.dtype in (dtype, torch.int64)

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES)
    def test_mean_returns_float(self, dtype):
        if dtype is torch.float64 and _GCU:
            pytest.xfail(
                "FlagGems' GCU mean kernel does not compile for float64: the "
                "Enflame Triton pipeline fails in PassManager execution"
            )
        x = torch.randn(8, 8, device=DEVICE, dtype=dtype)
        result = torch.mean(x)
        # Mean stays floating-point
        assert result.dtype.is_floating_point

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES + INT_DTYPES)
    def test_max_preserves_dtype(self, dtype):
        if dtype.is_floating_point:
            x = torch.randn(8, device=DEVICE, dtype=dtype)
        else:
            x = torch.randint(0, 10, (8,), device=DEVICE, dtype=dtype)
        result = torch.max(x)
        assert result.dtype == dtype


class TestCopyDtypeSupport:
    """Copy operations must preserve or correctly convert dtype."""

    @pytest.mark.parametrize("dtype", ALL_DTYPES)
    def test_clone_preserves_dtype(self, dtype):
        x = torch.ones(4, device=DEVICE, dtype=dtype)
        result = torch.clone(x)
        assert result.dtype == dtype

    @pytest.mark.skipif(
        not _to_dtype_is_routed(),
        reason="no slot in this wheel's conf serves to.dtype on PrivateUse1, so "
        "a device<->device conversion reaches ATen's CUDA dispatch stub, which "
        "a CPU-only torch has no kernel for",
    )
    @pytest.mark.parametrize("src_dtype", FLOAT_DTYPES)
    @pytest.mark.parametrize("dst_dtype", FLOAT_DTYPES)
    def test_to_dtype_conversion(self, src_dtype, dst_dtype):
        x = torch.ones(4, device=DEVICE, dtype=src_dtype)
        result = x.to(dtype=dst_dtype)
        assert result.dtype == dst_dtype

    def test_float64_cpu_device_roundtrip(self):
        cpu = torch.tensor([1.0 + 2**-40, 1e300], dtype=torch.float64)
        device = cpu.to(DEVICE)
        assert device.dtype == torch.float64
        torch.testing.assert_close(device.cpu(), cpu, rtol=0, atol=0)

    @pytest.mark.skipif(
        not _to_dtype_is_routed(),
        reason="no slot in this wheel's conf serves to.dtype on PrivateUse1, so "
        "a device<->device conversion reaches ATen's CUDA dispatch stub, which "
        "a CPU-only torch has no kernel for",
    )
    def test_float32_to_float64_on_device(self):
        result = torch.ones(4, device=DEVICE, dtype=torch.float32).to(torch.float64)
        assert result.dtype == torch.float64

    @pytest.mark.parametrize("dtype", ALL_DTYPES)
    def test_cpu_device_transfer_preserves_dtype(self, dtype):
        cpu_tensor = torch.ones(4, dtype=dtype)
        device_tensor = cpu_tensor.to(DEVICE)
        assert device_tensor.dtype == dtype
        back_to_cpu = device_tensor.cpu()
        assert back_to_cpu.dtype == dtype


class TestIndexingDtypeSupport:
    """Indexing operations must preserve source dtype."""

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES + INT_DTYPES)
    def test_slice_preserves_dtype(self, dtype):
        x = torch.ones(8, 8, device=DEVICE, dtype=dtype)
        result = x[2:6, 1:5]
        assert result.dtype == dtype

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES)
    def test_index_select_preserves_dtype(self, dtype):
        x = torch.randn(8, 8, device=DEVICE, dtype=dtype)
        indices = torch.tensor([0, 2, 4], device=DEVICE, dtype=torch.int64)
        result = torch.index_select(x, 0, indices)
        assert result.dtype == dtype

    @pytest.mark.skipif(
        not _masked_select_is_routed(),
        reason="no slot in this wheel's conf serves masked_select on "
        "PrivateUse1, so the call reaches ATen's CUDA dispatch stub, which a "
        "CPU-only torch has no kernel for",
    )
    @pytest.mark.parametrize("dtype", FLOAT_DTYPES + INT_DTYPES)
    def test_masked_select_preserves_dtype(self, dtype):
        if dtype.is_floating_point:
            x = torch.randn(8, device=DEVICE, dtype=dtype)
        else:
            x = torch.randint(0, 10, (8,), device=DEVICE, dtype=dtype)
        mask = torch.tensor(
            [True, False, True, False, True, False, True, False], device=DEVICE
        )
        result = torch.masked_select(x, mask)
        assert result.dtype == dtype


class TestComparisonDtypeSupport:
    """Comparison operations always return bool regardless of input dtype."""

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES + INT_DTYPES)
    def test_eq_returns_bool(self, dtype):
        a = torch.ones(4, device=DEVICE, dtype=dtype)
        b = torch.ones(4, device=DEVICE, dtype=dtype)
        result = torch.eq(a, b)
        assert result.dtype == torch.bool

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES + INT_DTYPES)
    def test_gt_returns_bool(self, dtype):
        if dtype.is_floating_point:
            a = torch.randn(4, device=DEVICE, dtype=dtype)
            b = torch.randn(4, device=DEVICE, dtype=dtype)
        else:
            a = torch.randint(0, 10, (4,), device=DEVICE, dtype=dtype)
            b = torch.randint(0, 10, (4,), device=DEVICE, dtype=dtype)
        result = torch.gt(a, b)
        assert result.dtype == torch.bool
