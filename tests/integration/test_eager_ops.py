# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare eager operators on the installed wheel with ordinary PyTorch."""

import math
from functools import cache

import pytest
import torch
import torch.nn.functional as F

import torch_fl
from tests.integration.flaggems.flaggems_caps import load_routes
from tests.integration.ops.backend_conf import routed_backend_or_none

pytestmark = pytest.mark.anyplatform
DEVICE = torch.device("flagos:0")
BF16 = torch.bfloat16
FP32 = torch.float32

# Stock MUSA Torch 2.7.1.post1 rounds the scalar and the SiLU sigmoid to
# BF16 before the product. Both references were verified on the S5000.
_BF16_ROUNDED_INTERMEDIATES = {"mthreads"}
# The pinned HCU Torch batched lerp leaves the versions of dense inputs unchanged.
_FOREACH_VERSION_DELTAS = {("_foreach_lerp_.Scalar", "hygon"): 0}


@pytest.fixture(scope="module")
def routes():
    return cache(load_routes)


@pytest.fixture
def require_ops(routes):
    def require(dtype, *ops):
        active = routes(dtype)
        missing = [op for op in ops if active.get(op, "none") == "none"]
        if missing:
            pytest.skip(f"No {dtype} device route for {', '.join(missing)}")

    return require


@pytest.fixture(scope="module")
def round_bf16_intermediates():
    return torch_fl._platform.build_info().vendor in _BF16_ROUNDED_INTERMEDIATES


@pytest.fixture(autouse=True)
def strict_eager():
    native = torch_fl._platform.build_info().native_hosts
    before = torch_fl.native_host.enqueue_origins()["python"] if native else None
    torch.ops.flagos.strict_host_routes(True)
    try:
        with torch_fl.native_host.execution_scope(DEVICE.index):
            yield
        if native:
            assert torch_fl.native_host.enqueue_origins()["python"] == before
    finally:
        torch.ops.flagos.strict_host_routes(False)


def values(shape, dtype=FP32):
    return (torch.arange(math.prod(shape)).reshape(shape) % 11 - 5).to(dtype) / 8


def assert_exact(actual, expected):
    assert actual.device == DEVICE
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("index_on_device", [False, True])
def test_native_advanced_index_out_preserves_strided_output(index_on_device):
    build = torch_fl._platform.build_info()
    if not build.native_hosts or build.vendor not in {"nvidia", "hygon", "iluvatar"}:
        return
    cpu = values((7, 9), BF16)
    rows = torch.tensor([3, -1, 1, 3])
    dst = torch.empty((9, 4), dtype=BF16, device=DEVICE).t()
    pointer, stride = dst.data_ptr(), dst.stride()
    index = rows.to(DEVICE) if index_on_device else rows
    result = torch.ops.aten.index.Tensor_out(cpu.to(DEVICE), [index], out=dst)
    assert result is dst
    assert result.data_ptr() == pointer and result.stride() == stride
    assert_exact(result, cpu[rows])


@pytest.mark.parametrize("shape", [(), (2, 3)], ids=["rank_zero", "rank_two"])
@pytest.mark.parametrize("tensor_value", [False, True], ids=["scalar", "tensor"])
@pytest.mark.parametrize("inplace", [False, True])
def test_hygon_masked_fill_hits_native_host(require_ops, shape, tensor_value, inplace):
    info = torch_fl._platform.build_info()
    if info.vendor != "hygon" or not info.native_hosts:
        pytest.skip("requires a Hygon Native Host wheel")
    op = "masked_fill_" if inplace else "masked_fill"
    overload = "Tensor" if tensor_value else "Scalar"
    schema = f"{op}.{overload}"
    require_ops("Float", schema)

    cpu = torch.zeros(shape)
    cpu_mask = torch.ones(shape, dtype=torch.bool)
    cpu_value = torch.tensor(-0.75) if tensor_value else -0.75
    target, mask = cpu.to(DEVICE), cpu_mask.to(DEVICE)
    value = cpu_value.to(DEVICE) if tensor_value else cpu_value
    expected = cpu.masked_fill(cpu_mask, cpu_value)
    hits = torch.ops.flagos.native_source_typed_hits
    before = hits("aten::" + schema)
    launches = torch_fl.native_host.enqueue_origins()["native"]
    with torch.no_grad():
        actual = getattr(target, op)(mask, value)

    after = torch_fl.native_host.enqueue_origins()["native"]
    assert any(
        "masked_fill" in name and count > launches.get(name, 0)
        for name, count in after.items()
    )
    if inplace and tensor_value:
        assert hits("aten::" + schema) == before + 1
    assert (actual is target) == inplace
    assert_exact(actual, expected)


@pytest.mark.parametrize("minlength", [0, 8])
def test_hygon_bincount_hits_typed_host(minlength):
    info = torch_fl._platform.build_info()
    if info.vendor != "hygon" or not info.native_hosts:
        pytest.skip("requires a Hygon Native Host wheel")
    # The published host converts inp.max().item() to a runtime integer.
    cpu = torch.tensor([0, 2, 2, 5])
    value = cpu.to(DEVICE)
    hits = torch.ops.flagos.native_source_typed_hits
    before = hits("aten::bincount")
    actual = torch.bincount(value, minlength=minlength)
    assert hits("aten::bincount") == before + 1
    assert_exact(actual, torch.bincount(cpu, minlength=minlength))


@pytest.mark.skipif(
    torch_fl._platform.build_info().vendor != "kunlunxin",
    reason="Checks the Kunlunxin native INT32 equality route",
)
def test_int32_equality_preserves_large_values():
    assert routed_backend_or_none("eq.Tensor", dtype="Int") == "kunlunxin"
    left = torch.tensor(
        [2**24, 2**24 + 1, -(2**24), -(2**24 + 1), 7, 0, -1, 9], dtype=torch.int32
    )
    right = torch.tensor(
        [2**24 + 1, 2**24 + 1, -(2**24 + 1), -(2**24 + 1), 7, 0, 1, 8],
        dtype=torch.int32,
    )
    host_left = torch.stack((torch.zeros_like(left), left), dim=-1).repeat(2, 1, 1)
    actual = torch.eq(host_left.to(DEVICE)[:, :, 1], right.to(DEVICE))
    assert_exact(actual, torch.eq(host_left[:, :, 1], right))


@pytest.mark.parametrize("scale", [128**-0.5, -0.18731])
def test_bf16_multiply_with_python_scalar(require_ops, scale, round_bf16_intermediates):
    require_ops("BFloat16", "mul.Tensor")
    source = torch.arange(-512, 512, dtype=FP32).div(8).to(BF16)
    reference_scale = (
        torch.tensor(scale, dtype=BF16) if round_bf16_intermediates else scale
    )
    assert_exact(source.to(DEVICE) * scale, source * reference_scale)


@pytest.mark.parametrize("scalar_first", [False, True])
def test_bf16_multiply_with_host_scalar_tensor(require_ops, scalar_first):
    require_ops("BFloat16", "mul.Tensor")
    cpu = torch.arange(120, dtype=BF16).reshape(12, 10)
    host = torch.tensor(0.1875, dtype=FP32)
    source = cpu.to(DEVICE).T
    mul = torch.ops.aten.mul.Tensor
    actual = mul(host, source) if scalar_first else mul(source, host)
    expected = mul(host, cpu.T) if scalar_first else mul(cpu.T, host)
    assert_exact(actual, expected)


@pytest.mark.parametrize("alpha", [1, -0.5])
def test_bf16_add_handles_transposed_input(require_ops, alpha):
    require_ops("BFloat16", "add.Tensor")
    first, second = values((17, 33), BF16), values((33, 17), BF16)
    actual = torch.add(first.to(DEVICE).T, second.to(DEVICE), alpha=alpha)
    assert_exact(actual, torch.add(first.T, second, alpha=alpha))


@pytest.mark.parametrize(
    "dtype,aten_dtype,scalar_value,tensor_value",
    [
        (torch.float16, "Half", 4097.0, -4096.0),
        (BF16, "BFloat16", 10000.0, -9984.0),
    ],
)
@pytest.mark.parametrize("scalar_first", [False, True])
def test_low_precision_add_cancels_cpu_scalar_tensor(
    routes, dtype, aten_dtype, scalar_value, tensor_value, scalar_first
):
    if routes(aten_dtype).get("add.Tensor") != "biren":
        pytest.skip("Requires the Biren scalar conversion path")
    scalar = torch.tensor(scalar_value, dtype=FP32)
    cpu = torch.tensor([tensor_value], dtype=dtype)
    op = torch.ops.aten.add.Tensor
    source = cpu.to(DEVICE)
    ref = (scalar, cpu) if scalar_first else (cpu, scalar)
    # Both the scalar and alpha round before the addition in the CPU reference.
    for alpha in (1.0, 1.0 + 2**-12):
        expected = op(*ref, alpha=alpha)
        for value in (scalar, scalar.to(DEVICE)):
            args = (value, source) if scalar_first else (source, value)
            assert_exact(op(*args, alpha=alpha), expected)


@pytest.mark.parametrize("dtype", [FP32, torch.float64])
def test_mixed_devices_rejected_before_dtype_fallback(routes, dtype):
    ops = ("add.Tensor", "mul.Tensor", "addmm", "native_layer_norm")
    if any(routes("Float").get(op) != "biren" for op in ops):
        pytest.skip("Requires the generated Biren device checks")
    cpu = torch.ones(1, dtype=dtype)
    device = torch.ones((2, 1), dtype=dtype).to(DEVICE)
    for op in (torch.add, torch.mul):
        for args in ((cpu, device), (device, cpu)):
            with pytest.raises(RuntimeError, match="same device"):
                op(*args)
    with pytest.raises(RuntimeError, match="same device"):
        torch.addmm(cpu, device, device.T)
    for weight, bias in ((cpu, None), (None, cpu)):
        with pytest.raises(RuntimeError, match="same device"):
            torch.native_layer_norm(device, (1,), weight, bias, 1e-5)


@pytest.mark.parametrize(
    "dtype,aten_dtype", [(torch.int32, "Int"), (torch.int64, "Long")]
)
@pytest.mark.parametrize("output_size", [None, 6])
def test_repeat_interleave_counts_handles_strided_input(
    require_ops, dtype, aten_dtype, output_size
):
    require_ops(aten_dtype, "repeat_interleave.Tensor")
    values = torch.tensor([-1, 3, -1, 0, -1, 1, -1, 2], dtype=dtype)
    op = torch.ops.aten.repeat_interleave.Tensor
    expected = op(values[1::2], output_size=output_size)
    assert_exact(op(values.to(DEVICE)[1::2], output_size=output_size), expected)


@pytest.mark.parametrize("repeats", [[], [0, 0], [3]])
def test_repeat_interleave_counts_handles_small_inputs(require_ops, repeats):
    require_ops("Long", "repeat_interleave.Tensor")
    values = torch.tensor(repeats, dtype=torch.int64)
    op = torch.ops.aten.repeat_interleave.Tensor
    assert_exact(op(values.to(DEVICE)), op(values))


@pytest.mark.parametrize(
    "repeats,output_size,match",
    [
        ([2, -1], 1, "negative"),
        ([0, 2, 1], 2, "allocated size does not match"),
        ([1, 2], 4, "allocated size does not match"),
        ([(1 << 63) - 1, 1], 0, "overflow"),
        ([(1 << 63) - 1, (1 << 63) - 1, 2], 0, "overflow"),
    ],
)
def test_repeat_interleave_counts_rejects_invalid_sizes(
    require_ops, repeats, output_size, match
):
    require_ops("Long", "repeat_interleave.Tensor")
    counts = torch.tensor(repeats, dtype=torch.int64).to(DEVICE)
    with pytest.raises(RuntimeError, match=match):
        torch.ops.aten.repeat_interleave.Tensor(counts, output_size=output_size)


def test_bf16_broadcast_multiply_preserves_layout(require_ops):
    require_ops("BFloat16", "mul.Tensor")
    lhs = torch.arange(16, dtype=BF16).reshape(1, 1, 1, 16)
    rhs = torch.arange(8, dtype=BF16).reshape(1, 8, 1, 1)
    actual = lhs.to(DEVICE) * rhs.to(DEVICE)
    expected = lhs * rhs
    assert actual.stride() == expected.stride()
    assert_exact(actual.transpose(1, 3) * 0.25, expected.transpose(1, 3) * 0.25)


@pytest.mark.parametrize(
    "dtype,aten_dtype", [(FP32, "Float"), (BF16, "BFloat16"), (torch.int64, "Long")]
)
def test_reflected_subtraction_preserves_operand_order(require_ops, dtype, aten_dtype):
    source = torch.tensor([1, -2, 0, 9], dtype=dtype)
    other = torch.tensor([5, 2, -8, 1], dtype=dtype)
    require_ops(aten_dtype, "rsub.Scalar", "rsub.Tensor")
    op = torch.ops.aten.rsub
    assert_exact(op.Scalar(source.to(DEVICE), 3, 2), op.Scalar(source, 3, 2))
    assert_exact(
        op.Tensor(source.to(DEVICE), other.to(DEVICE), alpha=2),
        op.Tensor(source, other, alpha=2),
    )


def test_scalar_subtraction_writes_the_output(require_ops):
    require_ops("Long", "sub.Tensor", "sub.out")
    cpu = torch.arange(37, dtype=torch.int64).reshape(1, -1)
    source = cpu.to(DEVICE)
    out = torch.empty(0, dtype=cpu.dtype, device=DEVICE)
    assert_exact(source - 1, cpu - 1)
    assert torch.sub(source, 1, out=out) is out
    assert_exact(out, cpu - 1)


@pytest.mark.parametrize("exponent", [1.0, 3])
def test_pow_preserves_values_and_allocates_output(require_ops, exponent):
    require_ops("Float", "pow.Tensor_Scalar")
    cpu = values((17, 33))
    if exponent == 1.0:
        # Vendor implementations may round other bases by one FP32 ULP.
        cpu = cpu.sign()
    source = cpu.to(DEVICE)
    output = source.pow(exponent)
    assert output.data_ptr() != source.data_ptr()
    assert_exact(output, cpu.pow(exponent))


@pytest.mark.parametrize(
    ("dtype", "aten_dtype", "levels"),
    [(torch.float16, "Half", 2048), (BF16, "BFloat16", 256)],
)
def test_flaggems_uniform_factories_use_the_dtype_grid(
    routes, dtype, aten_dtype, levels
):
    active = routes(aten_dtype)
    if any(active.get(op) != "flaggems" for op in ("rand", "rand_like")):
        pytest.skip(f"No FlagGems {dtype} route for both uniform factories")

    source = torch.empty((256, 256), device=DEVICE, dtype=dtype).t()
    for result in (
        torch.rand(source.shape, device=DEVICE, dtype=dtype),
        torch.rand_like(source),
    ):
        grid = result.cpu().float().flatten() * levels
        assert result.device == DEVICE
        assert result.dtype == dtype
        assert ((0 <= grid) & (grid < levels)).all()
        torch.testing.assert_close(grid, grid.round(), rtol=0, atol=0)
        assert torch.unique(grid).numel() == levels


def test_bf16_silu_rounding(require_ops, round_bf16_intermediates):
    require_ops("BFloat16", "silu")
    cpu = torch.tensor([-5.9375, -0.25, 0.0, 0.25, 5.9375], dtype=BF16)
    expected = cpu * cpu.sigmoid() if round_bf16_intermediates else F.silu(cpu)
    assert_exact(F.silu(cpu.to(DEVICE)), expected)


@pytest.mark.parametrize(
    "dtype,shape,normalized_shape,affine",
    [
        pytest.param(torch.float16, (2, 2048), (2048,), "weight", id="half-weight"),
        pytest.param(BF16, (2, 3, 16), (3, 16), "both", id="bf16-rank-three"),
        pytest.param(torch.float16, (2, 3, 16), (16,), "bias", id="half-bias"),
        pytest.param(torch.float16, (0, 16), (16,), "weight", id="empty-rows"),
        pytest.param(torch.float16, (2, 0), (0,), "weight", id="empty-normalized-axis"),
    ],
)
def test_mixed_layer_norm_retains_float32_saved_statistics(
    require_ops, dtype, shape, normalized_shape, affine
):
    if torch_fl._platform.build_info().vendor not in {"hygon", "nvidia"}:
        pytest.skip("Mixed LayerNorm coverage for the Hygon and NVIDIA FlagGems routes")
    aten_dtype = "Half" if dtype == torch.float16 else "BFloat16"
    require_ops(aten_dtype, "native_layer_norm")
    require_ops("Float", "native_layer_norm")
    if routed_backend_or_none("native_layer_norm", dtype=aten_dtype) != "flagos_python":
        pytest.skip("LayerNorm is not configured for FlagGems")

    rng = torch.Generator().manual_seed(0)
    source = torch.randn(shape, dtype=dtype, generator=rng)
    weight = (
        torch.randn(normalized_shape, dtype=FP32, generator=rng)
        if affine in {"weight", "both"}
        else None
    )
    bias = (
        torch.randn(normalized_shape, dtype=FP32, generator=rng)
        if affine in {"bias", "both"}
        else None
    )
    expected = torch.native_layer_norm(source, normalized_shape, weight, bias, 1e-5)
    actual = torch.native_layer_norm(
        source.to(DEVICE),
        normalized_shape,
        weight.to(DEVICE) if weight is not None else None,
        bias.to(DEVICE) if bias is not None else None,
        1e-5,
    )

    assert actual[0].dtype == dtype
    assert actual[1].dtype == actual[2].dtype == FP32
    for result, reference in zip(actual, expected, strict=True):
        assert result.device == DEVICE
        if result.dtype == FP32:
            torch.testing.assert_close(
                result.cpu(), reference, rtol=2e-5, atol=3e-6, equal_nan=True
            )
        else:
            torch.testing.assert_close(result.cpu(), reference)


@pytest.mark.parametrize("repeated", [False, True])
def test_cat_preserves_narrow_views_and_layout(require_ops, repeated):
    require_ops("BFloat16", "cat")
    cpu = values((2, 3, 5, 16), BF16)

    def inputs(value):
        return (value,) * 3 if repeated else value.transpose(1, 2).split(8, dim=-1)

    actual = torch.cat(inputs(cpu.to(DEVICE)), dim=-1)
    expected = torch.cat(inputs(cpu), dim=-1)
    assert actual.stride() == expected.stride()
    assert_exact(actual, expected)


@pytest.mark.parametrize("host_shape", [(0,), (2, 4)])
@pytest.mark.parametrize("host_first", [False, True])
def test_kunlunxin_cat_rejects_mixed_devices(routes, host_shape, host_first):
    if routes("Float").get("cat") != "kunlunxin":
        pytest.skip("Requires the installed Kunlunxin cat kernel")
    reference = values((2, 4))
    device_value = reference.to(DEVICE)
    host_value = torch.empty(host_shape, dtype=FP32)
    inputs = (host_value, device_value) if host_first else (device_value, host_value)
    with pytest.raises(
        RuntimeError, match="Expected all tensors to be on the same device"
    ):
        torch.cat(inputs)
    assert_exact(
        torch.cat((device_value, device_value)), torch.cat((reference, reference))
    )


@pytest.mark.parametrize("shape", [(2, 37, 64, 32), (3, 17, 33, 65)])
def test_bf16_bmm_with_transposed_rhs(require_ops, shape):
    require_ops("BFloat16", "bmm")
    batch, m, n, k = shape
    rng = torch.Generator().manual_seed(79)
    lhs = torch.randn(batch, m, k, dtype=BF16, generator=rng)
    rhs = torch.randn(batch, n, k, dtype=BF16, generator=rng)
    result = torch.bmm(lhs.to(DEVICE), rhs.to(DEVICE).transpose(1, 2))
    assert result.device == DEVICE
    torch.testing.assert_close(
        result.cpu(), torch.bmm(lhs, rhs.transpose(1, 2)), rtol=0.015, atol=0.035
    )


@pytest.mark.parametrize(
    "op,left,right",
    [
        ("mm", (17, 0), (0, 16)),
        ("mm", (0, 16), (16, 8)),
        ("bmm", (4, 17, 0), (4, 0, 16)),
        ("bmm", (0, 4, 16), (0, 16, 8)),
    ],
)
def test_bf16_matmul_with_empty_dimensions(require_ops, op, left, right):
    require_ops("BFloat16", op)
    apply = getattr(torch, op)
    lhs, rhs = torch.empty(left, dtype=BF16), torch.empty(right, dtype=BF16)
    assert_exact(apply(lhs.to(DEVICE), rhs.to(DEVICE)), apply(lhs, rhs))


def test_kunlunxin_bf16_sdpa_uses_a_device_kernel(require_ops):
    if torch_fl._platform.build_info().vendor != "kunlunxin":
        pytest.skip("requires the Kunlunxin SDPA route")
    require_ops("BFloat16", "scaled_dot_product_attention")
    if not torch._C._dispatch_has_kernel_for_dispatch_key(
        "aten::scaled_dot_product_attention", "PrivateUse1"
    ):
        pytest.skip("the installed wheel has no XFA composite wrapper")

    q, k, v = (
        values((1, 2, 33, 64), BF16).roll(offset, dims=-1) for offset in (0, 7, 19)
    )
    actual = F.scaled_dot_product_attention(
        *(operand.to(DEVICE) for operand in (q, k, v))
    )
    expected = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
    assert actual.device == DEVICE
    assert actual.dtype == BF16
    torch.testing.assert_close(actual.cpu().float(), expected, rtol=1e-2, atol=3e-3)


def test_bf16_matmul_is_repeatable_in_deterministic_mode(require_ops):
    require_ops("BFloat16", "mm")
    rng = torch.Generator().manual_seed(42)
    left = torch.randn(17, 4097, dtype=BF16, generator=rng).to(DEVICE)
    right = torch.randn(4097, 33, dtype=BF16, generator=rng).to(DEVICE)
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        expected = torch.mm(left, right).cpu()
        for _ in range(3):
            assert_exact(torch.mm(left, right), expected)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def test_bf16_linear_forward_and_gradients(require_ops):
    require_ops("BFloat16", "mm")
    # Keep the dot products away from cancellation at zero for bit-exact
    # BF16 comparisons across different FP32 accumulation implementations.
    cpu = values((2, 3, 8), BF16)
    weights = values((7, 8), BF16) + 0.125
    incoming = values((2, 3, 7), BF16) + 0.25

    def apply(device):
        x = cpu.to(device).detach().requires_grad_()
        w = weights.to(device).detach().requires_grad_()
        output = F.linear(x, w)
        return output.detach(), *torch.autograd.grad(
            output, (x, w), incoming.to(device)
        )

    for actual, expected in zip(apply(DEVICE), apply("cpu"), strict=True):
        assert_exact(actual, expected)


@pytest.mark.parametrize("shape", [(64,), (7, 256), (23, 2048)])
def test_fp32_mean_preserves_values_and_output_rank(require_ops, shape):
    require_ops("Float", "mean.dim")
    cpu = values(shape)
    assert_exact(cpu.to(DEVICE).mean(-1), cpu.mean(-1))


def test_rms_scale_preserves_fp32_accumulation(require_ops):
    require_ops("Float", "pow.Tensor_Scalar", "mean.dim", "add.Tensor", "rsqrt")
    cpu = values((3, 7, 257), BF16).float()

    def scale(value):
        return torch.rsqrt(value.pow(2).mean(-1, keepdim=True) + 1e-6)

    torch.testing.assert_close(scale(cpu.to(DEVICE)).cpu(), scale(cpu))


@pytest.mark.parametrize("dims", [None, [], [-1], [0]])
def test_mean_handles_dtype_and_dimensions_on_strided_input(require_ops, dims):
    require_ops("BFloat16", "mean.dim")
    cpu = values((2, 3, 4), BF16)
    options = dict(dim=dims, keepdim=True, dtype=FP32)
    actual = cpu.to(DEVICE).transpose(0, 1).mean(**options)
    torch.testing.assert_close(actual.cpu(), cpu.transpose(0, 1).mean(**options))


@pytest.mark.parametrize(
    "dims,error,match",
    [
        ([4], IndexError, "Dimension out of range"),
        ([-1, -1], RuntimeError, "appears multiple times"),
    ],
)
def test_mean_rejects_invalid_dimensions(require_ops, dims, error, match):
    require_ops("Float", "mean.dim")
    with pytest.raises(error, match=match):
        values((2, 3, 4)).to(DEVICE).mean(dim=dims)


@pytest.mark.parametrize("dtype,aten_dtype", [(FP32, "Float"), (BF16, "BFloat16")])
@pytest.mark.parametrize("keepdim", [False, True])
def test_sum_handles_strides_and_empty_inputs(require_ops, dtype, aten_dtype, keepdim):
    require_ops(aten_dtype, "sum.dim_IntList")
    cpu = values((2, 3, 7), dtype)
    source = cpu.to(DEVICE).transpose(0, 1)
    reference = cpu.transpose(0, 1)
    assert_exact(source.sum((0, 1), keepdim), reference.sum((0, 1), keepdim))
    assert_exact(source[..., :0].sum(-1, keepdim), reference[..., :0].sum(-1, keepdim))


@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize(
    "dtype,aten_dtype", [(torch.int64, "Long"), (BF16, "BFloat16")]
)
def test_prod_dim_out_writes_strided_storage(require_ops, keepdim, dtype, aten_dtype):
    require_ops(aten_dtype, "prod.int_out")
    cpu = torch.tensor([[3, 4, 5], [2, 3, -1]], dtype=dtype)
    if dtype == torch.int64:
        cpu[0, 0] = (1 << 54) + 3
    source = cpu.to(DEVICE).T
    expected = cpu.T.prod(-1, keepdim=keepdim, dtype=dtype)
    out = torch.empty((*expected.shape, 2), dtype=dtype, device=DEVICE)[..., 1]
    pointer = out.data_ptr()
    assert torch.ops.aten.prod.int_out(source, -1, keepdim, dtype=dtype, out=out) is out
    assert out.data_ptr() == pointer
    assert_exact(out, expected)


@pytest.mark.parametrize("shape", [(), (2, 0), (0, 2)])
def test_prod_dim_out_resizes_and_uses_output_dtype(require_ops, shape):
    require_ops("BFloat16", "prod.int_out")
    cpu = torch.full(shape, 3, dtype=BF16)
    op = torch.ops.aten.prod.int_out
    expected = op(cpu, -1, True, out=torch.empty(0, dtype=torch.int64))
    out = torch.empty(0, dtype=torch.int64, device=DEVICE)
    assert op(cpu.to(DEVICE), -1, True, out=out) is out
    assert_exact(out, expected)


@pytest.mark.parametrize(
    "name", ["_softmax_backward_data", "_log_softmax_backward_data"]
)
@pytest.mark.parametrize("layout", ["functional", "strided_out", "empty_out"])
def test_softmax_backward_preserves_values_and_output_storage(
    require_ops, name, layout
):
    require_ops("Float", name if layout == "functional" else f"{name}.out")
    rng = torch.Generator().manual_seed(42)
    logits = torch.randn(2, 3, 257, generator=rng)
    grad = torch.randn(2, 3, 257, generator=rng)
    logarithmic = name.startswith("_log")
    output = logits.log_softmax(-1) if logarithmic else logits.softmax(-1)
    op = getattr(torch.ops.aten, name)
    expected = op.default(grad, output, -1, FP32)
    args = (grad.to(DEVICE), output.to(DEVICE), -1, FP32)
    if layout == "functional":
        actual = op.default(*args)
    else:
        out = torch.empty(0, device=DEVICE)
        if layout == "strided_out":
            out = torch.empty(2, 3, 514, device=DEVICE)[..., ::2]
        pointer, stride = out.data_ptr(), out.stride()
        output_keyword = "out" if logarithmic else "grad_input"
        actual = op.out(*args, **{output_keyword: out})
        assert actual is out
        if layout == "strided_out":
            assert (actual.data_ptr(), actual.stride()) == (pointer, stride)
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=3e-8)


def test_log_softmax_backward_preserves_small_probabilities(require_ops):
    require_ops("Float", "_log_softmax_backward_data")
    log_probabilities = torch.tensor([[-0.1, -70.0, -2.5]])
    gradient = torch.tensor([[-0.25, 0.0, 0.0]])
    op = torch.ops.aten._log_softmax_backward_data.default
    expected = op(gradient, log_probabilities, -1, FP32)
    actual = op(gradient.to(DEVICE), log_probabilities.to(DEVICE), -1, FP32)
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=0)


@pytest.mark.parametrize("all_ignored", [False, True])
def test_cross_entropy_with_optional_weight_and_ignored_labels(
    require_ops, all_ignored
):
    require_ops(
        "Float",
        "_log_softmax",
        "_log_softmax_backward_data",
        "nll_loss_forward",
        "nll_loss_backward",
    )
    labels = torch.tensor([0, 2, -100, 9, 7])
    if all_ignored:
        labels.fill_(-100)
    host = values((5, 11)).requires_grad_()
    value = host.detach().to(DEVICE).requires_grad_()
    expected = F.cross_entropy(host, labels, weight=None)
    actual = F.cross_entropy(value, labels.to(DEVICE), weight=None)
    expected.backward()
    actual.backward()
    torch.testing.assert_close(actual.cpu(), expected, equal_nan=True)
    torch.testing.assert_close(value.grad.cpu(), host.grad, atol=2e-7, rtol=3e-6)


@pytest.mark.parametrize(
    "name,overload,args",
    [
        ("_foreach_mul_", "Scalar", (0.5,)),
        ("_foreach_lerp_", "Scalar", ("tensors", 0.1)),
        ("_foreach_addcmul_", "Scalar", ("tensors", "tensors", 0.25)),
        ("_foreach_addcdiv_", "ScalarList", ("tensors", "tensors", [0.25, 0.5])),
        ("_foreach_div_", "ScalarList", ([0.5, 1.0],)),
        ("_foreach_add_", "Scalar", (0.5,)),
        ("_foreach_sqrt", "default", ()),
    ],
)
def test_bf16_foreach_preserves_outputs_and_versions(require_ops, name, overload, args):
    overload_name = name if overload == "default" else f"{name}.{overload}"
    require_ops("BFloat16", overload_name)
    route = routed_backend_or_none(overload_name, dtype="BFloat16")
    device_version_delta = _FOREACH_VERSION_DELTAS.get((overload_name, route), 1)
    op = getattr(getattr(torch.ops.aten, name), overload)
    source = [values((3, 8), BF16) + 1, values((129,), BF16) + 2]
    other = [torch.full_like(item, 2) for item in source]

    def apply(device):
        tensors = [item.to(device, copy=True) for item in source]
        operands = [item.to(device) for item in other]
        arguments = [operands if arg == "tensors" else arg for arg in args]
        before = [item._version for item in tensors]
        result = op(tensors, *arguments)
        if name.endswith("_"):
            delta = device_version_delta if device == DEVICE else 1
            assert [item._version for item in tensors] == [v + delta for v in before]
            return tensors
        assert [item._version for item in tensors] == before
        return result

    for actual, expected in zip(apply(DEVICE), apply("cpu"), strict=True):
        assert_exact(actual, expected)


def test_bf16_inplace_lerp_preserves_scalar_weight(require_ops):
    require_ops("BFloat16", "lerp_.Scalar")
    incoming = values((5, 17), BF16)
    moment = torch.zeros_like(incoming)
    result = moment.to(DEVICE)
    assert result.lerp_(incoming.to(DEVICE), 0.1) is result
    assert_exact(result, moment.lerp_(incoming, 0.1))


@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("dtype,aten_dtype", [(FP32, "Float"), (BF16, "BFloat16")])
@pytest.mark.parametrize(
    "name,overload,options",
    [
        ("div", "out", {}),
        ("addcdiv", "out", {"value": -0.25}),
        ("addcmul", "out", {"value": 0.125}),
        ("lerp", "Scalar_out", {"weight": 0.125}),
    ],
)
def test_out_preserves_aliasing(
    require_ops, name, overload, options, alias, dtype, aten_dtype
):
    require_ops(aten_dtype, f"{name}.{overload}")
    cpu = [values((5, 7), dtype) + 1, values((5, 7), dtype) + 2]
    if name == "div":
        # Use exact quotients so this case isolates the output storage contract.
        cpu[1] = torch.where(cpu[1] > 2, 0.5, -2.0).to(dtype)
    elif name in ("addcdiv", "addcmul"):
        cpu.append(torch.full_like(cpu[0], 2))
    op = getattr(torch, name)

    def apply(device):
        args = [value.to(device, copy=True) for value in cpu]
        out = args[0] if alias else torch.empty_like(args[0])
        pointer = out.data_ptr()
        assert op(*args, **options, out=out) is out
        assert out.data_ptr() == pointer
        return out

    assert_exact(apply(DEVICE), apply("cpu"))


@pytest.mark.parametrize("start", [0, 8])
def test_slice_backward_preserves_strided_gradient(require_ops, start):
    require_ops("BFloat16", "slice_backward")
    cpu = values((2, 7, 5, 16), BF16)
    args = ((2, 5, 7, 16), -1, start, start + 8, 1)
    op = torch.ops.aten.slice_backward.default
    result = op(cpu.to(DEVICE).transpose(1, 2)[..., 8:], *args)
    assert_exact(result, op(cpu.transpose(1, 2)[..., 8:], *args))


@pytest.mark.parametrize(
    "dtype,aten_dtype,padding_idx,scale_by_frequency",
    [(BF16, "BFloat16", -1, False), (FP32, "Float", 7, True)],
)
def test_embedding_gradient_accumulates_repeated_indices(
    require_ops, dtype, aten_dtype, padding_idx, scale_by_frequency
):
    require_ops(aten_dtype, "embedding_dense_backward")
    index = torch.tensor([[0, 1, 1, 7, 13]])
    grad = values((1, 5, 129), dtype)
    options = (17, padding_idx, scale_by_frequency)
    op = torch.ops.aten.embedding_dense_backward.default
    result = op(grad.to(DEVICE), index.to(DEVICE), *options)
    assert_exact(result, op(grad, index, *options))


def test_embedding_renorm_uses_typed_sort_results(require_ops, routes):
    require_ops("Float", "embedding_renorm_")
    require_ops("Long", "sort")
    host = torch.arange(1, 22, dtype=FP32).reshape(3, 7)
    indices = torch.tensor([2, 0, 2])
    expected = host.clone()
    torch.embedding_renorm_(expected, indices, 1.0, 2.0)
    source = host.to(DEVICE)
    typed = (
        torch_fl._platform.build_info().native_hosts
        and routes("Float")["embedding_renorm_"] == "flaggems"
    )
    hits = torch.ops.flagos.native_source_typed_hits
    before = hits("aten::embedding_renorm_") if typed else None

    with torch.no_grad():
        result = torch.embedding_renorm_(source, indices.to(DEVICE), 1.0, 2.0)
    assert result is source
    torch.testing.assert_close(source.cpu(), expected, rtol=1e-6, atol=1e-7)
    if typed:
        assert hits("aten::embedding_renorm_") == before + 1


@pytest.mark.parametrize("shape", [(1, 37), (2, 3, 7)])
def test_constant_padding_keeps_integer_labels(require_ops, shape):
    require_ops("Long", "constant_pad_nd")
    cpu = torch.arange(math.prod(shape)).reshape(shape)
    assert_exact(
        F.pad(cpu.to(DEVICE), (0, 1), value=-100), F.pad(cpu, (0, 1), value=-100)
    )


def test_pointwise_autograd_preserves_gradients(require_ops):
    require_ops("Float", "cos", "sin", "neg", "mul.Tensor")
    cpu = values((37,)).requires_grad_()
    source = cpu.detach().to(DEVICE).requires_grad_()
    result = source.cos()
    reference = cpu.cos()
    seed = torch.ones_like(cpu)
    (actual_grad,) = torch.autograd.grad(result, source, seed.to(DEVICE))
    (expected_grad,) = torch.autograd.grad(reference, cpu, seed)
    assert result.grad_fn is not None
    torch.testing.assert_close(result.cpu(), reference)
    torch.testing.assert_close(actual_grad.cpu(), expected_grad)


@pytest.mark.parametrize(
    "op,shape,padding",
    [
        ("reflection_pad1d", (3, 5), (1, 2)),
        ("reflection_pad2d", (2, 3, 5), (2, 1, 1, 0)),
    ],
)
def test_hygon_reflection_pad_hits_typed_host(require_ops, op, shape, padding):
    info = torch_fl._platform.build_info()
    if info.vendor != "hygon" or not info.native_hosts:
        pytest.skip("requires a Hygon Native Host wheel")
    require_ops("Float", op)

    source = values(shape)
    target = source.to(DEVICE)
    pad = getattr(torch.ops.aten, op).default
    hits = torch.ops.flagos.native_source_typed_hits
    before = hits("aten::" + op)
    with torch.no_grad():
        actual = pad(target, padding)

    assert hits("aten::" + op) == before + 1
    assert_exact(actual, pad(source, padding))


def test_scalar_factory_writes_a_rank_zero_tensor(require_ops):
    require_ops("Float", "scalar_tensor")
    actual = torch.scalar_tensor(3.125, dtype=FP32, device=DEVICE)
    assert_exact(actual, torch.scalar_tensor(3.125, dtype=FP32))


def test_argmax_preserves_first_tie_across_blocks(require_ops):
    require_ops("Float", "argmax")
    cpu = values((2, 2053))
    cpu[0, [17, 1537]] = 9
    cpu[1, -1] = 9
    assert_exact(cpu.to(DEVICE).argmax(-1), cpu.argmax(-1))


def test_where_scalar_branch_preserves_gradient(require_ops):
    require_ops("BFloat16", "where.self", "fill_.Scalar", "sum.dim_IntList")
    cpu_mask = torch.arange(37) % 2 == 0
    host = torch.tensor(0, dtype=BF16).requires_grad_()
    value = host.detach().to(DEVICE).requires_grad_()
    fill = torch.finfo(BF16).min
    actual = torch.where(cpu_mask.to(DEVICE), value, fill)
    expected = torch.where(cpu_mask, host, fill)
    assert_exact(actual, expected)
    (gradient,) = torch.autograd.grad(
        actual, value, torch.ones(37, dtype=BF16).to(DEVICE)
    )
    assert gradient.item() == cpu_mask.sum().item()


@pytest.mark.parametrize(
    "index",
    [[2, 0], [True, False, True, False], [False] * 4],
    ids=["integer", "boolean", "empty-boolean"],
)
def test_advanced_index_accepts_cpu_indices(index, require_ops):
    # ATen also implements the functional call via a registered out kernel.
    if not torch._C._dispatch_has_kernel_for_dispatch_key(
        "aten::index.Tensor_out", "PrivateUse1"
    ):
        require_ops("Float", "index.Tensor")
    host = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    device = host.to(DEVICE)
    index = torch.tensor(index)
    assert_exact(device[:, index], host[:, index])


@pytest.mark.parametrize("separated", [False, True])
def test_advanced_indexing_broadcasts_adjacent_and_separated_indices(
    require_ops, separated
):
    require_ops("Float", "index.Tensor")
    cpu = values((4, 5, 6))
    row, col = torch.tensor([[1], [3]]), torch.tensor([0, -1, 2])

    def apply(value, indices):
        i, j = indices
        if separated:
            return value.transpose(0, 1)[i, :, j]
        return value[:, i, j]

    assert_exact(
        apply(cpu.to(DEVICE), (row.to(DEVICE), col.to(DEVICE))), apply(cpu, (row, col))
    )


def test_masked_scatter_inplace_updates_a_strided_view(require_ops):
    require_ops("BFloat16", "masked_scatter_")
    base = torch.arange(30, dtype=BF16).reshape(6, 5)
    mask = torch.tensor([[True, False, False], [False, True, True]])
    source = torch.arange(20, dtype=BF16).reshape(4, 5)

    def apply(device):
        value = base.to(device, copy=True)
        view = value[:, 1:4].T
        source_view = source.to(device).T[:, 1:3]
        broadcast_mask = mask.to(device).T[:, :1]
        assert view.masked_scatter_(broadcast_mask, source_view) is view
        return value

    assert_exact(apply(DEVICE), apply("cpu"))


def test_masked_scatter_inplace_rejects_an_undersized_source(require_ops):
    require_ops("BFloat16", "masked_scatter_")
    value = torch.zeros((2, 3), dtype=BF16, device=DEVICE)
    mask = torch.tensor([[True, False, True]]).to(DEVICE)
    source = torch.ones(3, dtype=BF16, device=DEVICE)
    with pytest.raises(RuntimeError, match="Number of elements of source"):
        value.masked_scatter_(mask, source)


def test_fp32_to_bf16_preserves_subnormals_and_rounds_ties():
    bits = torch.tensor(
        [0x00008000, 0x00018000, 0x3F808000, 0x3F818000, -(1 << 31), 0x7F800000],
        dtype=torch.int32,
    )
    cpu = bits.view(FP32)
    actual = cpu.to(DEVICE).to(BF16).cpu()
    assert torch.equal(actual.view(torch.int16), cpu.to(BF16).view(torch.int16))


def test_bf16_to_fp32_preserves_finite_bit_patterns():
    bits = torch.arange(1 << 16).to(torch.int16)
    cpu = bits[(bits & 0x7F80) != 0x7F80].view(BF16)
    actual = cpu.to(DEVICE).float().cpu()
    assert torch.equal(actual.view(torch.int32), cpu.float().view(torch.int32))


@pytest.mark.parametrize("layout,dtype", [("offset", torch.int64), ("expanded", BF16)])
def test_contiguous_clone_keeps_values_and_owns_storage(layout, dtype):
    cpu = torch.arange(37, dtype=dtype).reshape(1, -1)

    def view(value):
        return value[:, 5:] if layout == "offset" else value.expand(4, -1)

    source = view(cpu.to(DEVICE))
    actual = source.clone(memory_format=torch.contiguous_format)
    assert actual.is_contiguous()
    assert actual.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()
    assert_exact(actual, view(cpu).clone(memory_format=torch.contiguous_format))


def test_eager_events_and_blocking_scalar_read_order_work(require_ops):
    require_ops("BFloat16", "mul.Tensor", "sum.dim_IntList")
    producer = torch.Stream(device=DEVICE)
    consumer = torch.Stream(device=DEVICE)
    cpu = torch.arange(32, dtype=BF16)
    with producer:
        result = cpu.to(DEVICE)
        for _ in range(513):
            result = result * -1
        event = producer.record_event()
    with consumer:
        consumer.wait_event(event)
        found = result * -1
        assert found.sum(dim=0).item() == cpu.sum(dim=0).item()
    assert_exact(found, cpu)


@pytest.mark.parametrize("use_side_stream", [False, True])
def test_queued_ops_keep_view_storage_alive(require_ops, use_side_stream):
    require_ops("Float", "add.Tensor", "neg")
    cpu = values((16, 8))
    stream = (
        torch.Stream(device=DEVICE)
        if use_side_stream
        else torch.accelerator.current_stream(DEVICE)
    )
    results = []
    with stream:
        source = cpu.to(DEVICE)
        for index in range(12):
            temp = source + index
            view = torch.ops.aten._unsafe_view.default(temp, [8, 16])
            results.append(view.neg())
            del temp, view
            torch.empty_like(source).copy_(source)
    stream.synchronize()
    for index, output in enumerate(results):
        assert_exact(output, -(cpu + index).reshape(8, 16))


@pytest.mark.skipif(
    torch_fl._platform.build_info().vendor != "hygon",
    reason="Checks the Hygon FP64 infinity classification route",
)
@pytest.mark.parametrize(
    "view",
    [
        pytest.param(lambda t: t[1], id="dense"),
        pytest.param(lambda t: t[1].T, id="transposed"),
        pytest.param(lambda t: t[..., 1], id="offset-strided"),
        pytest.param(lambda t: t[1, 1:2].expand(3, -1), id="expanded"),
        pytest.param(lambda t: t[1, 1, 0], id="scalar"),
        pytest.param(lambda t: t[1, :0], id="empty"),
        pytest.param(lambda t: torch._neg_view(t[1]), id="lazy-negative"),
    ],
)
def test_hygon_isinf_preserves_fp64_classification(view):
    largest = torch.finfo(torch.float64).max
    special = torch.tensor(
        [
            float("inf"),
            -float("inf"),
            float("nan"),
            -0.0,
            1e100,
            -1e100,
            largest,
            -largest,
        ],
        dtype=torch.float64,
    )
    # The low mantissa bits distinguish these NaNs from infinity.
    payloads = torch.tensor(
        [0x7FF0000000000001, -0x000FFFFFFFFFFFFF], dtype=torch.int64
    ).view(torch.float64)
    values = torch.cat((special, payloads, torch.zeros(2, dtype=torch.float64)))
    host = values.reshape(1, 3, 4).repeat(2, 1, 1)
    expected = torch.isinf(view(host))
    actual = torch.isinf(view(host.to(DEVICE)))
    assert actual.stride() == expected.stride()
    assert_exact(actual, expected)


def test_fp64_exp_keeps_native_host_device_precision(require_ops):
    hosts = torch_fl.native_host._hosts
    if hosts is None or "torch_fl.compat.flaggems.exponential" not in hosts.modules:
        pytest.skip("The installed wheel has no FP64 FlagGems exponential host")
    require_ops("Double", "exp", "exp_", "exp.out")

    cpu = torch.tensor([0.3, 90.0, 700.0, -705.0], dtype=torch.float64)
    source = cpu.to(DEVICE)
    output = torch.empty_like(source)
    expected = cpu.exp()

    results = [source.exp(), source.clone().exp_(), torch.exp(source, out=output)]
    for result in results:
        assert result.device == DEVICE
        torch.testing.assert_close(result.cpu(), expected, rtol=2e-12, atol=0)


@pytest.mark.parametrize("value", [5.000001, -0.0, 2.0**-250, 2.0**250, float("nan")])
@pytest.mark.parametrize("source", ["scalar", "cpu-tensor", "device-tensor"])
def test_hygon_fill_preserves_float64_bits(require_ops, source, value):
    if torch_fl._platform.build_info().vendor != "hygon":
        pytest.skip("Requires the Hygon FlagGems fill kernel")
    overload = "Scalar" if source == "scalar" else "Tensor"
    require_ops("Double", f"fill_.{overload}")
    fill = getattr(torch.ops.aten.fill_, overload)
    expected = torch.arange(24, dtype=torch.float64).reshape(4, 6)
    actual = expected.to(DEVICE)
    target = actual[1::2, 1::2]
    host_value = (
        value if source == "scalar" else torch.tensor(value, dtype=torch.float64)
    )
    device_value = host_value.to(DEVICE) if source == "device-tensor" else host_value

    fill(expected[1::2, 1::2], host_value)

    assert fill(target, device_value) is target
    assert target.device == DEVICE
    assert target.dtype == torch.float64
    torch.testing.assert_close(
        actual.cpu().view(torch.int64), expected.view(torch.int64), rtol=0, atol=0
    )


@pytest.mark.skipif(
    torch_fl._platform.build_info().vendor != "biren",
    reason="Checks the lifetime of Biren SUPA guard streams",
)
def test_biren_stream_pool_wraps_without_releasing_borrowed_handles():
    original = torch.flagos.current_stream(DEVICE)
    default = torch.flagos.default_stream(DEVICE)
    streams = [torch.flagos.Stream(device=DEVICE) for _ in range(65)]
    ids = [s.stream_id for s in streams]
    assert len(set(ids[:32])) == 32
    assert ids[32:] == ids[:-32]
    assert default.stream_id not in ids
    with torch.flagos.stream(streams[0]):
        data = torch.arange(8).to(DEVICE)
    with torch.flagos.stream(streams[-1]):
        assert torch.equal(data.cpu(), torch.arange(8))
    assert torch.flagos.current_stream(DEVICE).stream_id == original.stream_id


_FLOATING_ROUTES = [(FP32, "Float"), (torch.float16, "Half"), (BF16, "BFloat16")]


@pytest.mark.parametrize("dtype,route", _FLOATING_ROUTES)
@pytest.mark.parametrize("layout", ["negative", "empty", "singleton", "transposed"])
def test_neg_preserves_input(require_ops, layout, dtype, route):
    require_ops(route, "neg")
    sources = {
        "negative": -values((5, 7)),
        "empty": torch.empty((0, 7)),
        "singleton": torch.tensor([3.5]),
        "transposed": values((5, 7)).transpose(0, 1),
    }
    cpu = sources[layout].to(dtype)
    source = cpu.to(DEVICE)
    actual = source.neg()
    assert actual is not source
    if cpu.numel():
        assert actual.data_ptr() != source.data_ptr()
    assert_exact(actual, cpu.neg())
    assert_exact(source, cpu)


@pytest.mark.parametrize("dtype,route", _FLOATING_ROUTES)
@pytest.mark.parametrize(
    "op,left,right,transpose",
    [
        ("mm", (5, 7), (7, 3), False),
        ("mm", (5, 7), (3, 7), True),
        ("mm", (5, 0), (0, 3), False),
        ("mm", (0, 7), (7, 3), False),
        ("bmm", (2, 5, 7), (2, 7, 3), False),
        ("bmm", (2, 5, 7), (2, 3, 7), True),
        ("bmm", (2, 5, 0), (2, 0, 3), False),
        ("bmm", (0, 5, 7), (0, 7, 3), False),
    ],
)
def test_matrix_product(require_ops, op, left, right, transpose, dtype, route):
    require_ops(route, op)
    lhs, rhs = values(left, dtype), values(right, dtype)
    if transpose:
        rhs = rhs.transpose(-2, -1)
    apply = getattr(torch, op)
    x, y = (t.to(DEVICE).requires_grad_() for t in (lhs, rhs))
    actual = apply(x, y)
    assert_exact(actual, apply(lhs, rhs))
    assert_exact(x.detach(), lhs)
    assert_exact(y.detach(), rhs)
    if lhs.numel() and rhs.numel():
        grad = values(actual.shape, dtype)
        dx, dy = torch.autograd.grad(actual, (x, y), grad.to(DEVICE))
        assert_exact(dx, apply(grad, rhs.transpose(-2, -1)))
        assert_exact(dy, apply(lhs.transpose(-2, -1), grad))


@pytest.mark.parametrize("dtype,route", _FLOATING_ROUTES)
@pytest.mark.parametrize("k,beta", [(7, 0.25), (0, -0.5), (7, 0.0), (0, 0.0)])
def test_addmm_scaled_bias(require_ops, dtype, route, k, beta):
    require_ops(route, "addmm")
    lhs = values((k, 5), dtype).t()
    rhs = values((3, k), dtype).t()
    bias = values((3,), dtype)
    if not beta:
        bias.fill_(float("nan"))
    inputs = [value.to(DEVICE) for value in (bias, lhs, rhs)]
    actual = torch.addmm(*inputs, alpha=-0.5, beta=beta)
    expected = torch.addmm(bias, lhs, rhs, alpha=-0.5, beta=beta)
    assert_exact(actual, expected)
    torch.testing.assert_close(inputs[0].cpu(), bias, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype,route", _FLOATING_ROUTES)
@pytest.mark.parametrize("op", ["add", "mul"])
def test_pointwise_broadcast_and_host_scalar(routes, require_ops, dtype, route, op):
    require_ops(route, op + ".Tensor")
    cpu = values((7, 5), dtype).t()
    column = values((5, 1), dtype)
    x = cpu.to(DEVICE)
    apply = getattr(torch, op)
    assert_exact(apply(x, column.to(DEVICE)), apply(cpu, column))
    # A Python number can select the wrapped Tensor path even when the wheel
    # provides a separate Scalar kernel. Exercise the declared overload.
    scalar = (
        getattr(torch.ops.aten, op).Scalar
        if routes(route).get(op + ".Scalar", "none") != "none"
        else apply
    )
    assert_exact(scalar(x, 0.25), scalar(cpu, 0.25))
    assert_exact(x, cpu)


_FORWARD_TOLERANCES = {
    FP32: (2e-5, 3e-6),
    torch.float16: (2e-3, 1e-3),
    BF16: (1.6e-2, 3e-3),
}


@pytest.mark.parametrize("dtype,route", _FLOATING_ROUTES)
@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("strided", [False, True])
def test_softmax_forward_matches_cpu(require_ops, dtype, route, dim, strided):
    require_ops(route, "_softmax")
    cpu = values((2, 3, 4, 5), dtype)
    if strided:
        cpu = cpu.transpose(1, 2)
    expected = F.softmax(cpu, dim=dim)
    actual = F.softmax(cpu.to(DEVICE), dim=dim)
    assert actual.device == DEVICE
    assert actual.dtype == dtype
    assert actual.shape == expected.shape
    rtol, atol = _FORWARD_TOLERANCES[dtype]
    torch.testing.assert_close(
        actual.cpu(), expected, rtol=rtol, atol=atol, equal_nan=True
    )


def test_fp32_long_softmax_matches_double_reference(require_ops):
    require_ops("Float", "_softmax")
    cpu = torch.zeros((2, 131072), dtype=FP32)
    cpu[0, 0] = cpu[1, -1] = 17
    reference = F.softmax(cpu.double(), dim=-1)
    result = F.softmax(cpu.to(DEVICE), dim=-1)
    assert result.device == DEVICE
    assert result.dtype == FP32
    actual = result.cpu()
    torch.testing.assert_close(actual, reference.float(), rtol=1e-4, atol=1e-8)
    torch.testing.assert_close(actual[0], actual[1].flip(0), rtol=1e-4, atol=1e-8)
    torch.testing.assert_close(
        actual.sum(-1, dtype=torch.float64),
        reference.sum(-1),
        rtol=1e-4,
        atol=1e-6,
    )


@pytest.mark.parametrize("dtype,route", _FLOATING_ROUTES)
@pytest.mark.parametrize("approximate", ["none", "tanh"])
@pytest.mark.parametrize("strided", [False, True])
def test_gelu_forward_matches_cpu(require_ops, dtype, route, approximate, strided):
    require_ops(route, "gelu")
    cpu = values((7, 5), dtype)
    if strided:
        cpu = cpu.t()
    expected = F.gelu(cpu, approximate=approximate)
    actual = F.gelu(cpu.to(DEVICE), approximate=approximate)
    assert actual.device == DEVICE
    assert actual.dtype == dtype
    assert actual.shape == expected.shape
    rtol, atol = _FORWARD_TOLERANCES[dtype]
    torch.testing.assert_close(
        actual.cpu(), expected, rtol=rtol, atol=atol, equal_nan=True
    )


@pytest.mark.parametrize("dtype,route", _FLOATING_ROUTES)
@pytest.mark.parametrize(
    "shape,normalized_shape,affine,strided",
    [
        ((2, 3, 4), (4,), "none", False),
        ((2, 3, 4), (4,), "weight", True),
        ((2, 3, 4), (4,), "bias", True),
        ((2, 3, 4), (3, 4), "both", False),
        ((2, 3, 4), (3, 4), "both", True),
    ],
    ids=[
        "no-affine",
        "weight",
        "bias",
        "non-last-dims",
        "non-last-dims-strided",
    ],
)
def test_native_layer_norm_matches_cpu(
    require_ops, dtype, route, shape, normalized_shape, affine, strided
):
    require_ops(route, "native_layer_norm")
    backing = values((*shape[:-1], shape[-1] * 2) if strided else shape, dtype)
    cpu, source = backing, backing.to(DEVICE)
    if strided:
        cpu, source = cpu[..., ::2], source[..., ::2]
        assert not source.is_contiguous()
    weight = (
        values(normalized_shape, dtype) + 0.75 if affine in {"weight", "both"} else None
    )
    bias = (
        values(normalized_shape, dtype) - 0.25 if affine in {"bias", "both"} else None
    )
    expected = torch.native_layer_norm(cpu, normalized_shape, weight, bias, 1e-5)
    actual = torch.native_layer_norm(
        source,
        normalized_shape,
        weight.to(DEVICE) if weight is not None else None,
        bias.to(DEVICE) if bias is not None else None,
        1e-5,
    )

    for result, reference in zip(actual, expected, strict=True):
        assert result.device == DEVICE
        rtol, atol = _FORWARD_TOLERANCES[reference.dtype]
        torch.testing.assert_close(
            result.cpu(), reference, rtol=rtol, atol=atol, equal_nan=True
        )


_ACTIVATION_ROUTES = [
    pytest.param("sigmoid", torch.sigmoid, id="sigmoid"),
    pytest.param("tanh", torch.tanh, id="tanh"),
    pytest.param("silu", F.silu, id="silu"),
]


def _activation_views(cpu, layout):
    source = cpu.to(DEVICE)
    if layout == "transposed":
        cpu, source = cpu.transpose(0, 1), source.transpose(0, 1)
    elif layout == "sliced":
        cpu, source = cpu[:, 1::2, ::2], source[:, 1::2, ::2]
    else:
        return cpu[:, :0], source[:, :0]
    assert not source.is_contiguous()
    return cpu, source


@pytest.mark.parametrize("dtype,route", _FLOATING_ROUTES)
@pytest.mark.parametrize("name,activation", _ACTIVATION_ROUTES)
@pytest.mark.parametrize("layout", ["transposed", "sliced", "empty"])
def test_activation_preserves_values_and_input(
    require_ops, dtype, route, name, activation, layout
):
    require_ops(route, name)
    cpu, source = _activation_views(values((2, 6, 9), dtype) * 8, layout)
    expected = activation(cpu)
    actual = activation(source)

    assert actual.device == DEVICE
    assert actual.dtype == expected.dtype == dtype
    assert actual.shape == expected.shape
    rtol, atol = _FORWARD_TOLERANCES[dtype]
    torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
    assert_exact(source, cpu)


@pytest.mark.parametrize("dtype,route", _FLOATING_ROUTES)
@pytest.mark.parametrize("name,activation", _ACTIVATION_ROUTES)
@pytest.mark.parametrize("layout", ["transposed", "sliced", "empty"])
def test_activation_backward_preserves_values_and_inputs(
    require_ops, dtype, route, name, activation, layout
):
    require_ops(route, name + "_backward")
    cpu = values((2, 6, 9), dtype) * 8
    # SiLU saves the input. Sigmoid and tanh save the forward result.
    cpu_saved, saved = _activation_views(
        cpu if name == "silu" else activation(cpu), layout
    )
    cpu_grad, grad = _activation_views(values(cpu.shape, dtype) + 0.25, layout)
    op = getattr(torch.ops.aten, name + "_backward").default
    expected = op(cpu_grad, cpu_saved)
    actual = op(grad, saved)

    assert actual.device == DEVICE
    assert actual.dtype == expected.dtype == dtype
    assert actual.shape == expected.shape
    rtol, atol = _FORWARD_TOLERANCES[dtype]
    torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
    assert_exact(grad, cpu_grad)
    assert_exact(saved, cpu_saved)


@pytest.mark.parametrize("dtype,route", _FLOATING_ROUTES)
@pytest.mark.parametrize("name,activation", _ACTIVATION_ROUTES)
def test_activation_gradient_matches_cpu(require_ops, dtype, route, name, activation):
    require_ops(route, name, name + "_backward")
    # Cover rounding of the device's saved forward result near saturation.
    indices = torch.arange(17 * 33).reshape(17, 33)
    cpu = ((indices % 141) / 9 - 8).to(dtype).requires_grad_()
    source = cpu.detach().to(DEVICE).requires_grad_()
    upstream = ((indices % 19 - 9) / 8).to(dtype)
    (expected,) = torch.autograd.grad(activation(cpu), cpu, upstream)
    (actual,) = torch.autograd.grad(activation(source), source, upstream.to(DEVICE))

    assert actual.device == DEVICE
    assert actual.dtype == expected.dtype == dtype
    assert actual.shape == expected.shape
    rtol, atol = _FORWARD_TOLERANCES[dtype]
    torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
