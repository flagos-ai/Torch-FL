# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import torch_fl


def _supports_fp8_scaled_mm():
    capability = getattr(torch.ops.flagos, "_has_software_scaled_mm", None)
    return capability is not None and capability()


@pytest.mark.anyplatform
def test_fp8_scaled_mm_validates_out_before_resize():
    device = torch.device("flagos:0")
    raw = torch.zeros((2, 4), dtype=torch.uint8, device=device)
    a = raw.view(torch.float8_e4m3fn)
    b = a.t()
    scale = torch.tensor(1.0, device=device)
    out = torch.empty(1, device=device, dtype=torch.float32)
    original = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        if not _supports_fp8_scaled_mm():
            with pytest.raises(RuntimeError, match=r"CPU fallback.*_scaled_mm"):
                torch.ops.aten._scaled_mm.out(a, b, scale, scale, out=out)
            assert out.shape == (1,)
            return
        op = torch.ops.aten._scaled_mm.out
        with pytest.raises(RuntimeError, match="per-tensor FP32 scales"):
            op(a, b, out.expand(2), scale, out=out)
        with pytest.raises(RuntimeError, match="out must match out_dtype"):
            op(a, b, scale, scale, out_dtype=torch.float16, out=out)
        with pytest.raises(RuntimeError, match="must not overlap an input"):
            op(a, b, scale, scale, out=a)
        with pytest.raises(RuntimeError, match="non-overlapping layout"):
            op(a, b, scale, scale, out=out.expand(2, 2))
        assert out.shape == (1,)
        assert op(a, b, scale, scale, out=out) is out
        assert out.shape == (2, 2)
        torch.testing.assert_close(out.cpu(), torch.zeros(2, 2), rtol=0, atol=0)
    finally:
        torch.ops.flagos.strict_host_routes(not original)


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "out_dtype,shape",
    [
        (None, (33, 96, 48)),
        (torch.float16, (33, 96, 48)),
        (torch.bfloat16, (33, 96, 48)),
        (torch.float32, (33, 96, 48)),
        (torch.float32, (128, 512, 256)),
        (None, (1, 0, 16)),
        (torch.bfloat16, (16, 0, 16)),
    ],
)
def test_tensorwise_fp8_scaled_mm(out_dtype, shape):
    m, k, n = shape
    dtype = torch.float8_e4m3fn
    a = ((torch.arange(m * k).reshape(m, k) % 9 - 4) / 4).to(dtype)
    b = ((torch.arange(n * k).reshape(n, k) % 13 - 6) / 4).to(dtype).t()
    scale_a = torch.tensor(0.5 if k else float("inf"))
    scale_b = torch.tensor(0.25)
    bias = (
        (torch.arange(n, dtype=torch.float32) / 16).to(out_dtype)
        if out_dtype in (torch.float16, torch.bfloat16)
        else None
    )
    # These dyadic fixtures have exactly representable FP32 sums, including
    # after scaling and adding bias. The oracle also runs on CPUs without FP8 GEMM.
    expected = a.float() @ b.float()
    # CUDA returns the zero result before applying either epilogue operation.
    if k:
        expected *= scale_a * scale_b
        if bias is not None:
            expected += bias.float()
    expected = expected.to(out_dtype or dtype)

    device = torch.device("flagos:0")
    left = a.view(torch.uint8).to(device).view(dtype)
    right = b.t().view(torch.uint8).to(device).t().view(dtype)
    assert left.untyped_storage().nbytes() == m * k
    assert right.untyped_storage().nbytes() == n * k
    scale_a, scale_b = scale_a.to(device), scale_b.to(device)
    if bias is not None:
        bias = bias.to(device)
    originally_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        if not _supports_fp8_scaled_mm():
            with pytest.raises(RuntimeError, match=r"CPU fallback.*_scaled_mm"):
                torch._scaled_mm(
                    left, right, scale_a, scale_b, bias=bias, out_dtype=out_dtype
                )
            return
        out = torch.empty((n, m), dtype=expected.dtype, device=device).t()
        result = torch._scaled_mm(
            left, right, scale_a, scale_b, bias=bias, out_dtype=out_dtype
        )
        # Warm up the same out variant before observing allocator peaks.
        assert (
            torch.ops.aten._scaled_mm.out(
                left, right, scale_a, scale_b, bias=bias, out=out
            )
            is out
        )
        torch_fl.flagos.synchronize(device)
        original = torch_fl.flagos.memory_stats()["allocated_bytes"]
        torch_fl.flagos.reset_peak_memory_stats()
        assert (
            torch.ops.aten._scaled_mm.out(
                left, right, scale_a, scale_b, bias=bias, out=out
            )
            is out
        )
        torch_fl.flagos.synchronize(device)
        peak = torch_fl.flagos.memory_stats()["peak_allocated_bytes"]
    finally:
        torch.ops.flagos.strict_host_routes(not originally_allowed)

    assert result.device == out.device == device
    assert result.dtype == out.dtype == expected.dtype
    assert peak == original
    for value in (result, out):
        if value.dtype == dtype:
            torch.testing.assert_close(
                value.view(torch.uint8).cpu(),
                expected.view(torch.uint8),
                atol=0,
                rtol=0,
            )
        else:
            torch.testing.assert_close(value.cpu(), expected, atol=0, rtol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "m,k,n", [(1, 19, 256), (33, 33, 256), (256, 17, 17), (17, 0, 9)]
)
def test_fp8_scaled_mm_packed_codes_and_masked_tiles(m, k, n):
    dtype = torch.float8_e4m3fn
    device = torch.device("flagos:0")
    # Select alternate bytes to exercise strided K and include both signed
    # zeros, every FP8 subnormal, both NaN codes, and the finite extrema.
    left = torch.zeros((m, 2 * k), dtype=torch.uint8)
    right = torch.zeros((n, 2 * k), dtype=torch.uint8)
    if k:
        left[:, 0] = torch.arange(m, dtype=torch.int32).byte() if m == 256 else 0x38
        right[:, 0] = torch.arange(n, dtype=torch.int32).byte() if n == 256 else 0x38
        if m > 1 and n == 256:
            left[0, 0] = 0x01
            left[1, 0] = 0x7E
        if m == 256:
            right[0, 0] = 0x01
            right[1, 0] = 0x7E
    expected = left[:, ::2].view(dtype).float() @ right[:, ::2].view(dtype).float().t()
    a = left.to(device)[:, ::2].view(dtype)
    b = right.to(device)[:, ::2].view(dtype).t()
    scale = torch.tensor(1.0, device=device)
    originally_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        if not _supports_fp8_scaled_mm():
            with pytest.raises(RuntimeError, match=r"CPU fallback.*_scaled_mm"):
                torch._scaled_mm(a, b, scale, scale, out_dtype=torch.float32)
            return
        actual = torch._scaled_mm(a, b, scale, scale, out_dtype=torch.float32)
    finally:
        torch.ops.flagos.strict_host_routes(not originally_allowed)
    assert actual.device == device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.anyplatform
def test_dense_fp8_gemv_to_bf16():
    dtype = torch.float8_e4m3fn
    host_a = torch.zeros((1, 4096), dtype=torch.uint8)
    host_b = torch.zeros((4096, 4096), dtype=torch.uint8)
    host_a[0, 0] = 0x38
    host_b[:, 0] = torch.arange(4096, dtype=torch.int32).to(torch.uint8)
    expected = host_b[:, 0].view(dtype).float().bfloat16().reshape(1, -1)

    device = torch.device("flagos:0")
    a = host_a.to(device).view(dtype)
    b = host_b.to(device).view(dtype).t()
    assert a.untyped_storage().nbytes() == host_a.numel()
    assert b.untyped_storage().nbytes() == host_b.numel()
    scale = torch.tensor(1.0).to(device)
    out = torch.empty((1, 4096), dtype=torch.bfloat16, device=device)
    originally_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        if not _supports_fp8_scaled_mm():
            with pytest.raises(RuntimeError, match=r"CPU fallback.*_scaled_mm"):
                torch._scaled_mm(a, b, scale, scale, out_dtype=out.dtype)
            return
        result = torch._scaled_mm(a, b, scale, scale, out_dtype=out.dtype)
        assert torch._scaled_mm(a, b, scale, scale, out=out) is out
    finally:
        torch.ops.flagos.strict_host_routes(not originally_allowed)
    for value in (result, out):
        assert value.device == device and value.dtype == expected.dtype
        torch.testing.assert_close(
            value.cpu(), expected, atol=0, rtol=0, equal_nan=True
        )


@pytest.mark.anyplatform
def test_tensorwise_fp8_output_saturates():
    dtype = torch.float8_e4m3fn
    device = torch.device("flagos:0")
    a = torch.zeros((1, 16), dtype=torch.float32)
    b = torch.zeros((16, 16), dtype=torch.float32)
    a[0, :2] = 1
    b[0, :2] = 448
    b[1, :2] = -448
    left = a.to(dtype).view(torch.uint8).to(device).view(dtype)
    right = b.to(dtype).view(torch.uint8).to(device).t().view(dtype)
    scale = torch.tensor(1.0, dtype=torch.float32, device=device)
    assert left.untyped_storage().nbytes() == 16
    assert right.untyped_storage().nbytes() == 256

    originally_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        if not _supports_fp8_scaled_mm():
            with pytest.raises(RuntimeError, match=r"CPU fallback.*_scaled_mm"):
                torch._scaled_mm(left, right, scale, scale)
            return
        result = torch._scaled_mm(left, right, scale, scale)
    finally:
        torch.ops.flagos.strict_host_routes(not originally_allowed)

    assert result.device == device
    assert result.dtype == dtype
    expected = torch.zeros((1, 16), dtype=torch.uint8)
    # Native CUDA returns the signed E4M3FN maximum for both overflows.
    expected[0, :2] = torch.tensor([0x7E, 0xFE], dtype=torch.uint8)
    torch.testing.assert_close(result.view(torch.uint8).cpu(), expected, atol=0, rtol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("batched", [False, True])
def test_fp4_rhs_expands_along_packed_k(batched):
    # The nibbles in 0x42 are [1, 2]. Each RHS column has a distinct pair.
    raw_a = torch.tensor([[0x42]], dtype=torch.uint8)
    raw_b = torch.tensor([[0x21, 0x43, 0x65]], dtype=torch.uint8)
    expected = torch.tensor([[2.5, 5.5, 11.0]], dtype=torch.bfloat16)
    matmul = torch.mm
    if batched:
        raw_a = raw_a.unsqueeze(0)
        raw_b = raw_b.unsqueeze(0)
        expected = expected.unsqueeze(0)
        matmul = torch.bmm
    device = torch.device("flagos:0")
    a_bytes, b_bytes = raw_a.to(device), raw_b.to(device)
    a = a_bytes.view(torch.float4_e2m1fn_x2)
    b = b_bytes.view(torch.float4_e2m1fn_x2)
    assert a.untyped_storage().nbytes() == raw_a.numel()
    assert b.untyped_storage().nbytes() == raw_b.numel()
    assert a.data_ptr() == a_bytes.data_ptr()
    assert b.data_ptr() == b_bytes.data_ptr()
    if getattr(torch.ops.flagos, "_has_software_scaled_mm", None) is not None:
        result = matmul(a, b)
        assert result.device == device
        torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)
