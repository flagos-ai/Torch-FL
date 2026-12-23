# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import torch
import torch.nn.functional as F
import torch_fl  # noqa: F401
from torch_fl._platform import build_info, detect_platform
from torch_fl.native_host import enqueue_origins


pytestmark = [
    pytest.mark.skipif(
        detect_platform() != "cuda", reason="requires NVIDIA's strict GPU routes"
    ),
    pytest.mark.flaggems_python,
]


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
@pytest.mark.parametrize("width", [32, 37, 4096])
@pytest.mark.parametrize("dim", [0, -2])
def test_native_index_fill_rows(width, dim):
    source = (torch.arange(11 * width) % 97).bfloat16().reshape(11, width)
    x = source.to("flagos:0")
    for ids in ([2, -1, 2, 0, -11], []):
        idx = torch.tensor(ids, dtype=torch.int64)
        positions = idx.to(x.device)
        before = enqueue_origins()["python"]
        result = x.index_fill(dim, positions, -1.125)
        assert enqueue_origins()["python"] == before
        assert result.device == x.device and result.data_ptr() != x.data_ptr()
        assert torch.equal(result.cpu(), source.index_fill(dim, idx, -1.125))
        assert torch.equal(x.cpu(), source)


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
@pytest.mark.parametrize("n", [0, 1, 15, 16, 121, 256])
@pytest.mark.parametrize("known_size", [False, True])
def test_small_repeat_interleave(n, known_size):
    host = torch.arange(n, dtype=torch.int64) % 7
    if n == 16:
        host[3] = 63268
    ref = torch.repeat_interleave(host)
    counts = host.to("flagos:0")
    before = enqueue_origins()
    result = torch.repeat_interleave(
        counts, output_size=ref.numel() if known_size else None
    )
    assert enqueue_origins() == before
    assert result.device == counts.device and result.dtype == counts.dtype
    assert torch.equal(result.cpu(), ref)


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
def test_repeat_interleave_rejects_negative_counts():
    counts = torch.tensor([2, -1, 4], dtype=torch.int64).to("flagos:0")
    with pytest.raises(RuntimeError, match="negative"):
        torch.repeat_interleave(counts)


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float,
        torch.bfloat16,
        torch.half,
        torch.double,
        torch.long,
        torch.int,
        torch.bool,
    ],
)
def test_dense_zero_views_and_factories(dtype):
    host = torch.ones((9, 7), dtype=dtype)
    stream = torch.flagos.Stream()
    with torch.flagos.stream(stream):
        base = host.to("flagos:0")
        view = base[1:4].t()
        other = base[5:8]
        ptr = view.data_ptr()
        before = enqueue_origins()
        assert view.zero_() is view
        assert other.fill_(0.0) is other
        assert base[:0].zero_().numel() == 0
        like = torch.zeros_like(view)
        plain = torch.zeros((5, 7), device=base.device, dtype=dtype)
        assert enqueue_origins() == before
        assert view.data_ptr() == ptr and view.storage_offset() == 7
        assert like.device == plain.device == base.device
        assert like.dtype == plain.dtype == dtype
        assert like.stride() == view.stride() and like.data_ptr() != ptr
        host[1:4].zero_()
        host[5:8].zero_()
        # Check the entire allocation, including the three rows outside both views.
        assert torch.equal(base.cpu(), host)
        for x in (like, plain):
            assert not x.cpu().contiguous().view(torch.uint8).any()
        if dtype.is_floating_point:
            view.fill_(-0.0)
            assert torch.signbit(view.cpu()).all()
            view.fill_(0.0)
            assert not torch.signbit(view.cpu()).any()


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
def test_zero_factory_memory_format():
    x = torch.empty((2, 3, 4, 5), device="flagos:0")
    before = enqueue_origins()
    y = torch.zeros_like(x, dtype=torch.bfloat16, memory_format=torch.channels_last)
    z = torch.zeros_like(y, memory_format=torch.contiguous_format)
    assert enqueue_origins() == before
    assert y.dtype == z.dtype == torch.bfloat16
    assert y.is_contiguous(memory_format=torch.channels_last) and z.is_contiguous()
    for out in (y, z):
        assert not out.cpu().contiguous().view(torch.uint8).any()


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
@pytest.mark.parametrize("value", [-(2**63), -7, 0, 2**63 - 1])
def test_dense_long_fill_and_scalar_factory(value):
    stream = torch.flagos.Stream()
    with torch.flagos.stream(stream):
        dest = torch.empty((16, 737), device="flagos:0", dtype=torch.int64).t()
        ptr = dest.data_ptr()
        before = enqueue_origins()
        assert dest.fill_(value) is dest
        scalar = torch.scalar_tensor(value, dtype=dest.dtype, device=dest.device)
        assert enqueue_origins() == before
        assert dest.data_ptr() == ptr and scalar.device == dest.device
        assert scalar.dtype == dest.dtype and scalar.ndim == 0
        assert scalar.item() == value
        assert torch.equal(dest.cpu(), torch.full(dest.shape, value, dtype=dest.dtype))


def test_equal_and_mul_out_without_cpu_fallback():
    source = torch.arange(24, dtype=torch.float32).reshape(4, 6)[:, ::2]
    left = source.to("flagos:0")
    right = torch.tensor([2.0, 3.0, 4.0]).to(left.device)
    out = torch.empty((3, 4), device=left.device).transpose(0, 1)
    expected = (source * right.cpu()).to(left.device)
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        assert torch.mul(left, right, out=out) is out
        assert torch.equal(out, expected)
        assert not torch.equal(out, left)
        assert not torch.equal(out, expected.flatten())
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)


def test_float_arithmetic_accepts_cpu_scalar_tensors():
    host = torch.linspace(-2, 2, 30).reshape(5, 6)
    device = host.to("flagos:0").t()
    host = host.t()
    scale = torch.tensor(1.01)
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        results = (
            (device - scale, host - scale),
            (scale - device, scale - host),
            (device / scale, host * (1 / scale.item())),
        )
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    for actual, expected in results:
        assert actual.device == device.device
        assert actual.stride() == expected.stride()
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
def test_float_division_by_broadcast_long_without_cpu_fallback():
    base = torch.arange(-6, 6, dtype=torch.float32).reshape(4, 3)
    numerator = base.t()
    divisor = torch.tensor([[2**30 + 1], [-7], [0]], dtype=torch.long)
    left = base.to("flagos:0").t()
    right = divisor.to(left.device)
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        result = left / right
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    expected = numerator / divisor
    assert result.dtype == torch.float32
    assert result.stride() == expected.stride()
    torch.testing.assert_close(
        result.cpu(), expected, rtol=1e-6, atol=0, equal_nan=True
    )


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
def test_fp32_vector_norm_without_cpu_fallback():
    cases = (
        torch.tensor([[3.0, -4.0, 0.0], [0.0, 0.0, -0.0]]),
        torch.tensor([[1.0e20, 1.0e20]]),
        torch.tensor([[1.0, float("nan")]]),
    )
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        for source in cases:
            device = source.to("flagos:0")
            for keepdim in (False, True):
                result = torch.linalg.vector_norm(device, keepdim=keepdim)
                expected = torch.linalg.vector_norm(source, keepdim=keepdim)
                assert result.device == device.device
                torch.testing.assert_close(result.cpu(), expected, equal_nan=True)
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
@pytest.mark.parametrize("mask", [(True, True, True), (False, True, False)])
def test_layer_norm_backward_flattens_rows_without_cpu_fallback(mask):
    x = torch.linspace(-1, 1, 120).reshape(2, 3, 4, 5).transpose(0, 1)
    shape = x.shape[-2:]
    weight = torch.linspace(1, 2, 20).reshape(shape)
    bias = torch.zeros_like(weight)
    grad = torch.linspace(-2, 1, 120).reshape(x.shape)
    _, mean, rstd = torch.native_layer_norm(x, shape, weight, bias, 1e-5)
    backward = torch.ops.aten.native_layer_norm_backward
    expected = backward(grad, x, shape, mean, rstd, weight, bias, mask)
    operands = [tensor.to("flagos:0") for tensor in (grad, x, mean, rstd, weight, bias)]
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        actual = backward(*operands[:2], shape, *operands[2:], mask)
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    for result, reference in zip(actual, expected):
        if reference is None:
            assert result is None
        else:
            assert result.device.type == "flagos"
            torch.testing.assert_close(result.cpu(), reference, rtol=2e-5, atol=2e-5)


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_rowwise_nll_loss_without_cpu_fallback(dtype):
    host = torch.tensor([[-1.0, -2.0], [-3.0, -4.0], [-5.0, -6.0]], dtype=dtype)
    targets = torch.tensor([1, -100, 0])
    upstream = torch.tensor([0.5, 0.0, 1.0, 0.0, -0.25, 0.0], dtype=dtype)
    device = host.to("flagos:0").requires_grad_()
    device_targets = targets.to(device.device)
    device_grad = upstream.to(device.device)[::2]
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        actual = F.nll_loss(device, device_targets, reduction="none")
        actual.backward(device_grad)
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    expected = F.nll_loss(host.requires_grad_(), targets, reduction="none")
    expected.backward(upstream[::2])
    assert actual.device == device.device
    assert device.grad.device == device.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(device.grad.cpu(), host.grad, rtol=0, atol=0)


def test_prod_preserves_large_long_values_without_cpu_fallback():
    host = torch.tensor([[2**30 + 1, 3, 5], [2**27 + 1, 11, 17]])
    source = host.to("flagos:0")
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        result = source.prod(dim=-1, keepdim=True)
        empty = source[:, :0].prod(dim=-1)
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    torch.testing.assert_close(result.cpu(), host.prod(dim=-1, keepdim=True))
    torch.testing.assert_close(empty.cpu(), host[:, :0].prod(dim=-1))


def test_index_selection_and_advanced_indexing_without_cpu_fallback():
    host = torch.arange(60).reshape(3, 4, 5)
    source = host.to("flagos:0")
    rows = torch.tensor([[0], [-1]])
    columns = torch.tensor([[4, 0]])
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        result = source[rows.to(source.device), :, columns.to(source.device)]
        selected = source.index_select(1, torch.tensor([3, 1]).to(source.device))
        values = torch.arange(16).reshape(2, 2, 4) - 32
        source[rows.to(source.device), :, columns.to(source.device)] = values.to(
            source.device
        )
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    torch.testing.assert_close(result.cpu(), host[rows, :, columns])
    torch.testing.assert_close(
        selected.cpu(), host.index_select(1, torch.tensor([3, 1]))
    )
    host[rows, :, columns] = values
    torch.testing.assert_close(source.cpu(), host)


def test_index_copy_preserves_last_write_without_cpu_fallback():
    host = torch.arange(24, dtype=torch.bfloat16).reshape(4, 6).t()
    device = host.to("flagos:0")
    index = torch.tensor([2, 0, 2], device=device.device)
    updates = torch.arange(-18, 0, dtype=host.dtype).reshape(3, 6).t()
    out = torch.empty((4, 6), device=device.device, dtype=host.dtype).t()
    expected = host.clone()
    expected[:, 0] = updates[:, 1]
    expected[:, 2] = updates[:, 2]
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        assert (
            torch.index_copy(device, -1, index, updates.to(device.device), out=out)
            is out
        )
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    assert out.stride() == host.stride()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_small_addmm_writes_to_the_supplied_output_on_device():
    bias = torch.arange(4, dtype=torch.bfloat16)
    left = torch.arange(12, dtype=torch.bfloat16).reshape(4, 3)
    right = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    arguments = [tensor.to("flagos:0") for tensor in (bias, left, right)]
    out = torch.empty((4, 4), device="flagos:0", dtype=bias.dtype)
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        assert torch.addmm(*arguments, out=out) is out
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    torch.testing.assert_close(
        out.cpu(), torch.addmm(bias, left, right), rtol=0, atol=0
    )


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
@pytest.mark.parametrize("use_out", [False, True])
def test_fp32_addmm_with_vector_bias(use_out):
    bias = torch.arange(64, dtype=torch.float32).remainder(5)
    left = torch.arange(32 * 128, dtype=torch.float32).reshape(32, 128).remainder(7)
    right = torch.arange(128 * 64, dtype=torch.float32).reshape(128, 64).remainder(11)
    arguments = [tensor.to("flagos:0") for tensor in (bias, left, right)]
    expected = torch.addmm(bias, left, right, alpha=0.5)
    out = torch.empty(expected.shape, device="flagos:0")
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    precision = torch.backends.cuda.matmul.fp32_precision
    torch.ops.flagos.strict_host_routes(True)
    try:
        torch.backends.cuda.matmul.fp32_precision = "tf32" if use_out else "ieee"
        if use_out:
            actual = torch.addmm(*arguments, alpha=0.5, out=out)
            assert actual is out
        else:
            actual = torch.addmm(*arguments, alpha=0.5)
    finally:
        torch.backends.cuda.matmul.fp32_precision = precision
        torch.ops.flagos.strict_host_routes(not was_allowed)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
@pytest.mark.parametrize("deterministic", [False, True])
def test_bf16_silu_backward_matches_cuda_bits(deterministic):
    x = torch.tensor([-7.9375], dtype=torch.bfloat16)
    grad = torch.tensor([2.015625], dtype=torch.bfloat16)
    device_x = x.to("flagos:0")
    device_grad = grad.to("flagos:0")
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    was_deterministic = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.ops.flagos.strict_host_routes(True)
    torch.use_deterministic_algorithms(deterministic)
    try:
        actual = torch.ops.aten.silu_backward(device_grad, device_x)
    finally:
        torch.use_deterministic_algorithms(was_deterministic, warn_only=was_warn_only)
        torch.ops.flagos.strict_host_routes(not was_allowed)
    assert actual.device == device_x.device
    assert actual.dtype == torch.bfloat16
    assert actual.shape == x.shape
    assert actual.cpu().tolist() == [-0.0050048828125]


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_bf16_neg_preserves_zero_sign_bits(deterministic, noncontiguous):
    base = torch.tensor([[0.0, -0.0, 2.5], [-3.0, 0.0, -0.0]], dtype=torch.bfloat16)
    host = base.t() if noncontiguous else base
    if noncontiguous:
        assert not host.is_contiguous()
    sign_mask = torch.tensor(-32768, dtype=torch.int16)
    expected_base = (base.view(torch.int16) ^ sign_mask).view(torch.bfloat16)
    expected = expected_base.t() if noncontiguous else expected_base
    device = host.to("flagos:0")
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    was_deterministic = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.ops.flagos.strict_host_routes(True)
    torch.use_deterministic_algorithms(deterministic)
    try:
        actual = torch.neg(device)
    finally:
        torch.use_deterministic_algorithms(was_deterministic, warn_only=was_warn_only)
        torch.ops.flagos.strict_host_routes(not was_allowed)
    assert actual.device == device.device
    assert actual.dtype == torch.bfloat16
    actual_cpu = actual.cpu()
    assert torch.equal(
        actual_cpu.contiguous().view(torch.int16),
        expected.contiguous().view(torch.int16),
    )
    assert torch.equal(torch.signbit(actual_cpu), torch.signbit(expected))


def _bf16_neg_bits(raw):
    bits = raw.to(torch.int32) & 0xFFFF
    flipped = bits ^ 0x8000
    nan = (flipped & 0x7FFF) > 0x7F80
    return flipped.masked_fill(nan, 0x7FFF).to(torch.int16)


def _bf16_pointwise_probe(length, seed):
    raw = torch.arange(length, dtype=torch.int32) * 40503 + seed
    bits = (raw % 65536 - 32768).to(torch.int16)
    normal = torch.linspace(-9.0, 9.0, length, dtype=torch.bfloat16).view(torch.int16)
    bits[::2] = normal[::2]
    bits[::5] = 0
    bits[1::5] = -32768
    specials = torch.tensor(
        [
            0x0000,
            0x8000,
            0x0001,
            0x8001,
            0x3F80,
            0xBF80,
            0x7F7F,
            0xFF7F,
            0x7F80,
            0xFF80,
            0x7FC0,
            0xFFC0,
            0x7F81,
            0xFFFF,
        ],
        dtype=torch.int32,
    ).to(torch.int16)
    count = min(length, specials.numel())
    bits[:count] = specials[:count]
    return bits


def _bf16_device_pair(bits):
    padded = torch.cat((torch.zeros(1, dtype=torch.int16), bits))
    aligned = bits.to("flagos:0").view(torch.bfloat16)
    offset = padded.to("flagos:0").view(torch.bfloat16)[1:]
    return aligned, offset


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
@pytest.mark.parametrize("length", [64, 63, 2640, 2643])
def test_bf16_silu_aligned_and_offset_slice_match_bits(length):
    aligned, offset = _bf16_device_pair(_bf16_pointwise_probe(length, 0x51A))
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        expected = torch.ops.aten.silu(aligned)
        actual = torch.ops.aten.silu(offset)
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    assert actual.device == offset.device
    assert actual.dtype == torch.bfloat16
    assert actual.shape == aligned.shape
    assert torch.equal(
        actual.cpu().contiguous().view(torch.int16),
        expected.cpu().contiguous().view(torch.int16),
    )


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
@pytest.mark.parametrize("length", [64, 63, 2640, 2643])
def test_bf16_silu_backward_aligned_and_offset_slice_match_bits(length):
    x_aligned, x_offset = _bf16_device_pair(_bf16_pointwise_probe(length, 0x51B))
    grad_aligned, grad_offset = _bf16_device_pair(_bf16_pointwise_probe(length, 0x51C))
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        expected = torch.ops.aten.silu_backward(grad_aligned, x_aligned)
        actual = torch.ops.aten.silu_backward(grad_offset, x_offset)
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    assert actual.device == x_offset.device
    assert actual.dtype == torch.bfloat16
    assert actual.shape == x_aligned.shape
    assert torch.equal(
        actual.cpu().contiguous().view(torch.int16),
        expected.cpu().contiguous().view(torch.int16),
    )


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize(("start", "width"), [(0, 64), (1, 63)])
def test_bf16_neg_padded_transposed_bits(deterministic, start, width):
    raw = _bf16_pointwise_probe(2 * 3 * 80, 0x5A17).view(2, 3, 80)
    host_bits = raw[:, :, start : start + width].transpose(0, 1)
    device = raw.to("flagos:0").view(torch.bfloat16)
    device = device[:, :, start : start + width].transpose(0, 1)
    expected = _bf16_neg_bits(host_bits).contiguous()
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    was_deterministic = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.ops.flagos.strict_host_routes(True)
    torch.use_deterministic_algorithms(deterministic)
    try:
        actual = torch.neg(device)
    finally:
        torch.use_deterministic_algorithms(was_deterministic, warn_only=was_warn_only)
        torch.ops.flagos.strict_host_routes(not was_allowed)
    assert actual.device == device.device
    assert actual.dtype == torch.bfloat16
    assert actual.shape == host_bits.shape
    assert torch.equal(actual.cpu().contiguous().view(torch.int16), expected)


def _bf16_neg_layout(layout):
    raw = torch.arange(65536, dtype=torch.int32).to(torch.int16).reshape(1024, 64)
    if layout == "contiguous":
        device = raw.to("flagos:0").view(torch.bfloat16)
    elif layout == "nonunit":
        base = torch.zeros(1024, 128, dtype=torch.int16)
        base[:, ::2] = raw
        device = base.to("flagos:0").view(torch.bfloat16)[:, ::2]
    else:
        stride = 72 if layout == "padded_aligned" else 65
        base = torch.zeros(1024, stride, dtype=torch.int16)
        base[:, :64] = raw
        device = base.to("flagos:0").view(torch.bfloat16)[:, :64]
    return raw, device


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
@pytest.mark.parametrize(
    "layout", ["contiguous", "padded_aligned", "padded_misaligned", "nonunit"]
)
def test_bf16_neg_exhaustive_encodings_match_canonical_bits(layout):
    raw, device = _bf16_neg_layout(layout)
    expected = _bf16_neg_bits(raw)
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        actual = torch.neg(device)
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    assert actual.device == device.device
    assert actual.dtype == torch.bfloat16
    assert actual.shape == raw.shape
    assert torch.equal(actual.cpu().contiguous().view(torch.int16), expected)


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
def test_fp32_addmm_with_single_output_uses_cublas():
    bias = torch.tensor([2.0])
    left = torch.arange(32 * 1024, dtype=torch.float32).reshape(32, 1024).remainder(7)
    weight = torch.arange(1024, dtype=torch.float32).reshape(1, 1024).remainder(11)
    expected = torch.addmm(bias, left, weight.t())
    arguments = [tensor.to("flagos:0") for tensor in (bias, left, weight)]
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        before = enqueue_origins()["python"]
        actual = torch.addmm(arguments[0], arguments[1], arguments[2].t())
        assert enqueue_origins()["python"] == before
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("layout", [torch.contiguous_format, torch.channels_last])
def test_nearest_exact_uses_device_indices(layout):
    host = torch.arange(30, dtype=torch.bfloat16).reshape(1, 2, 3, 5)
    host = host.contiguous(memory_format=layout)
    source = host.to("flagos:0")
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        result = F.interpolate(source, scale_factor=(2.0, 1.5), mode="nearest-exact")
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    expected = F.interpolate(host, scale_factor=(2.0, 1.5), mode="nearest-exact")
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
def test_packed_rows_and_single_gradient_buffer():
    host = torch.arange(17 * 3 * 17).reshape(17, 3, 17).bfloat16()
    rows = torch.tensor([-1, 0, 16, -17, 5, 0])
    updates = torch.randn(
        6, 3, 17, generator=torch.Generator().manual_seed(314)
    ).bfloat16()
    expected = torch.zeros_like(host)
    for row, delta in zip(rows, updates):
        expected[row] += delta
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        device = torch.device("flagos", 0)
        with torch.Stream(device=device):
            src = host.to(device).requires_grad_()
            selected = src[rows.to(device)]
            selected.backward(updates.to(device))
            assert torch.equal(selected.detach().cpu(), host[rows])
            assert torch.equal(src.grad.cpu(), expected)
            out = torch.empty_like(src.grad)
            assert torch.cat([src.grad], dim=-1, out=out) is out
            assert torch.equal(out.cpu(), expected)
            with pytest.raises(RuntimeError, match="overlap"):
                torch.cat([out], out=out)
            with pytest.raises(IndexError):
                torch.cat([src.grad], dim=3, out=out)
            for divisor in (0.123, 0.9, 1.01, -1.23):
                result = out.float() / divisor
                assert torch.equal(result.cpu(), expected.float() * (1.0 / divisor))
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
@pytest.mark.parametrize("spatial", [(9, 13), (5, 9, 13)])
@torch.no_grad()
def test_bf16_vae_convolution(spatial):
    conv = F.conv2d if len(spatial) == 2 else F.conv3d
    x = torch.ones(1, 16, *spatial, dtype=torch.bfloat16)
    weight = torch.ones(16, 16, *([3] * len(spatial)), dtype=x.dtype)
    bias = torch.arange(16).to(x.dtype)
    expected = conv(x.float(), weight.float(), bias.float(), stride=2, padding=1)
    device = torch.device("flagos", 0)
    with torch.Stream(device=device):
        actual = conv(
            x.to(device), weight.to(device), bias.to(device), stride=2, padding=1
        )
        assert torch.equal(actual.cpu(), expected.bfloat16())


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
@pytest.mark.skipif(
    os.environ.get("FLAGOS_NVIDIA_CUDNN_CONV3D") != "1",
    reason="requires the optional cuDNN benchmark build",
)
@torch.no_grad()
def test_benchmark_convolution_reclaims_cache_only_after_search():
    device = torch.device("flagos:0")
    x = torch.ones((1, 16, 3, 19, 23), dtype=torch.bfloat16, device=device)
    w = torch.ones((16, 16, 1, 1, 1), dtype=x.dtype, device=device)
    other = torch.flagos.Stream()

    def run(benchmark, deterministic):
        # A free whole segment on another stream cannot satisfy the convolution.
        with torch.flagos.stream(other):
            scratch = torch.empty(32 << 20, dtype=torch.uint8, device=device)
            del scratch
        with torch.backends.cudnn.flags(
            enabled=True, benchmark=benchmark, deterministic=deterministic
        ):
            before = torch.flagos.memory_stats()["num_device_free"]
            y = F.conv3d(x, w)
            after = torch.flagos.memory_stats()["num_device_free"]
        assert torch.equal(y.cpu(), torch.full(x.shape, 16, dtype=x.dtype))
        return after - before

    assert run(False, False) == 0
    assert run(True, True) == 0
    assert run(True, False) > 0
    assert run(True, False) == 0


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
@pytest.mark.parametrize("spatial", [(16, 24), (4, 16, 24)])
@torch.no_grad()
def test_benchmark_convolution_reuses_layout_without_reusing_input(spatial):
    conv = F.conv2d if len(spatial) == 2 else F.conv3d
    weight = torch.ones(16, 16, *([3] * len(spatial)), dtype=torch.bfloat16)
    bias = torch.arange(16, dtype=torch.bfloat16)
    with torch.Stream(device="flagos:0"):
        w, b = weight.to("flagos:0"), bias.to("flagos:0")
        for benchmark, deterministic, scale in (
            (True, False, 1),
            (True, False, -1),
            (True, True, 2),
            (False, False, -2),
        ):
            x = torch.full((1, 16, *spatial), scale, dtype=torch.bfloat16)
            expected = conv(x.float(), weight.float(), stride=2, padding=1).bfloat16()
            expected.add_(bias.view(1, -1, *([1] * len(spatial))))
            with torch.backends.cudnn.flags(
                enabled=True, benchmark=benchmark, deterministic=deterministic
            ):
                actual = conv(x.to("flagos:0"), w, b, stride=2, padding=1)
                assert torch.equal(actual.cpu(), expected)


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
@pytest.mark.parametrize("spatial", [(9, 13), (3, 9, 13)])
@torch.no_grad()
def test_benchmark_convolution_singleton_strides(spatial):
    conv = F.conv2d if len(spatial) == 2 else F.conv3d
    weight = torch.ones(16, 16, *([1] * len(spatial)), dtype=torch.bfloat16)
    with torch.Stream(device="flagos:0"):
        w = weight.to("flagos:0")
        for leading, value in ((100000, 1), (0, 2), (30000, -1)):
            x = torch.full(
                (1, 16, *spatial), value, dtype=torch.bfloat16, device="flagos:0"
            )
            if len(spatial) == 2:
                x = x.contiguous(memory_format=torch.channels_last)
            x = x.as_strided(x.shape, (leading, *x.stride()[1:]))
            with torch.backends.cudnn.flags(
                enabled=True, benchmark=True, deterministic=False
            ):
                result = conv(x, w)
            reference = torch.full((1, 16, *spatial), 16 * value, dtype=weight.dtype)
            assert torch.equal(result.cpu(), reference)


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
def test_async_assert_on_side_stream():
    device = torch.device("flagos", 0)
    with torch.Stream(device=device) as stream:
        mask = torch.ones(8, dtype=torch.bool, device=device)
        torch._assert_async(mask.all(), "conditioning mask")
        with pytest.raises(RuntimeError, match="ambiguous"):
            torch._assert_async(mask, "invalid shape")
        stream.synchronize()


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
def test_block_mask_cast_and_log_out():
    device = torch.device("flagos", 0)
    x = torch.tensor([0, 1, 2, 127, 128, 255], dtype=torch.uint8).to(device)
    assert x.view(torch.bool).to(torch.int8).cpu().tolist() == [0, 1, 1, 1, 1, 1]
    assert x.view(torch.int8).int().cpu().tolist() == [0, 1, 2, 127, -128, -1]
    values = torch.tensor([0.0, 0.5, 1.0, 2.0])
    actual = values.to(device)
    torch.log(actual, out=actual)
    torch.testing.assert_close(actual.cpu(), values.log())


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
@pytest.mark.parametrize("variant", ["broadcast", "dense", "empty", "transpose"])
def test_where_preserves_broadcast_and_float_bits(variant):
    lhs = torch.tensor([-(1 << 31), 0x7FC00009, -1, 0], dtype=torch.int32).view(
        torch.float32
    )
    mask = torch.tensor([True, True, False, False])
    rhs = torch.tensor(-2.0)
    if variant == "broadcast":
        mask = mask.reshape(1, 4, 1, 1, 1)
        lhs = lhs.expand(3, 1, 5, 3, 4)
        rhs = torch.randn(1, 4, 1, 3, 1)
    elif variant == "dense":
        rhs = lhs.flip(0)
    elif variant == "empty":
        lhs = lhs.expand(0, 4)
    else:
        lhs = lhs.repeat(9, 1).t()
        mask = mask[:, None]
    expected = torch.where(mask, lhs, rhs)
    with torch.Stream(device="flagos:0"):
        args = [x.to("flagos:0") for x in (mask, lhs, rhs)]
        before = enqueue_origins()
        result = torch.where(*args)
        assert enqueue_origins() == before
        assert result.stride() == expected.stride()
        assert torch.equal(result.cpu().view(torch.int32), expected.view(torch.int32))


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("widths", [(320, 3072, 8192), (5, 113, 7)])
def test_split_with_sizes_copy_out_on_side_stream(dtype, widths):
    host = torch.arange(8 * sum(widths)).reshape(8, -1).to(dtype)
    expected = host.split(widths, dim=1)
    with torch.flagos.device(0), torch.flagos.stream(torch.flagos.Stream()):
        src = host.to("flagos:0")
        pieces = [src.new_empty((8, width)) for width in widths]
        torch.split_with_sizes_copy(src, widths, dim=-1, out=pieces)
        for got, ref in zip(pieces, expected, strict=True):
            assert torch.equal(got.cpu(), ref)


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [5, 2048])
def test_chunk_cat_out_pads_each_tensor(out_dtype, width):
    inputs = [
        torch.arange(5 * width).reshape(5, width).bfloat16(),
        torch.arange(4 * width).reshape(2, 2, width).bfloat16(),
    ]
    expected = torch.empty(3, 4 * width, dtype=out_dtype)
    torch._chunk_cat(inputs, dim=0, num_chunks=3, out=expected)
    with torch.flagos.device(0), torch.flagos.stream(torch.flagos.Stream()):
        actual = torch.ones_like(expected, device="flagos:0")
        before = actual._version
        returned = torch._chunk_cat(
            [x.to("flagos:0") for x in inputs], dim=0, num_chunks=3, out=actual
        )
        assert returned is actual
        assert actual._version == before + 1
        assert torch.equal(actual.cpu(), expected)


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
def test_explicit_philox_normal_replay():
    gen = torch.ops.torch_fl_rng.make(0)
    gen.manual_seed(32768)
    first = torch.randn(48, 1, 30, 53, device="flagos:0", generator=gen)
    state = gen.get_state()
    assert gen.get_offset() == 4
    second = torch.randn_like(first, generator=gen)
    assert not torch.equal(first.cpu(), second.cpu())
    gen.set_state(state)
    assert torch.equal(torch.randn_like(first, generator=gen).cpu(), second.cpu())
    gen.manual_seed(32768)
    assert torch.equal(torch.randn_like(first, generator=gen).cpu(), first.cpu())


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
def test_implicit_philox_normal_replay():
    from torch_fl import _env

    if not _env.flag("FLAGOS_NVIDIA_NATIVE_RUNTIME"):
        pytest.skip("requires the NVIDIA Native Host runtime")
    for index in range(min(2, torch.flagos.device_count())):
        device = torch.device("flagos", index)
        with torch.flagos.device(device):
            saved = torch.flagos.get_rng_state(index)
            zero = torch.flagos.get_rng_state(0)
            try:
                gen = torch.ops.torch_fl_rng.make(index).manual_seed(37 + index)
                torch.flagos.set_rng_state(gen.get_state())
                for shape in ((3,), (257,), (1280, 1024)):
                    expected = torch.randn(shape, generator=gen, device=device)
                    state = torch.cuda.get_rng_state()
                    actual = torch.randn(shape, device=device)
                    assert torch.equal(actual.cpu(), expected.cpu())
                    assert torch.equal(
                        torch.flagos.get_rng_state(index), gen.get_state()
                    )
                    torch.cuda.set_rng_state(state, device=device)
                    assert torch.equal(torch.randn_like(actual).cpu(), expected.cpu())
                    assert torch.equal(torch.flagos.get_rng_state(), gen.get_state())
                if index:
                    assert torch.equal(torch.flagos.get_rng_state(0), zero)
            finally:
                torch.flagos.set_rng_state(saved, index)
                if index:
                    torch.flagos.set_rng_state(zero, 0)


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
@pytest.mark.parametrize(
    ("dtype", "expected_value"),
    [(torch.bfloat16, 0.5), (torch.float32, 0.505859375)],
)
def test_deterministic_embedding_dense_backward_chunked_reduction(
    dtype, expected_value
):
    width = 163840
    num_weights = 3
    target = 1
    host_grad = torch.zeros((65, width), dtype=dtype)
    # 32-row float group sums are 1 + 2**-8, -1 + 2**-9, and 0.5.
    host_grad[0] = 1.0
    host_grad[1] = 2.0**-8
    host_grad[32] = -1.0
    host_grad[33] = 2.0**-9
    host_grad[64] = 0.5
    indices = torch.full((65,), target, dtype=torch.long)
    device_grad = host_grad.to("flagos:0")
    device_indices = indices.to(device_grad.device)
    expected = torch.zeros((num_weights, width), dtype=dtype)
    expected[target] = expected_value
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    was_deterministic = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.ops.flagos.strict_host_routes(True)
    torch.use_deterministic_algorithms(True)
    try:
        actual = torch.ops.aten.embedding_dense_backward(
            device_grad, device_indices, num_weights, -1, False
        )
    finally:
        torch.use_deterministic_algorithms(was_deterministic, warn_only=was_warn_only)
        torch.ops.flagos.strict_host_routes(not was_allowed)
    assert actual.device == device_grad.device
    assert actual.dtype == dtype
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def _dense_cast_probe(dtype):
    if dtype == torch.float32:
        overflow_tie = (2.0 - 2.0**-8) * 2.0**127
        specials = [
            0.0,
            -0.0,
            float("inf"),
            float("-inf"),
            float("nan"),
            2.0**-149,
            2.0**-134,
            2.0**-134 + 2.0**-149,
            3.0 * 2.0**-134,
            2.0**-126 - 2.0**-134,
            1.0 + 2.0**-8 - 2.0**-23,
            1.0 + 2.0**-8,
            1.0 + 2.0**-8 + 2.0**-23,
            1.0 + 3.0 * 2.0**-8,
            -(1.0 + 2.0**-8),
            torch.finfo(torch.float32).tiny,
            torch.finfo(torch.float32).max,
            (2.0 - 2.0**-7) * 2.0**127,
            overflow_tie - 2.0**104,
            overflow_tie,
            overflow_tie + 2.0**104,
            -overflow_tie,
        ]
    else:
        max_value = torch.finfo(torch.bfloat16).max
        specials = [
            0.0,
            -0.0,
            float("inf"),
            float("-inf"),
            float("nan"),
            2.0**-133,
            -(2.0**-133),
            127.0 * 2.0**-133,
            -(127.0 * 2.0**-133),
            2.0**-126,
            -(2.0**-126),
            max_value,
            -max_value,
            1.0,
            -1.0,
            1.0 + 2.0**-7,
            -(1.0 + 2.0**-7),
        ]
    values = torch.linspace(-4.0, 4.0, 37 * 53, dtype=dtype)
    values[: len(specials)] = torch.tensor(specials, dtype=dtype)
    return values


def _assert_dense_cast_bits(actual, expected):
    actual_cpu = actual.cpu().contiguous()
    expected = expected.contiguous()
    nan_mask = torch.isnan(expected)
    assert torch.equal(torch.isnan(actual_cpu), nan_mask)
    bits = torch.int16 if expected.dtype == torch.bfloat16 else torch.int32
    assert torch.equal(actual_cpu.view(bits)[~nan_mask], expected.view(bits)[~nan_mask])


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
@pytest.mark.parametrize(
    ("source_dtype", "target_dtype"),
    [(torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32)],
)
@pytest.mark.parametrize(
    "layout", ["contiguous", "slice", "transpose", "slice_transpose"]
)
def test_dense_bidirectional_cast_matches_bits(source_dtype, target_dtype, layout):
    values = _dense_cast_probe(source_dtype)
    expected_host = values.reshape(37, 53).t() if "transpose" in layout else values
    expected = expected_host.to(target_dtype)
    base = torch.cat((values[:1], values)) if "slice" in layout else values
    device = base.to("flagos:0")
    if "slice" in layout:
        device = device[1:]
    if "transpose" in layout:
        device = device.reshape(37, 53).t()
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        actual = device.to(target_dtype)
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    assert actual.device == device.device
    assert actual.dtype == target_dtype
    assert actual.stride() == expected.stride()
    _assert_dense_cast_bits(actual, expected)


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
@pytest.mark.parametrize(
    ("source_dtype", "target_dtype"),
    [(torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32)],
)
def test_dense_cast_into_unaligned_slice_matches_bits(source_dtype, target_dtype):
    host = _dense_cast_probe(source_dtype)
    expected = host.to(target_dtype)
    device = host.to("flagos:0")
    out = torch.empty(expected.numel() + 1, dtype=target_dtype, device="flagos:0")[1:]
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        assert out.copy_(device) is out
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    _assert_dense_cast_bits(out, expected)


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
@pytest.mark.parametrize("width", [32768, 65539])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_wide_embedding_preserves_bits_shape_and_padding_gradient(width, dtype):
    # Include signed zero, subnormals and NaN payloads in every row.
    bits = torch.arange(6 * width).to(torch.int16).reshape(6, width)
    bits[:, :4] = torch.tensor([0, -32768, 1, 32705], dtype=torch.int16)
    base = bits.view(torch.bfloat16)
    host = base[1:].requires_grad_()
    weight = base.to("flagos:0")[1:].requires_grad_()
    ids = torch.tensor([[1, 2, 1], [2, 4, 0]], dtype=dtype)
    for index in (ids.t(), ids[0, 1], ids[:, :0]):
        device_index = index.to(weight.device)
        expected = F.embedding(index, host, padding_idx=2)
        before = enqueue_origins()["python"]
        out = F.embedding(device_index, weight, padding_idx=2)
        assert enqueue_origins()["python"] == before
        assert out.shape == expected.shape and out.device == weight.device
        assert torch.equal(
            out.detach().cpu().view(torch.int16), expected.detach().view(torch.int16)
        )
    # The forward copies the padding row verbatim. Backward must skip it.
    ref = F.embedding(ids, host, padding_idx=2)
    actual = F.embedding(ids.to(weight.device), weight, padding_idx=2)
    grad = torch.ones_like(ref)
    ref.backward(grad)
    actual.backward(grad.to(weight.device))
    assert torch.equal(weight.grad.cpu(), host.grad)


@pytest.fixture
def strict_routes():
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    yield
    torch.ops.flagos.strict_host_routes(not was_allowed)


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
@torch.no_grad()
def test_amp_foreach_non_finite_check_and_unscale_strided_groups(strict_routes):
    op = torch._amp_foreach_non_finite_check_and_unscale_

    def run(device):
        strided = torch.tensor([[1.0, 2.0, 4.0], [8.0, 16.0, 32.0]]).to(device).t()
        bad = torch.tensor([float("inf"), float("-inf")]).to(device)
        later = torch.zeros(2, 2).to(device)
        found, inv = torch.zeros(1).to(device), torch.tensor([0.25]).to(device)
        layout = strided.data_ptr(), strided.stride()
        assert not strided.is_contiguous()
        for tensor, expected in ((strided, 0.0), (bad, 1.0), (later, 1.0)):
            op([tensor], found, inv)
            assert found.item() == expected
        assert (strided.data_ptr(), strided.stride()) == layout
        return strided, bad, later, found

    reference = run("cpu")
    actual = run("flagos:0")
    assert all(t.device == torch.device("flagos:0") for t in actual)
    assert all(torch.equal(a.cpu(), b) for a, b in zip(actual, reference, strict=True))


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
@torch.no_grad()
def test_amp_update_scale_growth_backoff_overflow(strict_routes):
    host = (torch.tensor([1.0]), torch.zeros(1, dtype=torch.int32), torch.zeros(1))
    ref = tuple(t.clone() for t in host)
    dev = tuple(t.to("flagos:0") for t in host)
    states = ((1.0, 1), (2.0, 0), (0.5, 0), (0.5, 1), (0.125, 0))
    for flag, state in zip((0.0, 0.0, 1.0, 0.0, 1.0), states, strict=True):
        for scale, tracker, found in (ref, dev):
            found.fill_(flag)
            result = torch._amp_update_scale_(scale, tracker, found, 2.0, 0.25, 2)
            assert result is scale and (scale.item(), tracker.item()) == state
    for scale, tracker, found in (ref, dev):
        for value, tensor in ((2.0**100, scale), (1, tracker), (0.0, found)):
            tensor.fill_(value)
        result = torch._amp_update_scale_(scale, tracker, found, 2.0**32, 0.25, 2)
        assert result is scale and (scale.item(), tracker.item()) == (2.0**100, 0)
    assert all(t.device == torch.device("flagos:0") for t in dev)
    assert all(torch.equal(a.cpu(), b) for a, b in zip(dev, ref, strict=True))


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
@torch.no_grad()
@pytest.mark.parametrize(("reduction", "scalar"), [(0, False), (1, True), (2, True)])
def test_mse_loss_backward_reductions_match_cpu(reduction, scalar, strict_routes):
    op = torch.ops.aten.mse_loss_backward
    host = torch.tensor([[1.0, -2.0, 3.0, -4.0], [0.5, -1.5, 2.5, -3.5]])
    target = torch.tensor([[0.0, 1.0, -1.0, 2.0], [-0.5, 0.5, 0.0, 1.0]])
    grad_host = torch.tensor(0.25) if scalar else torch.full_like(host, 0.5)
    expected = op(grad_host, host, target, reduction)
    inputs = (grad_host.to("flagos:0"), host.to("flagos:0"), target.to("flagos:0"))
    actual = op(*inputs, reduction)
    assert actual.device == inputs[1].device == torch.device("flagos:0")
    assert all(actual.data_ptr() != tensor.data_ptr() for tensor in inputs)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
@torch.no_grad()
def test_add_out_alias_and_overlap(strict_routes):
    host = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
    value = host.to("flagos:0")
    initial = value.data_ptr(), value.stride()
    scalar = torch.tensor(1.5)
    assert torch.add(value, scalar, alpha=-2, out=value) is value
    assert (value.data_ptr(), value.stride()) == initial
    torch.testing.assert_close(value.cpu(), host - 3, rtol=0, atol=0)

    flat = value.t().contiguous().view(-1)
    with pytest.raises(RuntimeError):
        torch.add(flat[:-1], flat[:-1], out=flat[1:])
    with pytest.raises(RuntimeError):
        torch.add(value, value, out=torch.empty_like(value, dtype=torch.int32))
    torch.testing.assert_close(value.cpu(), host - 3, rtol=0, atol=0)


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
def test_explicit_philox_aborted_capture_preserves_offset(strict_routes):
    rng = torch.ops.torch_fl_rng
    generator = rng.make(0).manual_seed(17)
    stream = torch.Stream(device="flagos:0")
    graph = torch.flagos.CUDAGraph()
    with stream:
        out = torch.empty(64, device="flagos:0")
        assert rng.normal_(out, generator, 0.0, 1.0)
        stream.synchronize()
        state = generator.get_state()
        with pytest.raises(RuntimeError, match="generator state"):
            graph.capture(generator.get_state)
        with pytest.raises(RuntimeError, match="generator state"):
            graph.capture(lambda: rng.normal_(out, generator, 0.0, 1.0))
        assert torch.equal(generator.get_state(), state)
        assert rng.normal_(out, generator, 0.0, 1.0)
        stream.synchronize()
        assert not torch.equal(generator.get_state(), state)
    graph.reset()
