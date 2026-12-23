# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Bit-exact NVIDIA Native Host binary operation regressions."""

import math

import pytest

torch = pytest.importorskip("torch")
torch_fl = pytest.importorskip("torch_fl")

_build_info = torch_fl._platform.build_info
_detect_platform = torch_fl._platform.detect_platform

DEVICE = "flagos:0"
DTYPES = (torch.float32, torch.bfloat16)
_LEFT_SPECIALS = (-0.0, 0.0, 1.5, -1.5, 0.0, -0.0)
_RIGHT_SPECIALS = (2.0, 2.0, -0.25, 0.0, -2.0, -2.0)

pytestmark = pytest.mark.skipif(
    _detect_platform() != "cuda" or not _build_info().native_hosts,
    reason="requires NVIDIA Native Host",
)


def _host_values(shape, dtype, side):
    count = math.prod(shape)
    if side == "left":
        values = torch.linspace(-1.0, 1.0, count, dtype=dtype).reshape(shape)
        specials = _LEFT_SPECIALS
    else:
        values = torch.linspace(-0.75, 0.75, count, dtype=dtype).reshape(shape)
        specials = _RIGHT_SPECIALS
    if count:
        flat = values.view(-1)
        prefix = torch.tensor(specials, dtype=dtype)
        used = min(count, prefix.numel())
        flat[:used] = prefix[:used]
    return values


def _strict_multiply(left, right):
    allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        return torch.mul(left, right)
    finally:
        torch.ops.flagos.strict_host_routes(not allowed)


def _assert_bits(actual, expected):
    assert actual.device.type == "flagos"
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.stride() == expected.stride()
    # Comparing the storage-width integer view checks every IEEE bit, including
    # the sign bit of zero.
    bits = torch.int16 if expected.dtype == torch.bfloat16 else torch.int32
    assert torch.equal(
        actual.cpu().contiguous().view(bits), expected.contiguous().view(bits)
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((1 << 20,), id="large_dense"),
        pytest.param(((1 << 20) + 7,), id="large_odd_tail"),
        pytest.param((1,), id="short_one"),
        pytest.param((3,), id="short_three"),
        pytest.param((7,), id="short_tail"),
    ],
)
def test_dense_multiply_matches_cpu_bits(dtype, shape):
    host_left = _host_values(shape, dtype, "left")
    host_right = _host_values(shape, dtype, "right")
    expected = host_left * host_right
    actual = _strict_multiply(host_left.to(DEVICE), host_right.to(DEVICE))
    _assert_bits(actual, expected)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("scalar", [-7, 0, 257])
def test_multiply_wrapped_integer_overflow(dtype, scalar):
    bounds = torch.iinfo(dtype)
    host = (
        torch.tensor([bounds.min, bounds.max, 0, 1, -1, 37], dtype=dtype).view(2, 3).t()
    )
    expected = host * scalar
    with torch.Stream(device=DEVICE):
        device = host.to(DEVICE)
        before = torch_fl.native_host.enqueue_origins()
        products = (scalar * device, device * scalar)
        assert torch_fl.native_host.enqueue_origins() == before
        for actual in products:
            assert actual.dtype == expected.dtype
            assert actual.stride() == expected.stride()
            assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scalar", [0.1, -1.75, 0.0, -0.0, -17])
@pytest.mark.parametrize("reverse", [False, True])
def test_dense_multiply_python_float(dtype, scalar, reverse):
    with torch.Stream(device=DEVICE):
        for length in (3, 17, 64):
            host = torch.linspace(-1, 1, length * 5).view(length, 5).to(dtype).t()
            device = host.to(DEVICE)
            expected = scalar * host if reverse else host * scalar
            before = torch_fl.native_host.enqueue_origins()
            result = scalar * device if reverse else device * scalar
            assert torch_fl.native_host.enqueue_origins() == before
            _assert_bits(result, expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(0,), (4, 0)])
def test_empty_multiply_matches_cpu_bits(dtype, shape):
    host_left = _host_values(shape, dtype, "left")
    host_right = _host_values(shape, dtype, "right")
    expected = host_left * host_right
    actual = _strict_multiply(host_left.to(DEVICE), host_right.to(DEVICE))
    _assert_bits(actual, expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    ("left_offset", "right_offset", "length"),
    [(1, 3, 2051), (3, 1, 1031), (5, 2, 7)],
)
def test_nonzero_offset_unaligned_views_match_cpu_bits(
    dtype, left_offset, right_offset, length
):
    left_base = _host_values((left_offset + length,), dtype, "left")
    right_base = _host_values((right_offset + length,), dtype, "right")
    host_left = left_base[left_offset:]
    host_right = right_base[right_offset:]
    device_left = left_base.to(DEVICE)[left_offset:]
    device_right = right_base.to(DEVICE)[right_offset:]
    assert device_left.storage_offset() == left_offset
    assert device_right.storage_offset() == right_offset
    assert device_left.data_ptr() % 16 != 0
    assert device_right.data_ptr() % 16 != 0
    expected = host_left * host_right
    actual = _strict_multiply(device_left, device_right)
    _assert_bits(actual, expected)


@pytest.mark.parametrize("order", ["left", "right"])
@pytest.mark.parametrize(
    ("base_shapes", "layout"),
    [
        (((43, 383, 64), (1, 383, 1)), "broadcast"),
        (((7, 71, 2113), (7, 1, 2113)), "transpose"),
        (((9, 7, 64), (9, 7, 1)), "broadcast"),
        (((9, 7, 64), (9, 1, 64)), "broadcast"),
        (((7, 9, 64), (7, 9, 1)), "transpose"),
        (((7, 9, 64), (1, 9, 64)), "transpose"),
        (((9, 7, 65), (9, 7, 1)), "slice"),
    ],
)
def test_packed_strided_fp32_multiply_matches_cpu_bits(order, base_shapes, layout):
    dtype = torch.float32
    host = [
        _host_values(shape, dtype, side)
        for shape, side in zip(base_shapes, ("left", "right"), strict=True)
    ]
    device = [tensor.to(DEVICE) for tensor in host]
    if layout == "transpose":
        host = [tensor.transpose(0, 1) for tensor in host]
        device = [tensor.transpose(0, 1) for tensor in device]
    elif layout == "slice":
        assert device[0].data_ptr() % 16 == 0
        host[0] = host[0][:, :, :64]
        device[0] = device[0][:, :, :64]
    if order == "right":
        host.reverse()
        device.reverse()
    assert [t.stride() for t in device] == [t.stride() for t in host]
    expected = host[0] * host[1]
    actual = _strict_multiply(device[0], device[1])
    _assert_bits(actual, expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", ["strided", "broadcast", "transposed_broadcast"])
def test_strided_and_broadcast_multiply_matches_cpu_bits(dtype, layout):
    if layout == "strided":
        left_base = _host_values((37, 54), dtype, "left")
        right_base = _host_values((37, 27), dtype, "right")
        host_left = left_base[:, 1::2]
        host_right = right_base
        device_left = left_base.to(DEVICE)[:, 1::2]
        device_right = right_base.to(DEVICE)
    elif layout == "broadcast":
        left_base = _host_values((17, 1, 31), dtype, "left")
        right_base = _host_values((1, 19, 1), dtype, "right")
        host_left = left_base.expand(17, 19, 31)
        host_right = right_base.expand(17, 19, 31)
        device_left = left_base.to(DEVICE).expand(17, 19, 31)
        device_right = right_base.to(DEVICE).expand(17, 19, 31)
    else:
        left_base = _host_values((11, 23), dtype, "left")
        right_base = _host_values((23,), dtype, "right")
        host_left = left_base.t()
        host_right = right_base.view(23, 1).expand(23, 11)
        device_left = left_base.to(DEVICE).t()
        device_right = right_base.to(DEVICE).view(23, 1).expand(23, 11)
    expected = host_left * host_right
    actual = _strict_multiply(device_left, device_right)
    _assert_bits(actual, expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("op", [torch.add, torch.sub])
@pytest.mark.parametrize("n", [0, 1, 16, 77, 1025])
def test_binary_offsets_preserve_bits_and_layout(dtype, op, n):
    lhs = _host_values((n, 16), dtype, "left")
    rhs = _host_values((n, 1), dtype, "right")
    a = lhs.to(DEVICE)
    b = rhs.to(DEVICE)
    expected = [
        op(lhs, rhs),
        op(rhs, lhs),
        op(lhs.t(), -0.125),
        op(lhs, 7),
        0.5 - lhs,
        op(lhs, lhs),
    ]
    before = torch_fl.native_host.enqueue_origins()
    actual = [op(a, b), op(b, a), op(a.t(), -0.125), op(a, 7), 0.5 - a, op(a, a)]
    assert torch_fl.native_host.enqueue_origins() == before
    for out, ref in zip(actual, expected, strict=True):
        _assert_bits(out, ref)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("op", [torch.add, torch.sub])
def test_binary_alpha_and_type_promotion(dtype, op):
    lhs = torch.arange(128, dtype=dtype).view(8, 16)
    rhs = torch.arange(16, dtype=torch.float32)
    ref = op(lhs, rhs, alpha=-2)
    _assert_bits(op(lhs.to(DEVICE), rhs.to(DEVICE), alpha=-2), ref)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("op", [torch.add, torch.sub, torch.mul])
def test_binary_singleton_transpose_uses_contiguous_output_strides(dtype, op):
    lhs = _host_values((77, 1), dtype, "left")
    rhs = _host_values((77, 1), dtype, "right")
    left = lhs.to(DEVICE).t()
    right = rhs.to(DEVICE).t()
    assert left.is_contiguous() and left.stride() == (1, 1)
    ref = op(lhs.t(), rhs.t())
    assert ref.stride() == (77, 1)
    _assert_bits(op(left, right), ref)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "layout", ["contiguous", "transpose", "channel", "last", "empty"]
)
def test_inplace_add_preserves_storage_and_bits(dtype, layout):
    shape = (2, 16, 4, 8, 16)
    lhs = _host_values(shape, dtype, "left")
    rhs = _host_values(shape, dtype, "right")
    if layout == "transpose":
        lhs = lhs.transpose(0, 3)
        rhs = rhs.transpose(0, 3)
    elif layout in ("channel", "last"):
        rhs = _host_values((1, 16, 1, 1, 1), dtype, "right")
        if layout == "last":
            lhs = lhs.contiguous(memory_format=torch.channels_last_3d)
    elif layout == "empty":
        lhs, rhs = lhs[:0], rhs[:0]
    a, b = lhs.to(DEVICE), rhs.to(DEVICE)
    before = torch_fl.native_host.enqueue_origins()
    address = a.data_ptr()
    assert a.add_(b) is a
    assert a.data_ptr() == address
    assert torch_fl.native_host.enqueue_origins() == before
    _assert_bits(a, lhs.add_(rhs))


@pytest.mark.parametrize("dtype", DTYPES)
def test_inplace_add_alias_and_nonunit_alpha(dtype):
    x = _host_values((9, 17), dtype, "left")
    y = _host_values((1, 17), dtype, "right")
    a = x.to(DEVICE)
    a.add_(a)
    _assert_bits(a, x.add_(x))
    a.add_(y.to(DEVICE), alpha=-2)
    _assert_bits(a, x.add_(y, alpha=-2))


@pytest.mark.parametrize("columns", [1, 15, 16, 405, 600])
def test_int64_add_broadcast_wraps_exactly(columns):
    bounds = torch.iinfo(torch.int64)
    lhs = torch.tensor([bounds.max, bounds.min, -5, 8], dtype=torch.int64)[:, None]
    rhs = torch.arange(columns, dtype=torch.int64) - 3
    x, y = lhs.to(DEVICE), rhs.to(DEVICE)
    before = torch_fl.native_host.enqueue_origins()
    actual = x + y
    assert torch_fl.native_host.enqueue_origins() == before
    ref = lhs + rhs
    assert actual.device.type == "flagos"
    assert actual.dtype == ref.dtype and actual.stride() == ref.stride()
    assert torch.equal(actual.cpu(), ref)


@pytest.mark.parametrize("delta", [-7, 1, 2**44 + 1])
def test_int64_offset_preserves_high_bits(delta):
    limits = torch.iinfo(torch.int64)
    a = torch.tensor([limits.min, -1, 0, 1, limits.max]).repeat(24).view(120, 1)
    x = a.to(DEVICE)
    before = torch_fl.native_host.enqueue_origins()
    values = [x + delta, delta + x]
    assert torch_fl.native_host.enqueue_origins() == before
    for out in values:
        assert out.device.type == "flagos" and out.dtype == a.dtype
        assert torch.equal(out.cpu(), a + delta)


@pytest.mark.parametrize("value", [0, -0.0, 0.125, -12, 1.0])
def test_dense_float_scalar_eq(value):
    raw = torch.tensor(
        [0, -(2**31), 1, -1, 0x7F800000, 0x7FC01234], dtype=torch.int32
    ).view(torch.float32)
    a = torch.cat([raw, torch.tensor([0.125, 1.0, -12.0])]).repeat(13, 1).t()
    x = a.to(DEVICE)
    before = torch_fl.native_host.enqueue_origins()
    out = x == value
    assert torch_fl.native_host.enqueue_origins() == before
    expected = a == value
    assert out.device.type == "flagos" and out.dtype == torch.bool
    assert out.stride() == expected.stride()
    assert torch.equal(out.cpu(), expected)


@pytest.mark.parametrize("op", [torch.add, torch.mul, torch.div])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("layout", ["channel", "expanded", "offset", "channels_last"])
def test_high_rank_bfloat16_binary(op, reverse, layout):
    shape = (2, 16, 4, 64, 136)
    host = (torch.arange(math.prod(shape)) % 31 + 1).reshape(shape).bfloat16()
    channel = torch.tensor([1.0, 2.0, 4.0, 8.0] * 4).bfloat16().view(16, 1, 1, 1)
    if layout == "channels_last":
        host = host.contiguous(memory_format=torch.channels_last_3d)
    left, right = host.to(DEVICE), channel.to(DEVICE)
    if layout == "offset":
        host, left = host[..., 1:], left[..., 1:]
    if layout == "expanded":
        channel = channel.expand_as(host)
        right = right.expand_as(left)
    if reverse:
        host, channel = channel, host
        left, right = right, left
    ref = op(host, channel)
    before = torch_fl.native_host.enqueue_origins()
    with torch.no_grad():
        out = op(left, right)
    assert torch_fl.native_host.enqueue_origins() == before
    _assert_bits(out, ref)


@pytest.mark.parametrize("reverse", [False, True])
def test_multiply_float_mask_broadcast(reverse):
    values = torch.tensor([-3.25, 0.0, -0.0, 2.0]).view(4, 1, 1)
    bits = torch.tensor([0, 1, 2, 255, 0], dtype=torch.uint8)
    mask = bits.repeat(4, 13, 1).transpose(1, 2).view(torch.bool)
    with torch.Stream(device=DEVICE):
        x, y = values.to(DEVICE), mask.to(DEVICE)
        before = torch_fl.native_host.enqueue_origins()
        result = _strict_multiply(y, x) if reverse else _strict_multiply(x, y)
        assert torch_fl.native_host.enqueue_origins() == before
        reference = mask * values if reverse else values * mask
        _assert_bits(result, reference)


def test_multiply_expanded_float_by_number():
    source = torch.tensor([-0.0, -1.25, 3.0, 0.0])
    view = source[:, None].expand(-1, 1280)
    device = source.to(DEVICE)[:, None].expand(-1, 1280)
    before = torch_fl.native_host.enqueue_origins()
    result = device * 0.1
    assert torch_fl.native_host.enqueue_origins() == before
    _assert_bits(result, view * 0.1)


def test_large_bfloat16_channel_multiply():
    x = torch.arange(1025 * 1024).remainder(13).view(1025, 1024).bfloat16()
    y = torch.arange(1024).remainder(7).bfloat16()
    a, b = x.to(DEVICE), y.to(DEVICE)
    before = torch_fl.native_host.enqueue_origins()
    out = _strict_multiply(a, b)
    assert torch_fl.native_host.enqueue_origins() == before
    _assert_bits(out, x * y)


def test_high_rank_bfloat16_add_respects_alpha():
    host = torch.arange(48).reshape(1, 3, 2, 8).bfloat16()
    rhs = torch.tensor([1, 2, 4]).view(3, 1, 1).bfloat16()
    result = torch.add(host.to(DEVICE), rhs.to(DEVICE), alpha=2)
    _assert_bits(result, torch.add(host, rhs, alpha=2))


def test_high_rank_bfloat16_binary_singleton_stride():
    view = ((4, 1, 1, 5), (5, 100, 20, 1))
    host = torch.arange(20).bfloat16()
    left = host.as_strided(*view)
    device = host.to(DEVICE).as_strided(*view)
    for op in (torch.add, torch.mul):
        _assert_bits(op(device, device), op(left, left))
