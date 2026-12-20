# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_fl  # noqa: F401
from torch_fl._platform import build_info, detect_platform

DEVICE = "flagos:0"
pytestmark = [
    pytest.mark.skipif(detect_platform() != "cuda", reason="requires NVIDIA routes"),
    pytest.mark.skipif(not build_info().native_hosts, reason="requires Native Host"),
    pytest.mark.flaggems_python,
]


@pytest.fixture(autouse=True)
def strict_host_routes():
    allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        yield
    finally:
        torch.ops.flagos.strict_host_routes(not allowed)


def _check(actual, expected, word_dtype=None):
    assert actual.device == torch.device(DEVICE)
    actual, expected = actual.cpu().contiguous(), expected.contiguous()
    if word_dtype:
        actual, expected = actual.view(word_dtype), expected.view(word_dtype)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize(
    "kind", ["transpose", "offset", "padded", "broadcast", "rank3"]
)
def test_strided_copy_layouts(kind, dtype):
    fill = -7
    if kind == "transpose":
        host = torch.arange(24).reshape(4, 6).to(dtype)
        source, actual = (
            host.to(DEVICE),
            torch.empty((6, 4), dtype=dtype, device=DEVICE).t(),
        )
        target, expected = actual, host
    elif kind == "offset":
        host = (torch.arange(35) - 9).reshape(5, 7).to(dtype)
        source, actual = (
            host.to(DEVICE)[2:, 1:6],
            torch.full((5, 7), fill, dtype=dtype, device=DEVICE),
        )
        target, expected = actual[2:, 1:6], torch.full((5, 7), fill, dtype=dtype)
        expected[2:, 1:6].copy_(host[2:, 1:6])
    elif kind == "padded":
        host = (torch.arange(12) - 5).reshape(3, 4).to(dtype)
        source, actual = (
            host.to(DEVICE),
            torch.full((3, 10), fill, dtype=dtype, device=DEVICE),
        )
        target, expected = actual[:, 2:6], torch.full((3, 10), fill, dtype=dtype)
        expected[:, 2:6].copy_(host)
    elif kind == "broadcast":
        host = torch.tensor([[1, -2, 3, 4]], dtype=dtype)
        source, actual = (
            host.to(DEVICE).expand(5, 4),
            torch.empty((5, 4), dtype=dtype, device=DEVICE),
        )
        target, expected = actual, host.expand(5, 4)
    else:
        host = (torch.arange(60) - 11).reshape(5, 4, 3).to(dtype)
        source, actual = (
            host.to(DEVICE).permute(2, 0, 1),
            torch.full((3, 5, 8), fill, dtype=dtype, device=DEVICE),
        )
        target, expected = actual[:, :, 2:6], torch.full((3, 5, 8), fill, dtype=dtype)
        expected[:, :, 2:6].copy_(host.permute(2, 0, 1))
    target.copy_(source)
    _check(actual, expected)


def test_bfloat16_nan_and_sign_bits_preserved():
    bits = torch.tensor(
        [[0x0000, 0x8000, 0x7FC1, 0xFFC1], [0x3F80, 0xBF80, 0x0001, 0x807F]],
        dtype=torch.int32,
    ).to(torch.int16)
    host = bits.view(torch.bfloat16)
    actual = torch.empty((4, 2), dtype=torch.bfloat16, device=DEVICE).t()
    actual.copy_(host.to(DEVICE))
    _check(actual, host, torch.int16)


@pytest.mark.parametrize(
    "dtype", [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64]
)
def test_integer_strided_copy(dtype):
    limits = torch.iinfo(dtype)
    host = torch.tensor(
        [
            [limits.min, limits.max, 1, -1 if limits.min < 0 else 7],
            [limits.min // 2, limits.max // 2, 13, limits.max - 1],
        ],
        dtype=torch.int64,
    ).to(dtype)
    actual = torch.empty((4, 2), dtype=dtype, device=DEVICE).t()
    actual.copy_(host.to(DEVICE))
    _check(actual, host)


def test_strided_copy_on_current_side_stream():
    original = torch.accelerator.current_stream(DEVICE)
    side = torch.Stream(device=DEVICE)
    host = (torch.arange(3 * 16 * 10) % 31 - 15).reshape(3, 16, 10).to(torch.int32)
    source_base = host.to(DEVICE)
    actual = torch.full((3, 16, 12), -99, dtype=torch.int32, device=DEVICE)
    side.wait_stream(original)
    with side:
        source = (source_base + 1).permute(2, 0, 1)
        target = actual[:, :, 2:12].permute(2, 0, 1)
        target.copy_(source)
    assert torch.accelerator.current_stream(DEVICE) == original
    side.synchronize()
    expected = torch.full((3, 16, 12), -99, dtype=torch.int32)
    expected[:, :, 2:12].copy_(host + 1)
    _check(actual, expected)


@pytest.mark.parametrize(
    "dtype,word_dtype",
    [
        (torch.int16, None),
        (torch.float32, torch.int32),
        (torch.int64, None),
    ],
)
def test_strided_copy_aligned_padded_rows(dtype, word_dtype):
    rows, width, pad, fill = 3, 4096, 8, 127
    host = (
        (torch.arange(rows * width, dtype=torch.int64) % 127)
        .to(dtype)
        .reshape(rows, width)
    )
    expected = torch.full((rows, width + 2 * pad), fill, dtype=dtype)
    expected[:, pad : pad + width].copy_(host)
    actual = torch.full((rows, width + 2 * pad), fill, dtype=dtype, device=DEVICE)
    actual[:, pad : pad + width].copy_(host.to(DEVICE))
    _check(actual, expected, word_dtype)


@pytest.mark.parametrize(
    "dtype,word_dtype",
    [
        (torch.uint8, None),
        (torch.int16, None),
        (torch.float32, torch.int32),
        (torch.int64, None),
    ],
)
def test_strided_copy_misaligned_slice(dtype, word_dtype):
    rows, width, fill = 3, 1025, 127
    host = (
        (torch.arange(rows * width, dtype=torch.int64) % 127)
        .to(dtype)
        .reshape(rows, width)
    )
    source_host = torch.full((rows, width + 2), fill, dtype=dtype)
    source_host[:, 1 : 1 + width] = host
    source = source_host.to(DEVICE)[:, 1 : 1 + width]
    stride = width + 3
    expected = torch.full((rows, stride), fill, dtype=dtype)
    expected[:, 1 : 1 + width].copy_(host)
    actual = torch.full((rows, stride), fill, dtype=dtype, device=DEVICE)
    actual[:, 1 : 1 + width].copy_(source)
    _check(actual, expected, word_dtype)


@pytest.mark.parametrize(
    "dtype,word_dtype",
    [
        (torch.int16, None),
        (torch.float32, torch.int32),
        (torch.int64, None),
    ],
)
def test_strided_copy_3d_aligned_reshuffled_padded(dtype, word_dtype):
    fill = 127
    align = 16 // torch.empty((), dtype=dtype).element_size()
    outer0, outer1, inner = 4, 5, 16
    span = inner + align
    source_host = (
        (torch.arange(outer0 * outer1 * span, dtype=torch.int64) % 127)
        .to(dtype)
        .reshape(outer0, outer1, span)
    )
    source = source_host.to(DEVICE)[:, :, align : align + inner].permute(1, 0, 2)
    expected = torch.full((outer1, 2 * outer0, span), fill, dtype=dtype)
    expected[:, :outer0, align : align + inner].copy_(
        source_host[:, :, align : align + inner].permute(1, 0, 2)
    )
    actual = torch.full((outer1, 2 * outer0, span), fill, dtype=dtype, device=DEVICE)
    actual[:, :outer0, align : align + inner].copy_(source)
    _check(actual, expected, word_dtype)


@pytest.mark.parametrize(
    "rank,source_order,target_order",
    [
        (5, (4, 2, 0, 3, 1), (1, 3, 0, 2, 4)),
        (7, (6, 4, 2, 0, 5, 3, 1), (0, 6, 3, 1, 5, 2, 4)),
    ],
)
def test_bfloat16_permuted_strided_copy_preserves_bits(
    rank, source_order, target_order
):
    patterns = torch.tensor(
        [0x0000, 0x8000, 0x7FC1, 0xFFC1, 0x7F81, 0x0001, 0x807F],
        dtype=torch.int32,
    ).to(torch.int16)
    base_shape = (3,) * rank
    count = 3**rank
    index = torch.arange(count, dtype=torch.int64) % patterns.numel()
    source_host = patterns[index].reshape(base_shape).view(torch.bfloat16)
    fill = 0x3C3C
    expected = torch.full(base_shape, fill, dtype=torch.int16).view(torch.bfloat16)
    selection = (slice(None, None, 2),) * rank
    expected[selection].permute(*target_order).copy_(
        source_host[selection].permute(*source_order)
    )
    # Built on the host and moved as raw bytes, so neither the destination
    # fill nor the source NaN payloads pass through a dtype conversion.
    actual = (
        torch.full(base_shape, fill, dtype=torch.int16).view(torch.bfloat16).to(DEVICE)
    )
    # Every-other-element slices keep gaps on every axis, so TensorIterator
    # retains the full rank instead of collapsing the view.
    actual[selection].permute(*target_order).copy_(
        source_host.to(DEVICE)[selection].permute(*source_order)
    )
    _check(actual, expected, torch.int16)


@pytest.mark.parametrize(
    "dtype,word_dtype",
    [
        (torch.int16, None),
        (torch.float32, torch.int32),
        (torch.int64, None),
    ],
)
@pytest.mark.parametrize(
    "base_shape,selection",
    [
        ((4, 3, 4, 5, 512), (slice(None, None, 2),) + (slice(None),) * 4),
        (
            (4, 6, 4, 5, 512),
            (slice(None, None, 2), slice(None, None, 2)) + (slice(None),) * 3,
        ),
    ],
    ids=["one-outer-gap", "two-outer-gaps"],
)
def test_strided_copy_high_rank_collapsing_axes(
    dtype, word_dtype, base_shape, selection
):
    """Rank-5 operands whose dense inner axes are eligible for collapsing.

    TensorIterator may fold them into the 2/3-axis route or keep all five
    physical dims; either way the copied bytes must match the host source and
    every destination byte outside the slice must keep its fill.
    """
    fill = 127
    source_shape = (2, 3, 4, 5, 512)
    source_host = (
        (torch.arange(2 * 3 * 4 * 5 * 512, dtype=torch.int64) % 127)
        .to(dtype)
        .reshape(source_shape)
    )
    expected = torch.full(base_shape, fill, dtype=dtype)
    expected[selection].copy_(source_host)
    actual = torch.full(base_shape, fill, dtype=dtype, device=DEVICE)
    actual[selection].copy_(source_host.to(DEVICE))
    _check(actual, expected, word_dtype)


def _same_storage_transposed(n):
    raw = torch.arange(3 * 64 * n, dtype=torch.float32).reshape(3, 1, 64, n)
    return raw.transpose(-1, -2), raw.to(DEVICE).transpose(-1, -2)


@pytest.mark.parametrize("n", [127, 529])
def test_strided_copy_disjoint_same_storage_fp32(n):
    """Disjoint same-storage views must reach the precompiled copy directly."""
    host, base = _same_storage_transposed(n)
    expected = host.clone()
    expected[0, ..., 1:61:3].copy_(host[1, ..., 1:61:3])
    target = base[0, ..., 1:61:3]
    source = base[1, ..., 1:61:3]
    before = torch_fl.native_host.enqueue_origins()
    result = target.copy_(source)
    assert torch_fl.native_host.enqueue_origins() == before
    assert result is target
    _check(base, expected)


def test_strided_copy_overlapping_dense_shifts_raise():
    _, base = _same_storage_transposed(127)
    with pytest.raises(RuntimeError):
        base[0, ..., 1:61].copy_(base[0, ..., 2:62])


@pytest.mark.parametrize("shape", [(8, 32, 128, 160), (4, 8, 8, 4, 4, 4, 257)])
def test_large_padded_word_rows(shape):
    # The last dimension has unit stride. Gaps in every outer dimension
    # keep TensorIterator from folding the layout into a matrix.
    padded = (shape[0], *(n + 1 for n in shape[1:]))
    region = tuple(slice(n) for n in shape)
    host = torch.empty(shape, dtype=torch.int16).random_(-32768, 32768)
    host.flatten()[:4] = torch.tensor([-32768, 0, 0x7F81, 0x7FC1], dtype=torch.int16)
    expected = torch.full(padded, 0x1234, dtype=torch.int16)
    with torch.Stream(device=DEVICE):
        src = host.view(torch.bfloat16).to(DEVICE)
        dst = expected.view(torch.bfloat16).to(DEVICE)
        before = torch_fl.native_host.enqueue_origins()
        dst[region].copy_(src)
        assert torch_fl.native_host.enqueue_origins() == before
        expected[region] = host
        _check(dst, expected.view(torch.bfloat16), torch.int16)


@pytest.mark.parametrize("layout", ["channels_last", "channels_last_3d", "transpose"])
def test_host_transfer_preserves_dense_layout_and_offset(layout):
    words = torch.arange(1 + 2 * 3 * 4 * 5 * 6, dtype=torch.int16)
    words[1:4] = torch.tensor([-32768, 0x7F81, 0x7FC1], dtype=torch.int16)
    raw = words[1:].view(torch.bfloat16)
    if layout == "transpose":
        source = raw.view(20, 36).t()
    elif layout == "channels_last":
        source = raw.view(2, 4, 30, 3).permute(0, 3, 1, 2)
    else:
        source = raw.view(2, 4, 5, 6, 3).permute(0, 4, 1, 2, 3)
    assert source.storage_offset() == 1 and not source.is_contiguous()
    actual = source.to(DEVICE)
    assert actual.stride() == source.stride()
    _check(actual, source, torch.int16)
    packed = source.to(DEVICE, memory_format=torch.contiguous_format)
    assert packed.is_contiguous()
    _check(packed, source, torch.int16)
