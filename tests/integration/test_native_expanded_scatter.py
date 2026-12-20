# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager

import pytest
import torch
import torch_fl  # noqa: F401
from torch_fl._platform import build_info, detect_platform


pytestmark = [
    pytest.mark.skipif(
        detect_platform() != "cuda", reason="requires NVIDIA's strict GPU routes"
    ),
    pytest.mark.skipif(
        not build_info().native_hosts, reason="requires NVIDIA Native Host"
    ),
    pytest.mark.flaggems_python,
]

_DEVICE = torch.device("flagos:0")
# BF16 bit payloads: +0, -0, quiet NaN, signaling NaN, negative NaN, 1, -1,
# subnormals, max finite, min finite, and another quiet NaN payload.
_SPECIAL_BITS = (
    0x0000,
    0x8000,
    0x7FC0,
    0x7F81,
    0xFFC2,
    0x3F80,
    0xBF80,
    0x0001,
    0x8001,
    0x7F7F,
    0xFF7F,
    0x7FC1,
)


def _signed16(bits):
    return bits - 0x10000 if bits >= 0x8000 else bits


def _bit_table(rows, columns, offset=0):
    values = [
        _signed16(_SPECIAL_BITS[(offset + row * columns + column) % len(_SPECIAL_BITS)])
        for row in range(rows)
        for column in range(columns)
    ]
    return torch.tensor(values, dtype=torch.int16).reshape(rows, columns)


def _bf16_device(bits):
    return bits.view(torch.bfloat16).contiguous().to(_DEVICE)


def _sliced_bf16(bits, pad, offset):
    rows, width = bits.shape
    base = torch.zeros((rows, width + pad), dtype=torch.int16)
    base[:, offset : offset + width] = bits
    device = base.view(torch.bfloat16).to(_DEVICE)[:, offset : offset + width]
    assert device.shape == bits.shape
    assert device.stride() == (width + pad, 1)
    assert device.storage_offset() == offset
    return device


def _expanded_index(selected_rows, width, dtype, stride):
    count = len(selected_rows)
    storage = torch.zeros((count - 1) * stride + 1, dtype=dtype)
    storage[::stride] = torch.tensor(selected_rows, dtype=dtype)
    index = storage.to(_DEVICE)[::stride].unsqueeze(1).expand(-1, width)
    assert index.shape == (count, width)
    assert index.dtype == dtype
    assert index.stride() == (stride, 0)
    return index


def _row_scatter_oracle(input_bits, source_bits, selected_rows):
    expected = input_bits.clone()
    for row, source_row in zip(selected_rows, source_bits):
        expected[row] = source_row
    return expected


def _element_scatter_oracle(input_bits, index, source_bits):
    expected = input_bits.clone()
    for row in range(index.shape[0]):
        for column in range(index.shape[1]):
            expected[int(index[row, column]), column] = source_bits[row, column]
    return expected


def _supports_int32_index():
    # Capability probe only; expected values always come from the CPU oracle.
    try:
        torch.scatter(
            torch.zeros((1, 1), dtype=torch.bfloat16),
            0,
            torch.zeros((1, 1), dtype=torch.int32),
            torch.ones((1, 1), dtype=torch.bfloat16),
        )
    except RuntimeError:
        return False
    return True


@contextmanager
def _strict_host_routes():
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        yield
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)


def _assert_bf16_bits(actual, expected_bits):
    assert actual.dtype == torch.bfloat16
    assert actual.device == _DEVICE
    actual_bits = actual.cpu().contiguous().view(torch.int16)
    assert actual_bits.shape == expected_bits.shape
    assert torch.equal(actual_bits, expected_bits.contiguous())


@pytest.mark.parametrize("inplace", [False, True], ids=["scatter", "scatter_"])
@pytest.mark.parametrize(
    "index_dtype", [torch.int64, torch.int32], ids=["int64", "int32"]
)
@pytest.mark.parametrize("row_pattern", ["duplicates", "unique", "single"])
def test_bf16_expanded_row_scatter_exact_bits(inplace, index_dtype, row_pattern):
    if index_dtype == torch.int32 and not _supports_int32_index():
        pytest.skip("scatter does not support int32 indices")
    # Odd element count above the 32-column row path minimum: rows are 66 bytes.
    width = 33
    selected_rows = {
        "duplicates": [5, 2, 5, 0, 5],
        "unique": [4, 1, 6, 0],
        "single": [3],
    }[row_pattern]
    input_bits = _bit_table(7, width)
    source_bits = _bit_table(len(selected_rows), width, offset=5)
    device_input = _bf16_device(input_bits)
    device_source = _sliced_bf16(source_bits, pad=3, offset=1)
    device_index = _expanded_index(selected_rows, width, index_dtype, stride=37)
    assert device_input.is_contiguous()
    assert device_index.stride() == (37, 0)
    expected = _row_scatter_oracle(input_bits, source_bits, selected_rows)
    assert not torch.equal(expected, input_bits)
    with _strict_host_routes():
        if inplace:
            actual = device_input.scatter_(0, device_index, device_source)
            assert actual is device_input
        else:
            actual = torch.scatter(device_input, 0, device_index, device_source)
    _assert_bf16_bits(actual, expected)
    assert actual.shape == input_bits.shape
    if inplace:
        assert actual.stride() == (width, 1)
    else:
        assert actual.stride() == device_input.stride()
        _assert_bf16_bits(device_input, input_bits)


@pytest.mark.parametrize("inplace", [False, True], ids=["scatter", "scatter_"])
def test_bf16_expanded_row_scatter_aligned_packed_exact_bits(inplace):
    rows, width = 6, 40  # 80-byte rows with 16-byte-aligned source row slices.
    source_pad = 8
    selected_rows = [5, 2, 5, 0, 5]
    input_bits = _bit_table(rows, width, offset=2)
    source_bits = _bit_table(len(selected_rows), width, offset=4)
    device_input = _bf16_device(input_bits)
    source_base = torch.zeros(
        (len(selected_rows), width + source_pad), dtype=torch.int16
    )
    source_base[:, :width] = source_bits
    device_source = source_base.view(torch.bfloat16).to(_DEVICE)[:, :width]
    assert device_source.stride() == (width + source_pad, 1)
    assert device_source.storage_offset() == 0
    assert device_source.data_ptr() % 16 == 0
    assert device_input.data_ptr() % 16 == 0
    device_index = _expanded_index(selected_rows, width, torch.int64, stride=41)
    expected = _row_scatter_oracle(input_bits, source_bits, selected_rows)
    assert not torch.equal(expected, input_bits)
    with _strict_host_routes():
        if inplace:
            actual = device_input.scatter_(0, device_index, device_source)
            assert actual is device_input
        else:
            actual = torch.scatter(device_input, 0, device_index, device_source)
    _assert_bf16_bits(actual, expected)
    assert actual.shape == input_bits.shape
    if not inplace:
        _assert_bf16_bits(device_input, input_bits)


@pytest.mark.parametrize("inplace", [False, True], ids=["scatter", "scatter_"])
def test_bf16_expanded_row_scatter_input_row_stride_exact_bits(inplace):
    rows, width = 6, 35
    input_pad, input_offset = 5, 2
    selected_rows = [4, 1, 4, 0]
    input_bits = _bit_table(rows, width, offset=3)
    source_bits = _bit_table(len(selected_rows), width, offset=7)
    input_base = torch.zeros((rows, width + input_pad), dtype=torch.int16)
    input_base[:, input_offset : input_offset + width] = input_bits
    device_input = input_base.view(torch.bfloat16).to(_DEVICE)[
        :, input_offset : input_offset + width
    ]
    assert device_input.stride() == (width + input_pad, 1)
    assert device_input.storage_offset() == input_offset
    device_source = _sliced_bf16(source_bits, pad=4, offset=1)
    device_index = _expanded_index(selected_rows, width, torch.int64, stride=29)
    expected = _row_scatter_oracle(input_bits, source_bits, selected_rows)
    with _strict_host_routes():
        if inplace:
            actual = device_input.scatter_(0, device_index, device_source)
            assert actual is device_input
        else:
            actual = torch.scatter(device_input, 0, device_index, device_source)
    _assert_bf16_bits(actual, expected)
    if not inplace:
        _assert_bf16_bits(device_input, input_bits)


@pytest.mark.parametrize("inplace", [False, True], ids=["scatter", "scatter_"])
@pytest.mark.parametrize(
    "index_dtype", [torch.int64, torch.int32], ids=["int64", "int32"]
)
@pytest.mark.parametrize("case", ["partial_width_expanded", "non_expanded"])
def test_bf16_scatter_fallback_paths_match_sequential_bits(inplace, index_dtype, case):
    if index_dtype == torch.int32 and not _supports_int32_index():
        pytest.skip("scatter does not support int32 indices")
    rows, width = 6, 33  # Unaligned BF16 row width (66 bytes).
    input_bits = _bit_table(rows, width, offset=1)
    if case == "partial_width_expanded":
        partial_width = 32
        selected_rows = [4, 1, 4, 2]
        source_bits = _bit_table(len(selected_rows), partial_width, offset=6)
        host_index = (
            torch.tensor(selected_rows, dtype=index_dtype)
            .unsqueeze(1)
            .expand(-1, partial_width)
        )
        device_index = _expanded_index(
            selected_rows, partial_width, index_dtype, stride=19
        )
        assert partial_width < width
        assert device_index.stride() == (19, 0)
    else:
        host_index = torch.tensor(
            [
                [(row * 5 + column * 3) % rows for column in range(width)]
                for row in range(4)
            ],
            dtype=index_dtype,
        )
        source_bits = _bit_table(host_index.shape[0], width, offset=9)
        device_index = host_index.to(_DEVICE)
        assert device_index.stride() == (width, 1)
    assert host_index.shape == source_bits.shape
    device_input = _bf16_device(input_bits)
    device_source = _sliced_bf16(source_bits, pad=3, offset=1)
    expected = _element_scatter_oracle(input_bits, host_index, source_bits)
    assert not torch.equal(expected, input_bits)
    with _strict_host_routes():
        if inplace:
            actual = device_input.scatter_(0, device_index, device_source)
            assert actual is device_input
        else:
            actual = torch.scatter(device_input, 0, device_index, device_source)
    _assert_bf16_bits(actual, expected)
    if not inplace:
        _assert_bf16_bits(device_input, input_bits)
