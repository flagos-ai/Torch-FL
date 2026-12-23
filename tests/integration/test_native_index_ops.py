# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import itertools
import sys
from pathlib import Path

import pytest
import torch
import torch_fl  # noqa: F401
from torch_fl._platform import build_info, detect_platform
from torch_fl.native_host import enqueue_origins

pytestmark = [
    pytest.mark.skipif(
        detect_platform() != "cuda" or not build_info().native_hosts,
        reason="requires NVIDIA Native Host",
    ),
    pytest.mark.flaggems_python,
]


@pytest.fixture
def native_only():
    seen = set()
    prior = sys.getprofile()
    allowed = torch.ops.flagos.cpu_fallback_allowed()

    def record(frame, event, arg):
        if event == "call":
            module = frame.f_globals.get("__name__", "")
            if module in {
                "flag_gems.ops.index_select",
                "flag_gems.ops.isin",
                "flag_gems.ops.nonzero",
                "flag_gems.ops.sum",
                "flag_gems.ops.scatter_reduce",
            }:
                seen.add((module, frame.f_code.co_name))

    torch.ops.flagos.strict_host_routes(True)
    before = enqueue_origins()["python"]
    try:
        with torch.Stream(device="flagos:0"):
            sys.setprofile(record)
            yield
    finally:
        sys.setprofile(prior)
        torch.ops.flagos.strict_host_routes(not allowed)
    assert not seen
    assert enqueue_origins()["python"] == before
    if not torch._C._has_cuda:
        assert "libtorch_cuda.so" not in Path("/proc/self/maps").read_text()


def check(actual, expected):
    assert actual.device.type == "flagos"
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("accumulate", [False, True])
def test_index_put_gpu(native_only, accumulate):
    for dtype in (torch.float32, torch.bfloat16, torch.int64):
        host = torch.arange(24).reshape(3, 4, 2).to(dtype).transpose(0, 1)
        x = host.to("flagos:0")
        idx = torch.tensor([1, 1, -1] if accumulate else [1, 0, -1])
        values = torch.tensor([[2], [1], [7]], dtype=dtype)
        expected = host.clone()
        expected.index_put_((idx,), values, accumulate=accumulate)
        actual = x.index_put_(
            (idx.to(x.device),), values.to(x.device), accumulate=accumulate
        )
        assert actual is x
        check(x, expected)


def test_index_select(native_only):
    for dtype in (torch.int32, torch.int64):
        indices = torch.tensor([1, 0, 1], dtype=dtype)
        for x in (
            torch.arange(24).view(4, 6).t(),
            torch.arange(24).bfloat16().view(2, 3, 4),
        ):
            for d in (0, -1):
                for i in (indices, indices[:0]):
                    check(
                        x.to("flagos:0").index_select(d, i.to("flagos:0")),
                        x.index_select(d, i),
                    )


def test_index_positive_negative(native_only):
    host = torch.arange(24).reshape(3, 4, 2)
    x = host.to("flagos:0")
    for index in (
        torch.tensor([2, 0, 2]),
        torch.tensor([-1, -3, 0]),
        torch.tensor([2, -3, 1]),
    ):
        idx = index.to(x.device)
        check(x[idx], host[index])
        check(x[:, idx], host[:, index])


def test_index_broadcast(native_only):
    host = torch.arange(24).reshape(3, 4, 2)
    x = host.to("flagos:0")
    rows = torch.tensor([[2], [-3], [0]])
    cols = torch.tensor([3, -1])
    check(x[rows.to(x.device), cols.to(x.device)], host[rows, cols])
    index = torch.tensor([[2], [-1]])
    check(x[index.to(x.device)], host[index])


def test_index_transpose(native_only):
    base = torch.arange(24).reshape(4, 3, 2)
    host = base.transpose(0, 1)
    x = base.to("flagos:0").transpose(0, 1)
    assert not x.is_contiguous()
    for index in (
        torch.tensor([2, 0, -1]),
        torch.tensor([-3, 1, 0]),
    ):
        idx = index.to(x.device)
        check(x[idx], host[index])
        check(x[:, idx], host[:, index])
    rows = torch.tensor([[2], [-3]])
    cols = torch.tensor([3, -2, 0])
    check(x[rows.to(x.device), cols.to(x.device)], host[rows, cols])
    row = torch.tensor([2, -3])
    col = torch.tensor([1, -1])
    check(x[row.to(x.device), :, col.to(x.device)], host[row, :, col])


@pytest.mark.parametrize("accumulate", [False, True])
def test_index_put_broadcast_transpose(native_only, accumulate):
    for dtype in (torch.float32, torch.int64):
        base = torch.arange(24, dtype=dtype).reshape(4, 3, 2)
        host = base.transpose(0, 1)
        rows = torch.tensor([[2], [-3]])
        cols = torch.tensor([3, -2, 0])
        values = torch.arange(12, dtype=dtype).reshape(2, 3, 2) + 50
        expected = host.clone()
        expected.index_put_((rows, cols), values, accumulate=accumulate)
        x = base.to("flagos:0").transpose(0, 1)
        assert not x.is_contiguous()
        actual = x.index_put_(
            (rows.to(x.device), cols.to(x.device)),
            values.to(x.device),
            accumulate=accumulate,
        )
        assert actual is x
        check(x, expected)


@pytest.mark.parametrize("inplace", [False, True])
def test_index_copy_preserves_source(native_only, inplace):
    for dtype in (torch.float32, torch.int64):
        base = torch.arange(24, dtype=dtype).reshape(4, 3, 2)
        source_base = torch.arange(100, 112, dtype=dtype).reshape(2, 3, 2)
        host = base.transpose(0, 1)
        source_host = source_base.transpose(0, 1)
        index = torch.tensor([2, 0])
        expected = host.clone()
        expected.index_copy_(1, index, source_host)
        x = base.to("flagos:0").transpose(0, 1)
        source = source_base.to("flagos:0").transpose(0, 1)
        idx = index.to(x.device)
        if inplace:
            actual = x.index_copy_(1, idx, source)
            assert actual is x
            check(x, expected)
        else:
            actual = x.index_copy(1, idx, source)
            check(actual, expected)
            check(x, host)
        check(source, source_host)


def test_isin(native_only):
    x = torch.tensor([[3, -1], [2**45, 7]]).t()
    a = x.to("flagos:0")
    for invert in (False, True):
        for y in (
            torch.tensor([-1, 7, 7], dtype=torch.int32),
            torch.tensor([2**45]),
            x[:0],
        ):
            b = y.to(a.device)
            check(torch.isin(a, b, invert=invert), torch.isin(x, y, invert=invert))
            check(torch.isin(7, b, invert=invert), torch.isin(7, y, invert=invert))
            check(b, y)
        check(torch.isin(a, -1, invert=invert), torch.isin(x, -1, invert=invert))


@pytest.mark.parametrize(
    "dtype", [torch.bool, torch.int32, torch.int64, torch.bfloat16, torch.float32]
)
def test_positions_and_reductions(native_only, dtype):
    x = torch.arange(-12, 12).reshape(2, 3, 4).transpose(0, 1).to(dtype)
    for host in (x, x[:0], x[0, 0, 0], torch.zeros(5, dtype=dtype)):
        a = host.to("flagos:0")
        check(a.nonzero(), host.nonzero())
        check(a.sum(), host.sum())
        if host.ndim == 3:
            for dims in ((0, -1), (1,), ()):
                check(a.sum(dims, keepdim=True), host.sum(dims, keepdim=True))


@pytest.mark.parametrize("length", [1, 15, 16, 257, 32768, 262144])
def test_full_float_mean_uses_native_reduction(native_only, length):
    # The sum of consecutive small integers in each period is zero.
    data = torch.arange(-3, 4, dtype=torch.float32).repeat(length) + 2.0
    x = data.to("flagos:0")
    before = enqueue_origins()
    out = x.mean()
    assert enqueue_origins() == before
    check(out, torch.tensor(2.0))


@pytest.mark.parametrize("keepdim", [True, False])
def test_singleton_mean_owns_output(native_only, keepdim):
    host = torch.arange(121, dtype=torch.float32).view(121, 1)
    x = host.to("flagos:0")
    before = enqueue_origins()
    result = x.mean(-1, keepdim=keepdim)
    assert enqueue_origins() == before
    assert result.data_ptr() != x.data_ptr()
    check(result, host.mean(-1, keepdim=keepdim))


@pytest.mark.parametrize("deterministic", [False, True])
def test_bf16_l2_norm(native_only, deterministic):
    previous = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(deterministic, warn_only=False)
    try:
        shape = (2, 4, 128)
        for axis in range(len(shape)):
            host = torch.zeros(shape, dtype=torch.bfloat16)
            host.select(axis, 0).fill_(3)
            host.select(axis, 1).fill_(4)
            for permutation in itertools.permutations(range(len(shape))):
                transposed = host.permute(permutation)
                x = transposed.to("flagos:0")
                dim = permutation.index(axis)
                expected = torch.full(
                    transposed.shape[:dim] + transposed.shape[dim + 1 :],
                    5,
                    dtype=torch.bfloat16,
                )
                for norm_dim in (dim, dim - x.ndim):
                    check(torch.linalg.vector_norm(x, ord=2, dim=norm_dim), expected)
        for x in (host[:0], host.reshape(-1)[:513], host.transpose(1, 2)):
            check(
                torch.linalg.vector_norm(x.to("flagos:0")), torch.linalg.vector_norm(x)
            )
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=previous_warn_only)
