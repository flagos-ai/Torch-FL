# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from math import prod

import pytest
import torch
import torch_fl  # noqa: F401

_CASES = (
    pytest.param(torch.ops.aten.reflection_pad1d, (2, 7), (2, 1), id="1d"),
    pytest.param(torch.ops.aten.reflection_pad2d, (2, 4, 7), (1, 2, 2, 1), id="2d"),
)


@pytest.mark.anyplatform
@pytest.mark.parametrize("op,shape,padding", _CASES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_reflection_pad_out_updates_strided_storage(op, shape, padding, dtype):
    host = torch.arange(prod(shape), dtype=dtype).reshape(shape)
    expected = op.default(host, padding)
    source = host.to("flagos:0")
    # Give the output a nonzero offset and sentinel slots between elements.
    backing = torch.full(
        (*expected.shape[:-1], 2 * expected.shape[-1] + 1), -97, dtype=dtype
    )
    destination = backing.to(source.device)
    out = destination[..., 1::2]
    stride, offset = out.stride(), out.storage_offset()
    backing[..., 1::2] = expected

    assert op.out(source, padding, out=out) is out
    assert out.device == source.device
    assert out.dtype == dtype
    assert out.shape == expected.shape
    assert out.stride() == stride
    assert out.storage_offset() == offset
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(destination.cpu(), backing, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("op,shape,padding", _CASES)
@pytest.mark.parametrize("batch_size,out_size", [(2, 0), (2, 1), (0, 0)])
def test_reflection_pad_out_resizes_destination(
    op, shape, padding, batch_size, out_size
):
    shape = (batch_size, *shape)
    host = torch.arange(prod(shape), dtype=torch.float32).reshape(shape)
    expected = op.default(host, padding)
    source = host.to("flagos:0")
    out = torch.empty((out_size,), dtype=source.dtype, device=source.device)

    assert op.out(source, padding, out=out) is out
    assert out.device == source.device
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_copy_from_and_resize_grows_offset_destination():
    # Exercise the writeback primitive even on lanes with native padding.
    backing = torch.tensor([-97.0, 0.0], dtype=torch.float32, device="flagos:0")
    out = backing[1:]
    for count in (7, 2, 32):
        source = torch.arange(count, dtype=torch.float32)
        torch.ops.aten._copy_from_and_resize.default(source, out)
        assert out.device == backing.device
        assert out.dtype == source.dtype
        assert out.storage_offset() == 1
        assert torch._C._is_alias_of(out, backing)
        torch.testing.assert_close(out.cpu(), source, rtol=0, atol=0)
        torch.testing.assert_close(
            backing.cpu(), torch.tensor([-97.0, 0.0], dtype=source.dtype)
        )
