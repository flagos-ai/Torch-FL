# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Device placement and validation across indexed FlagOS devices."""

import ctypes

import pytest
import torch

import torch_fl


pytestmark = pytest.mark.anyplatform


@pytest.fixture
def devices():
    if torch_fl.flagos.device_count() < 2:
        pytest.skip("Requires two visible devices")
    return torch.device("flagos:0"), torch.device("flagos:1")


def test_explicit_allocation_uses_requested_card(devices):
    host = torch.arange(40).reshape(1, 40)
    for current, target in (devices, devices[::-1]):
        with torch_fl.flagos.device(current):
            tensors = (
                torch.empty(host.shape, dtype=host.dtype, device=target),
                torch.empty_strided(
                    host.shape, host.stride(), dtype=host.dtype, device=target
                ),
                host.to(target),
            )
            for tensor in tensors:
                assert tensor.device == target
                if torch_fl._platform.build_info().vendor == "thead":
                    # PPU can label a pointer with a different logical device
                    # from the physical allocation. Query the SDK ordinal.
                    driver = ctypes.CDLL("libhggc.so")
                    ordinal = ctypes.c_int(-1)
                    status = driver.hgPointerGetAttribute(
                        ctypes.byref(ordinal), 9, ctypes.c_uint64(tensor.data_ptr())
                    )
                    assert status == 0 and ordinal.value == target.index
            torch.testing.assert_close(tensors[-1].cpu(), host)
            assert torch_fl.flagos.current_device() == current.index


def test_add_rejects_mixed_devices(devices):
    first, second = devices
    host = torch.arange(4, dtype=torch.float32)
    left, right = host.to(first), host.to(second)
    calls = [lambda: left + right, lambda: left.add_(right)]
    if torch._C._dispatch_has_kernel_for_dispatch_key("aten::add.out", "PrivateUse1"):
        calls.extend(
            (
                lambda: torch.add(left, right, out=left),
                lambda: torch.add(left, left, out=right),
            )
        )
    if torch._C._dispatch_has_kernel_for_dispatch_key(
        "aten::add.Scalar_out", "PrivateUse1"
    ):
        calls.append(lambda: torch.ops.aten.add.Scalar_out(left, 1, out=right))
    for call in calls:
        with pytest.raises(RuntimeError, match="same device"):
            call()
    torch.testing.assert_close(left.cpu(), host)
    torch.testing.assert_close(right.cpu(), host)


def test_sparse_coo_preserves_device(devices):
    first, second = devices
    indices = torch.tensor([[0, 1]])
    values = torch.tensor([3.0, 4.0])
    host = torch.sparse_coo_tensor(indices, values, (2,))
    with torch_fl.flagos.device(first):
        i, v = indices.to(first), values.to(first)
        x = torch.sparse_coo_tensor(i, v, (2,))
        out = torch.sparse_coo_tensor((2,), device=first)
    with torch_fl.flagos.device(second):
        for result in (
            x.clone(),
            torch.sparse_coo_tensor(i, v, (2,)),
            host.to(first),
            torch.ops.aten._sparse_coo_tensor_with_dims_and_tensors.out(
                1, 0, [2], i, v, out=out
            ),
        ):
            assert result.device == first
            torch.testing.assert_close(result._indices().cpu(), indices)
            torch.testing.assert_close(result._values().cpu(), values)
        assert (
            torch.ops.aten._sparse_coo_tensor_with_dims.out(1, 0, [2], out=out) is out
        )
        assert out.device == first
        assert torch_fl.flagos.current_device() == second.index


def test_peer_scatter_gather(devices):
    from torch.nn.parallel import comm

    for source, peer in (devices, devices[::-1]):
        host = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        data = host.to(source)
        pieces = comm.scatter(data, devices=[source.index, peer.index])
        assert [part.device for part in pieces] == [source, peer]
        result = comm.gather(pieces, destination=source.index)
        assert result.device == source
        torch.testing.assert_close(result.cpu(), host, rtol=0, atol=0)
