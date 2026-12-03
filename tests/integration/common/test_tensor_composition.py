# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.nn.functional as F
import torch_fl  # noqa: F401


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_concat_strided_tensors(dtype):
    host = torch.arange(24, dtype=dtype).reshape(4, 6)
    device = host.to("flagos:0")
    expected = torch.cat((host[:, ::2], host[:, 1::2]), dim=-2)
    actual = torch.cat((device[:, ::2], device[:, 1::2]), dim=-2)
    assert actual.device == device.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_nonzero_resolves_grid_for_expanded_mask():
    host = (torch.arange(31) % 7 == 0).reshape(1, 31, 1)
    device = host.to("flagos:0").expand(1, 31, 257)
    actual = device.nonzero()
    assert actual.device == device.device
    torch.testing.assert_close(actual.cpu(), host.expand(1, 31, 257).nonzero())


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.bfloat16, torch.int32, torch.int64]
)
def test_zero_pad_strided_tensor(dtype):
    host = torch.arange(-12, 12, dtype=dtype).reshape(4, 6)
    device = host.to("flagos:0")
    pad = (2, 1, 1, 0)
    expected = F.pad(host[:, ::2], pad, value=0.0)
    actual = F.pad(device[:, ::2], pad, value=0.0)
    assert actual.device == device.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_index_copy_preserves_output_layout():
    host = torch.arange(24, dtype=torch.float32).reshape(4, 6).t()
    device = host.to("flagos:0")
    index = torch.tensor([2, 0])
    updates = torch.arange(-12, 0, dtype=host.dtype).reshape(2, 6).t()
    out = torch.empty((4, 6), device=device.device, dtype=host.dtype).t()
    actual = torch.index_copy(
        device, -1, index.to(device.device), updates.to(device.device), out=out
    )
    assert actual is out
    assert out.stride() == host.stride()
    torch.testing.assert_close(out.cpu(), host.index_copy(-1, index, updates))


@pytest.mark.anyplatform
def test_linear_solve_accepts_vector_and_matrix_rhs():
    matrix = torch.tensor([[2.0, 1.0], [1.0, -1.0]])
    vector = torch.tensor([3.0, 0.0])
    matrix_rhs = torch.tensor([[3.0, 0.0], [0.0, 3.0]])
    batch = torch.stack((matrix, matrix + torch.eye(2)))
    for lhs, rhs in ((matrix, vector), (matrix, matrix_rhs), (batch, matrix_rhs)):
        expected = torch.linalg.solve(lhs, rhs)
        gpu_lhs = lhs.to("flagos:0")
        actual = torch.linalg.solve(gpu_lhs, rhs.to(gpu_lhs.device))
        assert actual.device == gpu_lhs.device
        torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "shape,stride,offset",
    [
        pytest.param((4, 6), (6, 1), 0, id="dense"),
        pytest.param((2, 3), (2, 6), 7, id="strided-offset"),
        pytest.param((0, 3), (2, 6), 7, id="empty"),
    ],
)
def test_complex_views_share_device_storage(shape, stride, offset):
    host_parts = torch.arange(48, dtype=torch.float32).reshape(4, 6, 2) / 8
    host = torch.view_as_complex(host_parts)
    device = torch.empty(host.shape, dtype=host.dtype, device="flagos:0")
    device_parts = torch.view_as_real(device)
    device_parts.copy_(host_parts.to(device.device))

    expected = host.as_strided(shape, stride, offset)
    expected_parts = torch.view_as_real(expected)
    parts = torch.view_as_real(device.as_strided(shape, stride, offset))
    restored = torch.view_as_complex(parts)
    for actual, reference in ((parts, expected_parts), (restored, expected)):
        assert actual.device == device.device
        assert actual.dtype == reference.dtype
        assert actual.shape == reference.shape
        assert actual.stride() == reference.stride()
        assert actual.storage_offset() == reference.storage_offset()
        assert (
            actual.untyped_storage().data_ptr() == device.untyped_storage().data_ptr()
        )

    torch.testing.assert_close(parts.cpu(), expected_parts, rtol=0, atol=0)
    replacement = -expected_parts
    parts.copy_(replacement.to(device.device))
    expected_parts.copy_(replacement)
    torch.testing.assert_close(device_parts.cpu(), host_parts, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_complex_views_preserve_gradients():
    host = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    weights = (host - 5) / 4
    device = host.to("flagos:0").requires_grad_()
    cpu_parts = torch.view_as_real(torch.view_as_complex(host.requires_grad_()))
    device_parts = torch.view_as_real(torch.view_as_complex(device))
    (expected,) = torch.autograd.grad(cpu_parts, host, weights)
    (actual,) = torch.autograd.grad(device_parts, device, weights.to(device.device))
    assert actual.device == device.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_complex_views_reject_invalid_inputs():
    real = torch.empty(3, 4, dtype=torch.float32, device="flagos:0")
    with pytest.raises(RuntimeError, match="only supported for complex tensors"):
        torch.view_as_real(real)
    with pytest.raises(RuntimeError, match="stride.*1"):
        torch.view_as_complex(real.as_strided((3, 2), (4, 2)))


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_round_preserves_layout_of_strided_inputs(dtype):
    host = ((torch.arange(40) - 20) / 4).to(dtype)
    device = host.to("flagos:0")
    layouts = (
        ((8, 5), (1, 8), 0),
        ((4, 4), (8, 2), 1),
        ((4, 4), (2, 8), 1),
        ((1, 4, 1), (97, 1, 103), 1),
        ((0, 4), (8, 2), 1),
    )
    for shape, stride, offset in layouts:
        view = device.as_strided(shape, stride, offset)
        reference = host.as_strided(shape, stride, offset).round()
        actual = view.round()
        assert actual is not view
        assert actual.device == view.device
        assert actual.stride() == reference.stride()
        if actual.numel():
            assert actual.data_ptr() != view.data_ptr()
        torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)

    torch.testing.assert_close(device.cpu(), host, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_round_inplace_preserves_unselected_storage():
    host = (torch.arange(40, dtype=torch.float32) - 20) / 4
    device = host.to("flagos:0")
    view = device.as_strided((4, 4), (8, 2), 1)
    reference = host.as_strided((4, 4), (8, 2), 1)

    reference.round_()
    assert view.round_() is view
    assert view.device == device.device
    assert view.stride() == reference.stride()
    torch.testing.assert_close(device.cpu(), host, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_round_out_writes_only_to_the_destination_view():
    host = (torch.arange(40, dtype=torch.float32) - 20) / 4
    destination = torch.full((40,), 123.0)
    device = host.to("flagos:0")
    device_destination = destination.to(device.device)
    out = device_destination.as_strided((4, 4), (2, 8), 1)
    reference = destination.as_strided((4, 4), (2, 8), 1)

    torch.round(host.as_strided((4, 4), (8, 2), 1), out=reference)
    actual = torch.round(device.as_strided((4, 4), (8, 2), 1), out=out)
    assert actual is out
    assert actual.device == device.device
    assert actual.stride() == reference.stride()
    torch.testing.assert_close(device_destination.cpu(), destination, rtol=0, atol=0)

    resized = torch.empty(0, dtype=device.dtype, device=device.device)
    resized_reference = torch.empty(0, dtype=host.dtype)
    torch.round(host.as_strided((4, 4), (2, 8), 1), out=resized_reference)
    assert torch.round(device.as_strided((4, 4), (2, 8), 1), out=resized) is resized
    assert resized.device == device.device
    torch.testing.assert_close(resized.cpu(), resized_reference, rtol=0, atol=0)
