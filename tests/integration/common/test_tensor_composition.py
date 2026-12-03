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
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "name,bounds",
    [
        ("clamp", {"min": -0.5, "max": 0.5}),
        ("clamp_min", {"min": -0.5}),
        ("clamp_max", {"max": 0.5}),
    ],
)
def test_clamp_preserves_input_nans_on_a_strided_view(dtype, name, bounds):
    storage = torch.tensor(
        [float("nan"), -float("inf"), -2, -0.0, 0.0, 0.25, 2, float("inf")],
        dtype=dtype,
    )
    host = storage.as_strided((4, 2), (1, 4))
    device = storage.to("flagos:0").as_strided((4, 2), (1, 4))
    operation = getattr(torch, name)

    expected = operation(host, **bounds)
    actual = operation(device, **bounds)
    assert actual.device == device.device
    actual = actual.cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(actual[zeros].signbit(), expected[zeros].signbit())


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "name,bounds",
    [
        pytest.param("clamp", {"min": float("nan")}, id="generic-lower-only"),
        pytest.param("clamp", {"max": -float("nan")}, id="generic-upper-only"),
        pytest.param(
            "clamp", {"min": -float("nan"), "max": 1.0}, id="generic-nan-lower"
        ),
        pytest.param(
            "clamp", {"min": -1.0, "max": float("nan")}, id="generic-nan-upper"
        ),
        pytest.param(
            "clamp", {"min": -float("nan"), "max": -float("nan")}, id="generic-both-nan"
        ),
        pytest.param("clamp_min", {"min": -float("nan")}, id="named-lower"),
        pytest.param("clamp_max", {"max": -float("nan")}, id="named-upper"),
    ],
)
def test_clamp_nan_scalar_bounds_match_pytorch(name, bounds):
    host = torch.tensor([-float("inf"), -2, -0.0, 0.0, float("nan"), 2, float("inf")])
    device = host.to("flagos:0")
    operation = getattr(torch, name)
    expected = operation(host, **bounds)
    actual = operation(device, **bounds)

    assert actual.device == device.device
    actual = actual.cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(actual[zeros].signbit(), expected[zeros].signbit())
    nans = expected.isnan()
    assert torch.equal(actual[nans].signbit(), expected[nans].signbit())


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["both", "lower", "upper"])
def test_clamp_propagates_nans_from_broadcast_tensor_bounds(dtype, mode):
    host = torch.tensor([[float("nan"), -2, 4], [2, 7, -1]], dtype=dtype)
    bounds = {}
    if mode in ("both", "lower"):
        bounds["min"] = torch.tensor([[0], [float("nan")]], dtype=dtype)
    if mode in ("both", "upper"):
        bounds["max"] = torch.tensor([[1, float("nan"), 2]], dtype=dtype)
    device = host.to("flagos:0")
    expected = torch.clamp(host, **bounds)
    actual = torch.clamp(
        device, **{name: x.to(device.device) for name, x in bounds.items()}
    )
    assert actual.device == device.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.anyplatform
@pytest.mark.parametrize("mode", ["scalar", "tensor", "min", "max"])
def test_clamp_inplace_preserves_nans_and_unselected_storage(mode):
    host = torch.tensor(
        [99, float("nan"), 99, -2, 99, 4, 99, 2, 99, 7, 99, -1],
        dtype=torch.float32,
    )
    device = host.to("flagos:0")
    reference = host.as_strided((2, 3), (6, 2), 1)
    target = device.as_strided((2, 3), (6, 2), 1)
    if mode == "tensor":
        lower = torch.tensor([[0.0], [float("nan")]])
        upper = torch.tensor([[1.0, float("nan"), 2.0]])
        reference.clamp_(min=lower, max=upper)
        returned = target.clamp_(
            min=lower.to(device.device), max=upper.to(device.device)
        )
    elif mode == "scalar":
        reference.clamp_(min=-0.5, max=0.5)
        returned = target.clamp_(min=-0.5, max=0.5)
    elif mode == "min":
        reference.clamp_min_(-0.5)
        returned = target.clamp_min_(-0.5)
    else:
        reference.clamp_max_(0.5)
        returned = target.clamp_max_(0.5)
    assert returned is target
    assert target.device == device.device
    assert target.stride() == reference.stride()
    torch.testing.assert_close(device.cpu(), host, rtol=0, atol=0, equal_nan=True)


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
