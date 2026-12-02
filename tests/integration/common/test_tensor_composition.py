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
def test_remainder_matches_cpu_with_infinite_divisors(dtype):
    tiny = torch.nextafter(torch.tensor(0, dtype=dtype), torch.tensor(1, dtype=dtype))
    values = torch.tensor(
        [
            -float("inf"),
            -3.0,
            -tiny.item(),
            -0.0,
            0.0,
            tiny.item(),
            3.0,
            float("inf"),
            float("nan"),
        ],
        dtype=dtype,
    ).reshape(-1, 1)
    divisors = torch.tensor([-float("inf"), float("inf")], dtype=dtype)
    device = values.to("flagos:0")
    device_divisors = divisors.to(device.device)
    results = [
        (torch.remainder(device, device_divisors), torch.remainder(values, divisors))
    ]
    results.extend(
        (torch.remainder(device, divisor), torch.remainder(values, divisor))
        for divisor in (-float("inf"), float("inf"))
    )
    results.extend(
        (torch.remainder(value, device_divisors), torch.remainder(value, divisors))
        for value in (-3.0, -0.0, 0.0, 3.0, float("inf"), float("nan"))
    )
    for actual, expected in results:
        assert actual.device == device.device
        actual = actual.cpu()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        zeros = expected == 0
        assert torch.equal(actual[zeros].signbit(), expected[zeros].signbit())


@pytest.mark.anyplatform
def test_remainder_preserves_dividend_sign_on_exact_zero():
    host = torch.tensor([-6.0, -3.0, -0.0, 0.0, 3.0, 6.0]).reshape(-1, 1)
    divisors = torch.tensor([3.0, -3.0, 0.0, -0.0, float("nan")])
    device = host.to("flagos:0")
    expected = torch.remainder(host, divisors)
    actual = torch.remainder(device, divisors.to(device.device))
    assert actual.device == device.device
    actual = actual.cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(actual[zeros].signbit(), expected[zeros].signbit())


@pytest.mark.anyplatform
def test_remainder_classifies_divisors_in_the_result_dtype():
    host = torch.tensor([-2.0, -0.0, 0.0, 2.0], dtype=torch.float16)
    device = host.to("flagos:0")
    mixed = torch.tensor([-float("inf"), float("inf")], dtype=torch.bfloat16)
    for actual, expected in (
        (torch.remainder(device, 1e10), torch.remainder(host, 1e10)),
        (
            torch.remainder(device[:, None], mixed.to(device.device)),
            torch.remainder(host[:, None], mixed),
        ),
    ):
        assert actual.device == device.device
        actual = actual.cpu()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        zeros = expected == 0
        assert torch.equal(actual[zeros].signbit(), expected[zeros].signbit())


@pytest.mark.anyplatform
@pytest.mark.parametrize("tensor_divisor", [False, True], ids=["scalar", "tensor"])
def test_remainder_inplace_preserves_strided_backing(tensor_divisor):
    host = torch.tensor(
        [99, -3.0, 99, -0.0, 99, 0.0, 99, 3.0, 99, float("inf"), 99, float("nan")]
    )
    device = host.to("flagos:0")
    reference = host.as_strided((2, 3), (6, 2), 1)
    target = device.as_strided((2, 3), (6, 2), 1)
    if tensor_divisor:
        divisor = torch.tensor([[float("inf")], [-float("inf")]])
        device_divisor = divisor.to(device.device)
    else:
        divisor = device_divisor = -float("inf")

    reference.remainder_(divisor)
    assert target.remainder_(device_divisor) is target
    assert target.device == device.device
    assert target.stride() == reference.stride()
    actual = device.cpu()
    torch.testing.assert_close(actual, host, rtol=0, atol=0, equal_nan=True)
    zeros = host == 0
    assert torch.equal(actual[zeros].signbit(), host[zeros].signbit())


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
