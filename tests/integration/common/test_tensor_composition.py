# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.nn.functional as F
import torch_fl  # noqa: F401


@pytest.mark.anyplatform
@pytest.mark.parametrize("length", [0, 1025, 17096, 32769])
def test_long_vector_cumsum_preserves_offset_and_alias(length):
    host = torch.arange(length, dtype=torch.int64) % 13 - 6
    if length:
        host[:4] = torch.tensor([2**40, -1, -(2**40), 2])
    expected = torch.cumsum(host, 0)
    device = host.to("flagos:0")
    actual = torch.cumsum(device, -1)
    assert actual.device == device.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    base = torch.full((length + 2,), -17, dtype=torch.int64)
    buffer = base.to(device.device)
    out = buffer[1:-1]
    base[1:-1] = expected
    assert torch.cumsum(device, 0, out=out) is out
    torch.testing.assert_close(buffer.cpu(), base, rtol=0, atol=0)
    assert torch.cumsum(device, 0, out=device) is device
    torch.testing.assert_close(device.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("length,period", [(0, 2), (1025, 1), (17096, 0), (854524, 17)])
def test_vector_mask_coordinates_and_values(length, period):
    host = torch.arange(length + 1, dtype=torch.int64)
    mask = host % period != 0 if period else torch.ones_like(host, dtype=torch.bool)
    values = host.to("flagos:0")[1:]
    selected = mask.to(values.device)[1:]
    coords = torch.nonzero(selected)
    gathered = values[selected]
    assert coords.device == gathered.device == values.device
    torch.testing.assert_close(coords.cpu(), mask[1:].nonzero(), rtol=0, atol=0)
    torch.testing.assert_close(gathered.cpu(), host[1:][mask[1:]], rtol=0, atol=0)


@pytest.mark.anyplatform
def test_advanced_index_update_broadcasts_separated_dimensions():
    host = torch.arange(60).reshape(3, 4, 5)
    device = host.to("flagos:0")
    rows = torch.tensor([[0], [-1]])
    columns = torch.tensor([[4, 0]])
    values = torch.arange(16).reshape(2, 2, 4) - 32
    host[rows, :, columns] = values
    device[rows.to(device.device), :, columns.to(device.device)] = values.to(
        device.device
    )
    torch.testing.assert_close(device.cpu(), host, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_scalar_cube_preserves_input_and_allocates_output():
    host = (torch.arange(561).reshape(17, 33) % 11 - 5).float() / 8
    device = host.to("flagos:0")
    actual = device.pow(3)
    assert actual.device == device.device
    assert actual.data_ptr() != device.data_ptr()
    torch.testing.assert_close(actual.cpu(), host.pow(3), rtol=2e-6, atol=0)
    torch.testing.assert_close(device.cpu(), host, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("counts", [[], [0, 0]])
def test_repeat_interleave_empty_result(counts):
    host = torch.tensor(counts, dtype=torch.long)
    device = host.to("flagos:0")
    actual = torch.repeat_interleave(device)
    assert actual.device == device.device
    torch.testing.assert_close(actual.cpu(), torch.repeat_interleave(host))


@pytest.mark.anyplatform
def test_division_by_broadcast_integer_column():
    host = torch.arange(-6, 6, dtype=torch.float32).reshape(4, 3)
    column = torch.tensor([[17], [-7], [1]], dtype=torch.long)
    device = host.to("flagos:0")
    result = device.t() / column.to(device.device)
    assert result.device == device.device
    torch.testing.assert_close(result.cpu(), host.t() / column, rtol=1e-6, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("counts", [[1, 1], [0, 2], [2, 1]])
def test_repeat_interleave_column_view(counts):
    grid = torch.tensor([[counts[0], 2, 3], [counts[1], 2, 4]])
    repeats = grid.to("flagos:0")[:, 0]
    assert repeats.stride() == (3,)
    actual = torch.repeat_interleave(repeats)
    assert actual.device == repeats.device
    torch.testing.assert_close(actual.cpu(), torch.repeat_interleave(grid[:, 0]))


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("size", [None, 6])
def test_repeat_interleave_vector_counts_and_values(dtype, size):
    counts = torch.tensor([2, 0, 3, 1], dtype=dtype)
    values = torch.tensor([1.0, -2.0, 3.5, 0.0])
    device = values.to("flagos:0").requires_grad_()
    repeats = counts.to(device.device)
    actual = torch.repeat_interleave(device, repeats, output_size=size)
    expected = torch.repeat_interleave(values, counts, output_size=size)
    assert actual.device == device.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    actual.backward(torch.ones_like(actual))
    torch.testing.assert_close(device.grad.cpu(), counts.float(), rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("known", [True, False])
def test_repeat_interleave_crosses_tile_boundaries(known):
    counts = torch.arange(2051, dtype=torch.int64) % 4
    counts[1023:1026] = 0
    counts[1026] = 4097
    expected = torch.repeat_interleave(counts)
    device = counts.to("flagos:0")
    actual = torch.repeat_interleave(
        device, output_size=expected.numel() if known else None
    )
    assert actual.device == device.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_strided_vector_indices(dtype):
    source = torch.arange(17, dtype=torch.int64)
    indices = torch.tensor([6, 5, 0, 5, 6, 4, 3], dtype=dtype)
    x = source.to("flagos:0")[1::2]
    i = indices.to(x.device)[::2]
    ref = source[1::2]
    idx = indices[::2]
    for actual, expected in (
        (x[i], ref[idx]),
        (x[i - len(x)], ref[idx - len(ref)]),
        (x.index_select(-1, i), ref.index_select(-1, idx)),
        (x.index_select(0, i[:0]), ref.index_select(0, idx[:0])),
    ):
        assert actual.device == x.device
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("size", [1, 1025, 17096])
def test_long_vector_factories_and_reductions(size):
    host = torch.arange(size)
    data = torch.arange(size, device="flagos:0")
    ones = torch.ones_like(data)
    zeros = torch.zeros(size, dtype=torch.long, device=data.device)
    mask = data != ones
    for actual, expected in (
        (data, host),
        (ones, torch.ones_like(host)),
        (zeros, torch.zeros_like(host)),
        (mask, host != 1),
        (mask.any(), (host != 1).any()),
        ((data != data).any(), torch.tensor(False)),
        (data.max(), host.max()),
        *zip(data.aminmax(), host.aminmax()),
    ):
        assert actual.device == data.device
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    view = data[1:]
    assert view.zero_() is view
    host[1:].zero_()
    torch.testing.assert_close(data.cpu(), host, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_long_vector_indexing_with_repeated_and_strided_keys():
    host = torch.arange(35)
    keys = torch.tensor([16, 0, 3, 0, 16, 0, 0, 0])
    source = host.to("flagos:0")[1::2]
    indices = keys.to(source.device)[::2]
    expected = host[1::2][keys[::2]]
    for actual in (
        source.gather(-1, indices),
        source.index_select(0, indices),
        source[indices - source.numel()],
    ):
        assert actual.device == source.device
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("size", [0, 4])
def test_vector_gather_strided_indices_and_backward(size):
    source = torch.arange(17, dtype=torch.float32)
    indices = torch.tensor([3, 0, 7, 0, 3, 0, 0, 0])
    host = source[1::2].requires_grad_()
    device = source.to("flagos:0")[1::2].requires_grad_()
    expected = host.gather(-1, indices[::2][:size])
    actual = device.gather(-1, indices.to(device.device)[::2][:size])
    assert actual.device == device.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    expected.backward(torch.ones_like(expected))
    actual.backward(torch.ones_like(actual))
    torch.testing.assert_close(device.grad.cpu(), host.grad, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_leaky_relu_preserves_pointwise_values():
    host = torch.tensor([[-3.125, -1.25, 0.125], [2.0, 0.0, -0.625]])
    data = host.to("flagos:0")
    expected = F.leaky_relu(host, negative_slope=0.2)
    actual = F.leaky_relu(data, negative_slope=0.2)

    assert actual.device == data.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-6, atol=1e-7)


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "shape, chunk", [((1, 16, 4, 64, 128), 2), ((2, 3, 5, 3, 7), 4)]
)
def test_copy_into_strided_attention_chunk(shape, chunk):
    host = torch.full(shape, -1.0)
    device = host.to("flagos:0")
    view = device[:, :, chunk]
    source = torch.arange(view.numel(), dtype=torch.float32).reshape(view.shape)
    values = source.to(device.device)

    host[:, :, chunk].copy_(source)
    result = view.copy_(values)
    assert result is view and result.device == device.device
    assert not view.is_contiguous() and view.storage_offset() > 0
    torch.testing.assert_close(device.cpu(), host, rtol=0, atol=0)
    torch.testing.assert_close(values.cpu(), source, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_silu_after_removing_convolution_padding():
    host = torch.linspace(-4, 4, 6144 * 240).reshape(1, 6144, 240).bfloat16()
    host[:, :, 237:] = 17
    x = host.to("flagos:0")[:, :, :237]
    assert not x.is_contiguous()
    actual = F.silu(x)
    assert actual.device == x.device
    torch.testing.assert_close(actual.cpu(), F.silu(host[:, :, :237]))


@pytest.mark.anyplatform
@pytest.mark.parametrize("transpose", [False, True])
def test_bf16_projection_without_bias(transpose):
    left = torch.arange(246 * 512).reshape(246, 512) % 7 - 3
    right = torch.arange(512 * 256).reshape(512, 256) % 5 - 2
    x = left.bfloat16().to("flagos:0")
    w = right.bfloat16().to(x.device)
    if transpose:
        w = w.t().contiguous().t()
    actual = torch.mm(x, w)
    assert actual.device == x.device
    torch.testing.assert_close(actual.cpu(), (left.float() @ right.float()).bfloat16())


@pytest.mark.anyplatform
@pytest.mark.parametrize("length", [237, 242])
def test_bf16_rotary_parts(length):
    from tests.integration.common._rotary import check_rotary_parts, rotary_parts

    check_rotary_parts(rotary_parts, length, "flagos:0")


@pytest.mark.anyplatform
def test_bf16_patch_projection_bias():
    from tests.integration.common._patch_projection import bf16_patch_projection

    inputs, expected = bf16_patch_projection(2, "flagos:0")
    actual = F.conv3d(*inputs, stride=(2, 16, 16))
    assert actual.device == inputs[0].device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_bf16_vision_projection_broadcast_bias():
    generator = torch.Generator().manual_seed(668)
    x = torch.randn(2344, 4096, generator=generator).bfloat16()
    weight = (torch.randn(1024, 4096, generator=generator) / 64).bfloat16()
    bias = torch.linspace(-1, 1, 1024).bfloat16()
    inputs = x.to("flagos:0")
    actual = F.linear(inputs, weight.to(inputs.device), bias.to(inputs.device))
    assert actual.device == inputs.device and actual.dtype == inputs.dtype
    reference = F.linear(x.float(), weight.float(), bias.float()).bfloat16()
    torch.testing.assert_close(actual.cpu(), reference, rtol=0.02, atol=0.02)


@pytest.mark.anyplatform
@pytest.mark.parametrize("rhs_shape", [(8,), (4, 8)])
def test_add_out_and_inplace_share_destination(rhs_shape):
    left = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    right = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    if rhs_shape == (8,):
        right = right[0]
    x, y = left.to("flagos:0"), right.to("flagos:0")
    expected = left + right
    result = torch.add(x, y)
    assert result.device == x.device
    torch.testing.assert_close(result.cpu(), expected)

    out = torch.empty_like(x)
    ptr = out.data_ptr()
    returned = torch.ops.aten.add.out(x, y, alpha=1, out=out)
    assert returned is out and out.data_ptr() == ptr
    torch.testing.assert_close(out.cpu(), expected)

    ptr = x.data_ptr()
    assert x.add_(y) is x
    assert x.data_ptr() == ptr
    torch.testing.assert_close(x.cpu(), expected)
    x += y
    assert x.data_ptr() == ptr
    torch.testing.assert_close(x.cpu(), expected + right)
    torch.testing.assert_close(y.cpu(), right)


@pytest.mark.anyplatform
def test_fp32_matrix_products_with_shared_operands():
    gen = torch.Generator().manual_seed(0)
    a = torch.randn(64, 128, generator=gen)
    b = torch.randn(32, 128, generator=gen).t()
    bias = torch.randn(32, generator=gen)
    x, y, z = (t.to("flagos:0") for t in (a, b, bias))
    ref = a.double() @ b.double()
    for actual, expected in (
        (torch.mm(x, y), ref),
        (torch.matmul(x, y), ref),
        (torch.bmm(x.unsqueeze(0), y.unsqueeze(0)), ref.unsqueeze(0)),
        (torch.addmm(z, x, y, beta=-0.5, alpha=2), 2 * ref - 0.5 * bias.double()),
    ):
        assert actual.device == x.device
        assert actual.dtype == torch.float32
        assert actual.shape == expected.shape
        error = (actual.cpu().double() - expected).norm() / expected.norm()
        assert error < 1e-3


@pytest.mark.anyplatform
def test_bmm_writes_caller_output():
    host = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) / 16
    device = host.to("flagos:0")
    out = torch.empty((2, 3, 3), device=device.device, dtype=device.dtype)
    result = torch.bmm(device, device.transpose(1, 2), out=out)
    assert result is out
    torch.testing.assert_close(out.cpu(), torch.bmm(host, host.transpose(1, 2)))


@pytest.mark.anyplatform
def test_where_broadcast_resizes_empty_out():
    condition = torch.tensor([True, False]).reshape(2, 1, 1)
    left = torch.arange(3, dtype=torch.float32).reshape(3, 1)
    right = torch.arange(4, dtype=torch.float32) + 10
    expected = torch.where(condition, left, right)
    out = torch.empty(0, device="flagos:0", dtype=left.dtype)
    inputs = [tensor.to(out.device) for tensor in (condition, left, right)]
    result = torch.where(*inputs, out=out)
    assert result is out
    assert result.device == inputs[0].device
    assert result.shape == expected.shape
    assert result.dtype == expected.dtype
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_metadata_views_keep_device_storage():
    host = torch.arange(24, dtype=torch.float32)
    device = host.to("flagos:0")

    def views(base):
        matrix = torch.ops.aten._unsafe_view.default(base, [3, 4, 2])
        rows = matrix[1:]
        transposed = rows.transpose(0, 1)
        return matrix, rows, transposed, torch.view_as_complex(transposed)

    for actual, expected in zip(views(device), views(host)):
        assert actual.device == device.device
        assert actual.stride() == expected.stride()
        assert actual.storage_offset() == expected.storage_offset()
        assert (
            actual.untyped_storage().data_ptr() == device.untyped_storage().data_ptr()
        )
        torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_zero_strided_columns_preserves_neighbors(dtype):
    host = torch.arange(3 * 5 * 132, dtype=torch.float32).reshape(3, 5, 132)
    if dtype.is_complex:
        host = torch.complex(host, host + 1)
    device = host.to("flagos:0")
    target = device[..., 1::2]
    host[..., 1::2].zero_()
    assert target.zero_() is target
    assert target.device == device.device and target.dtype == dtype
    torch.testing.assert_close(device.cpu(), host, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("tensor_value", [False, True], ids=["scalar", "tensor"])
def test_fill_updates_only_the_destination_view(tensor_value):
    host = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    device = host.to("flagos:0")
    expected = host[1:3, 1:5]
    target = device[1:3, 1:5]
    value = torch.tensor(5.000001, dtype=host.dtype) if tensor_value else 5.000001

    expected.fill_(value)

    assert target.fill_(value) is target
    assert target.device == device.device
    assert target.dtype == expected.dtype
    assert target.shape == expected.shape
    assert target.stride() == expected.stride()
    torch.testing.assert_close(device.cpu(), host, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_transpose_view_and_linear():
    host = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    device = host.to("flagos:0")
    weight = device[1:5:2]
    view = weight.transpose(-1, -2)
    expected = host[1:5:2].transpose(-1, -2)
    assert view.device == device.device
    assert view.stride() == expected.stride()
    assert view.storage_offset() == expected.storage_offset()
    assert view.untyped_storage().data_ptr() == device.untyped_storage().data_ptr()
    torch.testing.assert_close(view.cpu(), expected)

    actual = F.linear(device, weight)
    assert actual.device == device.device
    torch.testing.assert_close(actual.cpu(), F.linear(host, host[1:5:2]))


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
@pytest.mark.parametrize("tensor_value", [False, True], ids=["scalar", "tensor"])
@pytest.mark.parametrize("inplace", [False, True])
def test_masked_fill_preserves_the_runtime_value(tensor_value, inplace):
    source = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    mask = torch.tensor([[False, True, True, False]])
    value = torch.tensor(-0.75) if tensor_value else -0.75
    expected = source.masked_fill(mask, value)

    target = source.to("flagos:0")
    device_mask = mask.to(target.device)
    device_value = value.to(target.device) if tensor_value else value
    op = target.masked_fill_ if inplace else target.masked_fill
    actual = op(device_mask, device_value)

    assert (actual is target) == inplace
    assert actual.device == target.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(
        target.cpu(), expected if inplace else source, rtol=0, atol=0
    )


@pytest.mark.anyplatform
def test_fake_fill_preserves_metadata():
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    device = torch.ones((3, 4), device="flagos:0")
    with FakeTensorMode() as mode:
        fake = mode.from_tensor(device)
        assert fake.zero_() is fake
        assert fake.fill_(2) is fake
        assert isinstance(fake, FakeTensor)
        assert fake.device == device.device
        assert fake.shape == device.shape
    torch.testing.assert_close(device.cpu(), torch.ones(3, 4))


@pytest.mark.anyplatform
def test_fp32_self_attention_preserves_sequence_layout():
    generator = torch.Generator().manual_seed(1729)
    host = torch.randn((1, 2, 64, 64), generator=generator)
    device = host.to("flagos:0")
    expected = F.scaled_dot_product_attention(host, host, host)
    actual = F.scaled_dot_product_attention(device, device, device)
    assert actual.device == device.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=2e-5)


@pytest.mark.anyplatform
def test_sdpa_propagates_fake_tensor_metadata():
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    host = torch.zeros((1, 2, 17, 64), dtype=torch.bfloat16)
    device = host.to("flagos:0")
    expected = F.scaled_dot_product_attention(host, host, host)
    expected = expected.transpose(1, 2).contiguous()

    with FakeTensorMode() as mode:
        fake = mode.from_tensor(device)
        actual = F.scaled_dot_product_attention(fake, fake, fake)
        actual = actual.transpose(1, 2).contiguous()

    assert isinstance(actual, FakeTensor)
    assert actual.device == device.device
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.stride() == expected.stride()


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
def test_silu_and_sum_match_shared_cpu_input():
    host = torch.arange(-512, 512, dtype=torch.float32, device="cpu") / 128
    device = torch.device("flagos:0")
    expected = F.silu(host)
    actual = F.silu(host.to(device))
    total = actual.sum()

    assert actual.device == total.device == device
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(total.cpu(), expected.sum(), rtol=1e-6, atol=1e-5)


@pytest.mark.anyplatform
def test_nonzero_resolves_grid_for_expanded_mask():
    host = (torch.arange(31) % 7 == 0).reshape(1, 31, 1)
    device = host.to("flagos:0").expand(1, 31, 257)
    actual = device.nonzero()
    assert actual.device == device.device
    torch.testing.assert_close(actual.cpu(), host.expand(1, 31, 257).nonzero())


@pytest.mark.anyplatform
@pytest.mark.parametrize("inplace", [False, True])
def test_index_add_reads_logical_strides(inplace):
    device = torch.device("flagos:0")
    destination = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    source = (torch.arange(16, dtype=torch.float32) + 1).reshape(4, 4)
    index = torch.tensor([0, 97, 2, 97, 0, 97, 1, 97], dtype=torch.int64)
    dest_view, source_view, index_view = destination.T, source.T, index[::2]
    expected = dest_view.index_add(0, index_view, source_view, alpha=2)

    actual_dest = destination.to(device).as_strided(dest_view.shape, dest_view.stride())
    actual_source = source.to(device).as_strided(
        source_view.shape, source_view.stride()
    )
    actual_index = index.to(device).as_strided(index_view.shape, index_view.stride())
    if inplace:
        result = actual_dest.index_add_(0, actual_index, actual_source, alpha=2)
        assert result is actual_dest
        assert result.stride() == dest_view.stride()
    else:
        result = actual_dest.index_add(0, actual_index, actual_source, alpha=2)
        torch.testing.assert_close(actual_dest.cpu(), dest_view, rtol=0, atol=0)

    assert result.device == device
    assert result.dtype == dest_view.dtype
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_tensor_equality_preserves_dtype_semantics(dtype):
    nan, inf = float("nan"), float("inf")
    left = [nan, nan, 1.0, -0.0, inf, -inf, 1.0, -2.0]
    right = [nan, 1.0, nan, 0.0, inf, inf, 1.0, 2.0]
    host_left = torch.tensor([[0, value] for value in left], dtype=dtype).repeat(
        2, 1, 1
    )
    host_right = torch.tensor(right, dtype=dtype)
    device_left = host_left.to("flagos:0")[:, :, 1]
    device_right = host_right.to("flagos:0")
    expected = torch.eq(host_left[:, :, 1], host_right)
    actual = torch.eq(device_left, device_right)
    assert actual.device == device_left.device
    assert actual.dtype == torch.bool
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("invert", [False, True], ids=["contains", "excludes"])
@pytest.mark.parametrize(
    "count,key_count,step,dtype,assume_unique",
    [
        (9000, 1000, 9, torch.int64, False),
        (1024, 257, 3, torch.float32, True),
        (9000, 257, 3, torch.int64, True),
    ],
    ids=["reported-shape", "small-comparison-tile", "vendor-tile-width"],
)
def test_isin_keeps_matches_from_earlier_tiles(
    count, key_count, step, dtype, assume_unique, invert
):
    elements = torch.arange(count, dtype=dtype)
    device = elements.to("flagos:0")
    keys = slice(None, key_count * step, step)
    expected = torch.isin(
        elements, elements[keys], assume_unique=assume_unique, invert=invert
    )
    actual = torch.isin(
        device,
        device.as_strided((key_count,), (step,)),
        assume_unique=assume_unique,
        invert=invert,
    )
    assert actual.device == device.device
    assert actual.dtype == torch.bool
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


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
@pytest.mark.parametrize("spatial_dims", [1, 2], ids=["1d", "2d"])
@pytest.mark.parametrize("all_zero", [False, True], ids=["asymmetric", "zero"])
def test_reflection_pad_preserves_values_from_a_strided_input(spatial_dims, all_zero):
    shape = (5, 2) if spatial_dims == 1 else (2, 5, 4)
    base = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
    source = base.transpose(-1, -2)
    padding = (1, 2) if spatial_dims == 1 else (2, 1, 1, 0)
    if all_zero:
        padding = (0,) * len(padding)

    device = base.to("flagos:0").transpose(-1, -2)
    assert not device.is_contiguous()
    expected = F.pad(source, padding, mode="reflect")
    actual = F.pad(device, padding, mode="reflect")

    assert actual.device == device.device
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(device.cpu(), source, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "shape,pad,value",
    [
        pytest.param((2, 3, 4), (1, 1, 2, 2), -1.0, id="negative-fill"),
        pytest.param((3, 5, 7), (1, 2, 0, 1), 0.5, id="positive-fill"),
        pytest.param((1, 16, 242, 128), (0, 0, 0, 14), 0.0, id="sequence"),
        pytest.param((1, 16, 242), (0, 14), 0.0, id="sequence-vector"),
        pytest.param((2, 3, 5, 7), (1, 2, 3, 4), 0.0, id="asymmetric"),
        pytest.param((2, 3, 5, 7), (-1, 2, 0, -1), 0.0, id="crop-and-pad"),
    ],
)
def test_constant_pad_nd_non_power_of_two_rows(shape, pad, value):
    host = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
    device = host.to("flagos:0")
    expected = F.pad(host, pad, value=value)
    actual = F.pad(device, pad, value=value)
    assert actual.device == device.device
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(device.cpu(), host, rtol=0, atol=0)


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
@pytest.mark.parametrize("norm_type", [1.0, 2.0])
def test_embedding_renorm_mutates_only_selected_rows(norm_type):
    host = torch.arange(-17, 18, dtype=torch.float32).reshape(5, 7) / 4
    host[4].mul_(0.01)
    indices = torch.tensor([[2, 0, 2], [4, 0, 2]])
    expected = host.clone()
    torch.embedding_renorm_(expected, indices, 1.0, norm_type)

    device = host.to("flagos:0")
    device_indices = indices.to(device.device)
    original_ptr = device.data_ptr()
    result = torch.embedding_renorm_(device, device_indices, 1.0, norm_type)
    assert result.device == device.device
    assert result.data_ptr() == original_ptr
    actual = device.cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(actual[[1, 3, 4]], host[[1, 3, 4]], rtol=0, atol=0)
    torch.testing.assert_close(device_indices.cpu(), indices, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("count", [0, 64, 79])
def test_double_sum_strided_and_accumulation(count):
    host = torch.arange(count * 2, dtype=torch.float64) / 8
    if count:
        host[0:6:2] = torch.tensor([2**30, 1, -(2**30)], dtype=torch.float64)
    device = host.to("flagos:0")
    result = device[::2].sum()
    assert result.device == device.device
    torch.testing.assert_close(result.cpu(), host[::2].sum(), atol=0, rtol=0)


@pytest.mark.anyplatform
def test_empty_sliced_square_sum_dtype_and_backward():
    host = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    expected_input = host.clone().requires_grad_()
    expected = expected_input.narrow(1, 2, 0).square().sum()
    expected.backward()
    actual_input = host.to("flagos:0").requires_grad_()
    actual = actual_input.narrow(1, 2, 0).square().sum()
    assert actual.device == actual_input.device
    assert actual.dtype == expected.dtype and actual.shape == ()
    actual.backward()
    torch.testing.assert_close(actual.detach().cpu(), expected.detach(), rtol=0, atol=0)
    torch.testing.assert_close(
        actual_input.grad.cpu(), expected_input.grad, rtol=0, atol=0
    )
    assert actual_input.grad.device == actual_input.device

    integers = torch.tensor([], dtype=torch.int32, device=actual_input.device)
    default_sum = integers.sum()
    assert default_sum.device == integers.device
    assert default_sum.dtype == torch.int64 and default_sum.shape == ()
    assert default_sum.item() == 0
    explicit_sum = integers.sum(dtype=torch.float32)
    assert explicit_sum.device == integers.device
    assert explicit_sum.dtype == torch.float32 and explicit_sum.shape == ()
    assert explicit_sum.item() == 0


@pytest.mark.anyplatform
def test_eigvals_complex_conjugate_pair():
    host = torch.tensor([[0.0, -2.0], [2.0, 0.0]])
    matrix = host.to("flagos:0")
    actual = torch.linalg.eigvals(matrix)
    assert actual.device == matrix.device
    expected = torch.linalg.eigvals(host)
    # Eigenvalue order is unspecified.
    values = actual.cpu()
    torch.testing.assert_close(
        values[values.imag.argsort()], expected[expected.imag.argsort()]
    )


@pytest.mark.anyplatform
def test_eigvals_batched_transposed_dense():
    # Known real spectrum, including a repeated eigenvalue in the second batch.
    host = torch.tensor(
        [
            [[2.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0]],
            [[3.0, 1.0, 1.0], [1.0, 3.0, 1.0], [1.0, 1.0, 3.0]],
        ]
    )
    matrix = host.to("flagos:0").transpose(-1, -2)
    result = torch.linalg.eigvals(matrix)
    assert result.device == matrix.device
    expected = torch.linalg.eigvals(host.mT)
    assert result.dtype == expected.dtype
    actual = result.cpu()
    torch.testing.assert_close(
        actual.imag, torch.zeros_like(expected.imag), atol=2e-6, rtol=0
    )
    torch.testing.assert_close(actual.real.sort().values, expected.real.sort().values)


@pytest.mark.anyplatform
@pytest.mark.parametrize("step", [1, 2], ids=["contiguous", "strided"])
def test_erfinv_inplace_domain_and_alias(step):
    host = torch.tensor(
        [
            -1.5,
            -1.0,
            -0.99999,
            -0.9999338,
            -0.9980577,
            -0.5,
            0.0,
            0.5,
            0.9980577,
            0.9999338,
            0.99999,
            1.0,
            2.0,
            float("nan"),
        ],
        dtype=torch.float32,
    )
    storage = torch.full((host.numel() * step,), -7.0)
    storage[::step] = host
    device = storage.to("flagos:0")
    values = device[::step]
    assert values.erfinv_() is values
    storage[::step].erfinv_()
    torch.testing.assert_close(device.cpu(), storage, equal_nan=True)


@pytest.mark.anyplatform
def test_ldl_factor_ex_batched_singular():
    host = torch.stack([torch.eye(3), torch.zeros(3, 3)])
    matrix = host.to("flagos:0").transpose(-1, -2)
    result = torch.linalg.ldl_factor_ex(matrix)
    torch.testing.assert_close(result.info.cpu(), torch.linalg.ldl_factor_ex(host).info)
    checked = torch.linalg.ldl_factor_ex(matrix[:1], check_errors=True)
    assert checked.info.device == matrix.device
    torch.testing.assert_close(checked.info.cpu(), torch.zeros(1, dtype=torch.int32))
    with pytest.raises(RuntimeError):
        torch.linalg.ldl_factor_ex(matrix, check_errors=True)


@pytest.mark.anyplatform
@pytest.mark.parametrize("n", [6, 32])
@pytest.mark.parametrize("indefinite", [False, True], ids=["spd", "indefinite"])
def test_ldl_factor_ex_solve_residual(n, indefinite):
    host = torch.diag(torch.arange(1, n + 1, dtype=torch.float32))
    if indefinite:
        # Force a 2x2 pivot with a row interchange.
        host[0, 0] = host[-1, -1] = 0
        host[0, -1] = host[-1, 0] = 2
    matrix = host.to("flagos:0")
    result = torch.linalg.ldl_factor_ex(matrix)
    reference = torch.linalg.ldl_factor_ex(host)
    for actual, expected in zip(result, reference, strict=True):
        assert actual.device == matrix.device
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
    ld, pivots, info = (t.cpu() for t in result)
    torch.testing.assert_close(info, reference.info)
    # Validate the LAPACK pivot encoding before giving it to the CPU solver.
    indices = pivots.tolist()
    i = 0
    while i < n:
        pivot = indices[i]
        if pivot < 0:
            assert i + 1 < n and indices[i + 1] == pivot
            i += 1
        assert i + 1 <= abs(pivot) <= n
        i += 1
    identity = torch.eye(n)
    inverse = torch.linalg.ldl_solve(ld, pivots, identity)
    torch.testing.assert_close(host @ inverse, identity)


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
def test_float64_mm_wide_tiles():
    left = torch.arange(67 * 65, dtype=torch.float64).reshape(67, 65) % 17
    right = torch.arange(65 * 69, dtype=torch.float64).reshape(65, 69) % 13
    left = left / 16 + 2**-35
    right = right / 8 - 2**-37
    expected = torch.mm(left, right)
    result = torch.mm(left.to("flagos:0"), right.to("flagos:0"))
    assert result.device == torch.device("flagos:0")
    torch.testing.assert_close(result.cpu(), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.anyplatform
@pytest.mark.parametrize("rows", [132, 556])
@pytest.mark.parametrize("op", ["bmm", "baddbmm"])
def test_batched_matmul_partial_row_tile(rows, op):
    # Match the three-dimensional launch in FlagTree #1492. All partial
    # sums, including the bias, are integers in [-129, 129] and exact in BF16.
    generator = torch.Generator().manual_seed(617)
    left = torch.randint(-1, 2, (4, rows, 128), generator=generator).float()
    right = torch.randint(-1, 2, (4, 128, 128), generator=generator).float()
    expected = torch.bmm(left, right)
    a = left.to("flagos:0", dtype=torch.bfloat16)
    b = right.to(a)
    assert a.device == b.device == torch.device("flagos:0")
    if op == "baddbmm":
        bias = torch.ones_like(expected).to(a)
        expected = expected + 1
    # A consistently dropped tile can pass a repeat-identity check.
    for _ in range(4):
        result = torch.bmm(a, b) if op == "bmm" else torch.baddbmm(bias, a, b)
        assert result.device == a.device
        assert result.dtype == torch.bfloat16
        assert result.shape == expected.shape
        torch.testing.assert_close(result.cpu().float(), expected, rtol=0, atol=0)

    destination = torch.empty_like(result) if op == "bmm" else bias.clone()
    if op == "bmm":
        assert torch.bmm(a, b, out=destination) is destination
    else:
        assert destination.baddbmm_(a, b) is destination
    assert destination.device == a.device and destination.dtype == a.dtype
    torch.testing.assert_close(destination.cpu().float(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_bmm_preserves_strided_operands_and_out():
    host_left = torch.arange(2 * 7 * 16, dtype=torch.float32).reshape(2, 7, 16) % 11 / 8
    host_right = (
        torch.arange(2 * 9 * 16, dtype=torch.float32).reshape(2, 9, 16) % 13 / 8
    )
    left, right = (x.to("flagos:0") for x in (host_left, host_right))
    expected = torch.bmm(host_left, host_right.transpose(1, 2))
    right = right.transpose(1, 2)

    result = torch.bmm(left, right)
    assert result.device == left.device
    torch.testing.assert_close(result.cpu(), expected, rtol=1e-6, atol=1e-6)

    out = torch.empty(expected.shape, dtype=expected.dtype, device=left.device)
    assert torch.bmm(left, right, out=out) is out
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "lhs_shape,rhs_shape,mode",
    [
        pytest.param((1, 25, 7), (1, 4, 7), "default", id="below-threshold"),
        pytest.param((1, 26, 7), (1, 4, 7), "default", id="left-threshold"),
        pytest.param((5, 7), (1, 26, 7), "default", id="right-threshold-mixed-rank"),
        pytest.param((2, 5, 7), (2, 4, 7), "forced", id="forced-mm"),
        pytest.param((2, 26, 7), (2, 4, 7), "disabled", id="no-mm"),
        pytest.param((0, 5, 7), (1, 4, 7), "forced", id="empty-batch"),
        pytest.param((2, 0, 7), (2, 4, 7), "forced", id="empty-points"),
        pytest.param((2, 5, 0), (2, 4, 0), "forced", id="empty-features"),
        pytest.param((2, 1, 5, 0), (1, 3, 4, 0), "default", id="empty-broadcast"),
        pytest.param((2, 5, 7), (1, 0, 7), "disabled", id="empty-right"),
    ],
)
def test_cdist_batched_compute_modes(lhs_shape, rhs_shape, mode):
    generator = torch.Generator(device="cpu").manual_seed(491)
    lhs = torch.randn(lhs_shape, generator=generator)
    rhs = torch.randn(rhs_shape, generator=generator)
    device = torch.device("flagos:0")
    compute_mode = {
        "default": "use_mm_for_euclid_dist_if_necessary",
        "forced": "use_mm_for_euclid_dist",
        "disabled": "donot_use_mm_for_euclid_dist",
    }[mode]
    expected = torch.cdist(lhs, rhs, compute_mode=compute_mode)
    actual = torch.cdist(lhs.to(device), rhs.to(device), compute_mode=compute_mode)
    assert actual.device == device
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.anyplatform
@pytest.mark.parametrize("direct", [False, True], ids=["cdist", "euclidean-dist"])
def test_cdist_broadcast_strided_gradients(direct):
    generator = torch.Generator(device="cpu").manual_seed(491)
    left = torch.randn(2, 1, 7, 5, generator=generator)
    right = torch.randn(1, 3, 7, 4, generator=generator)
    device = torch.device("flagos:0")
    host_inputs = tuple(t.transpose(-2, -1).requires_grad_() for t in (left, right))
    device_inputs = tuple(
        t.to(device).transpose(-2, -1).requires_grad_() for t in (left, right)
    )
    assert all(not t.is_contiguous() for t in device_inputs)
    if direct:
        expected = torch.ops.aten._euclidean_dist.default(*host_inputs)
        actual = torch.ops.aten._euclidean_dist.default(*device_inputs)
    else:
        expected = torch.cdist(*host_inputs, compute_mode="use_mm_for_euclid_dist")
        actual = torch.cdist(*device_inputs, compute_mode="use_mm_for_euclid_dist")
    assert actual.device == device
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-5)
    weights = torch.randn(expected.shape, generator=generator)
    expected_grads = torch.autograd.grad(expected, host_inputs, weights)
    actual_grads = torch.autograd.grad(actual, device_inputs, weights.to(device))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        assert actual_grad.device == device
        torch.testing.assert_close(
            actual_grad.cpu(), expected_grad, rtol=1e-4, atol=1e-5
        )


@pytest.mark.anyplatform
def test_euclidean_dist_grad_at_zero_distance():
    host = torch.tensor([[[0.0, 0.0], [1.0, 3.0]]])
    device = torch.device("flagos:0")
    host_inputs = (host.requires_grad_(), host.detach().clone().requires_grad_())
    device_inputs = tuple(t.detach().to(device).requires_grad_() for t in host_inputs)
    expected = torch.ops.aten._euclidean_dist.default(*host_inputs)
    actual = torch.ops.aten._euclidean_dist.default(*device_inputs)
    assert actual.device == device
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-5)
    weights = torch.eye(2).unsqueeze(0)
    actual_grads = torch.autograd.grad(actual, device_inputs, weights.to(device))
    expected_grads = torch.autograd.grad(expected, host_inputs, weights)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        assert actual_grad.device == device
        torch.testing.assert_close(actual_grad.cpu(), expected_grad, rtol=0, atol=0)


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
@pytest.mark.parametrize(
    "parts",
    [
        pytest.param([3.0, -4.0], id="scalar"),
        pytest.param(
            [
                [[3.0, 4.0], [-1.0, -1.0], [0.0, -2.0]],
                [[1.0, 0.0], [2.0, 7.0], [-0.0, 0.0]],
            ],
            id="matrix",
        ),
    ],
)
def test_complex_abs_returns_real_magnitudes(parts):
    host_parts = torch.tensor(parts, dtype=torch.float32)
    device = torch.device("flagos:0")
    expected = torch.view_as_complex(host_parts).abs()
    actual = torch.view_as_complex(host_parts.to(device)).abs()

    assert actual.device == device
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_complex_out_broadcast_preserves_strided_storage(dtype):
    real = torch.arange(6, dtype=dtype).reshape(2, 3)[:, :1]
    imag = torch.arange(3, dtype=dtype)
    expected = torch.complex(real, imag)
    storage = torch.zeros((3, 4), dtype=expected.dtype).to("flagos:0")
    out = storage[:, 1::2].t()
    pointer = out.data_ptr()
    result = torch.complex(real.to(out.device), imag.to(out.device), out=out)
    assert result is out and result.data_ptr() == pointer
    assert result.device == storage.device and result.stride() == (2, 4)
    torch.testing.assert_close(result.cpu(), expected)
    torch.testing.assert_close(
        storage[:, ::2].cpu(), torch.zeros(3, 2, dtype=out.dtype)
    )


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
@pytest.mark.parametrize(
    "shape", [(4, 8), (), (0, 8)], ids=["matrix", "scalar", "empty"]
)
def test_complex_zeros_matches_cpu(shape):
    device = torch.device("flagos:0")
    expected = torch.zeros(shape, dtype=torch.complex64)
    actual = torch.zeros(shape, dtype=expected.dtype, device=device)

    assert actual.device == device
    torch.testing.assert_close(
        actual.cpu(), expected, rtol=0, atol=0, check_stride=True
    )


@pytest.mark.anyplatform
def test_isinf_classifies_special_values():
    largest = torch.finfo(torch.float32).max
    host = torch.tensor(
        [float("inf"), -float("inf"), float("nan"), largest, -largest, 0.0, -0.0, 1.0],
        dtype=torch.float32,
    ).reshape(2, 4)
    source = host.to("flagos:0").T
    actual = torch.isinf(source)
    assert actual.device == source.device
    assert actual.dtype == torch.bool
    torch.testing.assert_close(actual.cpu(), torch.isinf(host.T), rtol=0, atol=0)


@pytest.mark.anyplatform
def test_relu_and_pointwise_out_on_strided_storage():
    host = torch.tensor([[-1.0, -0.0], [float("nan"), 2.0]])
    x = host.to("flagos:0")
    actual = F.relu(x)
    assert actual.device == x.device
    actual_cpu = actual.cpu()
    expected = F.relu(host)
    torch.testing.assert_close(actual_cpu, expected, equal_nan=True)
    assert (
        torch.signbit(actual_cpu[0, 1]).item() == torch.signbit(expected[0, 1]).item()
    )

    integers = torch.tensor([1, 2], dtype=torch.int32).to(x.device)
    with pytest.raises(RuntimeError):
        torch.add(integers, integers, alpha=0.5)

    for op, kwargs in [(torch.add, {"alpha": -2}), (torch.mul, {})]:
        target = torch.empty_like(x).t()
        before = target.data_ptr()
        result = op(x, x[1], out=target, **kwargs)
        assert result is target
        assert result.data_ptr() == before
        assert result.stride() == (1, 2)
        expected = op(host, host[1], **kwargs)
        torch.testing.assert_close(result.cpu(), expected, equal_nan=True)


@pytest.mark.anyplatform
def test_amp_scaler_updates_finite_gradients_and_skips_overflow():
    param = torch.nn.Parameter(torch.tensor([1.0, -2.0], device="flagos:0"))
    optimizer = torch.optim.SGD([param], lr=0.25)
    scaler = torch.amp.GradScaler("flagos", init_scale=8.0, growth_interval=1)
    for value, scale in [(2.0, 16.0), (float("inf"), 8.0)]:
        optimizer.zero_grad(set_to_none=True)
        loss = (param * value).sum()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        assert scaler.get_scale() == scale
        torch.testing.assert_close(param.detach().cpu(), torch.tensor([0.5, -2.5]))


@pytest.mark.anyplatform
def test_amp_linear_optimizer_step():
    x = torch.ones(2, 8)
    weight = torch.nn.Parameter(torch.zeros(4, 8, device="flagos:0"))
    bias = torch.nn.Parameter(torch.zeros(4, device=weight.device))
    optimizer = torch.optim.SGD([weight, bias], lr=0.25)
    scaler = torch.amp.GradScaler("flagos", init_scale=8.0)
    with torch.autocast("flagos", dtype=torch.float16):
        output = F.linear(x.to(weight.device), weight, bias)
        loss = F.mse_loss(output, torch.ones_like(output))
    assert output.device == weight.device
    assert output.dtype == torch.float16
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    # Each output contributes -2 / 8 twice. Both gradients are -0.5.
    for param in (weight, bias):
        torch.testing.assert_close(param.grad.cpu(), torch.full(param.shape, -0.5))
        torch.testing.assert_close(param.detach().cpu(), torch.full(param.shape, 0.125))


@pytest.mark.anyplatform
def test_device_dependency_tokens():
    device = torch.device("flagos:0")
    token = torch.ops.aten._make_dep_token(device=device, dtype=torch.float32)
    assert token.shape == ()
    assert token.device == device
    token.fill_(3)
    result = torch.ops.aten._functional_assert_async.msg(token, "expected true", token)
    assert result.device == device
    assert result.data_ptr() != token.data_ptr()
    torch.testing.assert_close(result.cpu(), torch.tensor(3.0))


@pytest.mark.anyplatform
def test_retired_host_views_preserve_device_storage():
    host = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    device = host.to("flagos:0")

    def views(x):
        yield torch.ops.aten.alias(x)
        yield torch.ops.aten.lift(x)
        yield torch.ops.aten.lift_fresh(x)
        yield torch.ops.aten._reshape_alias(x, [2, 12], [12, 1])
        yield x.detach().t_()
        yield x.detach().unsqueeze_(1)
        yield x.unsqueeze(0)
        yield x.narrow(1, 1, 2)
        yield x.unfold(1, 3, 2)
        yield x.flatten()
        yield x.unflatten(0, (2, 2))
        yield x.expand(2, 4, 6)
        yield x[:1].expand_as(x)
        yield torch.broadcast_to(x, (2, 4, 6))
        yield from torch.broadcast_tensors(x, x[:1])
        yield from x.unbind(0)
        yield from torch.tensor_split(x, 2)
        yield from torch.dsplit(x.unsqueeze(0), 2)
        yield from torch.hsplit(x, 2)
        yield from torch.vsplit(x, 2)
        yield from x.chunk(2)
        yield from torch.unsafe_chunk(x, 2)
        yield from x.split([1, 3])
        yield from torch.ops.aten.unsafe_split_with_sizes(x, [1, 3])

    for actual, expected in zip(views(device), views(host), strict=True):
        assert actual.device == device.device
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert (
            actual.untyped_storage().data_ptr() == device.untyped_storage().data_ptr()
        )
        assert torch.ops.aten.sym_numel(actual) == expected.numel()
        assert torch.ops.aten.sym_storage_offset(actual) == expected.storage_offset()
        for dim, stride in enumerate(expected.stride()):
            assert torch.ops.aten.sym_stride.int(actual, dim) == stride

    out = torch.empty_like(device)
    assert torch.ops.aten.lift.out(device, out=out) is out
    torch.testing.assert_close(out.cpu(), host)


@pytest.mark.anyplatform
@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
def test_cosh_out_preserves_explicit_output(strided):
    host = torch.linspace(-2.0, 2.0, 12).reshape(3, 4)
    device = host.to("flagos:0")
    expected = torch.full((3, 7) if strided else host.shape, -1.0)
    storage = expected.to(device.device)
    out = storage[:, ::2] if strided else storage
    pointer = out.data_ptr()
    torch.cosh(host, out=expected[:, ::2] if strided else expected)
    assert torch.cosh(device, out=out) is out
    assert out.device == device.device
    assert out.data_ptr() == pointer
    torch.testing.assert_close(storage.cpu(), expected)


@pytest.mark.anyplatform
def test_count_nonzero_dim_zero():
    # The Kunlunxin implementation transposes the input for this reduction.
    host = torch.tensor([[0.0, 1.0, -2.0], [0.0, 2.0, 0.0]])
    device = host.to("flagos:0")
    actual = torch.count_nonzero(device, dim=0)
    assert actual.device == device.device
    torch.testing.assert_close(actual.cpu(), torch.count_nonzero(host, dim=0))


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_amp_convolution_and_bce_device_values(dtype):
    x = torch.arange(384, dtype=torch.float32).reshape(2, 3, 8, 8) / 512
    w = torch.arange(108, dtype=torch.float32).reshape(4, 3, 3, 3) / 128
    device = torch.device("flagos:0")
    with torch.autocast("flagos", dtype=dtype):
        actual = F.conv2d(x.to(device), w.to(device))
    assert actual.device == device
    assert actual.dtype == dtype
    expected = F.conv2d(x.to(dtype).float(), w.to(dtype).float())
    torch.testing.assert_close(actual.cpu().float(), expected, rtol=0.01, atol=0.01)

    probabilities = torch.tensor([0.125, 0.25, 0.5, 0.75], dtype=dtype)
    targets = torch.tensor([0, 1, 0, 1], dtype=dtype)
    for reduction in ("none", "mean", "sum"):
        loss = F.binary_cross_entropy(
            probabilities.to(device), targets.to(device), reduction=reduction
        )
        ref = F.binary_cross_entropy(
            probabilities.float(), targets.float(), reduction=reduction
        )
        assert loss.device == device
        assert loss.dtype == dtype
        torch.testing.assert_close(loss.cpu().float(), ref, rtol=0.01, atol=0.001)


@pytest.mark.anyplatform
@pytest.mark.parametrize("transpose", [False, True])
def test_addmm_vector_with_partial_reduction_tile(transpose):
    # Dyadic values keep the reference exact across different reduction orders.
    left = (torch.arange(3 * 4097, dtype=torch.float32).view(3, 4097) % 13 - 6) / 8
    right = (torch.arange(4097, dtype=torch.float32).view(4097, 1) % 7 - 3) / 4
    if transpose:
        left, right = right.t(), left.t()
    bias = torch.tensor([0.25, -0.5, 0.75]).view(left.size(0), right.size(1))
    expected = torch.addmm(bias, left, right)
    args = [t.to("flagos:0") for t in (bias, left, right)]
    actual = torch.addmm(*args)
    assert actual.device == args[0].device
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_mse_loss_backward_matches_cpu(reduction):
    # All values are exact in float32 so the comparison can be exact.
    host_input = torch.tensor([[0.5, -1.0], [1.5, 2.0]], dtype=torch.float32)
    host_target = torch.tensor([[0.0, -0.5], [1.0, 2.5]], dtype=torch.float32)
    if reduction == "none":
        host_grad = torch.tensor([[2.5, -0.5], [0.25, 1.5]], dtype=torch.float32)
    else:
        host_grad = torch.tensor(2.5, dtype=torch.float32)
    reduction_value = {"none": 0, "mean": 1, "sum": 2}[reduction]
    device = torch.device("flagos:0")
    actual = torch.ops.aten.mse_loss_backward(
        host_grad.to(device),
        host_input.to(device),
        host_target.to(device),
        reduction_value,
    )
    expected = torch.ops.aten.mse_loss_backward(
        host_grad, host_input, host_target, reduction_value
    )
    assert actual.device == device
    assert actual.dtype == torch.float32
    assert actual.shape == host_input.shape
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize(
    "values,shape,stride,dtype",
    [
        pytest.param(
            (1, 99, float("nan"), 99, -3, 99),
            (2, 3),
            (3, 1),
            torch.float32,
            id="dense-logical-nan",
        ),
        pytest.param(
            (1, 99, float("nan"), 99, -3, 99),
            (3, 1),
            (2, 1),
            torch.float32,
            id="strided-logical-nan",
        ),
        pytest.param(
            (1, float("nan"), 2, 99, -3, float("nan")),
            (3, 1),
            (2, 1),
            torch.float32,
            id="nan-only-in-storage-holes",
        ),
        pytest.param((float("nan"),) * 6, (2, 3), (3, 1), torch.bfloat16, id="all-nan"),
        pytest.param(
            (-float("inf"), 99, 2, 99, float("inf"), 99),
            (3, 1),
            (2, 1),
            torch.float32,
            id="infinite-extrema",
        ),
        pytest.param(
            (-3, 99, 2, -99, 7, 99), (3, 1), (2, 1), torch.int32, id="integer-view"
        ),
    ],
)
def test_aminmax_uses_logical_global_values(values, shape, stride, dtype, keepdim):
    storage = torch.tensor(values, dtype=dtype)
    device_storage = storage.to("flagos:0")
    host = storage.as_strided(shape, stride)
    device = device_storage.as_strided(shape, stride)

    actual = torch.aminmax(device, keepdim=keepdim)
    expected = torch.aminmax(host, keepdim=keepdim)
    for value, reference in zip(actual, expected):
        assert value.device == device.device
        torch.testing.assert_close(
            value.cpu(), reference, rtol=0, atol=0, equal_nan=True
        )

    outputs = tuple(
        torch.empty(0, dtype=device.dtype, device=device.device) for _ in expected
    )
    returned = torch.aminmax(device, keepdim=keepdim, out=outputs)
    for value, output, reference in zip(returned, outputs, expected):
        assert value is output
        assert value.device == device.device
        torch.testing.assert_close(
            value.cpu(), reference, rtol=0, atol=0, equal_nan=True
        )
    torch.testing.assert_close(
        device_storage.cpu(), storage, rtol=0, atol=0, equal_nan=True
    )


@pytest.mark.anyplatform
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_aminmax_out_preserves_strided_destination_views(keepdim, dtype):
    storage = torch.tensor(
        [[99, 1, 99, float("nan"), 99, -3, 99, 4], [99, -5, 99, -2, 99, 7, 99, 1]],
        dtype=dtype,
    ).flatten()
    host = storage.as_strided((2, 4), (8, 2), 1)
    device = storage.to("flagos:0").as_strided((2, 4), (8, 2), 1)
    expected = torch.aminmax(host, dim=-1, keepdim=keepdim)
    for value, reference in zip(
        torch.aminmax(device, dim=-1, keepdim=keepdim), expected
    ):
        assert value.device == device.device
        torch.testing.assert_close(
            value.cpu(), reference, rtol=0, atol=0, equal_nan=True
        )

    backing = [torch.full((6,), -123.0, dtype=device.dtype) for _ in expected]
    device_backing = [values.to(device.device) for values in backing]
    strides = (2, 1) if keepdim else (2,)
    outputs = tuple(
        values.as_strided(reference.shape, strides, 1)
        for values, reference in zip(device_backing, expected)
    )

    returned = torch.aminmax(device, dim=-1, keepdim=keepdim, out=outputs)
    for value, output, reference, host_backing, result in zip(
        returned, outputs, expected, backing, device_backing
    ):
        assert value is output
        assert value.stride() == strides
        assert value.device == device.device
        host_backing.as_strided(reference.shape, strides, 1).copy_(reference)
        torch.testing.assert_close(
            result.cpu(), host_backing, rtol=0, atol=0, equal_nan=True
        )


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "shape,dim,keepdim",
    [((), 0, True), ((), -1, False), ((0, 3), 1, False), ((0, 3), 1, True)],
    ids=["scalar-dim", "scalar-negative-dim", "empty-output", "empty-keepdim"],
)
def test_aminmax_out_handles_scalar_and_empty_results(shape, dim, keepdim):
    host = torch.full(shape, -3.5)
    device = host.to("flagos:0")
    expected = torch.aminmax(host, dim=dim, keepdim=keepdim)
    for value, reference in zip(
        torch.aminmax(device, dim=dim, keepdim=keepdim), expected
    ):
        assert value.device == device.device
        torch.testing.assert_close(value.cpu(), reference, rtol=0, atol=0)

    outputs = tuple(
        torch.empty(0, dtype=device.dtype, device=device.device) for _ in expected
    )

    returned = torch.aminmax(device, dim=dim, keepdim=keepdim, out=outputs)
    for value, output, reference in zip(returned, outputs, expected):
        assert value is output
        assert value.device == device.device
        torch.testing.assert_close(value.cpu(), reference, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_aminmax_global_out_supports_aliased_outputs():
    host = torch.tensor([-3, 2, 9], dtype=torch.int32)
    device = host.to("flagos:0")
    output = device.as_strided((), (), 1)
    reference = host.as_strided((), (), 1)

    torch.aminmax(host, out=(reference, reference))
    returned = torch.aminmax(device, out=(output, output))
    assert returned[0] is output
    assert returned[1] is output
    torch.testing.assert_close(device.cpu(), host, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_copy_transposed_values_into_strided_columns():
    host = torch.arange(30, dtype=torch.bfloat16).reshape(6, 5)
    actual = host.to("flagos:0")
    target = actual[:, 1:4].T
    for offset in (1, 3):
        source = torch.arange(18, dtype=host.dtype).reshape(3, 6) + offset
        host[:, 1:4].T.copy_(source)
        assert target.copy_(source.to(actual.device)) is target
        torch.testing.assert_close(actual.cpu(), host, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("selected", [False, True])
def test_masked_scatter_broadcast_exact_source_on_view(selected):
    base = torch.arange(24, dtype=torch.bfloat16).reshape(4, 6)
    mask = torch.tensor([[selected], [False], [selected]])
    source = torch.arange(16, dtype=base.dtype)[::2] if selected else base.new_empty(0)
    expected = base.clone()
    expected[:, 1::2].T.masked_scatter_(mask, source)

    actual = base.to("flagos:0")
    view = actual[:, 1::2].T
    result = view.masked_scatter_(mask.to(actual.device), source.to(actual.device))
    assert result is view
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_nll_backward_mean_ignores_padding_with_scalar_gradient():
    values = torch.linspace(-2, 1, 40).reshape(4, 10).log_softmax(1)
    labels = torch.tensor([0, -100, 5, 9], dtype=torch.int64)
    seed = torch.tensor(0.5)
    total = torch.tensor(3.0)

    def backward(device):
        return torch.ops.aten.nll_loss_backward.default(
            seed.to(device),
            values.to(device),
            labels.to(device),
            None,
            1,
            -100,
            total.to(device),
        )

    # Reuse the same specialization after changing the labels and total weight.
    for all_ignored in (False, True):
        if all_ignored:
            labels.fill_(-100)
            total.zero_()
        actual = backward("flagos:0")
        assert actual.device == torch.device("flagos:0")
        torch.testing.assert_close(actual.cpu(), backward("cpu"), rtol=1e-4, atol=1e-4)


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_small_mm_reuses_shape_bucket(dtype):
    device = torch.device("flagos:0")
    for m, k, n in ((4, 4, 4), (32, 32, 32), (32, 64, 16), (4, 4, 4)):
        left = torch.arange(m * k, dtype=dtype).reshape(m, k) % 7 - 3
        right = torch.arange(k * n, dtype=dtype).reshape(k, n) % 5 - 2
        actual = torch.mm(left.to(device), right.to(device))
        assert actual.device == device
        torch.testing.assert_close(actual.cpu(), left @ right, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("variant", ["functional", "out", "inplace", "scalar"])
def test_double_division_strided(variant):
    host = torch.tensor([[1.0, -0.0, 3.0], [-1e-200, 5.0, 1e200]], dtype=torch.double).T
    divisor = torch.tensor([8.0, -3.0], dtype=torch.double)
    x = host.to("flagos:0")
    y = divisor.to(x.device)
    if variant == "out":
        storage = torch.ones(3, 4, device=x.device, dtype=x.dtype)
        out = storage[:, ::2]
        result = torch.div(x, y, out=out)
        assert result is out
        torch.testing.assert_close(storage.cpu()[:, 1::2], torch.ones_like(host))
    elif variant == "inplace":
        result = x.div_(y)
        assert result is x
    elif variant == "scalar":
        result = torch.div(x, -3.0)
    else:
        result = torch.div(x, y)
    expected = host / (-3.0 if variant == "scalar" else divisor)
    assert result.device == x.device
    actual = result.cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-15, atol=0)
    torch.testing.assert_close(actual.signbit(), expected.signbit())


@pytest.mark.anyplatform
def test_double_division_resizes_output():
    lhs = torch.tensor([[1.0], [0.0], [float("inf")]], dtype=torch.double)
    rhs = torch.tensor([-0.0, 8.0, float("inf"), float("nan")], dtype=torch.double)
    out = torch.empty(0, device="flagos:0", dtype=lhs.dtype)
    assert torch.div(lhs.to(out.device), rhs.to(out.device), out=out) is out
    torch.testing.assert_close(out.cpu(), lhs / rhs, rtol=0, atol=0, equal_nan=True)


@pytest.mark.anyplatform
@pytest.mark.parametrize("inplace", [False, True])
def test_double_reciprocal_strided(inplace):
    host = torch.tensor(
        [8.0, 3.0, -0.0, 1e-250, -1e200, float("inf")], dtype=torch.double
    ).reshape(2, 3)
    source = host.to("flagos:0").T
    result = source.reciprocal_() if inplace else source.reciprocal()
    assert result.device == source.device
    assert (result is source) == inplace
    expected = host.T.reciprocal()
    torch.testing.assert_close(result.cpu(), expected, rtol=1e-15, atol=0)
    torch.testing.assert_close(result.cpu().signbit(), expected.signbit())


@pytest.mark.anyplatform
def test_reciprocal_preserves_float32_values():
    host = torch.linspace(0.1, 3.1, 257, dtype=torch.float32)
    source = host.to("flagos:0")
    actual = source.reciprocal()
    assert actual.device == source.device
    assert actual.dtype == host.dtype
    torch.testing.assert_close(actual.cpu(), host.reciprocal(), rtol=2e-7, atol=0)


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


@pytest.mark.anyplatform
def test_attention_feed_forward_block():
    generator = torch.Generator().manual_seed(2026)
    shapes = (
        (8, 16),
        (16,),
        (16, 16),
        (16, 16),
        (16, 16),
        (16, 32),
        (32,),
        (32, 16),
    )
    inputs = tuple(
        torch.randint(-8, 9, shape, generator=generator).float() / 32
        for shape in shapes
    )

    def forward(x, bias, wq, wk, wv, up, hidden_bias, down):
        q = torch.addmm(bias, x, wq)
        k = torch.addmm(bias, x, wk)
        v = torch.addmm(bias, x, wv)
        scores = torch.mm(q, k.T) * 0.25
        context = torch.mm(torch.softmax(scores, dim=-1), v)
        h = torch.layer_norm(x + context, (16,))
        z = torch.nn.functional.gelu(torch.addmm(hidden_bias, h, up))
        return h + torch.addmm(bias, z, down)

    expected = forward(*inputs)
    actual = forward(*(tensor.to("flagos:0") for tensor in inputs))

    assert actual.device == torch.device("flagos:0")
    assert actual.dtype == torch.float32
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual.cpu(), expected, rtol=3e-5, atol=3e-5)


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "operation", [torch.sigmoid, torch.tanh, F.silu], ids=["sigmoid", "tanh", "silu"]
)
def test_activation_functions_match_cpu(operation):
    host = torch.tensor(
        [[-8.0, -2.5, -0.125, -0.0], [0.0, 0.125, 2.5, 8.0]], dtype=torch.float32
    )
    host.requires_grad_()
    source = host.detach().to("flagos:0").requires_grad_()
    expected = operation(host)
    actual = operation(source)

    assert actual.device == source.device
    assert actual.dtype == expected.dtype == host.dtype
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(source.detach().cpu(), host.detach(), rtol=0, atol=0)

    upstream = torch.tensor(
        [[-1.5, 0.25, 3.0, -0.5], [0.75, -2.0, 1.25, 4.0]], dtype=torch.float32
    )
    (expected_grad,) = torch.autograd.grad(expected, host, upstream)
    (actual_grad,) = torch.autograd.grad(actual, source, upstream.to(source.device))
    assert actual_grad.device == source.device
    assert actual_grad.dtype == expected_grad.dtype == torch.float32
    assert actual_grad.shape == expected_grad.shape == host.shape
    torch.testing.assert_close(actual_grad.cpu(), expected_grad, rtol=1e-5, atol=1e-6)
