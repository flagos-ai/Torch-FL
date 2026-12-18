# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.nn.functional as F
import torch_fl  # noqa: F401
from torch_fl._platform import build_info, detect_platform
from torch_fl.native_host import enqueue_origins


pytestmark = [
    pytest.mark.skipif(
        detect_platform() != "cuda", reason="requires NVIDIA's strict GPU routes"
    ),
    pytest.mark.flaggems_python,
]


def test_equal_and_mul_out_without_cpu_fallback():
    source = torch.arange(24, dtype=torch.float32).reshape(4, 6)[:, ::2]
    left = source.to("flagos:0")
    right = torch.tensor([2.0, 3.0, 4.0]).to(left.device)
    out = torch.empty((3, 4), device=left.device).transpose(0, 1)
    expected = (source * right.cpu()).to(left.device)
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        assert torch.mul(left, right, out=out) is out
        assert torch.equal(out, expected)
        assert not torch.equal(out, left)
        assert not torch.equal(out, expected.flatten())
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)


def test_float_arithmetic_accepts_cpu_scalar_tensors():
    host = torch.linspace(-2, 2, 30).reshape(5, 6)
    device = host.to("flagos:0").t()
    host = host.t()
    scale = torch.tensor(1.01)
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        results = (
            (device - scale, host - scale),
            (scale - device, scale - host),
            (device / scale, host * (1 / scale.item())),
        )
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    for actual, expected in results:
        assert actual.device == device.device
        assert actual.stride() == expected.stride()
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
def test_float_division_by_broadcast_long_without_cpu_fallback():
    base = torch.arange(-6, 6, dtype=torch.float32).reshape(4, 3)
    numerator = base.t()
    divisor = torch.tensor([[2**30 + 1], [-7], [0]], dtype=torch.long)
    left = base.to("flagos:0").t()
    right = divisor.to(left.device)
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        result = left / right
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    expected = numerator / divisor
    assert result.dtype == torch.float32
    assert result.stride() == expected.stride()
    torch.testing.assert_close(
        result.cpu(), expected, rtol=1e-6, atol=0, equal_nan=True
    )


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
def test_fp32_vector_norm_without_cpu_fallback():
    cases = (
        torch.tensor([[3.0, -4.0, 0.0], [0.0, 0.0, -0.0]]),
        torch.tensor([[1.0e20, 1.0e20]]),
        torch.tensor([[1.0, float("nan")]]),
    )
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        for source in cases:
            device = source.to("flagos:0")
            for keepdim in (False, True):
                result = torch.linalg.vector_norm(device, keepdim=keepdim)
                expected = torch.linalg.vector_norm(source, keepdim=keepdim)
                assert result.device == device.device
                torch.testing.assert_close(result.cpu(), expected, equal_nan=True)
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
@pytest.mark.parametrize("mask", [(True, True, True), (False, True, False)])
def test_layer_norm_backward_flattens_rows_without_cpu_fallback(mask):
    x = torch.linspace(-1, 1, 120).reshape(2, 3, 4, 5).transpose(0, 1)
    shape = x.shape[-2:]
    weight = torch.linspace(1, 2, 20).reshape(shape)
    bias = torch.zeros_like(weight)
    grad = torch.linspace(-2, 1, 120).reshape(x.shape)
    _, mean, rstd = torch.native_layer_norm(x, shape, weight, bias, 1e-5)
    backward = torch.ops.aten.native_layer_norm_backward
    expected = backward(grad, x, shape, mean, rstd, weight, bias, mask)
    operands = [tensor.to("flagos:0") for tensor in (grad, x, mean, rstd, weight, bias)]
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        actual = backward(*operands[:2], shape, *operands[2:], mask)
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    for result, reference in zip(actual, expected):
        if reference is None:
            assert result is None
        else:
            assert result.device.type == "flagos"
            torch.testing.assert_close(result.cpu(), reference, rtol=2e-5, atol=2e-5)


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_rowwise_nll_loss_without_cpu_fallback(dtype):
    host = torch.tensor([[-1.0, -2.0], [-3.0, -4.0], [-5.0, -6.0]], dtype=dtype)
    targets = torch.tensor([1, -100, 0])
    upstream = torch.tensor([0.5, 0.0, 1.0, 0.0, -0.25, 0.0], dtype=dtype)
    device = host.to("flagos:0").requires_grad_()
    device_targets = targets.to(device.device)
    device_grad = upstream.to(device.device)[::2]
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        actual = F.nll_loss(device, device_targets, reduction="none")
        actual.backward(device_grad)
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    expected = F.nll_loss(host.requires_grad_(), targets, reduction="none")
    expected.backward(upstream[::2])
    assert actual.device == device.device
    assert device.grad.device == device.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(device.grad.cpu(), host.grad, rtol=0, atol=0)


def test_prod_preserves_large_long_values_without_cpu_fallback():
    host = torch.tensor([[2**30 + 1, 3, 5], [2**27 + 1, 11, 17]])
    source = host.to("flagos:0")
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        result = source.prod(dim=-1, keepdim=True)
        empty = source[:, :0].prod(dim=-1)
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    torch.testing.assert_close(result.cpu(), host.prod(dim=-1, keepdim=True))
    torch.testing.assert_close(empty.cpu(), host[:, :0].prod(dim=-1))


def test_index_selection_and_advanced_indexing_without_cpu_fallback():
    host = torch.arange(60).reshape(3, 4, 5)
    source = host.to("flagos:0")
    rows = torch.tensor([[0], [-1]])
    columns = torch.tensor([[4, 0]])
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        result = source[rows.to(source.device), :, columns.to(source.device)]
        selected = source.index_select(1, torch.tensor([3, 1]).to(source.device))
        values = torch.arange(16).reshape(2, 2, 4) - 32
        source[rows.to(source.device), :, columns.to(source.device)] = values.to(
            source.device
        )
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    torch.testing.assert_close(result.cpu(), host[rows, :, columns])
    torch.testing.assert_close(
        selected.cpu(), host.index_select(1, torch.tensor([3, 1]))
    )
    host[rows, :, columns] = values
    torch.testing.assert_close(source.cpu(), host)


def test_index_copy_preserves_last_write_without_cpu_fallback():
    host = torch.arange(24, dtype=torch.bfloat16).reshape(4, 6).t()
    device = host.to("flagos:0")
    index = torch.tensor([2, 0, 2], device=device.device)
    updates = torch.arange(-18, 0, dtype=host.dtype).reshape(3, 6).t()
    out = torch.empty((4, 6), device=device.device, dtype=host.dtype).t()
    expected = host.clone()
    expected[:, 0] = updates[:, 1]
    expected[:, 2] = updates[:, 2]
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        assert (
            torch.index_copy(device, -1, index, updates.to(device.device), out=out)
            is out
        )
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    assert out.stride() == host.stride()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_small_addmm_writes_to_the_supplied_output_on_device():
    bias = torch.arange(4, dtype=torch.bfloat16)
    left = torch.arange(12, dtype=torch.bfloat16).reshape(4, 3)
    right = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    arguments = [tensor.to("flagos:0") for tensor in (bias, left, right)]
    out = torch.empty((4, 4), device="flagos:0", dtype=bias.dtype)
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        assert torch.addmm(*arguments, out=out) is out
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    torch.testing.assert_close(
        out.cpu(), torch.addmm(bias, left, right), rtol=0, atol=0
    )


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
@pytest.mark.parametrize("use_out", [False, True])
def test_fp32_addmm_with_vector_bias(use_out):
    bias = torch.arange(64, dtype=torch.float32).remainder(5)
    left = torch.arange(32 * 128, dtype=torch.float32).reshape(32, 128).remainder(7)
    right = torch.arange(128 * 64, dtype=torch.float32).reshape(128, 64).remainder(11)
    arguments = [tensor.to("flagos:0") for tensor in (bias, left, right)]
    expected = torch.addmm(bias, left, right, alpha=0.5)
    out = torch.empty(expected.shape, device="flagos:0")
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    precision = torch.backends.cuda.matmul.fp32_precision
    torch.ops.flagos.strict_host_routes(True)
    try:
        torch.backends.cuda.matmul.fp32_precision = "tf32" if use_out else "ieee"
        if use_out:
            actual = torch.addmm(*arguments, alpha=0.5, out=out)
            assert actual is out
        else:
            actual = torch.addmm(*arguments, alpha=0.5)
    finally:
        torch.backends.cuda.matmul.fp32_precision = precision
        torch.ops.flagos.strict_host_routes(not was_allowed)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not build_info().native_hosts, reason="requires NVIDIA Native Host")
def test_fp32_addmm_with_single_output_uses_cublas():
    bias = torch.tensor([2.0])
    left = torch.arange(32 * 1024, dtype=torch.float32).reshape(32, 1024).remainder(7)
    weight = torch.arange(1024, dtype=torch.float32).reshape(1, 1024).remainder(11)
    expected = torch.addmm(bias, left, weight.t())
    arguments = [tensor.to("flagos:0") for tensor in (bias, left, weight)]
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        before = enqueue_origins()["python"]
        actual = torch.addmm(arguments[0], arguments[1], arguments[2].t())
        assert enqueue_origins()["python"] == before
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("layout", [torch.contiguous_format, torch.channels_last])
def test_nearest_exact_uses_device_indices(layout):
    host = torch.arange(30, dtype=torch.bfloat16).reshape(1, 2, 3, 5)
    host = host.contiguous(memory_format=layout)
    source = host.to("flagos:0")
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        result = F.interpolate(source, scale_factor=(2.0, 1.5), mode="nearest-exact")
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)
    expected = F.interpolate(host, scale_factor=(2.0, 1.5), mode="nearest-exact")
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
def test_packed_rows_and_single_gradient_buffer():
    host = torch.arange(17 * 3 * 17).reshape(17, 3, 17).bfloat16()
    rows = torch.tensor([-1, 0, 16, -17, 5, 0])
    updates = torch.randn(
        6, 3, 17, generator=torch.Generator().manual_seed(314)
    ).bfloat16()
    expected = torch.zeros_like(host)
    for row, delta in zip(rows, updates):
        expected[row] += delta
    was_allowed = torch.ops.flagos.cpu_fallback_allowed()
    torch.ops.flagos.strict_host_routes(True)
    try:
        device = torch.device("flagos", 0)
        with torch.Stream(device=device):
            src = host.to(device).requires_grad_()
            selected = src[rows.to(device)]
            selected.backward(updates.to(device))
            assert torch.equal(selected.detach().cpu(), host[rows])
            assert torch.equal(src.grad.cpu(), expected)
            out = torch.empty_like(src.grad)
            assert torch.cat([src.grad], dim=-1, out=out) is out
            assert torch.equal(out.cpu(), expected)
            with pytest.raises(RuntimeError, match="overlap"):
                torch.cat([out], out=out)
            with pytest.raises(IndexError):
                torch.cat([src.grad], dim=3, out=out)
            for divisor in (0.123, 0.9, 1.01, -1.23):
                result = out.float() / divisor
                assert torch.equal(result.cpu(), expected.float() * (1.0 / divisor))
    finally:
        torch.ops.flagos.strict_host_routes(not was_allowed)


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
@pytest.mark.parametrize("spatial", [(9, 13), (5, 9, 13)])
@torch.no_grad()
def test_bf16_vae_convolution(spatial):
    conv = F.conv2d if len(spatial) == 2 else F.conv3d
    x = torch.ones(1, 16, *spatial, dtype=torch.bfloat16)
    weight = torch.ones(16, 16, *([3] * len(spatial)), dtype=x.dtype)
    bias = torch.arange(16).to(x.dtype)
    expected = conv(x.float(), weight.float(), bias.float(), stride=2, padding=1)
    device = torch.device("flagos", 0)
    with torch.Stream(device=device):
        actual = conv(
            x.to(device), weight.to(device), bias.to(device), stride=2, padding=1
        )
        assert torch.equal(actual.cpu(), expected.bfloat16())


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
def test_async_assert_on_side_stream():
    device = torch.device("flagos", 0)
    with torch.Stream(device=device) as stream:
        mask = torch.ones(8, dtype=torch.bool, device=device)
        torch._assert_async(mask.all(), "conditioning mask")
        with pytest.raises(RuntimeError, match="ambiguous"):
            torch._assert_async(mask, "invalid shape")
        stream.synchronize()


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
def test_block_mask_cast_and_log_out():
    device = torch.device("flagos", 0)
    x = torch.tensor([0, 1, 2, 127, 128, 255], dtype=torch.uint8).to(device)
    assert x.view(torch.bool).to(torch.int8).cpu().tolist() == [0, 1, 1, 1, 1, 1]
    assert x.view(torch.int8).int().cpu().tolist() == [0, 1, 2, 127, -128, -1]
    values = torch.tensor([0.0, 0.5, 1.0, 2.0])
    actual = values.to(device)
    torch.log(actual, out=actual)
    torch.testing.assert_close(actual.cpu(), values.log())


@pytest.mark.skipif(not build_info().uses_nvidia_sdk, reason="requires NVIDIA SDK")
def test_explicit_philox_normal_replay():
    gen = torch.ops.torch_fl_rng.make(0)
    gen.manual_seed(32768)
    first = torch.randn(48, 1, 30, 53, device="flagos:0", generator=gen)
    state = gen.get_state()
    assert gen.get_offset() == 4
    second = torch.randn_like(first, generator=gen)
    assert not torch.equal(first.cpu(), second.cpu())
    gen.set_state(state)
    assert torch.equal(torch.randn_like(first, generator=gen).cpu(), second.cpu())
    gen.manual_seed(32768)
    assert torch.equal(torch.randn_like(first, generator=gen).cpu(), first.cpu())
