# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Measured HCU routes, output contracts and device-resident conversions."""

import json
import os
import subprocess
import sys

import pytest
import torch
import torch_fl  # noqa: F401

from tests.integration.ops.backend_conf import routed_backend

pytestmark = [pytest.mark.dcu, pytest.mark.native_source_host, pytest.mark.flaggems]


def test_hcu_first_tensor_initializes_the_caching_allocator():
    code = """
import torch
import torch_fl
value = torch.tensor([1 + 1j], dtype=torch.complex128, device="flagos:0")
assert torch.flagos.memory_allocated(0) >= value.element_size()
torch.testing.assert_close(value.cpu(), torch.tensor([1 + 1j], dtype=value.dtype))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "FLAGOS_USE_CACHING_ALLOCATOR": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_hcu_conj_physical_out_accepts_strided_and_aliased_outputs(dtype):
    values = torch.tensor([[1 + 2j, 3 - 4j], [complex(0, -0.0), -2 + 1j]], dtype=dtype)
    cpu = values.t()
    source = values.to("flagos").t()
    out = torch.empty_like(source)
    original_stride = out.stride()
    input_signs = torch.signbit(torch.view_as_real(cpu))

    for operand, reference, flip_signs in (
        (source, cpu, (False, True)),
        (source.conj(), cpu.conj(), (False, False)),
        (torch._neg_view(source.conj()), torch._neg_view(cpu.conj()), (True, True)),
    ):
        assert torch.conj_physical(operand, out=out) is out
        assert out.stride() == original_stride
        result = out.cpu()
        expected = torch.conj_physical(reference)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        # The CPU complex128 AVX512 negation kernel can lose signed zero.
        expected_signs = input_signs ^ torch.tensor(flip_signs)
        assert torch.equal(
            torch.signbit(torch.view_as_real(result)),
            expected_signs,
        )

    assert torch.conj_physical(source, out=source) is source
    torch.testing.assert_close(source.cpu(), torch.conj_physical(cpu), rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.float64]
)
@pytest.mark.parametrize("op", ["add", "mul", "cat"])
@pytest.mark.parametrize("layout", ["contiguous", "transposed", "resize"])
def test_hcu_out_routes_preserve_storage_and_values(dtype, op, layout):
    cpu = torch.arange(21, dtype=dtype).reshape(3, 7)
    other = torch.arange(7, dtype=dtype).reshape(1, 7)
    a, b = cpu.to("flagos"), other.to("flagos")
    if op == "cat":
        shape = (3, 14)
        expected = torch.cat([cpu, cpu], dim=-1)
    else:
        shape = cpu.shape
        expected = torch.add(cpu, other, alpha=2) if op == "add" else cpu * other
    out = (
        torch.empty(0, dtype=dtype, device="flagos")
        if layout == "resize"
        else torch.empty(tuple(reversed(shape)), dtype=dtype, device="flagos").t()
        if layout == "transposed"
        else torch.empty(shape, dtype=dtype, device="flagos")
    )
    pointer = out.data_ptr()
    if op == "add":
        result = torch.ops.aten.add.out(a, b, alpha=2, out=out)
    elif op == "mul":
        result = torch.ops.aten.mul.out(a, b, out=out)
    else:
        result = torch.ops.aten.cat.out([a, a], -1, out=out)
    assert result is out
    if layout != "resize":
        assert out.data_ptr() == pointer
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(3, 7), (2, 0), (0, 7)])
@pytest.mark.parametrize("keepdim", [False, True])
def test_hcu_mean_out_including_empty_reductions(dtype, shape, keepdim):
    cpu = torch.arange(shape[0] * shape[1], dtype=dtype).reshape(shape)
    value = cpu.to("flagos")
    out = torch.empty(0, device="flagos", dtype=dtype)
    result = torch.ops.aten.mean.out(value, [-1], keepdim, out=out)
    assert result is out
    torch.testing.assert_close(out.cpu(), cpu.mean(-1, keepdim), equal_nan=True)


@pytest.mark.parametrize("op", ["add", "mul"])
def test_hcu_pointwise_out_allows_full_alias_and_rejects_partial_overlap(op):
    cpu = torch.arange(21, dtype=torch.float32).reshape(3, 7)
    a = cpu.to("flagos")
    b = torch.ones_like(a)
    call = getattr(torch.ops.aten, op).out
    assert call(a, b, out=a) is a
    expected = cpu + 1 if op == "add" else cpu
    torch.testing.assert_close(a.cpu(), expected)
    storage = torch.arange(22, dtype=torch.float32).to("flagos")
    with pytest.raises(RuntimeError, match="single memory location|overlap"):
        call(storage[:-1], b.reshape(-1), out=storage[1:])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int64, torch.complex64])
def test_hcu_scatter_add_out_handles_strided_inputs_and_checks_bounds(dtype):
    cpu = torch.ones((6, 4), dtype=dtype)
    source = torch.arange(16).reshape(4, 4).t().to(dtype)
    if dtype.is_complex:
        source = source + 2j * source
    rows = torch.tensor([1, 1, 3, 4], dtype=torch.int32).view(-1, 1)
    index = rows.to("flagos").expand_as(source)
    value, updates = cpu.to("flagos"), source.to("flagos")
    out = torch.empty((4, 6), dtype=dtype, device="flagos").t()
    pointer = out.data_ptr()
    expected = cpu.scatter_add(0, rows.expand_as(source), source)

    result = torch.ops.aten.scatter_add.out(value, 0, index, updates, out=out)
    assert result is out
    assert out.data_ptr() == pointer and out.stride() == (1, 6)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(value.cpu(), cpu, rtol=0, atol=0)

    invalid = torch.full_like(index, -1)
    with pytest.raises(RuntimeError, match="out of bounds"):
        torch.ops.aten.scatter_add.out(value, 0, invalid, updates, out=out)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_hcu_batch_norm_updates_strided_mixed_precision_buffers():
    cpu = torch.linspace(-2, 3, 3 * 4 * 6).reshape(3, 4, 6).bfloat16()[..., ::2]
    weight, bias = torch.linspace(0.5, 1.5, 4), torch.linspace(-0.25, 0.25, 4)
    mean, variance = torch.zeros(8), torch.ones(8)
    device_mean, device_var = mean.to("flagos"), variance.to("flagos")
    value = cpu.to("flagos")
    operation = torch.ops.aten.native_batch_norm.default
    expected = operation(cpu, weight, bias, mean[::2], variance[::2], True, 0.1, 1e-5)
    actual = operation(
        value,
        weight.to("flagos"),
        bias.to("flagos"),
        device_mean[::2],
        device_var[::2],
        True,
        0.1,
        1e-5,
    )
    for device, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(device.cpu(), reference)
    torch.testing.assert_close(device_mean.cpu(), mean)
    torch.testing.assert_close(device_var.cpu(), variance)
    torch.testing.assert_close(value.cpu(), cpu, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_hcu_solve_ex_broadcasts_matrix_rhs_on_current_stream(dtype):
    coefficients = torch.tensor([[[5, 2], [1, 4]]], dtype=dtype)
    rhs = torch.arange(18).reshape(3, 3, 2).mT.to(dtype)
    if dtype.is_complex:
        coefficients = coefficients + 1j * coefficients.mT
        rhs = rhs + 2j * rhs
    expected, expected_info = torch.linalg.solve_ex(
        coefficients, rhs, check_errors=True
    )

    stream = torch.Stream(device="flagos")
    with stream:
        actual, info = torch.linalg.solve_ex(
            coefficients.to("flagos"), rhs.to("flagos"), check_errors=True
        )
    stream.synchronize()

    torch.testing.assert_close(actual.cpu(), expected)
    torch.testing.assert_close(info.cpu(), expected_info)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_hcu_native_gamma_and_dirichlet_share_the_explicit_generator(dtype):
    device = "flagos:0"
    concentration = torch.tensor([0.4, 2.0], dtype=dtype).repeat(8192, 1).to(device)
    generator = torch.Generator(device=device).manual_seed(107)
    initial = generator.get_state()
    default = torch_fl.flagos.get_rng_state(0).clone()

    gamma = torch._standard_gamma(concentration, generator=generator).cpu()
    simplex = torch._sample_dirichlet(concentration, generator=generator).cpu()
    assert torch.equal(torch_fl.flagos.get_rng_state(0), default)
    generator.set_state(initial)
    torch.testing.assert_close(
        gamma,
        torch._standard_gamma(concentration, generator=generator).cpu(),
        rtol=0,
        atol=0,
    )
    assert (gamma > 0).all() and (simplex > 0).all()
    torch.testing.assert_close(
        gamma.mean(dim=0), torch.tensor([0.4, 2.0], dtype=dtype), atol=0.06, rtol=0
    )
    torch.testing.assert_close(
        simplex.sum(dim=-1),
        torch.ones(simplex.shape[0], dtype=dtype),
        rtol=0,
        atol=1e-6,
    )


def test_hcu_native_bernoulli_checks_broadcast_probabilities_on_strided_double_output():
    device = "flagos:0"
    storage = torch.full((1024, 6), -1.0, dtype=torch.float64, device=device)
    output = storage[:, ::2]
    probabilities = torch.tensor([0.0, 0.4, 1.0], dtype=torch.float64, device=device)
    generator = torch.Generator(device=device).manual_seed(301)
    initial = generator.get_state()
    default = torch_fl.flagos.get_rng_state(0).clone()

    assert output.bernoulli_(probabilities, generator=generator) is output
    first = output.cpu()
    generator.set_state(initial)
    torch.testing.assert_close(
        output.bernoulli_(probabilities, generator=generator).cpu(),
        first,
        rtol=0,
        atol=0,
    )
    assert torch.equal(torch_fl.flagos.get_rng_state(0), default)
    assert (first[:, 0] == 0).all() and (first[:, 2] == 1).all()
    assert abs(first[:, 1].mean().item() - 0.4) < 0.09
    assert (storage.cpu()[:, 1::2] == -1).all()
    with pytest.raises(RuntimeError, match="between 0 and 1"):
        output.bernoulli_(torch.tensor(1.1, device=device), generator=generator)
    torch.testing.assert_close(output.cpu(), first, rtol=0, atol=0)


def test_hcu_native_randperm_preserves_strided_output_and_explicit_state():
    n = 262_144
    device = "flagos:0"
    storage = torch.full((n * 2,), -1, dtype=torch.int64, device=device)
    output = storage[::2]
    generator = torch.Generator(device=device).manual_seed(419)
    initial = generator.get_state()
    default = torch_fl.flagos.get_rng_state(0).clone()
    assert torch.randperm(n, generator=generator, out=output) is output
    first = output.cpu()
    assert torch.equal(first.sort().values, torch.arange(n))
    assert (storage.cpu()[1::2] == -1).all()
    generator.set_state(initial)
    assert torch.equal(
        first, torch.randperm(n, device=device, generator=generator).cpu()
    )
    assert torch.equal(torch_fl.flagos.get_rng_state(0), default)
    assert torch.randperm(0, device=device).numel() == 0


def test_hcu_cat_out_rejects_input_alias():
    value = torch.ones(3, 7, device="flagos")
    with pytest.raises(RuntimeError, match="single memory location|overlap"):
        torch.ops.aten.cat.out([value], 0, out=value)


@pytest.mark.parametrize(
    "source_dtype,target_dtype",
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.int64, torch.float32),
        (torch.float16, torch.float64),
        (torch.bfloat16, torch.float64),
        (torch.float32, torch.float64),
        (torch.float64, torch.float16),
        (torch.float64, torch.bfloat16),
        (torch.float64, torch.float32),
    ],
)
def test_hcu_copy_cast_broadcast_and_stream_order(source_dtype, target_dtype):
    cpu = torch.arange(21, dtype=source_dtype).reshape(3, 7).t()
    stream = torch.Stream(device="flagos")
    with stream:
        source = cpu.t().contiguous().to("flagos").t()
        converted = source.to(target_dtype)
        assert converted.stride() == cpu.to(target_dtype).stride()
        target = torch.empty(2, 7, 3, device="flagos", dtype=target_dtype)
        target.copy_(converted)
    stream.synchronize()
    torch.testing.assert_close(target.cpu(), cpu.to(target_dtype).expand(2, 7, 3))


def test_hcu_strided_float64_copy_preserves_bits():
    bits = torch.tensor(
        [[0x3FF0000000000001, -(1 << 63)], [0x7FF8000000000042, 1]],
        dtype=torch.int64,
    )
    expected = torch.zeros(2, 3, dtype=torch.int64)
    expected[:, 1:].copy_(bits.t())
    stream = torch.Stream(device="flagos")
    with stream:
        source = bits.view(torch.float64).to("flagos")
        storage = torch.zeros(2, 3, dtype=torch.float64).to("flagos")
        storage[:, 1:].t().copy_(source)
    stream.synchronize()
    torch.testing.assert_close(
        storage.cpu().view(torch.int64), expected, rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "source_dtype,target_dtype",
    [(torch.float64, torch.bfloat16), (torch.bfloat16, torch.float64)],
)
def test_hcu_fp64_bf16_copy_preserves_strided_storage(source_dtype, target_dtype):
    cpu = torch.tensor(
        [1.0 + 2**-40, (1.0 + 2**-8) + 2**-48, -1e-300, 1e300],
        dtype=torch.float64,
    ).to(source_dtype)
    expected = torch.full((2, 8), 3.125, dtype=target_dtype)
    storage = expected.to("flagos")
    stream = torch.Stream(device="flagos")
    with stream:
        storage[:, ::2].copy_(cpu.to("flagos"))
    stream.synchronize()
    expected[:, ::2].copy_(cpu)
    torch.testing.assert_close(storage.cpu(), expected, rtol=0, atol=0)


def test_hcu_fp64_cast_preserves_autograd():
    source = torch.arange(5, dtype=torch.float32).to("flagos").requires_grad_()
    converted = source.to(torch.float64)
    converted.backward(torch.ones(5, dtype=torch.float64).to("flagos"))
    assert source.grad is not None
    torch.testing.assert_close(source.grad.cpu(), torch.ones(5), rtol=0, atol=0)


def test_hcu_precision_entries_are_installed_without_boxing():
    from torch_fl import _build_config
    from torch_fl.native_host import vendor

    assert _build_config.NATIVE_HOSTS
    assert "boxing" not in _build_config.KERNELS
    record = vendor.audit()
    catalog = json.loads(torch.ops.flagos.native_vendor_catalog("hygon"))
    if _build_config.NATIVE_VENDOR:
        assert record["vendor"] == "hygon"
        assert record["catalog"] == catalog
    else:
        assert record is None
        assert torch_fl.native_host.audit()["backend"]["vendor"] == "hygon"
    assert {
        "bmm",
        "mm",
        "cat",
        "_softmax",
        "mean.dim",
        "random_.from",
        "rsqrt",
    } <= {row["op"] for row in catalog}
    assert all(row["vendor"] == "hygon" for row in catalog)


@pytest.mark.parametrize("op", ["add", "mul", "cat", "mean"])
def test_hcu_out_dtype_promotion_matches_aten(op):
    cpu = torch.tensor(
        [[1.001, 0.002, 3.003], [0.004, 5.005, 0.006]], dtype=torch.bfloat16
    )
    a = cpu.to("flagos")
    out = torch.empty(0, device="flagos", dtype=torch.float32)
    expected = torch.empty(0, dtype=torch.float32)
    if op == "mean":
        torch.ops.aten.mean.out(a, [-1], False, out=out)
        torch.ops.aten.mean.out(cpu, [-1], False, out=expected)
    elif op == "cat":
        torch.ops.aten.cat.out([a, a], -1, out=out)
        torch.ops.aten.cat.out([cpu, cpu], -1, out=expected)
    else:
        getattr(torch.ops.aten, op).out(a, a, out=out)
        getattr(torch.ops.aten, op).out(cpu, cpu, out=expected)
    torch.testing.assert_close(out.cpu(), expected)


def test_hcu_reenabled_functional_routes_keep_aten_validation_and_aliasing():
    value = torch.arange(7, dtype=torch.int64).to("flagos")
    with pytest.raises(RuntimeError, match="alpha"):
        torch.add(value, value, alpha=0.5)
    with pytest.raises(RuntimeError, match="alpha"):
        torch.add(value, value, alpha=True)
    floating = value.float()
    with pytest.raises(RuntimeError, match="alpha"):
        torch.add(floating, floating, alpha=1j)
    with pytest.raises(RuntimeError, match="mean.*dtype|dtype.*mean"):
        torch.mean(value, dim=-1)
    result = torch.cat([value])
    assert result.data_ptr() != value.data_ptr()
    torch.testing.assert_close(result.cpu(), value.cpu())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
@pytest.mark.parametrize(
    "memory_format",
    [torch.preserve_format, torch.contiguous_format, torch.channels_last],
)
def test_hcu_cast_retains_requested_memory_format(dtype, memory_format):
    cpu = torch.arange(120, dtype=dtype).reshape(2, 3, 4, 5).transpose(1, 2)
    target = torch.bfloat16 if dtype == torch.float32 else torch.float32
    source = cpu.transpose(1, 2).contiguous().to("flagos").transpose(1, 2)
    result = source.to(target, memory_format=memory_format)
    expected = cpu.to(target, memory_format=memory_format)
    assert result.data_ptr() != source.data_ptr()
    assert result.stride() == expected.stride()
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scalar", [0.08838834764831845, 0.1, -1.75, 2.0])
def test_hcu_published_source_admits_wrapped_scalar_values(dtype, scalar):
    from torch_fl import native_host

    cpu = torch.randn(1, 16, 1, 24, dtype=dtype)
    value = cpu.to("flagos")
    before = native_host.audit()["source_variant_hits"]["published_mul"]
    with torch.no_grad():
        actual = value * scalar
    torch.testing.assert_close(actual.cpu(), cpu * scalar, rtol=0, atol=0)
    assert native_host.audit()["source_variant_hits"]["published_mul"] == before + 1


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_hcu_complex_randn_replays_the_explicit_generator(dtype):
    device = torch.device("flagos:0")
    generator = torch.Generator(device=device).manual_seed(17)
    state = generator.get_state()
    with torch.no_grad():
        result = torch.randn(8193, device=device, generator=generator, dtype=dtype)
        generator.set_state(state)
        replay = torch.randn(8193, device=device, generator=generator, dtype=dtype)

    reference = torch.randn(
        8193, generator=torch.Generator().manual_seed(17), dtype=dtype
    )
    assert result.device == device
    assert result.dtype == dtype
    actual = torch.view_as_real(result.cpu())
    torch.testing.assert_close(actual, torch.view_as_real(replay.cpu()), rtol=0, atol=0)
    torch.testing.assert_close(
        actual.std(dim=0), torch.view_as_real(reference).std(dim=0), rtol=0, atol=0.075
    )


@pytest.mark.parametrize(
    "dtype,low,high",
    [
        (torch.bool, 0, 2),
        (torch.uint8, 0, 17),
        (torch.int8, -7, 11),
        (torch.int16, -7, 11),
        (torch.int32, -7, 11),
        (torch.int64, -7, 11),
        (torch.float16, -7, 11),
        (torch.bfloat16, -7, 11),
        (torch.float32, -7, 11),
        (torch.float64, -7, 11),
    ],
)
def test_hcu_bounded_random_writes_only_the_strided_output(dtype, low, high):
    device = torch.device("flagos:0")
    generator = torch.Generator(device=device).manual_seed(74)
    storage = torch.zeros((257, 2), dtype=dtype).to(device)
    output = storage[:, 1]
    stream = torch.Stream(device=device)
    with stream:
        assert output.random_(low, high, generator=generator) is output
    stream.synchronize()

    samples = output.cpu()
    assert samples.dtype == dtype
    assert low <= samples.min().item() < samples.max().item() < high
    if dtype.is_floating_point:
        torch.testing.assert_close(samples, samples.trunc(), rtol=0, atol=0)
    torch.testing.assert_close(storage[:, 0].cpu(), torch.zeros(257, dtype=dtype))


@pytest.mark.parametrize(
    "operator,parameters",
    [("cauchy_", (0.0, 1.0)), ("log_normal_", (0.0, 1.0)), ("geometric_", (0.5,))],
)
def test_hcu_distributions_replay_the_explicit_generator_on_a_view(
    operator, parameters
):
    device = torch.device("flagos:0")
    generator = torch.Generator(device=device).manual_seed(74)
    state = generator.get_state()
    storage = torch.zeros((257, 2), device=device)
    output = storage[:, 1]
    draw = getattr(output, operator)
    stream = torch.Stream(device=device)
    with stream:
        assert draw(*parameters, generator=generator) is output
    stream.synchronize()
    samples = output.cpu()
    assert not torch.equal(generator.get_state(), state)
    assert not torch.equal(samples, torch.zeros_like(samples))
    torch.testing.assert_close(storage[:, 0].cpu(), torch.zeros(257))

    generator.set_state(state)
    with stream:
        draw(*parameters, generator=generator)
    stream.synchronize()
    torch.testing.assert_close(output.cpu(), samples, rtol=0, atol=0)


def test_hcu_binomial_broadcast_replays_the_explicit_generator():
    device = torch.device("flagos:0")
    generator = torch.Generator(device=device).manual_seed(74)
    state = generator.get_state()
    count = torch.tensor([[7.0], [13.0]], device=device)
    probability = torch.tensor([[0.0, 0.4, 1.0]], device=device)
    result = torch.binomial(count, probability, generator=generator)
    assert result.device == device
    samples = result.cpu()
    assert samples.shape == (2, 3)
    torch.testing.assert_close(samples[:, 0], torch.zeros(2))
    torch.testing.assert_close(samples[:, 2], torch.tensor([7.0, 13.0]))
    assert not torch.equal(generator.get_state(), state)

    generator.set_state(state)
    replay = torch.binomial(count, probability, generator=generator).cpu()
    torch.testing.assert_close(samples, replay, rtol=0, atol=0)


@pytest.mark.parametrize("low,high", [(0, 2**42), (-(2**52), 2**49), (-(2**63), None)])
def test_hcu_wide_random_replays_the_explicit_generator(low, high):
    device = torch.device("flagos", min(1, torch.flagos.device_count() - 1))
    generator = torch.Generator(device=device).manual_seed(74)
    state = generator.get_state()
    random_from = getattr(torch.ops.aten.random_, "from")
    output = torch.empty(4096, dtype=torch.int64, device=device)
    assert random_from(output, low, high, generator=generator) is output
    samples = output.cpu()
    assert low <= samples.min().item() and samples.max().item() > 2**32
    if high is not None:
        assert samples.max().item() < high
    assert not torch.equal(generator.get_state(), state)

    generator.set_state(state)
    random_from(output, low, high, generator=generator)
    torch.testing.assert_close(output.cpu(), samples, rtol=0, atol=0)


def test_hcu_bounded_randint_replays_the_default_generator():
    device = torch.device("flagos:0")
    state = torch.flagos.get_rng_state(device)
    try:
        explicit = torch.Generator(device=device).manual_seed(74)
        torch.empty(257, dtype=torch.int64, device=device).random_(
            -7, 11, generator=explicit
        )
        assert torch.equal(torch.flagos.get_rng_state(device), state)
        samples = torch.randint(-7, 11, (257,), device=device).cpu()
        assert not torch.equal(torch.flagos.get_rng_state(device), state)
        torch.flagos.set_rng_state(state, device)
        replay = torch.randint(-7, 11, (257,), device=device).cpu()
        torch.testing.assert_close(samples, replay, rtol=0, atol=0)
    finally:
        torch.flagos.set_rng_state(state, device)


def test_hcu_random_range_validation_preserves_generator_state():
    device = torch.device("flagos:0")
    generator = torch.Generator(device=device).manual_seed(74)
    state = generator.get_state()
    empty = torch.empty(0, dtype=torch.int64, device=device)
    assert empty.random_(0, 2, generator=generator) is empty
    with pytest.raises(RuntimeError, match="from=.*to="):
        empty.random_(2, 1, generator=generator)
    assert torch.equal(generator.get_state(), state)

    output = torch.empty(1, dtype=torch.int64, device=device)
    with pytest.raises(RuntimeError, match="Expected a flagos generator"):
        output.random_(0, 2, generator=torch.Generator())
    if torch.flagos.device_count() > 1:
        other = torch.Generator(device="flagos:1")
        with pytest.raises(RuntimeError, match="Expected a generator for flagos:0"):
            output.random_(0, 2, generator=other)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_hcu_index_select_reads_producers_on_the_current_stream(dtype):
    cpu = torch.arange(32, dtype=dtype).reshape(4, 8).t()
    cpu_indices = torch.tensor([5, 0, 2], dtype=torch.int32)
    value = cpu.to("flagos")
    indices = cpu_indices.to("flagos")
    stream = torch.Stream(device="flagos")
    with stream:
        selected = torch.index_select(value + 1, -2, indices + 1)
        result = selected + 2
    stream.synchronize()
    expected = torch.index_select(cpu + 1, -2, cpu_indices + 1) + 2
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


def test_hcu_index_select_checks_bounds_and_handles_empty_indices():
    value = torch.arange(4, dtype=torch.int32).to("flagos")
    assert torch.index_select(
        value, 0, torch.empty(0, dtype=torch.int64, device="flagos")
    ).shape == (0,)
    for index in (-1, 4):
        with pytest.raises(IndexError, match="index out of range"):
            torch.index_select(value, 0, torch.tensor([index], device="flagos"))


def test_hcu_aminmax_out_preserves_strided_storage():
    cpu = torch.arange(24, dtype=torch.int64).reshape(4, 6).t()
    source = cpu.to("flagos")
    lower_storage = torch.full((6, 2), -1, dtype=cpu.dtype, device="flagos")
    upper_storage = torch.full((6, 2), -1, dtype=cpu.dtype, device="flagos")
    lower, upper = lower_storage[:, 1], upper_storage[:, 1]
    output = torch.aminmax(source, dim=-1, out=(lower, upper))
    expected = torch.aminmax(cpu, dim=-1)
    assert output.min is lower and output.max is upper
    torch.testing.assert_close(lower.cpu(), expected.min)
    torch.testing.assert_close(upper.cpu(), expected.max)
    torch.testing.assert_close(lower_storage[:, 0].cpu(), torch.full((6,), -1))
    torch.testing.assert_close(upper_storage[:, 0].cpu(), torch.full((6,), -1))


def test_hcu_aminmax_out_resizes_scalar_reductions():
    cpu = torch.arange(24, dtype=torch.int64).reshape(4, 6)
    source = cpu.to("flagos")
    lower = torch.empty(0, device="flagos", dtype=cpu.dtype)
    upper = torch.empty_like(lower)
    torch.aminmax(source, keepdim=True, out=(lower, upper))
    expected = torch.aminmax(cpu, keepdim=True)
    torch.testing.assert_close(lower.cpu(), expected.min)
    torch.testing.assert_close(upper.cpu(), expected.max)


@pytest.mark.parametrize("cpu_index", [False, True])
def test_hcu_index_fill_handles_strided_negative_and_repeated_indices(cpu_index):
    cpu = torch.arange(24, dtype=torch.int64).reshape(4, 6)
    reference = cpu.t()
    result = cpu.to("flagos").t()
    store = torch.tensor([-1, 75, 0, 75, 0, 75])
    index = store[::2]
    device_index = index if cpu_index else store.to("flagos")[::2]
    pointer = result.data_ptr()
    stream = torch.Stream(device="flagos")
    with stream:
        assert result.index_fill_(-1, device_index, -11) is result
    stream.synchronize()

    reference.index_fill_(-1, index, -11)
    assert result.data_ptr() == pointer
    torch.testing.assert_close(result.cpu(), reference)


def test_hcu_index_fill_accepts_scalar_inputs_and_tensor_values():
    reference = torch.tensor(3, dtype=torch.int64)
    result = reference.to("flagos")
    index = torch.tensor(0)
    value = torch.tensor(17, dtype=torch.int64)
    assert result.index_fill_(0, index.to("flagos"), value.to("flagos")) is result
    reference.index_fill_(0, index, value)
    torch.testing.assert_close(result.cpu(), reference)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_hcu_index_fill_preserves_complex_components(dtype):
    cpu = torch.arange(15).reshape(3, 5).to(dtype) + 2j
    reference = cpu.t()
    result = cpu.to("flagos").t()
    index = torch.tensor([-3, 1])
    assert result.index_fill_(1, index.to("flagos"), -1 + 7j) is result
    reference.index_fill_(1, index, -1 + 7j)
    torch.testing.assert_close(result.cpu(), reference)


def test_hcu_index_fill_rejects_overflow_without_changing_storage():
    cpu = torch.arange(5, dtype=torch.int8)
    result = cpu.to("flagos")
    with pytest.raises(RuntimeError, match="overflow"):
        result.index_fill_(0, torch.tensor([1], device="flagos"), 256)
    torch.testing.assert_close(result.cpu(), cpu)


def test_hcu_advanced_index_out_preserves_strided_storage():
    cpu = torch.arange(60, dtype=torch.float64).reshape(3, 4, 5)
    rows = torch.tensor([-1, 0])
    columns = torch.tensor([[4], [1]])
    out = torch.empty((4, 2, 2), dtype=cpu.dtype, device="flagos").permute(1, 2, 0)
    pointer = out.data_ptr()
    stride = out.stride()
    result = torch.ops.aten.index.Tensor_out(
        cpu.to("flagos"), [rows, None, columns.to("flagos")], out=out
    )
    assert result is out and result.data_ptr() == pointer
    assert result.stride() == stride
    torch.testing.assert_close(result.cpu(), cpu[rows, :, columns], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_hcu_complex_index_select_and_equal_preserve_both_components(dtype):
    real = torch.arange(12, dtype=dtype).reshape(3, 4)
    cpu = torch.complex(real, -real).t()
    value = cpu.to("flagos")
    indices = torch.tensor([2, 0, 2])
    selected = torch.index_select(value, 0, indices.to("flagos"))
    expected = torch.index_select(cpu, 0, indices)
    assert torch.equal(selected, expected.to("flagos"))
    assert not torch.equal(
        selected, cpu.conj().index_select(0, indices).resolve_conj().to("flagos")
    )
    assert not torch.equal(value, real.t().to("flagos"))
    real_value = torch.complex(real, torch.zeros_like(real)).to("flagos")
    assert torch.equal(real_value, real.to("flagos"))
    torch.testing.assert_close(selected.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype,aten_dtype", [(torch.float32, "Float"), (torch.bfloat16, "BFloat16")]
)
@pytest.mark.parametrize("exponent", [2, 2.0])
def test_hcu_floating_square_uses_configured_native_route(dtype, aten_dtype, exponent):
    from torch_fl.native_host import audit, vendor

    cpu = torch.randn(3, 7, dtype=dtype)
    value = cpu.to("flagos")
    uses_vendor = routed_backend("pow.Tensor_Scalar", dtype=aten_dtype) == "hygon"
    vendor_hits = vendor.audit()["hits"]["pow.Tensor_Scalar"] if uses_vendor else None
    before = audit()["source_variant_hits"]["published_mul"]
    with torch.no_grad():
        actual = value.pow(exponent)
    torch.testing.assert_close(actual.cpu(), cpu.pow(exponent), rtol=0, atol=0)
    assert audit()["source_variant_hits"]["published_mul"] == before + int(
        not uses_vendor
    )
    if uses_vendor:
        assert vendor.audit()["hits"]["pow.Tensor_Scalar"] == vendor_hits + 1


@pytest.mark.min_devices(2)
@pytest.mark.parametrize("other_device", [False, True])
@pytest.mark.parametrize("new_stream", [False, True])
def test_hcu_native_precision_restores_device_and_stream(other_device, new_stream):
    from torch_fl.native_host import vendor

    initial = torch_fl.flagos.current_device()
    target = (initial + int(other_device)) % torch_fl.flagos.device_count()
    stream = (
        torch.Stream(device=f"flagos:{target}")
        if new_stream
        else torch.accelerator.current_stream(target)
    )
    # The installed CPU PyTorch wheel uses the shared Native Host launcher.
    # Count its numerical kernels separately from layout copies made by cat.
    uses_vendor = torch_fl._build_config.NATIVE_VENDOR
    if uses_vendor:
        before = vendor.audit()["hits"]
    else:
        before = torch_fl.native_host.enqueue_origins()
    a = torch.arange(24, dtype=torch.float32).reshape(3, 8) * 0.125
    b = torch.arange(40, dtype=torch.float32).reshape(8, 5) * 0.0625
    retained = []
    try:
        with torch.no_grad(), stream:
            fp = (a + 1).to(f"flagos:{target}")
            left, right = a.bfloat16(), b.bfloat16()
            dl, dr = left.to(f"flagos:{target}"), right.to(f"flagos:{target}")
            ba, bb = (
                left.unsqueeze(0).repeat(2, 1, 1),
                right.unsqueeze(0).repeat(2, 1, 1),
            )
            dba, dbb = ba.to(f"flagos:{target}"), bb.to(f"flagos:{target}")
            calls = (
                (lambda: dl @ dr, (left.float() @ right.float()).bfloat16()),
                (
                    lambda: torch.bmm(dba, dbb),
                    torch.bmm(ba.float(), bb.float()).bfloat16(),
                ),
                (lambda: fp.mean(-1), (a + 1).mean(-1)),
                (lambda: fp.rsqrt(), (a + 1).rsqrt()),
                (lambda: fp.softmax(-1), (a + 1).softmax(-1)),
                (lambda: torch.cat([fp.T, fp.T], -1), torch.cat([(a + 1).T] * 2, -1)),
            )
            for call, expected in calls:
                torch_fl.flagos.set_device(initial)
                result = call()
                assert result.device.index == target
                assert torch_fl.flagos.current_device() == initial
                assert (
                    torch.accelerator.current_stream(target).stream_id
                    == stream.stream_id
                )
                retained.append((result, expected))
        stream.synchronize()
        for result, expected in retained:
            torch.testing.assert_close(result.cpu(), expected, rtol=2e-5, atol=1e-6)
        if uses_vendor:
            after = vendor.audit()["hits"]
            for name in ("mm", "bmm", "cat", "mean.dim", "rsqrt", "_softmax"):
                assert after[name] == before[name] + 1
        else:
            after = torch_fl.native_host.enqueue_origins()
            assert after["python"] == before["python"]
            for prefix in (
                "mm_kernel",
                "_bmm_regular_kernel",
                "mean_dim_kernel",
                "rsqrt_func_kernel",
                "softmax_kernel",
                "cat_copy_func_kernel",
            ):
                launches = sum(
                    count - before["native"].get(name, 0)
                    for name, count in after["native"].items()
                    if name.startswith(prefix)
                )
                assert launches == 1, (prefix, launches)
    finally:
        torch_fl.flagos.set_device(initial)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
@pytest.mark.parametrize("layout", ["contiguous", "transposed", "empty"])
@pytest.mark.parametrize("op", ["unsafe_view", "transpose", "unsqueeze", "slice"])
def test_hcu_metadata_adapters_preserve_aten_aliases(dtype, layout, op):
    cpu = torch.arange(0 if layout == "empty" else 21, dtype=dtype).reshape(-1, 7)
    value = cpu.to("flagos")
    if layout == "transposed":
        cpu, value = cpu.t(), value.t()
    calls = {
        "unsafe_view": lambda x: torch.ops.aten._unsafe_view.default(x, [-1]),
        "transpose": lambda x: x.transpose(-1, -2),
        "unsqueeze": lambda x: x.unsqueeze(-1),
        "slice": lambda x: torch.ops.aten.slice.Tensor(x, -1, 1, None, 2),
    }
    if op == "unsafe_view" and layout == "transposed":
        with pytest.raises(RuntimeError, match="view size is not compatible"):
            calls[op](value)
        return
    expected = calls[op](cpu)
    actual = calls[op](value)
    assert actual.untyped_storage()._cdata == value.untyped_storage()._cdata
    assert actual.stride() == expected.stride()
    assert actual.storage_offset() == expected.storage_offset()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def _hcu_stream_state(device):
    from torch_fl.native_host import vendor

    if torch_fl._build_config.NATIVE_VENDOR:
        return vendor._module._stream_state(device)
    # The CPU PyTorch wheel binds the launch stream through the FlagOS guard.
    return torch_fl.flagos.current_device(), torch_fl.flagos.get_raw_stream(device)


@pytest.mark.parametrize("fail", [False, True])
def test_hcu_execution_scope_restores_nested_stream_state(fail):
    device = torch_fl.flagos.current_device()
    original = _hcu_stream_state(device)
    scope = torch_fl.native_host.execution_scope(device)
    stream = torch.Stream(device=f"flagos:{device}")
    assert stream.stream_id != 0
    assert stream.stream_id != torch.accelerator.current_stream(device).stream_id

    def run():
        with scope, torch.no_grad():
            outer = _hcu_stream_state(device)
            assert outer[1] == torch.accelerator.current_stream(device).stream_id
            with stream, torch_fl.native_host.execution_scope(device):
                assert _hcu_stream_state(device)[1] == stream.stream_id
                cpu = torch.arange(8, dtype=torch.float32) + 1
                value = cpu.to(f"flagos:{device}")
                result = value.rsqrt()
                stream.synchronize()
                torch.testing.assert_close(result.cpu(), cpu.rsqrt())
            assert _hcu_stream_state(device) == outer
            if fail:
                raise ValueError("scope exit")

    if fail:
        with pytest.raises(ValueError, match="scope exit"):
            run()
    else:
        run()
    assert _hcu_stream_state(device) == original
    with scope:
        assert _hcu_stream_state(device)[1] == (
            torch.accelerator.current_stream(device).stream_id
        )
    assert _hcu_stream_state(device) == original


@pytest.mark.min_devices(2)
@pytest.mark.parametrize("other_device", [False, True])
def test_hcu_stream_events_and_recorded_storage_lifetime(other_device):
    initial = torch_fl.flagos.current_device()
    device = (initial + 1) % torch_fl.flagos.device_count() if other_device else initial
    producer = torch.Stream(device=f"flagos:{device}")
    consumer = torch.Stream(device=f"flagos:{device}")
    assert producer.stream_id != consumer.stream_id
    cpu = torch.arange(1 << 20, dtype=torch.float32) / (1 << 20)
    source = cpu.to(f"flagos:{device}")
    retained = []
    with torch.no_grad():
        for _ in range(8):
            with producer:
                value = source * 2
                ready = producer.record_event()
            with consumer:
                consumer.wait_event(ready)
                result = value.cos()
                retained.append(result)
            value.record_stream(consumer)
            assert torch_fl.flagos.current_device() == initial
            del value
            with producer:
                replacement = source * 3
            del replacement
    producer.synchronize()
    consumer.synchronize()
    assert producer.query() and consumer.query()
    expected = (cpu * 2).cos()
    for result in retained:
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-5, atol=1e-6)
