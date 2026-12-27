# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_fl


@pytest.mark.anyplatform
def test_cpu_normal_rejects_flagos_generator_without_mutation():
    generator = torch.Generator(device="flagos:0").manual_seed(17)
    state = generator.get_state()
    output = torch.arange(8, dtype=torch.float32, device="cpu")
    expected = output.clone()

    with pytest.raises(RuntimeError, match="device type for generator"):
        output.normal_(generator=generator)

    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    assert torch.equal(generator.get_state(), state)


def _generator_device(op, device):
    # Hygon must accept a device generator even if its registration regresses.
    # On other lanes, the installed kernel determines the generator device.
    if torch_fl._platform.build_info().vendor == "hygon" or (
        torch._C._dispatch_has_kernel_for_dispatch_key(op, "PrivateUse1")
    ):
        return device
    return torch.device("cpu")


@pytest.mark.anyplatform
def test_randn_replays_the_explicit_generator():
    device = torch.device("flagos:0")
    seed = 17
    generator = torch.Generator(
        device=_generator_device("aten::randn.generator", device)
    ).manual_seed(seed)
    state = generator.get_state()
    cpu_default = torch.random.get_rng_state()
    device_default = torch.flagos.get_rng_state(device)

    def draw():
        return torch.randn(
            8193, device=device, dtype=torch.float32, generator=generator
        )

    first = draw()
    assert not torch.equal(generator.get_state(), state)
    actual = first.cpu()
    second = draw().cpu()
    generator.set_state(state)
    torch.testing.assert_close(draw().cpu(), actual, rtol=0, atol=0)
    torch.testing.assert_close(draw().cpu(), second, rtol=0, atol=0)
    assert not torch.equal(actual, second)
    assert torch.equal(torch.random.get_rng_state(), cpu_default)
    assert torch.equal(torch.flagos.get_rng_state(device), device_default)

    reference = torch.randn(
        8193, dtype=torch.float32, generator=torch.Generator().manual_seed(seed)
    )
    assert first.device == device
    assert first.dtype == reference.dtype
    assert first.shape == reference.shape
    assert first.layout == reference.layout
    torch.testing.assert_close(
        torch.stack((actual.mean(), actual.std())),
        torch.stack((reference.mean(), reference.std())),
        rtol=0,
        atol=0.075,
    )


@pytest.mark.anyplatform
def test_poisson_replays_the_explicit_generator():
    device = torch.device("flagos:0")
    seed = 17
    rate = torch.full((8192,), 4.0)
    reference = torch.poisson(rate, generator=torch.Generator().manual_seed(seed))
    source = rate.to(device)
    generator = torch.Generator(
        device=_generator_device("aten::poisson", device)
    ).manual_seed(seed)
    state = generator.get_state()
    cpu_default = torch.get_rng_state()
    device_default = torch.flagos.get_rng_state(device)

    first = torch.poisson(source, generator=generator)
    assert first.device == device and first.dtype == reference.dtype
    assert first.shape == reference.shape
    assert not torch.equal(state, generator.get_state())
    actual = first.cpu()
    second = torch.poisson(source, generator=generator).cpu()
    assert not torch.equal(actual, second)
    generator.set_state(state)
    for expected in (actual, second):
        replay = torch.poisson(source, generator=generator)
        torch.testing.assert_close(replay.cpu(), expected, atol=0, rtol=0)
    assert torch.equal(torch.get_rng_state(), cpu_default)
    assert torch.equal(torch.flagos.get_rng_state(device), device_default)
    torch.testing.assert_close(source.cpu(), rate, atol=0, rtol=0)
    assert (actual >= 0).all() and torch.equal(actual, actual.floor())
    torch.testing.assert_close(
        torch.stack((actual.mean(), actual.std())),
        torch.stack((reference.mean(), reference.std())),
        rtol=0,
        atol=0.15,
    )


@pytest.mark.anyplatform
@pytest.mark.parametrize(
    "shape", [(512, 32), (), (0, 8)], ids=["matrix", "scalar", "empty"]
)
def test_complex_rand_samples_both_components(shape):
    device = torch.device("flagos:0")
    dtype = torch.complex64
    reference = torch.rand(
        shape, dtype=dtype, generator=torch.Generator().manual_seed(17)
    )
    actual = torch.rand(shape, dtype=dtype, device=device)

    assert actual.device == device
    assert actual.dtype == reference.dtype
    assert actual.shape == reference.shape
    assert actual.layout == reference.layout
    assert actual.stride() == reference.stride()

    parts = torch.view_as_real(actual.cpu()).reshape(-1, 2)
    assert ((parts >= 0) & (parts < 1)).all()
    if parts.size(0) > 1:
        expected_parts = torch.view_as_real(reference).reshape(-1, 2)
        assert not torch.equal(parts[:, 0], parts[:, 1])
        torch.testing.assert_close(
            parts.mean(0), expected_parts.mean(0), rtol=0, atol=0.03
        )
        torch.testing.assert_close(
            parts.std(0), expected_parts.std(0), rtol=0, atol=0.03
        )


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("like", [False, True], ids=["rand", "rand_like"])
@pytest.mark.parametrize(
    ("shape", "seed"), [((128, 128), 20261026), ((193, 257), 1729)]
)
def test_uniform_factories_keep_the_half_open_range(dtype, like, shape, seed):
    device = torch.device("flagos:0")
    prototype = (
        torch.empty(shape[::-1], device=device, dtype=dtype).t() if like else None
    )
    original_cpu_state = torch.random.get_rng_state()
    original_device_state = torch.flagos.get_rng_state(device)

    try:
        torch.manual_seed(seed)
        if like:
            actual = torch.rand_like(prototype)
            following = torch.rand_like(prototype)
        else:
            actual = torch.rand(shape, device=device, dtype=dtype)
            following = torch.rand(shape, device=device, dtype=dtype)
    finally:
        torch.random.set_rng_state(original_cpu_state)
        torch.flagos.set_rng_state(original_device_state, device)

    assert actual.shape == shape
    assert actual.device == device
    assert actual.dtype == dtype
    if like:
        assert actual.stride() == prototype.stride()
        assert actual.data_ptr() != prototype.data_ptr()
    values = actual.cpu()
    reference = torch.rand(
        shape, dtype=dtype, generator=torch.Generator().manual_seed(seed)
    )
    for samples in (values, following.cpu(), reference):
        assert torch.isfinite(samples).all()
        assert ((0 <= samples) & (samples < 1)).all()

    values, reference = values.float(), reference.float()
    torch.testing.assert_close(values.mean(), reference.mean(), rtol=0, atol=0.016)
    torch.testing.assert_close(values.std(), reference.std(), rtol=0, atol=0.016)


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_uniform_factory_options(dtype):
    device = torch.device("flagos:0")
    empty = torch.rand((2, 0, 3), device=device, dtype=dtype)
    assert empty.shape == (2, 0, 3)
    assert empty.dtype == dtype
    assert empty.device == device

    prototype = torch.empty((2, 3, 5, 7), device=device, dtype=torch.float32)
    actual = torch.rand_like(prototype, dtype=dtype, memory_format=torch.channels_last)
    assert actual.shape == prototype.shape
    assert actual.is_contiguous(memory_format=torch.channels_last)
    assert actual.dtype == dtype
    assert actual.device == device
    values = actual.cpu()
    assert ((0 <= values) & (values < 1)).all()


@pytest.mark.anyplatform
def test_randperm_with_a_device_string_preserves_seed_and_permutation():
    device = torch.device("flagos:0")
    with torch.random.fork_rng(devices=[0], device_type="flagos"):
        torch.manual_seed(17)
        first = torch.randperm(83, device=str(device))
        torch.manual_seed(17)
        second = torch.randperm(83, device=device)

    assert first.device == second.device == device
    torch.testing.assert_close(first.cpu(), second.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(
        first.cpu().sort().values, torch.arange(83), rtol=0, atol=0
    )


@pytest.mark.anyplatform
def test_uniform_inplace_replays_seed_and_preserves_storage():
    device = torch.device("flagos:0")
    tensor = torch.empty(8193, device=device, dtype=torch.float32)
    pointer = tensor.data_ptr()
    # Exercise explicit state on Hygon, where the FlagGems adapter owns it.
    generator = (
        torch.Generator(device=device)
        if torch_fl._platform.build_info().vendor == "hygon"
        else None
    )

    def draw():
        result = tensor.uniform_(-1, 1, generator=generator)
        assert result is tensor and result.data_ptr() == pointer
        assert result.device == device
        return result.cpu()

    with torch.random.fork_rng(devices=[0], device_type="flagos"):
        torch.manual_seed(17)
        if generator is not None:
            generator.manual_seed(17)
        first = draw()
        assert not torch.equal(first, draw())
        torch.manual_seed(23 if generator is not None else 17)
        if generator is not None:
            generator.manual_seed(17)
        torch.testing.assert_close(draw(), first, rtol=0, atol=0)

    reference = torch.empty(8193).uniform_(
        -1, 1, generator=torch.Generator().manual_seed(17)
    )
    assert first.shape == reference.shape and first.dtype == reference.dtype
    assert ((first >= -1) & (first < 1)).all()
    torch.testing.assert_close(
        torch.stack((first.mean(), first.std())),
        torch.stack((reference.mean(), reference.std())),
        rtol=0,
        atol=0.05,
    )


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "name,args",
    [("cauchy_", (0.0, 1.0)), ("log_normal_", (0.0, 1.0)), ("geometric_", (0.5,))],
)
def test_distribution_replays_on_a_strided_view(name, args, dtype):
    device = torch.device("flagos:0")
    uses_device_generator = (
        torch_fl._platform.build_info().vendor == "hygon"
        or torch._C._dispatch_has_kernel_for_dispatch_key(
            f"aten::{name}", "PrivateUse1"
        )
    )
    generator = torch.Generator(
        device=device if uses_device_generator else "cpu"
    ).manual_seed(74)
    state = generator.get_state()
    default = torch.flagos.get_rng_state(device)
    storage = torch.zeros((257, 2), device=device, dtype=dtype)
    view = storage[:, 1]
    assert getattr(view, name)(*args, generator=generator) is view
    assert not torch.equal(state, generator.get_state())
    assert torch.equal(default, torch.flagos.get_rng_state(device))
    assert view.device == device and view.stride() == (2,)
    samples = view.cpu()
    torch.testing.assert_close(storage[:, 0].cpu(), torch.zeros(257, dtype=dtype))
    assert samples.count_nonzero() > 0
    generator.set_state(state)
    contiguous = torch.empty(257, device=device, dtype=dtype)
    getattr(contiguous, name)(*args, generator=generator)
    torch.testing.assert_close(samples, contiguous.cpu(), rtol=0, atol=0)


@pytest.mark.anyplatform
def test_bounded_randint_replays_successive_draws():
    device = torch.device("flagos:0")
    with torch.random.fork_rng(devices=[0], device_type="flagos"):
        torch.manual_seed(74)
        cpu_state = torch.random.get_rng_state()
        state = torch.flagos.get_rng_state(device)

        def draw():
            result = torch.randint(-7, 11, (257,), device=device)
            assert result.device == device
            assert result.dtype == torch.int64 and result.shape == (257,)
            values = result.cpu()
            assert ((values >= -7) & (values < 11)).all()
            return values

        first, second = draw(), draw()
        assert not torch.equal(first, second)
        if torch_fl._platform.build_info().vendor == "hygon":
            assert torch.equal(torch.random.get_rng_state(), cpu_state)
            assert not torch.equal(torch.flagos.get_rng_state(device), state)
        torch.random.set_rng_state(cpu_state)
        torch.flagos.set_rng_state(state, device)
        torch.testing.assert_close(draw(), first, rtol=0, atol=0)
        torch.testing.assert_close(draw(), second, rtol=0, atol=0)


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32, torch.int64])
def test_randint_zero_low_integer_factory(dtype):
    device = torch.device("flagos:0")
    state = torch.flagos.get_rng_state(device)
    try:
        for shape in [(4, 8), (2, 0, 3)]:
            reference = torch.randint(
                0, 50, shape, dtype=dtype, generator=torch.Generator()
            )
            actual = torch.randint(0, 50, shape, device=device, dtype=dtype)
            assert actual.shape == reference.shape
            assert actual.dtype == reference.dtype
            assert actual.device == device
            values = actual.cpu()
            assert ((values >= 0) & (values < 50)).all()
    finally:
        torch.flagos.set_rng_state(state, device)


@pytest.mark.anyplatform
@pytest.mark.parametrize("low,high", [(1, 10), (-3, -2), (-12, -3), (1, 2)])
def test_randint_specialized_integer_bounds(low, high):
    device = torch.device("flagos:0")
    with torch.random.fork_rng(devices=[0], device_type="flagos"):
        torch.flagos.manual_seed(1)
        result = torch.randint(low, high, (16, 16), device=device, dtype=torch.int32)
        assert result.device == device
        assert result.dtype == torch.int32 and result.shape == (16, 16)
        values = result.cpu()
        assert ((values >= low) & (values < high)).all()
        if high == low + 1:
            torch.testing.assert_close(values, torch.full_like(values, low))


@pytest.mark.anyplatform
def test_random_from_replays_strided_integer_draws():
    device = torch.device("flagos:0")
    with torch.random.fork_rng(devices=[0], device_type="flagos"):
        backing = torch.full((257, 2), -97, device=device, dtype=torch.int64)
        view = backing[:, 1]
        torch.flagos.manual_seed(74)
        state = torch.flagos.get_rng_state(device)
        cpu_state = torch.get_rng_state()
        assert view.random_(-7, 13) is view
        assert not torch.equal(torch.flagos.get_rng_state(device), state)
        assert torch.equal(torch.get_rng_state(), cpu_state)
        first = view.cpu()
        assert first.dtype == torch.int64 and first.shape == (257,)
        assert (first >= -7).all() and (first < 13).all()
        assert (first < 0).any() and (first >= 0).any()
        torch.flagos.set_rng_state(state, device)
        view.random_(-7, 13)
        torch.testing.assert_close(view.cpu(), first, rtol=0, atol=0)
        assert (backing[:, 0].cpu() == -97).all()


@pytest.mark.anyplatform
def test_randint_crosses_zero_and_replays_the_device_generator():
    device = torch.device("flagos:0")
    with torch.random.fork_rng(devices=[0], device_type="flagos"):
        torch.flagos.manual_seed(42)
        state = torch.flagos.get_rng_state(device)
        result = torch.randint(-1, 1, (512,), device=device, dtype=torch.int64)
        assert result.device == device and result.dtype == torch.int64
        values = result.cpu()
        assert set(values.tolist()) == {-1, 0}
        assert not torch.equal(torch.flagos.get_rng_state(device), state)
        torch.flagos.set_rng_state(state, device)
        replay = torch.randint(-1, 1, (512,), device=device, dtype=torch.int64)
        torch.testing.assert_close(replay.cpu(), values, rtol=0, atol=0)
