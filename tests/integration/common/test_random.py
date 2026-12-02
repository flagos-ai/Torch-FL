# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_fl


@pytest.mark.anyplatform
def test_randn_replays_the_explicit_generator():
    device = torch.device("flagos:0")
    # Hygon must accept a device generator even if its registration regresses.
    # On other lanes, the installed kernel determines the generator device.
    uses_device_generator = (
        torch_fl._platform.build_info().vendor == "hygon"
        or torch._C._dispatch_has_kernel_for_dispatch_key(
            "aten::randn.generator", "PrivateUse1"
        )
    )
    seed = 17
    generator = torch.Generator(
        device=device if uses_device_generator else "cpu"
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
