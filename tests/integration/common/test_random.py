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
