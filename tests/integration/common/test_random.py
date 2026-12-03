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
