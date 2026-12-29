# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Device placement and validation across indexed FlagOS devices."""

import pytest
import torch

import torch_fl


pytestmark = pytest.mark.anyplatform


def test_generator_index_bounds():
    count = torch_fl.flagos.device_count()
    for index in (-2, count):
        with pytest.raises(
            RuntimeError, match="Invalid device index|no flagos devices"
        ):
            torch_fl._C._get_default_generator(index)


def test_seed_without_visible_devices(monkeypatch):
    from torch_fl.flagos import random

    monkeypatch.setattr(random, "device_count", lambda: 0)
    monkeypatch.setattr(random, "current_device", lambda: pytest.fail("no device"))
    random.manual_seed(1)
    random.manual_seed_all(1)


@pytest.mark.parametrize("shape", [(0,), (2, 4)])
def test_cat_rejects_cpu_operands(shape):
    device = torch.arange(8, dtype=torch.float32).reshape(2, 4).to("flagos:0")
    host = torch.empty(shape)
    for inputs in ((host, device), (device, host)):
        with pytest.raises(RuntimeError, match="same device"):
            torch.cat(inputs)


@pytest.mark.parametrize("backward", [False, True])
def test_nll_rejects_mixed_devices(backward):
    host = dict(
        self=torch.zeros((2, 3)),
        target=torch.tensor([0, 1]),
        weight=torch.ones(3),
    )
    op = torch.ops.aten.nll_loss_forward.default
    if backward:
        op = torch.ops.aten.nll_loss_backward.default
        host.update(grad_output=torch.tensor(1.0), total_weight=torch.tensor(2.0))
    device = {name: value.to("flagos:0") for name, value in host.items()}
    for name in host.keys() - {"self"}:
        with pytest.raises(RuntimeError, match=rf"same device.*{name}"):
            op(**{**device, name: host[name]}, reduction=1, ignore_index=-100)
