# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_fl  # noqa: F401


@pytest.mark.anyplatform
@pytest.mark.parametrize("value", [17, -0.5, True])
def test_item_records_one_scalar_read(value):
    tensor = torch.tensor([value], device="flagos:0")
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as prof:
        actual = tensor.item()

    assert type(actual) is type(value)
    assert actual == value
    counts = {event.key: event.count for event in prof.key_averages()}
    assert counts["aten::item"] == 1
    assert counts["aten::_local_scalar_dense"] == 1
