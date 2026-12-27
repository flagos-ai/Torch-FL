# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch


def bf16_patch_projection(count, device):
    # Rounding 1 + 2**-9 to BF16 before subtracting one loses the residual.
    patches = torch.ones(count, 3, 2, 16, 16, dtype=torch.bfloat16)
    weight = torch.zeros(16, 3, 2, 16, 16, dtype=patches.dtype)
    weight[:, 0, 0, 0, 0] = 1
    weight[:, 0, 0, 0, 1] = 2**-9
    bias = torch.full((16,), -1, dtype=patches.dtype)
    inputs = tuple(t.to(device) for t in (patches, weight, bias))
    expected = torch.nn.functional.conv3d(
        patches.float(), weight.float(), bias.float(), stride=(2, 16, 16)
    )
    return inputs, expected.bfloat16()
