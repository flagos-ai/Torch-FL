# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


def flash_forward(query, key, value, causal):
    """Adapt PyTorch BHSD to the Hygon fixed-length FP32 forward ABI."""
    from flag_gems import _flash_attention_forward as run

    from torch_fl.native_host import _hosts

    # Importing the backend by its full path can create a second JIT kernel
    # outside the verified host registry. Resolve the registered provider.
    if _hosts is not None:
        run = _hosts.resolve(run)

    q, k, v = (x.transpose(1, 2).contiguous() for x in (query, key, value))
    length = q.size(1)
    output, *_ = run(q, k, v, None, None, length, length, 0.0, causal, False)
    return output.transpose(1, 2)
