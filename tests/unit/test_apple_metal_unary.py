# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Keep the generated rotary operators usable without MPSGraph."""

from pathlib import Path

import pytest

_KERNELS = (
    Path(__file__).resolve().parents[2]
    / "csrc/aten/backends/apple/generated/mps_kernels.mm"
)


@pytest.mark.parametrize("op", ["sin", "neg", "cos"])
def test_rotary_unary_offers_nonempty_input_to_metal_before_graph(op):
    # The backend conf and dispatcher log both say Apple even when the
    # generated wrapper takes its internal self.cpu() branch.
    source = _KERNELS.read_text()
    body = source.split(f"at::Tensor {op.capitalize()}KernelMps(", 1)[1].split(
        "REGISTER_IMPL_TO_DISPATCHER", 1
    )[0]
    launch = f'if (mps::RunMetalUnary(out, self_c, "{op}")) return out;'
    assert launch in body
    assert (
        body.index("out.numel() == 0")
        < body.index(launch)
        < body.index("mps::MpsRunGraph(")
    )
