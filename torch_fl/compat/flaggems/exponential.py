# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Double-precision exponential for the pinned FlagGems pointwise path."""

import triton
from flag_gems import runtime
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.triton_lang_helper import tl_extra_shim

if runtime.device.vendor_name == "thead":
    # Its published FlagGems descriptor selects the CUDA shim.
    from triton.language.extra.ppu.libdevice import exp as _libdevice_exp
else:
    _libdevice_exp = tl_extra_shim.exp


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def _exp_double(x):
    return _libdevice_exp(x)


def _launch_exp_double(x, out):
    if out is None:
        return _exp_double(x)
    return _exp_double(x, out0=out)


def exp_double(x, out=None):
    if runtime.device.vendor_name in {"enflame", "gcu", "iluvatar"}:
        from .exp_bits import exp_double_bits

        return exp_double_bits(x, out)
    from torch_fl.native_host import _hosts

    if _hosts is not None:
        return _hosts.resolve(_launch_exp_double)(x, out)
    return _launch_exp_double(x, out)
