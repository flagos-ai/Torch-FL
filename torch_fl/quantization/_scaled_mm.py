# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""FlagTree launch bridge for ATen's validated software FP8 GEMM operands."""

from functools import lru_cache

from torch_fl._platform import build_info


@lru_cache(maxsize=None)
def _matrix_launcher(vendor, device):
    if vendor == "hygon":
        import torch

        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":", 1)[0]
        if arch == "gfx936":
            from ._scaled_mm_bw1000 import launch_scaled_mm

            return launch_scaled_mm

    from ._scaled_mm_kernel import launch_software_scaled_mm

    return launch_software_scaled_mm


def launch(a, b, scale_a, scale_b, bias, out, fp8_output):
    try:
        launch_scaled_mm = _matrix_launcher(build_info().vendor, a.device.index)
    except ImportError as exc:
        raise RuntimeError(
            "soft-lowp _scaled_mm requires FlagTree with Triton TLE"
        ) from exc
    launch_scaled_mm(a, b, scale_a, scale_b, bias, out, fp8_output=fp8_output)
    return out
