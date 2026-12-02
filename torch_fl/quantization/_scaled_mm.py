# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""FlagTree launch bridge for ATen's validated software FP8 GEMM operands."""


def launch(a, b, scale_a, scale_b, bias, out, fp8_output):
    try:
        from ._scaled_mm_kernel import launch_scaled_mm
    except ImportError as exc:
        raise RuntimeError(
            "soft-lowp _scaled_mm requires FlagTree with Triton TLE"
        ) from exc
    launch_scaled_mm(a, b, scale_a, scale_b, bias, out, fp8_output=fp8_output)
    return out
