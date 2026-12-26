# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Bound cold compilation for small T-Head matrix products."""

from functools import wraps


def patch_small_mm(tuner):
    original = getattr(tuner, "prune_configs", None)
    if original is None or getattr(original, "_flagos_small_mm", False):
        return

    @wraps(original)
    def prune(self, kwargs):
        configs = original(self, kwargs)
        name = getattr(self, "__name__", None)
        if (
            name not in ("mm_kernel_general", "bmm_kernel")
            or getattr(self, "_run_mode", None) != "normal"
            or not isinstance(configs, (list, tuple))
            or len(configs) <= 2
        ):
            return configs
        args = getattr(self, "nargs", None) or {}
        shape = [args.get(axis) for axis in "MNK"]
        if not all(type(d) is int and d > 0 for d in shape):
            return configs
        rows, cols, depth = shape
        # The generic kernels can spend most of a cold launch compiling
        # configurations much larger than the product. Only extend the
        # existing search bounds when the caller rules out FP64.
        compact = (
            kwargs.get("IS_FP64") is False and max(rows, cols) <= 64 and depth <= 128
        )
        bucket_m, bucket_n, bucket_k = ((d + 31) // 32 * 32 for d in shape)
        if name == "bmm_kernel":
            # Published BMM tiles advance K in steps of 32. Keep the first
            # eligible tile that covers the output bucket in a single CTA.
            if compact or max(shape) <= 32:
                for config in configs:
                    meta = getattr(config, "kwargs", {})
                    if tuple(meta.get("TILE_" + axis) for axis in "MNK") == (
                        bucket_m,
                        bucket_n,
                        32,
                    ):
                        return [config]
            return configs
        if not compact and (rows > 32 or cols > 32 or depth > 64):
            return configs

        # Keep the vendor's eligibility checks and break ties in published order.
        # Each tile must cover the full align32 cache bucket.
        candidates = []
        for config in configs:
            meta = getattr(config, "kwargs", {})
            m, n, k = (meta.get("BLOCK_" + axis) for axis in "MNK")
            if not all(type(d) is int and d > 0 for d in (m, n, k)):
                return configs
            if m >= bucket_m and n >= bucket_n and k >= bucket_k:
                candidates.append((m * n * k, config))
        if len(candidates) < 2:
            return configs
        return [cfg for _, cfg in sorted(candidates, key=lambda pair: pair[0])[:2]]

    prune._flagos_small_mm = True
    tuner.prune_configs = prune
