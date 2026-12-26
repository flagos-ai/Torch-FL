# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Bound cold compilation for single-tile T-Head matrix products."""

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
        if name == "bmm_kernel":
            # The generic FP32/FP64 BMM uses log buckets and TILE_* metadata.
            # Only use the published single-tile config after vendor pruning.
            if max(shape) <= 32:
                for config in configs:
                    meta = getattr(config, "kwargs", {})
                    if all(meta.get("TILE_" + axis) == 32 for axis in "MNK"):
                        return [config]
            return configs
        if rows > 32 or cols > 32 or depth > 64:
            return configs

        # Keep the vendor's eligibility checks and break ties in published order.
        # Each tile must cover the full align32 cache bucket.
        bucket_k = 32 if depth <= 32 else 64
        candidates = []
        for config in configs:
            meta = getattr(config, "kwargs", {})
            m, n, k = (meta.get("BLOCK_" + axis) for axis in "MNK")
            if not all(type(d) is int and d > 0 for d in (m, n, k)):
                return configs
            if min(m, n) >= 32 and k >= bucket_k:
                candidates.append((m * n * k, config))
        if len(candidates) < 2:
            return configs
        return [cfg for _, cfg in sorted(candidates, key=lambda pair: pair[0])[:2]]

    prune._flagos_small_mm = True
    tuner.prune_configs = prune
