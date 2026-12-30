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
        if (
            getattr(self, "__name__", None) != "mm_kernel_general"
            or getattr(self, "_run_mode", None) != "normal"
            or not isinstance(configs, (list, tuple))
            or len(configs) <= 2
        ):
            return configs
        args = getattr(self, "nargs", None) or {}
        shape = [args.get(axis) for axis in "MNK"]
        if not all(type(d) is int and 0 < d <= 32 for d in shape):
            return configs

        # Keep the vendor's eligibility checks and break ties in published order.
        # Each tile must cover the full align32 cache bucket.
        candidates = []
        for config in configs:
            meta = getattr(config, "kwargs", {})
            m, n, k = (meta.get("BLOCK_" + axis) for axis in "MNK")
            if not all(type(d) is int and d > 0 for d in (m, n, k)):
                return configs
            if min(m, n, k) >= 32:
                candidates.append((m * n * k, config))
        if len(candidates) < 2:
            return configs
        return [cfg for _, cfg in sorted(candidates, key=lambda pair: pair[0])[:2]]

    prune._flagos_small_mm = True
    tuner.prune_configs = prune
