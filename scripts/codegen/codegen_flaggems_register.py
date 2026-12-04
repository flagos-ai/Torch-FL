#!/usr/bin/env python3
"""Generate PrivateUse1 FlagGems registrations from the shipped routes.

Claim an operator when its config selects FlagGems and the generated wrapper
and FlagGems dispatcher both exist. The native-host registration extends those
claims with the same routing policy used during wheel staging.

Usage: python scripts/codegen/codegen_flaggems_register.py [--check]
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen_vendor_confs import (  # noqa: E402
    NVIDIA_NATIVE_HOST_SDK_OPS,
    NATIVE_HOST_FLAGGEMS_OPS,
    PLATFORM_REGISTRATIONS,
    native_host_routes,
    native_measured_python_ops,
    registered_impls,
    vendor_native_ops,
)

REPO = Path(__file__).resolve().parent.parent.parent
GENERATED = REPO / "csrc/aten/generated"
REGISTER_INC = GENERATED / "register.inc"
OPS_CC = GENERATED / "ops.cc"
FLAGGEMS_KERNELS = GENERATED / "flaggems_python_kernels.cc"
CONFIGS = REPO / "torch_fl/configs"

# Platforms using the shared registration generator. The order also fixes the
# --check report order.
PLATFORMS = ("nvidia", "metax", "hygon", "thead", "tsingmicro", "ascend")

# Ops whose PrivateUse1 claim register.cc makes itself rather than through the
# generated list, with the reason each one is not a claim this file can emit.
#
# ``mm`` / ``bmm`` on dcu: the soft-lowp matrix prelude is claimed in
# register.cc beside the generated include, and its conf routes them to FlagGems
# (gen_vendor_confs.py, SOFT_LOWP_FLAGGEMS_MEASURED). Emitting the claim here as
# well is a duplicate m.impl in one TORCH_LIBRARY_IMPL body -- a compile error --
# and leaving the op unmentioned reads as "routed but unregistered", which is
# the list below. `_scaled_dot_product_attention` on metax/dcu is the same shape
# with a whole-op override (csrc/aten/sdp_choice_stub.cc).
HAND_REGISTERED_CLAIMS = {
    # The explicit-generator factory has a hand-written argument bridge.
    "hygon": {"mm", "bmm", "randn.generator"},
}

# Ops register.cc claims on every FlagGems-primary build that compiles the
# soft-lowp prelude (its `mm`/`bmm` block), whatever their conf route. The
# op's own claim then follows whatever the conf says about its own key:
#
#   * a key the conf routes to a backend -- claim the generated wrapper;
#   * a key the conf routes `none` -- claim the pair forwarder below instead,
#     which hands an ordinary call to the mm/bmm key and runs the prelude for a
#     low-precision pair, so registration and that route agree. Claiming the
#     plain wrapper instead made every `mm.out` raise "routed to 'none' ... but
#     the op is registered" on DCU (run 40615250313, test_mm_out): the wrapper
#     calls the whole-op dispatcher, which answers by the key the call is made
#     under.
#
# The form is owed a claim only where the pair's own key has a route: that key
# is the forwarder's whole path. On metax `mm` used to be `none` -- a claim on it
# raised for every ordinary call, run 40629858404 -- so the `mm` family stayed
# unclaimed there "until its conf routes it". It does now
# (METAX_FLAGGEMS_MEASURED in gen_vendor_confs.py routes it `flaggems` in the
# default conf), so the three `none` forms take the forwarder and metax reaches
# the same five-claim shape DCU has. `bmm` is claimed by metax's list under its
# own key (`flaggems_cpp`); its `none` forms are the pair's, and `bmm.out` is not
# among them because its conf route is `flaggems_cpp` rather than `none`.
SOFT_LOWP_PAIR_CLAIMS = {
    platform: forms
    for platform, forms in {
        "hygon": {
            "mm.dtype": "mm",
            "mm.dtype_out": "mm",
            "mm.out": "mm",
            "bmm.dtype": "bmm",
            "bmm.dtype_out": "bmm",
            "bmm.out": "bmm",
        },
        "metax": {
            "mm.dtype": "mm",
            "mm.dtype_out": "mm",
            "mm.out": "mm",
            "bmm.dtype": "bmm",
            "bmm.dtype_out": "bmm",
        },
    }.items()
}

# The forwarders a soft-lowp pair claim names for a key the conf leaves `none`,
# one per route key the pair is followed to. soft_lowp/ops.cc defines them:
# each runs the low-precision prelude and then takes the mm/bmm route, storing
# an out form's answer, which is the route the dispatcher itself follows for
# such a pair.
PAIR_FORWARDERS = {
    "mm.dtype": "native::flagos::soft_lowp::WrapperMdtypeAsMm",
    "mm.dtype_out": "native::flagos::soft_lowp::WrapperMdtypeOutAsMm",
    "mm.out": "native::flagos::soft_lowp::WrapperMoutAsMm",
    "bmm.dtype": "native::flagos::soft_lowp::WrapperBdtypeAsBmm",
    "bmm.dtype_out": "native::flagos::soft_lowp::WrapperBdtypeOutAsBmm",
    "bmm.out": "native::flagos::soft_lowp::WrapperBoutAsBmm",
}

# The plain wrapper the prelude defines for each pair's own key (register.inc's
# `WrapperMm` enters the prelude on a platform that compiles it).
PLAIN_PAIR_WRAPPER = {"mm": "WrapperMm", "bmm": "WrapperBmm"}

HEADER = """\
// Copyright (c) 2026, BAAI. All rights reserved.
//
// @generated by scripts/codegen/codegen_flaggems_register.py -- DO NOT EDIT.
//
// m.impl() lines for the ops {platform} routes to a FlagGems backend.
// Included by register.cc inside TORCH_LIBRARY_IMPL(aten, PrivateUse1) when
// FLAGOS_FLAGGEMS_PYTHON is set. Unclaimed operators reach cpu_fallback.
//
// Derived from {coverage} minus the ops with no
// kFlagGems dispatcher in csrc/aten/generated/flaggems_python_kernels.cc. This
// file is regenerated by its generator and gated in CI; do not edit it.
//
// Total: {count} ops registered here.{extra}
"""

EXCLUDED_HEADER = """\
//
// Routed to a FlagGems backend in the conf but with no kFlagGems dispatcher to
// serve them, so left unregistered (they reach cpu_fallback):
"""


def wrapper_map():
    """op name -> Wrapper<Name>, read back from the CUDA codegen's register.inc."""
    text = REGISTER_INC.read_text()
    return dict(re.findall(r'^\s*m\.impl\("([^"]+)",\s*(\w+)\);', text, flags=re.M))


def flaggems_kernel_ops():
    """Op names that have a kFlagGems dispatcher registered in the CUDA codegen.

    ``flaggems_python_kernels.cc`` registers its kernels by dispatcher name
    (``REGISTER_IMPL_TO_DISPATCHER(..., <Dispatcher>, ...)``); ``ops.cc`` maps
    that name to the op string via ``ADD_IMPL_TO_DISPATCHER(..., <Dispatcher>,
    "<op>")``. Joining the two gives the set of ops whose PrivateUse1
    ``kFlagGems`` slot the runtime can actually fill.
    """
    ops_cc = OPS_CC.read_text()
    disp_to_op = dict(
        re.findall(r"ADD_IMPL_TO_DISPATCHER\(\w+,\s*(\w+),\s*\"([^\"]+)\"\)", ops_cc)
    )
    kernels = FLAGGEMS_KERNELS.read_text()
    dispatchers = set(
        re.findall(r"REGISTER_IMPL_TO_DISPATCHER\(\w+,\s*(\w+),", kernels)
    )
    return {disp_to_op[d] for d in dispatchers if d in disp_to_op}


def conf_routes(platform):
    """op name -> route value for one platform's conf, comments stripped."""
    routes = {}
    path = CONFIGS / f"backends_{platform}.conf"
    for line in path.read_text().splitlines():
        name, sep, rest = line.split("#", 1)[0].partition("=")
        if sep:
            routes[name.strip()] = rest.split(";", 1)[0].strip()
    return routes


def target_ops(platform, wrappers, kernel_ops):
    """(sorted registered ops, sorted FlagGems-routed ops with no kernel)."""
    if platform == "ascend":
        # The default config reads this fragment as coverage. Derive the
        # extra claims from the measured ops before regenerating that config.
        flaggems_routed = native_measured_python_ops(platform) - vendor_native_ops(
            platform
        )
    else:
        routes = conf_routes(platform)
        flaggems_routed = {
            op
            for op, value in routes.items()
            if value in ("flaggems", "flaggems_cpp", "flagos_python", "flagos")
        }
    # Claimed by register.cc, not here: neither registered nor excluded (see
    # HAND_REGISTERED_CLAIMS).
    flaggems_routed -= HAND_REGISTERED_CLAIMS.get(platform, set())
    registered = sorted(flaggems_routed & set(wrappers) & kernel_ops)
    unserved = sorted(flaggems_routed & kernel_ops - set(wrappers))
    no_kernel = sorted(flaggems_routed - kernel_ops)
    if unserved:
        raise SystemExit(
            f"backends_{platform}.conf routes these to a FlagGems backend but "
            f"{REGISTER_INC.relative_to(REPO)} has no wrapper: " + ", ".join(unserved)
        )
    # A matrix form the conf leaves `none` is still claimed, by the wrapper
    # that follows the pair's own route (see SOFT_LOWP_PAIR_CLAIMS). The op
    # comes off the excluded list and the route key is out of `none`.
    paired = SOFT_LOWP_PAIR_CLAIMS.get(platform, {})
    no_kernel = [op for op in no_kernel if op not in paired]
    return registered, no_kernel


def soft_lowp_pair_claimed(platform, wrappers):
    """The matrix forms this list claims for a conf that routes them `none`.

    Only a form the conf leaves `none` is claimed here; one the conf routes to
    a FlagGems backend is already in the plain list and needs nothing.
    """
    routes = conf_routes(platform)
    paired = SOFT_LOWP_PAIR_CLAIMS.get(platform, {})
    out = {}
    for op, key in paired.items():
        if routes.get(op) != "none" or routes.get(key) == "none":
            continue
        if op not in wrappers:
            raise SystemExit(
                f"backends_{platform}.conf: {op} is a soft-lowp pair claim but "
                f"{REGISTER_INC.relative_to(REPO)} has no wrapper for it"
            )
        out[op] = key
    return out


def render(platform, wrappers, kernel_ops):
    ops, no_kernel = target_ops(platform, wrappers, kernel_ops)
    paired = soft_lowp_pair_claimed(platform, wrappers)
    coverage = (
        "the measured FlagGems coverage"
        if platform == "ascend"
        else f"torch_fl/configs/backends_{platform}.conf"
    )
    lines = [
        HEADER.format(
            platform=platform,
            coverage=coverage,
            count=len(ops) + len(paired),
            extra="",
        )
    ]
    if no_kernel:
        lines.append(EXCLUDED_HEADER)
        lines.extend(f"//   - {op}\n" for op in no_kernel)
    lines.append("\n")
    if platform == "nvidia":
        wrappers = {
            **wrappers,
            "convolution_overrideable": "FlagosNvidiaConvolutionOverrideable",
            "div.Scalar": "FlagosNvidiaDivScalar",
            "div.Tensor": "FlagosNvidiaDivTensor",
            "div_.Scalar": "FlagosNvidiaDivInplaceScalar",
            "div_.Tensor": "FlagosNvidiaDivInplaceTensor",
        }
    lines.extend(f'  m.impl("{op}", {wrappers[op]});\n' for op in ops)
    if paired:
        lines.append(
            "\n// Matrix forms the conf leaves `none`: claimed by the pair's\n"
            "// route, not by the slot this key names (see register.cc's\n"
            "// mm/bmm block).\n"
        )
        lines.extend(
            f'  m.impl("{op}", {PAIR_FORWARDERS[op]});\n'
            for op, key in sorted(paired.items())
        )
    return "".join(lines)


def render_native_hosts(platform, wrappers, kernel_ops):
    """Additional claims for the native-host routes, without duplicates."""
    base = conf_routes(platform)
    native = native_host_routes(platform, base)
    flaggems = {"flaggems", "flaggems_cpp"}
    added = {
        op
        for op, value in native.items()
        if value in flaggems and base.get(op) not in flaggems
    }
    unavailable = added - (wrappers.keys() & kernel_ops)
    if unavailable:
        raise SystemExit(
            f"native host routes have no FlagGems kernel: {sorted(unavailable)}"
        )
    vendor_claims = ""
    if platform == "nvidia":
        name = "register_native_vendor_nvidia.inc"
        vendor_claims = f'#include "{name}"\n\n'
        # These wrappers already try the configured backend before their ATen
        # fallback, so an enabled FlagGems route needs no second claim.
        added -= registered_impls(GENERATED / name)
        # max.dim already has a PrivateUse1 wrapper in the ordinary fragment.
        unclaimed = {
            op for op in NVIDIA_NATIVE_HOST_SDK_OPS if base.get(op) not in flaggems
        }
        added.update(unclaimed)
    return (
        "// Copyright 2026 FlagOS Contributors\n"
        "// SPDX-License-Identifier: Apache-2.0\n"
        "// @generated by scripts/codegen/codegen_flaggems_register.py\n"
        f"// Additional claims for the {platform} native-host routes.\n"
        "// Included only with FLAGOS_NATIVE_HOSTS; ordinary claims remain separate.\n\n"
        + vendor_claims
        + "".join(f'  m.impl("{op}", {wrappers[op]});\n' for op in sorted(added))
    )


def render_tsingmicro_views(wrappers):
    routes = conf_routes("tsingmicro")
    lines = [
        "// Generated by scripts/codegen/codegen_flaggems_register.py.",
        "// TsingMicro metadata kernels implemented in aten/strided_ops.cc.",
    ]
    for op in sorted(routes):
        if routes[op] == "tsingmicro" and op in wrappers:
            lines.append(f'  m.impl("{op}", {wrappers[op]});')
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if any committed .inc is stale instead of rewriting it",
    )
    args = ap.parse_args()

    if not REGISTER_INC.exists():
        raise SystemExit(
            f"{REGISTER_INC.relative_to(REPO)} is missing; run "
            "scripts/codegen/codegen_ops.py first -- the wrapper symbols are read from it."
        )
    wrappers = wrapper_map()
    kernel_ops = flaggems_kernel_ops()

    stale = []
    for platform in PLATFORMS:
        text = render(platform, wrappers, kernel_ops)
        out = GENERATED.parent / PLATFORM_REGISTRATIONS[platform]["flaggems"]
        native_out = GENERATED / f"register_flaggems_{platform}_native_host.inc"
        native_text = (
            render_native_hosts(platform, wrappers, kernel_ops)
            if platform in NATIVE_HOST_FLAGGEMS_OPS
            else None
        )

        outputs = [(out, text)]
        if native_text is not None:
            outputs.append((native_out, native_text))
        if platform == "tsingmicro":
            outputs.append(
                (
                    GENERATED / "register_tsingmicro.inc",
                    render_tsingmicro_views(wrappers),
                )
            )
        for path, expected in outputs:
            current = path.read_text() if path.exists() else ""
            if current != expected:
                if args.check:
                    stale.append(path.relative_to(REPO))
                else:
                    path.write_text(expected)
        if args.check:
            continue

        registered, no_kernel = target_ops(platform, wrappers, kernel_ops)
        print(
            f"[gen] {out.relative_to(REPO)}  ({len(registered)} m.impl lines, "
            f"{len(no_kernel)} FlagGems routes left unregistered)"
        )

    if args.check:
        if stale:
            raise SystemExit(
                "stale generated file(s): "
                + ", ".join(str(path) for path in stale)
                + f"; run: python3 {Path(__file__).name}"
            )
        print("[check] register_flaggems_*.inc files are up to date")


if __name__ == "__main__":
    main()
