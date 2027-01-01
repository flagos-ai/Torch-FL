# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""HCU launch mechanics for the published DTK FlagTree backend."""

from copy import copy
from functools import cache
import hashlib
import os
from pathlib import Path
import sys

from ..backend import BackendConfig, BackendInterface, BuildOptions


def _published_codec(source):
    """Reuse the pinned driver's descriptor layout and encoder unchanged."""
    start = source.index("typedef struct {")
    end = source.index("} TDMDescriptor;", start) + len("} TDMDescriptor;")
    function = source.index("static bool encodeTDMDescriptor(")
    body = source.index("{", function)
    depth = 1
    stop = body + 1
    while depth:
        depth += (source[stop] == "{") - (source[stop] == "}")
        stop += 1
    return source[start:end] + "\n" + source[function:stop] + "\n"


def _substitute(source, marker, value):
    if source.count(marker) != 1:
        raise RuntimeError("unrecognized published HCU utility source: " + marker)
    return source.replace(marker, value, 1)


_MUL_SOURCE = "a73a1bb824952e3b3e190eaf77939b7d2c02ccdd527292d3315c88d48653a5c7"
_LAYER_NORM_SOURCE = "72d87419e1bef2eba6b7d2c28adccb66140b4c5e0d508a60877711d0a73855ba"


@cache
def _published_mul_pruner(prune):
    module = sys.modules.get(getattr(prune, "__module__", ""))
    code = getattr(prune, "__code__", None)
    return (
        code is not None
        and code.co_name == "_prune_mul_configs"
        and getattr(module, "_prune_mul_configs", None) is prune
        and Path(code.co_filename).resolve() == Path(module.__file__).resolve()
        and hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        == _MUL_SOURCE
    )


def _mul_config(wrapper, args, options, *, cost_model=None):
    # The HCU pruner restricts FP32 by size and strides. For BF16 the same
    # tuners can retain a different set, including the generic 1024-tile row.
    prune = getattr(wrapper, "early_config_prune", None)
    if prune is None or not _published_mul_pruner(prune):
        return None
    named = dict(zip(wrapper.arg_names, args))
    if cost_model is None:
        candidates = prune(wrapper.configs, named, **options)
    else:
        # Native warmup bypasses Autotuner.run, which normally binds nargs.
        # Let FlagTune prune the expanded domain once, with this call's shape.
        tuner = copy(wrapper)
        tuner.nargs = named
        candidates = cost_model.runtime_candidates(
            tuner, tuner._flagtune_op_name, options
        )
    return min(
        (c for c in candidates if c.pre_hook is None and "BLOCK_SIZE" in c.kwargs),
        key=lambda c: (
            abs(c.kwargs["BLOCK_SIZE"] - 1024),
            abs(c.num_warps - 4),
            abs(c.num_stages - 3),
        ),
        default=None,
    )


class Backend(BackendInterface):
    eager_kernel_configs = {
        ("mul_scalar_kernel", _MUL_SOURCE): _mul_config,
        ("mul_broadcast_2d_kernel", _MUL_SOURCE): _mul_config,
        (
            "mul_generic_nd_kernel",
            "2fc7898f4c282aa18e438a36ff0bf69a4781b7d7335f7b0f63f7274b1b9f1bf3",
        ): dict(BLOCK_SIZE=1024, num_warps=4, num_stages=3, num_ctas=1),
        ("layer_norm_persistent_kernel", _LAYER_NORM_SOURCE): dict(
            num_warps=4, num_stages=2, num_ctas=1
        ),
        ("layer_norm_persistent_kernel_multiline", _LAYER_NORM_SOURCE): dict(
            num_warps=4, num_stages=2, num_ctas=1
        ),
        (
            "mean_dim_kernel",
            "56072a75ec78b01ba81a0fc6851000ea7e8605454b8825b276f58e3a2547cd0c",
        ): dict(BLOCK_M=4, BLOCK_N=1024, num_warps=4, num_stages=2, num_ctas=1),
        (
            "log_softmax_backward_kernel",
            "246042ef7028ba07aa6535d752a3a98a4308cf09a7c2e27baf666b113b3388f7",
        ): dict(BLOCK_M=16, BLOCK_N=512, num_warps=8, num_stages=2, num_ctas=1),
    }

    config = BackendConfig(
        vendor="hygon",
        compiler_backend="hip",
        driver_directory="hcu",
        driver_files=("driver.py", "driver.c", "compiler.py", "compiler_hcu.py"),
        driver_symbols=("HIPDriver", "HIPUtils", "HIPLauncher"),
        utility_module="hip_utils",
        utility_exports=("PyTDMDescriptor",),
        # Software/TDM descriptors, profile scratch, cooperative/cluster launch,
        # stream-capture query. The published HCU ABI always passes null global scratch.
        capabilities=187,
        scratch_alignment=256,
    )

    def extension_options(self, driver: Path, source_dir: Path) -> BuildOptions:
        sdk = Path(os.environ.get("ROCM_PATH") or "/opt/dtk")
        runtime = sdk / "lib/libgalaxyhip.so"
        if not runtime.is_file():
            raise RuntimeError(
                "HCU native hosts require DTK libgalaxyhip.so: " + str(runtime)
            )
        source = (driver / "driver.c").read_text()
        generated = source_dir / "hcu"
        generated.mkdir(parents=True, exist_ok=True)
        (generated / "hcu_descriptor.h").write_text(_published_codec(source))
        source = _substitute(source, "/*py_libhip_search_path*/", str(runtime))
        source = _substitute(
            source,
            "/*py_hip_get_device_properties_sym*/ NULL",
            '"hipGetDeviceProperties_v2"',
        )
        utility = generated / "driver.c"
        utility.write_text(source)
        include = str(driver / "include")
        return {
            "depends": [str(generated / "hcu_descriptor.h")],
            "include_dirs": [include, str(generated)],
            "system_libraries": ["dl"],
            "define_macros": [
                ("__HIP_PLATFORM_AMD__", "1"),
                ("FLAGOS_HCU_RUNTIME_LIBRARY", f'"{runtime}"'),
            ],
        }, {
            "sources": [str(utility)],
            "include_dirs": [include],
            "libraries": ["dl", "m"],
        }
