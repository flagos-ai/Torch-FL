# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check that the extra NVIDIA routes are selected only by Native Host."""

import importlib.util
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def load_codegen(name):
    source = ROOT / "scripts" / "codegen" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_native_host_routes_keep_ordinary_and_optional_precision_configs():
    registration = load_codegen("codegen_flaggems_register")
    generator = load_codegen("gen_vendor_confs")
    base = registration.conf_routes("nvidia")
    native = generator.native_host_routes("nvidia", base)
    existing_flaggems = {"argmin", "max.dim", "min.dim"}
    for op in generator.NVIDIA_NATIVE_HOST_SDK_OPS:
        assert native[op] == "nvidia"
        assert base[op] == ("flaggems" if op in existing_flaggems else "none")
    assert native["native_layer_norm_backward"] == "flaggems"
    assert base["native_layer_norm_backward"] == "none"
    assert native["i0.out"] == "flaggems"
    assert base["i0.out"] == "none"
    for op in ("maximum.out", "minimum.out", "neg.out"):
        assert native[op] == "flaggems"
        assert base[op] == "none"
    assert native["topk"] == "flaggems"
    assert base["topk"] == "none"
    text = generator.render_native_host_config("nvidia", base, vendor_kernels=False)
    assert "gather = nvidia\n" in text
    assert "topk = flaggems\n" in text
    assert "_softmax_backward_data = flaggems; Float:nvidia\n" in text
    assert "_log_softmax_backward_data = flaggems; Float:nvidia\n" in text
    assert "sum.dim_IntList = flaggems; BFloat16,Float:nvidia\n" in text
    assert "mm = flaggems; BFloat16:nvidia\n" in text


def test_flat_bf16_median_uses_sdk_with_or_without_precision_kernels():
    registration = load_codegen("codegen_flaggems_register")
    generator = load_codegen("gen_vendor_confs")
    base = registration.conf_routes("nvidia")
    assert base["median"] == "flaggems"
    for enabled in (False, True):
        text = generator.render_native_host_config(
            "nvidia", base, vendor_kernels=enabled
        )
        assert "median = flaggems; BFloat16:nvidia\n" in text.splitlines(keepends=True)
        assert "median.dim = flaggems\n" in text.splitlines(keepends=True)


def test_native_host_claims_do_not_duplicate_an_existing_nvidia_wrapper():
    registration = load_codegen("codegen_flaggems_register")
    text = registration.render_native_hosts(
        "nvidia", registration.wrapper_map(), registration.flaggems_kernel_ops()
    )
    generated = ROOT / "csrc" / "aten" / "generated"
    assert text == (generated / "register_flaggems_nvidia_native_host.inc").read_text()
    claims = set(re.findall(r'm\.impl\("([^"]+)"', text))
    assert claims == {
        "_sample_dirichlet",
        "_sample_dirichlet.out",
        "_standard_gamma",
        "_standard_gamma.out",
        "_standard_gamma_grad",
        "_standard_gamma_grad.out",
        "acosh",
        "amin",
        "bernoulli_.Tensor",
        "binomial",
        "binomial.out",
        "erf",
        "cauchy_",
        "gather",
        "geometric_",
        "i0",
        "i0.out",
        "log",
        "log2",
        "log_normal_",
        "maximum.out",
        "minimum.out",
        "native_dropout_backward",
        "native_layer_norm_backward",
        "neg.out",
        "normal.Tensor_Tensor",
        "normal.Tensor_Tensor_out",
        "normal.Tensor_float",
        "normal.Tensor_float_out",
        "normal.float_Tensor",
        "normal.float_Tensor_out",
        "poisson",
        "poisson.out",
        "prod",
        "random_",
        "random_.from",
        "random_.to",
        "randperm.generator_out",
        "scatter.src",
        "scatter_.src",
        "special_i1",
        "special_scaled_modified_bessel_k1",
        "special_scaled_modified_bessel_k1.out",
        "topk",
        "view_as_complex",
    }
    for name in ("register_flaggems_nvidia.inc", "register_native_vendor_nvidia.inc"):
        existing = (generated / name).read_text()
        assert claims.isdisjoint(re.findall(r'm\.impl\("([^"]+)"', existing))
