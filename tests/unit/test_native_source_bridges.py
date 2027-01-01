# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate generated source bridges against real Torch schemas, without a GPU."""

import importlib.util
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import pytest

torchgen = pytest.importorskip("torchgen")
ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "source_bridge_codegen", ROOT / "scripts/codegen/codegen_ops.py"
)
codegen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(codegen)


@pytest.fixture(scope="module")
def functions():
    directory = Path(torchgen.__file__).parent / "packaged/ATen/native"
    parsed = codegen.parse_native_yaml(
        str(directory / "native_functions.yaml"), str(directory / "tags.yaml")
    )
    return {str(f.func.name): f for f in parsed.native_functions}


def test_cosh_out_uses_one_keyword_abi(functions, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_fl", SimpleNamespace())
    gems = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "flag_gems", gems)

    def discover(fn):
        fn.__name__ = "cosh_out"
        gems._FULL_CONFIG = [("cosh.out", fn)]
        return codegen.discover_flaggems_ops({"cosh.out"}, functions)

    expected = {
        "cosh.out": ("flag_gems.cosh_out", "out_variant_gemskwout", [("Tensor", "out")])
    }
    assert discover(lambda x, out: out) == expected
    assert discover(lambda x, *, out=None: out) == expected
    assert discover(lambda x, out, /: out) == {}
    assert discover(lambda x, scale, *, out=None: out) == {}


def test_copy_bridge_borrows_handles_and_calls_source_once(functions):
    header, source = codegen.gen_flaggems_source_bridges(
        functions, {"copy_": ("flag_gems.copy_", "inplace", [])}
    )
    assert (
        "const at::Tensor & self, const at::Tensor & src, bool non_blocking" in header
    )
    assert "CopyInplaceSourceHost" in header
    assert source.count('CallPythonOp_Generic("flag_gems.copy_"') == 1
    assert "{self, src, non_blocking}" in source
    assert "[&]() { return CallPythonOp_Generic" in source
    assert ".copy_(" not in source and "redispatch" not in source
    assert "UnboxToFlagos" not in source and "device_boxing.h" not in source
    assert "REGISTER_IMPL_TO_DISPATCHER" not in source


def test_source_bridges_do_not_duplicate_dispatcher_registration(functions):
    header, source = codegen.gen_flaggems_source_bridges(
        functions,
        {
            "add.Tensor": ("flag_gems.add", "functional_pure", []),
            "_reshape_alias": ("flag_gems._reshape_alias", "functional_pure", []),
        },
    )
    assert "AddTensor" not in header + source
    assert "PrivReshapeAliasSourceHost" not in header
    assert "_reshape_alias" not in source
    assert "REGISTER_IMPL_TO_DISPATCHER" not in source


def test_committed_bridges_match_their_catalog_and_faithful_schemas(functions):
    directory = ROOT / "csrc/aten/generated"
    source = (directory / "flaggems_source_bridges.cc").read_text()
    discovered = {}
    decoder = json.JSONDecoder()
    for payload in re.findall(r"^static TypedSourceSlot \w+\((.*)\);$", source, re.M):
        fields = []
        for _ in range(4):
            value, end = decoder.raw_decode(payload)
            fields.append(value)
            payload = payload[end:].lstrip(", ")
        op, host, _, catalog = fields
        op = op.removeprefix("aten::")
        record = json.loads(catalog)
        keywords = {a["keyword"] for a in record["arguments"] if a["keyword"]}
        kwargs = [
            (str(a.type), a.name)
            for a in functions[op].func.arguments.flat_all
            if a.name in keywords
        ]
        discovered[op] = (host, codegen.detect_category(functions[op]), kwargs)
    assert "copy_" in discovered
    header, generated = codegen.gen_flaggems_source_bridges(functions, discovered)
    assert header == (directory / "flaggems_source_bridges.h").read_text()
    assert generated == source


def test_mul_with_host_scalar_retains_layout_after_flaggems_call():
    source = (ROOT / "csrc/aten/generated/flaggems_python_kernels.cc").read_text()
    wrapper = re.search(
        r"^at::Tensor MulTensorKernelPython\(.*?^\}", source, re.M | re.S
    )
    assert wrapper is not None
    call = wrapper.group().split("MulTensorFnSource.Call", 1)[1]
    assert (
        "if (host_scalar) return RestorePointwiseLayout(tensor, std::move(result));"
        in call
    )


def test_out_adapters_preserve_storage_and_use_configured_functional_routes(functions):
    source = codegen.gen_flaggems_out_adapters(functions)
    adapters = dict(
        re.findall(r"^at::Tensor & (\w+)\([^\n]*\) \{\n(.*?)^\}", source, re.M | re.S)
    )
    for name, call in (
        ("AddOutAdapter", "add_tensor_dispatcher(self, other, alpha)"),
        ("SubOutAdapter", "sub_tensor_dispatcher(self, other, alpha)"),
        ("MulOutAdapter", "mul_tensor_dispatcher(self, other)"),
        (
            "MeanOutAdapter",
            "mean_dim_dispatcher(self, dim, keepdim, dtype.value_or(out.scalar_type()))",
        ),
        ("CatOutAdapter", "cat_dispatcher(tensors, dim)"),
    ):
        adapter = adapters[name]
        assert "at::assert_no_internal_overlap(out);" in adapter
        assert f"auto result = {call};" in adapter
        assert (
            "at::native::resize_output(out, result.sizes());\n"
            "  out.copy_(result);\n"
            "  return out;" in adapter
        )
    assert "assert_no_overlap(out, input)" in adapters["CatOutAdapter"]
    for name, output in (
        ("LogSoftmaxBackwardOutNvidia", "out"),
        ("SoftmaxBackwardOutNvidia", "grad_input"),
    ):
        adapter = adapters[name]
        assert f"at::assert_no_internal_overlap({output});" in adapter
        assert (
            f"at::native::resize_output({output}, buffer.sizes());\n"
            f"    return {output}.copy_(buffer);" in adapter
        )
    sum_adapter = adapters["SumIntlistOutNvidia"]
    assert (
        "at::native::resize_reduction_result(out, self, axes, keepdim, output_dtype);"
        in sum_adapter
    )
    assert "USE_DCU" in source
    assert "Backend::kFlagGems, MeanOutIluvatar" in source
    assert "Backend::kFlagGems, NllLossForwardOutNvidia" in source
    assert "Backend::kFlagGems, NllLossBackwardOutNvidia" in source
    assert "OrderedNllLossForward(self, target, mean, ignore_index" in source
    assert "else at::native::resize_output(output, {self.size(0)});" in source
    assert "Backend::kFlagGems, LogSoftmaxBackwardOutNvidia" in source
    assert "Backend::kFlagGems, SoftmaxBackwardOutNvidia" in source
    assert "Backend::kFlagGems, SumIntlistOutNvidia" in source
    assert "Backend::kFlagGems, MulOutFlagGems" in source
    assert "DeviceBoxingGuard" not in source and "redispatch" not in source
    committed = (ROOT / "csrc/aten/generated/flaggems_python_kernels.cc").read_text()
    assert committed.endswith(source)


@pytest.mark.parametrize("op", ["zero_", "abs_", "uniform_"])
def test_inplace_bridge_only_copies_distinct_results(functions, op):
    func = functions[op]
    with codegen.local.parametrize(
        use_const_ref_for_mutable_tensors=func.use_const_ref_for_mutable_tensors,
        use_ilistref_for_tensor_lists=not codegen.should_use_arrayref(func),
    ):
        _, result, args = codegen.unified_sig(func)
    fn_type, _ = codegen.schema_to_cpp_name(op)
    random = op == "uniform_"
    generated = codegen.gen_flaggems_python_kernel(
        op,
        fn_type,
        result,
        args,
        f"flag_gems.{op}",
        "random_inplace" if random else "inplace",
        func,
        [(str(a.type), a.name) for a in func.func.arguments.flat_positional]
        if random
        else [],
        typed=True,
    )
    assert "if (!result.is_same(self)) self.copy_(result);" in generated
    assert generated.count("self.copy_(result)") == 1
    assert (
        generated
        in (ROOT / "csrc/aten/generated/flaggems_python_kernels.cc").read_text()
    )


def test_hcu_floating_square_keeps_the_configured_mul_dispatcher(functions):
    func = functions["pow.Tensor_Scalar"]
    with codegen.local.parametrize(
        use_const_ref_for_mutable_tensors=func.use_const_ref_for_mutable_tensors,
        use_ilistref_for_tensor_lists=not codegen.should_use_arrayref(func),
    ):
        _, result, args = codegen.unified_sig(func)
    fn_type, _ = codegen.schema_to_cpp_name("pow.Tensor_Scalar")
    generated = codegen.gen_flaggems_python_kernel(
        "pow.Tensor_Scalar",
        fn_type,
        result,
        args,
        "flag_gems.pow_tensor_scalar",
        "functional_pure",
        func,
        typed=True,
    )
    assert "MulTensorFnSource.Available()" in generated
    assert 'GetBackendForOp("mul.Tensor") == Backend::kFlagGems' in generated
    assert "if (power == 3.0) return at::mul(at::mul(self, self), self);" in generated
    assert "c10::isFloatingType(self.scalar_type())" in generated
    assert "exponent.toDouble() == 2.0" in generated
    assert "return at::mul(self, self);" in generated
    assert "DeviceBoxingGuard" not in generated
    assert 'CallPythonOp_Generic("flag_gems.pow_tensor_scalar"' in generated
    assert (
        generated
        in (ROOT / "csrc/aten/generated/flaggems_python_kernels.cc").read_text()
    )


def test_retired_hosts_have_no_python_dispatcher():
    generated = ROOT / "csrc/aten/generated"
    kernels = (generated / "flaggems_python_kernels.cc").read_text()
    for op in re.findall(
        r'ADD_IMPL_TO_DISPATCHER\(\w+, \w+, "([^"]+)"',
        (generated / "ops.cc").read_text(),
    ):
        if codegen.vendor_only(op):
            fn, dispatcher = codegen.schema_to_cpp_name(op)
            assert f"REGISTER_IMPL_TO_DISPATCHER({fn}, {dispatcher}," not in kernels
            assert f'"aten::{op}"' not in kernels
