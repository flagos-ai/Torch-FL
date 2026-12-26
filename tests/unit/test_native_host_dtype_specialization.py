# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Dtype admission may remove only branches of unchanged guarded inputs."""

import hashlib
import importlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "dtype_specialization_compiler"
spec = importlib.util.spec_from_file_location(
    PACKAGE,
    ROOT / "torch_fl/native_host/compiler/__init__.py",
    submodule_search_locations=[str(ROOT / "torch_fl/native_host/compiler")],
)
module = importlib.util.module_from_spec(spec)
sys.modules[PACKAGE] = module
spec.loader.exec_module(module)
frontend = importlib.import_module(PACKAGE + ".frontend")


@pytest.fixture()
def concat_input(tmp_path, monkeypatch):
    # Exercise the selection independently of an installed accelerator wheel.
    name = "flag_gems.runtime.backend._ascend.ops.cat"
    path = tmp_path / "cat.py"
    path.write_text(
        """def cat(A, dim=0):
    grad_enabled = torch.is_grad_enabled()
    if any(
        (grad_enabled and t.requires_grad)
        or _is_graph_tensor(t)
        or t.ndim == 0
        or not t.is_contiguous()
        or t.numel() > 2**31 - 1
        or t.dtype != A[0].dtype
        for t in A
    ):
        from flag_gems.ops.cat import cat as common_cat
        return common_cat(A, dim)
    return A[0]
"""
    )
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module, {
        "id": "published_concat",
        "op": "aten::cat",
        "module": name,
        "function": "cat",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "dtypes": ["Float", "BFloat16"],
        "same_tensor_metadata": True,
        "min_tensors": 2,
        "unit_stride_axis": True,
    }


def test_only_selected_concat_uses_typed_entry_guards(concat_input):
    module, selection = concat_input
    function = module.cat
    hosts = SimpleNamespace(originals={module.__name__: module}, resolve=lambda fn: fn)
    compiler = frontend.Frontend(hosts, SimpleNamespace())
    code = compiler.source(
        function,
        "def f(A: List[torch.Tensor], dim: int = 0) -> torch.Tensor: pass",
        published_source=selection,
    )
    assert not compiler.fallback_functions
    assert "return A[0]" in code and "common_cat" not in code
    assert frontend.ascend_concat_source(function, None) is None
    assert frontend.ascend_concat_source(function, {"id": "other"}) is None


@pytest.mark.parametrize(
    "change",
    [
        {"sha256": "0" * 64},
        {"module": "flag_gems.ops.cat"},
        {"op": "aten::stack"},
        {"same_tensor_metadata": False},
        {"min_tensors": 1},
        {"unit_stride_axis": False},
    ],
)
def test_published_concat_rejects_changed_source_or_policy(concat_input, change):
    module, selection = concat_input
    with pytest.raises(ValueError, match="source or admission policy"):
        frontend.ascend_concat_source(module.cat, {**selection, **change})


def test_published_concat_rechecks_guard_after_a_digest_update(concat_input):
    module, selection = concat_input
    path = Path(module.__file__)
    path.write_text(path.read_text().replace("2**31 - 1", "1024"))
    selection["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="cat guard"):
        frontend.ascend_concat_source(module.cat, selection)


def guarded_host(value):
    if value.is_complex():
        return value + value
    return value


def rebound_host(value, other):
    value = other
    if value.is_complex():
        return value + value
    return value


def helper(value):
    if value.is_complex():
        return value + value
    return value


def helper_host(value):
    return helper(value)


def source(function, dtypes, signature):
    hosts = SimpleNamespace(
        originals={__name__: sys.modules[__name__]}, resolve=lambda fn: fn
    )
    compiler = frontend.Frontend(hosts, SimpleNamespace())
    generated = compiler.source(function, signature, input_dtypes=dtypes)
    assert not compiler.fallback_functions, compiler.fallback_reasons
    return generated


@pytest.mark.parametrize("dtypes", [(), ("ComplexFloat",), ("Float", "ComplexFloat")])
def test_unguarded_or_complex_inputs_keep_the_runtime_branch(dtypes):
    generated = source(
        guarded_host, dtypes, "def f(value: torch.Tensor) -> torch.Tensor: pass"
    )
    assert "value.is_complex()" in generated


def test_guarded_real_input_avoids_unreachable_complex_helpers():
    generated = source(
        guarded_host,
        ("Float", "BFloat16"),
        "def f(value: torch.Tensor) -> torch.Tensor: pass",
    )
    assert "is_complex" not in generated
    assert "value + value" not in generated
    assert "return value" in generated


def test_rebinding_a_guarded_input_keeps_its_runtime_branch():
    generated = source(
        rebound_host,
        ("Float", "BFloat16"),
        "def f(value: torch.Tensor, other: torch.Tensor) -> torch.Tensor: pass",
    )
    assert "value.is_complex()" in generated


def test_input_constraints_do_not_apply_to_an_unconstrained_helper():
    generated = source(
        helper_host,
        ("Float", "BFloat16"),
        "def f(value: torch.Tensor) -> torch.Tensor: pass",
    )
    assert "value.is_complex()" in generated
