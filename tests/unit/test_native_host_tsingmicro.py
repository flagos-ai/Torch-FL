# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""TsingMicro slice launch lowering without a FlagGems or TX runtime import."""

import ast
import hashlib
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from native_host_test_utils import import_native_host


frontend = import_native_host("compiler.frontend")
_SHORT = "_tsingmicro.ops.slice_backward"
_QUALIFIED = "flag_gems.runtime.backend." + _SHORT
_FIXTURE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_kernel = object()


def _launch_grid(numel):
    return (numel,)


def _launch_outer_grid(outer, segment_numel):
    return (outer, segment_numel)


def _launch_strided_grid(outer, slice_len, inner):
    return (outer, slice_len, inner)


def slice_backward(value, rows, length, width):
    _kernel[_launch_grid(rows * width)](value)
    _kernel[_launch_outer_grid(rows, length * width)](value)
    _kernel[_launch_strided_grid(rows, length, width)](value)
    return value


@pytest.mark.parametrize("provider", [_SHORT, _QUALIFIED])
def test_slice_backward_emits_native_grids(monkeypatch, provider):
    monkeypatch.setattr(slice_backward, "__module__", provider)
    monkeypatch.setattr(frontend, "_TSINGMICRO_SLICE_SHA256", _FIXTURE_SHA256)
    hosts = SimpleNamespace(
        originals={provider: sys.modules[__name__]}, resolve=lambda value: value
    )
    launcher = SimpleNamespace(
        register_script_kernel=lambda kernel: 0, register_foreign=lambda *_: 0
    )
    compiler = frontend.Frontend(hosts, launcher)
    source = compiler.source(
        slice_backward,
        "def f(value: torch.Tensor, rows: int, length: int, width: int) -> torch.Tensor: pass",
    )
    assert not compiler.fallback_functions, compiler.fallback_reasons
    grids = [
        ast.unparse(node.args[-1])
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "torch.ops.flagos_source_native.launch"
    ]
    assert grids == [
        "[rows * width]",
        "[rows, length * width]",
        "[rows, length, width]",
    ]


@pytest.mark.parametrize(
    "provider,name,match_hash",
    [
        (_QUALIFIED, "slice_backward", False),
        ("other." + _SHORT, "slice_backward", True),
        (_QUALIFIED, "other", True),
    ],
)
def test_slice_grid_lowering_keeps_source_guards(
    monkeypatch, provider, name, match_hash
):
    monkeypatch.setattr(slice_backward, "__module__", provider)
    monkeypatch.setattr(slice_backward, "__name__", name)
    if match_hash:
        monkeypatch.setattr(frontend, "_TSINGMICRO_SLICE_SHA256", _FIXTURE_SHA256)
    definition = ast.parse(inspect.getsource(slice_backward)).body[0]
    original = ast.dump(definition)
    frontend.lower_tsingmicro_slice_grids(slice_backward, definition)
    assert ast.dump(definition) == original
