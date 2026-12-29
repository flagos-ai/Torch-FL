# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("module", ["torch._utils", "torch._C", "other"])
@pytest.mark.parametrize("enabled", [True, False])
def test_graph_aliases_replace_only_cpu_placeholders(monkeypatch, module, enabled):
    extension = SimpleNamespace()
    if enabled:
        extension._begin_cuda_graph = object()
    path = Path(__file__).resolve().parents[2] / "torch_fl/flagos/_cuda_graph.py"
    monkeypatch.setitem(sys.modules, "_alias_test", SimpleNamespace(_C=extension))
    spec = importlib.util.spec_from_file_location(
        "_alias_test.flagos._cuda_graph", path
    )
    _cuda_graph = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_cuda_graph)
    original = object()
    binding = type("_CUDAGraph", (), {"__module__": module})
    graphs = SimpleNamespace(CUDAGraph=original, graph=original)
    cuda = SimpleNamespace(CUDAGraph=original, graph=original, graphs=graphs)
    torch = SimpleNamespace(cuda=cuda, _C=SimpleNamespace(_CUDAGraph=binding))
    _cuda_graph.install_cuda_graph_aliases(torch)
    replace = enabled and module == "torch._utils"
    for namespace in (cuda, graphs):
        assert namespace.CUDAGraph is (_cuda_graph.CUDAGraph if replace else original)
        assert namespace.graph is (_cuda_graph.graph if replace else original)
