# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Trace the published neg graph boundary without a device or FlagGems."""

import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
from torch.fx.experimental.proxy_tensor import make_fx


def test_neg_capture_exposes_launcher_only_when_available(monkeypatch):
    monkeypatch.setitem(sys.modules, "flag_gems", ModuleType("flag_gems"))
    monkeypatch.delitem(sys.modules, "flag_gems.ops.neg", raising=False)
    path = Path(__file__).resolve().parents[2] / "torch_fl/host_compiler/lowering.py"
    table = runpy.run_path(str(path))["capture_decompositions"]
    library = torch.library.Library("torch_fl_capture_test", "FRAGMENT")
    library.define("opaque_neg(Tensor x) -> Tensor")
    library.impl("opaque_neg", torch.neg, "CompositeExplicitAutograd")
    op = torch.ops.torch_fl_capture_test.opaque_neg
    monkeypatch.setattr(torch.ops, "flag_gems", SimpleNamespace(_neg_graph_v1=op))
    assert op.default not in table()
    monkeypatch.setitem(
        sys.modules, "flag_gems.ops.neg", SimpleNamespace(neg_func=torch.neg)
    )
    x = torch.randn(9, 128)
    graph = make_fx(
        lambda t: op.default(t), decomposition_table=table(), tracing_mode="symbolic"
    )(x)
    targets = {node.target for node in graph.graph.nodes}
    assert op.default not in targets
    assert torch.ops.aten.neg.default in targets
    torch.testing.assert_close(graph(x), -x)
