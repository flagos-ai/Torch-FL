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

import functools
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
from torch.fx.experimental.proxy_tensor import make_fx


def test_symbolic_tiles_bypass_only_the_cache(monkeypatch):
    monkeypatch.setitem(sys.modules, "flag_gems", ModuleType("flag_gems"))
    path = Path(__file__).resolve().parents[2] / "torch_fl/host_compiler/lowering.py"
    wrap = runpy.run_path(str(path))["symbolic_tile_selector"]

    @functools.lru_cache(maxsize=16)
    def tile(budget, size):
        return min(budget, size)

    assert wrap(tile.__wrapped__) is tile.__wrapped__
    select = wrap(tile)
    assert select(512, 32) == select(512, 32) == 32
    previous = tile.cache_info()
    assert previous.hits == 1

    def pointwise(x):
        return x.flatten()[: select(512, x.numel())]

    graph = make_fx(pointwise, tracing_mode="symbolic")(torch.randn(9, 128))
    assert tile.cache_info() == previous
    for rows in (7, 19):
        x = torch.randn(rows, 128)
        torch.testing.assert_close(graph(x), x.flatten()[:512])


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
