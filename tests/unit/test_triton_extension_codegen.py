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

"""Module globals in custom Triton kernel sources."""

import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace


_restore = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "torch_fl/compile/triton_constexpr.py")
)["_restore_flaggems_extension"]


def test_extension_survives_fresh_worker(monkeypatch):
    module = ModuleType("flag_gems.utils.triton_lang_extension")
    module.program_id = lambda axis: 7 + axis
    utils = ModuleType("flag_gems.utils")
    utils.triton_lang_extension = module
    monkeypatch.setitem(sys.modules, "flag_gems.utils", utils)
    source = "def addmm(): return ext.program_id(0)"
    kernel = SimpleNamespace(fn=SimpleNamespace(__globals__={"ext": module}))
    generated = _restore(kernel, source)
    assert generated.startswith(source)
    assert _restore(kernel, generated) == generated
    worker = {}
    exec(generated, worker)
    assert worker["addmm"]() == 7
    assert _restore(kernel, "def other(): pass") == "def other(): pass"
    kernel.fn.__globals__["ext"] = ModuleType("other")
    assert _restore(kernel, source) == source
