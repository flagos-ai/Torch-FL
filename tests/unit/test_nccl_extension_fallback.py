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

"""CPU PyTorch must never import a vendor fallback."""

import sys
import pytest

pg = pytest.importorskip("torch_fl.comm.process_group")


@pytest.mark.parametrize("backend", ["nccl", "mccl"])
def test_cpu_torch_declines_missing_bindings(monkeypatch, backend):
    monkeypatch.delattr(
        pg.torch.distributed, "ProcessGroup" + backend.upper(), raising=False
    )
    group = pg.ProcessGroupFlagOS.__new__(pg.ProcessGroupFlagOS)
    before = set(sys.modules)
    assert not getattr(group, "_try_build_" + backend)(None, 0, 1, None)
    assert not (set(sys.modules) - before) & {
        "torch_musa",
        "_flagos_nccl",
        "torch_fl.comm._nccl_ext",
    }
