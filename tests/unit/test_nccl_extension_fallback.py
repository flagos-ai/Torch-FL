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

from datetime import timedelta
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


def test_native_binding_keeps_its_type_and_adapts_the_eager_device(monkeypatch):
    class NativeNCCL(pg.dist.ProcessGroupGloo):
        class Options:
            pass

        def __init__(self, store, rank, world_size, options):
            super().__init__(store, rank, world_size, timeout=options._timeout)
            self.eager_devices = []

        def eager_connect_single_device(self, device):
            self.eager_devices.append(device)

    monkeypatch.setattr(pg.dist, "ProcessGroupNCCL", NativeNCCL, raising=False)
    store = pg.dist.HashStore()
    group = pg.ProcessGroupFlagOS.__new__(pg.ProcessGroupFlagOS)
    assert group._try_build_nccl(store, 0, 1, timedelta(seconds=10))

    outer = pg.dist.ProcessGroup(store, 0, 1)
    device = pg.torch.device("flagos:3")
    outer._register_backend(
        device, pg.dist.ProcessGroup.BackendType.CUSTOM, group._inner
    )
    backend = outer._get_backend(device)
    assert isinstance(backend, NativeNCCL)
    backend.eager_connect_single_device(device)
    backend.eager_connect_single_device(pg.torch.device("cuda:5"))
    assert backend.eager_devices == [
        pg.torch.device("cuda:3"),
        pg.torch.device("cuda:5"),
    ]
