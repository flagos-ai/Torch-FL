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

"""Single-rank FlagOS collectives with no external communicator."""

import builtins

import pytest
import torch
import torch.distributed as dist

import torch_fl
from torch_fl.comm.process_group import ProcessGroupFlagOS


@pytest.mark.anyplatform
def test_single_rank_allreduce_without_external_communicator(monkeypatch):
    def unavailable(self, store, rank, world_size, timeout):
        return False

    import_module = builtins.__import__

    def import_without_vendor_torch(name, *args, **kwargs):
        if name.partition(".")[0] in {
            "torch_npu",
            "torch_musa",
            "torch_gcu",
            "torch_xmlir",
            "_flagos_nccl",
        }:
            pytest.fail(f"Collective setup attempted to import {name}")
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(ProcessGroupFlagOS, "_try_build_flagcx", unavailable)
    monkeypatch.setattr(builtins, "__import__", import_without_vendor_torch)
    monkeypatch.setenv("FLAGOS_DIST_STAGED_GLOO", "1")

    with torch_fl.flagos.device(0):
        dist.init_process_group(
            backend="flagos", store=dist.HashStore(), rank=0, world_size=1
        )
        try:
            expected = torch.tensor([2.0, -3.0])
            value = expected.to("flagos:0")
            dist.all_reduce(value)
            torch.testing.assert_close(value.cpu(), expected, rtol=0, atol=0)
        finally:
            dist.destroy_process_group()
