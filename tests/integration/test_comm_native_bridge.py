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

"""Verify the installed Hygon wheel communicates via FlagCX on CPU Torch."""

import pytest
import torch
import torch.distributed as dist
import torch_fl


@pytest.mark.dcu
def test_hygon_flagcx_all_reduce():
    assert torch.__version__.endswith("+cpu")
    with torch_fl.flagos.device(0):
        dist.init_process_group("flagos", store=dist.HashStore(), rank=0, world_size=1)
        try:
            group = dist.distributed_c10d._get_default_group()
            assert "flagcx" in group._inner._get_backend_name().lower()
            tensor = torch.ones(8, device="flagos:0")
            dist.all_reduce(tensor)
            assert group._inner.device_ops.device == tensor.device
            torch.testing.assert_close(tensor.cpu(), torch.ones(8), rtol=0, atol=0)
        finally:
            dist.destroy_process_group()
