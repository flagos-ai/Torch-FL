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

"""Inductor's cudagraph device gate is patched once, not once per compile.

``flagos_compile_backend()`` installs ``_patch_cudagraph_device_gate()`` on
every compilation. Wrapping the current function each time grows the call chain
until the device check raises ``RecursionError``; the patch has to be idempotent.
"""

import pytest

import torch_fl  # noqa: F401  -- must precede torch: relinks the vendor libtorch

torch = pytest.importorskip("torch")

from torch._inductor import cudagraph_utils as cudagraph_utils  # noqa: E402

from torch_fl.compile import inductor_backend  # noqa: E402


def test_device_gate_patch_is_idempotent(monkeypatch):
    def fresh(device_node_mapping):
        return "skip"

    monkeypatch.setattr(
        cudagraph_utils, "check_multiple_devices_or_any_cpu_nodes", fresh
    )

    inductor_backend._patch_cudagraph_device_gate()
    installed = cudagraph_utils.check_multiple_devices_or_any_cpu_nodes
    assert installed is not fresh

    inductor_backend._patch_cudagraph_device_gate()
    assert cudagraph_utils.check_multiple_devices_or_any_cpu_nodes is installed
