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

"""The MetaX `torch.cuda.Stream` shim must present itself as a CUDA stream.

`_MetaxStreamShim` stands in for `torch.cuda.Stream` on the CPU torch wheel.
`torch.cuda.graph()` saves `torch.cuda.current_stream()` on entry and restores
it on exit through `_cuda_setStream`, which asserts
`stream_.device_type() == DeviceType::CUDA`. The underlying object is a MetaX
(CUDA-ABI) stream whose own device type is PrivateUse1, so reporting that value
made every graph-capture attempt fail on exit.
"""

import pytest
import torch_fl  # noqa: F401  -- must precede torch: relinks the vendor libtorch
import torch

from torch_fl import _build_config
from torch_fl.accelerator.metax._metax_compat import _MetaxStreamShim

pytestmark = pytest.mark.skipif(
    getattr(_build_config, "ACCELERATOR", "") != "metax",
    reason="the shim exists only on MetaX builds",
)


def test_stream_shim_reports_the_cuda_device_type():
    shim = _MetaxStreamShim(0)

    assert shim.device_type == 1  # c10::DeviceType::CUDA
    assert shim.device == torch.device("cuda", 0)
