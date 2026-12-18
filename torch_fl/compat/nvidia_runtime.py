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

"""Optional NVIDIA Native Host support for Inductor and checkpoint staging."""

from functools import wraps

import torch

from torch_fl import _env


def install():

    # PyTorch 2.10 DCP imports the probe by value. Its CUDA-first answer
    # prevents _OverlappingCpuLoader from staging PrivateUse1 tensors.
    from torch.distributed.checkpoint import filesystem

    if hasattr(filesystem, "_get_available_device_type"):
        filesystem._get_available_device_type = torch._C._get_privateuse1_backend_name

    if _env.flag("FLAGOS_DIST_NATIVE_NCCL"):
        from torch_fl.comm.native_nccl import nccl_version

        torch.cuda.nccl.version = nccl_version

    # CPU PyTorch can miss an already active Triton CUDA driver.
    try:
        import triton
        from torch._inductor.runtime import triton_helpers
    except ImportError:
        return
    if not hasattr(triton_helpers, "set_driver_to_gpu"):
        return
    original = triton_helpers.set_driver_to_gpu
    if not getattr(original, "_flagos_cuda_driver", False):

        @wraps(original)
        def select_gpu():
            driver = triton.runtime.driver.active
            if driver.get_current_target().backend == "cuda":
                return
            return original()

        select_gpu._flagos_cuda_driver = True
        triton_helpers.set_driver_to_gpu = select_gpu
