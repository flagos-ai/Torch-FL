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

"""Extend Cosmos' architecture probe for the Native Host FA3 implementation."""

import builtins
import os
import sys
from functools import wraps
from importlib.machinery import PathFinder
from importlib.util import find_spec
from types import SimpleNamespace

import torch
import torch.distributed as dist

from torch_fl import _env

_TARGET = "cosmos_framework.model.attention.utils"
_SMALL_ATTENTION = "cosmos_framework.model.generator.mot.small_action_attention"


def _bind_compiled_attention(module):
    # CPU PyTorch reports is_cuda=False on PrivateUse1. At production sequence
    # lengths the eager FlexAttention decomposition materializes the dense
    # attention matrix. Use the same compiled function as the CUDA path.
    import triton
    from torch._inductor.runtime import triton_helpers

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

    eager = module.flex_attention

    @wraps(eager)
    def attention(query, *args, **kwargs):
        if query.device.type == "flagos":
            # Inductor selects conservative tiles for PrivateUse1. Match the
            # PyTorch 2.10 Hopper BF16 template's reduction order.
            if (
                query.dtype == torch.bfloat16
                and query.size(-1) == 64
                and torch.cuda.get_device_capability(query.device.index) == (9, 0)
                and "kernel_options" not in kwargs
            ):
                kwargs["kernel_options"] = dict(
                    fwd_BLOCK_M=128,
                    fwd_BLOCK_N=128,
                    fwd_num_warps=4,
                    fwd_num_stages=3,
                    bwd_BLOCK_M1=64,
                    bwd_BLOCK_N1=128,
                    bwd_BLOCK_M2=128,
                    bwd_BLOCK_N2=64,
                    bwd_num_warps=8,
                    bwd_num_stages=3,
                )
            return module._compiled_attention(query, *args, **kwargs)
        return eager(query, *args, **kwargs)

    module.flex_attention = attention


def _extend(module):
    original = module.get_arch_tag

    @wraps(original)
    def get_arch_tag(device=None):
        if device is not None and device.type == "flagos":
            major, minor = torch.cuda.get_device_capability(device.index)
            return major * 10 + minor
        return original(device)

    module.get_arch_tag = get_arch_tag


_ADAM_MODULES = {
    "cosmos_framework.utils.generator.fused_adam",
    "cosmos_framework.utils.reasoner.fused_adam",
}


def _load_adam(module, execute):
    """Bind the original optimizer to the TE C API only inside this module."""
    from _native_te_adam import adam

    def unsupported(*args):
        raise NotImplementedError("Native TE Adam requires capturable=True")

    def apply(op, overflow, tensors, *args):
        return op(tensors, overflow, *args)

    optimizers = SimpleNamespace(
        multi_tensor_applier=apply,
        multi_tensor_adam=unsupported,
        multi_tensor_adam_capturable=adam,
        multi_tensor_adam_capturable_master=adam,
    )
    te = SimpleNamespace(pytorch=SimpleNamespace(optimizers=optimizers))

    def optimizer_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0:
            if name == "transformer_engine":
                return te
            if name == "transformer_engine_torch":
                return optimizers
        return builtins.__import__(name, globals, locals, fromlist, level)

    module.__builtins__ = dict(vars(builtins), __import__=optimizer_import)
    try:
        execute(module)
    finally:
        module.__builtins__["__import__"] = builtins.__import__


class _ArchitectureFinder:
    """Install before Cosmos binds get_arch_tag in its backend modules."""

    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        if (
            fullname not in (_TARGET, _SMALL_ATTENTION)
            and fullname not in _ADAM_MODULES
        ):
            return None
        if fullname in _ADAM_MODULES and find_spec("_native_te_adam") is None:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return None
        execute = spec.loader.exec_module

        def load(module):
            if fullname in _ADAM_MODULES:
                _load_adam(module, execute)
            elif fullname == _SMALL_ATTENTION:
                execute(module)
                _bind_compiled_attention(module)
            else:
                execute(module)
                _extend(module)

        spec.loader.exec_module = load
        return spec


def install():
    # PyTorch 2.10 DCP imports the probe by value. Its CUDA-first answer
    # prevents _OverlappingCpuLoader from staging PrivateUse1 tensors.
    from torch.distributed.checkpoint import filesystem

    if hasattr(filesystem, "_get_available_device_type"):
        filesystem._get_available_device_type = torch._C._get_privateuse1_backend_name

    # Cosmos uses CPU buffers for backend names other than nccl. Keep
    # internal c10d registration and explicit host groups unchanged.
    if _env.flag("FLAGOS_DIST_NATIVE_NCCL") and not getattr(
        dist.get_backend, "_native_nccl", False
    ):
        from torch_fl.comm.native_nccl import nccl_version

        torch.cuda.nccl.version = nccl_version
        original = dist.get_backend

        @wraps(original)
        def get_backend(group=None):
            name = original(group)
            return dist.Backend.NCCL if name == "flagos" else name

        get_backend._native_nccl = True
        dist.get_backend = get_backend

    ops = torch.ops.torch_fl_fa3
    if (
        os.environ.get("COSMOS_FA3_PROVIDER", "nv") == "nv"
        and hasattr(ops, "fwd")
        and hasattr(ops, "bwd")
        and _ArchitectureFinder not in sys.meta_path
        and _TARGET not in sys.modules
    ):
        sys.meta_path.insert(0, _ArchitectureFinder)
