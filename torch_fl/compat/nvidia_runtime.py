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

import ctypes
import os
from functools import wraps
from pathlib import Path

import torch

from torch_fl import _env


def _register_inductor_device_to_aten():
    from torch._inductor.codegen.cpp_utils import DEVICE_TO_ATEN

    # AOTI loads generated DSOs independently. Make the existing runtime's
    # guard symbols available to those DSOs without loading a second copy.
    runtime = Path(__file__).resolve().parents[1] / "lib" / "libtorch_fl.so"
    if not hasattr(torch._C, "_cuda_getDeviceCount") and runtime.is_file():
        ctypes.CDLL(str(runtime), mode=os.RTLD_NOLOAD | ctypes.RTLD_GLOBAL)
    DEVICE_TO_ATEN.setdefault("flagos", "at::kPrivateUse1")


def _add_cplus_include_path():
    include_dir = str(Path(__file__).resolve().parent / "include")
    existing = os.environ.get("CPLUS_INCLUDE_PATH", "")
    entries = existing.split(os.pathsep) if existing else []
    if include_dir in entries:
        return
    os.environ["CPLUS_INCLUDE_PATH"] = (
        include_dir + os.pathsep + existing if existing else include_dir
    )


def _install_conv_memory_format_compat():
    original = getattr(torch._C, "_conv_determine_backend_memory_format", None)
    if original is None or getattr(
        original, "_flagos_conv_memory_format_compat", False
    ):
        return

    from torch._prims_common import suggest_memory_format
    from torch._subclasses.fake_tensor import FakeTensor

    def _is_flagos_fake_bf16_4d(tensor):
        return (
            isinstance(tensor, FakeTensor)
            and tensor.device.type == "flagos"
            and tensor.ndim == 4
            and tensor.dtype == torch.bfloat16
        )

    @wraps(original)
    def determine_backend_memory_format(input, weight, *args, **kwargs):
        if (
            _is_flagos_fake_bf16_4d(input)
            and _is_flagos_fake_bf16_4d(weight)
            and (
                suggest_memory_format(input) == torch.channels_last
                or suggest_memory_format(weight) == torch.channels_last
            )
        ):
            return torch.channels_last
        return original(input, weight, *args, **kwargs)

    determine_backend_memory_format._flagos_conv_memory_format_compat = True
    torch._C._conv_determine_backend_memory_format = determine_backend_memory_format


def _install_flex_attention_heuristics():
    from torch_fl.compat import cuda

    if not cuda.is_active():
        return

    try:
        from torch._inductor.choices import InductorChoices
    except (ImportError, AttributeError):
        return

    fwd = getattr(InductorChoices, "get_flex_attention_fwd_configs", None)
    bwd = getattr(InductorChoices, "get_flex_attention_bwd_configs", None)
    if not callable(fwd) or not callable(bwd):
        return
    if getattr(fwd, "_flagos_flex_attention_heuristics", False) or getattr(
        bwd, "_flagos_flex_attention_heuristics", False
    ):
        return
    if not callable(getattr(InductorChoices, "get_config_heuristics", None)):
        return

    from inspect import Parameter, signature

    def _device_type_spec(method):
        try:
            parameters = list(signature(method).parameters.values())[1:]
        except (TypeError, ValueError):
            return None
        position = 0
        for parameter in parameters:
            if parameter.name == "device_type":
                if parameter.kind is Parameter.KEYWORD_ONLY:
                    return None, True
                if parameter.kind in (
                    Parameter.POSITIONAL_ONLY,
                    Parameter.POSITIONAL_OR_KEYWORD,
                ):
                    return (
                        position,
                        parameter.kind is Parameter.POSITIONAL_OR_KEYWORD,
                    )
                return None
            if parameter.kind in (
                Parameter.POSITIONAL_ONLY,
                Parameter.POSITIONAL_OR_KEYWORD,
            ):
                position += 1
        return None

    fwd_spec = _device_type_spec(fwd)
    bwd_spec = _device_type_spec(bwd)
    if fwd_spec is None or bwd_spec is None:
        return

    def _wrap(original, spec):
        position, accepts_keyword = spec

        @wraps(original)
        def wrapper(self, *args, **kwargs):
            # FlagOS has no tuned flex heuristic and uses the generic fallback.
            # With the CUDA alias active, reuse PyTorch's CUDA heuristic instead.
            if cuda.is_active():
                if accepts_keyword and kwargs.get("device_type") == "flagos":
                    kwargs = {**kwargs, "device_type": "cuda"}
                elif (
                    position is not None
                    and position < len(args)
                    and args[position] == "flagos"
                ):
                    args = args[:position] + ("cuda",) + args[position + 1 :]
            return original(self, *args, **kwargs)

        wrapper._flagos_flex_attention_heuristics = True
        return wrapper

    InductorChoices.get_flex_attention_fwd_configs = _wrap(fwd, fwd_spec)
    InductorChoices.get_flex_attention_bwd_configs = _wrap(bwd, bwd_spec)


def install():
    # AOTInductor models include our flagos.h shim and resolve "flagos" in
    # generated code to the PrivateUse1 dispatch key.
    _add_cplus_include_path()
    _register_inductor_device_to_aten()
    _install_conv_memory_format_compat()
    _install_flex_attention_heuristics()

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
