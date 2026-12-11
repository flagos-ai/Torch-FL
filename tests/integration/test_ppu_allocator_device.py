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

"""PPU regression for allocations with a deferred c10 CUDA device target."""

import os
import subprocess
import sys
import textwrap

import pytest

from platform_support import detect_platform


pytestmark = pytest.mark.multi_device


def test_ppu_allocator_uses_runtime_device_with_deferred_c10_target():
    if detect_platform() != "ppu":
        pytest.skip("requires the PPU CUDA-compatible runtime")

    # An earlier allocation on device 0 can create its primary context and
    # prevent MaybeSetDevice from deferring the switch. Use a fresh process.
    code = textwrap.dedent(
        """\
        import ctypes
        from pathlib import Path

        import torch_fl
        import torch

        if torch_fl.flagos.device_count() < 2:
            raise SystemExit(77)

        def loaded_library(soname):
            maps = Path("/proc/self/maps").read_text().splitlines()
            return ctypes.CDLL(next(line.split()[-1] for line in maps if soname in line))

        runtime = loaded_library("/libcudart.so")
        c10 = loaded_library("/libc10_cuda.so")
        hggc = ctypes.CDLL("/usr/local/PPU_SDK/lib/libhggc.so")
        current_device = c10._ZN3c104cuda14current_deviceEv
        current_device.restype = ctypes.c_int8
        maybe_set_device = c10._ZN3c104cuda14MaybeSetDeviceEa
        maybe_set_device.argtypes = [ctypes.c_int8]

        cpu = torch.arange(40).reshape(1, 40)
        for name, allocate in (
            ("empty", lambda: torch.empty(cpu.shape, dtype=cpu.dtype, device="flagos:1")),
            ("empty_strided", lambda: torch.empty_strided(
                cpu.shape, cpu.stride(), dtype=cpu.dtype, device="flagos:1"
            )),
            ("to", lambda: cpu.to("flagos:1")),
        ):
            assert runtime.cudaSetDevice(1) == 0
            assert maybe_set_device(0) == 0
            runtime_device = ctypes.c_int(-1)
            assert runtime.cudaGetDevice(ctypes.byref(runtime_device)) == 0
            if (runtime_device.value, current_device()) != (1, 0):
                if name == "empty":
                    raise SystemExit(78)
                raise AssertionError("could not reproduce the device split again")

            tensor = allocate()
            ordinal = ctypes.c_int(-1)
            # HG_POINTER_ATTRIBUTE_DEVICE_ORDINAL from the PPU SDK.
            assert hggc.hgPointerGetAttribute(
                ctypes.byref(ordinal), 9, ctypes.c_uint64(tensor.data_ptr())
            ) == 0
            assert tensor.device == torch.device("flagos:1")
            assert ordinal.value == 1, f"{name} allocated on device {ordinal.value}"
            if name == "to":
                torch.testing.assert_close(tensor.cpu(), cpu)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "FLAGOS_USE_CACHING_ALLOCATOR": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    if completed.returncode == 77:
        pytest.skip("requires two visible PPU devices")
    if completed.returncode == 78:
        pytest.skip("the runtime did not defer the initial device switch")
    assert completed.returncode == 0, completed.stdout + completed.stderr
