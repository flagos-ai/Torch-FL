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

"""Library loading for the PyTorch and native extension startup phases."""

import ctypes
import os

from torch_fl import _env

_PACKAGE_DIR = os.path.dirname(os.path.dirname(__file__))


def _disable_vendor_backend_autoload() -> None:
    """Prevent vendor backend entry points from loading a second Torch provider."""
    _env.set_foreign("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")


def preload() -> None:
    """Keep the official Torch core and reserve PrivateUse1 for Torch-FL."""
    _disable_vendor_backend_autoload()


def load_extension_dependencies(torch_file: str) -> None:
    """Expose the symbols used by the extension and external launchers."""
    # Ascend's Triton launcher resolves c10/ATen from the global namespace.
    torch_lib = os.path.join(os.path.dirname(torch_file), "lib")
    for name in ("libc10.so", "libtorch.so", "libtorch_cpu.so"):
        path = os.path.join(torch_lib, name)
        if os.path.exists(path):
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)

    # FlagGems' liboperators.so resolves GetCurrentStream from this library.
    stream_api = os.path.join(_PACKAGE_DIR, "lib", "libstream_api.so")
    if os.path.exists(stream_api):
        ctypes.CDLL(stream_api, mode=ctypes.RTLD_GLOBAL)
