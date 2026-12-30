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

"""Check NVIDIA Native Host architecture selection without a GPU toolkit."""

import shutil
import subprocess
from pathlib import Path

import pytest


_ARCH_OPTION = "FLAGOS_NVIDIA_CUDA_ARCHITECTURES"
_ARCH_CMAKE = Path(__file__).resolve().parents[2] / "cmake/nvidia_native_host.cmake"


@pytest.mark.parametrize(
    "environment,cache,expected",
    [
        (None, None, "75;80-real;90-real"),
        ("80-real", None, "80-real"),
        ("90-real", None, "90-real"),
        ("75-real", "80-real;90-real", "80-real;90-real"),
        ("90-real", "", "75;80-real;90-real"),
    ],
    ids=["default", "sm80", "sm90", "cache-list", "restore-default"],
)
def test_nvidia_native_host_architectures(
    tmp_path, monkeypatch, environment, cache, expected
):
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("CMake is required to check target properties")

    if environment is None:
        monkeypatch.delenv(_ARCH_OPTION, raising=False)
    else:
        monkeypatch.setenv(_ARCH_OPTION, environment)
    (tmp_path / "CMakeLists.txt").write_text(
        f"""cmake_minimum_required(VERSION 3.18)
project(check_nvidia_architectures NONE)
include("{_ARCH_CMAKE.as_posix()}")
add_library(native_host INTERFACE)
set_property(TARGET native_host PROPERTY CUDA_ARCHITECTURES 75)
flagos_configure_nvidia_native_host_architectures(native_host)
get_target_property(standard native_host CUDA_STANDARD)
if(NOT standard STREQUAL "20")
  message(FATAL_ERROR "NVIDIA Native Host requires CUDA C++20")
endif()
get_target_property(architectures native_host CUDA_ARCHITECTURES)
file(WRITE "architectures.txt" "${{architectures}}")
""",
        encoding="utf-8",
    )
    command = [cmake, "-S", str(tmp_path), "-B", str(tmp_path / "build")]
    if cache is not None:
        command.append(f"-D{_ARCH_OPTION}={cache}")
    result = subprocess.run(
        command, check=False, capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "architectures.txt").read_text(encoding="utf-8") == expected
