# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the real Native Host graph state machine without the TX SDK or card."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform == "win32", reason="requires a POSIX C++ toolchain")
def test_tsingmicro_graph_lifecycle(tmp_path):
    torch = pytest.importorskip("torch")
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    csrc = Path(__file__).resolve().parents[2] / "csrc"
    fixture = Path(__file__).resolve().parent / "fixtures/tsingmicro_graph"
    torch_dir = Path(torch.__file__).resolve().parent
    probe = tmp_path / "graph"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O0",
            f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
            "-DUSE_TSINGMICRO=1",
            "-DFLAGOS_ACCEL_TSINGMICRO=1",
            "-DFLAGOS_NATIVE_HOSTS=1",
            "-DFLAGOS_NATIVE_CUDA_GRAPHS=1",
            f"-I{fixture}",
            f"-I{csrc}/include",
            f"-I{csrc}",
            f"-I{torch_dir}/include",
            f"-I{torch_dir}/include/torch/csrc/api/include",
            csrc / "native_host/cuda_graph.cc",
            csrc / "runtime/guard.cc",
            csrc / "runtime/functions.cc",
            csrc / "runtime/allocator/caching_device_allocator.cc",
            csrc / "runtime/accelerator/tsingmicro/stream.cc",
            csrc / "runtime/accelerator/tsingmicro/device.cc",
            fixture / "lifecycle.cc",
            f"-L{torch_dir}/lib",
            f"-Wl,-rpath,{torch_dir}/lib",
            "-ltorch_cpu",
            "-lc10",
            "-o",
            probe,
        ],
        timeout=240,
        check=True,
    )
    subprocess.run(
        [probe],
        env={**os.environ, "FLAGOS_USE_CACHING_ALLOCATOR": "1"},
        timeout=30,
        check=True,
    )
