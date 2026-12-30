# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ctypes
import os
import shlex
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch

import torch_fl
from torch_fl._platform import detect_platform


_GRAPH_SOURCE = r"""
#include <flagos_cuda_graph.h>

#include <exception>
#include <stdexcept>
#include <string>

extern "C" const char* run_graph(
    void* dst, void* src, const void* replacement, size_t bytes, int device) {
  try {
    const auto stream = GetCurrentStreamForDevice(device);
    const auto copy = [&](void* out, const void* in) {
      if (MemcpyAsync(out, in, bytes, MemcpyDeviceToDevice, stream) != Success) {
        throw std::runtime_error("Device-to-device copy failed");
      }
    };
    c10::flagos::NativeCudaGraph graph;
    copy(dst, src);
    graph.end_capture();
    copy(src, replacement);
    graph.replay();
    graph.reset();
    return nullptr;
  } catch (const std::exception& error) {
    static thread_local std::string message;
    message = error.what();
    return message.c_str();
  }
}
"""


def _check_installed_cpp_graph():
    torch_fl.native_host.require_native_enqueues()
    package = Path(torch_fl.__file__).resolve().parent
    with TemporaryDirectory() as directory:
        source = Path(directory) / "graph.cc"
        library = source.with_suffix(".so")
        source.write_text(_GRAPH_SOURCE)
        result = subprocess.run(
            [
                *shlex.split(os.environ.get("CXX", "c++")),
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(source),
                f"-I{package / 'include'}",
                f"-L{package / 'lib'}",
                f"-Wl,-rpath,{package / 'lib'}",
                "-Wl,-z,defs",
                "-ltorch_fl",
                "-lflagos",
                "-o",
                str(library),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        run_graph = ctypes.CDLL(str(library)).run_graph
        run_graph.argtypes = (ctypes.c_void_p,) * 3 + (ctypes.c_size_t, ctypes.c_int)
        run_graph.restype = ctypes.c_char_p
        device = torch.device("flagos", torch.flagos.current_device())
        side = torch.Stream(device=device)
        expected = torch.arange(257, dtype=torch.int64)
        with side:
            replacement = expected.to(device)
            source = (expected + 5).to(device)
            output = torch.empty_like(source)
            side.synchronize()
            error = run_graph(
                output.data_ptr(),
                source.data_ptr(),
                replacement.data_ptr(),
                source.nbytes,
                device.index,
            )
        assert error is None, error
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@pytest.mark.anyplatform
def test_installed_cpp_cuda_graph(pytestconfig):
    if detect_platform() not in {"cuda", "ppu"}:
        return
    from ._native_host import run_native_host_case

    run_native_host_case(_check_installed_cpp_graph, pytestconfig)
