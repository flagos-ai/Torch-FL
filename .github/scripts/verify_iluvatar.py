# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate the isolated CPU torch core and independent Iluvatar runtime."""

import argparse
import ctypes
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


_COREX_PROBE_TIMEOUT_SECONDS = 30


def report_corex_libraries():
    try:
        mappings = Path("/proc/self/maps").read_text()
    except OSError:
        return
    libraries = {
        fields[5]
        for line in mappings.splitlines()
        if len(fields := line.split(None, 5)) == 6
        and Path(fields[5]).name.startswith(
            ("libcuda.so", "libcudart.so", "libixthunk.so", "libixml.so")
        )
    }
    for library in sorted(libraries):
        print(f"CoreX preflight loaded {library}", flush=True)


def probe_corex_runtime():
    """Exercise the first native calls without loading PyTorch or FlagGems."""
    print("CoreX preflight: loading libcudart.so.10.2", flush=True)
    runtime = ctypes.CDLL("libcudart.so.10.2")
    report_corex_libraries()
    runtime.cudaFree.argtypes = (ctypes.c_void_p,)
    runtime.cudaFree.restype = ctypes.c_int
    runtime.cudaGetDeviceCount.argtypes = (ctypes.POINTER(ctypes.c_int),)
    runtime.cudaGetDeviceCount.restype = ctypes.c_int
    # Preserve the same initialization order as the native runtime. On this
    # SDK, implicit primary-context creation can block the entire device.
    print("CoreX preflight: calling cudaFree(nullptr)", flush=True)
    status = runtime.cudaFree(None)
    print(f"CoreX preflight: cudaFree(nullptr) returned {status}", flush=True)
    count = ctypes.c_int()
    print("CoreX preflight: calling cudaGetDeviceCount", flush=True)
    status = runtime.cudaGetDeviceCount(ctypes.byref(count))
    print(f"CoreX preflight: cudaGetDeviceCount returned {status}, count={count.value}")
    report_corex_libraries()
    return 0 if status == 0 and count.value > 0 else 1


def report_corex_process(pid):
    process = Path(f"/proc/{pid}")
    for field in ("status", "wchan"):
        try:
            lines = (process / field).read_text().splitlines()
        except OSError:
            continue
        if field == "status":
            lines = [line for line in lines if line.startswith("State:")]
        for line in lines:
            print(f"CoreX preflight {field}: {line}")


def verify_corex():
    """Fail the hardware job promptly if the vendor runtime cannot initialize."""
    mask = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
    print(f"CoreX preflight: kernel {os.uname().release}, CUDA_VISIBLE_DEVICES={mask}")
    command = [
        sys.executable,
        "-I",
        "-u",
        str(Path(__file__).resolve()),
        "--corex-probe-child",
    ]
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            status = process.wait(timeout=_COREX_PROBE_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            status = 124
            report_corex_process(process.pid)
            process.kill()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                print("CoreX preflight: process did not exit after SIGKILL")
        log.seek(max(0, os.fstat(log.fileno()).st_size - 16384))
        sys.stdout.write(log.read(16384).decode(errors="replace"))
    if status == 124:
        print(f"::error::CoreX preflight exceeded {_COREX_PROBE_TIMEOUT_SECONDS}s")
    return status


def read_pins():
    path = Path(
        os.environ.get(
            "TORCH_FL_VERSION_PINS",
            Path(__file__).resolve().parents[1] / "version-pins.env",
        )
    )
    return dict(
        line.strip().split("=", 1)
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#") and "=" in line
    )


def verify():
    import torch
    import triton

    pins = read_pins()
    assert pins["CPU_TORCH_VERSION_DEFAULT"] == "2.10.0", (
        "Changing CPU torch requires a rebuilt and validated CoreX CI image"
    )
    assert sys.version_info[:2] == (3, 12), sys.version
    assert torch.__version__ == "2.10.0+cpu", torch.__version__
    assert importlib.metadata.version("torch") == "2.10.0+cpu"
    assert torch.version.cuda is None, torch.version.cuda
    assert torch._C._GLIBCXX_USE_CXX11_ABI, "The untouched CPU core must be active"
    assert (
        Path(torch.__file__).resolve().is_relative_to("/opt/torch-fl-iluvatar-venv")
    ), torch.__file__
    assert not any(
        path.startswith("/usr/local/lib/python3.12/site-packages") for path in sys.path
    ), sys.path
    assert importlib.util.find_spec("vllm") is None, "Base Python packages leaked"
    config = Path(sys.prefix, "pyvenv.cfg").read_text().lower()
    assert "include-system-site-packages = false" in config, config
    assert importlib.metadata.version("flagtree") == os.environ.get(
        "FLAGTREE_VERSION", pins["FLAGTREE_VERSION_iluvatar"]
    )
    assert importlib.metadata.version("flag_gems") == os.environ.get(
        "FLAGGEMS_VERSION", pins["FLAGGEMS_VERSION_DEFAULT"]
    )
    assert (
        Path(triton.__file__).resolve().is_relative_to("/opt/torch-fl-iluvatar-venv")
    ), triton.__file__
    assert "iluvatar" in triton.backends.backends, sorted(triton.backends.backends)
    assert importlib.metadata.version("cmake") == "3.31.10"
    assert Path(shutil.which("cmake")).is_relative_to("/opt/torch-fl-iluvatar-venv")

    sdk = Path(os.environ["COREX_PATH"])
    for header in ("cuda_runtime.h", "cudnn.h", "cublas_v2.h"):
        assert (sdk / "include" / header).is_file(), header
    for library in ("libcudart.so*", "libcudnn.so*", "libcublas.so*"):
        assert any(
            path.is_file()
            for directory in ("lib", "lib64")
            for path in (sdk / directory).glob(library)
        ), library

    subprocess.run(
        ["c++", "-fsyntax-only", "-x", "c++", "-I", str(sdk / "include"), "-"],
        input=(
            "#include <cublas_v2.h>\n#include <cudnn.h>\n"
            "int main() { ixblasStatus_t s = IXBLAS_STATUS_SUCCESS; "
            "ixblasDataType_t d = IX_R_16BF; return int(s) + int(d); }\n"
        ),
        text=True,
        check=True,
    )

    report = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_distribution": importlib.metadata.version("torch"),
        "torch_path": torch.__file__,
        "cxx11_abi": torch._C._GLIBCXX_USE_CXX11_ABI,
        "flagtree": importlib.metadata.version("flagtree"),
        "triton": triton.__version__,
        "triton_path": triton.__file__,
        "flag_gems": importlib.metadata.version("flag_gems"),
        "cmake": shutil.which("cmake"),
        "device_checked": False,
    }
    print(json.dumps(report, indent=2))


def assert_cpu_core(torch_root, package, mappings):
    """Reject a vendor facade even if Python still reports torch+cpu."""
    assert not (package / "lib_iluvatar").exists(), package
    paths = {
        Path(fields[5]).resolve()
        for line in mappings.splitlines()
        if len(fields := line.split(None, 5)) == 6 and fields[5].startswith("/")
    }
    core = torch_root / "lib"
    for name in ("libc10.so", "libtorch_cpu.so", "libtorch_python.so"):
        expected = (core / name).resolve()
        assert expected in paths, f"{name} did not load from official CPU torch: {core}"
        assert all(path == expected for path in paths if path.name == name), (
            f"A second {name} was loaded outside official CPU torch"
        )
    assert not any(
        path.name.startswith(("libtorch_cuda", "libc10_cuda")) for path in paths
    ), "Vendor CUDA libtorch was loaded"


def verify_runtime():
    # Import CPU torch first to prove the runtime needs no core replacement.
    import torch
    import torch_fl
    import triton
    import triton.language as tl

    assert importlib.metadata.version("torch") == "2.10.0+cpu"
    assert torch.__version__ == "2.10.0+cpu", torch.__version__
    assert torch._C._GLIBCXX_USE_CXX11_ABI
    assert torch.version.cuda is None, torch.version.cuda
    assert torch_fl.flagos.is_available()
    assert torch.cuda.is_available()
    package = Path(torch_fl.__file__).resolve().parent
    torch_root = Path(torch.__file__).resolve().parent
    assert package.is_relative_to("/opt/torch-fl-iluvatar-venv"), package
    assert torch_root.is_relative_to("/opt/torch-fl-iluvatar-venv"), torch_root
    assert_cpu_core(torch_root, package, Path("/proc/self/maps").read_text())
    for library in ("libtorch_fl.so", "libtorch_bindings.so"):
        dynamic = subprocess.check_output(
            ["readelf", "-d", str(package / "lib" / library)], text=True
        )
        assert "libtorch_cuda" not in dynamic and "libc10_cuda" not in dynamic, dynamic
    capability = torch.cuda.get_device_capability()
    assert capability == (7, 1), capability
    target = triton.runtime.driver.active.get_current_target()
    assert (target.backend, target.arch, target.warp_size) == ("corex", 71, 64), target

    @triton.jit
    def add_kernel(x, y, output, size: tl.constexpr, block: tl.constexpr):
        offsets = tl.program_id(0) * block + tl.arange(0, block)
        mask = offsets < size
        tl.store(
            output + offsets,
            tl.load(x + offsets, mask=mask, other=0)
            + tl.load(y + offsets, mask=mask, other=0),
            mask=mask,
        )

    x_cpu = torch.arange(1025, dtype=torch.float32)
    x = x_cpu.to("flagos")
    output = torch.empty_like(x)
    add_kernel[(triton.cdiv(x.numel(), 256),)](x, x, output, x.numel(), 256)
    torch.cuda.synchronize()
    torch.testing.assert_close(output.cpu(), x_cpu + x_cpu)
    value = torch.tensor([1.0, 2.0, 3.0], device="flagos")
    torch.testing.assert_close((value + value).cpu(), torch.tensor([2.0, 4.0, 6.0]))
    print(
        json.dumps(
            {
                "torch_fl": str(package),
                "torch": torch.__version__,
                "devices": torch_fl.flagos.device_count(),
                "triton_add": "passed",
                "flagos_add": "passed",
                "cpu_core": str(torch_root / "lib"),
                "triton_target": str(target),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", action="store_true")
    parser.add_argument("--runtime", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--corex-probe", action="store_true")
    parser.add_argument(
        "--corex-probe-child", action="store_true", help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.corex_probe_child:
        sys.exit(probe_corex_runtime())
    if args.corex_probe:
        sys.exit(verify_corex())
    if args.runtime:
        verify_runtime()
    else:
        verify()
        if args.device:
            subprocess.run([sys.executable, __file__, "--runtime"], check=True)
