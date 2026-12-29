# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Cover the MetaX SDK linkage and installed runtime checks."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("vendor_kernels", [False, True])
def test_metax_runtime_symbols_do_not_depend_on_vendor_kernels(
    tmp_path, vendor_kernels
):
    cmake = shutil.which("cmake")
    if cmake is None or shutil.which("cc") is None:
        pytest.skip("link conformance requires CMake and a host C compiler")
    sdk = tmp_path / "maca"
    (sdk / "tools/cu-bridge/include").mkdir(parents=True)
    (sdk / "lib").mkdir()
    source = (ROOT / "CMakeLists.txt").read_text()
    arm = source.split("elseif(_flagos_is_metax)", 1)[1].split("\nelseif(", 1)[0]
    (tmp_path / "runtime.c").write_text("int __wcuda_version_internal__ = 3813;\n")
    (tmp_path / "consumer.c").write_text(
        "extern int __wcuda_version_internal__;\n"
        "int main(void) { return __wcuda_version_internal__ == 3813 ? 0 : 1; }\n"
    )
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.19)\nproject(runtime_link C)\n"
        f'set(MACA_PATH "{sdk}")\n'
        f"set(FLAGOS_BUILD_VENDOR {'ON' if vendor_kernels else 'OFF'})\n"
        "set(FLAGOS_BUILD_BOXING OFF)\n"
        "add_library(fixture_runtime SHARED runtime.c)\n"
        f'set_target_properties(fixture_runtime PROPERTIES OUTPUT_NAME runtime_cu LIBRARY_OUTPUT_DIRECTORY "{sdk / "lib"}")\n'
        + arm
        + "\nadd_executable(consumer consumer.c)\n"
        "add_dependencies(consumer fixture_runtime)\n"
        "target_link_libraries(consumer PRIVATE ${CUDA_RUNTIME_LIB})\n"
    )
    for args in (
        [cmake, "-S", str(tmp_path), "-B", str(tmp_path / "build")],
        [cmake, "--build", str(tmp_path / "build")],
    ):
        result = subprocess.run(args, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
    # The CI image also ships libruntime_cu.so. Load the fixture first.
    subprocess.run(
        [str(tmp_path / "build/consumer")],
        env={**os.environ, "LD_LIBRARY_PATH": str(sdk / "lib")},
        check=True,
        timeout=10,
    )


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("passing", ""),
        ("ordinary", "Expected the installed MetaX Native Host wheel"),
        ("checkout", "Expected the installed MetaX Native Host wheel"),
        ("missing", "Missing MetaX FlagGems entry points"),
        ("mutated", "MetaX import changed the installed Torch library files"),
    ],
)
def test_installed_metax_runtime_guard(tmp_path, case, error):
    source = tmp_path / "source"
    script = source / ".github/scripts/check_metax_runtime.py"
    script.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / ".github/scripts/check_metax_runtime.py", script)
    generated = source / "csrc/aten/generated/flaggems_python_kernels.cc"
    generated.parent.mkdir(parents=True)
    generated.write_text('"flag_gems.simple" "flag_gems.ops.dotted"')
    install = (
        source if case == "checkout" else tmp_path / "torch-fl-native-host-install"
    )
    library = install / "torch/lib/libtorch_cpu.so"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"cpu torch")
    files = {
        "torch/__init__.py": "",
        "torch_fl/__init__.py": (
            "from pathlib import Path\n"
            f"Path({str(library)!r}).write_bytes(b'changed')\n"
            if case == "mutated"
            else ""
        ),
        "torch_fl/_build_config.py": (
            f"NATIVE_HOSTS = {case != 'ordinary'}\nKERNELS = ('flaggems',)\n"
        ),
        "flag_gems/__init__.py": (
            "import sys\nassert 'torch_fl' in sys.modules\n__version__ = '5.4.0'\nsimple = object()\n"
        ),
        "flag_gems/ops.py": "dotted = object()\n" if case != "missing" else "",
        "triton.py": "__version__ = '3.6.0'\n",
    }
    for name, contents in files.items():
        path = install / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    result = subprocess.run(
        [sys.executable, str(script), "--installed"],
        cwd=source,
        env={**os.environ, "PYTHONPATH": str(install), "RUNNER_TEMP": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=15,
    )
    if error:
        assert result.returncode == 1
        assert error in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert "all 2 generated entry points" in result.stdout


@pytest.mark.parametrize("exports_query", [False, True])
def test_metax_capture_info_uses_vendor_query(tmp_path, exports_query):
    compiler = shutil.which("cc")
    if sys.platform != "linux" or compiler is None:
        pytest.skip("the MetaX shim uses the Linux shared library ABI")

    fixture = tmp_path / "runtime.c"
    fixture.write_text(
        """
        #include <stddef.h>
        int mcStreamGetCaptureInfo(
            void *stream, int *status, unsigned long long *id, void **graph,
            const void ***dependencies, size_t *count) {
            static const void *nodes[] = {(void *)0x42};
            if (stream != (void *)0x11) return 400;
            if (status) *status = 1;
            if (id) *id = 22;
            if (graph) *graph = (void *)0x33;
            if (dependencies) *dependencies = nodes;
            if (count) *count = 1;
            return 0;
        }
        """
        if exports_query
        else "int other_runtime_symbol;\n"
    )
    shim = ROOT / "csrc/runtime/accelerator/metax"
    library = tmp_path / "libcudart_shim.so"
    for args in (
        [str(fixture), "-o", str(tmp_path / "libsymbol_cu.so")],
        [
            str(shim / "cudart_shim.c"),
            f"-Wl,--version-script={shim / 'libcudart.version'}",
            "-ldl",
            "-o",
            str(library),
        ],
    ):
        subprocess.run([compiler, "-shared", "-fPIC", *args], check=True, timeout=30)

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from ctypes import CDLL, POINTER, byref, c_int, c_size_t, c_ulonglong, c_void_p
import sys

query = CDLL(sys.argv[1]).cudaStreamGetCaptureInfo_v2
query.argtypes = (
    c_void_p, POINTER(c_int), POINTER(c_ulonglong), POINTER(c_void_p),
    POINTER(POINTER(c_void_p)), POINTER(c_size_t),
)
if sys.argv[2] == "False":
    assert query(0x11, None, None, None, None, None) == 801
else:
    status, identity, graph = c_int(), c_ulonglong(), c_void_p()
    dependencies, count = POINTER(c_void_p)(), c_size_t()
    assert query(0x11, byref(status), byref(identity), byref(graph),
                 byref(dependencies), byref(count)) == 0
    assert (status.value, identity.value, graph.value) == (1, 22, 0x33)
    assert (count.value, dependencies[0]) == (1, 0x42)
    assert query(0x11, byref(status), None, None, None, None) == 0
    assert query(0x12, byref(status), None, None, None, None) == 400
            """,
            str(library),
            str(exports_query),
        ],
        env={**os.environ, "LD_LIBRARY_PATH": str(tmp_path)},
        check=True,
        timeout=10,
    )
