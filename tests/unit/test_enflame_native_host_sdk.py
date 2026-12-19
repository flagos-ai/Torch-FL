# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Build the Enflame host utility and launch attribute with either SDK spelling."""

from pathlib import Path
import shutil
import subprocess

import pytest

from native_host_test_utils import import_native_host


@pytest.mark.parametrize("version", [None, 3999, 4000, 4010])
def test_prebuilt_enflame_hosts_follow_build_sdk(tmp_path, monkeypatch, version):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("requires a C++ compiler")
    modern = version is not None and version >= 4000
    sdk = tmp_path / "sdk"
    include = sdk / "include"
    include.mkdir(parents=True)
    monkeypatch.setenv("TOPS_HOME", str(sdk))
    # The JIT path's SDK is independent and must not drive a wheel build.
    monkeypatch.setenv("CAPS_PATH", str(tmp_path / "other"))
    version_define = "" if version is None else f"#define TOPSRT_VERSION {version}"
    field = "threadDim" if modern else "ThreadDim"
    prop = "topsDeviceProp" if modern else "topsDeviceProp_t"
    success = "topsSuccess" if modern else "TOPS_SUCCESS"
    invalid = "topsErrorInvalidValue" if modern else "TOPS_ERROR_INVALID_VALUE"
    (include / "tops_runtime_api.h").write_text(f"""
#pragma once
{version_define}
struct {prop} {{ unsigned count; }};
enum Status {{ {success}, {invalid} }};
struct topsLaunchAttribute {{
    struct {{ struct {{ unsigned x,y,z; }} {field}; }} val;
}};
""")
    driver = tmp_path / "driver"
    original = driver / "utils/gcu.cpp"
    original.parent.mkdir(parents=True)
    source = """
#include <tops_runtime_api.h>
#include "local.h"
int probe() {
  topsDeviceProp_t device{COUNT};
  topsLaunchAttribute attr{};
  attr.val.ThreadDim = {device.count, 1, 1};
  int TOPS_SUCCESS_extra = TOPS_SUCCESS;
  return attr.val.ThreadDim.x == 1 ? TOPS_SUCCESS_extra : TOPS_ERROR_INVALID_VALUE;
}
"""
    original.write_text(source)
    (original.parent / "local.h").write_text("#define COUNT 1\n")
    backend = import_native_host("backend")
    adapter = backend.get_backend("enflame")
    _, utility = adapter.extension_options(driver, tmp_path / "build")
    assert original.read_text() == source
    if modern:
        assert Path(utility["sources"][0]).is_relative_to(tmp_path / "build")
    else:
        assert utility["sources"] == [str(original)]
    native = Path(__file__).resolve().parents[2] / "csrc/native_host"
    staged = tmp_path / "staged"
    backend.stage_native_sources(adapter, native, staged)
    check = tmp_path / "check.cc"
    check.write_text(f"""
#include <tops_runtime_api.h>
#include "backends/enflame/tops_launch.h"
int probe();
int main() {{
  topsLaunchAttribute attr{{}};
  flagos::native_host::backend::SetThreadDimension(attr, 8);
  const auto& dim = attr.val.{field};
  return probe() || dim.x != 8 || dim.y != 1 || dim.z != 1;
}}
""")
    executable = tmp_path / "check"
    subprocess.run(
        [
            compiler,
            *utility["extra_compile_args"],
            *(f"-I{path}" for path in utility["include_dirs"]),
            f"-I{staged}",
            *utility["sources"],
            str(check),
            "-o",
            str(executable),
        ],
        check=True,
        timeout=60,
    )
    subprocess.run([str(executable)], check=True, timeout=10)
