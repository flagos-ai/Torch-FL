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

"""Keep Ascend runtime initialization and package selection isolated in CI."""

import os
from pathlib import Path
import shlex
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]
HOOK = (ROOT / ".github/scripts/hooks/set_env_ascend.sh").read_text()
COMMON = ROOT / ".github/scripts/lib/set_env_common.sh"


@pytest.mark.parametrize("native_default", ["0", "1"])
def test_native_host_tool_versions_precede_general_requirements(native_default):
    start = HOOK.index('if [[ "${FLAGCICD_NATIVE_HOST_DEFAULT:-0}" == 1 ]]; then')
    end = HOOK.index("\n# Validate the complete environment", start)
    result = subprocess.run(
        [
            "bash",
            "-euc",
            "source .github/version-pins.env\n"
            'ensure_runtime_requirement() { printf "%s\\n" "$1"; }\n'
            'ensure_runtime_requirements() { printf "%s\\n" "$1"; }\n'
            + HOOK[start:end],
        ],
        cwd=ROOT,
        env={
            **os.environ,
            "BASH_ENV": "/dev/null",
            "REPO_ROOT": str(ROOT),
            "PIP_INDEX_URL": "https://pypi.example.test/simple",
            "FLAGCICD_NATIVE_HOST_DEFAULT": native_default,
        },
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert result.stdout.splitlines() == [
        *(["packaging==26.4", "setuptools==84.2.1"] if native_default == "1" else []),
        str(ROOT / ".github/requirements-ascend.txt"),
    ]


def test_invalid_flagtree_removes_the_metadata_owner_before_installing(tmp_path):
    log = tmp_path / "calls"
    python = tmp_path / "python"
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$CALL_LOG"\n')
    python.chmod(0o755)
    start = HOOK.index("  # Remove a conflicting Triton")
    end = HOOK.index("\nfi", start)
    result = subprocess.run(
        [
            "bash",
            "-c",
            'set -euo pipefail\ninstall_flagtree() { echo install >> "$CALL_LOG"; }\n'
            + HOOK[start:end],
        ],
        env={**os.environ, "VENV_PYTHON": str(python), "CALL_LOG": str(log)},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert log.read_text().splitlines() == [
        "-m pip uninstall -y flagtree triton triton_kernels",
        "install",
    ]


def test_ci_python_survives_a_new_workflow_shell(tmp_path):
    """Replay an image's PATH/PYTHONPATH reset, then the real hook's env export."""
    image_bin = tmp_path / "image/bin"
    ci_bin = tmp_path / "ci/bin"
    for directory, name in ((image_bin, "image"), (ci_bin, "ci")):
        directory.mkdir(parents=True)
        python = directory / "python"
        python.write_text(f"#!/bin/sh\nprintf '%s\\n' '{name}'\n")
        python.chmod(0o755)

    marker = tmp_path / "image-starts"
    startup = tmp_path / "bash_env.sh"
    startup.write_text(
        f"printf 'start\\n' >> {shlex.quote(str(marker))}\n"
        f"export PATH={shlex.quote(str(image_bin))}:/usr/bin:/bin\n"
        "export PYTHONPATH=/opt/flagtree:/image/sdk\n"
        "export ASCEND_HOME_PATH=/image/sdk\n"
        "export ASCEND_OPP_PATH=/image/sdk/opp\n"
        "export ASCEND_TOOLKIT_HOME=/image/sdk\n"
        "export TOOLCHAIN_HOME=/image/sdk/toolkit\n"
        "export ATB_HOME_PATH=/image/atb\n"
        "export CMAKE_PREFIX_PATH=/image/sdk/lib/cmake\n"
    )
    env_file = tmp_path / "github-env"
    path_file = tmp_path / "github-path"
    persist = HOOK.split('if [[ -n "${GITHUB_PATH:-}" ]]', 1)[1]
    persist = (
        'if [[ -n "${GITHUB_PATH:-}" ]]' + persist.split('\ncd "$REPO_ROOT"', 1)[0]
    )
    names = persist.split("export_ci_env ", 1)[1].splitlines()[0].split()
    env = {name: "" for name in names}
    env.update(
        PATH="/usr/bin:/bin",
        BASH_ENV=str(startup),
        GITHUB_ENV=str(env_file),
        GITHUB_PATH=str(path_file),
        VENV_ROOT=str(ci_bin.parent),
        VIRTUAL_ENV=str(ci_bin.parent),
        ASCEND_HOME="/image/sdk",
        LD_LIBRARY_PATH="/image/sdk/lib:/host/driver/lib",
    )
    isolation = HOOK.split("# --- Python isolation", 1)[1]
    isolation = (
        "# --- Python isolation" + isolation.split("# --- CANN toolkit root", 1)[0]
    )
    prepared = subprocess.run(
        [
            "/bin/bash",
            "--noprofile",
            "--norc",
            "-c",
            "set -euo pipefail\n"
            + isolation
            + '\nexport PATH="$VENV_ROOT/bin:$PATH"\n'
            + f"source {shlex.quote(str(COMMON))}\n"
            + persist,
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert not prepared.stderr
    assert marker.read_text().splitlines() == ["start"]
    next_env = {
        **env,
        **dict(line.split("=", 1) for line in env_file.read_text().splitlines()),
    }
    next_env["PATH"] = path_file.read_text().strip() + os.pathsep + next_env["PATH"]
    result = subprocess.run(
        [
            "/bin/bash",
            "--noprofile",
            "--norc",
            "-c",
            'set -euo pipefail; python; test -z "$PYTHONPATH"; '
            'test "$PYTHONNOUSERSITE" = 1; test "$ASCEND_HOME" = /image/sdk; '
            'test "$ASCEND_HOME_PATH" = /image/sdk; '
            'test "$ASCEND_OPP_PATH" = /image/sdk/opp; '
            'test "$ASCEND_TOOLKIT_HOME" = /image/sdk; '
            'test "$TOOLCHAIN_HOME" = /image/sdk/toolkit; '
            'test "$ATB_HOME_PATH" = /image/atb; '
            'test "$CMAKE_PREFIX_PATH" = /image/sdk/lib/cmake; '
            'test "$LD_LIBRARY_PATH" = /image/sdk/lib:/host/driver/lib',
        ],
        env=next_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "ci"
    assert marker.read_text().splitlines() == ["start"]


@pytest.mark.parametrize("broken_dependencies", [False, True])
def test_ascend_final_dependency_check_precedes_report_and_build(
    tmp_path, broken_dependencies
):
    script = HOOK.split(
        "# Validate the complete environment after copying and filling dependencies.\n",
        1,
    )[1]
    script = script.split("# --- Verify the isolation held", 1)[0]
    calls = tmp_path / "calls"
    python = tmp_path / "python"
    python.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$*" >> "$CALL_LOG"\n'
        'if [ "$*" = "-m pip check" ]; then exit "$CHECK_STATUS"; fi\n'
    )
    python.chmod(0o755)
    result = subprocess.run(
        ["bash", "-c", "set -euo pipefail\n" + script + '\necho build >> "$CALL_LOG"'],
        env={
            "PATH": "/usr/bin:/bin",
            "VENV_PYTHON": str(python),
            "REPO_ROOT": str(ROOT),
            "CALL_LOG": str(calls),
            "CHECK_STATUS": "47" if broken_dependencies else "0",
        },
        capture_output=True,
        text=True,
    )
    rows = calls.read_text().splitlines()
    assert rows[0] == "-m pip check"
    assert (result.returncode != 0) == broken_dependencies
    assert any("--report-environment" in row for row in rows) == (
        not broken_dependencies
    )
    assert ("build" in rows) == (not broken_dependencies)


@pytest.mark.parametrize(
    "delivered,install_status", [(False, 0), (True, 0), (True, 43)]
)
def test_delivered_ascend_cohort_takes_precedence_over_runtime_seed(
    tmp_path, delivered, install_status
):
    script = HOOK[HOOK.index("\nVENV_ROOT=") + 1 :]
    script = script.split("# Matching runtime tools", 1)[0]
    python = tmp_path / "python"
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$PYTHON_LOG"\n')
    python.chmod(0o755)
    calls = tmp_path / "calls"
    python_calls = tmp_path / "python-calls"
    result = subprocess.run(
        [
            "bash",
            "-c",
            "set -euo pipefail\n"
            'create_runtime_venv() { VENV_PYTHON="$VENDOR_PYTHON"; }\n'
            'install_cpu_torch() { echo torch >> "$CALL_LOG"; return "$INSTALL_STATUS"; }\n'
            'install_flagtree() { echo flagtree >> "$CALL_LOG"; }\n'
            'runtime_flagtree_is_usable() { test "$1" = ascend; }\n'
            'install_flag_gems() { echo flag-gems >> "$CALL_LOG"; }\n' + script,
        ],
        env={
            "PATH": "/usr/bin:/bin",
            "VENDOR_PYTHON": str(python),
            "VENV_ROOT": str(tmp_path / "venv"),
            "TORCH_FL_VENV_ROOT": str(tmp_path / "venv"),
            "REPO_ROOT": str(ROOT),
            "CPU_TORCH_VERSION": "2.10.0",
            "FLAGTREE_VERSION_ascend": "0.7.0+ascend3.5",
            "FLAGGEMS_VERSION_DEFAULT": "5.4.0",
            "FLAGOS_WHEEL_ROOT_DEFAULT": "https://example.invalid",
            "TORCH_FL_CPU_TORCH_WHEELHOUSE": str(tmp_path) if delivered else "",
            "CALL_LOG": str(calls),
            "PYTHON_LOG": str(python_calls),
            "INSTALL_STATUS": str(install_status),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == install_status, result.stderr
    expected = ["torch", "flagtree", "flag-gems"] if delivered else ["flag-gems"]
    if install_status:
        expected = ["torch"]
    assert calls.read_text().splitlines() == expected
    argv = shlex.split(python_calls.read_text().splitlines()[0])
    skipped = [
        argv[index + 1] for index, value in enumerate(argv) if value == "--skip-package"
    ]
    assert skipped == (["torch", "flagtree", "flag-gems"] if delivered else [])
