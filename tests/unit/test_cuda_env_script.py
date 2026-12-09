# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise CUDA's shared test-venv phases without GPU Torch or a network."""

import os
from pathlib import Path
import shlex
import subprocess

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
HOOK = ROOT / ".github/scripts/hooks/set_env_nvidia.sh"
SCRIPT = HOOK.read_text()


@pytest.mark.parametrize("provisioning", ["missing", "seeded", "image"])
@pytest.mark.parametrize("stage", ["build", "integration"])
def test_shared_provisioning_reuses_packages_and_preserves_cache_policy(
    tmp_path, provisioning, stage
):
    source = tmp_path / "image-python"
    source.write_text(
        "#!/bin/bash\n"
        'if [[ "$1" == *seed_runtime.py ]]; then\n'
        '  printf "seed %s\\n" "$*" >> "$CALL_LOG"; exit 0\n'
        "fi\n"
        'if [[ "$1" == -m ]]; then\n'
        '  printf "%s\\n" "$*" >> "$CALL_LOG"; exit 0\n'
        "fi\n"
        'if [[ "$1" == -c ]]; then echo 3.12.3; exit 0; fi\n'
        "cat >/dev/null\n"
        'printf "%s/torch\\n" "$VENV_ROOT"\n'
    )
    source.chmod(0o755)
    image_venv = tmp_path / "image-venv"
    if provisioning == "image":
        (image_venv / "bin").mkdir(parents=True)
        (image_venv / "bin/python").symlink_to(source)
    start = SCRIPT.index("# Sets TEST_PYTHON")
    end = SCRIPT.index("export FLAGOS_ACCELERATOR=cuda", start)
    phases = SCRIPT[start:end].replace(
        "IMAGE_VENV_ROOT=/opt/torch-fl-ci-venv",
        f"IMAGE_VENV_ROOT={shlex.quote(str(image_venv))}",
    )
    log = tmp_path / "calls"
    done = subprocess.run(
        [
            "bash",
            "-c",
            "set -euo pipefail\n"
            'source "$REPO_ROOT/.github/scripts/lib/set_env_common.sh"\n'
            'select_test_python() { echo "$SOURCE_PYTHON"; }\n'
            "getconf() { echo 9.9; }\n"
            'python_matches_version() { test "$1" = "$IMAGE_VENV_ROOT/bin/python"; }\n'
            'python_has_headers() { test -x "$1"; }\n'
            'runtime_venv_is_isolated() { echo "isolation $*" >> "$CALL_LOG"; }\n'
            "create_runtime_venv() {\n"
            '  echo "create $1" >> "$CALL_LOG"\n'
            '  mkdir -p "$VENV_ROOT/bin"\n'
            '  cp "$SOURCE_PYTHON" "$VENV_ROOT/bin/python"\n'
            '  VENV_PYTHON="$VENV_ROOT/bin/python"\n'
            "}\n"
            'ensure_runtime_requirements() { echo "requirements $*" >> "$CALL_LOG"; }\n'
            'ensure_runtime_requirement() { echo "requirement $*" >> "$CALL_LOG"; }\n'
            'validate_runtime_build_tools() { echo build-tools >> "$CALL_LOG"; }\n'
            'runtime_cpu_torch_is_usable() { test "$PREPARED" = 1 || test -f "$VENV_ROOT/cpu-installed"; }\n'
            'runtime_flagtree_is_usable() { test "$PREPARED" = 1; }\n'
            'install_cpu_torch() { echo "cpu-torch $CPU_TORCH_VERSION" >> "$CALL_LOG"; touch "$VENV_ROOT/cpu-installed"; }\n'
            'install_flagtree() { echo flagtree >> "$CALL_LOG"; }\n'
            'install_flag_gems() { echo flaggems >> "$CALL_LOG"; }\n'
            'flag_gems_installed() { echo check-flaggems >> "$CALL_LOG"; }\n'
            + phases
            + '\nprintf "CACHE=%s VENV=%s\\n" "$PIP_RETRY_NO_CACHE" "$VENV_ROOT"',
        ],
        env={
            **os.environ,
            "REPO_ROOT": str(ROOT),
            "RUNNER_TEMP": str(tmp_path),
            "CALL_LOG": str(log),
            "SOURCE_PYTHON": str(source),
            "VENDOR_PYTHON": "",
            "VENDOR_SOURCE": "none",
            "VENDOR_TORCH_ROOT": "",
            "CI_STAGE": stage,
            "CPU_TORCH_VERSION": "2.10.0",
            "FLAGTREE_PYTHON_VERSION": "3.12",
            "FLAGTREE_VERSION": "0.7.0",
            "FLAGGEMS_VERSION": "5.4.0",
            "QWEN3_TRANSFORMERS_VERSION_DEFAULT": "5.19.0",
            "FLAGTREE_MIN_GLIBC": "2.0",
            "PIP_INDEX_URL_ARG": "https://pypi.org/simple",
            "PIP_RETRY_NO_CACHE": "1",
            "PREPARED": "0" if provisioning == "missing" else "1",
            "TORCH_FL_VENV_ROOT": "",
            "VIRTUAL_ENV": str(image_venv) if provisioning == "image" else "",
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    calls = log.read_text().splitlines()
    assert "build-tools" in calls
    assert "-m pip check" in calls
    assert ("requirement transformers==5.19.0 https://pypi.org/simple" in calls) == (
        stage == "integration"
    )
    if provisioning == "image":
        assert "isolation flagcx" in calls
        assert "check-flaggems" in calls
        assert any(row.endswith("--check-installed wheel==0.46.2") for row in calls)
        assert not any(
            row.startswith(("create ", "requirements ", "cpu-torch "))
            or "--target-python" in row
            or "-m pip uninstall" in row
            for row in calls
        )
        assert "flagtree" not in calls
        assert "flaggems" not in calls
        assert f"CACHE=1 VENV={image_venv}" in done.stdout
        return

    prepared = provisioning == "seeded"
    assert f"create {source}" in calls
    assert any("--requirements-file" in row for row in calls if row.startswith("seed "))
    assert any("requirements-nvidia.txt" in row for row in calls)
    assert "flaggems" in calls
    assert ("cpu-torch 2.10.0+cpu" in calls) is not prepared
    if not prepared:
        assert calls.index("-m pip uninstall -y torch") < calls.index(
            "cpu-torch 2.10.0+cpu"
        )
    else:
        assert "-m pip uninstall -y torch" not in calls
    assert ("flagtree" in calls) is not prepared
    uninstall = "-m pip uninstall -y flagtree triton triton_kernels"
    assert (uninstall in calls) is not prepared
    assert f"CACHE=1 VENV={tmp_path}/torch-fl-cuda-{stage}" in done.stdout


@pytest.mark.parametrize(
    "stage,native_default,header_state,expect_install,expected_status",
    [
        ("build", "0", "missing", False, 0),
        ("build", "1", "installed", True, 0),
        ("integration", "1", "present", False, 0),
        ("integration", "1", "installed", True, 0),
        ("integration", "1", "missing", True, 1),
        ("integration", "0", "installed", True, 0),
    ],
)
def test_cuda_native_host_provisions_matching_cusolver_headers(
    tmp_path, stage, native_default, header_state, expect_install, expected_status
):
    toolkit = tmp_path / "cuda-13.3"
    (toolkit / "include").mkdir(parents=True)
    cuda_home = tmp_path / "cuda"
    cuda_home.symlink_to(toolkit, target_is_directory=True)
    header = toolkit / "include/cusolverDn.h"
    if header_state == "present":
        header.touch()

    start = SCRIPT.index("ensure_cuda_cusolver_headers()")
    end = SCRIPT.index("\nIMAGE_VENV_ROOT=", start)
    setup_start = SCRIPT.index("export CUDA_HOME=")
    setup_end = SCRIPT.index("\nexport FLAGGEMS_DIR=", setup_start)
    calls = tmp_path / "calls"
    done = subprocess.run(
        [
            "bash",
            "-euc",
            r"""
dpkg-query() {
  [[ "$*" == '-W -f=${Version} libcusolver-13-3' ]]
  echo '12.2.2.18-1'
}

apt-get() {
  printf '%s\n' "$*" >> "$CALL_LOG"
  if [[ "${*: -1}" == libcusolver-dev-13-3=12.2.2.18-1 && "$HEADER_STATE" == installed ]]; then
    touch "$CUDA_HOME/include/cusolverDn.h"
  fi
}
"""
            + SCRIPT[start:end]
            + SCRIPT[setup_start:setup_end],
        ],
        env={
            **os.environ,
            "CALL_LOG": str(calls),
            "CUDA_HOME": str(cuda_home),
            "CI_STAGE": stage,
            "FLAGCICD_NATIVE_HOST_DEFAULT": native_default,
            "HEADER_STATE": header_state,
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert done.returncode == expected_status, done.stdout + done.stderr
    if expect_install:
        update, install = calls.read_text().splitlines()
        assert update.endswith(" update")
        assert install.endswith(
            " install -y --no-install-recommends libcusolver-dev-13-3=12.2.2.18-1"
        )
    else:
        assert not calls.exists()
    if expected_status:
        assert "did not provide" in done.stderr


def test_cuda_uses_the_digest_pinned_ci_image_and_enables_isolation_check():
    config = yaml.safe_load((ROOT / ".github/configs/nvidia.yml").read_text())
    assert (
        config["ci_image"]
        == "harbor.baai.ac.cn/flagos-dev/torch-fl:nvidia-ci-image-2.3.0"
        "@sha256:2abb3119ad2ba7513923484428ec402f927cab85cfb969d5415266c3880129a4"
    )
    assert config["environment_check"]["venv_isolation"] is True


def test_cuda_exports_isolation_and_does_not_reset_the_selected_cache():
    assert "export PIP_RETRY_NO_CACHE=0" not in SCRIPT
    assert "export BASH_ENV=/dev/null" in SCRIPT
    assert "export TORCH_DEVICE_BACKEND_AUTOLOAD=0" in SCRIPT
    assert "export_ci_env BASH_ENV PATH VIRTUAL_ENV" in SCRIPT
    # Startup scripts and user-site packages must be disabled before probing
    # the image's accelerator interpreter, not just after creating the venv.
    assert SCRIPT.index("export BASH_ENV=/dev/null") < SCRIPT.index(
        'VENDOR_PYTHON="$(find_image_vendor_python)"'
    )
