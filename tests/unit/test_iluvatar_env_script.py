# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise warm-image reuse and job-local compiler/operator replacements."""

import os
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / ".github/scripts/lib/iluvatar_packages.sh"


@pytest.mark.parametrize(
    ("stage", "runner_environment", "probe_status", "expect_probe"),
    [
        ("build", "self-hosted", 124, False),
        ("integration", "github-hosted", 124, False),
        ("integration", "self-hosted", 0, True),
        ("integration", "self-hosted", 124, True),
    ],
)
def test_hook_probes_only_hardware_and_clears_legacy_vendor_core(
    tmp_path, stage, runner_environment, probe_status, expect_probe
):
    image = tmp_path / "image"
    venv = image / "torch-fl-iluvatar-venv"
    (venv / "bin").mkdir(parents=True)
    python = venv / "bin/python"
    python.write_text(
        "#!/bin/bash\n"
        'if [[ "$2" == --corex-probe ]]; then\n'
        '  echo corex-probe\n  exit "$PROBE_STATUS"\n'
        "fi\n"
    )
    python.chmod(0o755)
    (image / "torch-fl-ci").mkdir()
    (image / "torch-fl-ci/verify.py").touch()
    (image / "corex/bin").mkdir(parents=True)
    ixsmi = image / "corex/bin/ixsmi"
    ixsmi.write_text("#!/bin/bash\nexit 0\n")
    ixsmi.chmod(0o755)
    repo = tmp_path / "repo"
    helpers = repo / ".github/scripts/lib"
    helpers.mkdir(parents=True)
    (helpers / "iluvatar_packages.sh").write_text(
        "prepare_iluvatar_packages() { echo provision-packages; }\n"
    )
    hook = tmp_path / "hook.sh"
    hook.write_text(
        (ROOT / ".github/scripts/hooks/set_env_iluvatar.sh")
        .read_text()
        .replace("/opt/torch-fl-", str(image / "torch-fl-"))
        .replace("/usr/local/corex", str(image / "corex"))
    )
    github_env = tmp_path / "github-env"
    script = r"""
set -euo pipefail
source "$1/.github/scripts/lib/set_env_common.sh"
build_flagos_inplace() {
  test -z "$FLAGOS_VENDOR_TORCH_LIB"
  test -z "$FLAGOS_VENDOR_TORCH_VERSION"
  echo CPU-core-build
}
source "$2"
"""
    done = subprocess.run(
        ["bash", "-c", script, "test", str(ROOT), str(hook)],
        env=dict(
            os.environ,
            REPO_ROOT=str(repo),
            CI_STAGE=stage,
            GITHUB_ACTIONS="true",
            RUNNER_ENVIRONMENT=runner_environment,
            PROBE_STATUS=str(probe_status),
            GITHUB_ENV=str(github_env),
            GITHUB_PATH="",
            FLAGOS_VENDOR_TORCH_LIB="/legacy/vendor/torch/lib",
            FLAGOS_VENDOR_TORCH_VERSION="vendor-version",
            FLAGTREE_VERSION_iluvatar="test-tree",
            FLAGTREE_INDEX_URL_DEFAULT="https://example.invalid/tree",
            FLAGGEMS_VERSION_DEFAULT="test-gems",
            FLAGOS_WHEEL_ROOT_DEFAULT="https://example.invalid",
            PIP_CONSTRAINT="checkout-constraints",
            LIBRARY_PATH="",
            LD_LIBRARY_PATH="",
            CPATH="",
        ),
        capture_output=True,
        text=True,
    )
    assert done.returncode == (probe_status if expect_probe else 0), done.stderr
    lines = done.stdout.splitlines()
    assert ("corex-probe" in lines) == expect_probe
    if expect_probe and probe_status:
        assert lines == ["corex-probe"]
        return
    assert lines[-2:] == ["provision-packages", "CPU-core-build"]
    rows = github_env.read_text().splitlines()
    assert "FLAGOS_VENDOR_TORCH_LIB=" in rows
    assert "FLAGOS_VENDOR_TORCH_VERSION=" in rows


def provision(tmp_path, *, tree_matches=True, gems_matches=True, failure=""):
    log = tmp_path / "calls"
    python = tmp_path / "python"
    python.write_text(
        "#!/bin/bash\n"
        'if [[ "$1" == - ]]; then exit "$TREE_STATUS"; fi\n'
        'printf "%s\\n" "$*" >> "$CALL_LOG"\n'
        'if [[ "$*" == *"$FAIL_COMMAND"* && -n "$FAIL_COMMAND" ]]; then exit 47; fi\n'
    )
    python.chmod(0o755)
    env = dict(
        os.environ,
        VENV_PYTHON=str(python),
        CALL_LOG=str(log),
        TREE_STATUS="0" if tree_matches else "1",
        GEMS_STATUS="0" if gems_matches else "1",
        FAIL_COMMAND=failure,
        FLAGTREE_VERSION="new+iluvatar",
        FLAGGEMS_VERSION="new-gems",
        FLAGTREE_INDEX_URL="https://example.invalid/tree",
        FLAGGEMS_INDEX_URL="https://example.invalid/gems",
    )
    script = r"""
set -euo pipefail
source "$1"
prefer_direct_route() { printf 'route %s\n' "$1" >> "$CALL_LOG"; }
install_flagtree() { printf 'tree %s\n' "$FLAGTREE_VERSION" >> "$CALL_LOG"; }
flag_gems_installed() { return "$GEMS_STATUS"; }
install_flag_gems() {
  if ! flag_gems_installed; then
    printf 'gems %s\n' "$FLAGGEMS_VERSION" >> "$CALL_LOG"
  fi
}
prepare_iluvatar_packages
"""
    done = subprocess.run(
        ["bash", "-c", script, "test", str(HELPER)],
        env=env,
        text=True,
        capture_output=True,
    )
    return done, log.read_text().splitlines() if log.exists() else []


def test_matching_baseline_needs_no_download_or_install(tmp_path):
    done, calls = provision(tmp_path)
    assert done.returncode == 0, done.stderr
    assert calls == ["-m pip check"]


def test_changed_flagtree_replaces_the_complete_triton_provider(tmp_path):
    # The unproxied-route probe is no longer this helper's job: it lives in the
    # shared install_flagtree, which every platform calls, so the helper drops
    # its own call. This stub records installs, not routes.
    done, calls = provision(tmp_path, tree_matches=False)
    assert done.returncode == 0, done.stderr
    assert calls == [
        "-m pip uninstall -y flagtree triton triton_kernels",
        "tree new+iluvatar",
        "-m pip check",
    ]


def test_changed_gems_preserves_the_compiler_and_cpu_torch(tmp_path):
    done, calls = provision(tmp_path, gems_matches=False)
    assert done.returncode == 0, done.stderr
    assert calls == [
        "gems new-gems",
        "-m pip check",
    ]


@pytest.mark.parametrize("failure", ["uninstall", "check"])
def test_failed_replacement_or_dependency_check_stops_provisioning(tmp_path, failure):
    done, calls = provision(tmp_path, tree_matches=False, failure=failure)
    assert done.returncode == 47, done.stderr
    if failure == "uninstall":
        assert len(calls) == 1
