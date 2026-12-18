# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the CI-only Torch cleanup without modifying any interpreter."""

import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "ci_cpu_torch", ROOT / ".github/scripts/ci_cpu_torch.py"
)
ci = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ci)


def test_strip_image_torch_paths_without_vendor_python():
    result = subprocess.run(
        [
            "bash",
            "-eu",
            "-c",
            'source "$1"; unset VENDOR_TORCH_ROOT; strip_vendor_paths "$2"',
            "test",
            str(ROOT / ".github/scripts/lib/set_env_common.sh"),
            "/opt/sdk:/flagos/lib/python3.12/site-packages/torch/lib:/usr/lib",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout == "/opt/sdk:/usr/lib"


def test_remove_rejects_host(monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(sys, "prefix", "/usr")
    with pytest.raises(RuntimeError, match="disposable"):
        ci.remove()


def test_remove_only_image_torch(monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv(
        "TORCH_FL_JOB_IMAGE",
        "harbor.baai.ac.cn/flagos-runtime/flagos-runtime-ascend-cann",
    )
    monkeypatch.setattr(sys, "prefix", "/flagos")
    monkeypatch.setattr(
        ci.sysconfig, "get_path", lambda key: "/flagos/lib/site-packages"
    )
    packages = {"torch", "torch-npu", "torchvision", "flagtree", "flagcx"}
    monkeypatch.setattr(ci, "installed", lambda: packages)
    monkeypatch.setattr(ci.importlib.util, "find_spec", lambda name: None)

    def uninstall(command, check):
        assert check and command[1:6] == ["-I", "-m", "pip", "uninstall", "-y"]
        packages.difference_update(command[6:])

    monkeypatch.setattr(ci.subprocess, "run", uninstall)
    ci.remove()
    assert packages == {"flagtree", "flagcx"}


@pytest.mark.parametrize("version", ["2.10.0+cpu", "2.10.0+cu130", "2.10.0+metax"])
def test_cpu_only(monkeypatch, version):
    torch = SimpleNamespace(
        __version__=version,
        version=SimpleNamespace(cuda=None, hip=None),
        __file__=sys.prefix + "/torch/__init__.py",
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(ci, "installed", lambda: set())
    if version.endswith("+cpu"):
        ci.verify("2.10.0")
    else:
        with pytest.raises(RuntimeError, match="CPU torch"):
            ci.verify("2.10.0")


def test_xdnn_staging_excludes_python_and_libtorch(tmp_path):
    source, target = tmp_path / "source", tmp_path / "sdk"
    headers = source / "include/xdnn_pytorch"
    headers.mkdir(parents=True)
    (headers / "xdnn_pytorch.h").touch()
    for name in ("libxdnn_pytorch.so", "libtorch.so", "__init__.py"):
        (source / name).touch()
    ci.stage_xdnn(source, target)
    assert {p.name for p in target.rglob("*") if p.is_file()} == {
        "xdnn_pytorch.h",
        "libxdnn_pytorch.so",
    }
