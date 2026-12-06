# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest


pytestmark = pytest.mark.anyplatform


def _write_triton(directory, marker=None):
    package = directory / "triton"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    if marker:
        (package / f"{marker}.py").touch()


def _write_distribution(directory, name, *, owns_triton=True):
    info = directory / f"{name}-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Name: {name}\nVersion: 0.1\n")
    record = [f"{info.name}/METADATA,,"]
    if owns_triton:
        record.append("triton/__init__.py,,")
    (info / "RECORD").write_text("\n".join(record) + "\n")


def _verify_detection(expected, *paths):
    spec = importlib.util.find_spec("torch_fl")
    package = Path(spec.origin).parent
    shim = package / "compile" / "flagtree_shim.py"
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            """
import runpy
import sys

sys.path[:0] = sys.argv[3:]
shim = runpy.run_path(sys.argv[1])
expected = sys.argv[2] == "True"
assert shim["is_flagtree_active"]() == expected
try:
    shim["require_flagtree"]()
except RuntimeError as error:
    assert not expected and "not FlagTree" in str(error), error
else:
    assert expected
""",
            str(shim),
            str(expected),
            *map(str, paths),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("marker", ["_flagtree_spec", "flagtree_spec"])
def test_flagtree_marker_belongs_to_active_triton(tmp_path, marker):
    _write_triton(tmp_path, marker)
    _verify_detection(True, tmp_path)


@pytest.mark.parametrize("distribution", ["flagtree", "flagtree_metax"])
def test_flagtree_metadata_owns_active_triton(tmp_path, distribution):
    _write_triton(tmp_path)
    _write_distribution(tmp_path, distribution)
    _verify_detection(True, tmp_path)


def test_stock_triton_shadows_a_flagtree_installation(tmp_path):
    stock, vendor = tmp_path / "stock", tmp_path / "vendor"
    _write_triton(stock)
    _write_triton(vendor, "_flagtree_spec")
    _write_distribution(vendor, "flagtree_metax")
    _verify_detection(False, stock, vendor)


def test_flagtree_metadata_without_triton_does_not_claim_stock_triton(tmp_path):
    _write_triton(tmp_path)
    _write_distribution(tmp_path, "flagtree", owns_triton=False)
    _verify_detection(False, tmp_path)
