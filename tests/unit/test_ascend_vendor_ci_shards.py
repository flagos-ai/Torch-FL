# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib
import json
import os
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / ".github/scripts"
COMMAND = ["python", "-m", "pytest", "tests/integration/ops/", "-m", "ascend"]


@pytest.fixture
def shards(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return importlib.import_module("run_ascend_vendor_shards")


@pytest.mark.parametrize("wrong_mapping", [False, True])
def test_ascend_checks_device_identity_under_each_mask(
    shards, monkeypatch, wrong_mapping
):
    # The first two logical indices represent the same physical device.
    unmasked = [14, 14, 16, 20, 22, 10, 8, 25, 27]
    probes = []

    def probe(argv, *, env, **kwargs):
        mask = env.get("ASCEND_RT_VISIBLE_DEVICES")
        probes.append(mask)
        if not mask:
            return json.dumps(unmasked)
        selected = [unmasked[int(index)] for index in mask.split(",")]
        return json.dumps(selected[::-1] if wrong_mapping else selected)

    monkeypatch.setattr(shards.subprocess, "check_output", probe)
    expected = [] if wrong_mapping else ["0,2", "3,4", "5,6", "7,8"]
    assert shards.verified_masks({}) == expected
    assert probes == [None, "0,2"] + expected[1:]
    probes.clear()
    assert shards.verified_masks({"ASCEND_RT_VISIBLE_DEVICES": "0,2"}) == []
    assert probes == []


def test_ascend_runs_the_original_command_with_insufficient_devices(
    shards, monkeypatch
):
    monkeypatch.setenv("FLAGCICD_REPORT_DIR", "/reports")
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(
        shards.subprocess,
        "check_output",
        lambda *args, **kwargs: json.dumps(list(range(7))),
    )

    def exec_original(executable, command, environment):
        assert executable == COMMAND[0]
        assert command == COMMAND
        assert "ASCEND_RT_VISIBLE_DEVICES" not in environment
        raise SystemExit(7)

    monkeypatch.setattr(shards.os, "execvpe", exec_original)
    with pytest.raises(SystemExit) as error:
        shards.main(COMMAND)
    assert error.value.code == 7


def test_ascend_four_shards_retain_vendor_inventory_and_shared_cache(
    shards, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    ops = tmp_path / "tests/integration/ops"
    ops.mkdir(parents=True)
    reports = tmp_path / "reports"
    reports.mkdir()
    shared_cache = tmp_path / "cann-cache"
    shared_cache.mkdir()
    paths = [f"test_ascend_case_{index}.py" for index in range(7)]
    for name in paths:
        (ops / name).write_text(
            "import os\n"
            "from pathlib import Path\n"
            "import pytest\n"
            "@pytest.mark.ascend\n"
            "def test_vendor():\n"
            "    mask = os.environ['ASCEND_RT_VISIBLE_DEVICES']\n"
            "    assert len(mask.split(',')) == 2\n"
            "    work = Path(os.environ['ASCEND_WORK_PATH'])\n"
            "    assert work.is_dir() and work.parent.name == mask.replace(',', '-')\n"
            f"    assert Path(os.environ['ASCEND_CACHE_PATH']) == Path({str(shared_cache)!r})\n"
            "def test_deselected():\n"
            "    raise AssertionError('vendor selection was lost')\n"
        )
    environment = os.environ.copy()
    for name in (
        "ASCEND_RT_VISIBLE_DEVICES",
        "PYTEST_ADDOPTS",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
    ):
        environment.pop(name, None)
    environment.update(
        PYTHONPATH=str(SCRIPTS / "pytest_reporting"),
        PYTEST_PLUGINS="flagcicd_report",
        FLAGCICD_REPORT_DIR=str(reports),
        FLAGCICD_GROUP_ID="vendor_ops",
        FLAGCICD_TEST_GROUP="Vendor operator tests",
        ASCEND_CACHE_PATH=str(shared_cache),
        RUNNER_TEMP=str(tmp_path),
    )
    command = [sys.executable, *COMMAND[1:]]
    assert (
        shards.run_shards(command, reports, environment, ["0,1", "2,3", "4,5", "6,7"])
        == 0
    )
    markers = list(reports.glob("*.pending"))
    assert len(markers) == 4
    selected = [
        node
        for marker in markers
        for node in json.loads(marker.read_text())["selected_nodeids"]
    ]
    assert sorted(selected) == sorted(
        f"tests/integration/ops/{name}::test_vendor" for name in paths
    )
