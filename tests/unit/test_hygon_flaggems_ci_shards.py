# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / ".github/scripts"
SPEC = importlib.util.spec_from_file_location(
    "run_hygon_flaggems_shards", SCRIPTS / "run_hygon_flaggems_shards.py"
)
SHARDS = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPTS))
try:
    SPEC.loader.exec_module(SHARDS)
finally:
    sys.path.pop(0)


def test_verified_devices_rejects_aliases_and_respects_masks(monkeypatch):
    monkeypatch.setattr(SHARDS, "hip_bus_ids", lambda: ["0:a", "0:a", "0:b"])

    def probe(command, *, env, **kwargs):
        device = env["HIP_VISIBLE_DEVICES"]
        return json.dumps({"0": ["0:a"], "2": ["0:b"]}[device])

    monkeypatch.setattr(SHARDS.subprocess, "check_output", probe)
    assert SHARDS.verified_devices({}, 8) == [0, 2]
    assert SHARDS.verified_devices({"HIP_VISIBLE_DEVICES": "2,0"}, 8) == []
    assert SHARDS.verified_devices({"CUDA_VISIBLE_DEVICES": "0"}, 8) == []
    monkeypatch.setattr(
        SHARDS.subprocess, "check_output", lambda *args, **kwargs: '["0:a"]'
    )
    assert SHARDS.verified_devices({}, 8) == []


def test_verified_devices_checks_the_order_in_multi_device_masks(monkeypatch):
    monkeypatch.setattr(SHARDS, "hip_bus_ids", lambda: ["0:a", "0:b", "0:c"])

    def probe(command, *, env, **kwargs):
        device = env["HIP_VISIBLE_DEVICES"]
        return json.dumps(
            {"0": ["0:a"], "1": ["0:b"], "2": ["0:c"], "1,2": ["0:c", "0:b"]}[device]
        )

    monkeypatch.setattr(SHARDS.subprocess, "check_output", probe)
    assert SHARDS.verified_devices({}, 3) == [0, 1, 2]
    assert SHARDS.verified_devices({}, 3, partitions=((1, 2),)) == []


def reporting_environment(tmp_path, group_id):
    env = os.environ.copy()
    for key in (
        "HIP_VISIBLE_DEVICES",
        "PYTEST_ADDOPTS",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
    ):
        env.pop(key, None)
    env.update(
        PYTEST_PLUGINS="flagcicd_report",
        PYTHONPATH=str(SCRIPTS / "pytest_reporting"),
        RUNNER_TEMP=str(tmp_path),
        FLAGCICD_TEST_GROUP=group_id,
        FLAGCICD_GROUP_ID=group_id,
    )
    return env


@pytest.mark.parametrize("lose_selected_case", [False, True])
def test_shards_keep_pytest_inventory(
    tmp_path, monkeypatch, capsys, lose_selected_case
):
    monkeypatch.chdir(tmp_path)
    ops = tmp_path / "tests" / "integration" / "ops"
    ops.mkdir(parents=True)
    (ops / "test_a.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "def test_selected_first():\n"
        "    assert os.environ['HIP_VISIBLE_DEVICES'] == '0'\n"
        "    assert Path(os.environ['FLAGGEMS_CACHE_DIR']).parent.name == '0'\n"
        "    worker = Path(os.environ['FLAGGEMS_CACHE_DIR']).parent\n"
        "    assert Path(os.environ['TRITON_CACHE_DIR']) == worker.parent / 'triton'\n"
        "def test_selected_second():\n"
        "    assert os.environ['HIP_VISIBLE_DEVICES'] == '0'\n"
        "def test_deselected():\n"
        "    raise AssertionError('pytest filter lost')\n"
    )
    (ops / "test_b.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "def test_selected():\n"
        "    assert os.environ['HIP_VISIBLE_DEVICES'] == '1'\n"
        "    assert Path(os.environ['FLAGGEMS_CACHE_DIR']).parent.name == '1'\n"
        "    worker = Path(os.environ['FLAGGEMS_CACHE_DIR']).parent\n"
        "    assert Path(os.environ['TRITON_CACHE_DIR']) == worker.parent / 'triton'\n"
    )
    (ops / "test_rng_dispatch.py").write_text(
        "import os\n"
        "def test_second_device():\n"
        "    assert 'HIP_VISIBLE_DEVICES' not in os.environ\n"
    )
    if lose_selected_case:
        (ops / "conftest.py").write_text(
            "import os\n"
            "def pytest_collection_modifyitems(items):\n"
            "    if 'HIP_VISIBLE_DEVICES' in os.environ:\n"
            "        items[:] = [i for i in items if i.name != 'test_selected_second']\n"
        )
    reports = tmp_path / "report"
    reports.mkdir()
    env = reporting_environment(tmp_path, "flaggems_ops")
    env.pop("TRITON_CACHE_DIR", None)
    command = [
        sys.executable,
        "-m",
        "pytest",
        "tests/integration/ops/",
        "-k",
        "not deselected",
    ]
    status = SHARDS.run_shards(command, reports, env, [0, 1])
    markers = sorted(reports.glob("*.pending"))
    assert len(markers) == 3
    if lose_selected_case:
        assert status == 1
        assert (
            "Worker did not execute its assigned inventory" in capsys.readouterr().out
        )
        return
    assert status == 0
    assert {
        nodeid
        for marker in markers
        for nodeid in json.loads(marker.read_text())["selected_nodeids"]
    } == {
        "tests/integration/ops/test_a.py::test_selected_first",
        "tests/integration/ops/test_a.py::test_selected_second",
        "tests/integration/ops/test_b.py::test_selected",
        "tests/integration/ops/test_rng_dispatch.py::test_second_device",
    }
    assert all(
        json.loads(marker.with_suffix(".json").read_text())["exitcode"] == 0
        for marker in markers
    )


def test_common_shards_keep_plan_and_execute_original_inventory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    common = tmp_path / "tests/integration/common"
    common.mkdir(parents=True)
    files = {
        "test_transfer.py": "0,1",
        "test_reductions.py": "2",
        "test_other.py": "3,4",
        "test_remaining.py": "3,4",
    }
    for name, mask in files.items():
        (common / name).write_text(
            "import os\n"
            "from pathlib import Path\n"
            "def test_selected(pytestconfig):\n"
            f"    assert os.environ['HIP_VISIBLE_DEVICES'] == {mask!r}\n"
            f"    assert os.environ['TRITON_CACHE_DIR'] == {str(tmp_path / 'triton')!r}\n"
            "    report = Path(pytestconfig.getoption('json_report_file'))\n"
            "    assert report.with_name('groups.json').read_text() == 'plan evidence'\n"
        )
    reports = tmp_path / "report"
    reports.mkdir()
    (reports / "groups.json").write_text("plan evidence")
    env = reporting_environment(tmp_path, "common_regression")
    env.update(
        FLAGCICD_REPORT_DIR=str(reports),
        HIP_VISIBLE_DEVICES="0,1,2,3,4",
        TRITON_CACHE_DIR=str(tmp_path / "triton"),
    )
    command = [sys.executable, "-m", "pytest", "tests/integration/common"]

    assert SHARDS.run_shards(command, reports, env, [0, 1, 2, 3, 4]) == 0
    markers = list(reports.glob("*.pending"))
    assert len(markers) == 3
    assert sorted(
        nodeid
        for marker in markers
        for nodeid in json.loads(marker.read_text())["selected_nodeids"]
    ) == sorted(f"tests/integration/common/{name}::test_selected" for name in files)


def test_flaggems_shards_run_independent_sdpa_checks_on_different_devices(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    sdpa = tmp_path / SHARDS.SDPA_FILE
    sdpa.parent.mkdir(parents=True)
    sdpa.write_text(
        "import os\n"
        "import pytest\n"
        "class TestDcuFlaggemsSdpaRoute:\n"
        "    @pytest.mark.parametrize('case', ['eligible', 'causal'])\n"
        "    def test_route(self, case):\n"
        "        assert os.environ['HIP_VISIBLE_DEVICES'] == '0'\n"
        "    def test_off_switch_uses_the_aten_composite(self):\n"
        "        assert os.environ['HIP_VISIBLE_DEVICES'] == '1'\n"
        "    def test_deselected(self):\n"
        "        raise AssertionError('pytest filter lost')\n"
    )
    reports = tmp_path / "report"
    reports.mkdir()
    env = reporting_environment(tmp_path, "flaggems_ops")
    command = [
        sys.executable,
        "-m",
        "pytest",
        "tests/integration/ops/",
        "-k",
        "not deselected",
    ]

    assert SHARDS.run_shards(command, reports, env, [0, 1]) == 0
    inventories = [
        set(json.loads(marker.read_text())["selected_nodeids"])
        for marker in reports.glob("*.pending")
    ]
    assert len(inventories) == 2
    assert {SHARDS.SDPA_OFF_SWITCH} in inventories
    assert {
        f"{SHARDS.SDPA_FILE}::TestDcuFlaggemsSdpaRoute::test_route[eligible]",
        f"{SHARDS.SDPA_FILE}::TestDcuFlaggemsSdpaRoute::test_route[causal]",
    } in inventories


def test_flaggems_shards_keep_the_scheduler_allocation(tmp_path):
    ops = tmp_path / "tests/integration/ops"
    ops.mkdir(parents=True)
    files = {
        "test_first.py": "3",
        "test_second.py": "5",
        "test_third.py": "7",
        "test_rng_dispatch.py": "3,5,7",
    }
    for name, mask in files.items():
        (ops / name).write_text(
            "import os\n"
            "def test_selected():\n"
            f"    assert os.environ['HIP_VISIBLE_DEVICES'] == {mask!r}\n"
        )
    reports = tmp_path / "report"
    reports.mkdir()
    env = reporting_environment(tmp_path, "flaggems_ops")
    env.update(
        FLAGCICD_REPORT_DIR=str(reports),
        HIP_VISIBLE_DEVICES="3,5,7",
        FLAGCICD_HYGON_FLAGGEMS_WORKERS="8",
        PATH=f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "run_hygon_flaggems_shards.py"),
            "--use-allocated-devices",
            "python",
            "-m",
            "pytest",
            "tests/integration/ops/",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert sorted(
        nodeid
        for marker in reports.glob("*.pending")
        for nodeid in json.loads(marker.read_text())["selected_nodeids"]
    ) == sorted(f"tests/integration/ops/{name}::test_selected" for name in files)
