# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib
import json
import os
import sys
from pathlib import Path
from threading import Barrier, Lock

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
    assert shards.verified_masks({"ASCEND_DEVICE_ID": "0"}) == []
    assert probes == []


def test_ascend_runtime_probe_can_log_during_import(shards, monkeypatch):
    masked_probes = Barrier(4, timeout=3)

    def probe(argv, *, env, **kwargs):
        assert argv[-1] == "--check-runtime"
        assert kwargs["timeout"] == 60
        selected = env.get(shards.VISIBILITY)
        if selected:
            masked_probes.wait()
        ids = (
            [int(value) for value in selected.split(",")]
            if selected
            else list(range(8))
        )
        return (
            "Runtime initialized\n"
            + shards.DEVICE_PROBE_OUTPUT
            + json.dumps(ids)
            + "\nDone\n"
        )

    monkeypatch.setattr(shards.subprocess, "check_output", probe)
    assert shards.verified_masks({}, check_runtime=True) == ["0,1", "2,3", "4,5", "6,7"]


def test_ascend_runs_the_original_command_with_insufficient_devices(
    shards, monkeypatch
):
    monkeypatch.setenv("FLAGCICD_REPORT_DIR", "/reports")
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(
        shards.subprocess,
        "check_output",
        lambda *args, **kwargs: shards.DEVICE_PROBE_OUTPUT + json.dumps(list(range(7))),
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


@pytest.mark.parametrize(
    "mode", ["verified", "partial-tail", "unverified", "explicit-device"]
)
def test_ascend_groups_use_disjoint_pairs_and_run_the_entire_plan(
    shards, monkeypatch, tmp_path, mode
):
    scheduler = importlib.import_module("run_ascend_integration_groups")
    executor = importlib.import_module("run_integration_tests")
    groups = [
        "environment",
        "autoload_contract",
        "portable_top_level_contracts",
        "vendor_ops",
        "flaggems_ops",
        "flaggems_python_override",
        "rng",
        "factory_ops",
        "amp_contract",
        "math_bits_contract",
        "profiler_contract",
        "runtime_conformance",
        "flaggems_conformance",
        "native_host_build",
        "common_regression",
        "eager_ops_regression",
        "native_source_hosts",
    ]
    if mode == "partial-tail":
        groups.remove("math_bits_contract")
    records = [{"group_id": group, "environment": {}} for group in groups]
    if mode == "explicit-device":
        records[groups.index("flaggems_ops")]["environment"]["ASCEND_DEVICE_ID"] = "4"
    workdir = tmp_path / "wheel-tests"
    workdir.mkdir()
    (workdir / "pyproject.toml").touch()
    environment = {
        "REPORT_PLATFORM": "ascend",
        "FLAGCICD_NATIVE_HOST_DEFAULT": "1",
        "FLAGCICD_ASCEND_PARALLEL_TESTS": "1",
        "FLAGCICD_REPORT_DIR": str(tmp_path / "reports"),
        "RUNNER_TEMP": str(tmp_path),
    }

    def verify(env, *, check_runtime, workdir):
        assert mode != "explicit-device"
        assert env == environment and check_runtime
        assert Path(workdir).name == "wheel-tests"
        return [] if mode == "unverified" else ["0,1", "2,3", "4,5", "6,7"]

    monkeypatch.setattr(scheduler, "verified_masks", verify)
    calls = []
    lock = Lock()
    workers = Barrier(4, timeout=5)

    def run_group(index, cancel=None, *, extra_environment=None, group_workdir=None):
        group = groups[index]
        with lock:
            calls.append(
                (group, extra_environment and extra_environment[shards.VISIBILITY])
            )
        if extra_environment:
            assert group_workdir != workdir
            assert (group_workdir / "pyproject.toml").is_file()
            assert Path(extra_environment["ASCEND_WORK_PATH"]).is_dir()
            if group not in {
                "native_source_hosts",
                "math_bits_contract",
                "eager_ops_regression",
            }:
                workers.wait()

    executor.run_groups(records, environment, run_group, workdir=workdir)
    assert sorted(group for group, _ in calls) == sorted(groups)
    if mode in {"unverified", "explicit-device"}:
        assert calls == [(group, None) for group in groups]
    else:
        expected = {
            "portable_top_level_contracts": "0,1",
            "flaggems_python_override": "2,3",
            "flaggems_ops": "4,5",
            "common_regression": "6,7",
            "native_source_hosts": "6,7",
        }
        if mode == "verified":
            expected.update(
                runtime_conformance="0,1",
                flaggems_conformance="2,3",
                math_bits_contract="2,3",
                factory_ops="4,5",
                eager_ops_regression="4,5",
                amp_contract="6,7",
            )
            order = {group: index for index, (group, _) in enumerate(calls)}
            assert order["vendor_ops"] < order["rng"] < order["factory_ops"]
            assert max(order[group] for group in expected) < order["profiler_contract"]
        assert {group: mask for group, mask in calls if mask is not None} == expected
        assert calls[:2] == [("environment", None), ("native_host_build", None)]
        assert [group for group, mask in calls[2:] if not mask] == [
            group
            for group in groups
            if group not in expected
            and group not in {"environment", "native_host_build"}
        ]
