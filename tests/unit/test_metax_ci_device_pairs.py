# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
from pathlib import Path
from threading import Barrier, Lock

import pytest

from manifest_composer import composer, manifest, platform_config, platform_names


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "run_metax_integration_groups",
    ROOT / ".github/scripts/run_metax_integration_groups.py",
)
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


@pytest.mark.parametrize("ignored_mask", [False, True])
def test_metax_masks_verify_pci_ids_even_with_startup_logs(monkeypatch, ignored_mask):
    buses = [f"0000:{index:02x}:00.0" for index in range(8)]
    seen_masks = []

    def check_output(command, *, env, cwd, text, timeout):
        assert Path(command[1]) == Path(RUNNER.__file__)
        assert text and timeout == 15
        assert cwd == ROOT
        if mask := env.get(RUNNER.DEVICE_MASK):
            seen_masks.append(mask)
            visible = [buses[int(index)] for index in mask.split(",")]
            if ignored_mask:
                visible = buses
        else:
            visible = buses
        return "Torch-FL initialized\n" + RUNNER.PROBE_PREFIX + json.dumps(visible)

    monkeypatch.setattr(RUNNER.subprocess, "check_output", check_output)
    if ignored_mask:
        assert RUNNER.verified_masks({}, ROOT) == []
        assert seen_masks == ["0,1"]
    else:
        expected = ["0,1", "2,3", "4,5", "6,7"]
        assert RUNNER.verified_masks({}, ROOT) == expected
        assert seen_masks == expected
    assert RUNNER.verified_masks({"CUDA_VISIBLE_DEVICES": "0,1"}, ROOT) == []


def test_metax_schedule_matches_pr_manifest():
    steps = composer.compose(
        manifest(), platform_config("metax"), "metax", platform_names(), profile="pr"
    )
    assert tuple(step["manifest_id"] for step in steps) == RUNNER.GROUPS


def make_records():
    return [{"group_id": group, "environment": {}} for group in RUNNER.GROUPS]


def test_metax_pairs_keep_all_groups_and_run_four_batches_together(
    monkeypatch, tmp_path
):
    records = make_records()
    masks = ["0,1", "2,3", "4,5", "6,7"]
    monkeypatch.setattr(RUNNER, "verified_masks", lambda *_: masks)
    workdir = tmp_path / "source"
    workdir.mkdir()
    (workdir / "pyproject.toml").write_text("")
    barrier = Barrier(4, timeout=4)
    lock = Lock()
    observed = {}
    unmasked = []
    roots = {}

    def run_group(index, cancel=None, *, extra_environment=None, group_workdir=None):
        group = records[index]["group_id"]
        if extra_environment is None:
            unmasked.append(group)
            return
        mask = extra_environment[RUNNER.DEVICE_MASK]
        assert cancel is not None
        assert (group_workdir / "pyproject.toml").is_file()
        assert group_workdir != workdir
        with lock:
            assert group not in observed
            observed[group] = mask
            first = mask not in roots
            roots[mask] = group_workdir.parent
        assert all(
            Path(extra_environment[key]).is_relative_to(roots[mask])
            for key in ("FLAGGEMS_CACHE_DIR", "TRITON_CACHE_DIR", "XDG_CACHE_HOME")
        )
        if first:
            barrier.wait()

    environment = {"RUNNER_TEMP": str(tmp_path), "FLAGCICD_REPORT_DIR": str(tmp_path)}
    assert RUNNER.run_metax_groups(records, environment, workdir, run_group)
    assert unmasked[:4] == [*RUNNER.STARTUP, RUNNER.WHEEL_RECEIPT]
    assert observed == {
        group: mask
        for mask, groups in zip(masks, RUNNER.PARALLEL, strict=True)
        for group in groups
    }
    assert len(set(roots.values())) == 4
    assert len(unmasked) + len(observed) == len(RUNNER.GROUPS)
    assert set(unmasked) | set(observed) == set(RUNNER.GROUPS)


def test_metax_failed_group_cancels_the_other_device_pairs(monkeypatch, tmp_path):
    records = make_records()
    monkeypatch.setattr(
        RUNNER, "verified_masks", lambda *_: ["0,1", "2,3", "4,5", "6,7"]
    )
    workdir = tmp_path / "source"
    workdir.mkdir()
    barrier = Barrier(4, timeout=4)
    cancelled = set()
    lock = Lock()

    def run_group(index, cancel=None, *, extra_environment=None, group_workdir=None):
        if extra_environment is None:
            return
        mask = extra_environment[RUNNER.DEVICE_MASK]
        barrier.wait()
        if mask == "0,1":
            raise SystemExit(13)
        assert cancel.wait(4)
        with lock:
            cancelled.add(mask)

    with pytest.raises(SystemExit) as failure:
        RUNNER.run_metax_groups(
            records,
            {"RUNNER_TEMP": str(tmp_path), "FLAGCICD_REPORT_DIR": str(tmp_path)},
            workdir,
            run_group,
        )
    assert failure.value.code == 13
    assert cancelled == {"2,3", "4,5", "6,7"}


@pytest.mark.parametrize("reason", ["missing-group", "explicit-mask", "no-isolation"])
def test_metax_keeps_serial_fallback(monkeypatch, tmp_path, reason):
    records = make_records()
    if reason == "missing-group":
        records.pop()
    elif reason == "explicit-mask":
        records[-1]["environment"]["CUDA_VISIBLE_DEVICES"] = "0,1"
    if reason == "no-isolation":
        monkeypatch.setattr(RUNNER, "verified_masks", lambda *_: [])
    else:
        monkeypatch.setattr(
            RUNNER, "verified_masks", lambda *_: pytest.fail("unexpected probe")
        )
    assert not RUNNER.run_metax_groups(
        records,
        {"FLAGCICD_REPORT_DIR": str(tmp_path)},
        tmp_path,
        lambda *_: pytest.fail("serial fallback should dispatch outside this function"),
    )
