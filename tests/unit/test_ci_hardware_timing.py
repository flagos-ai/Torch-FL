# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Keep hardware wait, execution, and integration phases distinct."""

import importlib.util
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "hardware_timing", ROOT / ".github/scripts/hardware_timing.py"
)
TIMING = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TIMING)


def time_at(minute):
    return f"2026-12-02T12:{minute:02d}:00Z"


def step(name, start, end=None, result="success"):
    return {
        "name": name,
        "started_at": time_at(start),
        "completed_at": time_at(end) if end is not None else None,
        "conclusion": result,
    }


def job(lane, **changes):
    return {
        "name": f"Platform pipeline ({lane}) / Build and test ({lane})",
        "id": 12,
        "run_attempt": 1,
        "status": "queued",
        "created_at": time_at(0),
        "started_at": time_at(0),
        "runner_id": None,
        "steps": [],
        **changes,
    }


def test_pending_and_cancelled_jobs_do_not_claim_runner_time():
    queued = job("ascend")
    cancelled = job(
        "iluvatar", status="completed", conclusion="cancelled", completed_at=time_at(23)
    )
    skipped = job(
        "metax", status="completed", conclusion="skipped", completed_at=time_at(0)
    )
    assigned = job("nvidia", runner_id=43, status="in_progress")
    rows = TIMING.hardware_timings(
        [queued, cancelled, skipped, assigned], now=TIMING.timestamp(time_at(40))
    )
    assert [row["unassigned_seconds"] for row in rows] == [2400, 1380, None, None]
    assert [row["runner_assigned"] for row in rows] == [False, False, False, True]
    assert all(
        row["queue_seconds"] is None and row["execution_seconds"] is None
        for row in rows
    )
    assert "40m 00s unassigned | —" in TIMING.markdown(rows)
    assert "nvidia | 1 | in_progress | Assigned, setup pending | —" in TIMING.markdown(
        rows
    )


def test_execution_keeps_completed_phases_after_a_timeout():
    active = job(
        "iluvatar",
        runner_id=42,
        status="completed",
        conclusion="cancelled",
        completed_at=time_at(54),
        steps=[
            step("Set up job", 15, 15),
            step("Prepare Iluvatar build environment", 15, 17),
            step("Build wheel", 17, 17),
            step("Run Iluvatar integration tests", 18, 47),
            step(
                "Retain native-host build and conformance evidence", 47, 54, "cancelled"
            ),
            step("Retain native-host diagnostics", 54, 54, "skipped"),
        ],
    )
    [row] = TIMING.hardware_timings([active])
    assert row["queue_seconds"] == 900
    assert row["execution_seconds"] == 2340
    assert row["unassigned_seconds"] is None
    assert row["phases_seconds"] == {
        "wheelhouse": None,
        "setup": 120,
        "wheel": 0,
        "integration": 1740,
        "native_host": None,
        "evidence": 420,
    }


def test_live_lane_reports_elapsed_execution_from_real_setup():
    active = job(
        "hygon",
        runner_name="runner",
        status="in_progress",
        steps=[step("Set up job", 5, 5), step("Run Hygon integration tests", 8)],
    )
    [row] = TIMING.hardware_timings([active], now=TIMING.timestamp(time_at(22)))
    assert row["queue_seconds"] == 300
    assert row["running_seconds"] == 1020
    assert row["execution_seconds"] is None
    assert row["phases_seconds"]["integration"] is None


@pytest.mark.parametrize(
    ("report_attempt", "end", "expected"),
    [("2", 25, 600), ("1", 25, None), ("2", 40, None)],
)
def test_native_host_time_matches_the_actual_attempt_and_integration_window(
    report_attempt, end, expected
):
    old = job("hygon", id=11)
    current = job(
        "hygon",
        name="platforms (hygon) / Build and test (Hygon DCU)",
        id=13,
        run_attempt=2,
        runner_id=42,
        status="completed",
        conclusion="success",
        completed_at=time_at(39),
        steps=[step("Set up job", 5, 5), step("Run Hygon integration tests", 14, 38)],
    )
    child = {
        "platform": {"name": "hygon"},
        "execution_attempt": report_attempt,
        "evidence": {
            "execution": {
                "groups": [
                    {
                        "group_id": "native_host_build",
                        "started_at": TIMING.timestamp(time_at(15)),
                        "finished_at": TIMING.timestamp(time_at(end)),
                    }
                ]
            }
        },
    }
    [row] = TIMING.hardware_timings([current, old], children=[child])
    assert row["job_id"] == 13
    assert row["attempt"] == 2
    assert row["phases_seconds"]["native_host"] == expected


def test_reading_paginated_job_objects_works_for_an_explicit_attempt(monkeypatch):
    def response(command, **kwargs):
        assert command == [
            "gh",
            "api",
            "--paginate",
            "--jq",
            ".jobs[]",
            "repos/flagos-ai/Torch-FL/actions/runs/42/attempts/2/jobs?per_page=100",
        ]
        assert kwargs == {"text": True, "timeout": 30}
        return '{"id":1}\n{"id":2}\n'

    monkeypatch.setattr(subprocess, "check_output", response)
    assert TIMING.list_jobs("flagos-ai/Torch-FL", 42, attempt=2) == [
        {"id": 1},
        {"id": 2},
    ]
