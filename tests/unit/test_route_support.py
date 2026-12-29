# SPDX-License-Identifier: Apache-2.0
"""Evidence arithmetic for a single device, build and route cohort."""

import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

TOOL = Path(__file__).resolve().parents[2] / "scripts/tools/route_support.py"
summarize = runpy.run_path(str(TOOL))["summarize"]
GEMS = "mm|flaggems|flaggems|direct|returned"
CPU = "mm|unregistered|cpu_fallback|unregistered|returned"


@pytest.mark.parametrize("outcome", ["returned", "error"])
@pytest.mark.parametrize(
    "transition",
    [
        "flaggems|nvidia|no_vendor_slot",
        "nvidia|flaggems|dtype_rejected",
        "flaggems_cpp|flaggems_cpp|no_vendor_slot",
        "flaggems|nvidia|dtype_rejected",
        "tileops|ascend|dtype_rejected",
        "nvidia|flaggems|no_vendor_slot",
        "flaggems|flaggems|dtype_rejected",
        "drobotics|drobotics|direct",
        "none|none|forced_backend_missing",
        "tileops|none|forced_backend_missing",
        "flaggems|wrapper_fallback|forced_backend_missing",
    ],
)
def test_impossible_transition_never_validates(transition, outcome):
    key = f"mm|{transition}|{outcome}"
    case = sample("a", {key: 1}, target=key, reference_passed=True)
    with pytest.raises(ValueError, match="inconsistent route event"):
        summarize(cohort(case))


@pytest.mark.parametrize("outcome", ["returned", "error"])
@pytest.mark.parametrize("base", ["flaggems", "flaggems_cpp"])
@pytest.mark.parametrize("path", ["flaggems|no_vendor_slot", "ascend|dtype_rejected"])
def test_guard_transitions(outcome, base, path):
    key = f"neg|{base}|{path}|{outcome}"
    case = sample("a", {key: 1}, overload="neg", target=key, reference_passed=True)
    state = "validated" if outcome == "returned" else "error"
    assert summarize(cohort(case))["rows"][0]["state"] == state


def cohort(*cases):
    return dict(
        revision="abc",
        hardware="test:0",
        date="2026-12-01",
        sdk="synthetic",
        dependencies="torch=test",
        config_hash="config1",
        route_hash="routes1",
        harness_version="1",
        harness_hash="harness1",
        cases=list(cases),
    )


def sample(name, stats, **fields):
    return (
        dict(id=name, overload="mm", dtype="float", layout="dense", stats=stats)
        | fields
    )


@pytest.mark.parametrize(
    "key,count,passed,state",
    [
        ("mm|flaggems|nvidia|dtype_override|returned", 1, True, "validated"),
        ("mm|flaggems|nvidia|dtype_override|returned", 1, False, "failed"),
        (GEMS, 2, True, "executed"),
        (GEMS, 1, None, "executed"),
        (CPU, 1, True, "cpu_fallback"),
        (
            "mm|none|wrapper_fallback|configured_none|returned",
            1,
            True,
            "wrapper_fallback",
        ),
        ("mm|flaggems|flaggems|direct|error", 1, True, "error"),
        ("mm|unregistered|none|cpu_fallback_disallowed|error", 1, True, "error"),
        (
            "mm|flaggems_cpp|flaggems|optional_slot_missing|returned",
            1,
            True,
            "validated",
        ),
    ],
)
def test_evidence(key, count, passed, state):
    case = sample("a", {key: count}, target=key, reference_passed=passed)
    evidence = cohort(
        case, sample("b", {key: 1}), sample("c", {}, prior="not revalidated")
    )
    report = summarize(evidence)
    assert report["evidence"] == evidence
    assert report["counts"] == {key: count + 1}
    assert report["rows"][0]["state"] == state
    assert report["rows"][-1]["state"] == "not revalidated"
    assert report["overloads"] == {"selected": 1, "all_cases_validated": 0}


def test_call_and_case_denominators_are_separate():
    nested = "add.Tensor|unregistered|cpu_fallback|unregistered|returned"
    report = summarize(
        cohort(
            sample("single", {GEMS: 1}, target=GEMS, reference_passed=True),
            sample("nested", {GEMS: 1, nested: 2}, target=GEMS, reference_passed=True),
            sample("mixed", {CPU: 1, GEMS: 1}),
            sample("empty", {}, overload="add.Tensor", prior="registered"),
        )
    )
    assert report["case_states"] == {
        "validated": 1,
        "executed": 1,
        "ambiguous": 1,
        "registered": 1,
    }
    assert report["by_route"] == {
        "flaggems": {"returned": 3},
        "cpu_fallback": {"returned": 3},
    }
    assert report["by_reason"] == {"direct": 3, "unregistered": 3}
    assert report["overloads"] == {"selected": 2, "all_cases_validated": 0}


@pytest.mark.parametrize(
    "stats",
    [
        {"invalid": 1},
        {GEMS: -1},
        {GEMS: True},
        {GEMS: 0},
        {"mm|flaggems|none|kernel_missing|returned": 1},
        {"mm|unknown|flaggems|direct|returned": 1},
        {"mm|flaggems|unknown|direct|returned": 1},
        {"mm|flaggems|nvidia|direct|returned": 1},
        {"mm|flaggems|flaggems|fake|returned": 1},
        {"mm|none|flaggems|optional_slot_missing|returned": 1},
    ],
)
def test_invalid_stats(stats):
    with pytest.raises(ValueError):
        summarize(cohort(sample("a", stats)))


@pytest.mark.parametrize(
    "fields",
    [
        {"id": " "},
        {"target": CPU},
        {"target": GEMS, "overload": "mm.out"},
        {"reference_passed": "false"},
        {"prior": "validated"},
        {"hardware": "test:1"},
        {"route_hash": "other"},
    ],
)
def test_invalid_case(fields):
    with pytest.raises(ValueError):
        summarize(cohort(sample("a", {GEMS: 1}, **fields)))


def test_missing_provenance_or_repeated_case():
    with pytest.raises(ValueError, match="hardware"):
        summarize(dict(cohort(), hardware=""))
    with pytest.raises(ValueError, match="duplicate"):
        summarize(cohort(sample("a", {}), sample("a", {})))


def test_cli():
    run = cohort(sample("a", {GEMS: 1}, target=GEMS, reference_passed=True))
    result = subprocess.run(
        [sys.executable, str(TOOL)],
        input=json.dumps(run),
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout)["overloads"] == {
        "selected": 1,
        "all_cases_validated": 1,
    }
