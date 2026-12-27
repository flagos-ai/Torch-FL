# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Evidence labels and resume boundaries for the manual overload survey."""

import importlib.util
import json
from pathlib import Path
import sys

import pytest


SCRIPT = Path(__file__).parents[1] / "manual/flaggems_overload_survey.py"
spec = importlib.util.spec_from_file_location("overload_survey", SCRIPT)
survey = importlib.util.module_from_spec(spec)
spec.loader.exec_module(survey)


def test_summary_separates_configuration_execution_and_validation():
    statuses = {
        "good": ["PASS", "INVALID_CASE"],
        "partial": ["PASS", "WRONG"],
        "failed": ["ERROR"],
        "unknown": ["UNVERIFIABLE"],
        "invalid": ["INVALID_CASE"],
        "wrong": ["WRONG"],
    }
    raw = {
        op: {"cases": [{"status": status} for status in cases]}
        for op, cases in statuses.items()
    }
    assert survey.summarize([*raw, "pending"], raw) == {
        "configured": 7,
        "executed": 4,
        "tested": 4,
        "strict_support": 1,
        "basic_executable": 2,
        "verdicts": {
            "STRICT": 1,
            "BASIC_ONLY": 1,
            "FAILED": 2,
            "UNTESTED": 2,
            "PENDING": 1,
        },
    }


@pytest.mark.parametrize(
    "change",
    [
        ["--profiles", "2d-f32"],
        ["--ops", "abs"],
        ["--revision", "b"],
        ["--hardware", "y"],
    ],
)
def test_resume_rejects_different_cohort(tmp_path, monkeypatch, change):
    conf = tmp_path / "routes.conf"
    conf.write_text("abs = flaggems\nneg = flaggems\nadd.Tensor = none\n")
    out = tmp_path / "results.json"
    args = [
        str(SCRIPT),
        "--conf",
        str(conf),
        "--out",
        str(out),
        "--hardware",
        "x",
        "--revision",
        "a",
    ]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(survey, "run_overload", lambda *a: [{"status": "PASS"}])
    survey.main()
    survey.main()
    original = out.read_bytes()
    assert json.loads(original)["summary"]["strict_support"] == 2
    monkeypatch.setattr(sys, "argv", args + change)
    with pytest.raises(SystemExit) as error:
        survey.main()
    assert error.value.code == 2
    assert out.read_bytes() == original
