# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline checks against retained measurements and synthetic release records."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import runpy

import pytest

MODULE = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "scripts/tools/native_host_release.py")
)
NOW = datetime(2026, 12, 26, tzinfo=timezone.utc)
VENDORS = {"metax", "nvidia", "drobotics"}


@pytest.mark.parametrize(
    "invalid", [None, True, "1", 0, -1, float("nan"), float("inf"), 10**400]
)
def test_invalid_timing(invalid):
    limit = MODULE["within_limit"]
    assert not limit(invalid, 1)
    assert not limit(1, invalid)


def test_fixed_work_boundary():
    limit = MODULE["within_limit"]
    assert limit(25, 20)
    assert not limit(25.001, 20)


def test_summary_cannot_mask_missing_or_failed_pairs():
    data = json.loads(MODULE["HYGON"].read_text())
    data["performance_passed"] = True
    pairs = data["repeated_acceptance"]
    pairs["all_independent_pairs_passed"] = True
    del pairs["worst_long_latency_ratios"]["decode"]
    checks = MODULE["historical_checks"](data)["hygon"]
    assert checks["long-prefill"]
    assert not checks["short-prefill"]
    assert not checks["long-decode"]


def test_retained_results(capsys):
    assert MODULE["main"](["--replay"]) == 1
    output = capsys.readouterr().out.splitlines()
    assert "metax: PASS" in output
    assert "nvidia: PASS" in output
    assert "enflame: FAIL initial, reverse" in output
    assert "hygon: FAIL summary, short-prefill, short-decode" in output
    assert "ascend: MISSING" in output


def records(now):
    common = dict(
        revision="a" * 40,
        version="2.10.0",
        model_id="Qwen3-0.6B",
        checkpoint_sha256="b" * 64,
        workload_sha256="c" * 64,
    )
    build = dict(
        build_id="build-12",
        built_at=(now - timedelta(hours=3)).isoformat(),
        wheel_sha256="d" * 64,
        wheel_version="2.10.0+maca3.8.1.3",
        torch_version="2.10.0+cpu",
        vendor_torch_version="2.10.0+metax3.8.1.0",
        sdk_version="3.8.1.3",
        flaggems_version="5.5.0rc1.post20261218",
        flagtree_version="0.8.0rc1.post20261217+metax3.6",
        hardware="C550",
        device_id="device-1",
    )
    positions = {"prefill": 60, "decode": 512}
    candidate = dict(
        **common,
        parity_run_id=42,
        positions=positions,
        vendors={"metax": dict(build, pair_count=1)},
    )
    measured = (now - timedelta(hours=1)).isoformat()
    parity = dict(
        revision=common["revision"],
        run_id=42,
        completed_at=measured,
        conclusion="success",
        lanes=dict.fromkeys(
            "apple ascend enflame hygon iluvatar kunlunxin metax mthreads nvidia thead".split(),
            "success",
        ),
    )
    row = dict(
        **common,
        **build,
        vendor="metax",
        measured_at=measured,
        installed_wheel_sha256=build["wheel_sha256"],
        reference=dict(
            model_id=common["model_id"],
            checkpoint_sha256=common["checkpoint_sha256"],
            workload_sha256=common["workload_sha256"],
            device_id=build["device_id"],
            hardware=build["hardware"],
            vendor_torch_version=build["vendor_torch_version"],
            sdk_version=build["sdk_version"],
            measured_at=measured,
        ),
        logits={
            "policy": "bf16-v2",
            "comparisons": 513,
            "passed_comparisons": 513,
            **{
                phase: dict(
                    positions=n,
                    passed_positions=n,
                    top1_matches=n,
                    passed=True,
                    relative_l2=0.02,
                )
                for phase, n in positions.items()
            },
        },
        hardware_verified=True,
        coverage=True,
        precision=True,
        model=True,
        wheel=True,
        eager=True,
        vendor_audit=True,
        flaggems_launches=5,
        vendor_launches=1,
        total_launches=6,
        warm_native_hits=4,
        signatures=dict(
            unique_signatures=12,
            lowered_signatures=12,
            fallback_signatures=0,
            pending_signatures=0,
        ),
        unmatched=0,
        cpu_fallback=0,
        boxing=0,
        warm_python=0,
        object_fallback=0,
        runtime_host_builds=0,
        capture_calls=0,
        pairs=[
            dict(
                prefill=25,
                decode=25,
                vendor_prefill=20,
                vendor_decode=20,
                traversals=3,
                vendor_traversals=3,
            )
        ],
    )
    return candidate, dict(parity=parity, rows=[row])


def gaps(candidate, evidence):
    return MODULE["candidate_gaps"](candidate, evidence, VENDORS, NOW)


def test_reviewed_cohort():
    candidate, evidence = records(NOW)
    assert not gaps(candidate, evidence)
    row = evidence["rows"][0]
    for key in row:
        incomplete = row.copy()
        del incomplete[key]
        with pytest.raises(ValueError, match=key):
            gaps(candidate, dict(evidence, rows=[incomplete]))


@pytest.mark.parametrize(
    "field,value",
    [
        ("revision", "f" * 40),
        ("version", "2.10.1"),
        ("build_id", "build-13"),
        ("wheel_sha256", "f" * 64),
        ("wheel_version", "2.10.0+maca3.7.1"),
        ("installed_wheel_sha256", "e" * 64),
        ("torch_version", "2.11.0+cpu"),
        ("vendor_torch_version", "2.9.0"),
        ("flaggems_version", "5.4.0"),
        ("flagtree_version", "0.7.0"),
        ("sdk_version", "3.7.1"),
        ("hardware", "another device"),
        ("device_id", "device-2"),
        ("hardware_verified", False),
        ("model_id", "other"),
        ("checkpoint_sha256", "d" * 64),
        ("workload_sha256", "b" * 64),
        ("model", False),
        ("wheel", 1),
        ("coverage", "true"),
        ("cpu_fallback", False),
        ("boxing", 1),
        ("warm_python", 1),
        ("runtime_host_builds", 1),
        ("object_fallback", 1),
        ("capture_calls", 1),
        ("flaggems_launches", 0),
        ("flaggems_launches", True),
        ("warm_native_hits", 0),
        ("unmatched", 1),
        ("pairs", []),
        ("pairs", None),
    ],
)
def test_mismatched_or_failed_measurement(field, value):
    candidate, evidence = records(NOW)
    evidence["rows"][0][field] = value
    assert field in gaps(candidate, evidence)[0]


@pytest.mark.parametrize(
    "field,value",
    [
        ("passed", False),
        ("top1_matches", 59),
        ("positions", 1),
        ("passed_positions", 0),
        ("relative_l2", 0.020001),
        ("relative_l2", -0.1),
        ("relative_l2", False),
        ("relative_l2", float("nan")),
        ("relative_l2", float("inf")),
    ],
)
def test_model_attestation_cannot_override_failed_positions(field, value):
    candidate, evidence = records(NOW)
    evidence["rows"][0]["logits"]["prefill"][field] = value
    assert gaps(candidate, evidence) == ["metax: prefill logits"]


def test_missing_model_phase_or_wrong_policy():
    candidate, evidence = records(NOW)
    logits = evidence["rows"][0]["logits"]
    logits["policy"] = "legacy"
    assert gaps(candidate, evidence) == ["metax: logits policy"]
    del logits["decode"]
    with pytest.raises(ValueError, match="decode"):
        gaps(candidate, evidence)


@pytest.mark.parametrize(
    "field,value",
    [
        ("unique_signatures", 0),
        ("lowered_signatures", 11),
        ("pending_signatures", 1),
        ("fallback_signatures", 1),
        ("fallback_signatures", False),
    ],
)
def test_coverage_cannot_hide_missing_or_fallback_signatures(field, value):
    candidate, evidence = records(NOW)
    evidence["rows"][0]["signatures"][field] = value
    assert gaps(candidate, evidence) == ["metax: signatures"]


def test_missing_comparisons_and_traversals():
    candidate, evidence = records(NOW)
    row = evidence["rows"][0]
    for key in ("comparisons", "passed_comparisons"):
        row["logits"][key] = 512
        assert gaps(candidate, evidence) == [f"metax: {key}"]
        row["logits"][key] = 513
    for key in ("traversals", "vendor_traversals"):
        row["pairs"][0][key] = 1
        assert gaps(candidate, evidence) == ["metax: pair-0-traversals"]
        row["pairs"][0][key] = 3


def test_reference_and_trace_are_independent_gates():
    candidate, evidence = records(NOW)
    row = evidence["rows"][0]
    for key in row["reference"]:
        other = dict(row["reference"])
        other[key] = "2025-12-25T00:00:00Z" if key == "measured_at" else "different"
        assert (
            "vendor reference"
            in gaps(candidate, dict(evidence, rows=[dict(row, reference=other)]))[0]
        )
    for field, value in (
        ("vendor_launches", True),
        ("vendor_launches", -1),
        ("total_launches", 7),
    ):
        changed = dict(row, **{field: value})
        assert gaps(candidate, dict(evidence, rows=[changed])) == [
            "metax: launch accounting"
        ]


@pytest.mark.parametrize(
    "field,value",
    [
        ("revision", "a" * 8),
        ("wheel_sha256", "0" * 64),
        ("wheel_version", "2.9.0+maca3.8.1.3"),
        ("checkpoint_sha256", "z" * 64),
        ("hardware", "cpu"),
        ("hardware", "unknown"),
        ("device_id", "mock"),
        ("build_id", "  "),
        ("model_id", None),
        ("model_id", ""),
        ("sdk_version", "unknown"),
        ("version", True),
        ("flaggems_version", "5.4.0 "),
        ("workload_sha256", []),
    ],
)
def test_invalid_identity_even_if_both_inputs_agree(field, value):
    candidate, evidence = records(NOW)
    target = candidate if field in candidate else candidate["vendors"]["metax"]
    target[field] = evidence["rows"][0][field] = value
    with pytest.raises(ValueError, match=field):
        gaps(candidate, evidence)


def test_freshness_boundary_and_order():
    candidate, evidence = records(NOW)
    row = evidence["rows"][0]
    row["measured_at"] = (NOW - timedelta(hours=4)).isoformat()
    assert gaps(candidate, evidence) == ["metax: measured_at"]
    row["measured_at"] = (NOW + timedelta(seconds=1)).isoformat()
    assert gaps(candidate, evidence)
    row["built_at"] = candidate["vendors"]["metax"]["built_at"] = (
        NOW - timedelta(days=8)
    ).isoformat()
    row["measured_at"] = "2026-12-19T00:00:00Z"
    assert not gaps(candidate, evidence)
    row["measured_at"] = "2026-12-18T23:59:59Z"
    assert gaps(candidate, evidence)


@pytest.mark.parametrize(
    "timestamp", ["", None, "2026-12-25T23:00:00", "2026-02-30T00:00:00Z", "tomorrow"]
)
def test_invalid_timestamps(timestamp):
    candidate, evidence = records(NOW)
    evidence["rows"][0]["measured_at"] = timestamp
    with pytest.raises(ValueError):
        gaps(candidate, evidence)


def test_parity_requires_all_lanes_on_the_same_revision():
    candidate, evidence = records(NOW)
    parity = evidence["parity"]
    for field, value in (
        ("run_id", 41),
        ("run_id", 42.0),
        ("revision", "b" * 40),
        ("conclusion", "failure"),
        ("completed_at", "2026-12-01T00:00:00Z"),
    ):
        assert gaps(candidate, dict(evidence, parity=dict(parity, **{field: value})))
    for status in ("cancelled", "skipped", "failure", "pending", None, True):
        parity["lanes"]["apple"] = status
        assert gaps(candidate, evidence)
    del parity["lanes"]["apple"]
    with pytest.raises(ValueError, match="apple"):
        gaps(candidate, evidence)


def nvidia_build(build):
    return dict(
        build,
        hardware="H100",
        device_id="device-2",
        build_id="build-13",
        wheel_sha256="e" * 64,
        wheel_version="2.10.0+cuda13.0",
        sdk_version="13.0",
        vendor_torch_version="2.10.0+cu130",
        flagtree_version="0.8.0rc1.post20261217",
    )


def nvidia_row(row, build):
    fields = {key: value for key, value in build.items() if key != "pair_count"}
    return {
        **row,
        **fields,
        "vendor": "nvidia",
        "installed_wheel_sha256": build["wheel_sha256"],
        "reference": {k: fields.get(k, v) for k, v in row["reference"].items()},
    }


def test_inventory():
    candidate, evidence = records(NOW)
    row = evidence["rows"][0]
    for rows in (
        [],
        [row, row],
        [{"vendor": "unknown"}],
        [{"vendor": "nvidia"}],
        [False],
    ):
        with pytest.raises(ValueError):
            gaps(candidate, dict(evidence, rows=rows))
    for vendors in ({}, {"unknown": {}}, {"drobotics": {}}):
        with pytest.raises(ValueError):
            gaps(dict(candidate, vendors=vendors), evidence)
    candidate["vendors"]["nvidia"] = nvidia_build(candidate["vendors"]["metax"])
    assert gaps(candidate, evidence) == ["nvidia: missing evidence"]
    second = nvidia_row(row, candidate["vendors"]["nvidia"])
    evidence["rows"].append(second)
    assert not gaps(candidate, evidence)


def test_repeat_failure():
    candidate, evidence = records(NOW)
    row = evidence["rows"][0]
    candidate["vendors"]["metax"]["pair_count"] = 2
    assert gaps(candidate, evidence) == ["metax: pairs"]
    row["pairs"].append(dict(row["pairs"][0], decode=30))
    assert gaps(candidate, evidence) == ["metax: pair-1-decode"]
    build = nvidia_build(candidate["vendors"].pop("metax"))
    evidence["rows"][0] = row = nvidia_row(row, build)
    candidate["vendors"]["nvidia"] = build
    assert not gaps(candidate, evidence)
    row["pairs"][1]["decode"] = 30.001
    assert gaps(candidate, evidence) == ["nvidia: pair-1-decode"]


def test_cli(tmp_path):
    candidate, evidence = records(datetime.now(timezone.utc))
    manifest, path = tmp_path / "candidate.json", tmp_path / "review.json"
    args = ["--candidate", str(manifest), "--evidence", str(path)]
    manifest.write_text(json.dumps(candidate))
    path.write_text(json.dumps(evidence))
    assert MODULE["main"](args) == 0
    evidence["rows"][0]["unmatched"] = 1
    path.write_text(json.dumps(evidence))
    assert MODULE["main"](args) == 1
    for options in (
        [],
        args[:2],
        args[2:],
        ["--replay", *args],
        ["--replay", *args[2:]],
    ):
        with pytest.raises(SystemExit, match="2"):
            MODULE["main"](options)


@pytest.mark.parametrize(
    "invalid", ["NaN", "Infinity", "-Infinity", "1e999", '25, "decode": 25']
)
def test_nonfinite_and_duplicate_json(tmp_path, invalid):
    candidate, evidence = records(datetime.now(timezone.utc))
    manifest, path = tmp_path / "candidate.json", tmp_path / "review.json"
    manifest.write_text(json.dumps(candidate))
    path.write_text(
        json.dumps(evidence).replace('"decode": 25', f'"decode": {invalid}')
    )
    with pytest.raises(SystemExit, match="2"):
        MODULE["main"](["--candidate", str(manifest), "--evidence", str(path)])
