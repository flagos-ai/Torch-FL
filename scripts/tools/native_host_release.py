# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Replay historical performance or check a Native Host release candidate."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
HYGON = ROOT / "benchmarks/host_compiler/results/hygon_native_host_pr_validation.json"
MAX_AGE = timedelta(days=7)
PARITY_LANES = {
    "apple",
    "ascend",
    "enflame",
    "hygon",
    "iluvatar",
    "kunlunxin",
    "metax",
    "mthreads",
    "nvidia",
    "thead",
}
RELEASE = {"revision", "version", "model_id", "checkpoint_sha256", "workload_sha256"}
BUILD = {
    "build_id",
    "built_at",
    "wheel_sha256",
    "wheel_version",
    "sdk_version",
    "torch_version",
    "vendor_torch_version",
    "flaggems_version",
    "flagtree_version",
    "hardware",
    "device_id",
}
FLAGS = {
    "hardware_verified",
    "coverage",
    "precision",
    "model",
    "wheel",
    "eager",
    "vendor_audit",
}
ZERO = {
    "unmatched",
    "cpu_fallback",
    "boxing",
    "warm_python",
    "object_fallback",
    "runtime_host_builds",
    "capture_calls",
}
TIMINGS = {"prefill", "decode", "vendor_prefill", "vendor_decode"}
ROUNDS = {"traversals", "vendor_traversals"}
REFERENCE = {
    "model_id",
    "checkpoint_sha256",
    "workload_sha256",
    "device_id",
    "hardware",
    "vendor_torch_version",
    "sdk_version",
}


def positive(value):
    return type(value) in (int, float) and 0 < value <= sys.float_info.max


def count(value):
    return type(value) is int and value > 0


def within_limit(candidate, vendor):
    return positive(candidate) and positive(vendor) and candidate / vendor <= 1.25


def read_json(path):
    def unique(pairs):
        data = {}
        for key, value in pairs:
            if key in data:
                raise ValueError(f"{path.name}: duplicate JSON key {key!r}")
            data[key] = value
        return data

    def finite(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError(f"{path.name}: non-finite number")
        return value

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=unique,
        parse_float=finite,
        parse_constant=finite,
    )


def require_fields(data, fields, label):
    if not isinstance(data, dict):
        raise ValueError(f"{label}: expected an object")
    different = fields.symmetric_difference(data)
    if different:
        raise ValueError(f"{label}: missing or unexpected fields {sorted(different)}")


def utc_time(value, label):
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|\+00:00)", value
    ):
        raise ValueError(f"{label}: expected a UTC timestamp")
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def validate_identity(identity):
    for field, value in identity.items():
        if (
            not isinstance(value, str)
            or not value
            or value != value.strip()
            or not value.isprintable()
            or value.casefold()
            in {"unknown", "none", "null", "n/a", "pending", "missing", "-"}
        ):
            raise ValueError(f"invalid {field}")
        if field == "revision" or field.endswith("_sha256"):
            length = 40 if field == "revision" else 64
            if (
                len(value) != length
                or not re.fullmatch("[0-9a-f]+", value)
                or not int(value, 16)
            ):
                raise ValueError(f"invalid {field}")
        if field.endswith("version") and not re.fullmatch(
            r"[0-9][A-Za-z0-9.+_-]*", value
        ):
            raise ValueError(f"invalid {field}")
        if field in {"hardware", "device_id"} and value.casefold().split(":")[0] in {
            "cpu",
            "mock",
            "simulator",
            "synthetic",
            "meta",
        }:
            raise ValueError(f"invalid {field}")


def historical_checks(hygon):
    """Keep independent measurements separate. See native-host-release-review.md."""
    # #842, both retained-policy processes. Each has two synchronized medians.
    checks = {
        "nvidia": {
            "native-1": max(29.1835, 27.0522) <= 30,
            "native-2": max(28.7028, 26.7945) <= 30,
        },
        "metax": {"traversal": within_limit(14066.858, 11771.663)},
    }
    # November 19 post-rebase pairs, excluding the pooled summary.
    checks["enflame"] = {
        name: within_limit(p, vp) and within_limit(d, vd)
        for name, p, vp, d, vd in (
            ("initial", 73.272, 50.872, 66.354, 44.465),
            ("reverse", 63.188, 51.718, 56.935, 45.209),
        )
    }
    pairs = hygon["repeated_acceptance"]
    checks["hygon"] = {
        "summary": hygon.get("performance_passed") is True
        and pairs.get("all_independent_pairs_passed") is True,
    }
    for length, count in (("short", 6), ("long", 2)):
        ratios = pairs.get(f"worst_{length}_latency_ratios", {})
        for phase in ("prefill", "decode"):
            checks["hygon"][f"{length}-{phase}"] = pairs.get(
                f"{length}_pairs"
            ) == count and within_limit(ratios.get(phase), 1)
    return checks


def model_gaps(logits, positions):
    """Use the phase summaries from summarize_bf16_accuracy without importing Torch."""
    require_fields(
        logits,
        {"policy", "prefill", "decode", "comparisons", "passed_comparisons"},
        "logits",
    )
    gaps = []
    if logits["policy"] != "bf16-v2":
        gaps.append("logits policy")
    # One comparison for all prefill positions and one per decode step.
    for key in ("comparisons", "passed_comparisons"):
        if not count(logits[key]) or logits[key] != 1 + positions["decode"]:
            gaps.append(key)
    counts = {"positions", "passed_positions", "top1_matches"}
    for phase, expected in positions.items():
        result = logits[phase]
        require_fields(result, counts | {"relative_l2", "passed"}, phase)
        error = result["relative_l2"]
        if (
            result["passed"] is not True
            or type(error) not in (int, float)
            or not 0 <= error <= 0.02
            or any(not count(result[k]) or result[k] != expected for k in counts)
        ):
            gaps.append(f"{phase} logits")
    return gaps


def timing_gaps(vendor, pairs, pair_count):
    if not isinstance(pairs, list) or len(pairs) != pair_count:
        return ["pairs"]
    gaps = []
    for index, pair in enumerate(pairs):
        require_fields(pair, TIMINGS | ROUNDS, f"pair-{index}")
        if any(not count(pair[key]) or pair[key] < 2 for key in ROUNDS):
            gaps.append(f"pair-{index}-traversals")
        for phase in ("prefill", "decode"):
            value = pair[phase]
            baseline = pair[f"vendor_{phase}"]
            if vendor == "nvidia":
                passed = positive(baseline) and positive(value) and value <= 30
            else:
                passed = within_limit(value, baseline)
            if not passed:
                gaps.append(f"pair-{index}-{phase}")
    return gaps


def evidence_gaps(row, identity, positions, pair_count, now):
    """Compare one reviewed measurement with independently specified inputs."""
    fields = (
        RELEASE
        | BUILD
        | FLAGS
        | ZERO
        | {
            "vendor",
            "measured_at",
            "installed_wheel_sha256",
            "flaggems_launches",
            "vendor_launches",
            "total_launches",
            "warm_native_hits",
            "signatures",
            "reference",
            "logits",
            "pairs",
        }
    )
    require_fields(row, fields, row["vendor"])
    gaps = [key for key, expected in identity.items() if row[key] != expected]
    if row["installed_wheel_sha256"] != identity["wheel_sha256"]:
        gaps.append("installed_wheel_sha256")
    built = utc_time(identity["built_at"], "built_at")
    measured = utc_time(row["measured_at"], "measured_at")
    if not max(built, now - MAX_AGE) <= measured <= now:
        gaps.append("measured_at")
    reference = row["reference"]
    require_fields(reference, REFERENCE | {"measured_at"}, "vendor reference")
    if any(reference[key] != identity[key] for key in REFERENCE):
        gaps.append("vendor reference")
    if not now - MAX_AGE <= utc_time(reference["measured_at"], "reference time") <= now:
        gaps.append("vendor reference time")
    gaps.extend(model_gaps(row["logits"], positions))
    gaps.extend(key for key in sorted(FLAGS) if row[key] is not True)
    summary = row["signatures"]
    require_fields(
        summary,
        {
            "unique_signatures",
            "lowered_signatures",
            "fallback_signatures",
            "pending_signatures",
        },
        "signatures",
    )
    if (
        not count(summary["unique_signatures"])
        or not count(summary["lowered_signatures"])
        or summary["unique_signatures"] != summary["lowered_signatures"]
        or any(
            type(summary[k]) is not int or summary[k] != 0
            for k in ("fallback_signatures", "pending_signatures")
        )
    ):
        gaps.append("signatures")
    hits = row.get("flaggems_launches")
    if not count(hits):
        gaps.append("flaggems_launches")
    elif (
        type(row["vendor_launches"]) is not int
        or row["vendor_launches"] < 0
        or not count(row["total_launches"])
        or hits + row["vendor_launches"] != row["total_launches"]
    ):
        gaps.append("launch accounting")
    if not count(row["warm_native_hits"]):
        gaps.append("warm_native_hits")
    for key in sorted(ZERO):
        if type(row.get(key)) is not int or row[key] != 0:
            gaps.append(key)
    return gaps + timing_gaps(row["vendor"], row["pairs"], pair_count)


def candidate_gaps(candidate, evidence, vendors, now):
    """Require the exact Native Host scope and a separate all-lane CI result."""
    require_fields(
        candidate, RELEASE | {"parity_run_id", "vendors", "positions"}, "candidate"
    )
    common = {key: candidate[key] for key in sorted(RELEASE)}
    validate_identity(common)
    run_id = candidate["parity_run_id"]
    if not count(run_id):
        raise ValueError("invalid parity_run_id")
    positions = candidate["positions"]
    require_fields(positions, {"prefill", "decode"}, "expected positions")
    if not all(count(value) for value in positions.values()):
        raise ValueError("invalid expected positions")
    builds = candidate["vendors"]
    if not isinstance(builds, dict) or not builds:
        raise ValueError("expected a nonempty candidate vendor map")
    if set(builds) - set(vendors) or "drobotics" in builds:
        raise ValueError("unknown or graph-only candidate vendor")

    require_fields(evidence, {"parity", "rows"}, "evidence")
    parity = evidence["parity"]
    require_fields(
        parity, {"revision", "run_id", "completed_at", "conclusion", "lanes"}, "parity"
    )
    require_fields(parity["lanes"], PARITY_LANES, "parity lanes")
    gaps = []
    if (
        parity["revision"] != common["revision"]
        or type(parity["run_id"]) is not int
        or parity["run_id"] != run_id
    ):
        gaps.append("parity: revision or run_id mismatch")
    if not now - MAX_AGE <= utc_time(parity["completed_at"], "completed_at") <= now:
        gaps.append("parity: completed_at")
    if parity["conclusion"] != "success":
        gaps.append("PR hardware parity")
    for lane, status in parity["lanes"].items():
        if status != "success":
            gaps.append(f"parity: {lane}")

    rows = evidence["rows"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty evidence array")
    missing = set(builds)
    for row in rows:
        vendor = row.get("vendor") if isinstance(row, dict) else None
        if not isinstance(vendor, str) or vendor not in missing:
            raise ValueError("unexpected or duplicate evidence vendor")
        missing.remove(vendor)
        require_fields(builds[vendor], BUILD | {"pair_count"}, vendor)
        build = builds[vendor].copy()
        pair_count = build.pop("pair_count")
        if not count(pair_count):
            raise ValueError("invalid pair_count")
        validate_identity(build)
        if build["wheel_version"].partition("+")[0] != common["version"]:
            raise ValueError(f"{vendor}: wheel_version differs from release version")
        failures = evidence_gaps(row, common | build, positions, pair_count, now)
        if failures:
            gaps.append(f"{vendor}: " + ", ".join(failures))
    gaps.extend(f"{vendor}: missing evidence" for vendor in sorted(missing))
    return gaps


def replay(vendors):
    checks = historical_checks(json.loads(HYGON.read_text()))
    print("Historical performance only | current wheel unverified")
    for vendor in vendors:
        results = checks.get(vendor, {})
        failed = [name for name, passed in results.items() if not passed]
        status = "PASS" if results else "MISSING"
        if failed:
            status = "FAIL " + ", ".join(failed)
        print(f"{vendor}: {status}")
    return int(any(not checks.get(v) or not all(checks[v].values()) for v in vendors))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--replay", action="store_true", help="Historical measurements only"
    )
    mode.add_argument("--candidate", type=Path, help="Independent release manifest")
    parser.add_argument("--evidence", type=Path, help="Reviewed candidate measurements")
    args = parser.parse_args(argv)
    if bool(args.candidate) != bool(args.evidence):
        parser.error("--candidate and --evidence must be provided together")
    platforms = read_json(ROOT / "cmake/flagos_platforms.json")
    vendors = [item["vendor"] for item in platforms["accelerators"].values()]
    if args.replay:
        return replay(vendors)
    try:
        candidate = read_json(args.candidate)
        evidence = read_json(args.evidence)
        gaps = candidate_gaps(candidate, evidence, vendors, datetime.now(timezone.utc))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if gaps:
        print("HOLD", *gaps, sep="\n")
        return 1
    print(
        f"Candidate checks passed for {candidate['revision']} ({', '.join(sorted(candidate['vendors']))})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
