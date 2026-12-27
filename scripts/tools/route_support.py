# SPDX-License-Identifier: Apache-2.0
"""Report one cohort of shared dispatcher calls from JSON on stdin.

Set FLAGOS_ROUTE_STATS=1 before importing torch_fl. Clear counters with
torch.ops.flagos.route_stats(True), run one isolated case, synchronize, then
save torch.ops.flagos.route_stats(True) as stats. Compare to the reference
outside the interval. Use one process per device and keep cohorts separate.

Each case has an id, overload, dtype, layout, stats and optional target (an
exact event key) and reference_passed (boolean). Without a trace, supply a
prior state of configured, registered, untested or not revalidated. The raw
cases are retained in evidence. See test_route_support.py for a complete run.

Counts are host events, including nested dispatch. They do not prove device
completion, kernel internals or correctness. Only an isolated target call
with reference evidence can validate that case. Overload totals count the
selected overloads once, regardless of repetition or number of profiles.
"""

from collections import Counter, defaultdict
from datetime import date
import json
from pathlib import Path
import sys


def _backends():
    path = Path(__file__).resolve().parents[2] / "cmake/flagos_platforms.json"
    table = json.loads(path.read_text())
    vendors = {row["vendor"] for row in table["accelerators"].values()}
    return vendors | (set(table["kernel_set_names"].values()) - {"vendor"})


BACKENDS = _backends()
# Dispatcher::VendorSlot only considers these slots for a rejected Python
# input. The remaining vendor precision entries require a dtype override.
DTYPE_VENDORS = {
    "ascend",
    "mthreads",
    "metax",
    "enflame",
    "kunlunxin",
    "iluvatar",
    "tsingmicro",
    "apple",
}
BLOCKED = {"cpu_fallback_disallowed", "device_check", "graph_capture"}


def _possible(requested, effective, reason):
    if requested == "unregistered":
        return (effective == "cpu_fallback" and reason == "unregistered") or (
            effective == "none" and reason in BLOCKED
        )
    if requested not in BACKENDS and requested != "none":
        return False
    if effective in {"wrapper_fallback", "none"}:
        if requested == "none":
            return reason == "configured_none"
        if reason == "forced_backend_missing":
            return effective == "none" and requested != "tileops"
        return reason in {"kernel_missing", "kernel_set_missing"}

    # D-Robotics registers outside the shared dispatcher.
    if effective not in BACKENDS or effective == "drobotics":
        return False
    if reason == "dtype_override":
        return True
    if reason in {"direct", "dtype_slot_missing"}:
        return requested == effective
    if reason == "optional_slot_missing":
        return (requested, effective) in {
            ("flaggems_cpp", "flaggems"),
            ("flaggems", "flaggems_cpp"),
            ("tileops", "flaggems_cpp"),
        }
    # ResolveFn checks inputs only after selecting Python, directly or as
    # the sole alternative to a missing C++ slot.
    if requested not in {"flaggems", "flaggems_cpp"}:
        return False
    if reason == "no_vendor_slot":
        return effective == "flaggems"
    return reason == "dtype_rejected" and effective in DTYPE_VENDORS


def _event(key):
    op, requested, effective, reason, outcome = key.split("|")
    if not op.strip() or op != op.strip() or outcome not in {"error", "returned"}:
        raise ValueError(f"invalid route event {key}")
    if not _possible(requested, effective, reason) or (
        effective == "none" and outcome != "error"
    ):
        raise ValueError(f"inconsistent route event {key}")
    return op, effective, reason, outcome


def _require_text(record, *fields):
    for field in fields:
        value = record.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"missing {field}")


PROVENANCE = (
    "revision",
    "hardware",
    "date",
    "route_hash",
    "harness_version",
    "sdk",
    "dependencies",
    "config_hash",
    "harness_hash",
)


def _state(case, events):
    prior = case.get("prior", "untested")
    if prior not in {"configured", "registered", "untested", "not revalidated"}:
        raise ValueError("invalid prior state")
    target = case.get("target")
    if target is not None and target not in events:
        raise ValueError("target must name the selected overload in the snapshot")
    passed = case.get("reference_passed")
    if passed is not None and type(passed) is not bool:
        raise ValueError("expected boolean reference_passed")
    if not events:
        return prior
    if target is None and len(events) > 1:
        return "ambiguous"
    _, effective, _, outcome = events[target or next(iter(events))]
    if outcome == "error":
        return "error"
    if effective in {"cpu_fallback", "wrapper_fallback"}:
        return effective
    if target and case["stats"] == {target: 1} and passed is not None:
        return "validated" if passed else "failed"
    return "executed"


def summarize(run):
    _require_text(run, *PROVENANCE)
    date.fromisoformat(run["date"])
    if not isinstance(run.get("cases"), list):
        raise ValueError("expected a list of cases")
    totals = Counter()
    by_route = defaultdict(Counter)
    by_reason = Counter()
    rows = []
    seen = set()
    states = defaultdict(set)
    for case in run["cases"]:
        _require_text(case, "id", "overload", "dtype", "layout")
        name, op = case["id"], case["overload"]
        if name in seen:
            raise ValueError("duplicate case id")
        seen.add(name)
        stats = case.get("stats")
        if not isinstance(stats, dict):
            raise ValueError("expected route_stats snapshot")
        if any(case.get(k, run[k]) != run[k] for k in PROVENANCE):
            raise ValueError("case belongs to a different cohort")
        events = {}
        for key, count in sorted(stats.items()):
            event = _event(key)
            observed, effective, reason, outcome = event
            if type(count) is not int or count < 1:
                raise ValueError("invalid route count")
            totals[key] += count
            by_route[effective][outcome] += count
            by_reason[reason] += count
            if observed == op:
                events[key] = event
        state = _state(case, events)
        states[op].add(state)
        rows.append(
            {"case": name, "overload": op, "target": case.get("target"), "state": state}
        )
    return {
        "evidence": run,
        "rows": rows,
        "counts": dict(totals),
        "by_route": dict(by_route),
        "by_reason": dict(by_reason),
        "case_states": dict(Counter(row["state"] for row in rows)),
        "overloads": {
            "selected": len(states),
            "all_cases_validated": sum(s == {"validated"} for s in states.values()),
        },
    }


if __name__ == "__main__":
    try:
        print(json.dumps(summarize(json.load(sys.stdin)), sort_keys=True, indent=2))
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        sys.exit(f"invalid route evidence: {error}")
