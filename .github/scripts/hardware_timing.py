# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Report elapsed runner wait and hardware execution for a GitHub CI run."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess


LANE_JOB = re.compile(
    r"^(?:Platform pipeline|platforms) \(([a-z0-9-]+)\) / Build and test \("
)
ACTIVE = {"queued", "pending", "requested", "waiting", "in_progress"}
CONCLUSIONS = {
    "success",
    "failure",
    "cancelled",
    "skipped",
    "timed_out",
    "action_required",
    "neutral",
    "stale",
    "startup_failure",
}
PHASES = ("wheelhouse", "setup", "wheel", "integration", "native_host", "evidence")


def list_jobs(repository, run_id, *, attempt=None):
    path = f"repos/{repository}/actions/runs/{run_id}"
    if attempt is not None:
        path += f"/attempts/{attempt}"
    command = [
        "gh",
        "api",
        "--paginate",
        "--jq",
        ".jobs[]",
        f"{path}/jobs?per_page=100",
    ]
    output = subprocess.check_output(command, text=True, timeout=30)
    return [json.loads(line) for line in output.splitlines() if line.strip()]


def timestamp(value):
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return stamp.timestamp() if stamp.tzinfo else None
    except (ValueError, OverflowError):
        return None


def seconds(start, end):
    if start is not None and end is not None and end >= start:
        return round(end - start)
    return None


def runner_log_times(path):
    start = end = None
    cleanup_seen = False
    try:
        with path.open(encoding="utf-8-sig", errors="replace") as stream:
            for line in stream:
                raw, _, message = line.partition(" ")
                stamp = timestamp(raw)
                if stamp is None:
                    continue
                if start is None:
                    start = stamp
                cleanup_seen |= message.startswith("Cleaning up orphan processes")
                if cleanup_seen:
                    end = stamp
    except FileNotFoundError:
        pass
    return start, end


def phase_for_step(name):
    if name == "Receive verified published wheels":
        return "wheelhouse"
    if name.startswith("Prepare ") and name.endswith(" build environment"):
        return "setup"
    if name == "Build wheel":
        return "wheel"
    if name.startswith("Run ") and name.endswith(" integration tests"):
        return "integration"
    if name in (
        "Retain native-host build and conformance evidence",
        "Retain native-host diagnostics",
    ):
        return "evidence"
    return None


def native_host_time(child, integration_start, integration_end):
    if integration_start is None or integration_end is None:
        return None
    execution = child.get("evidence", {}).get("execution", {})
    for group in execution.get("groups", []):
        if group.get("group_id") == "native_host_build":
            start, end = group.get("started_at"), group.get("finished_at")
            if (
                type(start) in (int, float)
                and type(end) in (int, float)
                and integration_start <= start <= end < integration_end + 1
            ):
                return round(end - start)
    return None


def hardware_timings(jobs, *, children=(), now=None, runner_logs=None):
    if now is None:
        now = datetime.now(timezone.utc).timestamp()
    reports = {
        (child["platform"]["name"], str(child.get("execution_attempt"))): child
        for child in children
    }
    latest = {}
    for job in jobs:
        match = LANE_JOB.match(job.get("name", ""))
        job_id, attempt = job.get("id"), job.get("run_attempt")
        if not match or type(job_id) is not int or type(attempt) is not int:
            continue
        lane = match.group(1)
        other = latest.get(lane)
        if other is None or (attempt, job_id) > (other["run_attempt"], other["id"]):
            latest[lane] = job

    rows = []
    for lane, job in sorted(latest.items()):
        created = timestamp(job.get("created_at"))
        completed = timestamp(job.get("completed_at"))
        assigned = bool(job.get("runner_id") or job.get("runner_name"))
        allocated = timestamp(job.get("started_at")) if assigned else None
        setup = finished = integration_start = integration_end = None
        phases = dict.fromkeys(PHASES)
        for step in job.get("steps") or ():
            if step.get("conclusion") == "skipped":
                continue
            name = step.get("name", "")
            start, end = (
                timestamp(step.get("started_at")),
                timestamp(step.get("completed_at")),
            )
            if name == "Set up job" and assigned:
                setup = start
            if name == "Complete job" and assigned:
                finished = end
            phase = phase_for_step(name)
            span = seconds(start, end)
            if phase == "integration":
                integration_start, integration_end = start, end
            if phase and span is not None:
                phases[phase] = (phases[phase] or 0) + span
        child = reports.get((lane, str(job["run_attempt"])), {})
        phases["native_host"] = native_host_time(
            child, integration_start, integration_end
        )
        state = job.get("conclusion") or job.get("status")
        if assigned and completed is not None and finished is None and runner_logs:
            log_start, log_end = runner_log_times(runner_logs / f"{job['id']}.log")
            if seconds(log_start, log_end) is not None:
                setup, finished = log_start, log_end
        unassigned = None
        if not assigned and state in ACTIVE | {"cancelled", "timed_out"}:
            unassigned = seconds(created, completed if state not in ACTIVE else now)
        rows.append(
            {
                "lane": lane,
                "job_id": job["id"],
                "attempt": job["run_attempt"],
                "state": state if state in ACTIVE | CONCLUSIONS else "unknown",
                "runner_assigned": assigned,
                "queue_seconds": seconds(created, allocated),
                "unassigned_seconds": unassigned,
                "job_elapsed_seconds": seconds(allocated, completed),
                "execution_seconds": seconds(setup, finished),
                "completion_delay_seconds": seconds(finished, completed),
                "running_seconds": (
                    seconds(setup, now)
                    if state in ACTIVE and finished is None
                    else None
                ),
                "phases_seconds": phases,
            }
        )
    return rows


def duration(span):
    if span is None:
        return "—"
    hours, remainder = divmod(span, 3600)
    minutes, seconds = divmod(remainder, 60)
    prefix = f"{hours}h " if hours else ""
    return f"{prefix}{minutes}m {seconds:02d}s"


def markdown(rows):
    lines = [
        "### Hardware CI timing",
        "",
        "| Lane | Attempt | Result | Runner wait | Runner time | Completion delay | Wheelhouse | Build env | Wheel | Integration | Native Host | Evidence |",
        "| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        wait = duration(row["queue_seconds"])
        if row["unassigned_seconds"] is not None:
            wait = duration(row["unassigned_seconds"]) + " unassigned"
        elif (
            row["runner_assigned"]
            and row["queue_seconds"] is None
            and row["state"] in ACTIVE
        ):
            wait = "Assigned, time unavailable"
        execution = duration(row["execution_seconds"])
        if row["running_seconds"] is not None:
            execution = duration(row["running_seconds"]) + " so far"
        cells = [
            row["lane"],
            str(row["attempt"]),
            row["state"],
            wait,
            execution,
            duration(row["completion_delay_seconds"]),
            *(duration(row["phases_seconds"][phase]) for phase in PHASES),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        (
            "",
            "Runner wait ends at GitHub's allocation timestamp. Runner time ends "
            "with runner cleanup. Completion delay ends at GitHub's job record. "
            "Native Host is part of the integration interval and may overlap tests.",
        )
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--attempt", type=int)
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--runner-logs", type=Path, metavar="DIR", help="read local JOB_ID.log files"
    )
    args = parser.parse_args()
    try:
        rows = hardware_timings(
            list_jobs(args.repo, args.run, attempt=args.attempt),
            runner_logs=args.runner_logs,
        )
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Could not measure workflow jobs ({error}).\n")
    print(json.dumps(rows, indent=2) if args.json else markdown(rows))


if __name__ == "__main__":
    main()
