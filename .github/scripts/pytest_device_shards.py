# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Collect and retain pytest sessions executed on isolated devices."""

import json
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from merge_pytest_reports import read_pytest_session, validate_pytest_session

CACHE_DIRS = (
    "FLAGGEMS_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "XDG_CACHE_HOME",
    "TORCHINDUCTOR_CACHE_DIR",
)


def run_pytest(command, directory, environment):
    directory.mkdir(exist_ok=True)
    if report_dir := environment.get("FLAGCICD_REPORT_DIR"):
        groups = Path(report_dir) / "groups.json"
        if groups.is_file():
            # Native-host fixtures check the wheel receipt against this plan.
            (directory / "groups.json").symlink_to(groups.resolve())
    return subprocess.run(
        [*command, "-o", f"cache_dir={directory / 'cache'}"],
        env={**environment, "FLAGCICD_REPORT_DIR": str(directory)},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        check=False,
    )


def collect_nodeids(command, directory, environment):
    result = run_pytest(
        [*command, "--collect-only", "-q"],
        directory,
        {**environment, "FLAGCICD_COVERAGE_DIR": ""},
    )
    if result.returncode:
        print(result.stdout, end="", flush=True)
        return None
    (marker,) = directory.glob("pytest-*.pending")
    nodeids = json.loads(marker.read_text())["selected_nodeids"]
    if not nodeids or len(set(nodeids)) != len(nodeids):
        raise ValueError("Missing or duplicate test IDs in the pytest collection")
    return nodeids


def nodeids_by_file(nodeids):
    files = defaultdict(set)
    for nodeid in nodeids:
        files[nodeid.split("::", 1)[0]].add(nodeid)
    return files


def verify_and_retain(result, shard, report_directory, expected, label):
    print(f"===== {label}, exit {result.returncode} =====")
    print(result.stdout, end="", flush=True)
    markers = list(shard.glob("pytest-*.pending"))
    try:
        if result.returncode or len(markers) != 1:
            raise ValueError("Worker failed or its pytest session is missing")
        session = {}
        read_pytest_session(markers[0], session)
        validate_pytest_session(session)
        if set(session["selected_nodeids"]) != expected:
            raise ValueError("Worker did not execute its assigned inventory")
        return True
    except (OSError, TypeError, ValueError, KeyError) as error:
        print(f"{label} failed ({error})", flush=True)
        return False
    finally:
        for marker in markers:
            report = marker.with_suffix(".json")
            if report.is_file():
                shutil.move(report, report_directory / report.name)
            shutil.move(marker, report_directory / marker.name)


def run_workers(
    command,
    report_directory,
    environment,
    root,
    workers,
    *,
    platform,
    visibility,
    work_dirs=(),
):
    if not workers:
        return 0
    print(f"Running {platform} pytest on device masks {list(workers)}", flush=True)
    passed = True
    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        jobs = {}
        for mask, (args, expected) in workers.items():
            # CANN work paths require filesystem-safe characters.
            shard = root / mask.replace(",", "-")
            worker_env = {**environment, visibility: mask}
            worker_env.update({name: str(shard / name) for name in CACHE_DIRS})
            for name in work_dirs:
                directory = shard / name
                directory.mkdir(parents=True)
                worker_env[name] = str(directory)
            invocation = [*command[:3], *args, *command[4:]]
            job = pool.submit(run_pytest, invocation, shard, worker_env)
            jobs[job] = (mask, shard, expected)
        for job in as_completed(jobs):
            mask, shard, expected = jobs[job]
            if not verify_and_retain(
                job.result(),
                shard,
                report_directory,
                expected,
                f"{platform} pytest device {mask}",
            ):
                passed = False
    return 0 if passed else 1
