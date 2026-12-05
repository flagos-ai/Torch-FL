# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Overlap the independent Ascend regression groups on verified device pairs."""

import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Event

from pytest_device_shards import CACHE_DIRS
from run_ascend_vendor_shards import AFFINITY_KEYS, VISIBILITY, verified_masks


# The Native Host and common groups exercise the second device.
REGRESSION_BATCH = (
    ("portable_top_level_contracts",),
    ("flaggems_python_override",),
    ("flaggems_ops",),
    ("common_regression", "native_source_hosts"),
)
REGRESSION_GROUPS = {group for worker in REGRESSION_BATCH for group in worker}

# Keep RNG's device-wide generator checks and the profiler on the full
# topology. These groups can run together after the vendor shards release it.
CONFORMANCE_BATCH = (
    ("runtime_conformance",),
    ("flaggems_conformance", "math_bits_contract"),
    ("factory_ops", "eager_ops_regression"),
    ("amp_contract",),
)


def run_ascend_groups(records, environment, workdir, run_group):
    """Return false when the original serial schedule is needed."""
    positions = {record["group_id"]: index for index, record in enumerate(records)}
    startup = ("environment", "native_host_build")
    if (
        not workdir
        or not environment.get("FLAGCICD_REPORT_DIR")
        or len(positions) != len(records)
        or not REGRESSION_GROUPS.union(startup).issubset(positions)
        or any(key in row["environment"] for row in records for key in AFFINITY_KEYS)
    ):
        return False
    masks = verified_masks(environment, check_runtime=True, workdir=workdir)
    if len(masks) != len(REGRESSION_BATCH):
        return False

    # The startup and installed-wheel checks see the full topology.
    for group in startup:
        run_group(positions[group])

    batches = {}
    scheduled = set(startup)
    for batch in (REGRESSION_BATCH, CONFORMANCE_BATCH):
        groups = {group for worker in batch for group in worker}
        if groups <= positions.keys():
            batches[min(positions[group] for group in groups)] = batch
            scheduled.update(groups)

    for index, record in enumerate(records):
        if batch := batches.get(index):
            run_parallel_groups(
                environment, workdir, positions, masks, batch, run_group
            )
        elif record["group_id"] not in scheduled:
            run_group(index)
    return True


def run_parallel_groups(environment, workdir, positions, masks, batch, run_group):
    cancel = Event()
    with tempfile.TemporaryDirectory(
        prefix="flagcicd-ascend-groups-", dir=environment.get("RUNNER_TEMP")
    ) as temporary, ThreadPoolExecutor(max_workers=len(masks)) as pool:

        def run_worker(mask, groups):
            root = Path(temporary) / mask.replace(",", "-")
            root.mkdir()
            test_root = shutil.copytree(workdir, root / "work", symlinks=True)
            paths = {name: str(root / name) for name in CACHE_DIRS}
            work_path = root / "cann"
            work_path.mkdir()
            worker_environment = {
                **paths,
                VISIBILITY: mask,
                "ASCEND_WORK_PATH": str(work_path),
            }
            for group in groups:
                if cancel.is_set():
                    return
                run_group(
                    positions[group],
                    cancel,
                    extra_environment=worker_environment,
                    group_workdir=test_root,
                )

        jobs = [
            pool.submit(run_worker, mask, groups)
            for mask, groups in zip(masks, batch, strict=True)
        ]
        try:
            for job in as_completed(jobs):
                job.result()
        except BaseException:
            cancel.set()
            raise
