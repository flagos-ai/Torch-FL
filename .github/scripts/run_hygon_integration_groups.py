# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Schedule the Hygon integration plan on eight verified devices."""

import shutil
import tempfile
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from pathlib import Path

from run_hygon_flaggems_shards import COMMON_PARTITIONS, verified_devices


# Keep logical indices and peer topology visible for the multi-device contracts.
STARTUP = ("environment", "multi_device_contracts")
BUILD = "native_host_build"

# These groups share a worker only when they can reuse its device and caches.
# Both the vendor/RNG selection and the per-file unit suite exercise device 1.
ORDINARY = (
    ((0, 1), ("vendor_ops", "rng")),
    ((2, 3), ("unit_tests_per_file",)),
    ((4,), ("runtime_conformance",)),
    ((5,), ("portable_top_level_contracts", "factory_ops")),
    ((6,), ("reference_ops", "soft_lowp_matrix", "flaggems_conformance")),
    (
        (7,),
        (
            "autoload_contract",
            "profiler_contract",
            "profiler_parity",
            "amp_contract",
            "math_bits_contract",
            "native_comm_bridge",
        ),
    ),
)
# The main-ops group has the longer critical path. Run both groups on four
# devices each so the main-ops shards share work more evenly.
FLAGGEMS = (
    ((0, 1, 2, 3), ("flaggems_ops",)),
    ((4, 5, 6, 7), ("flaggems_python_override",)),
)
NATIVE = (
    ((0, 1, 2, 3, 4), ("common_regression",)),
    ((5, 6), ("native_source_hosts_hygon",)),
    ((7,), ("eager_ops_regression",)),
)
GROUP_IDS = {*STARTUP, BUILD}
GROUP_IDS.update(
    group for _, groups in (*ORDINARY, *FLAGGEMS, *NATIVE) for group in groups
)


def run_hygon_groups(records, environment, workdir, run_group):
    """Return false when this plan or host needs the previous scheduling."""
    positions = {record["group_id"]: index for index, record in enumerate(records)}
    if not workdir or not environment.get("FLAGCICD_REPORT_DIR"):
        return False
    if positions.keys() != GROUP_IDS or len(positions) != len(records):
        return False
    if any(
        {"HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"}
        & record["environment"].keys()
        for record in records
    ):
        return False

    concurrent_flaggems = environment.get("FLAGCICD_HYGON_FLAGGEMS_WORKERS") == "8"
    partitions = {slots for slots, _ in (*ORDINARY, *NATIVE)}
    if concurrent_flaggems:
        partitions.update(slots for slots, _ in FLAGGEMS)
    partitions.update(COMMON_PARTITIONS)
    devices = verified_devices(environment, 8, partitions=partitions)
    if len(devices) != 8:
        print("Hygon parallel regression requires eight verified devices", flush=True)
        return False

    cancel = threading.Event()
    failures = []
    failure_lock = threading.Lock()

    def stop_on_failure(function, *args):
        try:
            return function(*args)
        except CancelledError:
            raise
        except BaseException as error:
            with failure_lock:
                if not failures:
                    failures.append(error)
            cancel.set()
            raise

    temporary = tempfile.TemporaryDirectory(
        prefix="flagcicd-hygon-groups-", dir=environment.get("RUNNER_TEMP")
    )
    with temporary as scratch, ThreadPoolExecutor(
        max_workers=len(ORDINARY) + 1
    ) as pool:
        # Triton publishes cache files atomically. Reuse the compiled kernels
        # while each worker keeps its own autotuning and Inductor caches.
        triton_environment = {
            "TRITON_CACHE_DIR": environment.get("TRITON_CACHE_DIR")
            or str(Path(scratch) / "triton")
        }

        def run_worker(phase, slots, groups):
            mask = ",".join(str(devices[slot]) for slot in slots)
            root = Path(scratch) / phase / mask
            root.mkdir(parents=True)
            test_root = shutil.copytree(workdir, root / "work", symlinks=True)
            worker_env = {
                "HIP_VISIBLE_DEVICES": mask,
                "FLAGGEMS_CACHE_DIR": str(root / "flaggems"),
                **triton_environment,
                "XDG_CACHE_HOME": str(root / "cache"),
                "TORCHINDUCTOR_CACHE_DIR": str(root / "inductor"),
            }
            for group in groups:
                if cancel.is_set():
                    raise CancelledError("the concurrent integration group stopped")
                run_group(
                    positions[group],
                    cancel,
                    extra_environment=worker_env,
                    group_workdir=test_root,
                )

        def run_parallel(phase, schedule):
            jobs = [
                pool.submit(stop_on_failure, run_worker, phase, slots, groups)
                for slots, groups in schedule
            ]
            for job in as_completed(jobs):
                job.result()

        def run_flaggems_partition(slots, groups):
            # Each FlagGems group waits only for regressions on its own devices.
            run_parallel(
                "ordinary",
                (
                    (worker_slots, worker_groups)
                    for worker_slots, worker_groups in ORDINARY
                    if all(slot in slots for slot in worker_slots)
                ),
            )
            run_worker("flaggems", slots, groups)

        try:
            wheel = None
            if environment.get("FLAGCICD_NATIVE_HOST_DEFAULT") == "1":
                run_group(positions[BUILD], cancel)
            else:
                wheel = pool.submit(
                    stop_on_failure, run_group, positions[BUILD], cancel
                )
            for group in STARTUP:
                run_group(
                    positions[group], cancel, extra_environment=triton_environment
                )
            if concurrent_flaggems:
                with ThreadPoolExecutor(max_workers=len(FLAGGEMS)) as flaggems_pool:
                    jobs = [
                        flaggems_pool.submit(
                            stop_on_failure, run_flaggems_partition, slots, groups
                        )
                        for slots, groups in FLAGGEMS
                    ]
                    for job in as_completed(jobs):
                        job.result()
            else:
                run_parallel("ordinary", ORDINARY)
                for _, (group,) in FLAGGEMS:
                    run_group(
                        positions[group], cancel, extra_environment=triton_environment
                    )
            if wheel is not None:
                wheel.result()
            run_parallel("native", NATIVE)
        except CancelledError:
            if failures:
                raise failures[0]
            raise
        finally:
            cancel.set()
    return True
