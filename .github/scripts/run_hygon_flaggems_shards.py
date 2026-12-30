# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Run FlagGems and common regression pytest shards on Hygon."""

import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from merge_pytest_reports import read_pytest_session, validate_pytest_session


# Keep the parent mask for the file that includes multinomial on flagos:1.
FULL_VISIBILITY_FILES = {"tests/integration/ops/test_rng_dispatch.py"}
COMMON_PARTITIONS = ((0, 1), (2,), (3, 4))
SDPA_FILE = "tests/integration/ops/test_dcu_flaggems_sdpa.py"
SDPA_OFF_SWITCH = (
    f"{SDPA_FILE}::TestDcuFlaggemsSdpaRoute::test_off_switch_uses_the_aten_composite"
)


def hip_bus_ids():
    hip = ctypes.CDLL("libamdhip64.so")
    count = ctypes.c_int()
    if hip.hipGetDeviceCount(ctypes.byref(count)) != 0:
        raise RuntimeError("Could not count visible HIP devices")
    buses = []
    for device in range(count.value):
        bus = ctypes.create_string_buffer(64)
        if hip.hipDeviceGetPCIBusId(bus, len(bus), device) != 0 or not bus.value:
            raise RuntimeError(f"Could not identify HIP device {device}")
        buses.append(bus.value.decode())
    return buses


def verified_devices(environment, limit, *, partitions=()):
    # Respect a pre-existing CUDA or HIP visibility mask. Checking the PCI
    # identities also covers a host that presents more than one logical device
    # per card or renumbers devices through an existing ROCr mask.
    if any(
        name in environment for name in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
    ):
        return []
    try:
        buses = hip_bus_ids()
        devices = [
            index for index, bus in enumerate(buses) if buses.index(bus) == index
        ][:limit]
        if any(max(partition) >= len(devices) for partition in partitions):
            return []
        masks = {(device,) for device in devices}
        masks.update(tuple(devices[index] for index in part) for part in partitions)
        for mask in sorted(masks):
            output = subprocess.check_output(
                [sys.executable, __file__, "--hip-bus-ids"],
                env={**environment, "HIP_VISIBLE_DEVICES": ",".join(map(str, mask))},
                text=True,
                timeout=15,
            )
            if json.loads(output) != [buses[device] for device in mask]:
                return []
        return devices
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
        print(f"Could not verify Hygon device isolation ({error})", flush=True)
        return []


def tests_by_device(selections, devices):
    assignments = {device: [] for device in devices[: len(selections)]}
    loads = dict.fromkeys(assignments, 0)
    # One unit is about 30 seconds. Main measured nine minutes for the SDPA
    # route, two and a half for its off-switch and one for the NLL loss file.
    heavier_tests = {
        SDPA_FILE: 18,
        SDPA_OFF_SWITCH: 5,
        "tests/integration/ops/test_nll_loss_dispatch.py": 2,
    }
    weights = {name: heavier_tests.get(name, 1) for name in selections}
    for name in sorted(selections, key=lambda path: (-weights[path], path)):
        device = min(loads, key=loads.__getitem__)
        assignments[device].append(name)
        loads[device] += weights[name]
    # Preserve the file ordering pytest used for the original directory sweep.
    return {device: sorted(paths) for device, paths in assignments.items()}


def run_pytest(command, directory, environment):
    directory.mkdir()
    if report_dir := environment.get("FLAGCICD_REPORT_DIR"):
        groups = Path(report_dir) / "groups.json"
        if groups.is_file():
            # The common native-host fixtures check the wheel receipt against
            # the current plan, even though pytest writes reports in this shard.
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


def verify_and_retain(result, shard, directory, expected, device):
    print(f"===== Hygon pytest {device}, exit {result.returncode} =====")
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
        print(f"Hygon pytest {device} failed ({error})", flush=True)
        return False
    finally:
        for marker in markers:
            report = marker.with_suffix(".json")
            if report.is_file():
                shutil.move(report, directory / report.name)
            shutil.move(marker, directory / marker.name)


def common_assignments(files, devices):
    """Give the lengthy transfer and reduction files dedicated workers."""
    transfer = "tests/integration/common/test_transfer.py"
    reductions = "tests/integration/common/test_reductions.py"
    groups = (
        [transfer] if transfer in files else [],
        [reductions] if reductions in files else [],
        sorted(files.keys() - {transfer, reductions}),
    )
    return {
        tuple(devices[index] for index in slots): paths
        for slots, paths in zip(COMMON_PARTITIONS, groups, strict=True)
        if paths
    }


def run_shards(command, directory, environment, devices):
    with tempfile.TemporaryDirectory(
        prefix="flagcicd-hygon-", dir=environment.get("RUNNER_TEMP")
    ) as work:
        root = Path(work)
        environment = {
            **environment,
            "TRITON_CACHE_DIR": environment.get("TRITON_CACHE_DIR")
            or str(root / "triton"),
        }
        collection = root / "collection"
        collector = run_pytest(
            [*command, "--collect-only", "-q"],
            collection,
            {**environment, "FLAGCICD_COVERAGE_DIR": ""},
        )
        if collector.returncode:
            print(collector.stdout, end="")
            return 1
        (collection_marker,) = collection.glob("pytest-*.pending")
        nodeids = json.loads(collection_marker.read_text())["selected_nodeids"]
        if not nodeids or len(set(nodeids)) != len(nodeids):
            raise ValueError("Missing or duplicate test IDs in the Hygon collection")

        expected_by_file = defaultdict(set)
        for nodeid in nodeids:
            expected_by_file[nodeid.split("::", 1)[0]].add(nodeid)
        full_files = sorted(FULL_VISIBILITY_FILES & expected_by_file.keys())
        if full_files:
            shard = root / "full-visibility"
            full_command = [*command[:3], *full_files, *command[4:]]
            result = run_pytest(full_command, shard, environment)
            expected = set().union(*(expected_by_file.pop(name) for name in full_files))
            if not verify_and_retain(
                result, shard, directory, expected, "full visibility"
            ):
                return 1

        selectors = {name: [name] for name in expected_by_file}
        if command[3] == "tests/integration/common":
            assignments = common_assignments(expected_by_file, devices)
        else:
            # The route and off-switch checks start independent interpreters.
            # Give each one an exact selection on a different device.
            sdpa_cases = expected_by_file.get(SDPA_FILE, set())
            if len(sdpa_cases) > 1 and SDPA_OFF_SWITCH in sdpa_cases:
                sdpa_cases.remove(SDPA_OFF_SWITCH)
                expected_by_file[SDPA_OFF_SWITCH] = {SDPA_OFF_SWITCH}
                selectors[SDPA_FILE] = [
                    nodeid for nodeid in nodeids if nodeid in sdpa_cases
                ]
                selectors[SDPA_OFF_SWITCH] = [SDPA_OFF_SWITCH]
            assignments = {
                (device,): files
                for device, files in tests_by_device(expected_by_file, devices).items()
            }
        if not assignments:
            return 0
        masks = [",".join(map(str, mask)) for mask in assignments]
        print(f"Running Hygon pytest on device masks {masks}", flush=True)
        passed = True
        with ThreadPoolExecutor(max_workers=len(assignments)) as pool:
            jobs = {}
            for mask, files in zip(masks, assignments.values(), strict=True):
                shard = root / mask
                worker_env = {**environment, "HIP_VISIBLE_DEVICES": mask}
                for name in (
                    "FLAGGEMS_CACHE_DIR",
                    "XDG_CACHE_HOME",
                    "TORCHINDUCTOR_CACHE_DIR",
                ):
                    worker_env[name] = str(shard / name)
                args = [arg for name in files for arg in selectors[name]]
                test_command = [*command[:3], *args, *command[4:]]
                future = pool.submit(run_pytest, test_command, shard, worker_env)
                jobs[future] = (mask, files, shard)

            for job in as_completed(jobs):
                device, files, shard = jobs[job]
                result = job.result()
                expected = set().union(*(expected_by_file[name] for name in files))
                if not verify_and_retain(
                    result, shard, directory, expected, f"device {device}"
                ):
                    passed = False
        return 0 if passed else 1


def allocated_devices(environment):
    mask = environment.get("HIP_VISIBLE_DEVICES", "").split(",")
    if not all(value.isascii() and value.isdecimal() for value in mask):
        raise SystemExit("Invalid Hygon integration device allocation")
    devices = [int(value) for value in mask]
    if len(set(devices)) != len(devices):
        raise SystemExit("Duplicate Hygon integration device allocation")
    return devices


def main(command):
    if command == ["--hip-bus-ids"]:
        print(json.dumps(hip_bus_ids()))
        return 0
    environment = os.environ.copy()
    report_directory = environment.get("FLAGCICD_REPORT_DIR")
    use_allocated = command[:1] == ["--use-allocated-devices"]
    if use_allocated:
        command = command[1:]
    if command[:4] == ["python", "-m", "pytest", "tests/integration/common"]:
        devices = allocated_devices(environment)
        if len(devices) != 5:
            raise SystemExit("Hygon common shards require five assigned devices")
        if not report_directory:
            raise SystemExit("Hygon common shards require pytest reporting")
        return run_shards(command, Path(report_directory), environment, devices)
    if command[:4] != ["python", "-m", "pytest", "tests/integration/ops/"]:
        raise SystemExit(
            "Hygon FlagGems sharding expects one pytest ops directory sweep"
        )
    limit = int(environment["FLAGCICD_HYGON_FLAGGEMS_WORKERS"])
    if not 2 <= limit <= 8:
        raise SystemExit("Hygon FlagGems sharding supports two to eight workers")
    if use_allocated:
        # The scheduler verified the parent mask and every individual device.
        devices = allocated_devices(environment)
        if not report_directory or not 2 <= len(devices) <= limit:
            raise SystemExit(
                "Hygon FlagGems shards require a valid device allocation and pytest reporting"
            )
        return run_shards(command, Path(report_directory), environment, devices)

    devices = verified_devices(environment, limit) if report_directory else []
    if len(devices) < 2:
        print(
            "Running the Hygon suite serially without verified distinct devices",
            flush=True,
        )
        os.execvpe(command[0], command, environment)
    return run_shards(command, Path(report_directory), environment, devices)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
