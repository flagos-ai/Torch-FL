# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Run independent MetaX integration groups on verified device pairs."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Event


STARTUP = ("environment", "autoload_contract", "multi_device_contracts")
WHEEL_RECEIPT = "native_host_build"
GROUPS = (
    *STARTUP,
    "portable_top_level_contracts",
    "vendor_ops",
    "reference_ops",
    "flaggems_ops",
    "flaggems_python_override",
    "rng",
    "factory_ops",
    "soft_lowp_matrix",
    "amp_contract",
    "math_bits_contract",
    "profiler_contract",
    "torch_compile",
    "iluvatar_reduction_contract",
    "runtime_conformance",
    "flaggems_conformance",
    WHEEL_RECEIPT,
    "common_regression",
    "eager_ops_regression",
    "native_source_hosts_metax",
)
PARALLEL = (
    ("portable_top_level_contracts", "reference_ops"),
    ("flaggems_ops",),
    ("flaggems_python_override",),
    ("common_regression", "native_source_hosts_metax"),
)
PARALLEL_IDS = {group for batch in PARALLEL for group in batch}
DEVICE_MASK = "CUDA_VISIBLE_DEVICES"
AFFINITY_KEYS = {DEVICE_MASK, "MACA_VISIBLE_DEVICES"}
PROBE_PREFIX = "MetaX PCI devices: "


def metax_bus_ids():
    from torch_fl import flagos

    # This is the SDK library the MetaX cudart shim forwards these calls to.
    runtime = ctypes.CDLL("libsymbol_cu.so")
    count = ctypes.c_int()
    if runtime.cudaGetDeviceCount(ctypes.byref(count)) != 0:
        raise RuntimeError("Could not count visible MetaX devices")
    if flagos.device_count() != count.value:
        raise RuntimeError("Torch-FL and the MetaX SDK disagree on visible devices")

    buses = []
    for index in range(count.value):
        bus = ctypes.create_string_buffer(64)
        if runtime.cudaDeviceGetPCIBusId(bus, len(bus), index) != 0 or not bus.value:
            raise RuntimeError(f"Could not identify MetaX device {index}")
        buses.append(bus.value.decode("ascii"))
    return buses


def verified_masks(environment, workdir):
    def probe(env):
        output = subprocess.check_output(
            [sys.executable, __file__],
            env=env,
            cwd=workdir,
            text=True,
            timeout=15,
        )
        lines = [
            line.removeprefix(PROBE_PREFIX)
            for line in output.splitlines()
            if line.startswith(PROBE_PREFIX)
        ]
        if len(lines) != 1:
            raise ValueError("MetaX device probe returned no unique device list")
        return json.loads(lines[0])

    if AFFINITY_KEYS & environment.keys():
        return []
    try:
        buses = probe(environment)
        if len(buses) != 8 or len(set(buses)) != len(buses):
            return []
        masks = []
        for index in range(0, len(buses), 2):
            mask = f"{index},{index + 1}"
            if probe({**environment, DEVICE_MASK: mask}) != buses[index : index + 2]:
                return []
            masks.append(mask)
        print(f"Verified MetaX device masks: {masks}", flush=True)
        return masks
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as error:
        print(f"Could not verify MetaX device isolation ({error})", flush=True)
        return []


def run_metax_groups(records, environment, workdir, run_group):
    if (
        not workdir
        or not environment.get("FLAGCICD_REPORT_DIR")
        or tuple(row["group_id"] for row in records) != GROUPS
        or any(AFFINITY_KEYS & row["environment"].keys() for row in records)
    ):
        return False
    masks = verified_masks(environment, workdir)
    if len(masks) != len(PARALLEL):
        return False

    positions = {group: index for index, group in enumerate(GROUPS)}
    for group in (*STARTUP, WHEEL_RECEIPT):
        run_group(positions[group])
    run_parallel(environment, workdir, positions, masks, run_group)
    for index, group in enumerate(GROUPS):
        if (
            group not in STARTUP
            and group != WHEEL_RECEIPT
            and group not in PARALLEL_IDS
        ):
            run_group(index)
    return True


def run_parallel(environment, workdir, positions, masks, run_group):
    cancel = Event()
    with tempfile.TemporaryDirectory(
        prefix="flagcicd-metax-groups-", dir=environment.get("RUNNER_TEMP")
    ) as scratch, ThreadPoolExecutor(max_workers=len(masks)) as pool:

        def run_worker(mask, groups):
            root = Path(scratch) / mask.replace(",", "-")
            root.mkdir()
            test_root = shutil.copytree(workdir, root / "work", symlinks=True)
            env = {
                DEVICE_MASK: mask,
                "FLAGGEMS_CACHE_DIR": str(root / "flaggems"),
                "TRITON_CACHE_DIR": str(root / "triton"),
                "TORCHINDUCTOR_CACHE_DIR": str(root / "inductor"),
                "XDG_CACHE_HOME": str(root / "cache"),
            }
            for group in groups:
                if cancel.is_set():
                    return
                run_group(
                    positions[group],
                    cancel,
                    extra_environment=env,
                    group_workdir=test_root,
                )

        workers = [
            pool.submit(run_worker, mask, groups)
            for mask, groups in zip(masks, PARALLEL, strict=True)
        ]
        try:
            for worker in as_completed(workers):
                worker.result()
        except BaseException:
            cancel.set()
            raise


if __name__ == "__main__":
    print(PROBE_PREFIX + json.dumps(metax_bus_ids()))
