# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Run the Ascend vendor pytest selection on four isolated device pairs."""

import ctypes
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pytest_device_shards import collect_nodeids, nodeids_by_file, run_workers

VISIBILITY = "ASCEND_RT_VISIBLE_DEVICES"
AFFINITY_KEYS = (VISIBILITY, "ASCEND_DEVICE_ID")
DEVICE_PROBE_OUTPUT = "Ascend physical devices: "
WORKERS = 4
RUNTIME_PROBE_TIMEOUT = 60

# Rounded per-file case times from completed Ascend CI and JMS runs with the
# default Native Host wheel. Most dispatch files take about 15 seconds.
DEFAULT_FILE_WEIGHT = 15
FILE_WEIGHTS = {
    "test_softmax_dispatch.py": 110,
    "test_dtype_route_fallback.py": 105,
    "test_ascend_spectral_sampling.py": 65,
    "test_mm_dispatch.py": 60,
    "test_bmm_dispatch.py": 50,
    "test_add_dispatch.py": 40,
    "test_ascend_linalg_factorization.py": 40,
    "test_cat_dispatch.py": 40,
    "test_ascend_complex_arithmetic.py": 35,
    "test_embedding_dispatch.py": 30,
    "test_neg_dispatch.py": 30,
    "test_silu_dispatch.py": 30,
    "test_constant_pad_nd_dispatch.py": 25,
    "test_cos_dispatch.py": 25,
    "test_ascend_dynamics_reductions.py": 20,
    "test_ascend_integer_shifts.py": 20,
    "test_ascend_sdpa_mask_bias.py": 20,
    "test_embedding_dense_backward_dispatch.py": 20,
    "test_ascend_logit.py": 5,
    "test_ascend_rng_checkpoint.py": 5,
    "test_ascend_matmul_precision.py": 1,
    "test_ascend_memory_info.py": 1,
    "test_ascend_remainder.py": 1,
    "test_ascend_stream_c_api.py": 1,
    "test_index_dispatch.py": 1,
    "test_upsample_nearest_exact2d_dispatch.py": 1,
}


def physical_device_ids():
    acl = ctypes.CDLL("libascendcl.so")
    if acl.aclInit(None) != 0:
        raise RuntimeError("Could not initialize AscendCL")
    try:
        count = ctypes.c_uint32()
        if acl.aclrtGetDeviceCount(ctypes.byref(count)) != 0:
            raise RuntimeError("Could not count visible Ascend devices")
        devices = []
        for index in range(count.value):
            device = ctypes.c_int32()
            # CANN 9.0's legacy API takes the mask-relative user device ID.
            if acl.aclrtGetPhyDevIdByLogicDevId(index, ctypes.byref(device)) != 0:
                raise RuntimeError(f"Could not identify Ascend device {index}")
            devices.append(device.value)
        return devices
    finally:
        acl.aclFinalize()


def verified_masks(environment, *, check_runtime=False, workdir=None):
    if any(key in environment for key in AFFINITY_KEYS):
        return []

    arguments = [sys.executable, __file__, "--physical-device-ids"]
    if check_runtime:
        arguments.append("--check-runtime")

    def probe(env):
        output = subprocess.check_output(
            arguments,
            env=env,
            cwd=workdir,
            text=True,
            timeout=RUNTIME_PROBE_TIMEOUT if check_runtime else 20,
        )
        if check_runtime:
            output = next(
                (
                    line.removeprefix(DEVICE_PROBE_OUTPUT)
                    for line in output.splitlines()
                    if line.startswith(DEVICE_PROBE_OUTPUT)
                ),
                "",
            )
        return json.loads(output)

    try:
        devices = probe(environment)
        logical_ids = [devices.index(device) for device in dict.fromkeys(devices)]
        if len(logical_ids) < 2 * WORKERS:
            return []
        expected = {}
        for slot in range(WORKERS):
            pair = logical_ids[slot * 2 : slot * 2 + 2]
            mask = ",".join(map(str, pair))
            expected[mask] = [devices[logical] for logical in pair]

        def matches(mask):
            return probe({**environment, VISIBILITY: mask}) == expected[mask]

        if check_runtime:
            # A cold Native Host import can take longer than the ACL probe.
            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                verified = all(pool.map(matches, expected))
        else:
            verified = all(map(matches, expected))
        if not verified:
            return []
        masks = list(expected)
        print(f"Verified Ascend device masks: {masks}", flush=True)
        return masks
    except (
        AttributeError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        ValueError,
    ) as error:
        print(f"Could not verify Ascend device isolation ({error})", flush=True)
        return []


def assign_files(files, masks):
    assignments = {mask: [] for mask in masks[: len(files)]}
    loads = dict.fromkeys(assignments, 0)
    weights = {
        path: FILE_WEIGHTS.get(Path(path).name, DEFAULT_FILE_WEIGHT) for path in files
    }
    for path in sorted(files, key=lambda path: (-weights[path], path)):
        mask = min(loads, key=loads.__getitem__)
        assignments[mask].append(path)
        loads[mask] += weights[path]
    return {mask: sorted(paths) for mask, paths in assignments.items()}


def run_shards(command, reports, environment, masks):
    with tempfile.TemporaryDirectory(
        prefix="flagcicd-ascend-", dir=environment.get("RUNNER_TEMP")
    ) as work:
        root = Path(work)
        nodeids = collect_nodeids(command, root / "collection", environment)
        if nodeids is None:
            return 1
        expected_by_file = nodeids_by_file(nodeids)
        workers = {
            mask: (files, set().union(*(expected_by_file[name] for name in files)))
            for mask, files in assign_files(expected_by_file, masks).items()
        }
        return run_workers(
            command,
            reports,
            environment,
            root,
            workers,
            platform="Ascend",
            visibility=VISIBILITY,
            work_dirs=("ASCEND_WORK_PATH",),
        )


def main(command):
    if command in (
        ["--physical-device-ids"],
        ["--physical-device-ids", "--check-runtime"],
    ):
        devices = physical_device_ids()
        marker = ""
        if command[-1] == "--check-runtime":
            import torch_fl

            if torch_fl.flagos.device_count() != len(devices):
                raise RuntimeError("Torch-FL and AscendCL disagree on visible devices")
            marker = DEVICE_PROBE_OUTPUT
        print(marker + json.dumps(devices), flush=True)
        return 0
    if command[:4] != ["python", "-m", "pytest", "tests/integration/ops/"]:
        raise SystemExit(
            "Ascend vendor sharding expects one pytest ops directory sweep"
        )
    environment = os.environ.copy()
    reports = environment.get("FLAGCICD_REPORT_DIR")
    masks = verified_masks(environment, check_runtime=True) if reports else []
    if not masks:
        print(
            "Running the Ascend suite serially without verified device pairs",
            flush=True,
        )
        os.execvpe(command[0], command, environment)
    return run_shards(command, Path(reports), environment, masks)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
