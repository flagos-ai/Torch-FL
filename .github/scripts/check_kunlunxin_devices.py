# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Check the CI runner's default XPU and print a replacement device mask if needed."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


VISIBILITY_VARIABLES = ("XPU_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
PROBE_TIMEOUT = 15
REQUIRED_DEVICES = 2
DEVICE_OPERATIONS = {
    "XPU stream wait": "xpu_wait",
    "XPU FP16 matmul": "FP16 matmul",
}


class DeviceOperationError(RuntimeError):
    """A bounded native operation failed to complete on the selected device."""


def run_probe(binary, arguments, env):
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(
            [binary, *arguments], stdout=log, stderr=subprocess.STDOUT, env=env
        )
        timed_out = False
        try:
            status = process.wait(timeout=PROBE_TIMEOUT)
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()
            try:
                status = process.wait(timeout=5)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("the XRE probe could not be stopped") from exc
        log.seek(0)
        output = log.read().decode(errors="replace")

    stages = [
        line
        for line in output.splitlines()
        if line.startswith(tuple(DEVICE_OPERATIONS))
    ]
    blocked = (
        DEVICE_OPERATIONS.get(stages[-1].removesuffix(" started")) if stages else None
    )
    if timed_out and blocked:
        raise DeviceOperationError(f"{blocked} timed out")
    if status == 2:
        raise DeviceOperationError(output.strip())
    if timed_out or status:
        reason = "timed out" if timed_out else f"exited with status {status}"
        raise RuntimeError(f"XRE probe {reason}\n{output}")
    return output


def device_inventory(binary, env):
    inventory = run_probe(binary, ["--list"], env)
    devices = [
        line.removeprefix("XPU PCI ")
        for line in inventory.splitlines()
        if line.startswith("XPU PCI ")
    ]
    if not devices or len(set(devices)) != len(devices):
        raise RuntimeError(f"invalid XRE device inventory\n{inventory}")
    return devices


def select_devices(binary, env):
    devices = device_inventory(binary, env)
    if len(devices) < REQUIRED_DEVICES:
        raise RuntimeError(
            "Kunlunxin CI needs two visible XPUs for multi-device RNG tests"
        )
    try:
        run_probe(binary, [devices[0], str(len(devices))], env)
    except DeviceOperationError as exc:
        print(f"Kunlunxin default device {devices[0]}: {exc}", file=sys.stderr)
        if any(name in env for name in VISIBILITY_VARIABLES):
            raise RuntimeError("the configured XPU visibility mask failed") from exc
    else:
        print(
            f"Kunlunxin default device {devices[0]} passed the native probe",
            file=sys.stderr,
        )
        return ""

    replacements = []
    for ordinal, address in enumerate(devices[1:], start=1):
        try:
            run_probe(
                binary, [address, "1"], {**env, "XPU_VISIBLE_DEVICES": str(ordinal)}
            )
        except DeviceOperationError as exc:
            print(f"Kunlunxin alternate device {address}: {exc}", file=sys.stderr)
            continue
        replacements.append((ordinal, address))
        if len(replacements) == REQUIRED_DEVICES:
            break
    if len(replacements) < REQUIRED_DEVICES:
        raise RuntimeError(
            "fewer than two healthy Kunlunxin devices passed the native probe"
        )

    mask = ",".join(str(ordinal) for ordinal, _ in replacements)
    expected = [address for _, address in replacements]
    observed = device_inventory(binary, {**env, "XPU_VISIBLE_DEVICES": mask})
    if observed != expected:
        raise RuntimeError(
            f"XRE visibility does not match the verified pair: {observed}, expected {expected}"
        )
    print(
        f"Kunlunxin selected XPU_VISIBLE_DEVICES={mask} ({', '.join(expected)})",
        file=sys.stderr,
    )
    return mask


def main():
    xre = Path(os.environ["XPU_ROOT"])
    xdnn = Path(os.environ["XDNN_ROOT"])
    libraries = [
        xre / "so",
        xdnn,
        xdnn / "lib",
        *sorted(xdnn.glob("xhpc/*/dependency_so")),
        *sorted(xdnn.glob("lib/xhpc/*/dependency_so")),
    ]
    paths = ":".join(str(path) for path in libraries)
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": ":".join(
            part for part in (paths, os.environ.get("LD_LIBRARY_PATH")) if part
        ),
    }
    with tempfile.TemporaryDirectory(prefix="kunlunxin-device-probe-") as scratch:
        binary = Path(scratch) / "probe"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                f"-I{xre / 'include'}",
                f"-I{xdnn / 'include'}",
                str(Path(__file__).with_name("kunlunxin_device_probe.cpp")),
                "-o",
                str(binary),
                *(f"-L{path}" for path in libraries),
                f"-Wl,-rpath-link,{paths}",
                "-Wl,--copy-dt-needed-entries",
                "-lxdnn_pytorch",
                "-lxpurt",
            ],
            stdout=sys.stderr,
            check=True,
            timeout=60,
        )
        print(select_devices(binary, env))


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"Kunlunxin runner device check failed: {exc}")
