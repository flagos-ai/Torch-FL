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


class StreamWaitError(RuntimeError):
    """The native kernel was submitted and its stream failed to complete."""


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

    stages = [line for line in output.splitlines() if line.startswith("XPU stream ")]
    if status == 2 or (
        timed_out and stages and stages[-1] == "XPU stream wait started"
    ):
        raise StreamWaitError("xpu_wait timed out" if timed_out else output.strip())
    if timed_out or status:
        reason = "timed out" if timed_out else f"exited with status {status}"
        raise RuntimeError(f"XRE probe {reason}\n{output}")
    return output


def select_device(binary, env):
    inventory = run_probe(binary, ["--list"], env)
    devices = [
        line.removeprefix("XPU PCI ")
        for line in inventory.splitlines()
        if line.startswith("XPU PCI ")
    ]
    if not devices or len(set(devices)) != len(devices):
        raise RuntimeError(f"invalid XRE device inventory\n{inventory}")
    try:
        run_probe(binary, [devices[0], str(len(devices))], env)
    except StreamWaitError as exc:
        print(f"Kunlunxin default device {devices[0]}: {exc}", file=sys.stderr)
        if any(name in env for name in VISIBILITY_VARIABLES):
            raise RuntimeError("the configured XPU visibility mask failed") from exc
    else:
        print(
            f"Kunlunxin default device {devices[0]} passed the native probe",
            file=sys.stderr,
        )
        return ""

    for ordinal, address in enumerate(devices[1:], start=1):
        mask = str(ordinal)
        try:
            run_probe(binary, [address, "1"], {**env, "XPU_VISIBLE_DEVICES": mask})
        except StreamWaitError as exc:
            print(f"Kunlunxin alternate device {address}: {exc}", file=sys.stderr)
            continue
        print(
            f"Kunlunxin selected XPU_VISIBLE_DEVICES={mask} ({address})",
            file=sys.stderr,
        )
        return mask
    raise RuntimeError("no healthy Kunlunxin device passed the native stream check")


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
        print(select_device(binary, env))


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"Kunlunxin runner device check failed: {exc}")
