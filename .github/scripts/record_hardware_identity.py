#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Record hardware identity for L2+ runs.

When hardware is available, record the machine model, SDK version and
accelerator count.

Emits hardware-<platform>.json with:
- machine_model: from /proc/cpuinfo model name or platform.machine()
- sdk_version: from installed wheel's compatibility.json build.sdk_version
- accelerator_count: from torch_fl.flagos.device_count()
- current_device: from torch_fl.flagos.current_device(), when available

Called after wheel install in integration-tests.yml; travels with pytest artifact.
Kunlunxin also records device-node PCI addresses and the start of the kernel log
window. The failure mode records recognized XPU faults for those devices.
"""

import argparse
from contextlib import suppress
import faulthandler
import json
import os
import platform
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile


_ILUVATAR_RUNTIME_TIMEOUT_SECONDS = 30
_PCI_BUS = r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}"
_PCI_ADDRESS = re.compile(rf"{_PCI_BUS}\.[0-7]")
_KERNEL_PREFIX = r"^\[\s*(?P<timestamp>\d+\.\d+)\]"
_KERNEL_TIMESTAMP = re.compile(_KERNEL_PREFIX, re.MULTILINE)
_XPU_FAULT = re.compile(
    rf"{_KERNEL_PREFIX}\s*KLRM: \(PCI:(?P<pci_bus>{_PCI_BUS})(?:\.[0-7])?\):.*?"
    r"(?P<event>XPUERR_KEXCEPTION|kl3_wait_for_noc_idle\(\) timeout|task timeout)",
    re.MULTILINE,
)


def get_machine_model():
    """Read machine model from /proc/cpuinfo or fall back to platform.machine()."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.machine()


def get_sdk_version():
    """Read SDK version from installed wheel's compatibility.json."""
    try:
        import torch_fl

        compat_path = Path(torch_fl.__file__).parent / "compatibility.json"
        if compat_path.exists():
            compat = json.loads(compat_path.read_text())
            return compat.get("build", {}).get("sdk_version", "unknown")
    except (
        ImportError,
        AttributeError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        KeyError,
    ):
        pass
    return "unknown"


def get_accelerator_count():
    """Get accelerator count from torch_fl.flagos.device_count()."""
    try:
        import torch_fl.flagos

        return torch_fl.flagos.device_count()
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return 0


def get_current_device():
    """Record the runtime's active device index for cases that use flagos:0."""
    try:
        import torch_fl.flagos

        return int(torch_fl.flagos.current_device())
    except (
        ImportError,
        AttributeError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ):
        return None


def get_runtime_identity(probe_phase=None):
    checks = (
        ("sdk_version", get_sdk_version),
        ("accelerator_count", get_accelerator_count),
        ("current_device", get_current_device),
    )
    identity = {}
    for field, check in checks:
        if probe_phase is not None:
            probe_phase.write_text(field)
        identity[field] = check()
    return identity


def get_iluvatar_identity():
    # Runtime import and device discovery can block in the driver. The
    # required environment and test groups will perform their own checks.
    with tempfile.TemporaryDirectory(prefix="torch-fl-iluvatar-identity-") as scratch:
        output = Path(scratch) / "runtime.json"
        error_log = Path(scratch) / "runtime.stderr"
        command = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--platform",
            "iluvatar",
            "--output",
            str(output),
            "--probe-identity",
        ]
        timed_out = False
        # A runtime helper can inherit the child's stderr. Use a file for the
        # traceback so such a helper cannot keep the runner's output pipe open.
        with error_log.open("wb") as errors:
            process = subprocess.Popen(
                command, stdout=subprocess.DEVNULL, stderr=errors
            )
            try:
                process.wait(timeout=_ILUVATAR_RUNTIME_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                timed_out = True
                process.kill()
                # A task blocked in the kernel can remain alive with SIGKILL
                # pending. Keep the wait for that process bounded as well.
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=1)
        with error_log.open("rb") as errors:
            errors.seek(max(0, error_log.stat().st_size - 16384))
            sys.stderr.write(errors.read(16384).decode(errors="replace"))
        if timed_out:
            phase_file = output.with_suffix(".phase")
            phase = "startup"
            if phase_file.is_file():
                phase = phase_file.read_text() or phase
            print(
                f"Iluvatar runtime identity timed out after "
                f"{_ILUVATAR_RUNTIME_TIMEOUT_SECONDS} seconds.",
                file=sys.stderr,
            )
            return {
                "machine_model": platform.machine(),
                "sdk_version": "unknown",
                "accelerator_count": None,
                "current_device": None,
                "runtime_probe_status": "timeout",
                "runtime_probe_phase": phase,
            }
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
        return json.loads(output.read_text())


def get_xpu_pci_devices():
    devices = {}
    for node in sorted(Path("/dev").glob("xpu[0-9]*")):
        if not re.fullmatch(r"xpu[0-9]+", node.name):
            continue
        try:
            device = node.stat()
            if not stat.S_ISCHR(device.st_mode):
                continue
            major = os.major(device.st_rdev)
            minor = os.minor(device.st_rdev)
            sysfs = Path(f"/sys/dev/char/{major}:{minor}").resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        for component in reversed(sysfs.parts):
            if _PCI_ADDRESS.fullmatch(component):
                devices[node.name] = component
                break
    return devices


def read_kernel_log():
    try:
        return subprocess.run(
            ["dmesg", "--color=never"],
            capture_output=True,
            text=True,
            errors="replace",
            check=True,
            timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def kernel_log_cursor():
    # Use the log's own clock because the job's wall clock can differ.
    log = read_kernel_log()
    if log is None:
        return None
    return max((float(value) for value in _KERNEL_TIMESTAMP.findall(log)), default=0.0)


def get_xpu_kernel_errors(identity):
    devices = identity["xpu_pci_devices"]
    result = {"xpu_pci_devices": devices, "kernel_log_available": False, "errors": []}
    cursor = identity["xpu_log_cursor"]
    if cursor is None or (log := read_kernel_log()) is None:
        return result
    result["kernel_log_available"] = True
    buses = {address.rsplit(".", 1)[0] for address in devices.values()}
    result["errors"] = [
        {"pci_bus": match["pci_bus"], "event": match["event"]}
        for match in _XPU_FAULT.finditer(log)
        if match["pci_bus"] in buses and float(match["timestamp"]) > cursor
    ][-20:]
    return result


def main():
    parser = argparse.ArgumentParser(description="Record hardware identity")
    parser.add_argument("--platform", required=True, help="Platform name")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--xpu-errors-since", type=Path, help="Kunlunxin identity JSON")
    parser.add_argument("--probe-identity", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.probe_identity:
        faulthandler.dump_traceback_later(_ILUVATAR_RUNTIME_TIMEOUT_SECONDS - 5)
        probe_phase = Path(args.output).with_suffix(".phase")
        probe_phase.write_text("machine_model")
        identity = {
            "machine_model": get_machine_model(),
            **get_runtime_identity(probe_phase),
        }
    elif args.xpu_errors_since:
        if args.platform != "kunlunxin":
            parser.error("--xpu-errors-since requires --platform kunlunxin")
        identity = get_xpu_kernel_errors(json.loads(args.xpu_errors_since.read_text()))
    elif args.platform == "iluvatar":
        identity = get_iluvatar_identity()
    else:
        identity = {"machine_model": get_machine_model(), **get_runtime_identity()}
        if args.platform == "kunlunxin":
            identity["xpu_pci_devices"] = get_xpu_pci_devices()
            identity["xpu_log_cursor"] = kernel_log_cursor()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(identity, indent=2) + "\n")

    print(f"Recorded hardware identity for {args.platform}:")
    print(json.dumps(identity, indent=2))


if __name__ == "__main__":
    main()
