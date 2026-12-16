# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare XRE execution and error counters on two P800s in one CI job."""

import argparse
import hashlib
import json
import os
import platform
import re
import signal
import stat
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path


TARGET = "0000:03:00.0"
CONTROL = "0000:2e:00.0"
PCI = re.compile(r"\b([0-9a-f]{4,8}):([0-9a-f]{2}:[0-9a-f]{2})(?:\.([0-7]))?\b", re.I)
SMI_FIELD = re.compile(
    r"ecc|edac|error|fault|syndrome|correct|uncorrect|retire|remap|replay|"
    r"firmware|vbios|crc|aer|timeout|reset|link|pci|driver.version|product.name",
    re.I,
)
DRIVER_FAULT = re.compile(
    r"(?:KLRM|kunlun|\bxpu\b).*?(?:error|timeout|exception|fault|reset)", re.I
)


def addresses(text):
    return {
        f"{int(domain, 16):04x}:{bus.lower()}.{function or '0'}"
        for domain, bus, function in PCI.findall(text)
    }


def read_text(path):
    try:
        return path.read_text(errors="replace").strip()
    except OSError:
        return None


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def device_nodes():
    devices = {}
    for node in sorted(Path("/dev").glob("xpu[0-9]*")):
        if not re.fullmatch(r"xpu\d+", node.name):
            continue
        info = node.stat()
        if not stat.S_ISCHR(info.st_mode):
            continue
        char = Path(f"/sys/dev/char/{os.major(info.st_rdev)}:{os.minor(info.st_rdev)}")
        for part in reversed(char.resolve().parts):
            if PCI.fullmatch(part):
                devices[int(node.name[3:])] = next(iter(addresses(part)))
                break
    return devices


def run_command(command, *, timeout, env=None):
    """Bound waits even when a probe is stuck inside a driver call."""
    with tempfile.TemporaryFile() as log:
        try:
            proc = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        except OSError as error:
            return 127, str(error)
        try:
            status = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            status = 124
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=3)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
        log.seek(0)
        return status, log.read().decode(errors="replace")


def pci_paths(buses):
    return {
        address
        for bus in buses
        for part in Path(f"/sys/bus/pci/devices/{bus}").resolve().parts
        for address in addresses(part)
    } | set(buses)


def pcie_state(paths):
    names = (
        "current_link_speed",
        "current_link_width",
        "max_link_speed",
        "max_link_width",
        "aer_dev_correctable",
        "aer_dev_nonfatal",
        "aer_dev_fatal",
        "aer_rootport_total_err_cor",
        "aer_rootport_total_err_nonfatal",
        "aer_rootport_total_err_fatal",
    )
    return {
        bus: {
            name: read_text(Path("/sys/bus/pci/devices", bus, name)) for name in names
        }
        for bus in sorted(paths)
    }


def tag(element):
    return element.tag.rsplit("}", 1)[-1].lower()


def smi_xml(text, buses):
    opening = text.find("<")
    if opening < 0:
        return {}
    # Some XRE versions emit process records the query's XML parser cannot read.
    xml = re.sub(r"<processes\b[^>]*>.*?</processes>", "", text[opening:], flags=re.S)
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return {}
    observed = {}
    for card in root.iter():
        if tag(card) not in {"xpu", "gpu", "device", "card"}:
            continue
        identity = " ".join(
            [*card.attrib.values()]
            + [
                child.text or ""
                for child in card.iter()
                if tag(child) in {"pci_bus_id", "pci_address", "bus_id", "pci_bdf"}
            ]
        )
        matched = addresses(identity).intersection(buses)
        if len(matched) != 1:
            continue
        (bus,) = matched

        def fields(element, prefix=""):
            name = f"{prefix}/{tag(element)}"
            for child in element:
                if tag(child) not in {"processes", "process_info"}:
                    yield from fields(child, name)
            if not len(element) and element.text and SMI_FIELD.search(name):
                yield name, element.text.strip()

        observed[bus] = dict(fields(card))
    return observed


def smi_state(devices):
    status, output = run_command(["xpu-smi", "-q", "-x"], timeout=12)
    observed = smi_xml(output, devices.values()) if status == 0 else {}
    data = {"xml_status": status, "devices": {}}
    for index, bus in devices.items():
        fields = observed.get(bus)
        if fields:
            data["devices"][bus] = {"fields": fields}
            continue
        status, raw = run_command(["xpu-smi", "-q", "-i", str(index)], timeout=8)
        matched = addresses(raw)
        data["devices"][bus] = {
            "text_status": status,
            "pci_verified": matched == {bus},
            "lines": [
                line.strip()
                for line in raw.splitlines()
                if SMI_FIELD.search(line)
                and not re.search(r"serial|uuid|command|process", line, re.I)
            ][:150]
            if matched == {bus}
            else [],
        }
    return data


def snapshot(directory, phase, devices, paths):
    smi = smi_state(devices)
    write_json(directory / f"{phase}-xpu-smi.json", smi)
    write_json(directory / f"{phase}-pcie.json", pcie_state(paths))
    status, raw = run_command(["dmesg", "--color=never"], timeout=8)
    lines = []
    for line in raw.splitlines():
        buses = addresses(line)
        if buses.intersection(paths) or (not buses and DRIVER_FAULT.search(line)):
            lines.append(line)
    if status != 0:
        print(f"dmesg command returned {status}: {raw.strip()[:400]}")
    lines = lines[-400:]
    (directory / f"{phase}-dmesg.txt").write_text(
        f"# dmesg exit={status} epoch={time.time():.3f}\n" + "\n".join(lines) + "\n"
    )
    print(f"{phase}: retained {len(lines)} kernel messages for the selected PCI paths")
    return lines


def build_probe(scratch, report):
    xre = Path(os.environ.get("XPU_ROOT", "/usr/local/xpu"))
    xdnn = Path(
        os.environ.get("XDNN_ROOT", "/flagos/lib/python3.10/site-packages/torch_xmlir")
    )
    libraries = [
        xre / "so",
        xdnn,
        xdnn / "lib",
        *sorted(xdnn.glob("xhpc/*/dependency_so")),
        *sorted(xdnn.glob("lib/xhpc/*/dependency_so")),
    ]
    paths = ":".join(str(path) for path in libraries if path.is_dir())
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": ":".join(
            part for part in (paths, os.environ.get("LD_LIBRARY_PATH")) if part
        ),
    }
    binary = scratch / "kunlunxin-xre-add"
    command = [
        "g++",
        "-std=c++17",
        "-O2",
        f"-I{xre / 'include'}",
        f"-I{xdnn / 'include'}",
        str(Path(__file__).with_name("kunlunxin_xre_add.cpp")),
        "-o",
        str(binary),
        *(f"-L{path}" for path in libraries if path.is_dir()),
        f"-Wl,-rpath-link,{paths}",
        "-Wl,--copy-dt-needed-entries",
        "-lxdnn_pytorch",
        "-lxpurt",
    ]
    status, output = run_command(command, timeout=60, env=env)
    (report / "build.log").write_text("$ " + " ".join(command) + "\n" + output)
    if status != 0:
        raise RuntimeError(f"XRE probe compiler returned {status}\n{output[-5000:]}")
    return binary, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    directory = parser.parse_args().report_dir
    directory.mkdir(parents=True, exist_ok=True)
    visible = device_nodes()
    boot = read_text(Path("/proc/sys/kernel/random/boot_id"))
    masks = {
        key: os.environ.get(key, "")
        for key in (
            "XPU_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
            "XPURT_VISIBLE_DEVICES",
        )
    }
    identity = {
        "runner": os.environ.get("CI_RUNNER_NAME"),
        "kernel_release": platform.release(),
        "kernel_boot_sha256": hashlib.sha256(boot.encode()).hexdigest()
        if boot
        else None,
        "kernel_driver": read_text(Path("/proc/kunlun/version")),
        "pci_devices": visible,
        "visibility": masks,
    }
    write_json(directory / "runner.json", identity)
    print(json.dumps(identity, sort_keys=True))
    natural_order = ",".join(str(index) for index in sorted(visible))
    if any(value not in ("", "all", natural_order) for value in masks.values()):
        raise RuntimeError("The inherited visibility mask may reorder the XRE ordinals")
    if visible.get(0) != TARGET or CONTROL not in visible.values():
        raise RuntimeError(f"Runner needs xpu0 at {TARGET} and a control at {CONTROL}")
    control = next(index for index, bus in visible.items() if bus == CONTROL)
    devices = {control: CONTROL, 0: TARGET}
    paths = pci_paths(devices.values())
    before = snapshot(directory, "before-control", devices, paths)

    with tempfile.TemporaryDirectory() as scratch:
        binary, env = build_probe(Path(scratch), directory)
        results = {}
        for phase, index in (("control", control), ("target", 0)):
            if phase == "target":
                before = snapshot(directory, "before-target", devices, paths)
            print(
                f"{phase}: launching the same FP32 XDNN add on xpu{index} ({devices[index]})"
            )
            start = time.monotonic()
            status, output = run_command([str(binary), str(index)], timeout=95, env=env)
            elapsed = time.monotonic() - start
            (directory / f"{phase}-probe.log").write_text(output)
            print(output[-3800:])
            print(f"{phase}: exit={status} elapsed={elapsed:.3f}s")
            time.sleep(3)
            after = snapshot(directory, f"after-{phase}", devices, paths)
            old = set(before)
            delta = [line for line in after if line not in old]
            (directory / f"{phase}-dmesg-delta.txt").write_text("\n".join(delta) + "\n")
            results[phase] = {
                "ordinal": index,
                "pci": devices[index],
                "exit": status,
                "elapsed_seconds": round(elapsed, 3),
                "new_dmesg_lines": len(delta),
            }
        write_json(directory / "results.json", results)
        print(json.dumps(results, sort_keys=True))
        return int(any(result["exit"] != 0 for result in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
