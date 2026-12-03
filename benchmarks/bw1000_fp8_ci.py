# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Qualify the installed Torch-FL FP8 route on one CI-assigned BW1000."""

import argparse
import ctypes
import hashlib
import json
import os
from importlib.metadata import distribution
from math import frexp, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from soft_lowp_scaled_mm import (
    MINIMUM_BF16_RATIO,
    PERFORMANCE_SHAPES,
    benchmark_bf16,
    capture_precision,
    compare_cases,
    cpu_inputs,
    measure,
    passes_bf16_floor,
    to_device,
)

REFERENCE_SHA256 = "e44a80c8dc5458a5bf00d3d7713cee7870977ee5c686c7f9155cd4e186b9f7ce"
ROUNDS = 3
SAMPLES = 101


def select_bw1000(torch, flagos, index, expected_pci):
    """Select a gfx936 among the devices already assigned to this process."""
    count = flagos.device_count()
    if not count or (index is not None and not 0 <= index < count):
        raise RuntimeError(
            f"Device index {index} is outside the {count} visible devices"
        )
    hip = ctypes.CDLL("libamdhip64.so")
    hip.hipDeviceGetPCIBusId.argtypes = (ctypes.c_char_p, ctypes.c_int, ctypes.c_int)
    candidates = range(count) if index is None else (index,)
    for device_index in candidates:
        properties = torch.cuda.get_device_properties(device_index)
        if properties.gcnArchName.split(":")[0] != "gfx936":
            continue
        bus = ctypes.create_string_buffer(64)
        if hip.hipDeviceGetPCIBusId(bus, len(bus), device_index) or not bus.value:
            raise RuntimeError(f"Could not identify HIP device {device_index}")
        pci = bus.value.decode().lower()
        if expected_pci and pci != expected_pci.lower():
            continue
        flagos.set_device(device_index)
        return torch.device("flagos", device_index), pci
    raise RuntimeError("The assigned devices contain no matching physical gfx936")


def precision_results(torch, device, reference_path):
    digest = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    if digest != REFERENCE_SHA256:
        raise RuntimeError(f"H800 fixture hash mismatch: {digest}")
    reference = torch.load(reference_path, map_location="cpu", weights_only=True)
    if reference["backend"] != "nvidia" or "H800" not in reference["device"].upper():
        raise RuntimeError("Expected a native H800 reference")
    cases = capture_precision(torch, device, workload_precision=True)
    rows = compare_cases(torch, reference["cases"], cases)
    fixed = [row for row in rows if not row["case"].startswith("normal/")]
    random = [row for row in rows if row["case"].startswith("normal/")]
    checks = {
        "fixed_h800_precision": (
            len(fixed) == 18
            and all(row["bitwise_equal"] == row["elements"] for row in fixed)
            and sum(row["elements"] for row in fixed) == 666112
        ),
        "random_h800_precision": len(random) == 2
        and all(
            row["relative_l2_error"] is not None and row["relative_l2_error"] < 0.001
            for row in random
        ),
        "nonfinite_values_match": all(row["nonfinite_mismatches"] == 0 for row in rows),
    }
    return reference, rows, checks


def baseline_valid(torch, row, reference, device):
    shape = tuple(row["shape_mkn"])
    expected = reference["cases"][f"benchmark/{shape}/{torch.bfloat16}"]["output"]
    magnitude = expected.abs().max().item()
    tolerance = 2.0 ** (frexp(magnitude)[1] - 8)
    bf16, fp8 = row["bf16"], row["software_fp8"]
    traced = {tuple(pair) for pair in bf16["aten_mm_operand_devices"]}
    return (
        isfinite(magnitude)
        and magnitude > 0
        and 0 <= bf16["max_abs_error_vs_fp32_rounded"] <= tolerance
        and traced == {(str(device), str(device))}
        and bf16["timer"] == fp8["timer"]
        and all(isfinite(t["p50_ms"]) and t["p50_ms"] > 0 for t in (bf16, fp8))
        and isfinite(row["bf16_ms_over_software_fp8_ms"])
    )


def packed_inputs_and_output(row):
    m, k, n = row["shape_mkn"]
    return (
        row["software_fp8"]["input_bytes"] == (m + n) * k + 8
        and row["output_bytes"] == m * n * 2
        and row["software_fp8"]["peak_temporary_bytes"] == row["output_bytes"]
    )


def preallocated_peaks(torch, flagos, device, reference):
    results = []
    for shape in PERFORMANCE_SHAPES:
        m, _, n = shape
        inputs = to_device(torch, cpu_inputs(torch, shape), device)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=device)

        def run():
            return torch.ops.aten._scaled_mm.out(*inputs, out=out)

        result = run()
        expected = reference["cases"][f"benchmark/{shape}/{torch.bfloat16}"]["output"]
        value = out.view(torch.uint8).cpu()
        results.append(
            {
                "shape_mkn": shape,
                "same_output_tensor": result is out,
                "bitwise_equal_to_native_h800": torch.equal(
                    value, expected.contiguous().view(torch.uint8)
                ),
                **measure(torch, flagos, run, 5),
            }
        )
    return results


def trace_public_bf16(torch, flagos, device):
    """Confirm real device work in an untimed, single-matmul profiling scope."""
    results = []
    with TemporaryDirectory(prefix="torch-fl-bf16-") as directory:
        path = Path(directory) / "trace.json"
        for shape in PERFORMANCE_SHAPES:
            a, b, sa, sb = cpu_inputs(torch, shape)
            left = (a.float() * sa).bfloat16().to(device)
            right = (b.float() * sb).bfloat16().to(device)
            torch.mm(left, right)
            flagos.synchronize()
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.PrivateUse1,
                ]
            ) as profile:
                torch.mm(left, right)
                flagos.synchronize()
            profile.export_chrome_trace(str(path))
            entries = json.loads(path.read_text())["traceEvents"]
            results.append(
                {
                    "shape_mkn": shape,
                    "aten_mm_traced": any(
                        entry.get("name") == "aten::mm" and entry.get("cat") == "cpu_op"
                        for entry in entries
                    ),
                    "device_kernels": [
                        {"name": entry["name"], "duration_us": entry["dur"]}
                        for entry in entries
                        if entry.get("cat") == "kernel"
                        and entry.get("ph") == "X"
                        and entry.get("dur", 0) > 0
                    ],
                }
            )
    return results


def qualify(args, report):
    # This import installs the Hygon shim before loading the CPU PyTorch core.
    import torch_fl
    import torch
    from torch_fl._platform import build_info
    from torch_fl.quantization import _scaled_mm

    wheel = distribution("torch-fl")
    package = Path(wheel.locate_file("torch_fl")).resolve()
    if not Path(torch_fl.__file__).resolve().is_relative_to(package):
        raise RuntimeError("Expected torch_fl from the CI-installed distribution")
    if build_info().vendor != "hygon":
        raise RuntimeError("Expected the Hygon Torch-FL wheel")
    flagos = torch_fl.flagos
    device, pci = select_bw1000(torch, flagos, args.device_index, args.expected_pci)
    report.update(
        architecture="gfx936",
        device=str(device),
        pci_bdf=pci,
        wheel_version=wheel.version,
    )

    route = _scaled_mm._matrix_launcher("hygon", device.index).__module__
    if route != "torch_fl.quantization._scaled_mm_bw1000":
        raise RuntimeError(f"Expected the BW1000 FP8 launcher, got {route}")
    report["fp8_launcher"] = route

    ops = torch.ops.flagos
    capability = getattr(ops, "_has_fp8_scaled_mm", None) or getattr(
        ops, "_has_software_scaled_mm", None
    )
    if capability is None or not capability():
        raise RuntimeError("The installed wheel has no FP8 scaled matrix multiply")
    ops.strict_host_routes(True)
    if ops.cpu_fallback_allowed():
        raise RuntimeError("CPU fallback is still enabled")

    reference, report["precision"], checks = precision_results(
        torch, device, args.reference
    )
    report["checks"] = checks
    trials = report["performance"] = []
    for _ in range(ROUNDS):
        trials.append(
            benchmark_bf16(torch, flagos, device, SAMPLES, allocate_output=True)
        )
    checks["bf16_floor"] = all(passes_bf16_floor(rows) for rows in trials)
    checks["bf16_baseline"] = all(
        baseline_valid(torch, row, reference, device) for rows in trials for row in rows
    )
    checks["packed_memory"] = all(
        packed_inputs_and_output(row) for rows in trials for row in rows
    )

    preallocated = report["preallocated_fp8"] = preallocated_peaks(
        torch, flagos, device, reference
    )
    checks["preallocated_fp8"] = all(
        row["same_output_tensor"]
        and row["bitwise_equal_to_native_h800"]
        and row["peak_temporary_bytes"] == 0
        for row in preallocated
    )
    traces = report["bf16_device_trace"] = trace_public_bf16(torch, flagos, device)
    checks["bf16_device_kernels"] = all(
        trace["aten_mm_traced"] and trace["device_kernels"] for trace in traces
    )
    report["checks_passed"] = all(checks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path(__file__).with_name("fixtures") / "h800-reference.pt",
    )
    parser.add_argument(
        "--device-index", type=int, help="Select a runner-visible index"
    )
    parser.add_argument("--expected-pci", help="Require the assigned PCI bus address")
    args = parser.parse_args()
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    os.environ["PYTORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    report = {
        "checks_passed": False,
        "rounds": ROUNDS,
        "samples_per_round": SAMPLES,
        "minimum_bf16_ratio": MINIMUM_BF16_RATIO,
        "h800_reference_sha256": REFERENCE_SHA256,
    }
    try:
        qualify(args, report)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    message = json.dumps(report, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(message + "\n")
    print(message, flush=True)
    return int(not report["checks_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
