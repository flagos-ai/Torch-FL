# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare FlagOS FP8 scaled GEMM with NVIDIA native FP8 GEMM."""

import argparse
import hashlib
import json
import os
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

PRECISION_SHAPES = ((1, 528, 64), (33, 96, 48), (128, 512, 256))
PERFORMANCE_SHAPES = ((1, 4096, 4096), (128, 4096, 4096))
BOUNDARY_SHAPE = (1, 16, 16)
MINIMUM_BF16_RATIO = 0.70
WALL_TIMER = "synchronized wall"


def cpu_inputs(torch, shape):
    m, k, n = shape
    fp8 = torch.float8_e4m3fn
    if shape == BOUNDARY_SHAPE:
        a = torch.zeros((m, k))
        b = torch.zeros((n, k))
        a[0, :3] = torch.tensor([1.0, 1.0, 0.5])
        b[:, 0] = torch.tensor([448] * 6 + [-448] * 6 + [0] * 4)
        b[:, 1] = torch.tensor(
            [0, 8, 16, 24, 32, 448, 0, -8, -16, -24, -32, -448, 0, 0, 0, 0]
        )
        b[-4:, 2] = torch.tensor([1, 3, -1, -3]) / 512
        return a.to(fp8), b.to(fp8).t(), torch.tensor(1.0), torch.tensor(1.0)

    rng = torch.Generator().manual_seed(2026)

    def matrix(rows):
        values = torch.randint(-12, 13, (rows, k), dtype=torch.int16, generator=rng)
        # The products and their sums are exactly representable in FP32 for
        # these shapes. The native and software reductions can use any order.
        return (values.float() / 8).to(fp8)

    return matrix(m), matrix(n).t(), torch.tensor(0.5), torch.tensor(0.0625)


def to_device(torch, inputs, device):
    a, b, scale_a, scale_b = inputs
    # Transfer packed bytes and preserve the right operand's column-major layout.
    left = a.view(torch.uint8).to(device).view(a.dtype)
    right = b.t().view(torch.uint8).to(device).t().view(b.dtype)
    return left, right, scale_a.to(device), scale_b.to(device)


def input_digest(torch, inputs):
    digest = hashlib.sha256()
    for tensor in inputs:
        for chunk in tensor.reshape(-1).view(torch.uint8).split(1 << 20):
            digest.update(bytes(chunk.tolist()))
    return digest.hexdigest()


def precision_case(torch, device, inputs, operands, dtype, bias=None):
    output = torch._scaled_mm(
        *operands,
        bias=None if bias is None else bias.to(device),
        out_dtype=dtype,
        use_fast_accum=False,
    )
    if output.dtype != dtype or output.device != device:
        raise RuntimeError(f"Unexpected output dtype or device for {output.shape}")
    return {
        "input_sha256": input_digest(
            torch, inputs if bias is None else (*inputs, bias)
        ),
        "output": output.contiguous().view(torch.uint8).cpu().view(dtype),
    }


def capture_precision(torch, device, workload_precision=False):
    cases = {}
    for shape in (*PRECISION_SHAPES, BOUNDARY_SHAPE):
        _, _, n = shape
        inputs = cpu_inputs(torch, shape)
        operands = to_device(torch, inputs, device)
        for dtype in (
            torch.float8_e4m3fn,
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            bias = None
            if dtype in (torch.float16, torch.bfloat16):
                bias = ((torch.arange(n) % 13 - 6) / 16).to(dtype)
            cases[f"{shape}/{dtype}"] = precision_case(
                torch, device, inputs, operands, dtype, bias
            )
    if workload_precision:
        for shape in PERFORMANCE_SHAPES:
            inputs = cpu_inputs(torch, shape)
            cases[f"benchmark/{shape}/{torch.bfloat16}"] = precision_case(
                torch, device, inputs, to_device(torch, inputs, device), torch.bfloat16
            )
        shape = (128, 4096, 256)
        m, k, n = shape
        rng = torch.Generator().manual_seed(483)
        a = torch.randn(m, k, generator=rng).to(torch.float8_e4m3fn)
        b = torch.randn(n, k, generator=rng).to(torch.float8_e4m3fn).t()
        inputs = a, b, torch.tensor(0.5), torch.tensor(0.0625)
        operands = to_device(torch, inputs, device)
        for dtype in (torch.bfloat16, torch.float32):
            cases[f"normal/{shape}/{dtype}"] = precision_case(
                torch, device, inputs, operands, dtype
            )
    return cases


def _event_samples(torch, flagos, run, repeats):
    event = getattr(flagos, "Event", None)
    try:
        if event is None:
            start = torch.Event(device="flagos", enable_timing=True)
            end = torch.Event(device="flagos", enable_timing=True)
        else:
            start = event(enable_timing=True)
            end = event(enable_timing=True)
    except RuntimeError:
        return None
    samples = []
    for _ in range(repeats):
        try:
            start.record()
        except RuntimeError:
            return None
        run()
        try:
            end.record()
            end.synchronize()
            duration = start.elapsed_time(end)
        except RuntimeError:
            return None
        if not isfinite(duration) or duration <= 0:
            return None
        samples.append(duration)
    return samples, type(start).__name__


def measure(torch, flagos, run, repeats, *, use_events=True):
    for _ in range(3):
        run()
    flagos.synchronize()
    allocated = flagos.memory_stats()["allocated_bytes"]
    flagos.reset_peak_memory_stats()
    timings = _event_samples(torch, flagos, run, repeats) if use_events else None
    if timings is None:
        flagos.synchronize()
        flagos.reset_peak_memory_stats()
        samples = []
        for _ in range(repeats):
            start = perf_counter_ns()
            run()
            flagos.synchronize()
            samples.append((perf_counter_ns() - start) / 1e6)
        timings = samples, WALL_TIMER
    samples, timer = timings
    peak = flagos.memory_stats()["peak_allocated_bytes"]
    return {
        "p50_ms": median(samples),
        "timer": timer,
        "peak_temporary_bytes": peak - allocated,
    }


def _trace_bf16_mm(torch, run, device):
    """Verify the BF16 operator inputs, including nested ATen calls."""
    with TemporaryDirectory(prefix="torch-fl-bf16-") as directory:
        path = Path(directory) / "execution.json"
        observer = torch.profiler.ExecutionTraceObserver().register_callback(str(path))
        # ATen execution tracing does not require the device runtime profiler.
        try:
            observer.start()
            output = run()
        finally:
            observer.unregister_callback()
        trace = json.loads(path.read_text())

    operand_devices = set()
    for node in trace["nodes"]:
        if node["name"] not in ("aten::mm", "aten::mm.out"):
            continue
        a, b = node["inputs"]["values"][:2]
        # PyTorch's execution trace encodes each tensor's device in field 6.
        operand_devices.add((a[5], b[5]))
    target = str(device)
    if ("cpu", "cpu") in operand_devices:
        raise RuntimeError("BF16 baseline executes aten::mm on CPU")
    if (target, target) not in operand_devices:
        raise RuntimeError(f"BF16 baseline trace has no aten::mm on {target}")
    return output, sorted(operand_devices)


def benchmark_bf16(torch, flagos, device, repeats, *, allocate_output=False):
    results = []
    for shape in PERFORMANCE_SHAPES:
        m, _, n = shape
        inputs = cpu_inputs(torch, shape)
        a, b, scale_a, scale_b = inputs
        left = (a.float() * scale_a).bfloat16()
        right = (b.float() * scale_b).bfloat16()
        expected = (left.float() @ right.float()).bfloat16()
        a16, b16 = left.to(device), right.to(device)
        fp8 = to_device(torch, inputs, device)
        if allocate_output:

            def bf16_mm():
                return torch.mm(a16, b16)

            def fp8_mm():
                return torch._scaled_mm(*fp8, out_dtype=torch.bfloat16)

        else:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=device)

            def bf16_mm():
                return torch.mm(a16, b16, out=out)

            def fp8_mm():
                return torch.ops.aten._scaled_mm.out(*fp8, out=out)

        # Check provenance before timing. The result device alone cannot
        # detect a vendor wrapper that computes on CPU and copies back.
        baseline, traced_devices = (
            _trace_bf16_mm(torch, bf16_mm, device)
            if device.type != "cpu"
            else (bf16_mm(), [])
        )
        if (
            baseline.shape != expected.shape
            or baseline.dtype != expected.dtype
            or baseline.device != device
        ):
            raise RuntimeError(f"Unexpected BF16 baseline output for {shape}")
        baseline_error = (baseline.cpu().float() - expected.float()).abs().max().item()
        del baseline
        torch.testing.assert_close(fp8_mm().cpu(), expected, atol=0, rtol=0)
        bf16 = measure(torch, flagos, bf16_mm, repeats)
        f7 = measure(
            torch, flagos, fp8_mm, repeats, use_events=bf16["timer"] != WALL_TIMER
        )
        if bf16["timer"] != f7["timer"]:
            bf16 = measure(torch, flagos, bf16_mm, repeats, use_events=False)
            if f7["timer"] != WALL_TIMER:
                f7 = measure(torch, flagos, fp8_mm, repeats, use_events=False)
        bf16["max_abs_error_vs_fp32_rounded"] = baseline_error
        bf16["aten_mm_operand_devices"] = traced_devices
        bf16["input_bytes"] = sum(x.untyped_storage().nbytes() for x in (a16, b16))
        f7["input_bytes"] = sum(x.untyped_storage().nbytes() for x in fp8)
        results.append(
            {
                "shape_mkn": shape,
                "bf16": bf16,
                "software_fp8": f7,
                "bf16_ms_over_software_fp8_ms": bf16["p50_ms"] / f7["p50_ms"],
                "output_bytes": expected.untyped_storage().nbytes(),
            }
        )
    return results


def passes_bf16_floor(rows):
    shapes = {tuple(row["shape_mkn"]) for row in rows}
    return (
        len(rows) == len(PERFORMANCE_SHAPES)
        and shapes == set(PERFORMANCE_SHAPES)
        and all(
            isfinite(row["bf16_ms_over_software_fp8_ms"])
            and row["bf16_ms_over_software_fp8_ms"] >= MINIMUM_BF16_RATIO
            for row in rows
        )
    )


def capture(args):
    if args.backend == "flagos":
        import torch_fl
        from torch_fl._platform import build_info

    import torch

    metadata = {"backend": args.backend, "torch": str(torch.__version__)}
    if args.backend == "nvidia":
        if torch.version.cuda is None or not torch.cuda.is_available():
            raise RuntimeError(
                "Native FP8 capture requires CUDA PyTorch and an NVIDIA GPU"
            )
        device = torch.device("cuda", args.device)
        capability = torch.cuda.get_device_capability(device)
        if capability < (8, 9):
            raise RuntimeError(f"Compute capability {capability} lacks native FP8 GEMM")
        torch.cuda.set_device(device)
        metadata.update(
            device=torch.cuda.get_device_name(device),
            compute_capability=capability,
            cuda=torch.version.cuda,
        )
    else:
        flagos = torch_fl.flagos
        flagos.set_device(args.device)
        device = torch.device("flagos", args.device)
        supported = getattr(torch.ops.flagos, "_has_fp8_scaled_mm", None)
        if supported is None:
            supported = getattr(torch.ops.flagos, "_has_software_scaled_mm", None)
        if supported is None or not supported():
            raise RuntimeError("The installed Torch-FL wheel lacks FP8 scaled GEMM")
        torch.ops.flagos.strict_host_routes(True)
        metadata.update(
            device=f"{build_info().vendor}:{args.device}",
            flagtree=version("flagtree"),
        )

    cases = capture_precision(torch, device, args.workload_precision)
    performance = []
    passed = True
    if args.benchmark:
        performance = benchmark_bf16(
            torch, flagos, device, args.repeats, allocate_output=args.allocate_output
        )
        passed = passes_bf16_floor(performance)
        metadata.update(
            minimum_bf16_ratio=MINIMUM_BF16_RATIO,
            repeats=args.repeats,
            performance_passed=passed,
            benchmark_output="allocated" if args.allocate_output else "preallocated",
        )
    torch.save({**metadata, "cases": cases, "performance": performance}, args.output)
    print(
        json.dumps(
            {**metadata, "cases": len(cases), "performance": performance}, indent=2
        )
    )
    return int(not passed)


def compare_cases(torch, reference, candidate):
    if reference.keys() != candidate.keys() or not reference:
        raise ValueError("Capture case lists must match and be nonempty")
    rows = []
    for key, expected in reference.items():
        actual = candidate[key]
        if expected["input_sha256"] != actual["input_sha256"]:
            raise ValueError(f"Input bytes differ for {key}")
        target, value = expected["output"], actual["output"]
        if target.shape != value.shape or target.dtype != value.dtype:
            raise ValueError(f"Output shape or dtype differs for {key}")
        target_bytes = target.view(torch.uint8).reshape(-1, target.element_size())
        value_bytes = value.view(torch.uint8).reshape(-1, value.element_size())
        equal = (target_bytes == value_bytes).all(dim=1).reshape(target.shape)
        target_float, value_float = target.float(), value.float()
        finite = target_float.isfinite() & value_float.isfinite()
        abs_error = (target_float[finite] - value_float[finite]).abs()
        reference_norm = target_float[finite].double().norm().item()
        rows.append(
            {
                "case": key,
                "max_abs_error": abs_error.max().item() if abs_error.numel() else None,
                "relative_l2_error": abs_error.double().norm().item() / reference_norm
                if reference_norm
                else None,
                "nonfinite_mismatches": (~finite & ~equal).sum().item(),
                "bitwise_equal": equal.sum().item(),
                "elements": target.numel(),
            }
        )
    return rows


def compare(args):
    import torch

    reference = torch.load(args.reference, map_location="cpu", weights_only=True)
    candidate = torch.load(args.candidate, map_location="cpu", weights_only=True)
    if reference["backend"] != "nvidia" or candidate["backend"] != "flagos":
        raise ValueError("Supply an NVIDIA native reference and a FlagOS candidate")
    rows = compare_cases(torch, reference["cases"], candidate["cases"])
    print(
        json.dumps(
            {
                "reference": reference["device"],
                "candidate": candidate["device"],
                "cases": rows,
            },
            indent=2,
        )
    )
    return int(any(row["bitwise_equal"] != row["elements"] for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("capture")
    run.add_argument("--backend", choices=("nvidia", "flagos"), required=True)
    run.add_argument("--device", type=int, default=0)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--benchmark", action="store_true")
    run.add_argument(
        "--allocate-output",
        action="store_true",
        help="Compare the allocating PyTorch APIs on a wheel without a BF16 mm.out route.",
    )
    run.add_argument(
        "--workload-precision",
        action="store_true",
        help="Also capture the performance shapes and a normally distributed FP8 workload.",
    )
    run.add_argument("--repeats", type=int, default=20)
    diff = commands.add_parser("compare")
    diff.add_argument("--reference", type=Path, required=True)
    diff.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()

    # The NVIDIA reference must use stock PyTorch CUDA dispatch.
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    if args.command == "compare":
        return compare(args)
    if args.benchmark and args.backend != "flagos":
        parser.error("--benchmark requires --backend flagos")
    if args.allocate_output and not args.benchmark:
        parser.error("--allocate-output requires --benchmark")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    return capture(args)


if __name__ == "__main__":
    raise SystemExit(main())
