#!/usr/bin/env python3
"""Measure installed Torch-FL routes on one device using deterministic CPU inputs."""

import argparse
import json
import math
import os
from pathlib import Path

TOLERANCES = {"Half": (1e-3, 1e-3), "Float": (3e-5, 3e-5), "BFloat16": (1e-2, 1e-2)}


def rank_fallbacks(stats):
    """Count completed fallback calls, combining wrapper and CPU events."""
    totals = {}
    for key, count in stats.items():
        if not isinstance(key, str) or type(count) is not int or count <= 0:
            raise ValueError("invalid route key or count")
        parts = key.split("|")
        if len(parts) != 5 or not all(parts) or parts[-1] not in {"returned", "error"}:
            raise ValueError(f"invalid route event {key}")
        op, _, effective, _, outcome = parts
        if outcome == "returned" and effective in {"cpu_fallback", "wrapper_fallback"}:
            totals[op] = totals.get(op, 0) + count
    return dict(sorted(totals.items(), key=lambda item: (-item[1], item[0])))


def measure(torch, case, fn, *, strict):
    torch.flagos.synchronize()
    torch.ops.flagos.route_stats(True)
    try:
        result = fn()
        torch.flagos.synchronize()
    finally:
        stats = torch.ops.flagos.route_stats(True)
        case["stats"] = stats
        case["fallbacks"] = rank_fallbacks(stats)
    if not stats or any(k.endswith("|error") for k in stats):
        raise RuntimeError("missing or failed dispatch")
    if strict and case["fallbacks"]:
        raise RuntimeError("unexpected host fallback")
    return result


def compare(torch, got, expected, device, case, dtype):
    if (
        got.device != device
        or got.dtype != expected.dtype
        or got.shape != expected.shape
    ):
        raise AssertionError(f"unexpected output {got.device} {got.dtype} {got.shape}")
    cpu = got.detach().cpu()
    case.update(
        device=str(got.device), shape=list(got.shape), output_dtype=str(got.dtype)
    )
    error = (cpu.float() - expected.detach().float()).abs().max().item()
    case["max_abs_error"] = error if math.isfinite(error) else None
    rtol, atol = TOLERANCES[dtype]
    torch.testing.assert_close(cpu, expected.detach(), rtol=rtol, atol=atol)
    case["reference_passed"] = True


def strict_ops(torch, values, device, report):
    shapes = {"neg": [(5, 7)], "mm": [(5, 7), (7, 3)], "bmm": [(2, 5, 7), (2, 7, 3)]}
    for op, sizes in shapes.items():
        case = report["cases"][op] = {}
        host = [values(shape).requires_grad_() for shape in sizes]
        dev = [x.detach().to(device).requires_grad_() for x in host]
        apply = getattr(torch, op)
        output = measure(torch, case, lambda: apply(*dev), strict=True)
        events = [key for key in case["stats"] if key.split("|")[0] == op]
        if len(events) != 1 or case["stats"][events[0]] != 1:
            raise RuntimeError(f"missing or ambiguous target {op}")
        case["target"] = events[0]
        ref = apply(*host)
        compare(torch, output, ref, device, case, report["dtype"])
        # Explicit gradients keep unrelated reduction and factory ops out of the probe.
        grad = values(ref.shape)
        incoming = grad.to(device)
        want = torch.autograd.grad(ref, host, grad)
        back = case["backward"] = {}
        got = measure(
            torch, back, lambda: torch.autograd.grad(output, dev, incoming), strict=True
        )
        back["gradients"] = [{} for _ in want]
        for x, y, record in zip(got, want, back["gradients"], strict=True):
            compare(torch, x, y, device, record, report["dtype"])


def transformer(torch, values, device, report):
    """Run one small attention and feed-forward block without downloading weights."""
    shapes = [(8, 16), (16,), (16, 16), (16, 16), (16, 16), (16, 32), (32,), (32, 16)]
    host = [values(shape) for shape in shapes]
    dev = [x.to(device) for x in host]

    def forward(x, bias, wq, wk, wv, up, hidden_bias, down):
        q, k, v = (torch.addmm(bias, x, w) for w in (wq, wk, wv))
        scores = torch.mm(q, k.T) * 0.25
        context = torch.mm(torch.softmax(scores, dim=-1), v)
        h = torch.layer_norm(x + context, (16,))
        z = torch.nn.functional.gelu(torch.addmm(hidden_bias, h, up))
        return h + torch.addmm(bias, z, down)

    case = report["cases"]["transformer"] = {}
    output = measure(torch, case, lambda: forward(*dev), strict=False)
    compare(torch, output, forward(*host), device, case, report["dtype"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=TOLERANCES, default="Half")
    parser.add_argument("--transformer", action="store_true")
    args = parser.parse_args()
    os.environ["FLAGOS_ROUTE_STATS"] = "1"
    report = {
        "dtype": args.dtype,
        "cases": {},
        "hardware_verified": False,
        "tolerances": dict(zip(("rtol", "atol"), TOLERANCES[args.dtype], strict=True)),
    }
    try:
        import torch
        import torch_fl

        if (
            Path(torch_fl.__file__).resolve().parent
            == Path(__file__).resolve().parents[3] / "torch_fl"
        ):
            raise RuntimeError("run outside the checkout with the installed wheel")
        report.update(
            torch=torch.__version__, vendor=torch_fl._platform.build_info().vendor
        )
        device = torch.device("flagos:0")
        dtype = {
            "Half": torch.float16,
            "Float": torch.float32,
            "BFloat16": torch.bfloat16,
        }[args.dtype]
        seed = torch.Generator().manual_seed(2026)

        def values(shape):
            return (torch.randint(-8, 9, tuple(shape), generator=seed).float() / 32).to(
                dtype
            )

        torch.ops.flagos.strict_host_routes(not args.transformer)
        try:
            (transformer if args.transformer else strict_ops)(
                torch, values, device, report
            )
        finally:
            torch.ops.flagos.strict_host_routes(False)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    print(json.dumps(report, allow_nan=False))
    return int("error" in report)


if __name__ == "__main__":
    raise SystemExit(main())
