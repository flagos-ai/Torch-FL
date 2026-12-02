#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Time a fixed BGE-M3 step with a fresh AdamW state on each repetition."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

if __package__:
    from . import precision_check
else:
    import precision_check


def benchmark(args):
    model, inputs, device, digest, shapes, _ = precision_check.prepare_workload(args)
    import torch

    synchronize = getattr(torch, device.type).synchronize
    params = list(model.parameters())
    initial = [param.detach().clone() for param in params]
    optimizer = torch.optim.AdamW(params, **precision_check.ADAMW_OPTIONS)
    encode = model.encode

    def encode_with_passage_layout(features):
        return precision_check.encode_group(
            model, encode, features, features is inputs["passages"]
        )

    if args.colbert_passage_cuda_layout:
        model.encode = encode_with_passage_layout

    iterations = []
    for index in range(args.warmup + args.repeats):
        if index:
            with torch.no_grad():
                for param, saved in zip(params, initial, strict=True):
                    param.copy_(saved)
            model.zero_grad(set_to_none=True)
            optimizer.state.clear()
            model.step = 1
        synchronize()
        profiling = args.profile and index >= args.warmup
        phase_timings = (args.phase_timings or args.profile) and index >= args.warmup
        profiler = (
            torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU])
            if profiling
            else nullcontext()
        )
        with profiler:
            start = perf_counter()
            loss = precision_check.forward_loss(torch, args, model, inputs, device)
            if phase_timings:
                synchronize()
                forward_end = perf_counter()
            loss.backward()
            if phase_timings:
                synchronize()
                backward_end = perf_counter()
            torch.nn.utils.clip_grad_norm_(
                params, max_norm=precision_check.GRAD_CLIP_MAX_NORM, foreach=False
            )
            if phase_timings:
                synchronize()
                clip_end = perf_counter()
            optimizer.step()
            synchronize()
            end = perf_counter()
        sample = {"step_ms": (end - start) * 1000, "loss": loss.item()}
        if phase_timings:
            sample.update(
                forward_ms=(forward_end - start) * 1000,
                backward_ms=(backward_end - forward_end) * 1000,
                clip_ms=(clip_end - backward_end) * 1000,
                adamw_ms=(end - clip_end) * 1000,
            )
        if profiling:
            print(
                profiler.key_averages().table(
                    sort_by="self_cpu_time_total", row_limit=35
                ),
                flush=True,
            )
        print(json.dumps({"warmup": index < args.warmup, **sample}), flush=True)
        if index >= args.warmup:
            iterations.append(sample)

    libraries = {
        Path(line.split()[-1]).name
        for line in Path("/proc/self/maps").read_text().splitlines()
    }
    cuda_torch = sorted(
        name for name in libraries if name.startswith(("libtorch_cuda", "libc10_cuda"))
    )
    if device.type == "flagos" and (torch._C._has_cuda or cuda_torch):
        raise RuntimeError(f"Torch-FL loaded CUDA PyTorch libraries {cuda_torch}")
    result = {
        "device": str(device),
        "torch": str(torch.__version__),
        "cuda_torch_libraries": cuda_torch,
        "batch_sha256": digest,
        "input_shapes": shapes,
        "precision": args.precision,
        "sdpa": args.sdpa,
        "deterministic": args.deterministic,
        "fused_sparse_training": args.sparse_training_library is not None,
        "optimizer": precision_check.ADAMW_OPTIONS,
        "max_grad_norm": precision_check.GRAD_CLIP_MAX_NORM,
        "warmup": args.warmup,
        "profiled": args.profile,
        "phase_timings": args.phase_timings or args.profile,
        "iterations": iterations,
        "median_step_ms": median(sample["step_ms"] for sample in iterations),
    }
    if args.phase_timings or args.profile:
        result["median_phase_ms"] = {
            key: median(sample[key] for sample in iterations)
            for key in ("forward_ms", "backward_ms", "clip_ms", "adamw_ms")
        }
    if args.require_native_host:
        result["native_host"] = precision_check.native_host_audit(torch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda:0", "flagos:0"), required=True)
    precision_check.add_candidate_options(parser)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Add phase fences and CPU operator profiling.",
    )
    parser.add_argument(
        "--phase-timings",
        action="store_true",
        help="Time each phase with GPU synchronization.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.set_defaults(precision="fp32", sdpa="math", deterministic=True)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("--warmup must be nonnegative and --repeats must be positive")
    benchmark(args)


if __name__ == "__main__":
    main()
