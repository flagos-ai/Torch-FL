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

import argparse
import os
import sys
import time

MANUAL_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "manual", "qwen_image_21")
)
sys.path.insert(0, MANUAL_DIR)

import common  # noqa: E402
import prompts  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="End-to-end Qwen-Image-2.1 inference benchmark on torch_gcu"
    )
    common.add_placement_args(parser)
    parser.set_defaults(device="gcu")
    parser.add_argument("--model", default=common.model_ref())
    parser.add_argument("--prompt", default=prompts.canonical()["prompt"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--warmup-rounds", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault("QWEN_IMAGE_REAL_ROPE", "1")
    import torch_gcu  # noqa: F401  - registers the gcu device backend

    torch = common.import_torch(args.device)
    diffusers = common.import_diffusers()

    print(f"Device: {args.device}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"torch_gcu: {torch_gcu.__file__}")
    print(f"diffusers: {diffusers.__file__}")
    print(f"Model: {args.model}")
    print(f"Steps: {args.steps}, size: {args.height}x{args.width}")
    print(f"Warmup rounds: {args.warmup_rounds}, Benchmark rounds: {args.rounds}")
    print()

    print("[1] Loading pipeline...")
    t0 = time.time()
    pipe = diffusers.QwenImage21Pipeline.from_pretrained(
        args.model, dtype=torch.bfloat16
    )
    print(f"    Load time: {time.time() - t0:.2f}s")
    pipe.set_progress_bar_config(disable=True)

    encoder, transformer, vae = common.resolve_placement(torch, args)
    print(
        f"    encoder -> {encoder}, transformer -> "
        f"{' '.join(transformer)}, vae -> {vae}"
    )
    placed, _ = common.place_components(
        torch, pipe, encoder, transformer, vae, args.blocks_per_device
    )
    pipe.transformer = placed
    if args.omit_all_valid_prompt_mask:
        common.enable_all_valid_prompt_mask_elision(pipe)
    latent_device = torch.device(transformer[0])
    print()

    def new_call():
        return dict(
            prompt=args.prompt,
            negative_prompt=None,
            num_inference_steps=args.steps,
            height=args.height,
            width=args.width,
            generator=torch.Generator(device=latent_device).manual_seed(args.seed),
            output_type="pil",
            use_kv_cache=True,
        )

    print(f"[2] Warmup ({args.warmup_rounds} rounds)...")
    for i in range(args.warmup_rounds):
        common.release_memory(torch, args.device, latent_device)
        common.sync(torch, args.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = pipe(**new_call())
        common.sync(torch, args.device)
        print(f"    Round {i + 1}: {time.perf_counter() - t0:.3f}s")
    print()

    print(f"[3] Benchmarking ({args.rounds} rounds)...")
    times = []
    peaks = []
    peak_source = None
    result = None
    for i in range(args.rounds):
        common.release_memory(torch, args.device, latent_device)
        common.reset_peak_memory(torch, args.device, latent_device)
        common.sync(torch, args.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            result = pipe(**new_call())
        common.sync(torch, args.device)
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        gib, source = common.peak_memory(torch, args.device, latent_device)
        if gib is not None:
            peaks.append(gib)
            peak_source = source
        extra = f", peak {gib:.2f} GiB" if gib is not None else ""
        print(f"    Round {i + 1}: {elapsed:.3f}s, {1.0 / elapsed:.3f} img/s{extra}")

    times.sort()
    median = times[len(times) // 2]
    print()
    print("=== E2E Inference Benchmark Results (torch_gcu) ===")
    print(f"Model: {args.model}")
    print(f"Steps: {args.steps}, size: {args.height}x{args.width}")
    print(f"Rounds: {args.rounds}")
    print(f"Median: {median:.3f}s ({1.0 / median:.3f} img/s)")
    print(f"Min:    {times[0]:.3f}s ({1.0 / times[0]:.3f} img/s)")
    print(f"Max:    {times[-1]:.3f}s ({1.0 / times[-1]:.3f} img/s)")
    print(f"Spread: {(times[-1] - times[0]) / median * 100:.1f}%")
    if peaks:
        print(f"Peak memory ({peak_source}): {max(peaks):.2f} GiB")
    common.report_memory(torch, args.device)
    if args.output and result is not None:
        result.images[0].save(args.output)
        print(f"Image saved: {args.output}")


if __name__ == "__main__":
    main()
