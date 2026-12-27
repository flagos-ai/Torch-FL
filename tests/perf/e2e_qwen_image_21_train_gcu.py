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
from types import SimpleNamespace

MANUAL_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "manual", "qwen_image_21")
)
sys.path.insert(0, MANUAL_DIR)

import common  # noqa: E402
import infer  # noqa: E402
import prompts  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="End-to-end Qwen-Image-2.1 training-step benchmark on torch_gcu"
    )
    common.add_placement_args(parser)
    parser.set_defaults(device="gcu")
    parser.add_argument("--model", default=common.model_ref())
    parser.add_argument("--prompt", default=prompts.canonical()["prompt"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--trainable-blocks", type=int, default=1)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    return parser.parse_args()


def make_inputs(torch, pipe, args, latent_device, image_pad_mask):
    step_args = SimpleNamespace(**vars(args))
    step_args.load_latents = None
    step_args.save_latents = None
    latents = infer.make_latents(torch, pipe, step_args, latent_device)
    timestep = torch.full(
        (latents.shape[0],), 500.0, device=latent_device, dtype=latents.dtype
    )
    target = torch.randn_like(latents)
    img_shapes = infer.img_shapes_for(step_args, pipe)
    img_mask = infer.target_img_mask(image_pad_mask, latents, torch)
    return latents, timestep, target, img_shapes, img_mask


def main():
    args = parse_args()
    os.environ.setdefault("QWEN_IMAGE_REAL_ROPE", "1")
    import torch_gcu  # noqa: F401  - registers the gcu device backend

    torch = common.import_torch(args.device)
    diffusers = common.import_diffusers()

    if hasattr(torch.optim.Optimizer, "_accelerator_graph_capture_health_check"):
        torch.optim.Optimizer._accelerator_graph_capture_health_check = lambda self: (
            None
        )

    print(f"Device: {args.device}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"torch_gcu: {torch_gcu.__file__}")
    print(f"diffusers: {diffusers.__file__}")
    print(f"Model: {args.model}")
    print(
        f"Size: {args.height}x{args.width}, trainable blocks: {args.trainable_blocks}"
    )
    print(f"Warmup steps: {args.warmup_steps}, Benchmark steps: {args.steps}")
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
    latent_device = torch.device(transformer[0])
    print()

    print("[2] Preparing cached text embeddings...")
    t0 = time.time()
    with torch.no_grad():
        prompt_embeds, prompt_mask, image_pad_mask = pipe.encode_prompt(
            prompt=args.prompt,
            device=encoder,
            num_images_per_prompt=1,
        )
    prompt_embeds = prompt_embeds.to(latent_device)
    if prompt_mask is not None:
        prompt_mask = prompt_mask.to(latent_device)
    image_pad_mask = image_pad_mask.to(latent_device)
    print(f"    Prepare time: {time.time() - t0:.2f}s")
    print()

    print("[3] Setting up trainable parameters...")
    pipe.text_encoder.requires_grad_(False)
    pipe.vae.requires_grad_(False)
    pipe.transformer.requires_grad_(False)
    pipe.transformer.train()
    if not args.no_gradient_checkpointing and hasattr(
        pipe.transformer, "gradient_checkpointing_enable"
    ):
        pipe.transformer.gradient_checkpointing_enable()
    blocks = list(pipe.transformer.transformer_blocks)
    for block in blocks[: args.trainable_blocks]:
        block.requires_grad_(True)
    for name in ("norm_out", "proj_out"):
        module = getattr(pipe.transformer, name, None)
        if module is not None:
            module.requires_grad_(True)
    trainable = [p for p in pipe.transformer.parameters() if p.requires_grad]
    total = sum(p.numel() for p in pipe.transformer.parameters())
    trainable_count = sum(p.numel() for p in trainable)
    print(
        f"    Transformer params: {total / 1e6:.1f}M total, {trainable_count / 1e6:.1f}M trainable"
    )
    print()

    latents, timestep, target, img_shapes, img_mask = make_inputs(
        torch, pipe, args, latent_device, image_pad_mask
    )
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    debug_done = False

    def run_step():
        nonlocal debug_done
        optimizer.zero_grad(set_to_none=True)
        joint = pipe.transformer(
            hidden_states=latents,
            timestep=timestep / 1000,
            encoder_hidden_states=prompt_embeds,
            encoder_hidden_states_mask=prompt_mask,
            img_shapes=img_shapes,
            img_mask=img_mask,
            return_dict=False,
        )[0]
        pred = joint[:, -latents.size(1) :]
        if not debug_done:
            debug_done = True
            print(
                f"    debug: pred finite={bool(torch.isfinite(pred).all())} "
                f"target finite={bool(torch.isfinite(target).all())} "
                f"timestep={timestep.float().mean().item():.4f}"
            )
        loss = torch.nn.functional.mse_loss(pred.float(), target.float())
        loss.backward()
        optimizer.step()
        return loss.detach()

    print(f"[4] Warmup ({args.warmup_steps} steps)...")
    for i in range(args.warmup_steps):
        common.sync(torch, args.device)
        t0 = time.perf_counter()
        loss = run_step()
        common.sync(torch, args.device)
        print(
            f"    Step {i + 1}: loss={loss.item():.6f}, {time.perf_counter() - t0:.3f}s"
        )
    print()

    print(f"[5] Benchmarking ({args.steps} steps)...")
    times = []
    losses = []
    peaks = []
    peak_source = None
    for i in range(args.steps):
        common.reset_peak_memory(torch, args.device, latent_device)
        common.sync(torch, args.device)
        t0 = time.perf_counter()
        loss = run_step()
        common.sync(torch, args.device)
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        losses.append(loss.item())
        gib, source = common.peak_memory(torch, args.device, latent_device)
        if gib is not None:
            peaks.append(gib)
            peak_source = source
        extra = f", peak {gib:.2f} GiB" if gib is not None else ""
        print(f"    Step {i + 1}: loss={losses[-1]:.6f}, {elapsed:.3f}s{extra}")

    times.sort()
    median = times[len(times) // 2]
    print()
    print("=== E2E Training-Step Benchmark Results (torch_gcu) ===")
    print(f"Model: {args.model}")
    print(f"Trainable: {trainable_count / 1e6:.1f}M / {total / 1e6:.1f}M params")
    print(f"Steps: {args.steps}")
    print(f"Median: {median:.3f}s ({1.0 / median:.2f} step/s)")
    print(f"Min:    {times[0]:.3f}s")
    print(f"Max:    {times[-1]:.3f}s")
    print(f"Spread: {(times[-1] - times[0]) / median * 100:.1f}%")
    print(f"Loss first/last: {losses[0]:.6f} / {losses[-1]:.6f}")
    if peaks:
        print(f"Peak memory ({peak_source}): {max(peaks):.2f} GiB")
    common.report_memory(torch, args.device)


if __name__ == "__main__":
    main()
