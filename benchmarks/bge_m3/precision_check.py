#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare BGE-M3 numerics on a fixed, dropout-free training batch."""

import argparse
import hashlib
import importlib
import json
import os
from contextlib import nullcontext
from itertools import islice
from pathlib import Path

FORWARD_TENSORS = [
    f"{group}.{head}"
    for group in ("queries", "passages")
    for head in ("dense", "sparse", "colbert")
] + ["loss"]
GRAD_CLIP_MAX_NORM = 1.0
ADAMW_OPTIONS = {
    "lr": 1e-5,
    "betas": (0.9, 0.999),
    "eps": 1e-8,
    "weight_decay": 0.0,
    "foreach": False,
    "fused": False,
}


def load_batch(torch, tokenizer, path):
    with path.open() as stream:
        rows = [json.loads(line) for line in islice(stream, 2)]
    if len(rows) != 2 or any(not row["pos"] or len(row["neg"]) < 7 for row in rows):
        raise ValueError("The fixed batch needs two queries with seven negatives each.")
    texts = {
        "queries": [row["query"] for row in rows],
        "passages": [text for row in rows for text in [row["pos"][0], *row["neg"][:7]]],
    }
    batch = {
        name: tokenizer(
            values,
            truncation=True,
            max_length=256 if name == "queries" else 512,
            padding=True,
            pad_to_multiple_of=8,
            return_tensors="pt",
        )
        for name, values in texts.items()
    }
    digest = hashlib.sha256()
    shapes = {}
    for group, features in batch.items():
        for key, tensor in sorted(features.items()):
            name = f"{group}.{key}"
            shapes[name] = list(tensor.shape)
            digest.update(name.encode())
            digest.update(str(shapes[name]).encode())
            digest.update(tensor.contiguous().numpy().tobytes())
    token_ids = torch.unique(batch["queries"]["input_ids"])[:8].tolist()
    return batch, digest.hexdigest(), shapes, token_ids


def sample_parameter(torch, name, tensor, token_ids):
    tensor = tensor.detach()
    if name.endswith("word_embeddings.weight"):
        return torch.cat([tensor[index, :64].cpu().float() for index in token_ids])
    return tensor.reshape(-1)[:64].cpu().float()


def fingerprint(torch, tensor):
    cpu = tensor.detach().cpu().contiguous()
    data = cpu.reshape(-1).view(torch.uint8).numpy()
    return {
        "dtype": str(cpu.dtype),
        "shape": list(cpu.shape),
        "sha256": hashlib.sha256(memoryview(data)).hexdigest(),
        "finite": bool(cpu.isfinite().all()),
    }


def prepare_workload(args):
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.device.startswith("flagos:"):
        os.environ["FLAGOS_DISABLE_CPU_FALLBACK"] = "1"
        importlib.import_module("torch_fl")
    import torch

    if args.require_native_host:
        if args.device != "flagos:0" or torch._C._has_cuda:
            raise RuntimeError("Native Host requires flagos:0 and CPU PyTorch")
        config = importlib.import_module("torch_fl._build_config")
        if not config.NATIVE_HOSTS or "boxing" in config.KERNELS:
            raise RuntimeError("Install the Native Host wheel without boxing")
        if torch.ops.flagos.cpu_fallback_allowed():
            raise RuntimeError("Native Host allowed CPU fallback")

    from FlagEmbedding.finetune.embedder.encoder_only.m3 import (
        EncoderOnlyEmbedderM3Model,
        EncoderOnlyEmbedderM3Runner,
    )
    from transformers import AutoTokenizer

    for library in args.operator_library:
        torch.ops.load_library(str(library.resolve(strict=True)))

    if args.sparse_training_library is not None:
        if (
            args.device != "flagos:0"
            or args.precision != "fp32"
            or not args.require_native_host
        ):
            raise ValueError(
                "Sparse training fusion requires the FP32 Native Host probe"
            )
        torch.ops.load_library(str(args.sparse_training_library.resolve(strict=True)))
        if not all(
            hasattr(torch.ops.bge_experiment, op)
            for op in ("sparse_max", "sparse_max_grad")
        ):
            raise RuntimeError(
                "The sparse training library did not register both benchmark ops"
            )

    device = torch.device(args.device)
    if device.index is not None:
        getattr(torch, device.type).set_device(device.index)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(args.deterministic)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    batch, digest, shapes, token_ids = load_batch(torch, tokenizer, args.data)
    model = EncoderOnlyEmbedderM3Model(
        EncoderOnlyEmbedderM3Runner.get_model(str(args.model_dir)),
        tokenizer=tokenizer,
        negatives_cross_device=False,
        temperature=0.02,
        sentence_pooling_method="cls",
        normalize_embeddings=True,
        unified_finetuning=True,
        use_self_distill=True,
        self_distill_start_step=0,
    )
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.p = 0.0
        if isinstance(getattr(layer, "dropout_prob", None), float):
            layer.dropout_prob = 0.0
    model = model.to(device).train()
    if args.sparse_training_library is not None:
        if __package__:
            from .sparse_training import enable_sparse_training
        else:
            from sparse_training import enable_sparse_training

        enable_sparse_training(model)
    model.step = 1  # Exercise the self-distillation loss on this fixed batch.
    inputs = {
        group: {key: value.to(device) for key, value in features.items()}
        for group, features in batch.items()
    }
    return model, inputs, device, digest, shapes, token_ids


def native_host_audit(torch):
    from torch_fl.native_host import enqueue_origins

    if torch.ops.flagos.cpu_fallback_allowed():
        raise RuntimeError("CPU fallback was enabled during the step")
    enqueues = enqueue_origins()
    if not enqueues["native"]:
        raise RuntimeError("The step did not use Native Host launches")
    return {
        "cpu_fallback_allowed": False,
        "launches": {
            origin: sum(kernels.values()) for origin, kernels in enqueues.items()
        },
        "kernels": enqueues,
    }


def encode_group(model, encode, features, restore_cuda_layout):
    if not restore_cuda_layout:
        return encode(features)

    def restore_layout(_module, _args, output):
        # CUDA reduces the passage projection gradient with the feature axis outermost.
        output.register_hook(
            lambda grad: grad.movedim(-1, 0).contiguous().movedim(0, -1)
        )

    with model.colbert_linear.register_forward_hook(restore_layout):
        return encode(features)


def forward_loss(torch, args, model, inputs, device):
    autocast = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if args.precision == "bf16"
        else nullcontext()
    )
    attention = nullcontext()
    if args.sdpa == "math":
        from torch.nn.attention import SDPBackend, sdpa_kernel

        attention = sdpa_kernel(SDPBackend.MATH)
    with autocast, attention:
        return model(**inputs).loss


def probe(args):
    model, inputs, device, digest, shapes, token_ids = prepare_workload(args)
    import torch

    result = {
        "device": str(device),
        "torch": str(torch.__version__),
        "precision": args.precision,
        "sdpa": args.sdpa,
        "deterministic": args.deterministic,
        "batch_sha256": digest,
        "input_shapes": shapes,
        "fused_sparse_training": args.sparse_training_library is not None,
        "values": {},
        "parameters_with_grad": [],
    }
    if not args.forward_backward_only:
        result["optimizer"] = {
            "name": "AdamW",
            "max_grad_norm": GRAD_CLIP_MAX_NORM,
            **ADAMW_OPTIONS,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    groups = iter(inputs)
    encode = model.encode

    def record(features):
        group = next(groups)
        encoded = encode_group(
            model,
            encode,
            features,
            args.colbert_passage_cuda_layout and group == "passages",
        )
        for name, tensor in zip(("dense", "sparse", "colbert"), encoded, strict=True):
            if tensor.device != device:
                raise RuntimeError(f"{group}.{name} was returned on {tensor.device}")
            result["values"][f"{group}.{name}"] = tensor.detach().cpu()
        return encoded

    model.encode = record
    try:
        loss = forward_loss(torch, args, model, inputs, device)
    finally:
        model.encode = encode
    result["values"]["loss"] = loss.detach().cpu()
    torch.save(result, args.output)
    print(f"Forward complete, loss {loss.detach().cpu().item():.8g}", flush=True)

    loss.backward()
    params = [(name, p) for name, p in model.named_parameters() if p.grad is not None]
    result["parameters_with_grad"] = [name for name, _ in params]
    if args.exact:
        result["fingerprints"] = {
            "parameters": {
                name: fingerprint(torch, param)
                for name, param in model.named_parameters()
            },
            "gradients": {
                name: fingerprint(torch, param.grad) for name, param in params
            },
        }
    result["values"]["gradient_samples"] = torch.cat(
        [sample_parameter(torch, name, p.grad, token_ids) for name, p in params]
    )
    initial = [sample_parameter(torch, name, p, token_ids) for name, p in params]
    result["values"]["initial_samples"] = torch.cat(initial)
    if args.forward_backward_only:
        norm = torch.nn.utils.get_total_norm(
            [param.grad for _, param in params], foreach=False
        )
    else:
        norm = torch.nn.utils.clip_grad_norm_(
            [param for _, param in params], max_norm=GRAD_CLIP_MAX_NORM, foreach=False
        )
    result["values"]["gradient_norm"] = norm.detach().cpu()
    if args.require_native_host and args.forward_backward_only:
        result["native_host"] = native_host_audit(torch)
    torch.save(result, args.output)
    print(
        f"Backward complete, gradient norm {norm.detach().cpu().item():.8g}", flush=True
    )
    if args.forward_backward_only:
        return

    if args.exact:
        result["fingerprints"]["optimizer_gradients"] = {
            name: fingerprint(torch, param.grad) for name, param in params
        }
    optimizer = torch.optim.AdamW([param for _, param in params], **ADAMW_OPTIONS)
    optimizer.step()
    if args.exact:
        result["fingerprints"]["updated_parameters"] = {
            name: fingerprint(torch, param) for name, param in model.named_parameters()
        }
    result["values"]["update_samples"] = torch.cat(
        [
            sample_parameter(torch, name, param, token_ids) - before
            for (name, param), before in zip(params, initial, strict=True)
        ]
    )
    if args.require_native_host:
        result["native_host"] = native_host_audit(torch)
    torch.save(result, args.output)
    print(f"AdamW update complete, saved {args.output}", flush=True)


def exact_matches(reference, candidate):
    mismatched = sorted(
        name
        for name in reference.keys() | candidate.keys()
        if reference.get(name) != candidate.get(name)
        or not reference.get(name, {}).get("finite")
    )
    return {
        "equal": bool(reference) and not mismatched,
        "matched": len(reference.keys() - set(mismatched)),
        "reference_count": len(reference),
        "candidate_count": len(candidate),
        "mismatched": mismatched,
    }


def compare(args):
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    import torch

    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        reference = torch.load(args.reference, map_location="cpu", weights_only=True)
        candidate = torch.load(args.candidate, map_location="cpu", weights_only=True)
    for key in ("batch_sha256", "precision"):
        if reference[key] != candidate[key]:
            raise ValueError(f"Cannot compare runs with different {key}.")
    ref_values = reference["values"]
    cand_values = candidate["values"]
    metrics = {}
    for name in sorted(ref_values.keys() & cand_values.keys()):
        ref = ref_values[name].double().flatten()
        value = cand_values[name].double().flatten()
        if ref_values[name].shape != cand_values[name].shape:
            metrics[name] = {"shape_match": False}
            continue
        finite = bool(ref.isfinite().all() and value.isfinite().all())
        if not finite:
            metrics[name] = {"finite": False}
            continue
        delta = (value - ref).abs()
        ref_norm = ref.norm().item()
        value_norm = value.norm().item()
        metrics[name] = {
            "finite": True,
            "reference_dtype": str(ref_values[name].dtype),
            "candidate_dtype": str(cand_values[name].dtype),
            "max_abs": delta.max().item(),
            "mean_abs": delta.mean().item(),
            "relative_l2": delta.norm().item() / ref_norm if ref_norm else None,
            "cosine": ref.dot(value).item() / (ref_norm * value_norm)
            if ref_norm and value_norm
            else None,
        }
        if ref.numel() == 1:
            metrics[name].update(reference=ref.item(), candidate=value.item())

    report = {
        "reference": {k: reference[k] for k in ("torch", "device", "precision")},
        "candidate": {k: candidate[k] for k in ("torch", "device", "precision")},
        "batch_sha256": reference["batch_sha256"],
        "matching_parameter_coverage": reference["parameters_with_grad"]
        == candidate["parameters_with_grad"],
        "missing_from_candidate": sorted(ref_values.keys() - cand_values.keys()),
        "metrics": metrics,
    }
    for side, run in (("reference", reference), ("candidate", candidate)):
        report[side]["fused_sparse_training"] = run.get("fused_sparse_training", False)
    if args.exact:
        if "fingerprints" not in reference or "fingerprints" not in candidate:
            raise ValueError("Both probes must finish backward with --exact.")
        policies = ("sdpa", "deterministic")
        ref_fingerprints = reference["fingerprints"]
        cand_fingerprints = candidate["fingerprints"]
        exact = report["exact"] = {
            "same_policy": all(reference[k] == candidate[k] for k in policies),
            "forward": exact_matches(
                {k: fingerprint(torch, ref_values[k]) for k in FORWARD_TENSORS},
                {k: fingerprint(torch, cand_values[k]) for k in FORWARD_TENSORS},
            ),
            **{
                key: exact_matches(ref_fingerprints[key], cand_fingerprints[key])
                for key in ("parameters", "gradients")
            },
        }
        exact["passed"] = (
            exact["same_policy"]
            and report["matching_parameter_coverage"]
            and all(
                exact[key]["equal"] for key in ("forward", "parameters", "gradients")
            )
        )
        if any(
            "optimizer" in run or "update_samples" in run["values"]
            for run in (reference, candidate)
        ):
            compare_optimizer(report, reference, candidate)
    print(json.dumps(report, indent=2))
    if args.exact and not report["exact"]["passed"]:
        raise SystemExit(1)


def compare_optimizer(report, reference, candidate):
    exact = report["exact"]
    ref = reference["fingerprints"]
    cand = candidate["fingerprints"]
    exact["same_optimizer"] = reference.get("optimizer") is not None and reference[
        "optimizer"
    ] == candidate.get("optimizer")
    exact["passed"] &= exact["same_optimizer"]
    for stage, expected in (
        ("optimizer_gradients", "gradients"),
        ("updated_parameters", "parameters"),
    ):
        check = exact[stage] = exact_matches(ref.get(stage, {}), cand.get(stage, {}))
        check["complete"] = all(
            run.get(stage, {}).keys() == run[expected].keys() for run in (ref, cand)
        )
        exact["passed"] &= check["equal"] and check["complete"]
    for side, run in (("reference", reference), ("candidate", candidate)):
        report[side]["optimizer"] = run.get("optimizer")
        fingerprints = run["fingerprints"]
        report[side]["changed_parameters"] = sum(
            fingerprints["parameters"].get(name) != value
            for name, value in fingerprints.get("updated_parameters", {}).items()
        )


def add_candidate_options(parser):
    parser.add_argument(
        "--require-native-host",
        action="store_true",
        help="Require CPU PyTorch and the Torch-FL Native Host backend.",
    )
    parser.add_argument(
        "--sparse-training-library",
        type=Path,
        help="Opt into the fused FP32 NVIDIA sparse head with this benchmark shared library.",
    )
    parser.add_argument(
        "--operator-library",
        action="append",
        type=Path,
        default=[],
        help="Load an opt-in ATen operator shared library. Repeat to specify load order.",
    )
    parser.add_argument(
        "--colbert-passage-cuda-layout",
        action="store_true",
        help="Use the CUDA reference's passage projection gradient layout.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    run = commands.add_parser("probe")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--device", required=True, choices=["cpu", "cuda:0", "flagos:0"])
    run.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    run.add_argument("--sdpa", choices=["default", "math"], default="default")
    run.add_argument("--deterministic", action="store_true")
    run.add_argument("--forward-backward-only", action="store_true")
    add_candidate_options(run)
    run.add_argument(
        "--exact",
        action="store_true",
        help="Fingerprint every parameter and gradient, including after AdamW.",
    )
    run.add_argument("--output", type=Path, required=True)
    run.set_defaults(func=probe)
    diff = commands.add_parser("compare")
    diff.add_argument("--reference", type=Path, required=True)
    diff.add_argument("--candidate", type=Path, required=True)
    diff.add_argument(
        "--exact",
        action="store_true",
        help="Require bitwise equality through the last executed step.",
    )
    diff.set_defaults(func=compare)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
