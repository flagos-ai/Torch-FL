# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Manual optional-FA2 test: stock CUDA torch 2.10 H100 golden vs torch_fl/FlagOS check."""

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
CASES = [(64, 128), (64, 512), (128, 128), (128, 512)]
STEPS = 100


def digest(t):
    h = hashlib.sha256(str((t.dtype, tuple(t.shape))).encode())
    h.update(
        t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    )
    return h.hexdigest()


def opt_digest(opt):
    vals = [(k, v) for st in opt.state.values() for k, v in sorted(st.items())]
    return hashlib.sha256(
        "".join(
            f"{k}:{digest(v) if isinstance(v, torch.Tensor) else repr(v)}"
            for k, v in vals
        ).encode()
    ).hexdigest()


def require_device(device, *tensors):
    if any(
        not isinstance(t, torch.Tensor) or t.device.type != device.type for t in tensors
    ):
        raise AssertionError(f"missing/off-device tensor: expected {device.type}")


def flash_sdpa(q, k, v, causal):
    out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    if q.device.type == "cuda":
        assert "FlashAttention" in type(out.grad_fn).__name__
    return out


def collect(device):
    torch.use_deterministic_algorithms(True)
    sdpa = {}
    for i, (d, s) in enumerate(CASES):
        for causal in (False, True):
            gen = torch.Generator(device="cpu").manual_seed(1000 + 2 * i + int(causal))
            q, k, v = [
                torch.randn(1, 4, s, d, generator=gen)
                .to(torch.bfloat16)
                .to(device)
                .requires_grad_()
                for _ in range(3)
            ]
            out = flash_sdpa(q, k, v, causal)
            out.float().square().mean().backward()
            require_device(device, out, q.grad, k.grad, v.grad)
            key = f"D{d}_S{s}_{'causal' if causal else 'noncausal'}"
            sdpa[key] = {
                n: digest(t)
                for n, t in zip(
                    ("out", "dq", "dk", "dv"), (out, q.grad, k.grad, v.grad)
                )
            }
    torch.manual_seed(42)
    w = torch.nn.Parameter(torch.randn(64, 64, dtype=torch.float32).to(device))
    opt = torch.optim.AdamW([w], lr=1e-4, foreach=False, fused=False)
    train = []
    for _ in range(STEPS):
        x = torch.randn(384, 64).div(8).to(device)
        opt.zero_grad(set_to_none=True)
        q, k, v = (
            torch.mm(x.to(torch.bfloat16), w.to(torch.bfloat16))
            .reshape(3, 1, 1, 128, 64)
            .unbind(0)
        )
        out = flash_sdpa(q, k, v, False)
        loss = out.float().square().mean()
        loss.backward()
        opt.step()
        require_device(
            device,
            q,
            k,
            v,
            out,
            loss,
            w,
            w.grad,
            opt.state[w]["exp_avg"],
            opt.state[w]["exp_avg_sq"],
        )
        train.append(
            {
                "loss": digest(loss),
                "grad": digest(w.grad),
                "weight": digest(w),
                "state": opt_digest(opt),
            }
        )
    benchmark(device)
    return {"sdpa": sdpa, "train": train}


def compare(want, got):
    bad = [
        (c, n)
        for c, f in want["sdpa"].items()
        for n, v in f.items()
        if got["sdpa"].get(c, {}).get(n) != v
    ]
    bad += [
        (i, n)
        for i, (r, g) in enumerate(zip(want["train"], got["train"]), 1)
        for n in ("loss", "grad", "weight", "state")
        if r.get(n) != g.get(n)
    ]
    if (
        want["sdpa"] != got["sdpa"]
        or bad
        or set(want["sdpa"]) != set(got["sdpa"])
        or len(want["train"]) != STEPS
        or len(got["train"]) != STEPS
    ):
        raise AssertionError(f"mismatch: {bad[:1]}")


def benchmark(device):
    torch.manual_seed(11)
    x = torch.randn(384, 64).div(8).to(device)
    w = torch.nn.Parameter(torch.randn(64, 64, dtype=torch.float32).to(device))

    def step():
        w.grad = None
        q, k, v = (
            torch.mm(x.to(torch.bfloat16), w.to(torch.bfloat16))
            .reshape(3, 1, 1, 128, 64)
            .unbind(0)
        )
        flash_sdpa(q, k, v, False).float().square().mean().backward()

    for _ in range(10):
        step()
    sync = getattr(torch, device.type).synchronize

    def timed():
        sync()
        t0 = time.perf_counter()
        step()
        sync()
        return time.perf_counter() - t0

    times = [timed() for _ in range(50)]
    print(
        f"{device.type} forward+backward median: {statistics.median(times) * 1e3:.3f} ms"
    )


def reference(path):
    if (
        not torch.__version__.startswith("2.10")
        or torch.version.cuda is None
        or "torch_fl" in sys.modules
        or not torch.cuda.is_available()
        or "H100" not in torch.cuda.get_device_name(0)
    ):
        raise RuntimeError("reference needs stock CUDA torch 2.10 on H100")
    device = torch.device("cuda")
    golden = {
        "meta": {"torch": torch.__version__, "device": torch.cuda.get_device_name(0)},
        **collect(device),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(golden, indent=2) + "\n")
    print(f"wrote golden JSON: {path}")


def check_no_cuda_libs():
    if any(
        x in Path("/proc/self/maps").read_text()
        for x in ("libtorch_cuda", "libc10_cuda")
    ):
        raise AssertionError("CUDA torch libs loaded")


def check(path):
    import torch_fl  # noqa: F401

    device = torch.device("flagos")
    assert not torch._C._has_cuda and not torch.ops.flagos.cpu_fallback_allowed()
    probe = torch.ones(1, device=device)
    if "torch_fl" not in sys.modules or probe.device.type != device.type:
        raise AssertionError(f"torch_fl/flagos unavailable: {probe.device}")
    check_no_cuda_libs()
    golden = json.loads(Path(path).read_text())
    if not (
        str(golden.get("meta", {}).get("torch", "")).startswith("2.10")
        and "H100" in str(golden.get("meta", {}).get("device", ""))
    ):
        raise AssertionError("golden is not stock CUDA torch 2.10 H100 output")
    compare(golden, collect(device))
    check_no_cuda_libs()
    print(f"PASS: torch_fl/flagos matches {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--reference",
        metavar="PATH",
        help="write stock CUDA torch 2.10 H100 golden JSON",
    )
    group.add_argument(
        "--check", metavar="PATH", help="check torch_fl/flagos against golden JSON"
    )
    args = parser.parse_args()
    (reference if args.reference else check)(args.reference or args.check)
