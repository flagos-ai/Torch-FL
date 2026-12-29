#!/usr/bin/env python3
"""S600 A3 decode benchmark for Qwen3-0.6B (P'/A1/QK4/QK4-A2/T1-T3).

Same protocol as the A3 acceptance run: 8 warmup steps (token 576) followed
by 24 greedy decode steps; the 24 generated tokens must match the reference
sequence ending in token 389.  Prints ms/token and (with --stats) the
per-phase breakdown produced by the C++ side (FLAGOS_S600_A3_STATS=1).

Quick start (on the S600 board, after installing the model package and
exporting the weights; see docs/vendors/bpu/s600_a3_decode.md):

    FLAGOS_ACCELERATOR=bpu FLAGOS_DISABLE_CUDA_SHIM=1 \
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    S600OPS_LIB=~/s600ops_bcat/libs600ops.so \
    FLAGOS_S600_A3=1 \
    python benchmarks/s600_a3_decode.py --model ~/models/Qwen3-0.6B

The model package (FLAGOS_S600_A3_MODELS) and the weights
(FLAGOS_S600_A3_WEIGHTS) default to the cache paths below and can be
overridden with the environment; --stats prints one FD_A3_DECODE line per
decoded token.  On a machine without the BPU runtime, or without the model
package / HF weights, the benchmark prints SKIP and exits 0.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_MODEL_PKG = "~/.cache/torch_fl/s600ops/models/qwen3-0.6b-a3-0.3.0"
DEFAULT_WEIGHTS = "~/.cache/torch_fl/s600ops/weights/qwen3-0.6b-a3-0.3.0"
DEFAULT_HF_MODEL = "~/models/Qwen3-0.6B"

WARMUP_TOKENS = 8
WARMUP_ID = 576
DECODE_TOKENS = 24
MAX_A3_POSITIONS = 64
EXPECTED_LAST = 389
EXPECTED_TOKENS = [
    38297,
    525,
    3897,
    553,
    279,
    1196,
    11,
    773,
    807,
    525,
    537,
    311,
    387,
    21774,
    13,
    576,
    1196,
    374,
    311,
    4226,
    279,
    3405,
    3118,
    389,
]


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "")
    return value if value != "" else default


def _expand(path: str) -> str:
    return os.path.expanduser(path)


def _skip(reason: str) -> int:
    print(f"SKIP: {reason}")
    return 0


def _resolve_paths():
    models = _expand(_env("FLAGOS_S600_A3_MODELS", DEFAULT_MODEL_PKG))
    weights = _expand(_env("FLAGOS_S600_A3_WEIGHTS", DEFAULT_WEIGHTS))
    pdir = _expand(_env("FLAGOS_S600_A3_P_DIR", f"{models}/a3qkv8s_k"))
    a1dir = _expand(_env("FLAGOS_S600_A3_A1_DIR", f"{models}/a1q4b"))
    a2dir = _expand(_env("FLAGOS_S600_A3_A2_DIR", f"{models}/a2qk4a"))
    tdirs = [
        _expand(_env(f"FLAGOS_S600_A3_T{i}_DIR", f"{models}/a3_t{i}"))
        for i in (1, 2, 3)
    ]
    tables = [
        _expand(_env("FLAGOS_S600_A3_QKTAB", f"{models}/qktab.bin")),
        _expand(_env("FLAGOS_S600_A3_SK", f"{models}/a3_sK.bin")),
        _expand(_env("FLAGOS_S600_A3_SV", f"{models}/a3_sV.bin")),
    ]
    w2 = _expand(_env("FLAGOS_S600_A3_W2_DIR", f"{weights}/w2"))
    qkv = _expand(_env("FLAGOS_S600_A3_QKV_WEIGHTS", f"{weights}/qkv"))
    norm = _expand(_env("FLAGOS_S600_A3_NORM_WEIGHTS", f"{weights}/norm"))
    return {
        "models": models,
        "weights": weights,
        "pdir": pdir,
        "a1dir": a1dir,
        "a2dir": a2dir,
        "tdirs": tdirs,
        "tables": tables,
        "w2": w2,
        "qkv": qkv,
        "norm": norm,
    }


def _check_package(paths) -> list[str]:
    """Return the list of missing files (empty = complete package)."""
    missing: list[str] = []
    for d, what in (
        (paths["pdir"], "P' model dir (FLAGOS_S600_A3_P_DIR)"),
        (paths["a1dir"], "A1 model dir (FLAGOS_S600_A3_A1_DIR)"),
        (paths["a2dir"], "A2 model dir (FLAGOS_S600_A3_A2_DIR)"),
        *[
            (d, f"T{i} model dir (FLAGOS_S600_A3_T{i}_DIR)")
            for i, d in enumerate(paths["tdirs"], 1)
        ],
    ):
        if not os.path.isfile(os.path.join(d, "meta.txt")):
            missing.append(f"  - [{what}] {d}/meta.txt")
    for f, what in zip(
        paths["tables"],
        (
            "rope/qknorm tables (FLAGOS_S600_A3_QKTAB)",
            "K scale table (FLAGOS_S600_A3_SK)",
            "V scale table (FLAGOS_S600_A3_SV)",
        ),
    ):
        if not os.path.isfile(f):
            missing.append(f"  - [{what}] {f}")
    for f, what in (
        (f"{paths['w2']}/lay00_o_bcat.bin", "W2 weights (FLAGOS_S600_A3_W2_DIR)"),
        (f"{paths['w2']}/lay00_gate_bcat.bin", "W2 weights (FLAGOS_S600_A3_W2_DIR)"),
        (f"{paths['w2']}/lay00_down_bcat.bin", "W2 weights (FLAGOS_S600_A3_W2_DIR)"),
        (
            f"{paths['qkv']}/lay00_q0_Whi.bin",
            "A3 QKV weights (FLAGOS_S600_A3_QKV_WEIGHTS)",
        ),
        (
            f"{paths['norm']}/lay00_postnorm.bin",
            "norm weights (FLAGOS_S600_A3_NORM_WEIGHTS)",
        ),
        (
            f"{paths['norm']}/final_norm.bin",
            "norm weights (FLAGOS_S600_A3_NORM_WEIGHTS)",
        ),
    ):
        if not os.path.isfile(f):
            missing.append(f"  - [{what}] {f}")
    return missing


def _bpu_unavailable_reason() -> str | None:
    """None when the BPU runtime looks usable, else a SKIP reason."""
    accel = os.environ.get("FLAGOS_ACCELERATOR", "")
    if accel != "bpu":
        return (
            "FLAGOS_ACCELERATOR is "
            f"{accel!r}, not 'bpu' (the S600 A3 pipeline runs only on the "
            "D-Robotics RDK BPU board; set FLAGOS_ACCELERATOR=bpu)"
        )
    try:
        import torch  # noqa: F401
        import torch_fl  # noqa: F401
        from torch_fl.accelerator.bpu.s600_exec import Qwen3DecodeExecutor  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on the board wheel
        return f"BPU torch_fl runtime is not importable: {exc}"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model",
        default=_env("FLAGOS_S600_A3_HF_MODEL", DEFAULT_HF_MODEL),
        help="Qwen3-0.6B HF checkpoint directory (fp16 weights + config)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=WARMUP_TOKENS,
        help="number of warmup steps with token 576 (default 8)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DECODE_TOKENS,
        help="number of greedy decode steps to time (default 24)",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="enable FLAGOS_S600_A3_STATS=1 (per-token FD_A3_DECODE breakdown)",
    )
    parser.add_argument(
        "--skip-token-check",
        action="store_true",
        help="only report timing; do not fail when tokens differ (debug)",
    )
    args = parser.parse_args()
    if args.warmup < 0 or args.steps < 1:
        parser.error("--warmup must be >= 0 and --steps must be >= 1")
    if args.warmup + args.steps > MAX_A3_POSITIONS:
        parser.error(
            f"--warmup + --steps must be <= {MAX_A3_POSITIONS} positions "
            f"(A3 supports positions [0, {MAX_A3_POSITIONS}))"
        )

    reason = _bpu_unavailable_reason()
    if reason is not None:
        return _skip(reason)

    paths = _resolve_paths()
    missing = _check_package(paths)
    if missing:
        print("SKIP: A3 model package / weights not installed:")
        print("\n".join(missing))
        print(
            "  model package root : "
            f"{paths['models']}  (FLAGOS_S600_A3_MODELS)\n"
            "  weights root       : "
            f"{paths['weights']}  (FLAGOS_S600_A3_WEIGHTS)\n"
            "  see docs/vendors/bpu/s600_a3_decode.md#installing-the-model-package"
        )
        return 0

    hf_model = os.path.expanduser(args.model)
    if not os.path.isdir(hf_model):
        return _skip(
            f"HF checkpoint directory not found: {hf_model} "
            "(pass --model or set FLAGOS_S600_A3_HF_MODEL)"
        )

    import torch
    from transformers import AutoModelForCausalLM
    from torch_fl.accelerator.bpu.s600_exec import Qwen3DecodeExecutor

    if args.stats:
        os.environ["FLAGOS_S600_A3_STATS"] = "1"

    try:
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_pretrained(
            hf_model, dtype=torch.float16
        ).eval()
        model.to("flagos")
        executor = Qwen3DecodeExecutor(model, max_seq=320)
        # Mirror dec_tok_a3.py: with A3's default FREE_F16 the executor drops the
        # last Python references itself inside build_full_device(); dropping the
        # caller-side handle first lets gc reclaim the f16 weights before FdCreate.
        del model
        gc.collect()
        executor.build_full_device()

        for _ in range(args.warmup):
            executor.step_fd_token(WARMUP_ID)

        n = args.steps
        t0 = time.perf_counter()
        token = WARMUP_ID
        tokens: list[int] = []
        for _ in range(n):
            token = executor.step_fd_token(token)
            tokens.append(token)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        print(f"FAIL: A3 decode failed: {exc}")
        return 1
    ms_per_token = elapsed_ms / n

    last_ok = token == EXPECTED_LAST
    if n == DECODE_TOKENS:
        matched = sum(a == b for a, b in zip(tokens, EXPECTED_TOKENS))
        match_desc = f"{matched}/{n}"
        exact = last_ok and matched == n
    else:
        match_desc = "n/a"
        exact = last_ok

    print(
        f"A3 decode: {n} tokens in {elapsed_ms:.1f} ms "
        f"-> {ms_per_token:.2f} ms/token, {1000.0 / ms_per_token:.1f} tok/s"
    )
    print(f"tokens ({match_desc}): {tokens}")
    print(
        "PASS" if (exact or args.skip_token_check) else "FAIL",
        f"(last token {token}, expected {EXPECTED_LAST})",
    )
    return 0 if (exact or args.skip_token_check) else 1


if __name__ == "__main__":
    raise SystemExit(main())
