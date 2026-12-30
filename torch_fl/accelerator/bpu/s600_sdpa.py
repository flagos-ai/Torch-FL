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

"""Explicit SDPA decomposition for the S600 / flagos backend.

The stock PyTorch SDPA math path (used on PrivateUse1 because there is no
flash kernel) scales the transposed key ``[B, H, D, N]`` by the softmax scale.
At ``kv_len=65`` with 16 heads and D=128 that is 16*128*65 = 133120 f32
elements, already above the largest VPU ``binary.mul`` bucket (131072), and at
``kv_len=2048`` it is 4.2M elements -- scaling the key cannot work for long
contexts.

This module implements the same math but scales **Q** (``[B, H, T, D]``, only
2048 elements for a decode token), then runs QK bmm -> optional additive mask
-> row softmax -> PV bmm -> cast:

    qf = q.float() * scale
    scores = matmul(qf, k.float().T)          # TAE bmm (long kv_len supported)
    scores = scores + attn_mask               # [B, H, 1, kv_len], small
    probs = softmax(scores, dim=-1)           # s600_vpu_row_softmax_f32
    out = matmul(probs, v.float()).to(q.dtype) # TAE bmm

For short contexts this is numerically equivalent to the stock SDPA math; for
long contexts it is the only shape-safe decomposition.  ``install()`` patches
``torch.nn.functional.scaled_dot_product_attention`` for flagos tensors so the
eager model path uses it too (set ``FLAGOS_S600_SDPA=0`` to disable).
"""

from __future__ import annotations

import math
import os
from typing import Optional

import torch

_ORIG_SDPA = None
_INSTALLED = False
_NEG_INF = float("-inf")


def _orig_sdpa():
    global _ORIG_SDPA
    if _ORIG_SDPA is None:
        _ORIG_SDPA = torch.nn.functional.scaled_dot_product_attention
    return _ORIG_SDPA


def _expand_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    """Repeat KV heads to match Q heads (HF repeat_kv ordering)."""
    if k.shape[1] == q.shape[1]:
        return k, v
    if q.shape[1] % k.shape[1] != 0:
        raise ValueError(
            f"SDPA: q heads {q.shape[1]} not divisible by k heads {k.shape[1]}"
        )
    n_rep = q.shape[1] // k.shape[1]
    if k.shape[1] != v.shape[1]:
        raise ValueError("SDPA: GQA requires the same number of K and V heads")

    def repeat(x):
        b, heads, n, d = x.shape
        return (
            x.unsqueeze(2).expand(b, heads, n_rep, n, d).reshape(b, heads * n_rep, n, d)
        )

    return repeat(k), repeat(v)


def _causal_additive_mask(t: int, n: int, device, dtype=torch.float32):
    # Upper-left causal: query i may attend key j <= i.  Built with ops the
    # BPU backend already supports (arange / where); rows > n are all valid,
    # matching PyTorch's upper-left causal alignment.
    i = torch.arange(t, device=device).unsqueeze(1)
    j = torch.arange(n, device=device).unsqueeze(0)
    return torch.where(
        j > i,
        torch.full((t, n), _NEG_INF, device=device, dtype=dtype),
        torch.zeros((t, n), device=device, dtype=dtype),
    )


def s600_sdpa_math(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """Explicit SDPA math; called only for flagos tensors."""
    if query.dim() != 4 or dropout_p != 0.0 or (attn_mask is not None and is_causal):
        return _orig_sdpa()(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )
    q = query.to(torch.float32)
    k = key.to(torch.float32)
    v = value.to(torch.float32)
    if enable_gqa:
        k, v = _expand_gqa(q, k, v)
    if scale is None:
        scale = 1.0 / math.sqrt(query.shape[-1])
    q = q * float(scale)
    scores = torch.matmul(q, k.transpose(-2, -1))
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, _NEG_INF)
        else:
            scores = scores + attn_mask.to(torch.float32)
    elif is_causal:
        t = q.shape[2]
        n = k.shape[2]
        scores = scores + _causal_additive_mask(t, n, q.device)
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v)
    return out.to(query.dtype)


def install() -> None:
    """Patch F.scaled_dot_product_attention for flagos tensors (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return
    if os.environ.get("FLAGOS_S600_SDPA", "1") in ("0", "false", "False"):
        return
    f = torch.nn.functional
    orig = f.scaled_dot_product_attention
    global _ORIG_SDPA
    _ORIG_SDPA = orig

    def _sdpa_wrapper(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=None,
        enable_gqa=False,
    ):
        # Keep Dynamo's graph as an ordinary scaled_dot_product_attention
        # call during tracing: the s600 backend's _pass_sdpa replaces it with
        # s600.sdpa, whose runtime implementation uses s600_sdpa_math.  Only
        # the eager path goes through the explicit decomposition here.
        if torch.compiler.is_compiling() or isinstance(query, torch.fx.Proxy):
            return orig(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                enable_gqa=enable_gqa,
            )
        try:
            dev = query.device
            on_flagos = getattr(dev, "type", None) == "flagos"
        except Exception:
            on_flagos = False
        if not on_flagos:
            try:
                return orig(
                    query,
                    key,
                    value,
                    attn_mask=attn_mask,
                    dropout_p=dropout_p,
                    is_causal=is_causal,
                    scale=scale,
                    enable_gqa=enable_gqa,
                )
            except TypeError:
                return orig(
                    query,
                    key,
                    value,
                    attn_mask=attn_mask,
                    dropout_p=dropout_p,
                    is_causal=is_causal,
                    scale=scale,
                )
        return s600_sdpa_math(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )

    f.scaled_dot_product_attention = _sdpa_wrapper
    _INSTALLED = True
