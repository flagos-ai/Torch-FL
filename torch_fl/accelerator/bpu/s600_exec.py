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

"""Qwen3 decode plan executor (semantic replay, static slots + static KV).

First executable consumer of the S600Plan IR:

* weights and runtime inputs are bound through ``ArgSlot``s / static
  ``BufferSlot``s; the static KV cache is one ``kv`` BufferSlot per K/V with
  ``kv_offset(layer, kv_len)`` addressing (token-major [L, max_seq, H, D]);
* per-layer intermediates live in preallocated activation slots (fixed shapes);
  attention scores/probs use dynamic slots because their last dim is kv_len;
* host-side pieces are explicit plan tasks: embedding, residual add, RoPE
  (host-precomputed cos/sin tables), kv_write, casts and argmax;
* TAE mm / long TAE bmm / long softmax / own silu_mul are reached through the
  existing Torch-FL ops so the executor exercises the real kernels, not a
  Python model copy.

This is decode-only (q_len=1) for now; prefill is used to initialise the static
KV cache, and synthetic KV fill enables long-context (65..2048) replay without
generating thousands of tokens.  The FX lowering path (``s600_lower.py``) uses
the same IR; wiring its slot table into this executor is the next step, and
C++ slot allocation + TAE multi-core batch are planned on top of it.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

import torch

import torch_fl

from .s600_plan import ArgSlot, BufferSlot, S600Plan, Task

__all__ = ["Qwen3DecodeExecutor"]


def _env_flag(name: str, default: bool = False) -> bool:
    """Parse a boolean FLAGOS_* environment variable ("" = default)."""
    value = os.environ.get(name, "")
    if value == "":
        return default
    return value != "0"


def _a3_free16_enabled() -> bool:
    """Whether build_full_device should drop f16 weights for the A3 path.

    ``FLAGOS_S600_A3_FREE_F16`` defaults to on only while A3 is enabled; with
    A3 off it is ignored so the legacy FD path always receives the real f16
    weights and KV cache even if the variable is left set in the environment.
    """
    if not _env_flag("FLAGOS_S600_A3", False):
        return False
    return _env_flag("FLAGOS_S600_A3_FREE_F16", True)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


class Qwen3DecodeExecutor:
    """Executes a Qwen3 decode step from a static S600Plan."""

    def __init__(self, model: Any, max_seq: int = 2048, device: Optional[Any] = None):
        self.model = model
        self.cfg = model.config
        self.device = device if device is not None else torch.device("flagos")
        self.max_seq = int(max_seq)
        self.batch_cores = int(os.environ.get("FLAGOS_S600_BATCH_CORES", "4"))
        self.n_layers = int(self.cfg.num_hidden_layers)
        self.hidden = int(self.cfg.hidden_size)
        self.n_heads = int(self.cfg.num_attention_heads)
        self.n_kv = int(getattr(self.cfg, "num_key_value_heads", self.n_heads))
        self.head_dim = int(getattr(self.cfg, "head_dim", self.hidden // self.n_heads))
        self.inter = int(self.cfg.intermediate_size)
        self.vocab = int(self.cfg.vocab_size)
        self.n_rep = self.n_heads // self.n_kv
        self.eps = float(getattr(self.cfg, "rms_norm_eps", 1e-6))
        self.scale = float(
            getattr(
                model.model.layers[0].self_attn,
                "scaling",
                self.head_dim**-0.5,
            )
        )
        self.use_bmm_f16 = False
        if os.environ.get("FLAGOS_S600_BMM_F16", "1") != "0":
            avail = getattr(torch_fl._C, "_s600_tae_bmm_f16_available", None)
            if avail is not None:
                self.use_bmm_f16 = bool(avail())
        self.use_pv_f32 = False
        if (
            self.use_bmm_f16
            and os.environ.get("FLAGOS_S600_BMM_F16_PV_F32", "0") != "0"
        ):
            avail32 = getattr(torch_fl._C, "_s600_tae_bmm_f16_pv_f32_available", None)
            if avail32 is not None:
                self.use_pv_f32 = bool(avail32())
        self.use_bmm_f16_async = False
        if (
            self.use_bmm_f16
            and not self.use_pv_f32
            and os.environ.get("FLAGOS_S600_BMM_F16_ASYNC", "0") != "0"
        ):
            avail_async = getattr(
                torch_fl._C, "_s600_tae_bmm_f16_async_available", None
            )
            if avail_async is not None:
                self.use_bmm_f16_async = bool(avail_async())
        self._runtime_reset_pending = (
            os.environ.get("FLAGOS_S600_RUNTIME_RESET", "1") != "0"
        )
        self.position = 0
        self.last_token: Optional[int] = None
        self._last_logits_cpu: Optional[torch.Tensor] = None
        self.profile_enabled = os.environ.get("FLAGOS_S600_PROFILE", "0") not in (
            "",
            "0",
        )
        self._fd_plan = None
        self.last_timings: Dict[str, float] = {}
        self.last_sub_timings: Dict[str, float] = {}
        self.last_total_s: float = 0.0
        self.last_python_overhead_s: float = 0.0

        # Feature detection must happen before _build_plan: the plan shape
        # differs when the fused own qknorm+rope kernel is used.
        self.use_own_rmsnorm = False
        avail = getattr(torch_fl._C, "_s600_own_rmsnorm_available", None)
        if avail is not None:
            self.use_own_rmsnorm = bool(avail())
        self.use_own_rope = False
        avail_rope = getattr(torch_fl._C, "_s600_own_rope_available", None)
        if avail_rope is not None:
            self.use_own_rope = bool(avail_rope())
        f16tab = getattr(torch_fl._C, "_s600_own_rope_f16_table", None)
        self.own_rope_f16_table = bool(f16tab()) if f16tab is not None else False
        qk_avail = getattr(torch_fl._C, "_s600_own_qknorm_available", None)
        self.use_qknorm = bool(
            self.use_own_rmsnorm
            and self.use_own_rope
            and os.environ.get("FLAGOS_S600_QKNORM_OWN", "1") != "0"
            and qk_avail is not None
            and qk_avail()
        )
        self.use_fuse_attn = bool(
            self.use_bmm_f16
            and not self.use_pv_f32
            and not self.use_bmm_f16_async
            and os.environ.get("FLAGOS_S600_FUSE_ATTN", "1") != "0"
            and getattr(torch_fl._C, "_s600_attn_f16_out", None) is not None
        )
        ar_avail = getattr(torch_fl._C, "_s600_own_add_rmsnorm_available", None)
        self.use_add_rmsnorm = bool(
            self.use_own_rmsnorm
            and os.environ.get("FLAGOS_S600_ADD_RMSNORM_OWN", "1") != "0"
            and ar_avail is not None
            and ar_avail()
        )

        self._build_plan()
        self._allocate()
        self._build_rope_tables()

    # ------------------------------------------------------------------
    # Plan construction: weights/inputs -> ArgSlot/BufferSlot, operations ->
    # Tasks, static KV -> one BufferSlot per K and V.
    # ------------------------------------------------------------------
    def _build_plan(self) -> None:
        plan = S600Plan(phase="decode", batch=1, q_len=1, dtype="f16")
        plan.kv_bucket_edges = (17, 64, 128, 256, 512, 1024, 2048, 4096)
        self.plan = plan
        self.slot_by_name: Dict[str, int] = {}
        self.weight_tensors: Dict[int, torch.Tensor] = {}
        self.weight_slots: Dict[str, int] = {}
        self.static_buffers: Dict[int, torch.Tensor] = {}
        self.dynamic_slots: Dict[int, torch.Tensor] = {}
        next_arg = 0

        def add_buf(
            name: str, kind: str, shape, dtype: str = "f16", static: bool = True
        ) -> int:
            bid = len(plan.buffers)
            plan.add_buffer(
                BufferSlot(id=bid, kind=kind, shape=tuple(shape), dtype=dtype)
            )
            self.slot_by_name[name] = bid
            if static:
                dt = {
                    "f16": torch.float16,
                    "f32": torch.float32,
                    "i64": torch.int64,
                }.get(dtype, torch.float16)
                self.static_buffers[bid] = torch.empty(
                    tuple(shape), dtype=dt, device=self.device
                )
            return bid

        def add_weight(name: str, tensor: torch.Tensor) -> int:
            nonlocal next_arg
            bid = len(plan.buffers)
            plan.add_buffer(
                BufferSlot(
                    id=bid,
                    kind="weight",
                    shape=tuple(tensor.shape),
                    dtype="f16",
                )
            )
            plan.argslots.append(
                ArgSlot(name=name, kind="tensor", dtype="f16", index=next_arg)
            )
            next_arg += 1
            self.weight_slots[name] = bid
            self.weight_tensors[bid] = tensor
            return bid

        # --- static KV slots (head-major: [layers, heads, max_seq, dim]) ---
        # Head-major makes each layer's K/V slice [heads, kv_len, dim] free of
        # a head<->seq transpose when feeding attention; the plan's kv_offset
        # still addresses (layer, kv_len, head) via the same formula.
        kv_shape = (self.n_layers, self.n_heads, self.max_seq, self.head_dim)
        for nm in ("kv_k", "kv_v"):
            bid = len(plan.buffers)
            plan.add_buffer(
                BufferSlot(
                    id=bid,
                    kind="kv",
                    shape=kv_shape,
                    dtype="f16",
                    base=0,
                    layer_stride=self.n_heads * self.max_seq * self.head_dim,
                    token_stride=self.head_dim,
                    head_stride=self.max_seq * self.head_dim,
                    max_len=self.max_seq,
                    num_layers=self.n_layers,
                    n_heads=self.n_heads,
                    head_dim=self.head_dim,
                )
            )
            self.slot_by_name[nm] = bid
        self.kv_k_slot = self.slot_by_name["kv_k"]
        self.kv_v_slot = self.slot_by_name["kv_v"]

        # --- activation / runtime input slots ---
        s_hidden = add_buf("hidden", "activation", (1, 1, self.hidden))
        s_norm = add_buf("norm", "activation", (1, 1, self.hidden))
        s_q = add_buf("q", "activation", (1, self.n_heads, 1, self.head_dim))
        s_k = add_buf("k", "activation", (1, self.n_kv, 1, self.head_dim))
        s_v = add_buf("v", "activation", (1, self.n_kv, 1, self.head_dim))
        s_qn = add_buf("qn", "activation", (1, self.n_heads, 1, self.head_dim))
        s_kn = add_buf("kn", "activation", (1, self.n_kv, 1, self.head_dim))
        s_attn = add_buf("attn_ctx", "activation", (1, 1, self.n_heads * self.head_dim))
        s_proj = add_buf("proj", "activation", (1, 1, self.hidden))
        s_gate = add_buf("gate", "activation", (1, 1, self.inter))
        s_up = add_buf("up", "activation", (1, 1, self.inter))
        s_mlp = add_buf("mlp", "activation", (1, 1, self.inter))
        s_logits = add_buf("logits", "output", (1, 1, self.vocab))
        s_tok = add_buf("token", "input", (1, 1), dtype="i64")
        # dynamic slots (last dim depends on kv_len)
        s_scores = add_buf(
            "scores",
            "activation",
            (1, self.n_heads, 1, self.max_seq),
            dtype="f32",
            static=False,
        )
        s_probs = add_buf(
            "probs",
            "activation",
            (1, self.n_heads, 1, self.max_seq),
            dtype="f32",
            static=False,
        )
        self.slots = dict(
            hidden=s_hidden,
            norm=s_norm,
            q=s_q,
            k=s_k,
            v=s_v,
            qn=s_qn,
            kn=s_kn,
            attn=s_attn,
            proj=s_proj,
            gate=s_gate,
            up=s_up,
            mlp=s_mlp,
            logits=s_logits,
            token=s_tok,
            scores=s_scores,
            probs=s_probs,
        )

        # --- bind all model parameters as weight slots / ArgSlots ---
        for name, p in self.model.named_parameters():
            add_weight(name, p.detach())
        # Tied embeddings: named_parameters(remove_duplicate=True) may omit
        # lm_head.weight; share the embed_tokens table in that case.
        if "lm_head.weight" not in self.weight_slots:
            for cand in ("model.embed_tokens.weight", "embed_tokens.weight"):
                if cand in self.weight_slots:
                    self.weight_slots["lm_head.weight"] = self.weight_slots[cand]
                    break

        def w(name: str) -> int:
            return self.weight_slots[name]

        def task(kind: str, kernel: str, inputs, outputs, *scalars: Any):
            plan.add_task(
                Task(kind, kernel, tuple(inputs), tuple(outputs), tuple(scalars))
            )

        # embedding of the input token
        task("embedding", "host_embedding", (s_tok,), (s_hidden,))

        if self.use_add_rmsnorm:
            task(
                "rmsnorm",
                "s600.rmsnorm",
                (s_hidden, w("model.layers.0.input_layernorm.weight")),
                (s_norm,),
                self.eps,
                0,
                "input",
            )
        for lay in range(self.n_layers):
            pre = f"model.layers.{lay}."
            if not self.use_add_rmsnorm:
                task(
                    "rmsnorm",
                    "s600.rmsnorm",
                    (s_hidden, w(pre + "input_layernorm.weight")),
                    (s_norm,),
                    self.eps,
                    lay,
                    "input",
                )
            task(
                "linear_batch",
                "tae_mm_batch",
                (
                    s_norm,
                    w(pre + "self_attn.q_proj.weight"),
                    w(pre + "self_attn.k_proj.weight"),
                    w(pre + "self_attn.v_proj.weight"),
                ),
                (s_q, s_k, s_v),
                lay,
                "qkv",
            )
            if self.use_qknorm:
                task("qknorm", "s600.qknorm", (s_q,), (s_qn,), self.eps, lay, "q")
                task("qknorm", "s600.qknorm", (s_k,), (s_kn,), self.eps, lay, "k")
                q_attn, k_kv = s_qn, s_kn
            else:
                task(
                    "rmsnorm",
                    "s600.rmsnorm",
                    (s_q, w(pre + "self_attn.q_norm.weight")),
                    (s_qn,),
                    self.eps,
                    lay,
                    "q_norm",
                )
                task(
                    "rmsnorm",
                    "s600.rmsnorm",
                    (s_k, w(pre + "self_attn.k_norm.weight")),
                    (s_kn,),
                    self.eps,
                    lay,
                    "k_norm",
                )
                task("rope", "s600.rope", (s_qn, s_kn), (s_q, s_k), lay)
                q_attn, k_kv = s_q, s_k
            task("kv_write", "s600.kv_write", (k_kv, s_v), (), lay)
            if self.use_bmm_f16:
                if self.use_fuse_attn:
                    task("attn_f16", "tae_attn_f16", (q_attn,), (s_attn,), lay)
                else:
                    task("bmm_f16_qk", "tae_bmm_f16_qk", (q_attn,), (s_scores,), lay)
                    task("softmax", "s600.softmax", (s_scores,), (s_probs,), lay)
                    task("bmm_f16_pv", "tae_bmm_f16_pv", (s_probs,), (s_attn,), lay)
            else:
                task("sdpa_extra", "s600.sdpa_prep", (q_attn,), (), lay, "prep")
                task("tae_bmm", "tae_bmm", (s_scores,), (s_scores,), lay, "qk")
                task("softmax", "s600.softmax", (s_scores,), (s_probs,), lay)
                task("tae_bmm", "tae_bmm", (s_probs,), (s_scores,), lay, "pv")
                task("sdpa_extra", "s600.sdpa_out", (s_scores,), (s_attn,), lay, "cast")
            task(
                "linear_batch",
                "tae_mm_batch",
                (s_attn, w(pre + "self_attn.o_proj.weight")),
                (s_proj,),
                lay,
                "o",
            )
            if self.use_add_rmsnorm:
                task(
                    "add_rmsnorm",
                    "s600.add_rmsnorm",
                    (s_hidden, s_proj, w(pre + "post_attention_layernorm.weight")),
                    (s_hidden, s_norm),
                    self.eps,
                    lay,
                    "post",
                )
            else:
                task(
                    "residual", "vpu_add", (s_hidden, s_proj), (s_hidden,), lay, "attn"
                )
                task(
                    "rmsnorm",
                    "s600.rmsnorm",
                    (s_hidden, w(pre + "post_attention_layernorm.weight")),
                    (s_norm,),
                    self.eps,
                    lay,
                    "post",
                )
            task(
                "linear_batch",
                "tae_mm_batch",
                (
                    s_norm,
                    w(pre + "mlp.gate_proj.weight"),
                    w(pre + "mlp.up_proj.weight"),
                ),
                (s_gate, s_up),
                lay,
                "gateup",
            )
            task("silu_mul", "s600.silu_mul", (s_gate, s_up), (s_mlp,), lay)
            task(
                "linear_batch",
                "tae_mm_batch",
                (s_mlp, w(pre + "mlp.down_proj.weight")),
                (s_proj,),
                lay,
                "down",
            )
            if self.use_add_rmsnorm:
                nxt_w = (
                    w(f"model.layers.{lay + 1}.input_layernorm.weight")
                    if lay + 1 < self.n_layers
                    else w("model.norm.weight")
                )
                nxt_role = "next" if lay + 1 < self.n_layers else "final"
                task(
                    "add_rmsnorm",
                    "s600.add_rmsnorm",
                    (s_hidden, s_proj, nxt_w),
                    (s_hidden, s_norm),
                    self.eps,
                    lay,
                    nxt_role,
                )
            else:
                task("residual", "vpu_add", (s_hidden, s_proj), (s_hidden,), lay, "mlp")

        if not self.use_add_rmsnorm:
            task(
                "rmsnorm",
                "s600.rmsnorm",
                (s_hidden, w("model.norm.weight")),
                (s_norm,),
                self.eps,
                self.n_layers,
                "final",
            )
        task(
            "linear_batch",
            "tae_mm_batch",
            (s_norm, w("lm_head.weight")),
            (s_logits,),
            self.n_layers,
            "lm_head",
        )
        task("argmax", "host_argmax", (s_logits,), ())
        plan.outputs = (s_logits,)
        plan.consts.update(
            max_seq=self.max_seq,
            n_layers=self.n_layers,
            rowstack_launches_per_linear=2,
            kv_layout="[layers, heads, max_seq, dim]",
        )

    def _allocate(self) -> None:
        self.kv_k = torch.zeros(
            (self.n_layers, self.n_heads, self.max_seq, self.head_dim),
            dtype=torch.float16,
            device=self.device,
        )
        self.kv_v = torch.zeros_like(self.kv_k)
        # Reused packed [16, L] f32 score scratch for the f16 QK path.
        self.scores_buf = torch.empty(
            (self.n_heads * self.max_seq,),
            dtype=torch.float32,
            device=self.device,
        )
        self.use_own_rmsnorm = False
        if os.environ.get("FLAGOS_S600_RMSNORM_OWN", "1") != "0":
            avail = getattr(torch_fl._C, "_s600_own_rmsnorm_available", None)
            if avail is not None:
                self.use_own_rmsnorm = bool(avail())
        self._own_rms_w = {}
        self.use_own_rope = False
        if os.environ.get("FLAGOS_S600_OWN_ROPE", "1") != "0":
            avail_rope = getattr(torch_fl._C, "_s600_own_rope_available", None)
            if avail_rope is not None:
                self.use_own_rope = bool(avail_rope())
        f16tab = getattr(torch_fl._C, "_s600_own_rope_f16_table", None)
        self.own_rope_f16_table = bool(f16tab()) if f16tab is not None else False
        self.buffers = dict(self.static_buffers)
        self.buffers[self.kv_k_slot] = self.kv_k
        self.buffers[self.kv_v_slot] = self.kv_v
        self.buffers.update(self.weight_tensors)
        # token slot is static, initialized below
        self.token_buf = self.buffers[self.slots["token"]]
        self.temp: Dict[str, Any] = {}

    def _build_rope_tables(self) -> None:
        # Use the model's own rotary_emb on the device so the f16 cos/sin bits
        # match the eager path exactly (CPU cos/sin can differ by 1 f32 ulp,
        # which becomes 1 f16 ulp and accumulates across 28 layers).  The
        # elementwise f32 bucket is small, so compute positions in chunks.
        dim = self.head_dim
        chunk = 32
        cos_parts: List[torch.Tensor] = []
        sin_parts: List[torch.Tensor] = []
        rotary = self.model.model.rotary_emb
        for st in range(0, self.max_seq, chunk):
            n = min(chunk, self.max_seq - st)
            pos = torch.arange(
                st, st + n, dtype=torch.long, device=self.device
            ).unsqueeze(0)
            x = torch.zeros(1, n, dim, dtype=torch.float16, device=self.device)
            c, s = rotary(x, pos)
            cos_parts.append(c[0].detach().cpu())
            sin_parts.append(s[0].detach().cpu())
        cos = torch.cat(cos_parts, dim=0)
        sin = torch.cat(sin_parts, dim=0)
        # pre-expand per head so kernels see contiguous rows (no broadcast)
        self.cos_q = (
            cos[:, None, :]
            .expand(self.max_seq, self.n_heads, dim)
            .contiguous()
            .to(self.device)
        )
        self.sin_q = (
            sin[:, None, :]
            .expand(self.max_seq, self.n_heads, dim)
            .contiguous()
            .to(self.device)
        )
        self.cos_k = (
            cos[:, None, :]
            .expand(self.max_seq, self.n_kv, dim)
            .contiguous()
            .to(self.device)
        )
        self.sin_k = (
            sin[:, None, :]
            .expand(self.max_seq, self.n_kv, dim)
            .contiguous()
            .to(self.device)
        )
        # isa rope cs tables: per 4-row block [cos_even|cos_odd|sin_even|sin_odd]
        # as f32; blocks repeated rows/4 times (q:4, k:2 for max_seq).
        if getattr(self, "own_rope_f16_table", False):
            # New default rope: per 4-row block [cos128 f16 | sin128 f16 | pad].
            pad = torch.zeros((cos.shape[0], 256), dtype=torch.float16)
            block = torch.cat([cos, sin, pad], dim=1).contiguous()
        else:
            cosf = cos.float()
            sinf = sin.float()
            block = torch.cat(
                [cosf[:, 0::2], cosf[:, 1::2], sinf[:, 0::2], sinf[:, 1::2]],
                dim=1,
            ).contiguous()
        self.cs_q = block.repeat(1, self.n_heads // 4).contiguous().to(self.device)
        self.cs_k = block.repeat(1, self.n_kv // 4).contiguous().to(self.device)
        if getattr(self, "use_qknorm", False):
            # Fused qknorm+rope tables: per layer, per position
            # [w128 f16 | cos128 f16 | sin128 f16 | pad128] per 4-row block,
            # repeated n_heads/4 (q) or n_kv/4 (k).
            pad = torch.zeros((cos.shape[0], 128), dtype=torch.float16)
            self.qk_q_tables: List[torch.Tensor] = []
            self.qk_k_tables: List[torch.Tensor] = []
            for lay in range(self.n_layers):
                layer = self.model.model.layers[lay]
                wq = (
                    layer.self_attn.q_norm.weight.detach()
                    .cpu()
                    .to(torch.float16)
                    .reshape(1, dim)
                )
                wk = (
                    layer.self_attn.k_norm.weight.detach()
                    .cpu()
                    .to(torch.float16)
                    .reshape(1, dim)
                )
                bq = torch.cat(
                    [wq.expand(cos.shape[0], dim), cos, sin, pad], dim=1
                ).contiguous()
                bk = torch.cat(
                    [wk.expand(cos.shape[0], dim), cos, sin, pad], dim=1
                ).contiguous()
                self.qk_q_tables.append(
                    bq.repeat(1, self.n_heads // 4).contiguous().to(self.device)
                )
                self.qk_k_tables.append(
                    bk.repeat(1, self.n_kv // 4).contiguous().to(self.device)
                )

    # ------------------------------------------------------------------
    # Static KV helpers using the plan's kv_offset addressing.
    # ------------------------------------------------------------------
    def _kv_offset(self, slot_id: int, layer: int, tok: int) -> int:
        return self.plan.buffers[slot_id].kv_offset(layer, tok)

    def zero_kv(self) -> None:
        self.kv_k.zero_()
        self.kv_v.zero_()

    def copy_cache_from(self, cache: Any, past_len: int) -> None:
        """Copy a HF DynamicCache (prefill) into the static KV slots."""
        nkv = self.n_kv
        for lay in range(self.n_layers):
            k = cache.layers[lay].keys  # [1, nkv, T, D]
            v = cache.layers[lay].values
            t = min(past_len, k.shape[2])
            kk = k[0, :, :t, :]
            vv = v[0, :, :t, :]
            # repeat each kv head n_rep times: [nkv, T, D] -> [n_heads, T, D]
            kk = (
                kk.unsqueeze(1)
                .expand(nkv, self.n_rep, t, self.head_dim)
                .reshape(self.n_heads, t, self.head_dim)
            )
            vv = (
                vv.unsqueeze(1)
                .expand(nkv, self.n_rep, t, self.head_dim)
                .reshape(self.n_heads, t, self.head_dim)
            )
            self.kv_k[lay, :, :t, :].copy_(kk)
            self.kv_v[lay, :, :t, :].copy_(vv)
        self.position = int(past_len)

    def fill_synthetic_kv(
        self, k_src: torch.Tensor, v_src: torch.Tensor, past_len: int
    ) -> None:
        """Fill every layer with a repeated [1, nkv, T, D] prefill pattern."""
        t0 = k_src.shape[2]
        reps = (past_len + t0 - 1) // t0
        kk = k_src[0].repeat(1, reps, 1)[:, :past_len, :]
        vv = v_src[0].repeat(1, reps, 1)[:, :past_len, :]
        kk = (
            kk.unsqueeze(1)
            .expand(self.n_kv, self.n_rep, past_len, self.head_dim)
            .reshape(self.n_heads, past_len, self.head_dim)
            .contiguous()
        )
        vv = (
            vv.unsqueeze(1)
            .expand(self.n_kv, self.n_rep, past_len, self.head_dim)
            .reshape(self.n_heads, past_len, self.head_dim)
            .contiguous()
        )
        for lay in range(self.n_layers):
            self.kv_k[lay, :, :past_len, :].copy_(kk)
            self.kv_v[lay, :, :past_len, :].copy_(vv)
        self.position = int(past_len)

    # ------------------------------------------------------------------
    # Task handlers.
    # ------------------------------------------------------------------
    def _slot(self, sid: int) -> torch.Tensor:
        return self.buffers[sid]

    def _write(self, sid: int, value: torch.Tensor) -> None:
        if sid in self.static_buffers:
            buf = self.static_buffers[sid]
            if buf.shape != value.shape or buf.dtype != value.dtype:
                raise RuntimeError(
                    f"S600Plan executor: static slot {sid} shape/dtype mismatch: "
                    f"{tuple(buf.shape)}/{buf.dtype} vs {tuple(value.shape)}/{value.dtype}"
                )
            buf.copy_(value)
            return
        # Dynamic slot (attention scores/probs): replace the binding.
        self.buffers[sid] = value

    @staticmethod
    def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        xf = x.to(torch.float32)
        var = xf.pow(2).mean(-1, keepdim=True)
        y = xf * torch.rsqrt(var + eps)
        return weight * y.to(x.dtype)

    def _norm_w_rows(self, wt: torch.Tensor, rows: int) -> torch.Tensor:
        key = (wt.data_ptr(), rows)
        w = self._own_rms_w.get(key)
        if w is None:
            w = wt.reshape(1, -1).expand(rows, -1).contiguous()
            self._own_rms_w[key] = w
        return w

    def _rmsnorm_own(self, x, wt, role, out_slot, out_id):
        scope = os.environ.get("FLAGOS_S600_RMSNORM_OWN_SCOPE", "all")
        if scope == "hidden" and role in ("q_norm", "k_norm"):
            return None
        if scope == "rows" and role not in ("q_norm", "k_norm"):
            return None
        if role == "q_norm" and x.numel() == self.n_heads * self.head_dim:
            rows = self.n_heads
            w = self._norm_w_rows(wt, rows)
            target = out_slot
        elif role == "k_norm" and x.numel() == self.n_kv * self.head_dim:
            rows = self.n_kv
            w = self._norm_w_rows(wt, rows)
            target = out_slot
        elif x.numel() == 1024:
            rows = 1
            w = wt.reshape(-1)
            target = out_slot
        else:
            return None
        if target.data_ptr() == x.data_ptr():
            return None
        if not torch_fl._C._s600_rmsnorm_own_out(x, w, target, rows):
            return None
        return target

    def _tr(self, key: str, value: torch.Tensor, lay: Any = None) -> None:
        tl = getattr(self, "trace_layer", None)
        if tl is not None and lay == tl:
            self.trace[key] = value.detach().cpu()

    def _exec_task(self, t: Task) -> None:
        kind = t.kind
        inp, out, sc = t.inputs, t.outputs, t.scalars
        if kind == "embedding":
            ids = self._slot(inp[0])
            self._write(out[0], self.model.model.embed_tokens(ids))
            return
        if kind == "rmsnorm":
            x = self._slot(inp[0])
            wt = self._slot(inp[1])
            role = sc[2] if len(sc) > 2 else ""
            if self.use_own_rmsnorm:
                out_slot = self._slot(out[0])
                target = self._rmsnorm_own(x, wt, role, out_slot, out[0])
                if target is not None:
                    if target is not out_slot:
                        out_slot.copy_(target)
                    lay = sc[1] if len(sc) > 1 else None
                    self._tr(f"norm_{role or 'input'}", out_slot, lay)
                    return
            if role in ("q_norm", "k_norm"):
                # HF applies q_norm/k_norm on [B, 1, heads, D] before the
                # transpose to [B, heads, 1, D]; mirror that reduction shape.
                y = self._rmsnorm(x.transpose(1, 2), wt, sc[0]).transpose(1, 2)
            else:
                y = self._rmsnorm(x, wt, sc[0])
            lay = sc[1] if len(sc) > 1 else None
            self._tr(f"norm_{role or 'input'}", y, lay)
            if out[0] == inp[0]:
                self._slot(out[0]).copy_(y)
            else:
                self._write(out[0], y)
            return
        if kind == "linear_batch":
            x = self._slot(inp[0])
            ws = [self._slot(i) for i in inp[1:]]
            # Write straight into the static activation slots: the caller
            # pointer set never changes, so the per-core task bindings are
            # reused across steps (no per-call rebind / no extra copy).
            out_views = [self._slot(o).view(1, -1) for o in out]
            torch_fl._C._s600_tae_mm_batch_out(
                [x] * len(ws), ws, out_views, self.batch_cores
            )
            role = sc[1]
            lay = sc[0] if sc else None
            if role == "qkv":
                yq = self._slot(out[0])
                yk = self._slot(out[1])
                yv = self._slot(out[2])
                self._tr("lin_q", yq, lay)
                self._tr("lin_k", yk, lay)
                self._tr("lin_v", yv, lay)
            elif role == "gateup":
                self._tr("lin_gate", self._slot(out[0]), lay)
                self._tr("lin_up", self._slot(out[1]), lay)
            else:
                self._tr(f"lin_{role}", self._slot(out[0]), lay)
            return
        if kind == "add_rmsnorm":
            x = self._slot(inp[0])
            res = self._slot(inp[1])
            wt = self._slot(inp[2])
            h = self._slot(out[0])
            y = self._slot(out[1])
            if not torch_fl._C._s600_own_add_rmsnorm_out(x, res, wt, h, y, 1):
                raise RuntimeError("s600 add_rmsnorm own kernel unavailable")
            lay = sc[1] if len(sc) > 1 else None
            role = sc[2] if len(sc) > 2 else "post"
            self._tr(f"norm_{role}", y, lay)
            return
        if kind == "qknorm":
            lay = sc[1]
            role = sc[2]
            pos = self.position
            x = self._slot(inp[0])
            target = self._slot(out[0])
            rows = self.n_heads if role == "q" else self.n_kv
            table = (
                self.qk_q_tables[lay][pos]
                if role == "q"
                else self.qk_k_tables[lay][pos]
            )
            torch_fl._C._s600_qknorm_own_out(x, table, target, rows)
            self._tr(f"rope_{role}", target, lay)
            return
        if kind == "rope":
            lay = sc[0]
            pos = self.position
            q = self._slot(inp[0])
            k = self._slot(inp[1])
            if self.use_own_rope:
                qo = self._slot(out[0])
                ko = self._slot(out[1])
                torch_fl._C._s600_rope_own_out(q, self.cs_q[pos], qo, self.n_heads)
                torch_fl._C._s600_rope_own_out(k, self.cs_k[pos], ko, self.n_kv)
                self._tr("rope_q", qo, lay)
                self._tr("rope_k", ko, lay)
                return
            cq = self.cos_q[pos].view(1, self.n_heads, 1, self.head_dim)
            sq = self.sin_q[pos].view(1, self.n_heads, 1, self.head_dim)
            ck = self.cos_k[pos].view(1, self.n_kv, 1, self.head_dim)
            sk = self.sin_k[pos].view(1, self.n_kv, 1, self.head_dim)
            q2 = (q * cq) + (_rotate_half(q) * sq)
            k2 = (k * ck) + (_rotate_half(k) * sk)
            self._slot(out[0]).copy_(q2)
            self._slot(out[1]).copy_(k2)
            self._tr("rope_q", q2, lay)
            self._tr("rope_k", k2, lay)
            return
        if kind == "kv_write":
            lay = sc[0]
            pos = self.position
            k = self._slot(inp[0])  # [1, nkv, 1, D]
            v = self._slot(inp[1])
            # C++ scatter: head-major layout means each head is a separate
            # row; one small binding call avoids a slow non-contiguous copy_
            # (and does the GQA n_rep expansion at the same time).
            torch_fl._C._s600_kv_write(self.kv_k, self.kv_v, k, v, self.n_rep, lay, pos)
            return
        if kind == "sdpa_extra":
            lay = sc[0]
            role = sc[1]
            st = self.last_sub_timings
            if role == "prep":
                t0 = time.perf_counter()
                q = self._slot(inp[0])
                qf = q.to(torch.float32)
                qf = qf * self.scale
                st["sdpa_q"] = st.get("sdpa_q", 0.0) + (time.perf_counter() - t0)
                L = self.position + 1
                t0 = time.perf_counter()
                # Head-major static KV: [lay, heads, :L, D] needs no head/seq
                # transpose; contiguous() only packs the per-head blocks.
                kf = (
                    self.kv_k[lay, :, :L, :].unsqueeze(0).contiguous().to(torch.float32)
                )
                st["sdpa_k"] = st.get("sdpa_k", 0.0) + (time.perf_counter() - t0)
                t0 = time.perf_counter()
                vf = (
                    self.kv_v[lay, :, :L, :].unsqueeze(0).contiguous().to(torch.float32)
                )
                st["sdpa_v"] = st.get("sdpa_v", 0.0) + (time.perf_counter() - t0)
                self.temp["qf"] = qf
                self.temp["kf"] = kf
                self.temp["vf"] = vf
            else:
                t0 = time.perf_counter()
                attn = self.temp["attn_f32"].to(torch.float16)
                st["sdpa_cast"] = st.get("sdpa_cast", 0.0) + (time.perf_counter() - t0)
                t0 = time.perf_counter()
                self._tr("attn", attn, lay)
                flat = attn.transpose(1, 2).reshape(1, 1, self.n_heads * self.head_dim)
                self._write(out[0], flat.contiguous())
                st["sdpa_flat"] = st.get("sdpa_flat", 0.0) + (time.perf_counter() - t0)
            return
        if kind == "tae_bmm":
            role = sc[1]
            t0 = time.perf_counter()
            if role == "qk":
                scores = torch.matmul(
                    self.temp["qf"], self.temp["kf"].transpose(-2, -1)
                )
                self.temp["scores"] = scores
                self._write(out[0], scores)
                key = "bmm_qk"
            else:
                out_t = torch.matmul(self.temp["probs"], self.temp["vf"])
                self.temp["attn_f32"] = out_t
                self._write(out[0], out_t)
                key = "bmm_pv"
            st = self.last_sub_timings
            st[key] = st.get(key, 0.0) + (time.perf_counter() - t0)
            return
        if kind == "attn_f16":
            lay = sc[0]
            L = self.position + 1
            t0 = time.perf_counter()
            out_buf = self._slot(out[0])
            torch_fl._C._s600_attn_f16_out(
                self._slot(inp[0]),
                self.kv_k[lay],
                self.kv_v[lay],
                out_buf,
                L,
                self.n_kv,
                2 * self.max_seq * self.head_dim,
                self.scale,
            )
            self._tr("attn", out_buf.view(1, self.n_heads, 1, self.head_dim), lay)
            st = self.last_sub_timings
            st["attn_f16"] = st.get("attn_f16", 0.0) + (time.perf_counter() - t0)
            return
        if kind == "bmm_f16_qk":
            lay = sc[0]
            L = self.position + 1
            t0 = time.perf_counter()
            scores = self.scores_buf[: L * self.n_heads].view(1, self.n_heads, 1, L)
            k_base = self.kv_k[lay]
            torch_fl._C._s600_tae_bmm_f16_qk(
                self._slot(inp[0]),
                k_base,
                scores,
                L,
                self.n_kv,
                2 * self.max_seq * self.head_dim,
                self.scale,
            )
            self.temp["scores"] = scores
            if self.use_bmm_f16_async:
                torch_fl._C._s600_tae_bmm_f16_qk_submit(
                    self._slot(inp[0]),
                    k_base,
                    L,
                    self.n_kv,
                    2 * self.max_seq * self.head_dim,
                    self.scale,
                )
                self.temp["qk_pending"] = True
            else:
                self._write(out[0], scores)
            st = self.last_sub_timings
            st["bmm_f16_qk"] = st.get("bmm_f16_qk", 0.0) + (time.perf_counter() - t0)
            return
        if kind == "bmm_f16_pv":
            lay = sc[0]
            L = self.position + 1
            t0 = time.perf_counter()
            out_buf = self._slot(out[0])
            if self.use_bmm_f16_async:
                torch_fl._C._s600_tae_bmm_f16_pv_submit(
                    self.temp["probs"],
                    self.kv_v[lay],
                    L,
                    self.n_kv,
                    2 * self.max_seq * self.head_dim,
                )
                torch_fl._C._s600_tae_bmm_f16_pv_finish(out_buf)
                self._tr(
                    "attn",
                    out_buf.view(1, self.n_heads, 1, self.head_dim),
                    lay,
                )
                st = self.last_sub_timings
                st["bmm_f16_pv"] = st.get("bmm_f16_pv", 0.0) + (
                    time.perf_counter() - t0
                )
                return
            if self.use_pv_f32:
                out32 = torch.empty(
                    (1, self.n_heads, 1, self.head_dim),
                    dtype=torch.float32,
                    device=self.device,
                )
                torch_fl._C._s600_tae_bmm_f16_pv_f32(
                    self.temp["probs"],
                    self.kv_v[lay],
                    out32,
                    L,
                    self.n_kv,
                    2 * self.max_seq * self.head_dim,
                )
                out_buf.copy_(out32.to(torch.float16).view_as(out_buf))
            else:
                torch_fl._C._s600_tae_bmm_f16_pv(
                    self.temp["probs"],
                    self.kv_v[lay],
                    out_buf,
                    L,
                    self.n_kv,
                    2 * self.max_seq * self.head_dim,
                )
            self._tr(
                "attn",
                out_buf.view(1, self.n_heads, 1, self.head_dim),
                lay,
            )
            st = self.last_sub_timings
            st["bmm_f16_pv"] = st.get("bmm_f16_pv", 0.0) + (time.perf_counter() - t0)
            return
        if kind == "softmax":
            if self.temp.get("qk_pending"):
                self.temp["qk_pending"] = False
                torch_fl._C._s600_tae_bmm_f16_qk_finish(
                    self.temp["scores"], self.position + 1
                )
            probs = torch.softmax(self.temp["scores"], dim=-1)
            self.temp["probs"] = probs
            self._write(out[0], probs)
            return
        if kind == "silu_mul":
            g = self._slot(inp[0])
            u = self._slot(inp[1])
            ok = getattr(self, "_own_silu_ok", True)
            if ok:
                try:
                    fast = getattr(torch_fl._C, "_s600_own_silu_mul_fast", None)
                    y = (
                        fast(g, u)
                        if fast is not None
                        else torch_fl._C._s600_own_silu_mul(g, u)
                    )
                except RuntimeError as exc:
                    if "silu_mul" not in str(exc) and "s600_run" not in str(exc):
                        raise
                    self._own_silu_ok = False
                    ok = False
            if not ok:
                y = torch.nn.functional.silu(g) * u
            self._tr("silu", y, sc[0] if sc else None)
            self._write(out[0], y)
            return
        if kind == "residual":
            a = self._slot(inp[0])
            b = self._slot(inp[1])
            buf = self._slot(out[0])
            with torch.no_grad():
                torch.add(a, b, out=buf)
            if sc[1] == "mlp" and getattr(self, "trace_layers", None) is not None:
                self.trace_layers.append(buf.detach().cpu())
            return
        if kind == "argmax":
            logits = self._slot(inp[0])
            lc = logits.float()
            self.last_token = int(torch.argmax(lc, dim=-1, keepdim=True).cpu().item())
            self._last_logits_cpu = (
                lc[0, 0].detach().cpu()
                if os.environ.get("FLAGOS_S600_KEEP_LOGITS", "0") not in ("", "0")
                else None
            )
            return
        raise NotImplementedError(f"S600Plan executor: unknown task {kind}")

    def step(self, token_id: int) -> torch.Tensor:
        """Run one decode step at self.position; returns logits [1,1,vocab]."""
        if self._runtime_reset_pending:
            self._runtime_reset_pending = False
            if hasattr(torch_fl._C, "_s600_runtime_reset"):
                torch_fl._C._s600_runtime_reset()
        self.token_buf[0, 0] = int(token_id)
        self.temp.clear()
        if self.profile_enabled:
            timings: Dict[str, float] = {}
            self.last_sub_timings = {}
            t_all0 = time.perf_counter()
            for t in self.plan.tasks:
                t0 = time.perf_counter()
                self._exec_task(t)
                dt = time.perf_counter() - t0
                timings[t.kind] = timings.get(t.kind, 0.0) + dt
            t_all1 = time.perf_counter()
            self.last_timings = timings
            self.last_total_s = t_all1 - t_all0
            self.last_python_overhead_s = max(
                0.0, self.last_total_s - sum(timings.values())
            )
            for key in ("qf", "kf", "vf", "scores", "probs", "attn_f32"):
                self.temp.pop(key, None)
            for name in ("scores", "probs"):
                self.buffers.pop(self.slots[name], None)
        else:
            self.last_timings = {}
            self.last_sub_timings = {}
            self.last_total_s = 0.0
            self.last_python_overhead_s = 0.0
            for t in self.plan.tasks:
                self._exec_task(t)
        self.position += 1
        return self._slot(self.slots["logits"])

    @property
    def last_logits_cpu(self) -> Optional[torch.Tensor]:
        """Lazy full-logits D2H: only taken when a caller actually reads it."""
        if self._last_logits_cpu is not None:
            return self._last_logits_cpu
        with torch.no_grad():
            return self._slot(self.slots["logits"]).float()[0, 0].detach().cpu()

    @last_logits_cpu.setter
    def last_logits_cpu(self, value: Optional[torch.Tensor]) -> None:
        self._last_logits_cpu = value

    def build_full_device(self):
        """Build the C++ PlanHandle (weights/KV/tables owner).

        A3 decode (``FLAGOS_S600_A3=1``) is the only consumer of ``free16``:
        when it is on (the default while A3 is on), the Python-side f16
        layer weights are not passed to ``_s600_fd_create`` and are dropped
        before the call so the BPU heap is free for the A3 arenas.  An
        explicit ``FLAGOS_S600_A3_FREE_F16=0`` keeps them (small/debug runs
        only; the full 28-layer package needs free16).  With A3 off the
        legacy path is unchanged (``free16`` is False even if the variable is
        set).
        """
        m = self.model
        free16 = _a3_free16_enabled()
        flat = [m.model.embed_tokens.weight, m.lm_head.weight, m.model.norm.weight]
        for lay in range(self.n_layers):
            L = m.model.layers[lay]
            if free16:
                # A3 pipeline: f16 q/k/v/o/gate/up/down are unused (FD loads W2
                # from disk into its A3 arenas).  Pass empty placeholders and
                # drop the model before FdCreate so BPU memory is reclaimed.
                empty = torch.empty(0, dtype=torch.float16, device=self.device)
                flat += [
                    empty,
                    empty,
                    empty,
                    empty,
                    empty,
                    empty,
                    empty,
                    L.input_layernorm.weight,
                    L.post_attention_layernorm.weight,
                    L.self_attn.q_norm.weight,
                    L.self_attn.k_norm.weight,
                ]
            else:
                flat += [
                    L.self_attn.q_proj.weight,
                    L.self_attn.k_proj.weight,
                    L.self_attn.v_proj.weight,
                    L.self_attn.o_proj.weight,
                    L.mlp.gate_proj.weight,
                    L.mlp.up_proj.weight,
                    L.mlp.down_proj.weight,
                    L.input_layernorm.weight,
                    L.post_attention_layernorm.weight,
                    L.self_attn.q_norm.weight,
                    L.self_attn.k_norm.weight,
                ]
        # FD KV layout (legacy FD path only): 8-head compact token-major
        # [n_layers, max_seq, n_kv, head_dim] by default (FdKvWrite uses
        # s600_own_kv_write_f16_tm and the token-major TAE attention APIs).
        # Allocated separately from the Python plan executor's 16-head
        # head-major KV so the Python reference path keeps working.
        # FLAGOS_S600_KV_LAYOUT=16 keeps the legacy 16-head head-major KV.
        kv_k, kv_v = self.kv_k, self.kv_v
        self.fd_kv_layout = os.environ.get("FLAGOS_S600_KV_LAYOUT", "8")
        if free16:
            # A3 pipeline: there is no f16 KV cache at all -- A2 attends over
            # its own int8 qk_b/pv_b (20-slot/24-slot) arenas, filled by the
            # host QK4 writer.  Passing empty placeholders and skipping the
            # f16 fd_kv allocation saves ~73 MB of BPU memory (28 layers x
            # 32 slots); C++ FdCreate mirrors this by skipping the kv8 check
            # and allocation when FLAGOS_S600_A3=1 with free16 on.
            empty_kv = torch.empty(0, dtype=torch.float16, device=self.device)
            kv_k = empty_kv
            kv_v = empty_kv
            self.fd_kv_k = None
            self.fd_kv_v = None
        elif self.fd_kv_layout != "16":
            shape = (self.n_layers, self.max_seq, self.n_kv, self.head_dim)
            if (
                getattr(self, "fd_kv_k", None) is None
                or tuple(self.fd_kv_k.shape) != shape
                or self.fd_kv_k.device != self.device
            ):
                self.fd_kv_k = torch.zeros(
                    shape, dtype=torch.float16, device=self.device
                )
                self.fd_kv_v = torch.zeros_like(self.fd_kv_k)
            kv_k, kv_v = self.fd_kv_k, self.fd_kv_v
        flat += [kv_k, kv_v]
        if free16:
            # Drop every Python-side reference to the f16 layer weights (model,
            # legacy plan buffers, rope/qk tables, legacy 16-head KV) BEFORE
            # FdCreate so BPU memory is reclaimed before the A3 arenas alloc.
            self.model = None
            m = None
            L = None
            self.weight_tensors = {}
            self.buffers = {}
            self.static_buffers = {}
            self._own_rms_w = {}
            self.plan = None
            self.slot_by_name = {}
            self.weight_slots = {}
            self.qk_q_tables = []
            self.qk_k_tables = []
            self.kv_k = None
            self.kv_v = None
            self.cos_q = self.sin_q = self.cs_q = self.cs_k = None
            self.cos_k = self.sin_k = None
            self.scores_buf = None
            import gc

            gc.collect()
            # Return the freed BPU blocks to the ION heap so FD's A3 arenas
            # (hb_bpu_mem_alloc) can use them.
            try:
                import torch.flagos as _flagos_dev

                _flagos_dev.empty_cache()
            except Exception:
                pass
        self._fd_plan = torch_fl._C._s600_fd_create(
            flat,
            [] if free16 else self.qk_q_tables,
            [] if free16 else self.qk_k_tables,
            self.n_layers,
            self.n_heads,
            self.n_kv,
            self.head_dim,
            self.hidden,
            self.inter,
            self.vocab,
            self.max_seq,
            self.batch_cores,
            self.eps,
            self.scale,
        )
        if free16:
            self.model = None
            flat = None
            self.fd_kv_k = None
            self.fd_kv_v = None
            import gc

            gc.collect()
        return self._fd_plan

    def fd_stats(self):
        """(steps, total_ns, embed_ns, kv_ns, argmax_ns); enable with FLAGOS_S600_FD_STATS=1."""
        if self._fd_plan is None:
            return (0, 0, 0, 0, 0)
        return tuple(int(x) for x in torch_fl._C._s600_fd_stats(self._fd_plan))

    def fd_prefill_stats(self):
        """(chunks,total_ns,qkbuild_ns,qknorm_ns,kv_ns,attn_ns,norm_ns,tae_ns)."""
        if self._fd_plan is None:
            return (0,) * 8
        return tuple(int(v) for v in torch_fl._C._s600_fd_pf_stats(self._fd_plan))

    def step_fd_prefill(self, ids16: torch.Tensor) -> int:
        """One 16-token prefill chunk via the C++ FD prefill skeleton."""
        if self._fd_plan is None:
            self.build_full_device()
        tok = int(torch_fl._C._s600_fd_prefill(self._fd_plan, ids16))
        self.last_token = tok
        self.position = int(torch_fl._C._s600_fd_position(self._fd_plan))
        return tok

    def fd_reset(self) -> None:
        if self._fd_plan is not None:
            torch_fl._C._s600_fd_reset(self._fd_plan)
            self.position = 0

    def step_fd_token(self, token_id: int) -> int:
        """One decode step via the C++ full-device executor skeleton."""
        if self._fd_plan is None:
            self.build_full_device()
        self.token_buf[0, 0] = int(token_id)
        tok = int(torch_fl._C._s600_fd_decode(self._fd_plan, self.token_buf))
        self.last_token = tok
        self.position = int(torch_fl._C._s600_fd_position(self._fd_plan))
        return tok

    def step_token(self, token_id: int) -> int:
        self.step(token_id)
        assert self.last_token is not None
        return self.last_token
