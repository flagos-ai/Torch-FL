"""Prefill chunk executor for Qwen3-0.6B on S600 (prototype).

Runs an M=16 token chunk through the TAE M=16 batch projections, static
head-major KV cache, explicit SDPA math on TAE f32 bmm + VPU softmax, and
last-row-only final norm + lm_head.  Intended to be the execution backend for
the normalized prefill plan while the isa large-rows kernels are pending.
"""

from __future__ import annotations

import os
import time
from typing import Dict

import torch

import torch_fl


def _rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class Qwen3PrefillExecutor:
    def __init__(self, model, max_seq: int = 512, chunk: int = 16, device=None):
        self.model = model
        if device is not None:
            self.device = device
        elif hasattr(model, "parameters"):
            self.device = next(model.parameters()).device
        else:
            self.device = torch.device("flagos")
        self.max_seq = max_seq
        self.chunk = chunk
        self.n_layers = len(model.model.layers)
        self.hidden = model.config.hidden_size
        self.n_heads = model.config.num_attention_heads
        self.n_kv = model.config.num_key_value_heads
        self.n_rep = self.n_heads // self.n_kv
        self.head_dim = getattr(model.config, "head_dim", self.hidden // self.n_heads)
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv * self.head_dim
        self.inter = model.config.intermediate_size
        self.vocab = model.config.vocab_size
        self.eps = getattr(model.config, "rms_norm_eps", 1e-6)
        self.scale = self.head_dim**-0.5
        T = chunk
        self.T = T
        # static head-major KV cache, same layout as the decode executor
        self.kv_k = torch.zeros(
            (self.n_layers, self.n_heads, max_seq, self.head_dim),
            dtype=torch.float16,
            device=self.device,
        )
        self.kv_v = torch.zeros_like(self.kv_k)
        # pre-expanded RoPE tables from the model's own rotary_emb (f16 bits)
        dim = self.head_dim
        rot = model.model.rotary_emb
        cos_parts, sin_parts = [], []
        for st in range(0, max_seq, 32):
            n = min(32, max_seq - st)
            pos = torch.arange(
                st, st + n, dtype=torch.long, device=self.device
            ).unsqueeze(0)
            x = torch.zeros(1, n, dim, dtype=torch.float16, device=self.device)
            c, s = rot(x, pos)
            cos_parts.append(c[0].detach().cpu())
            sin_parts.append(s[0].detach().cpu())
        self.cos_all = torch.cat(cos_parts, 0).to(self.device)
        self.sin_all = torch.cat(sin_parts, 0).to(self.device)
        self.use_own_norm = bool(
            os.environ.get("FLAGOS_S600_PREFILL_OWN", "1") != "0"
            and getattr(torch_fl._C, "_s600_own_rmsnorm_available", lambda: False)()
            and getattr(torch_fl._C, "_s600_own_qknorm_available", lambda: False)()
        )
        self.use_qknorm_big = bool(
            self.use_own_norm
            and os.environ.get("FLAGOS_S600_QKNORM_BIG", "1") != "0"
            and getattr(torch_fl._C, "_s600_own_qknorm_big_available", lambda: False)()
        )
        self.use_add_rmsnorm = bool(
            self.use_own_norm
            and os.environ.get("FLAGOS_S600_ADD_RMSNORM_OWN", "1") != "0"
            and getattr(torch_fl._C, "_s600_own_add_rmsnorm_available", lambda: False)()
        )
        self._w2_cache = {}
        if self.use_own_norm:
            cos_c = self.cos_all.cpu()
            sin_c = self.sin_all.cpu()
            pad = torch.zeros((max_seq, 128), dtype=torch.float16)
            self.qk_q_tables = []
            self.qk_k_tables = []
            for lay in range(self.n_layers):
                layer = model.model.layers[lay]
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
                    [wq.expand(max_seq, dim), cos_c, sin_c, pad], dim=1
                ).contiguous()
                bk = torch.cat(
                    [wk.expand(max_seq, dim), cos_c, sin_c, pad], dim=1
                ).contiguous()
                self.qk_q_tables.append(
                    bq.repeat(1, self.n_heads // 4).contiguous().to(self.device)
                )
                self.qk_k_tables.append(
                    bk.repeat(1, self.n_kv // 4).contiguous().to(self.device)
                )
            # k pairs: two tokens (2 x 8 rows) = 16 rows in one rows=16 task.
            # Table per token pair: [w|cos_even|sin_even|pad] x2 (token 0)
            #                     + [w|cos_odd |sin_odd |pad] x2 (token 1).
            if max_seq % 2 == 0:
                P = max_seq // 2
                pad_p = torch.zeros((P, 128), dtype=torch.float16)
                ce, se = cos_c[0::2], sin_c[0::2]
                co, so = cos_c[1::2], sin_c[1::2]
                self.qk_k_pair_tables = []
                for lay in range(self.n_layers):
                    layer = model.model.layers[lay]
                    wk = (
                        layer.self_attn.k_norm.weight.detach()
                        .cpu()
                        .to(torch.float16)
                        .reshape(1, dim)
                    )
                    b0 = torch.cat([wk.expand(P, dim), ce, se, pad_p], dim=1)
                    b2 = torch.cat([wk.expand(P, dim), co, so, pad_p], dim=1)
                    tab = torch.cat([b0, b0, b2, b2], dim=1).contiguous()
                    self.qk_k_pair_tables.append(tab.to(self.device))
            else:
                self.qk_k_pair_tables = []
        # static M=16 buffers
        f16 = torch.float16
        self.buf = {
            "hidden": torch.empty((T, self.hidden), dtype=f16, device=self.device),
            "q": torch.empty((T, self.q_dim), dtype=f16, device=self.device),
            "k": torch.empty((T, self.kv_dim), dtype=f16, device=self.device),
            "v": torch.empty((T, self.kv_dim), dtype=f16, device=self.device),
            "o": torch.empty((T, self.hidden), dtype=f16, device=self.device),
            "gate": torch.empty((T, self.inter), dtype=f16, device=self.device),
            "up": torch.empty((T, self.inter), dtype=f16, device=self.device),
            "down": torch.empty((T, self.hidden), dtype=f16, device=self.device),
            "logits": torch.empty((1, self.vocab), dtype=f16, device=self.device),
            "last": torch.empty((1, self.hidden), dtype=f16, device=self.device),
            "qo": torch.empty(
                (T * self.n_heads, self.head_dim), dtype=f16, device=self.device
            ),
            "ko": torch.empty(
                (T * self.n_kv, self.head_dim), dtype=f16, device=self.device
            ),
            "hnorm": torch.empty((T, self.hidden), dtype=f16, device=self.device),
            "tmp2": torch.empty((2, self.hidden), dtype=f16, device=self.device),
        }
        self._q_in = (
            [
                self.buf["q"].view(-1, self.head_dim)[
                    i * self.n_heads : (i + 1) * self.n_heads
                ]
                for i in range(T)
            ]
            if self.use_own_norm
            else []
        )
        self._q_out = (
            [
                self.buf["qo"][i * self.n_heads : (i + 1) * self.n_heads]
                for i in range(T)
            ]
            if self.use_own_norm
            else []
        )
        self._k_in = (
            [
                self.buf["k"].view(-1, self.head_dim)[
                    i * self.n_kv : (i + 1) * self.n_kv
                ]
                for i in range(T)
            ]
            if self.use_own_norm
            else []
        )
        self._k_out = (
            [self.buf["ko"][i * self.n_kv : (i + 1) * self.n_kv] for i in range(T)]
            if self.use_own_norm
            else []
        )
        self._kp_in = (
            [
                self.buf["k"].view(-1, self.head_dim)[
                    (2 * p) * self.n_kv : (2 * p + 2) * self.n_kv
                ]
                for p in range(T // 2)
            ]
            if self.use_own_norm
            else []
        )
        self._kp_out = (
            [
                self.buf["ko"][(2 * p) * self.n_kv : (2 * p + 2) * self.n_kv]
                for p in range(T // 2)
            ]
            if self.use_own_norm
            else []
        )
        self.use_own_silu = bool(getattr(torch_fl._C, "_s600_own_silu_mul", None))
        self.position = 0
        self.last_timings: Dict[str, float] = {}
        self.last_sub_timings: Dict[str, float] = {}
        self.last_total_s = 0.0
        self.last_python_overhead_s = 0.0

    @staticmethod
    def _rmsnorm(x, w, eps):
        xf = x.to(torch.float32)
        var = xf.pow(2).mean(-1, keepdim=True)
        return w * (xf * torch.rsqrt(var + eps)).to(x.dtype)

    def _batch(self, xs, ws, outs):
        torch_fl._C._s600_tae_mm_batch_out(xs, ws, outs, 4)

    def _rmsnorm_t(self, x, wt, key, residual=None):
        """Normalize T=16 rows; fused add+rmsnorm rows=2 when residual is set."""
        if not self.use_own_norm:
            if residual is not None:
                x = (x + residual).contiguous()
            return self._rmsnorm(x, wt, self.eps).contiguous()
        out = self.buf["hnorm"]
        if self.use_add_rmsnorm and residual is not None:
            w = wt.reshape(-1).contiguous()
            if self.T == 16:
                torch_fl._C._s600_own_add_rmsnorm_out(x, residual, w, x, out, 16)
                return out
            for i in range(0, self.T, 2):
                x2 = x[i : i + 2].contiguous()
                r2 = residual[i : i + 2].contiguous()
                torch_fl._C._s600_own_add_rmsnorm_out(x2, r2, w, x2, out[i : i + 2], 2)
            return out
        w2 = self._w2_cache.get(key)
        if w2 is None:
            w2 = wt.reshape(1, self.hidden).expand(2, self.hidden).contiguous()
            self._w2_cache[key] = w2
        for i in range(0, self.T, 2):
            torch_fl._C._s600_rmsnorm_own_out(
                x[i : i + 2].contiguous(), w2, out[i : i + 2], 2
            )
        return out

    def reset(self):
        # No KV memset: every chunk writes its own KV rows before attention
        # reads them, and attention only reads [0, past+T).  Zeroing the whole
        # [layers, heads, max_seq, dim] cache costs ~460ms on the VPU.
        self.position = 0

    def prefill(
        self, ids: torch.Tensor, reset: bool = True, full_logits: bool = False
    ) -> int:
        """Run a chunked prefill; returns the argmax of the last prompt token."""
        assert ids.dim() == 2 and ids.shape[0] == 1
        L = int(ids.shape[1])
        T = self.T
        if L == 0 or L % T != 0:
            raise ValueError(f"prefill length {L} must be a positive multiple of {T}")
        if (0 if reset else self.position) + L > self.max_seq:
            raise ValueError(f"prefill exceeds cache capacity {self.max_seq}")
        if reset:
            self.reset()
        model = self.model
        t_start = time.perf_counter()
        timings: Dict[str, float] = {}
        sub: Dict[str, float] = {}

        def mark(k, t0):
            dt = time.perf_counter() - t0
            timings[k] = timings.get(k, 0.0) + dt
            return time.perf_counter()

        def marksub(k, t0):
            dt = time.perf_counter() - t0
            sub[k] = sub.get(k, 0.0) + dt
            return time.perf_counter()

        with torch.no_grad():
            for st in range(0, L, T):
                t0 = time.perf_counter()
                x = ids[:, st : st + T]
                hidden = model.model.embed_tokens(x).view(T, self.hidden).contiguous()
                t0 = mark("embedding", t0)
                past = self.position
                kv_len = past + T
                cos = self.cos_all[past : past + T].unsqueeze(0)
                sin = self.sin_all[past : past + T].unsqueeze(0)
                if not self.use_own_norm:
                    cosq = cos.expand(self.n_heads, T, self.head_dim).contiguous()
                    sinq = sin.expand(self.n_heads, T, self.head_dim).contiguous()
                    cosk = cos.expand(self.n_kv, T, self.head_dim).contiguous()
                    sink = sin.expand(self.n_kv, T, self.head_dim).contiguous()
                mask = torch.full(
                    (T, kv_len), float("-inf"), dtype=torch.float32, device=self.device
                )
                ar = torch.arange(T, device=self.device)
                ak = torch.arange(kv_len, device=self.device)
                mask = torch.where(
                    ak.unsqueeze(0) <= (past + ar).unsqueeze(1),
                    torch.zeros_like(mask),
                    mask,
                )
                for lay in range(self.n_layers):
                    layer = model.model.layers[lay]
                    # pre-attn norm (fused with previous layer's down residual)
                    t0 = time.perf_counter()
                    res_prev = (
                        self.buf["down"] if (self.use_add_rmsnorm and lay > 0) else None
                    )
                    hnorm = self._rmsnorm_t(
                        hidden,
                        layer.input_layernorm.weight,
                        (lay, "in"),
                        residual=res_prev,
                    )
                    t0 = mark("hidden_rmsnorm", t0)
                    # QKV M=16 batch
                    self._batch(
                        [hnorm, hnorm, hnorm],
                        [
                            layer.self_attn.q_proj.weight,
                            layer.self_attn.k_proj.weight,
                            layer.self_attn.v_proj.weight,
                        ],
                        [self.buf["q"], self.buf["k"], self.buf["v"]],
                    )
                    t0 = mark("tae_batch", t0)
                    if self.use_own_norm:
                        qflat = self.buf["q"].view(-1, self.head_dim)
                        kflat = self.buf["k"].view(-1, self.head_dim)
                        qo = self.buf["qo"]
                        ko = self.buf["ko"]
                        qtab = self.qk_q_tables[lay]
                        ktab = self.qk_k_tables[lay]
                        kpair = (
                            self.qk_k_pair_tables[lay]
                            if self.qk_k_pair_tables
                            else None
                        )
                        paired = (
                            kpair is not None
                            and (self.n_heads, self.n_kv, self.head_dim) == (16, 8, 128)
                            and T % 2 == 0
                            and past % 2 == 0
                        )
                        batch_ok = paired and hasattr(
                            torch_fl._C, "_s600_qknorm_prefill_batch"
                        )
                        async_ok = paired and hasattr(
                            torch_fl._C, "_s600_own_async_begin"
                        )
                        big_ok = self.use_qknorm_big and paired and T == 16
                        if big_ok:
                            tp = time.perf_counter()
                            torch_fl._C._s600_qknorm_big_own_out(
                                qflat,
                                qtab[past : past + T].reshape(-1),
                                qo,
                                T * self.n_heads,
                            )
                            torch_fl._C._s600_qknorm_big_own_out(
                                kflat,
                                kpair[past // 2 : past // 2 + T // 2].reshape(-1),
                                ko,
                                T * self.n_kv,
                            )
                            tp = marksub("qknorm_call", tp)
                        elif batch_ok:
                            tp = time.perf_counter()
                            torch_fl._C._s600_qknorm_prefill_batch(
                                qflat,
                                qtab,
                                qo,
                                kflat,
                                kpair,
                                ko,
                                past,
                                T,
                                self.n_heads,
                                self.n_kv,
                            )
                            tp = marksub("qknorm_call", tp)
                        elif async_ok:
                            tp = time.perf_counter()
                            torch_fl._C._s600_own_async_begin(1, 16)
                            tp = marksub("qknorm_py", tp)
                            for i in range(T):
                                tp = time.perf_counter()
                                qx = self._q_in[i]
                                qw = qtab[past + i]
                                qy = self._q_out[i]
                                tp = marksub("qknorm_py", tp)
                                torch_fl._C._s600_own_async_submit(qx, qw, qy, 16 * 256)
                                tp = marksub("qknorm_call", tp)
                            for pp in range(T // 2):
                                tp = time.perf_counter()
                                xk = self._kp_in[pp]
                                kw = kpair[past // 2 + pp]
                                yk = self._kp_out[pp]
                                tp = marksub("qknorm_py", tp)
                                torch_fl._C._s600_own_async_submit(xk, kw, yk, 16 * 256)
                                tp = marksub("qknorm_call", tp)
                            tp = time.perf_counter()
                            torch_fl._C._s600_own_async_sync()
                            tp = marksub("qknorm_call", tp)
                        else:
                            for i in range(T):
                                pos = past + i
                                tp = time.perf_counter()
                                qx = qflat[i * self.n_heads : (i + 1) * self.n_heads]
                                qw = qtab[pos]
                                qy = qo[i * self.n_heads : (i + 1) * self.n_heads]
                                tp = marksub("qknorm_py", tp)
                                torch_fl._C._s600_qknorm_own_out(
                                    qx, qw, qy, self.n_heads
                                )
                                tp = marksub("qknorm_call", tp)
                            if paired:
                                for pp in range(T // 2):
                                    tp = time.perf_counter()
                                    xk = kflat[
                                        (2 * pp) * self.n_kv : (2 * pp + 2) * self.n_kv
                                    ]
                                    kw = kpair[past // 2 + pp]
                                    yk = ko[
                                        (2 * pp) * self.n_kv : (2 * pp + 2) * self.n_kv
                                    ]
                                    tp = marksub("qknorm_py", tp)
                                    torch_fl._C._s600_qknorm_own_out(xk, kw, yk, 16)
                                    tp = marksub("qknorm_call", tp)
                            else:
                                for i in range(T):
                                    tp = time.perf_counter()
                                    kx = kflat[i * self.n_kv : (i + 1) * self.n_kv]
                                    kw = ktab[past + i]
                                    ky = ko[i * self.n_kv : (i + 1) * self.n_kv]
                                    tp = marksub("qknorm_py", tp)
                                    torch_fl._C._s600_qknorm_own_out(
                                        kx, kw, ky, self.n_kv
                                    )
                                    tp = marksub("qknorm_call", tp)
                        q = (
                            qo.view(T, self.n_heads, self.head_dim)
                            .transpose(0, 1)
                            .contiguous()
                        )
                        k = (
                            ko.view(T, self.n_kv, self.head_dim)
                            .transpose(0, 1)
                            .contiguous()
                        )
                        v = (
                            self.buf["v"]
                            .view(T, self.n_kv, self.head_dim)
                            .transpose(0, 1)
                            .contiguous()
                        )
                    else:
                        q = (
                            self.buf["q"]
                            .view(T, self.n_heads, self.head_dim)
                            .transpose(0, 1)
                            .contiguous()
                        )
                        k = (
                            self.buf["k"]
                            .view(T, self.n_kv, self.head_dim)
                            .transpose(0, 1)
                            .contiguous()
                        )
                        v = (
                            self.buf["v"]
                            .view(T, self.n_kv, self.head_dim)
                            .transpose(0, 1)
                            .contiguous()
                        )
                        q = self._rmsnorm(
                            q, layer.self_attn.q_norm.weight, self.eps
                        ).contiguous()
                        k = self._rmsnorm(
                            k, layer.self_attn.k_norm.weight, self.eps
                        ).contiguous()
                        q = (q * cosq + _rotate_half(q) * sinq).contiguous()
                        k = (k * cosk + _rotate_half(k) * sink).contiguous()
                    t0 = mark("qknorm", t0)
                    # write KV chunk (head-major static cache)
                    torch_fl._C._s600_kv_write_chunk(
                        self.kv_k, self.kv_v, k, v, self.n_rep, lay, past, T
                    )
                    t0 = mark("kv_write", t0)
                    # attention: TAE f32 bmm + mask + VPU softmax + bmm
                    kf = self.kv_k[lay, :, :kv_len, :].unsqueeze(0).to(torch.float32)
                    vf = self.kv_v[lay, :, :kv_len, :].unsqueeze(0).to(torch.float32)
                    t0 = mark("attn_kv_copy_cast", t0)
                    qf = (q.to(torch.float32) * self.scale).contiguous()
                    kf_t = kf[0].transpose(1, 2).contiguous()
                    t0 = mark("attn_q_prep", t0)
                    qb = max(1, min(T, 32768 // (self.n_heads * kv_len)))
                    use_multi = (
                        kv_len >= 128
                        and os.environ.get("FLAGOS_S600_PREFILL_MULTI", "0") != "0"
                        and getattr(
                            torch_fl._C,
                            "_s600_tae_bmm_f32_multi_available",
                            lambda: False,
                        )()
                    )
                    pieces = []
                    for qs in range(0, T, qb):
                        qe = min(T, qs + qb)
                        t0 = time.perf_counter()
                        qpart = qf[:, qs:qe, :].contiguous()
                        if use_multi:
                            sc = torch.empty(
                                (self.n_heads, qe - qs, kv_len),
                                dtype=torch.float32,
                                device=self.device,
                            )
                            if not torch_fl._C._s600_tae_bmm_f32_multi(
                                qpart, kf_t, sc, self.n_heads, qe - qs, 128, kv_len
                            ):
                                sc = torch.matmul(qpart, kf_t)
                        else:
                            sc = torch.matmul(qpart, kf_t)
                        t0 = mark("attn_qk_bmm", t0)
                        sc = sc + mask[qs:qe].unsqueeze(0)
                        t0 = mark("attn_mask_add", t0)
                        pr = torch.softmax(sc, dim=-1)
                        t0 = mark("softmax", t0)
                        if use_multi:
                            pv = torch.empty(
                                (self.n_heads, qe - qs, 128),
                                dtype=torch.float32,
                                device=self.device,
                            )
                            if not torch_fl._C._s600_tae_bmm_f32_multi(
                                pr, vf[0], pv, self.n_heads, qe - qs, kv_len, 128
                            ):
                                pv = torch.matmul(pr, vf[0])
                            pieces.append(pv.to(torch.float16))
                        else:
                            pieces.append(torch.matmul(pr, vf[0]).to(torch.float16))
                        t0 = mark("attn_pv_bmm", t0)
                    attn = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)
                    a = attn.permute(1, 0, 2).reshape(T, self.q_dim).contiguous()
                    t0 = mark("attn_out_copy", t0)
                    self._batch([a], [layer.self_attn.o_proj.weight], [self.buf["o"]])
                    t0 = mark("tae_batch", t0)
                    if self.use_add_rmsnorm:
                        hnorm = self._rmsnorm_t(
                            hidden,
                            layer.post_attention_layernorm.weight,
                            (lay, "post"),
                            residual=self.buf["o"],
                        )
                        t0 = mark("hidden_addnorm", t0)
                    else:
                        hidden = hidden + self.buf["o"]
                        t0 = mark("residual", t0)
                        hnorm = self._rmsnorm_t(
                            hidden, layer.post_attention_layernorm.weight, (lay, "post")
                        )
                        t0 = mark("hidden_rmsnorm", t0)
                    self._batch(
                        [hnorm, hnorm],
                        [layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight],
                        [self.buf["gate"], self.buf["up"]],
                    )
                    t0 = mark("tae_batch", t0)
                    if self.use_own_silu:
                        mlp = torch_fl._C._s600_own_silu_mul(
                            self.buf["gate"], self.buf["up"]
                        )
                    else:
                        mlp = (
                            torch.nn.functional.silu(self.buf["gate"]) * self.buf["up"]
                        )
                    t0 = mark("silu", t0)
                    self._batch([mlp], [layer.mlp.down_proj.weight], [self.buf["down"]])
                    t0 = mark("tae_batch", t0)
                    if not self.use_add_rmsnorm:
                        hidden = hidden + self.buf["down"]
                    t0 = mark("residual", t0)
                self.position += T
            # last row only: final norm + lm_head M=1
            t0 = time.perf_counter()
            if full_logits:
                if self.use_add_rmsnorm:
                    hidden = (hidden + self.buf["down"]).contiguous()
                hn_all = self._rmsnorm_t(
                    hidden, model.model.norm.weight, (self.n_layers, "final")
                )
                if "logits16" not in self.buf:
                    self.buf["logits16"] = torch.empty(
                        (T, self.vocab), dtype=torch.float16, device=self.device
                    )
                self._batch([hn_all], [model.lm_head.weight], [self.buf["logits16"]])
                self.last_logits16 = self.buf["logits16"]
                t0 = mark("lm_head", t0)
                tok = int(torch.argmax(self.last_logits16[T - 1].float()).cpu())
                t0 = mark("argmax", t0)
            else:
                if self.use_add_rmsnorm:
                    last = (hidden[-1] + self.buf["down"][-1]).unsqueeze(0).contiguous()
                else:
                    last = hidden[-1:, :].contiguous()
                hn = self._rmsnorm(last, model.model.norm.weight, self.eps).contiguous()
                t0 = mark("final_norm", t0)
                self._batch([hn], [model.lm_head.weight], [self.buf["logits"]])
                t0 = mark("lm_head", t0)
                tok = int(torch.argmax(self.buf["logits"][0].float()).cpu())
                t0 = mark("argmax", t0)
        total = time.perf_counter() - t_start
        self.last_total_s = total
        self.last_timings = {
            k: v * 1000.0 for k, v in sorted(timings.items(), key=lambda kv: -kv[1])
        }
        self.last_sub_timings = {
            k: v * 1000.0 for k, v in sorted(sub.items(), key=lambda kv: -kv[1])
        }
        self.last_python_overhead_s = max(0.0, total - sum(timings.values()))
        return tok
