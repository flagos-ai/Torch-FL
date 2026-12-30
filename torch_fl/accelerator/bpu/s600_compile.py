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

"""S600 graph-compile prototype.

This is the first cut of the self-developed S600 compile backend:

  * ``backend="s600"`` is a Dynamo backend that receives the whole traced FX
    graph (Qwen3 traces with zero graph breaks under ``fullgraph=True``).
  * The pass matches the Qwen3 hot spots (RMSNorm, RoPE, SiLU-Mul, SDPA) to
    ``torch.ops.s600.*`` custom ops.  The Python implementations below are
    *dummy* decompositions: they let the transformed graph run today and
    verify numerical equivalence; the real fused VPU kernels from the isa
    work plug into the same op names later.
  * ``analyze_graph`` reports the before/after task ledger used by the plan /
    C++ replay design (``plan.py``/``s600_plan``).

"""

from __future__ import annotations

import hashlib
import inspect
import os
import threading
from collections import Counter
from typing import Any, Optional

import torch
import torch.fx

__all__ = [
    "s600_backend",
    "register_s600_ops",
    "register_s600_backend",
    "analyze_graph",
]

_OPS_REGISTERED = False
_BACKEND_REGISTERED = False


def _register_ops() -> None:
    """Register dummy ``s600::*`` custom ops (idempotent)."""
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return
    # If another module already defined the namespace, keep it.
    try:
        if hasattr(torch.ops, "s600") and hasattr(torch.ops.s600, "rmsnorm"):
            _OPS_REGISTERED = True
            return
    except Exception:
        pass

    @torch.library.custom_op("s600::rmsnorm", mutates_args=())
    def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        """Dummy fallback: Qwen3RMSNorm's eager decomposition."""
        dtype = x.dtype
        xf = x.to(torch.float32)
        var = xf.pow(2).mean(-1, keepdim=True)
        y = xf * torch.rsqrt(var + eps)
        return weight * y.to(dtype)

    @rmsnorm.register_fake
    def _(x, weight, eps):
        return torch.empty_like(x)

    @torch.library.custom_op("s600::rope", mutates_args=())
    def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Dummy fallback: rotate_half(x) * sin + x * cos."""
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        rot = torch.cat((-x2, x1), dim=-1)
        return x * cos + rot * sin

    @rope.register_fake
    def _(x, cos, sin):
        return torch.empty_like(x)

    @torch.library.custom_op("s600::silu_mul", mutates_args=())
    def silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """s600 fused silu_mul_f16 (fallback: silu(gate) * up).

        Uses isa's own VPU kernel via ``torch_fl._C._s600_own_silu_mul`` when
        available (n in 1..49152, contiguous f16); otherwise keeps the eager
        decomposition so compilation still works on older libs600ops builds.
        """
        try:
            import torch_fl

            c = getattr(torch_fl, "_C", None)
            fn = getattr(c, "_s600_own_silu_mul", None) if c is not None else None
            if (
                fn is not None
                and gate.dtype == torch.float16
                and up.dtype == torch.float16
                and gate.is_contiguous()
                and up.is_contiguous()
                and 1 <= gate.numel() <= 49152
            ):
                return fn(gate, up)
        except Exception:
            pass
        return torch.nn.functional.silu(gate) * up

    @silu_mul.register_fake
    def _(gate, up):
        return torch.empty_like(gate)

    @torch.library.custom_op("s600::sdpa", mutates_args=())
    def sdpa(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale: Optional[float] = None,
        enable_gqa: bool = False,
    ) -> torch.Tensor:
        """Dummy fallback for attention.

        For a single decode query with no mask, decompose explicitly and scale
        **Q** (shape ``[B, H, 1, D]``, independent of kv_len) instead of calling
        PyTorch's SDPA math, which scales the transposed K (``[B, H, D, N]``)
        and overflows the VPU binary bucket once ``N > 64`` (16*128*65=133120 >
        131072).  The explicit path is also what the TAE long-bmm + long-row
        softmax plan executes: QK bmm -> softmax -> PV bmm.
        """
        if dropout_p == 0.0 and q.dim() == 4 and q.device.type == "flagos":
            from .s600_sdpa import s600_sdpa_math

            return s600_sdpa_math(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=0.0,
                is_causal=is_causal,
                scale=scale,
                enable_gqa=enable_gqa,
            )
        return torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )

    @sdpa.register_fake
    def _(
        q,
        k,
        v,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=None,
        enable_gqa=False,
    ):
        return q.new_empty((*q.shape[:-1], v.shape[-1]))

    _OPS_REGISTERED = True


# ---------------------------------------------------------------------------
# FX helpers
# ---------------------------------------------------------------------------

_METHOD_OP = {
    "mul": "mul",
    "add": "add",
    "to": "to",
    "pow": "pow",
    "mean": "mean",
    "transpose": "transpose",
    "reshape": "reshape",
    "view": "view",
    "unsqueeze": "unsqueeze",
    "expand": "expand",
    "neg": "neg",
    "contiguous": "contiguous",
    "cos": "cos",
    "sin": "sin",
    "item": "item",
}

_METADATA_METHODS = {
    "view",
    "reshape",
    "transpose",
    "unsqueeze",
    "expand",
    "contiguous",
    "slice",
    "item",
    "numel",
    "le",
}


def _name(node: torch.fx.Node) -> str:
    if node.op == "call_function":
        return getattr(node.target, "__name__", str(node.target))
    if node.op == "call_method":
        return str(node.target)
    return node.op


def _is_method(node: Any, name: str) -> bool:
    return (
        isinstance(node, torch.fx.Node)
        and node.op == "call_method"
        and node.target == name
    )


def _is_func(node: Any, name: str) -> bool:
    return (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and _name(node) == name
    )


def _is_arith(node: Any, name: str) -> bool:
    """Match ``x.op(...)`` and ``op(x, ...)`` forms of an arithmetic op."""
    return _is_method(node, name) or _is_func(node, name)


def _single_user(node: torch.fx.Node) -> Optional[torch.fx.Node]:
    users = list(node.users)
    return users[0] if len(users) == 1 else None


def _check_slice_pair(x1: torch.fx.Node, x2: torch.fx.Node) -> Optional[torch.fx.Node]:
    """Return the common base of two complementary getitem slices, or None."""
    if not (isinstance(x1, torch.fx.Node) and isinstance(x2, torch.fx.Node)):
        return None
    if _name(x1) not in ("getitem", "slice") or _name(x2) not in ("getitem", "slice"):
        return None
    if not x1.args or not x2.args:
        return None
    base = x1.args[0]
    if not isinstance(base, torch.fx.Node) or base is not x2.args[0]:
        return None
    # Both must be select/slice views of the same tensor; the exact bounds are
    # checked by the rotate_half structure below (one half each).
    return base


def _match_rot_half(
    neg: torch.fx.Node,
) -> Optional[tuple[torch.fx.Node, torch.fx.Node, torch.fx.Node]]:
    """Return (base, x1, x2) if neg is ``-x2`` feeding ``cat((-x2, x1))``."""
    if not _is_method(neg, "neg") or not neg.args:
        return None
    x2 = neg.args[0]
    base = None
    cat = None
    for u in neg.users:
        if _is_func(u, "cat"):
            cat = u
            break
    if cat is None:
        return None
    if not cat.args:
        return None
    items = cat.args[0]
    if not isinstance(items, (list, tuple)) or len(items) != 2:
        return None
    if items[0] is not neg:
        return None
    x1 = items[1]
    base = _check_slice_pair(x1, x2)
    if base is None:
        return None
    return base, x1, x2


def _unsqueeze_source(node: Any) -> Any:
    if _is_method(node, "unsqueeze") and node.args:
        return node.args[0]
    return node


def _replace_with_op(
    gm: torch.fx.GraphModule, old: torch.fx.Node, op, args, kwargs=None
) -> None:
    with gm.graph.inserting_before(old):
        new = gm.graph.call_function(op, args=tuple(args), kwargs=kwargs or {})
    old.replace_all_uses_with(new)
    new.meta = dict(getattr(old, "meta", {}) or {})


# ---------------------------------------------------------------------------
# Pattern passes
# ---------------------------------------------------------------------------


def _node_rank(node: Any) -> Optional[int]:
    meta = getattr(node, "meta", {}) or {}
    value = meta.get("example_value")
    if isinstance(value, torch.Tensor):
        return value.dim()
    tensor_meta = meta.get("tensor_meta")
    shape = getattr(tensor_meta, "shape", None)
    if shape is not None:
        return len(shape)
    return None


def _mean_last_dim_keepdim(node: Any) -> bool:
    """Match ``mean(-1, keepdim=True)`` (or an equivalent last-axis dim)."""
    if not _is_method(node, "mean"):
        return False
    args = node.args[1:]
    kwargs = node.kwargs or {}
    if len(args) > 2:
        return False
    if "dim" in kwargs and len(args) >= 1:
        return False
    if "keepdim" in kwargs and len(args) >= 2:
        return False
    dim = kwargs.get("dim", args[0] if len(args) >= 1 else None)
    keepdim = kwargs.get("keepdim", args[1] if len(args) >= 2 else False)
    if kwargs.get("dtype") is not None:
        return False
    if not isinstance(keepdim, bool) or not keepdim:
        return False
    if isinstance(dim, bool) or not isinstance(dim, int):
        return False
    if dim == -1:
        return True
    rank = _node_rank(node.args[0] if node.args else None)
    return rank is not None and dim == rank - 1


def _pass_rmsnorm(gm: torch.fx.GraphModule) -> int:
    """Match Qwen3RMSNorm and replace with ``s600.rmsnorm``.

    Pattern (Dynamo graph):
        xf = x.to(float32)
        var = xf.pow(2).mean(-1)
        r = rsqrt(var + eps)
        y = (xf * r).to(dtype)
        out = weight * y
    """
    count = 0
    for rsqrt in list(gm.graph.nodes):
        if not _is_func(rsqrt, "rsqrt") or not rsqrt.args:
            continue
        add = rsqrt.args[0]
        if not _is_arith(add, "add") or len(add.args) != 2 or add.kwargs:
            continue
        a0, a1 = add.args
        # eps may be on either side after constant folding.
        if _is_method(a0, "mean"):
            variance, eps = a0, a1
        elif _is_method(a1, "mean"):
            variance, eps = a1, a0
        else:
            continue
        if not _mean_last_dim_keepdim(variance):
            continue
        pow_node = variance.args[0] if variance.args else None
        if not _is_method(pow_node, "pow") or len(pow_node.args) < 2:
            continue
        xf, exponent = pow_node.args[0], pow_node.args[1]
        if exponent not in (2, 2.0):
            continue
        if not _is_method(xf, "to") or not xf.args:
            continue
        x = xf.args[0]
        to_dtype = xf.args[1] if len(xf.args) > 1 else xf.kwargs.get("dtype")
        if to_dtype not in (torch.float32, torch.float, "float32"):
            continue
        if not isinstance(eps, (int, float)):
            continue
        # xf users must be exactly pow and the norm multiply.
        if len(xf.users) < 2:
            continue
        mul = None
        for u in xf.users:
            if _is_arith(u, "mul") and any(a is rsqrt for a in u.args):
                mul = u
                break
        if mul is None:
            continue
        m0, m1 = mul.args[0], mul.args[1]
        if m0 is not xf and m1 is not xf:
            continue
        # (xf * rsqrt).to(f16)
        cast = None
        for u in mul.users:
            if _is_method(u, "to"):
                cast = u
                break
        if cast is None:
            continue
        # weight * cast (weight may be on either side)
        out = None
        weight = None
        for u in cast.users:
            if _is_arith(u, "mul") and len(u.args) == 2:
                other = u.args[1] if u.args[0] is cast else u.args[0]
                if isinstance(other, torch.fx.Node):
                    out, weight = u, other
                    break
        if out is None or weight is None:
            continue
        # Make sure the intermediate nodes only have the expected users.
        if _single_user(add) is not rsqrt or _single_user(pow_node) is not variance:
            continue
        if _single_user(variance) is not add or _single_user(rsqrt) is not mul:
            continue
        if _single_user(mul) is not cast:
            continue
        _replace_with_op(gm, out, torch.ops.s600.rmsnorm, (x, weight, float(eps)))
        count += 1
    if count:
        gm.graph.eliminate_dead_code()
    return count


def _pass_silu_mul(gm: torch.fx.GraphModule) -> int:
    """Match ``mul(silu(gate), up)`` and replace with ``s600.silu_mul``."""
    count = 0
    for node in list(gm.graph.nodes):
        if not _is_method(node, "mul") or len(node.args) != 2:
            continue
        gate_node = None
        up = None
        for a, b in ((node.args[0], node.args[1]), (node.args[1], node.args[0])):
            if _is_func(a, "silu"):
                gate_node, up = a, b
                break
        if gate_node is None or not isinstance(up, torch.fx.Node):
            continue
        if not gate_node.args or not isinstance(gate_node.args[0], torch.fx.Node):
            continue
        if _single_user(gate_node) is not node:
            continue
        _replace_with_op(gm, node, torch.ops.s600.silu_mul, (gate_node.args[0], up))
        count += 1
    if count:
        gm.graph.eliminate_dead_code()
    return count


def _pass_rope(gm: torch.fx.GraphModule) -> int:
    """Match ``(x*cos) + (rotate_half(x)*sin)`` and replace with ``s600.rope``."""
    count = 0
    for neg in list(gm.graph.nodes):
        if not _is_method(neg, "neg"):
            continue
        matched = _match_rot_half(neg)
        if matched is None:
            continue
        base, x1, x2 = matched
        # neg -> cat -> mul_s
        cat = _single_user(neg)
        if cat is None or not _is_func(cat, "cat"):
            continue
        mul_s = _single_user(cat)
        if mul_s is None or not _is_method(mul_s, "mul") or len(mul_s.args) != 2:
            continue
        sin_u = mul_s.args[1] if mul_s.args[0] is cat else mul_s.args[0]
        if not isinstance(sin_u, torch.fx.Node):
            continue
        add = _single_user(mul_s)
        if add is None or not _is_method(add, "add") or len(add.args) != 2:
            continue
        mul_c = add.args[0] if add.args[1] is mul_s else add.args[1]
        if not _is_method(mul_c, "mul") or len(mul_c.args) != 2:
            continue
        # mul_c must multiply the same base tensor by cos.
        if mul_c.args[0] is base:
            cos_u = mul_c.args[1]
        elif mul_c.args[1] is base:
            cos_u = mul_c.args[0]
        else:
            continue
        if not isinstance(cos_u, torch.fx.Node) or not isinstance(sin_u, torch.fx.Node):
            continue
        # Only fold when both bounds are unsqueeze views (or raw cos/sin).
        if not (_is_method(cos_u, "unsqueeze") or _is_method(cos_u, "to")):
            continue
        if not (_is_method(sin_u, "unsqueeze") or _is_method(sin_u, "to")):
            continue
        if _single_user(cat) is not mul_s or _single_user(mul_s) is not add:
            continue
        _replace_with_op(gm, add, torch.ops.s600.rope, (base, cos_u, sin_u))
        count += 1
    if count:
        gm.graph.eliminate_dead_code()
    return count


# The PyTorch builtin has no inspectable signature. Mirror its keyword-only
# boundary here so bad or future argument forms are left to the original op.
_SDPA_SIGNATURE = inspect.signature(
    lambda query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None, enable_gqa=False: (
        None
    )
)


def _is_scalar_literal(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _pass_sdpa(gm: torch.fx.GraphModule) -> int:
    """Mark ``scaled_dot_product_attention`` as ``s600.sdpa``.

    The full public signature is bound before lowering so positional and
    keyword forms keep the same mask, dropout, causal and GQA semantics.  Any
    argument shape the fused op cannot represent is left as the original call.
    """
    count = 0
    for node in list(gm.graph.nodes):
        if not _is_func(node, "scaled_dot_product_attention"):
            continue
        try:
            call = _SDPA_SIGNATURE.bind(*node.args, **node.kwargs)
        except TypeError:
            continue
        call.apply_defaults()
        bound = call.arguments
        q = bound["query"]
        k = bound["key"]
        v = bound["value"]
        attn_mask = bound["attn_mask"]
        dropout_p = bound["dropout_p"]
        is_causal = bound["is_causal"]
        scale = bound["scale"]
        enable_gqa = bound["enable_gqa"]
        if not (
            isinstance(q, torch.fx.Node)
            and isinstance(k, torch.fx.Node)
            and isinstance(v, torch.fx.Node)
        ):
            continue
        if attn_mask is not None and not isinstance(attn_mask, torch.fx.Node):
            continue
        if not _is_scalar_literal(dropout_p):
            continue
        if not isinstance(is_causal, bool):
            continue
        if is_causal and attn_mask is not None:
            continue
        if scale is not None and not _is_scalar_literal(scale):
            continue
        if not isinstance(enable_gqa, bool):
            continue
        _replace_with_op(
            gm,
            node,
            torch.ops.s600.sdpa,
            (
                q,
                k,
                v,
                attn_mask,
                float(dropout_p),
                is_causal,
                None if scale is None else float(scale),
                enable_gqa,
            ),
        )
        count += 1
    if count:
        gm.graph.eliminate_dead_code()
    return count


def analyze_graph(gm: torch.fx.GraphModule) -> Counter:
    """Raw node statistics of a Dynamo FX graph (before/after passes)."""
    c = Counter()
    for node in gm.graph.nodes:
        if node.op == "call_function":
            c["func:" + _name(node)] += 1
        elif node.op == "call_method":
            c["method:" + str(node.target)] += 1
        elif node.op == "placeholder":
            c["placeholder"] += 1
        elif node.op == "output":
            c["output"] += 1
    return c


def _estimate_tasks(before: Counter, matches: dict) -> dict:
    """Rough device-task ledger for the Qwen3-style graph.

    The per-pattern baseline costs are calibrated against the Qwen3-0.6B
    decode profile (1893 ops / token): norm 8, rope chain 5, silu-mul 2,
    sdpa 12, linear 1.  This is a planning aid, not a simulator.
    """
    n_norm = matches["rmsnorm"]
    n_rope = matches["rope"]
    n_silu = matches["silu_mul"]
    n_sdpa = matches["sdpa"]
    n_linear = before.get("func:linear", 0)
    n_cat = before.get("func:cat", 0)
    kv_cat = max(0, n_cat - n_rope)
    # Residual adds: graph has ~2 per layer; keep as raw add count minus the
    # two adds consumed by norm eps and rope.
    n_add = before.get("method:add", 0)
    residual_add = max(0, n_add - n_norm - n_rope)
    misc = 8  # embedding/arange/cos/sin/empty placeholders; calibrated
    baseline = (
        n_norm * 8
        + n_rope * 5
        + n_silu * 2
        + n_sdpa * 12
        + kv_cat * 1
        + residual_add * 1
        + n_linear * 1
        + misc
    )
    fused = {
        "rmsnorm": n_norm * 1,
        "rope": n_rope * 1,  # one task per q/k chain; 2/layer
        "silu_mul": n_silu * 1,
        "sdpa": n_sdpa * 1,
        "kv_cat": kv_cat * 1,
        "residual_add": residual_add * 1,
        "linear": n_linear * 1,
        "misc": misc,
    }
    total_fused = sum(fused.values())
    return {
        "baseline": baseline,
        "fused": total_fused,
        "fused_breakdown": fused,
        "matches": matches,
    }


def analyze_and_rewrite(
    gm: torch.fx.GraphModule, example_inputs, *, fusion: bool = True
) -> dict:
    """Run the S600 passes on *gm* (in place) and return the statistics."""
    _register_ops()
    before = analyze_graph(gm)
    stats: dict[str, Any] = {"before": dict(before)}
    # Even a parameter with a static address can change in place. Dynamo's
    # example values are not value guards: leave .item() reads in the graph.
    stats["items_folded"] = 0
    if not fusion:
        stats["matches"] = {"rmsnorm": 0, "rope": 0, "silu_mul": 0, "sdpa": 0}
        stats.update(_estimate_tasks(before, stats["matches"]))
        return stats

    # Match only literal eps/scale values; dynamic reads remain runtime inputs.
    m_silu = _pass_silu_mul(gm)
    m_sdpa = _pass_sdpa(gm)
    m_rope = _pass_rope(gm)
    m_norm = _pass_rmsnorm(gm)
    gm.recompile()
    matches = {"rmsnorm": m_norm, "rope": m_rope, "silu_mul": m_silu, "sdpa": m_sdpa}
    stats["matches"] = matches
    stats["after"] = dict(analyze_graph(gm))
    stats.update(_estimate_tasks(before, matches))
    return stats


# ---------------------------------------------------------------------------
# Dynamo backend
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Full-prefill graph -> Qwen3PrefillExecutor dispatch
# ---------------------------------------------------------------------------
class _EmbedProxy:
    def __init__(self, weight):
        self.weight = weight

    def __call__(self, ids):
        return torch.nn.functional.embedding(ids, self.weight)


class _RotaryProxy:
    def __init__(self, inv_freq, attention_scaling):
        self.inv_freq = inv_freq
        self.attention_scaling = attention_scaling

    def __call__(self, x, pos):
        inv = self.inv_freq.float().cpu()[None, :, None]
        pe = pos.detach().cpu()[:, None, :].float()
        freqs = (inv @ pe).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = (emb.cos() * self.attention_scaling).to(x.dtype).to(x.device)
        sin = (emb.sin() * self.attention_scaling).to(x.dtype).to(x.device)
        return cos, sin


def _to_ns(tree):
    import types

    if isinstance(tree, dict):
        if tree and all(isinstance(k, str) and k.isdigit() for k in tree):
            return [_to_ns(tree[k]) for k in sorted(tree, key=int)]
        return types.SimpleNamespace(**{k: _to_ns(v) for k, v in tree.items()})
    return tree


def _put(tree, path, value):
    cur = tree
    for k in path[:-1]:
        cur = cur.setdefault(k, {})
    cur[path[-1]] = value


# One reviewed, static, cache-free Qwen3-0.6B program, not a family of graphs.
# See s600_compile_plan.md §6.36 for the capture and validation procedure.
_QWEN3_PREFILL_SIGNATURE = (
    "e7faa628366622a50a2ce1e7f8f5d1f16e7737e46c58383065c190f8d1957c83"
)


def _prefill_signature(gm, inputs):
    """Include operations, literals, edges, the return pytree and the input ABI.

    Graph size, placeholder names and even the final logits producer cannot
    establish equivalence. Regenerate the FX source from the live graph; a
    different trace (including a change in FX formatting) must fail closed.
    Tensor *values* are not constants here: guard the bindings separately.
    """
    src = gm.graph.python_code(root_module="self").src
    specs = tuple((tuple(t.shape), t.dtype, t.device, t.layout) for t in inputs)
    return hashlib.sha256((src + repr(specs)).encode()).hexdigest()


def _is_cache_placeholder_name(name: str) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in ("past", "cache", "keys", "values"))


def _build_prefill_proxy(gm, example_inputs):
    """Map a full-prefill graph to a model proxy, or None when unsupported.

    The executor owns a static KV cache and has no way to ingest caller-supplied
    past tensors, so any graph carrying KV/cache placeholders declines the fast
    path and executes the original graph.
    """
    import types

    phs = [n for n in gm.graph.nodes if n.op == "placeholder"]
    if len(phs) != len(example_inputs):
        return None
    tree = {"config": {}}
    ids_idx = None
    for i, (n, ex) in enumerate(zip(phs, example_inputs)):
        name = n.name
        if _is_cache_placeholder_name(name):
            return None
        if "input_ids" in name:
            if ids_idx is not None or not isinstance(ex, torch.Tensor):
                return None
            ids_idx = i
            continue
        if not isinstance(ex, torch.Tensor):
            return None
        if name.startswith("l_args_0_modules_"):
            body = name[len("l_args_0_modules_") :]
            if body.endswith("_parameters_weight_"):
                mod = body[: -len("_parameters_weight_")]
                path = mod.split("_modules_") + ["weight"]
                _put(tree, path, ex)
            elif body.endswith("_buffers_inv_freq_"):
                mod = body[: -len("_buffers_inv_freq_")]
                path = mod.split("_modules_") + ["inv_freq"]
                _put(tree, path, ex)
            elif body.endswith("_attention_scaling"):
                mod = body[: -len("_attention_scaling")]
                path = mod.split("_modules_") + ["attention_scaling"]
                _put(tree, path, ex)
            else:
                return None
            continue
        # Any other runtime tensor (position ids, masks, extra inputs) changes
        # the math the executor would compute, so decline instead of ignoring it.
        return None
    if ids_idx is None:
        return None
    try:
        model_tree = tree.get("model", {})
        # embed/lm_head proxies and config inference
        layers = model_tree.get("layers", {})
        n_layers = len(layers) if isinstance(layers, dict) else 0
        embed_w = model_tree.get("embed_tokens", {}).get("weight")
        lm_head = tree.get("lm_head", {}).get("weight")
        if lm_head is None:
            lm_head = model_tree.get("lm_head", {}).get("weight")
        if lm_head is None and embed_w is not None:
            lm_head = embed_w
        if embed_w is None or layers is None or "0" not in layers:
            return None
        q_proj = layers["0"]["self_attn"]["q_proj"]["weight"]
        k_proj = layers["0"]["self_attn"]["k_proj"]["weight"]
        q_norm = layers["0"]["self_attn"]["q_norm"]["weight"]
        gate = layers["0"]["mlp"]["gate_proj"]["weight"]
        hidden = int(embed_w.shape[1])
        vocab = int(embed_w.shape[0])
        head_dim = int(q_norm.shape[0])
        n_heads = int(q_proj.shape[0]) // head_dim
        n_kv = int(k_proj.shape[0]) // head_dim
        inter = int(gate.shape[0])
    except (KeyError, TypeError, AttributeError, IndexError, ZeroDivisionError):
        return None
    cfg = types.SimpleNamespace(
        hidden_size=hidden,
        num_hidden_layers=n_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv,
        head_dim=head_dim,
        intermediate_size=inter,
        vocab_size=vocab,
        rms_norm_eps=1e-6,
    )
    tree["config"] = cfg
    # attach lm_head under model too (executor uses model.lm_head.weight)
    if lm_head is not None:
        model_tree.setdefault("lm_head", {})["weight"] = lm_head
    model_obj = _to_ns(model_tree)
    emb = getattr(model_obj, "embed_tokens", None)
    if emb is not None and hasattr(emb, "weight"):
        model_obj.embed_tokens = _EmbedProxy(emb.weight)
    rot = getattr(model_obj, "rotary_emb", None)
    if rot is not None:
        inv = getattr(rot, "inv_freq", None)
        scal = getattr(rot, "attention_scaling", None)
        if scal is None:
            scal = 1.0
        elif isinstance(scal, torch.Tensor):
            scal = float(scal.item())
        if inv is not None:
            model_obj.rotary_emb = _RotaryProxy(inv, scal)
    root = types.SimpleNamespace(model=model_obj, config=cfg, lm_head=model_obj.lm_head)
    return root, ids_idx


def _make_prefill_entry(gm, example_inputs):
    if not all(
        isinstance(t, torch.Tensor) and t.is_contiguous() for t in example_inputs
    ):
        return None
    if _prefill_signature(gm, example_inputs) != _QWEN3_PREFILL_SIGNATURE:
        return None
    built = _build_prefill_proxy(gm, example_inputs)
    if built is None:
        return None
    proxy, ids_idx = built
    if proxy.config.num_attention_heads != 2 * proxy.config.num_key_value_heads:
        return None

    # The executor captures parameters and precomputes tables from buffers.
    # Snapshot every non-ID binding, not Dynamo's mutable example_inputs list.
    # An inference tensor has no version counter to protect those tables.
    bindings = []
    for index, tensor in enumerate(example_inputs):
        if index == ids_idx:
            continue
        if tensor.is_inference():
            return None
        bindings.append((index, tensor, tensor._version))
    ids_device = example_inputs[ids_idx].device
    ids_dtype = example_inputs[ids_idx].dtype
    from .s600_prefill import Qwen3PrefillExecutor

    # Each compiled entry owns its executor and KV cache: a module-level
    # executor would let one request's cache continue another request.
    ex = Qwen3PrefillExecutor(proxy, max_seq=512, chunk=16)
    lock = threading.Lock()

    def prefill_forward(*args, **kwargs):
        if kwargs or len(args) != len(bindings) + 1:
            return gm.forward(*args, **kwargs)
        ids = args[ids_idx]
        if (
            not isinstance(ids, torch.Tensor)
            or ids.shape != (1, 16)
            or ids.device != ids_device
            or ids.dtype != ids_dtype
            or not ids.is_contiguous()
        ):
            return gm.forward(*args)
        # The executor reuses both logits and KV storage. A contiguous view can
        # still alias those buffers; return snapshots before allowing reuse.
        with lock:
            if any(
                args[i] is not tensor
                or tensor._version != version
                or (torch.is_grad_enabled() and tensor.requires_grad)
                for i, tensor, version in bindings
            ):
                return gm.forward(*args)
            ex.prefill(ids, reset=True, full_logits=True)
            outs = []
            for lay in range(ex.n_layers):
                for cache in (ex.kv_v, ex.kv_k):
                    part = cache[lay, 0::2, : ex.position, :].unsqueeze(0)
                    outs.append(part.clone(memory_format=torch.contiguous_format))
            outs.append(ex.last_logits16.unsqueeze(0).clone())
            return tuple(outs)

    return prefill_forward


def s600_backend(gm: torch.fx.GraphModule, example_inputs) -> Any:
    """Dynamo backend entry: fold/rewrite and return the executable graph.

    Prototype: the transformed graph still executes the dummy custom ops
    through eager ATen; the C++ plan/replay executor will replace this
    execution path once the fused kernels and plan runtime land.
    """
    verbose = os.environ.get("FLAGOS_S600_COMPILE_DEBUG", "0") not in ("", "0")
    fusion = os.environ.get("FLAGOS_S600_FUSION", "1") not in ("", "0")
    if os.environ.get("FLAGOS_S600_PREFILL_EXEC") == "1":
        try:
            entry = _make_prefill_entry(gm, example_inputs)
            if entry is not None:
                if verbose:
                    import sys

                    print(
                        "[s600] full prefill graph -> Qwen3PrefillExecutor",
                        file=sys.stderr,
                        flush=True,
                    )
                return entry
            if verbose:
                import sys

                print(
                    "[s600] prefill fast path declined; running graph",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001 - fall back to graph execution
            import sys

            print(
                f"[s600] prefill executor dispatch failed ({exc!r}); running graph",
                file=sys.stderr,
                flush=True,
            )
    try:
        stats = analyze_and_rewrite(gm, example_inputs, fusion=fusion)
        if verbose or sum(stats["before"].values()) > 100:
            import sys

            print(
                "[s600] graph nodes=%d folded_items=%d matches=%s baseline_tasks=%d fused_tasks=%d breakdown=%s"
                % (
                    sum(stats["before"].values()),
                    stats["items_folded"],
                    stats["matches"],
                    stats.get("baseline", 0),
                    stats.get("fused", 0),
                    stats.get("fused_breakdown", {}),
                ),
                file=sys.stderr,
                flush=True,
            )
        setattr(gm, "_s600_stats", stats)
        # Lower the transformed graph to the static plan IR (working draft).
        # ``FLAGOS_S600_LOWER=0`` skips it for pure-eager A/B runs.
        if os.environ.get("FLAGOS_S600_LOWER", "1") not in ("", "0"):
            try:
                from .s600_lower import lower_graph_to_plan

                phase = "decode"
                q_len = 1
                for ex in example_inputs:
                    if (
                        isinstance(ex, torch.Tensor)
                        and ex.dtype in (torch.int64, torch.int32)
                        and ex.dim() == 2
                    ):
                        q_len = int(ex.shape[-1])
                        phase = "prefill" if q_len > 1 else "decode"
                        break
                plan = lower_graph_to_plan(
                    gm,
                    example_inputs,
                    phase=phase,
                    q_len=q_len,
                    rowstack_launches_per_linear=2,
                    fused_attention=False,
                )
                setattr(gm, "_s600_plan", plan)
                if verbose or sum(stats["before"].values()) > 100:
                    import sys

                    print(
                        "[s600] plan phase=%s q_len=%d tasks=%d counts=%s buffers=%d args=%d"
                        % (
                            phase,
                            q_len,
                            len(plan.tasks),
                            plan.task_counts(),
                            len(plan.buffers),
                            len(plan.argslots),
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
            except Exception as exc:  # pragma: no cover - prototype safety net
                import sys

                print(
                    f"[s600] plan lowering failed (graph still runs eager): {exc!r}",
                    file=sys.stderr,
                    flush=True,
                )
    except Exception as exc:  # pragma: no cover - prototype safety net
        import sys

        print(
            f"[s600] graph pass failed, falling back to eager graph: {exc!r}",
            file=sys.stderr,
            flush=True,
        )
    return gm.forward


def register_s600_ops() -> None:
    _register_ops()


def register_s600_backend() -> None:
    global _BACKEND_REGISTERED
    if _BACKEND_REGISTERED:
        return
    _register_ops()
    try:
        torch._dynamo.register_backend(name="s600", compiler_fn=s600_backend)
    except Exception:
        try:
            from torch._dynamo.backends.registry import register_backend as _rb

            _rb(name="s600", compiler_fn=s600_backend)
        except Exception:
            from torch._dynamo.backends.registry import register_backend as _rb

            _rb("s600", s600_backend)
    _BACKEND_REGISTERED = True
