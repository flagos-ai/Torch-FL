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

"""Static execution-plan IR for the S600 graph compiler (working-tree draft).

The plan is the hand-off between the Dynamo/FX passes and the C++ replay
executor:

* :class:`BufferSlot` -- one persistent/static device buffer (weight, input,
  activation, output, or a pre-allocated KV cache).
* :class:`ArgSlot` -- per-replay runtime argument (input tensor, scalar such
  as ``kv_len``).
* :class:`Task` -- one device submission: kernel identity, input/output buffer
  slots, scalar params, and the core/stream placement hint.
* :class:`S600Plan` -- ordered task list + buffers + arg slots + outputs, keyed
  by shape bucket (phase, batch, q_len, dtype).  Decode plans are generated
  once and take ``kv_len`` as a runtime argument; KV addresses are computed as
  ``base + layer * layer_stride + head * head_stride + kv_len * token_stride``.

The C++ side currently carries the same data in ``S600ReplayTask`` /
``Runtime::RunRecorded`` (record/replay prototype).  The next step is to lower
the FX graph directly into these slots/tasks and feed them to the C++ plan
executor, removing the eager-op recording step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "BufferSlot",
    "ArgSlot",
    "Task",
    "S600Plan",
    "PlanCache",
    "KvBucketTable",
    "build_qwen3_plan_template",
]


@dataclass
class BufferSlot:
    """A static device buffer.

    For ``kind == "kv"`` the slot describes one cache tensor and the
    ``layer_stride`` / ``head_stride`` / ``token_stride`` fields are element
    strides used by :meth:`kv_offset`.  All strides are in elements.
    """

    id: int
    kind: str  # weight | input | activation | kv | output
    shape: Tuple[int, ...] = ()
    dtype: str = "f16"
    nbytes: int = 0
    base: int = 0
    layer_stride: int = 0
    head_stride: int = 0
    token_stride: int = 0
    max_len: int = 0
    num_layers: int = 0
    n_heads: int = 0
    head_dim: int = 0
    # Runtime binding: when kind is input/output/weight and the caller keeps
    # the tensor at a stable address; otherwise the plan allocates it.
    persistent: bool = True

    def kv_offset(self, layer: int, kv_len: int, head: int = 0) -> int:
        return (
            self.base
            + layer * self.layer_stride
            + head * self.head_stride
            + kv_len * self.token_stride
        )

    def kv_nbytes(self, layer: int, kv_len: int, head: int = 0, count: int = 1) -> int:
        esize = {
            "f16": 2,
            "f32": 4,
            "bf16": 2,
            "i8": 1,
            "u8": 1,
            "i32": 4,
            "i64": 8,
        }.get(self.dtype, 2)
        return count * esize

    @property
    def layer_nbytes(self) -> int:
        return (
            self.layer_stride * 2
            if self.dtype in ("f16", "bf16")
            else self.layer_stride * 4
        )


@dataclass(frozen=True)
class ArgSlot:
    name: str
    kind: str  # tensor | int | float | None
    dtype: str = ""
    index: int = -1  # flattened argument index, -1 = plan constant


@dataclass
class Task:
    kind: str
    kernel: str
    inputs: Tuple[int, ...] = ()
    outputs: Tuple[int, ...] = ()
    scalars: Tuple[Any, ...] = ()
    core: int = 0
    stream: int = 0
    deps: Tuple[int, ...] = ()
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "kernel": self.kernel,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "scalars": list(self.scalars),
            "core": self.core,
            "stream": self.stream,
            "deps": list(self.deps),
            "note": self.note,
        }


@dataclass
class S600Plan:
    phase: str  # "prefill" | "decode"
    batch: int
    q_len: int
    dtype: str = "f16"
    buffers: List[BufferSlot] = field(default_factory=list)
    tasks: List[Task] = field(default_factory=list)
    argslots: List[ArgSlot] = field(default_factory=list)
    outputs: Tuple[int, ...] = ()
    consts: Dict[str, Any] = field(default_factory=dict)
    # Shape-bucket key for kernel descriptors whose shapes are specialised.
    kv_bucket_edges: Tuple[int, ...] = ()
    notes: List[str] = field(default_factory=list)

    def key(self) -> Tuple[Any, ...]:
        return (self.phase, self.batch, self.q_len, self.dtype)

    def add_buffer(self, slot: BufferSlot) -> int:
        self.buffers.append(slot)
        return slot.id

    def add_task(self, task: Task) -> int:
        self.tasks.append(task)
        return len(self.tasks) - 1

    def task_counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for t in self.tasks:
            out[t.kind] = out.get(t.kind, 0) + 1
        return out

    def kernel_key(self, name: str, kv_len: int = 0) -> Tuple[Any, ...]:
        """Cache key for a shape-specialised kernel descriptor.

        ``kv_len`` only participates when the plan declares bucket edges;
        a fused/TAE kernel that accepts a runtime seq_len keeps one entry.
        """
        bucket = 0
        for i, edge in enumerate(self.kv_bucket_edges):
            if kv_len > edge:
                bucket = i + 1
        return (name, self.phase, self.batch, self.q_len, self.dtype, bucket)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "phase": self.phase,
            "batch": self.batch,
            "q_len": self.q_len,
            "dtype": self.dtype,
            "buffers": [b.__dict__ for b in self.buffers],
            "tasks": [t.to_dict() for t in self.tasks],
            "argslots": [a.__dict__ for a in self.argslots],
            "outputs": list(self.outputs),
            "consts": dict(self.consts),
            "kv_bucket_edges": list(self.kv_bucket_edges),
        }


class PlanCache:
    """Caches plans by shape bucket; decode reuses one plan for all steps."""

    def __init__(self) -> None:
        self._plans: Dict[Tuple[Any, ...], S600Plan] = {}
        self._kernel_desc: Dict[Tuple[Any, ...], Any] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: Tuple[Any, ...]) -> Optional[S600Plan]:
        plan = self._plans.get(key)
        if plan is None:
            self.misses += 1
        else:
            self.hits += 1
        return plan

    def put(self, plan: S600Plan) -> S600Plan:
        self._plans[plan.key()] = plan
        return plan

    def get_or_create(self, key: Tuple[Any, ...], factory) -> S600Plan:
        plan = self.get(key)
        if plan is None:
            plan = self.put(factory())
        return plan

    def kernel_desc(self, plan: S600Plan, name: str, kv_len: int = 0) -> Any:
        k = plan.kernel_key(name, kv_len)
        return self._kernel_desc.get(k)

    def set_kernel_desc(
        self, plan: S600Plan, name: str, desc: Any, kv_len: int = 0
    ) -> None:
        self._kernel_desc[plan.kernel_key(name, kv_len)] = desc

    def clear(self) -> None:
        self._plans.clear()
        self._kernel_desc.clear()
        self.hits = self.misses = 0


class KvBucketTable:
    """Maps ``kv_len`` to a kernel-descriptor bucket without re-tracing FX."""

    def __init__(
        self, edges: Sequence[int] = (17, 64, 128, 256, 512, 1024, 2048, 4096)
    ) -> None:
        self.edges = tuple(sorted(int(e) for e in edges))

    def bucket(self, kv_len: int) -> int:
        for i, edge in enumerate(self.edges):
            if kv_len <= edge:
                return i
        return len(self.edges)

    def bounds(self, bucket: int) -> Tuple[int, int]:
        lo = 0 if bucket == 0 else self.edges[bucket - 1]
        hi = self.edges[bucket] if bucket < len(self.edges) else None
        return lo, hi  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Qwen3 template plan (task-accounting + KV-address test bed)
# ---------------------------------------------------------------------------


# Corrected 2026-12 device-task accounting for Qwen3-0.6B decode:
#   * TAE mm: 197 linear x 3 terms = 591 tasks (2-term: 394)
#   * TAE bmm: 2/layer x 28 = 56 tasks (one launch per bmm, all 16 heads)
#   * VPU fused: rmsnorm 113 (or 112 + final), rope 28 (q+k combined),
#     silu_mul 28, softmax 28, kv write 28, misc ~8.
#   * SDPA short term: 2 TAE bmm + 1 VPU softmax (+ optional scale/cast) ~4/layer.
def build_qwen3_plan_template(
    *,
    num_layers: int = 28,
    hidden: int = 1024,
    intermediate: int = 3072,
    kv_heads: int = 8,
    q_heads: int = 16,
    head_dim: int = 128,
    max_len: int = 4096,
    tae_terms: int = 3,
    tae_mm_mode: str = "rowstack_3term",
    tae_mm_launches: Optional[int] = None,
    fused_rmsnorm: bool = True,
    fused_rope: bool = True,
    fused_silu_mul: bool = True,
    fused_attention: bool = False,
    fused_add_rmsnorm: bool = True,
    static_kv_write: bool = True,
    sdpa_extra: bool = True,
    kv_bucket_edges: Optional[Sequence[int]] = (
        17,
        64,
        128,
        256,
        512,
        1024,
        2048,
        4096,
    ),
    phase: str = "decode",
    q_len: int = 1,
) -> S600Plan:
    """Build a task-level Qwen3 plan template (for budgets and IR tests).

    Corrected rowstack task budget for Qwen3-0.6B decode:
      * TAE mm rowstack (`S600_TAE_MM_TERMS=rs`, full 3-term precision):
        394 launches (k/v 1 launch, the rest 2 launches) instead of 591 terms;
        pass ``tae_mm_launches=591`` for the old term-level template.
        The 2-term variant keeps the same rowstack launch shape (394 tasks)
        but records ``tae_mm_mode="two_term"`` for precision/latency routing.
      * TAE bmm: 2/layer x 28 = 56; designed for arbitrary ``kv_len`` via
        shape-bucket kernel keys (``kv_bucket_edges``).
      * SDPA short term: 2 bmm + 1 softmax + 1 scale/extra = 4/layer = 112
        (fused_attention=True only if a TAE/ACU fused kernel exists).
      * VPU fused: rmsnorm 4/layer + final = 113, rope (q+k) 28,
        silu_mul 28, kv write 28, misc 8, residual 0 with add_rmsnorm.
      Default total = 711 tasks (3-term precision, rowstack).
    """
    if tae_mm_launches is None:
        tae_mm_launches = 394
    if tae_mm_launches < 1:
        raise ValueError("tae_mm_launches must be positive")
    plan = S600Plan(phase=phase, batch=1, q_len=q_len)
    plan.kv_bucket_edges = tuple(int(e) for e in (kv_bucket_edges or ()))
    lm_head_launches = max(1, tae_mm_launches % num_layers)
    mm_per_layer = (tae_mm_launches - lm_head_launches) // num_layers
    if (
        mm_per_layer < 0
        or mm_per_layer * num_layers + lm_head_launches != tae_mm_launches
    ):
        raise ValueError(
            f"tae_mm_launches={tae_mm_launches} cannot be split over {num_layers} layers"
        )
    plan.argslots = [
        ArgSlot("input_ids", "tensor", "i64", 0),
        ArgSlot("position_ids", "tensor", "i64", 1),
        ArgSlot("kv_len", "int", "i64", 2),
        ArgSlot("logits", "tensor", "f16", 3),
    ]
    act_slot = plan.add_buffer(
        BufferSlot(0, "activation", (hidden,), "f16", hidden * 2)
    )
    weight_slot = plan.add_buffer(BufferSlot(1, "weight", (hidden,), "f16", hidden * 2))
    plan.add_buffer(BufferSlot(2, "input", (1, q_len), "i64", q_len * 8))
    out_slot = plan.add_buffer(BufferSlot(3, "output", (1, q_len, 152064), "f16"))
    # One KV cache slot per layer, layout [B, Hkv, max_len, D]:
    # offset = base + layer*layer_stride + head*head_stride + kv_len*D.
    kv_base = 1024
    kv_layer_stride = kv_heads * max_len * head_dim
    kv_head_stride = max_len * head_dim
    kv_token_stride = head_dim
    kv_slot = plan.add_buffer(
        BufferSlot(
            4,
            "kv",
            (1, kv_heads, max_len, head_dim),
            "f16",
            num_layers * kv_layer_stride * 2,
            base=kv_base,
            layer_stride=kv_layer_stride,
            head_stride=kv_head_stride,
            token_stride=kv_token_stride,
            max_len=max_len,
            num_layers=num_layers,
            n_heads=kv_heads,
            head_dim=head_dim,
        )
    )

    def add_mm_launches(n: int, note: str) -> None:
        # Rowstack: each task is one TAE launch (M=16 row-stacked), already
        # carrying the full 3-term computation. `tae_mm_launches` counts these
        # launches, not the old per-term tasks.
        for i in range(n):
            plan.add_task(
                Task(
                    "tae_mm_term",
                    "tae_mm",
                    (act_slot,),
                    (act_slot,),
                    scalars=(tae_mm_mode, i),
                    note=note,
                )
            )

    for layer in range(num_layers):
        # 4 norms/layer: input, q_norm, k_norm, post-attention (all fused).
        for norm_i in range(4):
            if fused_rmsnorm:
                plan.add_task(
                    Task(
                        "rmsnorm",
                        "s600.rmsnorm",
                        (act_slot, weight_slot),
                        (act_slot,),
                        scalars=(1e-6,),
                        note="add_rmsnorm"
                        if (norm_i == 0 and fused_add_rmsnorm)
                        else f"norm{norm_i}",
                    )
                )
            else:
                # Existing 6-task VPU decomposition per norm: pow, mean, +eps,
                # rsqrt, x*rsqrt, weight*out (the two f16<->f32 casts are host
                # ops and are not counted as VPU tasks).
                for step in range(6):
                    plan.add_task(
                        Task(
                            "vpu_norm_steps",
                            "vpu",
                            (act_slot,),
                            (act_slot,),
                            note=f"norm{norm_i} step{step}",
                        )
                    )
        # Rowstack TAE launches for the 7 projections (k/v 1 launch, the
        # rest 2 launches in the default 394-launch schedule).
        add_mm_launches(mm_per_layer, f"layer{layer} rowstack")
        # RoPE q+k combined; optional KV append.
        if fused_rope:
            plan.add_task(
                Task(
                    "rope",
                    "s600.rope_kv",
                    (act_slot,),
                    (act_slot,),
                    note=f"layer{layer}",
                )
            )
        if static_kv_write:
            plan.add_task(
                Task(
                    "kv_write",
                    "s600.kv_write",
                    (act_slot,),
                    (kv_slot,),
                    scalars=(layer,),
                    note="append k/v at kv_len",
                )
            )
        # Attention.
        if fused_attention:
            plan.add_task(
                Task(
                    "sdpa", "s600.sdpa", (act_slot,), (act_slot,), note=f"layer{layer}"
                )
            )
        else:
            plan.add_task(
                Task(
                    "tae_bmm",
                    "tae_bmm",
                    (act_slot,),
                    (act_slot,),
                    scalars=("kv_len",),
                    note="qk; kernel key bucketed by kv_len",
                )
            )
            plan.add_task(
                Task(
                    "softmax",
                    "s600.softmax",
                    (act_slot,),
                    (act_slot,),
                    scalars=("kv_len",),
                    note="row softmax",
                )
            )
            plan.add_task(
                Task(
                    "tae_bmm",
                    "tae_bmm",
                    (act_slot,),
                    (act_slot,),
                    scalars=("kv_len",),
                    note="pv; kernel key bucketed by kv_len",
                )
            )
            if sdpa_extra:
                plan.add_task(
                    Task(
                        "sdpa_extra",
                        "vpu_scale_or_cast",
                        (act_slot,),
                        (act_slot,),
                        scalars=("kv_len",),
                        note="scale/cast; fold into rope/softmax if possible",
                    )
                )
        # SiLU-Mul (gate/up projections are already in the 7 linears above).
        if fused_silu_mul:
            plan.add_task(
                Task(
                    "silu_mul",
                    "s600.silu_mul",
                    (act_slot, act_slot),
                    (act_slot,),
                    note=f"layer{layer}",
                )
            )
        # Residual adds if not absorbed into add_rmsnorm.
        if not fused_add_rmsnorm:
            for _ in range(2):
                plan.add_task(
                    Task(
                        "residual",
                        "vpu_add",
                        (act_slot, act_slot),
                        (act_slot,),
                        note="residual",
                    )
                )
    # final norm + lm_head (one linear = tae_terms tasks)
    if fused_rmsnorm:
        plan.add_task(
            Task(
                "rmsnorm",
                "s600.rmsnorm",
                (act_slot, weight_slot),
                (act_slot,),
                scalars=(1e-6,),
                note="final",
            )
        )
    else:
        for step in range(6):
            plan.add_task(
                Task(
                    "vpu_norm_steps",
                    "vpu",
                    (act_slot,),
                    (act_slot,),
                    note=f"final step{step}",
                )
            )
    add_mm_launches(lm_head_launches, "lm_head rowstack")
    # misc: cos/sin/arange/embedding (precomputed table -> a few tasks)
    for _ in range(8):
        plan.add_task(Task("misc", "s600.small", (), (), note="embedding/pos/mask"))
    outputs = (out_slot,)
    plan.outputs = outputs
    plan.consts = {
        "tae_terms": tae_terms,
        "tae_mm_mode": tae_mm_mode,
        "tae_mm_launches": tae_mm_launches,
        "fused_rmsnorm": fused_rmsnorm,
        "fused_rope": fused_rope,
        "fused_silu_mul": fused_silu_mul,
        "fused_attention": fused_attention,
        "fused_add_rmsnorm": fused_add_rmsnorm,
        "static_kv_write": static_kv_write,
    }
    return plan


if __name__ == "__main__":
    # CPU-only self test (no BPU needed).
    plan = build_qwen3_plan_template()
    kv = plan.buffers[4]
    assert kv.kv_offset(layer=0, kv_len=0) == kv.base
    assert (
        kv.kv_offset(layer=1, kv_len=0) - kv.kv_offset(layer=0, kv_len=0)
        == kv.layer_stride
    )
    assert (
        kv.kv_offset(layer=0, kv_len=7) - kv.kv_offset(layer=0, kv_len=6)
        == kv.token_stride
    )
    c = plan.task_counts()
    assert c.get("tae_mm_term") == 394, c
    assert len(plan.tasks) == 711, (len(plan.tasks), c)
    assert plan.kernel_key("tae_bmm", 17) != plan.kernel_key("tae_bmm", 19)
    assert plan.kernel_key("tae_bmm", 17) != plan.kernel_key("tae_bmm", 33)
    dyn = build_qwen3_plan_template(kv_bucket_edges=())
    assert dyn.kernel_key("tae_bmm", 1) == dyn.kernel_key("tae_bmm", 4096)
    two = build_qwen3_plan_template(tae_mm_mode="two_term")
    assert len(two.tasks) == 711 and two.consts["tae_mm_mode"] == "two_term"
    noadd = build_qwen3_plan_template(fused_add_rmsnorm=False)
    assert len(noadd.tasks) == 767
    no_rms = build_qwen3_plan_template(fused_rmsnorm=False)
    assert len(no_rms.tasks) == 1276, len(no_rms.tasks)
    cache = PlanCache()
    cache.put(plan)
    assert cache.get(plan.key()) is plan
    assert cache.get(plan.key()) is plan and cache.hits == 2
    table = KvBucketTable((32, 64, 128))
    assert table.bucket(16) == 0 and table.bucket(32) == 0 and table.bucket(33) == 1
    print("task_counts", c)
    print("total_tasks", len(plan.tasks))
    print("plan_ir_selftest_ok")
