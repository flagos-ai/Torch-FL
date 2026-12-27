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

"""Lower a transformed Dynamo FX graph into the S600Plan IR (working draft).

This is the first graph-to-plan lowering pass:

* every FX value gets a ``BufferSlot`` (metadata views alias their source);
* the pattern-matched custom ops become fused VPU tasks (``rmsnorm``, ``rope``,
  ``silu_mul``), SDPA is lowered to the short-term 2xTAE-bmm + softmax + scale
  task sequence (or one ``sdpa`` task when a TAC/ACU fused kernel is enabled);
* each ``linear`` becomes rowstack TAE launch tasks (2 launches/linear in the
  default 394-launch schedule);
* remaining residual adds / KV cat / host casts / embedding / position ops get
  explicit plan tasks so the task accounting can be compared with the template.

The tasks reference real FX node slots and scalar arguments.  Kernel descriptor
construction and the C++ slot-based executor are the next step (the current
``RunRecorded`` prototype executes recorded raw pointers instead).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.fx

from .s600_plan import ArgSlot, BufferSlot, S600Plan, Task

__all__ = ["lower_graph_to_plan"]

_METADATA_METHODS = {
    "view",
    "reshape",
    "transpose",
    "unsqueeze",
    "expand",
    "contiguous",
    "slice",
    "select",
    "alias",
    "detach",
    "t",
    "permute",
    "squeeze",
}
_METADATA_FUNCS = {"getitem", "slice", "select", "alias", "detach", "view", "reshape"}


def _node_name(node: torch.fx.Node) -> str:
    t = node.target
    if node.op == "call_method":
        return str(t)
    return getattr(t, "__name__", str(t))


def _is_metadata(node: torch.fx.Node) -> bool:
    if node.op == "call_method" and node.target in _METADATA_METHODS:
        return True
    if node.op == "call_function" and _node_name(node) in _METADATA_FUNCS:
        return True
    return False


def _dtype_str(node: torch.fx.Node) -> str:
    v = node.meta.get("val") if hasattr(node, "meta") else None
    d = getattr(v, "dtype", None)
    if d is None:
        return "f16"
    return str(d).replace("torch.", "")


def _shape(node: torch.fx.Node) -> Tuple[Any, ...]:
    v = node.meta.get("val") if hasattr(node, "meta") else None
    shp = getattr(v, "shape", None)
    if shp is None:
        return ()
    try:
        return tuple(int(x) if isinstance(x, int) else str(x) for x in shp)
    except Exception:
        return ()


def lower_graph_to_plan(
    gm: torch.fx.GraphModule,
    example_inputs=None,
    *,
    phase: str = "decode",
    batch: int = 1,
    q_len: int = 1,
    dtype: str = "f16",
    rowstack_launches_per_linear: int = 2,
    fused_attention: bool = False,
    static_kv_write: bool = False,
    combine_rope_qk: bool = False,
) -> S600Plan:
    """Lower a post-pattern-pass FX graph to an ``S600Plan``.

    ``rowstack_launches_per_linear=2`` yields 2*197=394 TAE mm launches for the
    Qwen3-0.6B decode graph, matching the rowstack schedule.  ``fused_attention
    =False`` lowers each SDPA node to 2 TAE bmm + softmax + scale/cast tasks.
    ``combine_rope_qk`` is accepted for the template accounting; the current
    graph pass emits one ``s600.rope`` per q/k chain, so the default lowering
    produces 56 rope tasks (2/layer).
    """
    plan = S600Plan(phase=phase, batch=batch, q_len=q_len, dtype=dtype)
    plan.kv_bucket_edges = (17, 64, 128, 256, 512, 1024, 2048, 4096)

    val_slot: Dict[torch.fx.Node, int] = {}
    next_buffer = 0
    next_arg = 0

    def add_buffer(node: Optional[torch.fx.Node], kind: str = "activation") -> int:
        nonlocal next_buffer
        b = BufferSlot(
            id=next_buffer,
            kind=kind,
            shape=_shape(node) if node is not None else (),
            dtype=_dtype_str(node) if node is not None else dtype,
        )
        next_buffer += 1
        plan.add_buffer(b)
        return b.id

    def add_arg(name: str, idx: int, kind: str = "tensor") -> None:
        nonlocal next_arg
        plan.argslots.append(ArgSlot(name, kind, dtype, idx))
        next_arg += 1

    def slot_of(node: Any) -> Optional[int]:
        if isinstance(node, torch.fx.Node):
            return val_slot.get(node)
        return None

    def input_slots(node: torch.fx.Node) -> Tuple[int, ...]:
        out: List[int] = []
        for a in node.args:
            if isinstance(a, torch.fx.Node):
                s = val_slot.get(a)
                if s is not None:
                    out.append(s)
            elif isinstance(a, (list, tuple)):
                for x in a:
                    if isinstance(x, torch.fx.Node):
                        s = val_slot.get(x)
                        if s is not None:
                            out.append(s)
        return tuple(out)

    # ------------------------------------------------------------------
    # Placeholders: parameters/weights and runtime tensors.
    # ------------------------------------------------------------------
    ph_index = 0
    ex_list = list(example_inputs) if example_inputs is not None else []
    for node in gm.graph.nodes:
        if node.op != "placeholder":
            continue
        ex = ex_list[ph_index] if ph_index < len(ex_list) else None
        is_tensor = isinstance(ex, torch.Tensor) or ex is None
        if not is_tensor:
            # Symbolic dim / Python scalar placeholder: arg slot only.
            add_arg(
                node.name, ph_index, "int" if not isinstance(ex, float) else "float"
            )
            ph_index += 1
            continue
        is_param = (
            "modules_" in node.name
            or node.name.startswith("l_args_")
            and "parameters" in node.name
        )
        b = add_buffer(node, "weight" if is_param else "input")
        val_slot[node] = b
        add_arg(
            node.name,
            ph_index,
            "tensor",
        )
        ph_index += 1

    # ------------------------------------------------------------------
    # Walk the graph in topological order.
    # ------------------------------------------------------------------
    output_slots: List[int] = []
    for node in gm.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue
        if node.op == "get_attr":
            val_slot[node] = add_buffer(node, "weight")
            continue
        if node.op == "call_module":
            # Not expected in the Dynamo graph; keep an explicit task.
            out = add_buffer(node)
            plan.add_task(
                Task("call_module", str(node.target), input_slots(node), (out,))
            )
            val_slot[node] = out
            continue
        if node.op not in ("call_function", "call_method"):
            continue

        name = _node_name(node)
        if _is_metadata(node):
            # Propagate the alias slot through view/reshape/transpose/getitem...
            base = None
            for a in node.args:
                if isinstance(a, torch.fx.Node) and a in val_slot:
                    base = val_slot[a]
                    break
            if base is not None:
                val_slot[node] = base
                continue
            # Metadata over a list/tuple of placeholders: new slot.
            val_slot[node] = add_buffer(node, "activation")
            continue

        # --- fused custom ops -----------------------------------------
        if name in ("rmsnorm", "rope", "silu_mul") and node.op == "call_function":
            out = add_buffer(node)
            ins = input_slots(node)
            scalars: Tuple[Any, ...] = ()
            if name == "rmsnorm" and len(node.args) >= 3:
                scalars = (node.args[2],)
            plan.add_task(
                Task(
                    name,
                    f"s600.{name}",
                    ins,
                    (out,),
                    scalars=scalars,
                    note=f"lowered from {node.name}",
                )
            )
            val_slot[node] = out
            continue

        if name == "sdpa" and node.op == "call_function":
            out = add_buffer(node)
            ins = input_slots(node)
            if fused_attention:
                plan.add_task(
                    Task(
                        "sdpa",
                        "s600.sdpa",
                        ins,
                        (out,),
                        scalars=("kv_len",),
                        note=f"fused sdpa {node.name}",
                    )
                )
            else:
                # Short-term SDPA: 2 TAE bmm + 1 VPU softmax + optional scale/cast.
                qk_out = add_buffer(node, "activation")
                sm_out = add_buffer(node, "activation")
                plan.add_task(
                    Task(
                        "tae_bmm",
                        "tae_bmm",
                        ins,
                        (qk_out,),
                        scalars=("kv_len",),
                        note=f"qk {node.name}",
                    )
                )
                plan.add_task(
                    Task(
                        "softmax",
                        "s600.softmax",
                        (qk_out,),
                        (sm_out,),
                        scalars=("kv_len",),
                        note=f"softmax {node.name}",
                    )
                )
                plan.add_task(
                    Task(
                        "tae_bmm",
                        "tae_bmm",
                        (sm_out,),
                        (out,),
                        scalars=("kv_len",),
                        note=f"pv {node.name}",
                    )
                )
                plan.add_task(
                    Task(
                        "sdpa_extra",
                        "vpu_scale_or_cast",
                        (out,),
                        (out,),
                        scalars=("kv_len",),
                        note=f"scale/cast {node.name}",
                    )
                )
            val_slot[node] = out
            continue

        # --- linear / TAE rowstack launches ---------------------------
        if name == "linear":
            out = add_buffer(node)
            ins = input_slots(node)
            for launch in range(max(1, rowstack_launches_per_linear)):
                plan.add_task(
                    Task(
                        "tae_mm_term",
                        "tae_mm",
                        ins,
                        (out,),
                        scalars=("rowstack", launch),
                        note=f"linear {node.name} launch {launch}",
                    )
                )
            val_slot[node] = out
            continue

        # --- host/memcpy ops that remain after fusion -----------------
        if name in ("cat", "clone", "to", "copy_", "_to_copy"):
            out = add_buffer(node)
            kind = {
                "cat": "host_cat",
                "clone": "host_clone",
                "to": "host_cast",
                "_to_copy": "host_cast",
                "copy_": "host_copy",
            }[name]
            plan.add_task(
                Task(kind, kind, input_slots(node), (out,), note=f"{name} {node.name}")
            )
            val_slot[node] = out
            continue

        if name in (
            "embedding",
            "arange",
            "tensor",
            "ones",
            "zeros",
            "full",
            "tril",
            "where",
            "cos",
            "sin",
            "le",
            "float",
            "item",
        ):
            out = add_buffer(node)
            plan.add_task(
                Task(
                    "misc",
                    f"host_{name}",
                    input_slots(node),
                    (out,),
                    note=f"{name} {node.name}",
                )
            )
            val_slot[node] = out
            continue

        if name == "add":
            out = add_buffer(node)
            plan.add_task(
                Task(
                    "residual",
                    "vpu_add",
                    input_slots(node),
                    (out,),
                    note=f"add {node.name}",
                )
            )
            val_slot[node] = out
            continue

        if name in ("mul", "neg", "pow", "mean", "rsqrt", "silu", "mul_scalar"):
            out = add_buffer(node)
            plan.add_task(
                Task(
                    f"vpu_{name}",
                    f"vpu_{name}",
                    input_slots(node),
                    (out,),
                    note=f"{name} {node.name}",
                )
            )
            val_slot[node] = out
            continue

        if name in ("_log_api_usage_once",):
            continue

        # Unknown op: keep it as an explicit vpu task rather than dropping it.
        out = add_buffer(node)
        plan.add_task(
            Task(
                "vpu_unknown",
                name,
                input_slots(node),
                (out,),
                note=f"unknown {node.name}",
            )
        )
        val_slot[node] = out

    # Output node.
    out_node = next((n for n in gm.graph.nodes if n.op == "output"), None)
    if out_node is not None and out_node.args:

        def collect(x):
            if isinstance(x, torch.fx.Node):
                s = val_slot.get(x)
                if s is not None and s not in output_slots:
                    output_slots.append(s)
            elif isinstance(x, (tuple, list)):
                for y in x:
                    collect(y)

        collect(out_node.args[0])
    plan.outputs = tuple(output_slots)
    plan.consts.update(
        {
            "rowstack_launches_per_linear": rowstack_launches_per_linear,
            "fused_attention": fused_attention,
            "static_kv_write": static_kv_write,
            "combine_rope_qk": combine_rope_qk,
            "graph_nodes": len(list(gm.graph.nodes)),
            "buffer_slots": len(plan.buffers),
            "arg_slots": len(plan.argslots),
        }
    )
    return plan
