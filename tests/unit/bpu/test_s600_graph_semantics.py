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

"""CPU-only FX graph semantics tests for the S600 graph backend.

The tests use real ``torch.fx`` graphs and, for the item-folding case, a real
Dynamo capture.  The prefill executor is mocked so cache ownership and
A1/B1/A2 behavior can be checked without an S600 board.

On a CPU developer environment the ``torch_fl`` compiled extension is not
available, so this module loads ``s600_compile`` directly without importing the
package bootstrap.  On a BPU build the normal package import is used.  Run with::

    python -m pytest -q --noconftest tests/unit/bpu/test_s600_graph_semantics.py
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.fx
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
_PACKAGE = "torch_fl.accelerator.bpu" if "torch_fl" in sys.modules else "_s600_fx_test"


def _load_s600_modules():
    """Load ``s600_compile`` and ``s600_sdpa`` with or without a built torch_fl."""
    # With --noconftest on CPU, isolate relative imports instead of installing
    # stubs under torch_fl that can contaminate other tests in this process.
    if _PACKAGE == "_s600_fx_test" and _PACKAGE not in sys.modules:
        module = types.ModuleType(_PACKAGE)
        module.__path__ = [str(ROOT / "torch_fl" / "accelerator" / "bpu")]
        sys.modules[_PACKAGE] = module
    return (
        importlib.import_module(f"{_PACKAGE}.s600_compile"),
        importlib.import_module(f"{_PACKAGE}.s600_sdpa"),
    )


def _is_s600_op(node, op_name: str) -> bool:
    if node.op != "call_function":
        return False
    target = node.target
    actual = getattr(torch.ops.s600, op_name, None)
    if actual is not None and target is actual:
        return True
    text = str(target)
    return text.endswith(f"s600.{op_name}") or text.endswith(f"s600::{op_name}")


# ---------------------------------------------------------------------------
# SDPA argument binding
# ---------------------------------------------------------------------------


def _trace_sdpa(fn, *shapes):
    module = torch.fx.symbolic_trace(fn)
    inputs = [torch.randn(*shape) for shape in shapes]
    return module, inputs


def _run_sdpa_case(compile_mod, fn, *shapes, seed=0):
    module, inputs = _trace_sdpa(fn, *shapes)
    torch.manual_seed(seed)
    with torch.no_grad():
        expected = module(*inputs)
    compile_mod._register_ops()
    stats = compile_mod.analyze_and_rewrite(module, inputs, fusion=True)
    assert stats["matches"]["sdpa"] == 1
    nodes = [n for n in module.graph.nodes if _is_s600_op(n, "sdpa")]
    assert len(nodes) == 1
    torch.manual_seed(seed)
    with torch.no_grad():
        actual = module(*inputs)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    return nodes[0].args


def test_sdpa_positional_arguments_keep_mask_dropout_and_causal():
    compile_mod, _ = _load_s600_modules()

    def with_mask(q, k, v, mask):
        return F.scaled_dot_product_attention(q, k, v, mask)

    args = _run_sdpa_case(
        compile_mod, with_mask, (2, 2, 4, 8), (2, 2, 4, 8), (2, 2, 4, 8), (4, 4)
    )
    assert args[3] is not None  # attn_mask node
    assert args[4] == 0.0
    assert args[5] is False

    def causal_positional(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, None, 0.0, True)

    args = _run_sdpa_case(
        compile_mod, causal_positional, (2, 2, 4, 8), (2, 2, 4, 8), (2, 2, 4, 8)
    )
    assert args[3] is None
    assert args[4] == 0.0
    assert args[5] is True

    def dropout_positional(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, None, 0.25, False)

    module, inputs = _trace_sdpa(
        dropout_positional, (2, 2, 4, 8), (2, 2, 4, 8), (2, 2, 4, 8)
    )
    compile_mod._register_ops()
    stats = compile_mod.analyze_and_rewrite(module, inputs, fusion=True)
    assert stats["matches"]["sdpa"] == 1
    node = next(n for n in module.graph.nodes if _is_s600_op(n, "sdpa"))
    assert node.args[4] == 0.25
    assert node.args[5] is False


def test_sdpa_keyword_arguments_keep_mask_causal_scale_and_gqa():
    compile_mod, _ = _load_s600_modules()

    def keywords(q, k, v, mask):
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=0.0,
            is_causal=False,
            scale=0.5,
            enable_gqa=True,
        )

    args = _run_sdpa_case(
        compile_mod, keywords, (2, 4, 4, 8), (2, 2, 4, 8), (2, 2, 4, 8), (4, 4)
    )
    assert args[3] is not None
    assert args[4] == 0.0
    assert args[5] is False
    assert args[6] == 0.5
    assert args[7] is True


def test_sdpa_keyword_causal_and_dropout_are_preserved():
    compile_mod, _ = _load_s600_modules()

    def causal_keyword(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    args = _run_sdpa_case(
        compile_mod, causal_keyword, (2, 2, 4, 8), (2, 2, 4, 8), (2, 2, 4, 8)
    )
    assert args[5] is True

    def dropout_keyword(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0.25)

    module, inputs = _trace_sdpa(
        dropout_keyword, (2, 2, 4, 8), (2, 2, 4, 8), (2, 2, 4, 8)
    )
    compile_mod._register_ops()
    stats = compile_mod.analyze_and_rewrite(module, inputs, fusion=True)
    assert stats["matches"]["sdpa"] == 1
    node = next(n for n in module.graph.nodes if _is_s600_op(n, "sdpa"))
    assert node.args[4] == 0.25


def test_sdpa_math_respects_gqa_and_value_width():
    _, sdpa = _load_s600_modules()
    q = torch.randn(1, 4, 4, 8)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 5)
    with pytest.raises(RuntimeError):
        sdpa.s600_sdpa_math(q, k, v, enable_gqa=False)
    expected = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
    torch.testing.assert_close(sdpa.s600_sdpa_math(q, k, v, enable_gqa=True), expected)


def test_sdpa_declines_dynamic_arguments_and_unknown_keywords():
    compile_mod, _ = _load_s600_modules()
    compile_mod._register_ops()

    graph = torch.fx.Graph()
    q = graph.placeholder("q")
    k = graph.placeholder("k")
    v = graph.placeholder("v")
    dynamic_causal = graph.placeholder("dynamic_causal")
    node = graph.call_function(
        F.scaled_dot_product_attention, args=(q, k, v, None, 0.0, dynamic_causal)
    )
    graph.output(node)
    module = torch.fx.GraphModule({}, graph)
    assert compile_mod._pass_sdpa(module) == 0
    assert node.target is F.scaled_dot_product_attention

    graph = torch.fx.Graph()
    q = graph.placeholder("q")
    k = graph.placeholder("k")
    v = graph.placeholder("v")
    node = graph.call_function(
        F.scaled_dot_product_attention, args=(q, k, v), kwargs={"unknown_flag": True}
    )
    graph.output(node)
    module = torch.fx.GraphModule({}, graph)
    assert compile_mod._pass_sdpa(module) == 0
    assert node.target is F.scaled_dot_product_attention


# ---------------------------------------------------------------------------
# RMSNorm guard
# ---------------------------------------------------------------------------


def _rmsnorm_graph(shape, weight_len, dim, keepdim):
    class Module(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.randn(weight_len, dtype=torch.float16)
            )

        def forward(self, x):
            xf = x.to(torch.float32)
            var = xf.pow(2).mean(dim, keepdim=keepdim)
            y = (xf * torch.rsqrt(var + 1e-6)).to(torch.float16)
            return self.weight * y

    model = Module().eval()
    x = torch.randn(*shape, dtype=torch.float16)
    with torch.no_grad():
        expected = model(x)
    traced = torch.fx.symbolic_trace(model)
    return model, traced, x, expected


@pytest.mark.parametrize(
    "name,shape,weight_len,dim,keepdim,should_fuse",
    [
        ("last_axis_keepdim", (2, 8), 8, -1, True, True),
        ("batch_axis_keepdim", (2, 8), 8, 0, True, False),
        ("last_axis_no_keepdim", (2, 2), 2, -1, False, False),
    ],
)
def test_rmsnorm_requires_last_axis_and_keepdim(
    name, shape, weight_len, dim, keepdim, should_fuse
):
    compile_mod, _ = _load_s600_modules()
    compile_mod._register_ops()
    model, traced, x, expected = _rmsnorm_graph(shape, weight_len, dim, keepdim)
    count = compile_mod._pass_rmsnorm(traced)
    assert count == (1 if should_fuse else 0), name
    traced.recompile()
    with torch.no_grad():
        actual = traced(x)
    if should_fuse:
        assert any(_is_s600_op(n, "rmsnorm") for n in traced.graph.nodes)
    else:
        assert not any(_is_s600_op(n, "rmsnorm") for n in traced.graph.nodes)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


# ---------------------------------------------------------------------------
# Constant .item() folding
# ---------------------------------------------------------------------------


def _capture_dynamo(fn, *inputs):
    captured = {}

    def backend(gm, example_inputs):
        captured["gm"] = gm
        captured["example_inputs"] = example_inputs
        return gm.forward

    compiled = torch.compile(fn, backend=backend, fullgraph=True)
    with torch.no_grad(), torch._dynamo.config.patch(capture_scalar_outputs=True):
        compiled(*inputs)
    return captured["gm"], list(captured["example_inputs"])


def _call_captured_graph(gm, args):
    out = gm(*args)
    if isinstance(out, tuple) and len(out) == 1:
        return out[0]
    return out


def test_dynamic_item_placeholder_is_not_folded():
    compile_mod, _ = _load_s600_modules()

    def fn(a, scalar):
        return a * scalar.item()

    a = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    s2 = torch.tensor(2.0)
    s4 = torch.tensor(4.0)
    gm, example_inputs = _capture_dynamo(fn, a, s2)
    stats = compile_mod.analyze_and_rewrite(gm, example_inputs)
    assert stats["items_folded"] == 0
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    args2 = list(example_inputs)
    args4 = [s4 if value is s2 else value for value in args2]
    assert len(placeholders) == len(args2)
    torch.testing.assert_close(_call_captured_graph(gm, args2), a * 2.0)
    torch.testing.assert_close(_call_captured_graph(gm, args4), a * 4.0)


def test_static_parameter_address_does_not_freeze_its_value():
    compile_mod, _ = _load_s600_modules()

    class Scale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(2.0))

        def forward(self, a):
            return a * self.scale.item()

    a = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    model = Scale().eval()
    gm, example_inputs = _capture_dynamo(model, a)
    compile_mod.analyze_and_rewrite(gm, example_inputs)
    torch.testing.assert_close(_call_captured_graph(gm, example_inputs), a * 2.0)
    with torch.no_grad():
        model.scale.fill_(4.0)
    torch.testing.assert_close(_call_captured_graph(gm, example_inputs), a * 4.0)


# ---------------------------------------------------------------------------
# Prefill dispatch and cache ownership
# ---------------------------------------------------------------------------


class _FakePrefillExecutor:
    instances = []

    def __init__(self, model, max_seq=512, chunk=16):
        self.model = model
        self.max_seq = max_seq
        self.chunk = chunk
        self.n_layers = len(model.model.layers)
        self.kv_k = torch.zeros(
            self.n_layers,
            model.config.num_attention_heads,
            max_seq,
            model.config.head_dim,
        )
        self.kv_v = torch.zeros_like(self.kv_k)
        self.position = 0
        self.calls = []
        self.last_logits16 = torch.empty((self.chunk, self.model.config.vocab_size))
        _FakePrefillExecutor.instances.append(self)

    def prefill(self, ids, reset=True, full_logits=False):
        if reset:
            self.position = 0
        length = ids.shape[1]
        first = float(ids.float().mean())
        for layer in range(self.n_layers):
            self.kv_k[layer, :, self.position : self.position + length, :] = (
                first + layer
            )
            self.kv_v[layer, :, self.position : self.position + length, :] = (
                first - layer
            )
        self.position += length
        hidden = self.model.model.embed_tokens(ids)
        self.last_logits16.copy_(F.linear(hidden, self.model.lm_head.weight)[0])
        self.calls.append((ids.clone(), reset, full_logits))
        return int(ids[0, -1].item())


@pytest.fixture
def fake_prefill(monkeypatch):
    _FakePrefillExecutor.instances = []
    stub = types.ModuleType(f"{_PACKAGE}.s600_prefill")
    stub.Qwen3PrefillExecutor = _FakePrefillExecutor
    monkeypatch.setitem(sys.modules, f"{_PACKAGE}.s600_prefill", stub)
    package = sys.modules.get(_PACKAGE)
    if package is not None:
        monkeypatch.setattr(package, "s600_prefill", stub, raising=False)
    return _FakePrefillExecutor


def _prefill_graph(*, with_cache=False, extra_tensor=False, postprocess=False):
    hidden, vocab, head_dim, n_heads, n_kv, inter = 8, 16, 4, 2, 1, 16
    specs = [
        ("l_input_ids_", torch.zeros((1, 16), dtype=torch.long)),
        (
            "l_args_0_modules_model_modules_embed_tokens_parameters_weight_",
            torch.arange(1, vocab + 1).float()[:, None].repeat(1, hidden),
        ),
        (
            "l_args_0_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_",
            torch.randn(n_heads * head_dim, hidden),
        ),
        (
            "l_args_0_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_",
            torch.randn(n_kv * head_dim, hidden),
        ),
        (
            "l_args_0_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_norm_parameters_weight_",
            torch.randn(head_dim),
        ),
        (
            "l_args_0_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_",
            torch.randn(inter, hidden),
        ),
    ]
    if with_cache:
        specs.append(
            ("l_args_0_past_key_values_0_keys_", torch.zeros((1, n_kv, 4, head_dim)))
        )
        specs.append(
            ("l_args_0_past_key_values_0_values_", torch.zeros((1, n_kv, 4, head_dim)))
        )
    if extra_tensor:
        specs.append(("l_attention_mask_", torch.ones((1, 16))))

    graph = torch.fx.Graph()
    nodes = [graph.placeholder(name) for name, _ in specs]
    ids, weight = nodes[:2]
    first = graph.call_method("mean", (graph.call_method("float", (ids,)),))
    values = graph.call_method("expand", (first, 1, n_kv, 16, head_dim))
    keys = graph.call_method("clone", (values,))
    embed = graph.call_function(F.embedding, (ids, weight))
    logits = graph.call_function(F.linear, (embed, weight))
    if postprocess:
        logits = graph.call_function(torch.add, (logits, 1))
    graph.output((values, keys, logits))
    gm = torch.fx.GraphModule({}, graph)
    example_inputs = [value for _, value in specs]
    ids_idx = 0
    return gm, example_inputs, ids_idx


@pytest.fixture
def approved_prefill(fake_prefill, monkeypatch):
    # Admit the small reference program, not arbitrary programs. Exercise the
    # real signature comparison, including the output nodes and their order.
    compile_mod, _ = _load_s600_modules()
    gm, inputs, _ = _prefill_graph()
    monkeypatch.setattr(
        compile_mod,
        "_QWEN3_PREFILL_SIGNATURE",
        compile_mod._prefill_signature(gm, inputs),
    )
    monkeypatch.setenv("FLAGOS_S600_PREFILL_EXEC", "1")
    monkeypatch.setenv("FLAGOS_S600_LOWER", "0")
    return compile_mod


@pytest.mark.parametrize("setting", [None, "0", "", "false", "invalid"])
def test_prefill_requires_explicit_opt_in(
    approved_prefill, fake_prefill, monkeypatch, setting
):
    if setting is None:
        monkeypatch.delenv("FLAGOS_S600_PREFILL_EXEC")
    else:
        monkeypatch.setenv("FLAGOS_S600_PREFILL_EXEC", setting)
    gm, inputs, _ = _prefill_graph()
    expected = gm.forward(*inputs)
    entry = approved_prefill.s600_backend(gm, inputs)
    torch.testing.assert_close(entry(*inputs), expected)
    assert not fake_prefill.instances


@pytest.mark.parametrize("change", ["logits_plus_one", "reordered", "nested"])
def test_prefill_preserves_graph_outputs(approved_prefill, fake_prefill, change):
    gm, inputs, _ = _prefill_graph(postprocess=change == "logits_plus_one")
    output = next(n for n in gm.graph.nodes if n.op == "output")
    v, k, logits = output.args[0]
    if change == "reordered":
        output.args = ((k, v, logits),)
    elif change == "nested":
        output.args = (((v, k), logits),)
    gm.recompile()
    expected = gm.forward(*inputs)
    entry = approved_prefill.s600_backend(gm, inputs)
    actual = entry(*inputs)
    assert isinstance(actual, tuple) and len(actual) == len(expected)
    torch.testing.assert_close(actual, expected)
    assert not fake_prefill.instances


def test_prefill_rechecks_captured_weights(approved_prefill, fake_prefill):
    gm, inputs, _ = _prefill_graph()
    original = inputs[1]
    entry = approved_prefill.s600_backend(gm, inputs)
    initial = entry(*inputs)
    torch.testing.assert_close(initial, gm.forward(*inputs))
    (executor,) = fake_prefill.instances
    assert len(executor.calls) == 1

    # Even the list passed to the backend can be reused with new tensors.
    inputs[1] = torch.full_like(original, 2)
    replaced = entry(*inputs)
    torch.testing.assert_close(replaced, gm.forward(*inputs))
    assert not torch.equal(initial[-1], replaced[-1])
    inputs[1] = original
    original.zero_()
    torch.testing.assert_close(entry(*inputs), gm.forward(*inputs))
    assert len(executor.calls) == 1


def test_prefill_declines_unversioned_weights(approved_prefill, fake_prefill):
    gm, inputs, _ = _prefill_graph()
    with torch.inference_mode():
        inputs[1] = inputs[1].clone()
    entry = approved_prefill.s600_backend(gm, inputs)
    torch.testing.assert_close(entry(*inputs), gm.forward(*inputs))
    assert not fake_prefill.instances


def test_prefill_declines_cached_and_unsupported_graphs(fake_prefill):
    compile_mod, _ = _load_s600_modules()
    cached_gm, cached_inputs, _ = _prefill_graph(with_cache=True)
    assert compile_mod._build_prefill_proxy(cached_gm, cached_inputs) is None
    assert compile_mod._make_prefill_entry(cached_gm, cached_inputs) is None
    assert fake_prefill.instances == []

    extra_gm, extra_inputs, _ = _prefill_graph(extra_tensor=True)
    assert compile_mod._build_prefill_proxy(extra_gm, extra_inputs) is None
    assert compile_mod._make_prefill_entry(extra_gm, extra_inputs) is None
    assert fake_prefill.instances == []


def test_prefill_entries_own_their_cache_and_reset_per_call(
    fake_prefill, approved_prefill
):
    compile_mod = approved_prefill
    gm_a, inputs_a, ids_idx = _prefill_graph()
    gm_b, inputs_b, _ = _prefill_graph()
    entry_a = compile_mod._make_prefill_entry(gm_a, inputs_a)
    entry_b = compile_mod._make_prefill_entry(gm_b, inputs_b)
    assert entry_a is not None and entry_b is not None
    assert len(fake_prefill.instances) == 2
    assert not hasattr(compile_mod, "_PREFILL_EXEC")
    assert not hasattr(compile_mod, "_PREFILL_EXEC_KEY")

    ids_a = torch.ones((1, 16), dtype=torch.long)
    ids_b = torch.full((1, 16), 2, dtype=torch.long)

    def call(entry, inputs, ids):
        args = list(inputs)
        args[ids_idx] = ids
        return entry(*args)

    out_a1 = call(entry_a, inputs_a, ids_a)
    out_b1 = call(entry_b, inputs_b, ids_b)
    out_a_again = call(entry_a, inputs_a, ids_a)
    assert len(out_a1) == 2 * fake_prefill.instances[0].n_layers + 1
    for left, right in zip(out_a1, out_a_again):
        assert torch.equal(left, right)
    assert not torch.equal(out_a1[-1], out_b1[-1])
    assert [call[1] for call in fake_prefill.instances[0].calls] == [True, True]
    assert len(fake_prefill.instances[0].calls) == 2
    assert len(fake_prefill.instances[1].calls) == 1
    assert fake_prefill.instances[0].position == 16


def test_cached_graph_runs_original_fx_and_uses_supplied_kv(fake_prefill, monkeypatch):
    compile_mod, _ = _load_s600_modules()
    monkeypatch.setenv("FLAGOS_S600_PREFILL_EXEC", "1")
    monkeypatch.setenv("FLAGOS_S600_LOWER", "0")
    monkeypatch.setenv("FLAGOS_S600_FUSION", "0")

    graph = torch.fx.Graph()
    input_ids = graph.placeholder("l_input_ids_")
    past_keys = graph.placeholder("l_args_0_past_key_values_0_keys_")
    added = graph.call_function(torch.add, args=(past_keys, input_ids))
    graph.output(added)
    gm = torch.fx.GraphModule({}, graph)
    example_inputs = [
        torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
        torch.full((1, 4), 10.0),
    ]
    entry = compile_mod.s600_backend(gm, example_inputs)
    assert fake_prefill.instances == []
    assert entry is not None
    cache_a = torch.full((1, 4), 10.0)
    cache_b = torch.full((1, 4), 100.0)
    ids = example_inputs[0]
    out_a = entry(ids, cache_a)
    out_b = entry(ids, cache_b)
    torch.testing.assert_close(out_a, cache_a + ids)
    torch.testing.assert_close(out_b, cache_b + ids)


def test_interleaved_prompts_preserve_logits_and_supplied_cache(
    approved_prefill,
):
    compile_mod = approved_prefill
    gm, example, _ = _prefill_graph()
    prefill = compile_mod._make_prefill_entry(gm, example)

    def continuation(input_ids, past_values, past_keys):
        keys = past_keys + input_ids
        values = past_values + 2 * input_ids
        return values, keys, (keys + values).sum(-1)

    ids = torch.full((1, 16), 3, dtype=torch.long)
    a = torch.ones_like(ids)
    b = torch.full_like(ids, 9)
    isolated = prefill(a, *example[1:])
    expected = continuation(ids[..., None], *isolated[:2])
    decode = compile_mod.s600_backend(
        torch.fx.symbolic_trace(continuation), [ids[..., None], *isolated[:2]]
    )
    a1 = prefill(a, *example[1:])
    before = tuple(t.clone() for t in a1)
    b1 = prefill(b, *example[1:])
    assert not torch.equal(a1[-1], b1[-1])
    torch.testing.assert_close(a1, before)
    torch.testing.assert_close(decode(ids[..., None], *a1[:2]), expected)
