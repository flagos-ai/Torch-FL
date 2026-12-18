# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify the cuDNN graph boundary with real tensor shapes and a recording frontend."""

import importlib.util
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from native_host_test_utils import torch_fl_source


class GraphNotSupported(Exception):
    pass


def graph_tensor():
    node = Mock()
    for method in ("set_output", "set_data_type", "set_dim", "set_stride"):
        getattr(node, method).return_value = node
    return node


@pytest.fixture
def frontend(monkeypatch):
    path = torch_fl_source("accelerator/nvidia/_cudnn.py")
    if not path.is_file():
        pytest.skip("the NVIDIA cuDNN adapter is unavailable")
    spec = importlib.util.spec_from_file_location("_nvidia_cudnn_test", path)
    adapter = importlib.util.module_from_spec(spec)
    stream = Mock(return_value=71)
    streams = ModuleType("torch_fl.flagos._streams")
    streams.get_raw_stream = stream
    monkeypatch.setitem(sys.modules, streams.__name__, streams)
    spec.loader.exec_module(adapter)

    graph = Mock()
    nodes = [graph_tensor() for _ in range(4)]
    graph.tensor.side_effect = nodes[:3]
    graph.conv_fprop.return_value = nodes[3]
    graph.sdpa.return_value = (nodes[3], None)
    graph.get_workspace_size.return_value = 4
    provider = SimpleNamespace(
        cudnnGraphNotSupportedError=GraphNotSupported,
        numerical_note=SimpleNamespace(
            DOWN_CONVERT_INPUTS="conversion", NONDETERMINISTIC="nondeterministic"
        ),
        heur_mode=SimpleNamespace(A="primary", FALLBACK="fallback"),
        data_type=SimpleNamespace(BFLOAT16="bf16", FLOAT="fp32"),
        pygraph=Mock(return_value=graph),
        create_handle=Mock(return_value=17),
        destroy_handle=Mock(),
        set_stream=Mock(),
    )
    provider.pygraph.sdpa = object()
    monkeypatch.setitem(sys.modules, "cudnn", provider)
    return adapter, provider, graph, nodes, stream


def test_plan_uses_fallback_heuristic_with_determinism(frontend):
    adapter, provider, graph, _, _ = frontend
    graph.check_support.side_effect = [GraphNotSupported(), None]
    assert adapter._compile_graph(provider, graph, True)
    assert graph.create_execution_plans.call_args_list == [
        call(["primary"]),
        call(["fallback"]),
    ]
    assert graph.deselect_numeric_notes.call_args_list == [
        call(["conversion", "nondeterministic"]),
        call(["conversion", "nondeterministic"]),
    ]
    graph.build_plans.assert_called_once()


def test_rejected_graphs_do_not_attempt_execution(frontend):
    adapter, provider, graph, _, _ = frontend
    graph.validate.side_effect = GraphNotSupported
    assert not adapter._compile_graph(provider, graph, False)
    graph.create_execution_plans.assert_not_called()
    graph.validate.side_effect = None
    graph.check_support.side_effect = GraphNotSupported
    assert not adapter._compile_graph(provider, graph, False)
    graph.build_plans.assert_not_called()


@pytest.mark.parametrize("causal", [False, True])
def test_attention_caches_plan_and_rebinds_stream_and_buffers(frontend, causal):
    adapter, provider, graph, nodes, stream = frontend
    q = torch.ones((1, 2, 3, 16), dtype=torch.bfloat16)
    k = torch.ones((1, 1, 5, 16), dtype=torch.bfloat16)
    v = torch.ones((1, 1, 5, 24), dtype=torch.bfloat16)

    output = adapter.attention(q, k, v, causal, None, True)
    q2 = q.clone()
    stream.return_value = 93
    second = adapter.attention(q2, k, v, causal, None, True)

    assert output.shape == second.shape == (1, 2, 3, 24)
    assert output.stride() == (144, 24, 48, 1)
    provider.pygraph.assert_called_once()
    assert provider.set_stream.call_args_list == [call(17, 71), call(17, 93)]
    graph.sdpa.assert_called_once_with(
        q=nodes[0],
        k=nodes[1],
        v=nodes[2],
        attn_scale=0.25,
        generate_stats=False,
        diagonal_band_right_bound=0 if causal else None,
    )
    nodes[3].set_dim.assert_called_once_with((1, 2, 3, 24))
    assert graph.execute.call_args.args[0] == {
        nodes[0]: q2.data_ptr(),
        nodes[1]: k.data_ptr(),
        nodes[2]: v.data_ptr(),
        nodes[3]: second.data_ptr(),
    }
    assert graph.execute.call_args.kwargs == {"handle": 17}
    assert graph.execute.call_count == 2


def test_attention_declines_unsupported_inputs_and_plans(frontend):
    adapter, provider, graph, _, _ = frontend
    q = torch.ones((1, 2, 3, 16), dtype=torch.bfloat16)
    k = torch.ones((1, 1, 5, 16), dtype=torch.bfloat16)
    assert adapter.attention(q[:, :, :1], k, k, False, None, True) is None
    assert adapter.attention(q, k, k, False, None, False) is None
    assert adapter.attention(q.float(), k, k, False, None, True) is None
    assert adapter.attention(q, k, k, False, float("nan"), True) is None
    provider.pygraph.assert_not_called()
    graph.sdpa.side_effect = TypeError("frontend rejects this graph")
    assert adapter.attention(q, k, k, False, None, True) is None
    graph.execute.assert_not_called()


@pytest.mark.parametrize(
    "rank, memory_format", [(4, torch.channels_last), (5, torch.channels_last_3d)]
)
def test_convolution_preserves_output_shape_layout_and_bias(
    frontend, monkeypatch, rank, memory_format
):
    adapter, provider, graph, nodes, _ = frontend
    image = torch.ones((1, 4, *((6,) * (rank - 2))), dtype=torch.bfloat16)
    image = image.contiguous(memory_format=memory_format)
    weight = torch.ones((6, 2, *((3,) * (rank - 2))), dtype=torch.bfloat16)
    bias = torch.arange(6, dtype=torch.bfloat16)
    monkeypatch.setattr(torch.backends.cudnn, "enabled", True)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    stub_allocate = torch.empty

    def zero_initialized(*args, **kwargs):
        return stub_allocate(*args, **kwargs).zero_()

    monkeypatch.setattr(adapter.torch, "empty", zero_initialized)
    stride = (2,) * (rank - 2)
    padding = dilation = (1,) * (rank - 2)
    output = adapter.convolution(
        image, weight, bias, stride, padding, dilation, False, (0,) * (rank - 2), 2
    )

    assert output.shape == (1, 6, *((3,) * (rank - 2)))
    assert output.is_contiguous(memory_format=memory_format)
    torch.testing.assert_close(
        output, bias.reshape(1, -1, *((1,) * (rank - 2))).expand_as(output)
    )
    provider.create_handle.assert_called_once()
    graph.conv_fprop.assert_called_once_with(
        nodes[0], nodes[1], padding=padding, stride=stride, dilation=dilation
    )
    assert graph.execute.call_args.args[0][nodes[3]] == output.data_ptr()
    assert graph.execute.call_args.kwargs == {"handle": 17}


def test_convolution_declines_invalid_groups_and_training(frontend, monkeypatch):
    adapter, provider, graph, _, _ = frontend
    image = torch.ones((1, 4, 5, 5), dtype=torch.bfloat16)
    weight = torch.ones((6, 2, 3, 3), dtype=torch.bfloat16)
    monkeypatch.setattr(torch.backends.cudnn, "enabled", True)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)

    def convolve(value, groups):
        return adapter.convolution(
            value, weight, None, (1, 1), (0, 0), (1, 1), False, (0, 0), groups
        )

    assert convolve(image, 1) is None
    assert convolve(image[:, :, :1, :1], 2) is None
    assert convolve(image.clone().requires_grad_(), 2) is None
    provider.pygraph.assert_not_called()
    graph.check_support.side_effect = GraphNotSupported
    assert convolve(image, 2) is None
    graph.execute.assert_not_called()
