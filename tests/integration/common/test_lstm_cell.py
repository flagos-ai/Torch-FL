# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused LSTM cell outputs, saved gate activations, and optional gradients."""

import pytest
import torch

import torch_fl  # noqa: F401 -- registers the accelerator


def _reference(input_gates, hidden_gates, cx, *bias):
    gates = input_gates.float() + hidden_gates.float()
    for parameter in bias:
        gates = gates + parameter.float()
    i, f, g, o = gates.chunk(4, dim=1)
    i, f, g, o = i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
    cy = f * cx.float() + i * g
    hy = o * cy.tanh()
    return hy.to(cx.dtype), cy.to(cx.dtype), torch.cat((i, f, g, o), dim=1).to(cx.dtype)


@pytest.mark.anyplatform
@pytest.mark.parametrize("used", [(0,), (1,), (0, 1)], ids=["hy", "cy", "hy-and-cy"])
@pytest.mark.parametrize(
    "width,dtype,has_bias",
    [(5, torch.float32, True), (129, torch.float32, False), (7, torch.bfloat16, True)],
)
def test_lstm_cell_matches_activated_gate_reference(used, width, dtype, has_bias):
    rng = torch.Generator().manual_seed(891)
    inputs = [
        (torch.randn(4 * width, 2, generator=rng) / 3).t(),
        (torch.randn(4 * width, 2, generator=rng) / 3).t(),
        (torch.randn(width, 2, generator=rng) / 3).t(),
    ]
    if has_bias:
        inputs.extend(torch.randn(4 * width, generator=rng) / 3 for _ in range(2))
    cpu = [value.to(dtype).requires_grad_() for value in inputs]
    device = [value.detach().to("flagos").requires_grad_() for value in cpu]
    expected = _reference(*cpu)
    actual = torch.ops.aten._thnn_fused_lstm_cell(
        *(device if has_bias else [*device, None, None])
    )
    tolerance = (
        {"rtol": 0.04, "atol": 0.004}
        if dtype == torch.bfloat16
        else {
            "rtol": 2e-5,
            "atol": 2e-6,
        }
    )
    for result, reference in zip(actual, expected):
        assert result.device == device[0].device
        torch.testing.assert_close(result.cpu(), reference, **tolerance)
    assert not actual[2].requires_grad

    upstream = [torch.ones_like(expected[i]) for i in used]
    expected_grads = torch.autograd.grad([expected[i] for i in used], cpu, upstream)
    actual_grads = torch.autograd.grad(
        [actual[i] for i in used], device, [grad.to("flagos") for grad in upstream]
    )
    for result, reference in zip(actual_grads, expected_grads):
        assert result.device == device[0].device
        torch.testing.assert_close(result.cpu(), reference, **tolerance)


@pytest.mark.anyplatform
def test_lstm_cell_backward_undefined_results_and_shape_errors():
    gates = torch.zeros((2, 12)).to("flagos")
    cx = torch.zeros((2, 3)).to("flagos")
    hy, cy, workspace = torch.ops.aten._thnn_fused_lstm_cell(gates, gates, cx)
    backward = torch.ops.aten._thnn_fused_lstm_cell_backward_impl
    assert backward(None, None, cx, cy, workspace, True) == (None, None, None)
    grad_gates, grad_cx, grad_bias = backward(hy, None, cx, cy, workspace, False)
    assert grad_gates.shape == gates.shape
    assert grad_cx.shape == cx.shape
    assert grad_bias is None
    with pytest.raises(RuntimeError, match="four gates"):
        torch.ops.aten._thnn_fused_lstm_cell(gates[:, :-1], gates[:, :-1], cx)
