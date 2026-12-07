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

"""ProcessGroupFlagOS's coalesced collectives, with and without an inner alias.

DTensor's functional path (``full_tensor``/``redistribute``) dispatches to
``allgather_into_tensor_coalesced``/``reduce_scatter_tensor_coalesced``. The
``flagcx`` inner backend exposes only the single-tensor ``_allgather_base`` and
``_reduce_scatter_base``, so the forwarding used to raise ``AttributeError``.
These cases pin both halves of the fix without needing a process group:

* an inner backend that has the coalesced entry point keeps being used;
* one that does not is served by the per-tensor base calls, which the fix
  synthesises (the same fallback ``_HostStagedGloo`` uses).

The group is a plain object: the methods only read ``_inner``, the view
callables and ``_needs_ascend_composite``.
"""

import types

import pytest
import torch_fl  # noqa: F401  -- must precede torch: relinks the vendor libtorch
import torch

from torch_fl.comm.process_group import ProcessGroupFlagOS


class _BaseOnlyInner:
    """The flagcx shape: only the single-tensor base collectives exist."""

    def __init__(self) -> None:
        self.calls = []

    def _allgather_base(self, output, input_, opts):
        self.calls.append(("allgather", tuple(output.shape)))
        output.copy_(input_)
        return "allgather-work"

    def _reduce_scatter_base(self, output, input_, opts):
        self.calls.append(("reduce_scatter", tuple(output.shape)))
        output.copy_(input_)
        return "reduce-scatter-work"


class _CoalescedInner(_BaseOnlyInner):
    """A backend that also implements the coalesced virtuals itself."""

    def __init__(self) -> None:
        super().__init__()
        self.coalesced_calls = []

    def allgather_into_tensor_coalesced(self, output_tensors, input_tensors, opts):
        self.coalesced_calls.append("allgather")
        return "coalesced-allgather-work"

    def reduce_scatter_tensor_coalesced(self, output_tensors, input_tensors, opts):
        self.coalesced_calls.append("reduce_scatter")
        return "coalesced-reduce-scatter-work"


@pytest.fixture(autouse=True)
def _no_device_scoping(monkeypatch):
    """The device guard is a no-op for this vendor, so no device is needed."""
    monkeypatch.setenv("GEMS_VENDOR", "nvidia")


def _group(inner, **extra):
    return types.SimpleNamespace(
        _inner=inner,
        _transport_view=None,
        _reduction_view=None,
        _needs_ascend_composite=lambda tensor, operation: False,
        **extra,
    )


def test_allgather_into_tensor_coalesced_synthesises_the_base_calls():
    inner = _BaseOnlyInner()
    group = _group(inner)
    outputs = [torch.zeros(4), torch.zeros(4)]
    inputs = [torch.arange(4.0), torch.arange(4.0) + 1.0]

    work = ProcessGroupFlagOS.allgather_into_tensor_coalesced(group, outputs, inputs)

    assert work == "allgather-work"
    assert [call[0] for call in inner.calls] == ["allgather", "allgather"]
    assert [call[1] for call in inner.calls] == [(4,), (4,)]
    assert torch.equal(outputs[0], inputs[0])
    assert torch.equal(outputs[1], inputs[1])


def test_reduce_scatter_tensor_coalesced_synthesises_the_base_calls():
    inner = _BaseOnlyInner()
    group = _group(inner)
    outputs = [torch.zeros(4), torch.zeros(4)]
    inputs = [torch.arange(4.0), torch.arange(4.0) + 1.0]

    work = ProcessGroupFlagOS.reduce_scatter_tensor_coalesced(group, outputs, inputs)

    assert work == "reduce-scatter-work"
    assert [call[0] for call in inner.calls] == ["reduce_scatter", "reduce_scatter"]
    assert torch.equal(outputs[0], inputs[0])
    assert torch.equal(outputs[1], inputs[1])


def test_allgather_into_tensor_coalesced_uses_the_inner_coalesced_method():
    inner = _CoalescedInner()
    group = _group(inner)
    outputs = [torch.zeros(4), torch.zeros(4)]
    inputs = [torch.arange(4.0), torch.arange(4.0) + 1.0]

    work = ProcessGroupFlagOS.allgather_into_tensor_coalesced(group, outputs, inputs)

    assert work == "coalesced-allgather-work"
    assert inner.coalesced_calls == ["allgather"]
    assert inner.calls == []


def test_reduce_scatter_tensor_coalesced_uses_the_inner_coalesced_method():
    inner = _CoalescedInner()
    group = _group(inner)
    outputs = [torch.zeros(4), torch.zeros(4)]
    inputs = [torch.arange(4.0), torch.arange(4.0) + 1.0]

    work = ProcessGroupFlagOS.reduce_scatter_tensor_coalesced(group, outputs, inputs)

    assert work == "coalesced-reduce-scatter-work"
    assert inner.coalesced_calls == ["reduce_scatter"]
    assert inner.calls == []
