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

"""Preserve device-side BF16 semantics for selected MetaX Inductor patterns."""

import torch
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files


def _device_convolution(*args, **kwargs):
    # Emit an external ATen call on the existing device. Keep the standard
    # convolution meta implementation and the PrivateUse1 overrideable route.
    from torch._inductor.lowering import fallback_handler

    return fallback_handler(
        torch.ops.aten.convolution.default, add_to_fallback_set=False
    )(*args, **kwargs)


_device_convolution._inductor_lowering_function = True


def _rotary_cat(inputs, dim):
    # The pointwise cat emits complementary masked loads of the same RMS
    # statistic. MetaX can read zero in the second half of a dynamic tile.
    # Use Inductor's ordinary device concat layout for these half-rotations.
    from torch._inductor import ir

    dim %= len(inputs[0].get_size())
    return ir.TensorBox(ir.ConcatKernel.create(inputs, dim))


_rotary_cat._inductor_lowering_function = True


class MetaXPrecisionPass(CustomGraphPass):
    """Preserve biased patch projection and rotary embedding semantics."""

    def uuid(self):
        return get_hash_for_files((__file__,))

    def __call__(self, graph):
        for node in graph.find_nodes(
            op="call_function", target=torch.ops.aten.convolution.default
        ):
            if _is_patch_projection(node):
                node.target = _device_convolution
        for node in graph.find_nodes(
            op="call_function", target=torch.ops.aten.cat.default
        ):
            if _is_rotary_cat(node):
                node.target = _rotary_cat


def _is_rotary_cat(node):
    # Match cat((-x[..., half:], x[..., :half]), dim=-1) without guarding
    # symbolic batch or sequence dimensions.
    if len(node.args) != 2 or len(node.args[0]) != 2:
        return False
    (neg, left), dim = node.args
    if neg.target != torch.ops.aten.neg.default:
        return False
    right = neg.args[0]
    if not all(
        part.target == torch.ops.aten.slice.Tensor and len(part.args) == 4
        for part in (left, right)
    ):
        return False
    source, axis, start, half = left.args
    other, other_axis, split, stop = right.args
    value = source.meta.get("val")
    if (
        source is not other
        or not isinstance(value, torch.Tensor)
        or value.device.type not in ("flagos", "privateuseone")
        or value.dtype != torch.bfloat16
        or value.ndim != 4
    ):
        return False
    width = value.size(-1)
    return (
        all(
            type(i) is int
            for i in (dim, axis, other_axis, start, half, split, stop, width)
        )
        and dim in (-1, 3)
        and axis == other_axis == 3
        and start == 0
        and half == split > 0
        and width == 2 * half
        and stop >= width
    )


def _is_patch_projection(node):
    if len(node.args) != 9:
        return False
    x, w, bias, stride, pad, dilation, transposed, out_pad, groups = node.args
    if (
        bias is None
        or transposed is not False
        or type(groups) is not int
        or groups != 1
    ):
        return False

    # One patch per example. Do not specialize a symbolic batch or introduce
    # new guards for symbolic spatial sizes.
    image = x.meta.get("val")
    weight = w.meta.get("val")
    if (
        not isinstance(image, torch.Tensor)
        or not isinstance(weight, torch.Tensor)
        or image.device.type not in ("flagos", "privateuseone")
        or image.ndim != 5
        or image.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
    ):
        return False
    sizes = (*image.shape[2:], *weight.shape[2:], *stride, *pad, *dilation, *out_pad)
    return (
        all(type(n) is int for n in sizes)
        and image.shape[2:] == weight.shape[2:] == tuple(stride)
        and tuple(pad) == tuple(out_pad) == (0, 0, 0)
        and tuple(dilation) == (1, 1, 1)
    )


def configure_metax_precision(gm, patches):
    from torch._inductor import config

    if (
        not patches.get("emulate_precision_casts")
        or "post_grad_custom_post_pass" in patches
        or config.post_grad_custom_post_pass is not None
    ):
        return

    # Only add a cache key to graphs that may contain a matching operation.
    for op in (
        torch.conv3d,
        torch.ops.aten.conv3d.default,
        torch.ops.aten.convolution.default,
        torch.cat,
        torch.ops.aten.cat.default,
    ):
        if gm.graph.find_nodes(op="call_function", target=op):
            patches["post_grad_custom_post_pass"] = MetaXPrecisionPass()
            break
