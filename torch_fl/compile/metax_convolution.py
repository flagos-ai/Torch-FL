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

"""Keep the bias in MetaX BF16 patch convolutions under Inductor."""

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


class PreservePatchBias(CustomGraphPass):
    """Avoid rounding the accumulator to BF16 before adding the bias."""

    def uuid(self):
        return get_hash_for_files((__file__,))

    def __call__(self, graph):
        for node in graph.find_nodes(
            op="call_function", target=torch.ops.aten.convolution.default
        ):
            if _is_patch_projection(node):
                node.target = _device_convolution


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


def configure_patch_bias(gm, patches):
    from torch._inductor import config

    if (
        not patches.get("emulate_precision_casts")
        or "post_grad_custom_post_pass" in patches
        or config.post_grad_custom_post_pass is not None
    ):
        return

    # Restrict the extra cache key to graphs that can contain a patch projection.
    for op in (
        torch.conv3d,
        torch.ops.aten.conv3d.default,
        torch.ops.aten.convolution.default,
    ):
        if gm.graph.find_nodes(op="call_function", target=op):
            patches["post_grad_custom_post_pass"] = PreservePatchBias()
            break
