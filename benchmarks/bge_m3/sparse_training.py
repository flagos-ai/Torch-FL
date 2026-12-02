# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Enable the BGE-M3 benchmark's first-order FP32 NVIDIA sparse head."""

from functools import lru_cache
from types import MethodType

import torch


@lru_cache(maxsize=1)
def _register_autograd():
    def setup_context(ctx, inputs, output):
        _, indices, _ = inputs
        _, winners = output
        ctx.save_for_backward(indices, winners)
        ctx.mark_non_differentiable(winners)
        ctx.set_materialize_grads(False)

    def backward(ctx, gradient, _):
        if gradient is None:
            return None, None, None
        indices, winners = ctx.saved_tensors
        output = torch.ops.bge_experiment.sparse_max_grad(gradient, indices, winners)
        return output, None, None

    torch.library.register_autograd(
        "bge_experiment::sparse_max", backward, setup_context=setup_context
    )


def enable_sparse_training(model):
    """Install the fused head after loading the benchmark CUDA operator library."""
    original = model._sparse_embedding
    if getattr(original, "_bge_sparse_training", False):
        return
    _register_autograd()

    def sparse_embedding(self, hidden_state, input_ids, return_embedding=True):
        if not self.training or not return_embedding:
            return original(hidden_state, input_ids, return_embedding)
        weights = self.sparse_linear(hidden_state)
        values, _ = torch.ops.bge_experiment.sparse_max(
            weights, input_ids, self.vocab_size
        )
        # Match the original head's zero weights for tokenizer special tokens.
        unused_tokens = [
            getattr(self.tokenizer, f"{name}_token_id")
            for name in ("cls", "eos", "pad", "unk")
        ]
        values[:, unused_tokens] *= 0.0
        return values

    sparse_embedding._bge_sparse_training = True
    model._sparse_embedding = MethodType(sparse_embedding, model)
