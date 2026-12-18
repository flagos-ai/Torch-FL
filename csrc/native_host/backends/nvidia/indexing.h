// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace at { class Tensor; }

namespace flagos::nvidia {

at::Tensor TryOrderedEmbeddingBackward(const at::Tensor& gradient, const at::Tensor& indices,
                                       int64_t num_weights, int64_t padding_idx, bool scale_by_freq);
void GatherRows(const at::Tensor& input, const at::Tensor& index, at::Tensor& out);
bool TryAddRows(at::Tensor& output, const at::Tensor& indices, const at::Tensor& values);
at::Tensor Gather(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                  bool sparse_grad);
at::Tensor Scatter(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                   const at::Tensor& source);
at::Tensor& ScatterInplace(at::Tensor& input, int64_t dim, const at::Tensor& index,
                           const at::Tensor& source);

}  // namespace flagos::nvidia
