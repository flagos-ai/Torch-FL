// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/core/ATen_fwd.h>
#include <cstdint>
#include <optional>

namespace at { class Tensor; }

namespace flagos::nvidia {

// Validates int64 positions against [0, extent) on the device, asserting with
// CUDA_KERNEL_ASSERT, and normalizes negative positions by `extent` when
// allow_negative is set. Returns the input unchanged when it is not allowed,
// otherwise a new contiguous tensor. The input is never written.
at::Tensor NormalizeIndices(const at::Tensor& positions, int64_t extent, bool allow_negative);

at::Tensor TryNonzero(const at::Tensor& input);
at::Tensor TryIndexFillRows(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                            const at::Scalar& value);
at::Tensor TryRepeatInterleave(const at::Tensor& repeats, std::optional<int64_t> output_size);
at::Tensor TryIsinScalar(const at::Tensor& elements, const at::Scalar& test, bool invert);
at::Tensor TryScalarIsin(const at::Scalar& element, const at::Tensor& tests, bool invert);
at::Tensor TryIsin(const at::Tensor& elements, const at::Tensor& tests, bool invert);

at::Tensor TryOrderedEmbeddingBackward(const at::Tensor& gradient, const at::Tensor& indices,
                                       int64_t num_weights, int64_t padding_idx, bool scale_by_freq);
at::Tensor TryWideEmbedding(const at::Tensor& weight, const at::Tensor& indices);
void GatherRows(const at::Tensor& input, const at::Tensor& index, at::Tensor& out);
at::Tensor TryAddPositions(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                           const at::Tensor& values);
bool TryAddRows(at::Tensor& output, const at::Tensor& indices, const at::Tensor& values);
at::Tensor Gather(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                  bool sparse_grad);
at::Tensor Scatter(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                   const at::Tensor& source);
at::Tensor& ScatterInplace(at::Tensor& input, int64_t dim, const at::Tensor& index,
                           const at::Tensor& source);

}  // namespace flagos::nvidia
