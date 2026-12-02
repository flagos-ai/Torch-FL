// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include <cstdint>
#include <limits>

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <flagos.h>

namespace {
using Packed = unsigned long long;
constexpr unsigned kLast = std::numeric_limits<unsigned>::max();
constexpr int kThreads = 256;

// Each (batch, token) slot keeps the highest positive value or first NaN and
// breaks ties toward the first sequence position, matching max(dim=1).
__global__ void select_winners(Packed* winners, const float* scores, const int64_t* indices,
                               int64_t items, int64_t length, int64_t vocabulary) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= items) return;
  const auto token = indices[i];
  CUDA_KERNEL_ASSERT(token >= 0 && token < vocabulary);
  const float score = scores[i];
  if (score <= 0.0f) return;
  const auto rank = isnan(score) ? kLast : __float_as_uint(score);
  const auto position = static_cast<unsigned>(i % length);
  const auto key = (static_cast<Packed>(rank) << 32) | (kLast - position);
  atomicMax(&winners[(i / length) * vocabulary + token], key);
}

__global__ void emit_result(float* output, const float* scores, const Packed* winners,
                            int64_t items, int64_t length, int64_t vocabulary) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= items) return;
  const auto key = winners[i];
  output[i] = key ? scores[(i / vocabulary) * length + (kLast - static_cast<unsigned>(key))]
                  : 0.0f;
}

__global__ void sparse_backward(float* output, const float* gradient, const Packed* winners,
                                const int64_t* indices, int64_t items, int64_t length,
                                int64_t vocabulary) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= items) return;
  const auto token = indices[i];
  CUDA_KERNEL_ASSERT(token >= 0 && token < vocabulary);
  const auto slot = (i / length) * vocabulary + token;
  const auto key = winners[slot];
  output[i] = key && kLast - static_cast<unsigned>(key) == i % length ? gradient[slot] : 0.0f;
}

cudaError_t launch_forward(float* output, Packed* winners, const float* scores,
                           const int64_t* ids, int64_t batch, int64_t length,
                           int64_t vocabulary, cudaStream_t stream) {
  const auto items = batch * length;
  const auto slots = batch * vocabulary;
  auto status = cudaMemsetAsync(winners, 0, slots * sizeof(Packed), stream);
  if (status != cudaSuccess) return status;
  select_winners<<<(items + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      winners, scores, ids, items, length, vocabulary);
  status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  emit_result<<<(slots + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      output, scores, winners, slots, length, vocabulary);
  return cudaGetLastError();
}

cudaError_t launch_backward(float* output, const float* gradient, const Packed* winners,
                            const int64_t* ids, int64_t batch, int64_t length,
                            int64_t vocabulary, cudaStream_t stream) {
  const auto items = batch * length;
  sparse_backward<<<(items + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      output, gradient, winners, ids, items, length, vocabulary);
  return cudaGetLastError();
}
using at::Tensor;

void check(cudaError_t status) {
  TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
}

cudaStream_t stream_for(const Tensor& tensor) {
  return reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(tensor.device().index()));
}

std::tuple<Tensor, Tensor> sparse_max(const Tensor& scores, const Tensor& indices, int64_t vocabulary) {
  TORCH_CHECK(scores.is_privateuseone() && indices.device() == scores.device() &&
                  scores.scalar_type() == at::kFloat && indices.scalar_type() == at::kLong &&
                  scores.dim() == 3 && indices.dim() == 2 && scores.size(2) == 1 &&
                  scores.size(0) == indices.size(0) && scores.size(1) == indices.size(1) &&
                  scores.size(1) > 0 && scores.size(1) <= kLast && vocabulary > 0,
              "Unsupported NVIDIA sparse training input");
  const c10::DeviceGuard guard(scores.device());
  const auto raw = scores.contiguous();
  const auto ids = indices.contiguous();
  const auto output = at::empty({ids.size(0), vocabulary}, raw.options());
  const auto winners = at::empty(output.sizes(), raw.options().dtype(at::kLong));
  if (!ids.numel()) return {output, winners};
  check(launch_forward(output.data_ptr<float>(), reinterpret_cast<Packed*>(winners.data_ptr<int64_t>()),
                       raw.const_data_ptr<float>(), ids.const_data_ptr<int64_t>(), ids.size(0),
                       ids.size(1), vocabulary, stream_for(raw)));
  return {output, winners};
}

Tensor sparse_max_grad(const Tensor& gradient, const Tensor& indices, const Tensor& winners) {
  TORCH_CHECK(gradient.is_privateuseone() && gradient.device() == indices.device() &&
                  gradient.device() == winners.device() && gradient.scalar_type() == at::kFloat &&
                  indices.scalar_type() == at::kLong && winners.scalar_type() == at::kLong &&
                  indices.dim() == 2 && winners.dim() == 2 && gradient.sizes().equals(winners.sizes()) &&
                  indices.size(0) == winners.size(0) && winners.is_contiguous(),
              "Unsupported NVIDIA sparse training gradient");
  const c10::DeviceGuard guard(gradient.device());
  const auto ids = indices.contiguous();
  const auto grad = gradient.contiguous();
  const auto output = at::empty({ids.size(0), ids.size(1), 1}, grad.options());
  if (!output.numel()) return output;
  check(launch_backward(output.data_ptr<float>(), grad.const_data_ptr<float>(),
                        reinterpret_cast<const Packed*>(winners.const_data_ptr<int64_t>()),
                        ids.const_data_ptr<int64_t>(), ids.size(0), ids.size(1), winners.size(1),
                        stream_for(grad)));
  return output;
}
}  // namespace

TORCH_LIBRARY(bge_experiment, m) {
  m.def("sparse_max(Tensor scores, Tensor indices, int vocabulary) -> (Tensor, Tensor)");
  m.def("sparse_max_grad(Tensor gradient, Tensor indices, Tensor winners) -> Tensor");
}

TORCH_LIBRARY_IMPL(bge_experiment, PrivateUse1, m) {
  m.impl("sparse_max", TORCH_FN(sparse_max));
  m.impl("sparse_max_grad", TORCH_FN(sparse_max_grad));
}
