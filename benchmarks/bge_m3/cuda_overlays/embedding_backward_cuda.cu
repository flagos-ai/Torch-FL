// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>
#include <flagos.h>
#include <climits>

namespace {
using at::Tensor;

void check(cudaError_t status) {
  TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
}

__global__ void source_positions(int* positions, int64_t size) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < size) positions[index] = static_cast<int>(index);
}

template <typename Index>
__global__ void accumulate_embedding(
    float* result, const float* gradient, const Index* tokens, const int* positions,
    int count, int64_t width, int64_t num_weights, int64_t padding_idx, bool small) {
  const int start = blockIdx.x;
  const int64_t token = tokens[start];
  if (token == padding_idx || (start > 0 && token == tokens[start - 1])) return;
  CUDA_KERNEL_ASSERT(token >= 0 && token < num_weights);

  __shared__ int end;
  if (threadIdx.x == 0) {
    int next = start + 1;
    while (next < count && tokens[next] == token) ++next;
    end = next;
  }
  __syncthreads();

  for (int64_t feature = threadIdx.x; feature < width; feature += blockDim.x) {
    float total = 0.0f;
    int position = start;
    // The CUDA reference reduces large groups in sets of ten. Its small-input
    // path first sums equal tokens in each original 32-index tile.
    while (position < end) {
      float partial = 0.0f;
      if (small) {
        const auto tile = positions[position] / 32;
        partial = gradient[static_cast<int64_t>(positions[position++]) * width + feature];
        while (position < end && positions[position] / 32 == tile) {
          partial += gradient[static_cast<int64_t>(positions[position++]) * width + feature];
        }
      } else {
        const int limit = position + min(10, end - position);
        while (position < limit) {
          partial += gradient[static_cast<int64_t>(positions[position++]) * width + feature];
        }
      }
      total += partial;
    }
    result[token * width + feature] = total;
  }
}

template <typename Index>
void sort_and_accumulate(const Tensor& output, const Tensor& gradient, const Tensor& indices,
                         int64_t padding_idx, cudaStream_t stream) {
  const auto count = static_cast<int>(indices.numel());
  const auto keys = indices.contiguous();
  const auto sorted_keys = at::empty_like(keys);
  const auto positions = at::empty({count}, keys.options().dtype(at::kInt));
  const auto sorted_positions = at::empty_like(positions);
  constexpr int threads = 256;
  source_positions<<<(indices.numel() + threads - 1) / threads, threads, 0, stream>>>(
      positions.data_ptr<int>(), count);
  check(cudaGetLastError());

  size_t bytes = 0;
  constexpr int bits = sizeof(Index) * CHAR_BIT;
  auto sort = [&](void* scratch) {
    check(cub::DeviceRadixSort::SortPairs(
        scratch, bytes, keys.const_data_ptr<Index>(), sorted_keys.data_ptr<Index>(),
        positions.const_data_ptr<int>(), sorted_positions.data_ptr<int>(), count, 0, bits, stream));
  };
  sort(nullptr);
  const auto scratch = at::empty({static_cast<int64_t>(bytes)}, keys.options().dtype(at::kByte));
  sort(scratch.data_ptr());

  accumulate_embedding<<<count, threads, 0, stream>>>(
      output.data_ptr<float>(), gradient.const_data_ptr<float>(), sorted_keys.const_data_ptr<Index>(),
      sorted_positions.const_data_ptr<int>(), count, output.size(1), output.size(0), padding_idx,
      count <= 3072);
  check(cudaGetLastError());
}

Tensor embedding_dense_backward(const Tensor& gradient, const Tensor& indices, int64_t num_weights,
                                int64_t padding_idx, bool scale_grad_by_freq) {
  TORCH_CHECK(!scale_grad_by_freq && gradient.scalar_type() == at::kFloat,
              "This NVIDIA embedding reduction supports FP32 without frequency scaling");
  TORCH_CHECK(gradient.device() == indices.device(), "Gradient and indices must share a device");
  TORCH_CHECK(indices.scalar_type() == at::kLong || indices.scalar_type() == at::kInt,
              "Embedding indices must be int64 or int32");
  TORCH_CHECK(indices.numel() <= INT_MAX && gradient.dim() > 0,
              "Unsupported embedding dimensions");
  const int64_t width = gradient.size(-1);
  TORCH_CHECK(gradient.numel() == indices.numel() * width, "Mismatched embedding gradient shape");
  const c10::DeviceGuard guard(gradient.device());
  const auto result = at::empty({num_weights, width}, gradient.options());
  if (result.numel() == 0) return result;
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(gradient.device().index()));
  check(cudaMemsetAsync(result.data_ptr(), 0, result.nbytes(), stream));
  if (indices.numel() == 0) return result;
  const auto contiguous = gradient.contiguous();
  if (indices.scalar_type() == at::kLong) {
    sort_and_accumulate<int64_t>(result, contiguous, indices, padding_idx, stream);
  } else {
    sort_and_accumulate<int>(result, contiguous, indices, padding_idx, stream);
  }
  return result;
}
}  // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("embedding_dense_backward", TORCH_FN(embedding_dense_backward));
}
