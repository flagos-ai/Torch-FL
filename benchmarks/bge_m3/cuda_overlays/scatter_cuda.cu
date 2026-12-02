// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <c10/core/DeviceGuard.h>
#include <cuda_runtime.h>
#include <flagos.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>

namespace {

using at::Tensor;
constexpr int kMaxDimensions = 64;
constexpr int kThreads = 256;

struct ScatterLayout {
  int rank;
  int axis;
  int64_t axis_size;
  int64_t shape[kMaxDimensions];
  int64_t target_stride[kMaxDimensions];
  int64_t index_stride[kMaxDimensions];
  int64_t source_stride[kMaxDimensions];
};

__global__ void scatter_one_index_per_row(float* target, const int64_t* indices,
                                          const float* source, int64_t rows,
                                          ScatterLayout layout) {
  const auto step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (auto row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       row < rows; row += step) {
    int64_t position = row;
    int64_t target_offset = 0;
    int64_t index_offset = 0;
    int64_t source_offset = 0;
    for (int dim = layout.rank - 1; dim >= 0; --dim) {
      // Each row has a single index in the scatter dimension.
      if (dim == layout.axis) continue;
      const auto coordinate = position % layout.shape[dim];
      position /= layout.shape[dim];
      target_offset += coordinate * layout.target_stride[dim];
      index_offset += coordinate * layout.index_stride[dim];
      source_offset += coordinate * layout.source_stride[dim];
    }
    const auto column = indices[index_offset];
    CUDA_KERNEL_ASSERT(column >= 0 && column < layout.axis_size);
    target[target_offset + column * layout.target_stride[layout.axis]] =
        source[source_offset];
  }
}

Tensor& scatter_inplace(Tensor& target, int64_t dim, const Tensor& index,
                        const Tensor& source) {
  TORCH_CHECK(target.is_privateuseone() && index.device() == target.device() &&
                  source.device() == target.device(),
              "BGE training scatter requires tensors on one FlagOS device");
  TORCH_CHECK(target.scalar_type() == at::kFloat && source.scalar_type() == at::kFloat &&
                  index.scalar_type() == at::kLong,
              "BGE training scatter requires FP32 values and int64 indices");
  TORCH_CHECK(target.layout() == at::kStrided && index.layout() == at::kStrided &&
                  source.layout() == at::kStrided && !target.is_neg() &&
                  !index.is_neg() && !source.is_neg(),
              "BGE training scatter requires ordinary strided tensors");
  const auto rank = target.dim();
  TORCH_CHECK(rank > 0 && rank <= kMaxDimensions && index.dim() == rank &&
                  source.dim() == rank,
              "BGE training scatter requires matching tensor ranks");
  const auto axis = at::maybe_wrap_dim(dim, rank);
  TORCH_CHECK(index.size(axis) <= 1, "BGE training scatter requires one index per row");

  ScatterLayout layout{};
  layout.rank = static_cast<int>(rank);
  layout.axis = static_cast<int>(axis);
  layout.axis_size = target.size(axis);
  for (int i = 0; i < layout.rank; ++i) {
    const auto size = index.size(i);
    TORCH_CHECK(size <= source.size(i) && (i == axis || size <= target.size(i)),
                "BGE training scatter indices do not fit source and destination");
    layout.shape[i] = size;
    layout.target_stride[i] = target.stride(i);
    layout.index_stride[i] = index.stride(i);
    layout.source_stride[i] = source.stride(i);
  }
  const auto rows = index.numel();
  if (!rows) return target;
  at::assert_no_internal_overlap(target);
  at::assert_no_overlap(target, index);
  at::assert_no_overlap(target, source);

  const c10::DeviceGuard guard(target.device());
  const auto stream =
      reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(target.device().index()));
  const auto blocks = std::min<int64_t>(65535, (rows - 1) / kThreads + 1);
  scatter_one_index_per_row<<<blocks, kThreads, 0, stream>>>(
      target.data_ptr<float>(), index.const_data_ptr<int64_t>(),
      source.const_data_ptr<float>(), rows, layout);
  const auto status = cudaGetLastError();
  TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
  return target;
}

Tensor scatter(const Tensor& input, int64_t dim, const Tensor& index,
               const Tensor& source) {
  auto result = input.clone(at::MemoryFormat::Preserve);
  scatter_inplace(result, dim, index, source);
  return result;
}

}  // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("scatter_.src", TORCH_FN(scatter_inplace));
  m.impl("scatter.src", TORCH_FN(scatter));
}
