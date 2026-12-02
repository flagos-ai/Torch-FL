// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <ATen/ATen.h>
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

struct GatherLayout {
  int rank;
  int axis;
  int64_t axis_size;
  int64_t shape[kMaxDimensions];
  int64_t input_stride[kMaxDimensions];
  int64_t index_stride[kMaxDimensions];
};

template <typename Scalar>
__global__ void gather_kernel(Scalar* output, const Scalar* input, const int64_t* indices,
                              int64_t count, GatherLayout layout) {
  const auto step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (auto element = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       element < count; element += step) {
    auto linear = element;
    int64_t input_offset = 0;
    int64_t index_offset = 0;
    for (int dim = layout.rank - 1; dim >= 0; --dim) {
      const auto coordinate = linear % layout.shape[dim];
      linear /= layout.shape[dim];
      index_offset += coordinate * layout.index_stride[dim];
      if (dim != layout.axis) input_offset += coordinate * layout.input_stride[dim];
    }
    const auto selected = indices[index_offset];
    CUDA_KERNEL_ASSERT(selected >= 0 && selected < layout.axis_size);
    output[element] = input[input_offset + selected * layout.input_stride[layout.axis]];
  }
}

template <typename Scalar>
void launch(Tensor& output, const Tensor& input, const Tensor& index,
            const GatherLayout& layout) {
  const auto count = index.numel();
  const auto blocks = std::min<int64_t>(65535, (count - 1) / kThreads + 1);
  const auto stream =
      reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  gather_kernel<Scalar><<<blocks, kThreads, 0, stream>>>(
      output.data_ptr<Scalar>(), input.const_data_ptr<Scalar>(),
      index.const_data_ptr<int64_t>(), count, layout);
  const auto status = cudaGetLastError();
  TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
}

Tensor gather(const Tensor& input, int64_t dim, const Tensor& index, bool /*sparse_grad*/) {
  TORCH_CHECK(input.is_privateuseone() && index.device() == input.device(),
              "BGE training gather requires tensors on one FlagOS device");
  TORCH_CHECK((input.scalar_type() == at::kFloat || input.scalar_type() == at::kLong) &&
                  index.scalar_type() == at::kLong,
              "BGE training gather requires FP32 or int64 values and int64 indices");
  TORCH_CHECK(input.layout() == at::kStrided && index.layout() == at::kStrided &&
                  !input.is_neg() && !index.is_neg(),
              "BGE training gather requires ordinary strided tensors");
  const auto rank = std::max<int64_t>(1, input.dim());
  TORCH_CHECK(rank <= kMaxDimensions && std::max<int64_t>(1, index.dim()) == rank,
              "BGE training gather requires matching tensor ranks");
  const auto axis = at::maybe_wrap_dim(dim, rank);
  GatherLayout layout{};
  layout.rank = static_cast<int>(rank);
  layout.axis = static_cast<int>(axis);
  layout.axis_size = input.dim() ? input.size(axis) : 1;
  for (int i = 0; i < layout.rank; ++i) {
    const auto size = index.dim() ? index.size(i) : 1;
    const auto input_size = input.dim() ? input.size(i) : 1;
    TORCH_CHECK(i == axis || size <= input_size,
                "BGE training gather indices do not fit input");
    layout.shape[i] = size;
    layout.input_stride[i] = input.dim() ? input.stride(i) : 0;
    layout.index_stride[i] = index.dim() ? index.stride(i) : 0;
  }
  const c10::DeviceGuard guard(input.device());
  auto output = at::empty(index.sizes(), input.options());
  if (!index.numel()) return output;
  if (input.scalar_type() == at::kFloat) {
    launch<float>(output, input, index, layout);
  } else {
    launch<int64_t>(output, input, index, layout);
  }
  return output;
}

}  // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("gather", TORCH_FN(gather));
}
