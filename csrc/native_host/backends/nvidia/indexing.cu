// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "indexing.h"

#include <ATen/MemoryOverlap.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/native/ScatterGatherChecks.h>
#include <ATen/ops/empty.h>
#include <c10/core/DeviceGuard.h>
#include <cuda_runtime.h>
#include <flagos.h>

#include <algorithm>
#include <type_traits>

namespace flagos::nvidia {
namespace {

constexpr int kMaxRank = 64;
constexpr int kThreads = 256;
constexpr int kWarpSize = 32;

// Copy storage words without converting the tensor's dtype or losing payload bits.
struct Word16 { uint64_t first, second; };

struct IndexLayout {
  int rank;
  int axis;
  int64_t axis_size;
  int64_t shape[kMaxRank];
  int64_t input_stride[kMaxRank];
  int64_t index_stride[kMaxRank];
  int64_t source_stride[kMaxRank];
};

struct Offsets { int64_t input, index, source; };

template <bool Scatter>
__device__ Offsets Coordinates(int64_t linear, const IndexLayout& layout) {
  Offsets offsets{};
  for (int dim = layout.rank - 1; dim >= 0; --dim) {
    if constexpr (Scatter) {
      if (dim == layout.axis) continue;
    }
    const int64_t coordinate = linear % layout.shape[dim];
    linear /= layout.shape[dim];
    if (dim != layout.axis) offsets.input += coordinate * layout.input_stride[dim];
    offsets.index += coordinate * layout.index_stride[dim];
    if constexpr (Scatter) offsets.source += coordinate * layout.source_stride[dim];
  }
  return offsets;
}

template <typename Word, typename Index>
__global__ void GatherKernel(Word* output, const Word* input, const Index* index,
                             int64_t count, IndexLayout layout) {
  const auto step = int64_t(blockDim.x) * gridDim.x;
  for (auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += step) {
    const auto offsets = Coordinates<false>(i, layout);
    const auto selected = int64_t(index[offsets.index]);
    CUDA_KERNEL_ASSERT(selected >= 0 && selected < layout.axis_size);
    output[i] = input[offsets.input + selected * layout.input_stride[layout.axis]];
  }
}

template <typename Word, typename Index>
__global__ void ScatterSingle(Word* input, const Index* index, const Word* source,
                               int64_t rows, IndexLayout layout) {
  const auto step = int64_t(blockDim.x) * gridDim.x;
  for (auto row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
       row += step) {
    const auto offsets = Coordinates<true>(row, layout);
    const auto selected = int64_t(index[offsets.index]);
    CUDA_KERNEL_ASSERT(selected >= 0 && selected < layout.axis_size);
    input[offsets.input + selected * layout.input_stride[layout.axis]] =
        source[offsets.source];
  }
}

template <typename Word, typename Index>
__global__ void ScatterMultiple(Word* input, const Index* index, const Word* source,
                                 int64_t rows, IndexLayout layout) {
  const auto warp = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / kWarpSize;
  const auto lane = int(threadIdx.x) % kWarpSize;
  const auto step = int64_t(blockDim.x) * gridDim.x / kWarpSize;
  const auto axis = layout.axis;
  const auto width = layout.shape[axis];
  for (auto row = warp; row < rows; row += step) {
    const auto offsets = Coordinates<true>(row, layout);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    // Each warp owns one disjoint row. Resolve duplicates within each group
    // of lanes and finish its stores before advancing to later source columns.
    for (int64_t start = 0; start < width; start += kWarpSize) {
      const auto column = start + lane;
      const auto active = __ballot_sync(0xffffffffu, column < width);
      if (column < width) {
        const auto selected = int64_t(index[offsets.index + column * layout.index_stride[axis]]);
        CUDA_KERNEL_ASSERT(selected >= 0 && selected < layout.axis_size);
        const auto peers = __match_any_sync(active, static_cast<unsigned long long>(selected));
        if (lane == kWarpSize - 1 - __clz(peers)) {
          input[offsets.input + selected * layout.input_stride[axis]] =
              source[offsets.source + column * layout.source_stride[axis]];
        }
      }
      __syncwarp();
    }
#else
    if (lane == 0) {
      for (int64_t column = 0; column < width; ++column) {
        const auto selected = int64_t(index[offsets.index + column * layout.index_stride[axis]]);
        CUDA_KERNEL_ASSERT(selected >= 0 && selected < layout.axis_size);
        input[offsets.input + selected * layout.input_stride[axis]] =
            source[offsets.source + column * layout.source_stride[axis]];
      }
    }
#endif
  }
}

int Blocks(int64_t count, int work_per_block) {
  return static_cast<int>(std::min<int64_t>(65535, (count - 1) / work_per_block + 1));
}

void CheckTensor(const at::Tensor& tensor, c10::Device device, const char* op) {
  TORCH_CHECK(device.is_privateuseone() && tensor.device() == device &&
                  tensor.layout() == at::kStrided && !tensor.is_quantized(),
              op, "(): expected non-quantized strided tensors on the same FlagOS device");
}

IndexLayout MakeLayout(const at::Tensor& input, int64_t axis, const at::Tensor& index,
                       const at::Tensor* source = nullptr) {
  const auto rank = std::max<int64_t>(1, input.dim());
  TORCH_CHECK(rank <= kMaxRank, "NVIDIA indexing supports up to ", kMaxRank, " dimensions");
  IndexLayout layout{};
  layout.rank = static_cast<int>(rank);
  layout.axis = static_cast<int>(axis);
  layout.axis_size = input.dim() ? input.size(axis) : 1;
  for (int dim = 0; dim < layout.rank; ++dim) {
    layout.shape[dim] = index.dim() ? index.size(dim) : 1;
    layout.input_stride[dim] = input.dim() ? input.stride(dim) : 0;
    layout.index_stride[dim] = index.dim() ? index.stride(dim) : 0;
    if (source && source->dim()) layout.source_stride[dim] = source->stride(dim);
  }
  return layout;
}

template <typename Function>
void DispatchCopy(const at::Tensor& input, const at::Tensor& index, Function launch) {
  const auto dispatch_index = [&](auto word) {
    if (index.scalar_type() == at::kInt) {
      launch(word, index.const_data_ptr<int32_t>());
    } else {
      launch(word, index.const_data_ptr<int64_t>());
    }
  };
  switch (input.element_size()) {
    case 1: dispatch_index(static_cast<uint8_t*>(nullptr)); break;
    case 2: dispatch_index(static_cast<uint16_t*>(nullptr)); break;
    case 4: dispatch_index(static_cast<uint32_t*>(nullptr)); break;
    case 8: dispatch_index(static_cast<uint64_t*>(nullptr)); break;
    case 16: dispatch_index(static_cast<Word16*>(nullptr)); break;
    default: TORCH_CHECK(false, "Unsupported NVIDIA indexing element size");
  }
  const auto status = cudaGetLastError();
  TORCH_CHECK(status == cudaSuccess, "NVIDIA indexing launch failed: ", cudaGetErrorString(status));
}

int64_t CheckScatter(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                     const at::Tensor& source) {
  CheckTensor(input, input.device(), "scatter");
  CheckTensor(index, input.device(), "scatter");
  CheckTensor(source, input.device(), "scatter");
  const auto axis = at::maybe_wrap_dim(dim, input.dim());
  at::native::scatter_gather_dtype_check("scatter", input, index, source);
  at::native::scatter_shape_check(input, axis, index, source);
  return axis;
}

void ScatterChecked(at::Tensor& input, int64_t axis, const at::Tensor& index,
                    const at::Tensor& source) {
  if (!index.numel()) return;
  const auto layout = MakeLayout(input, axis, index, &source);
  const auto width = layout.shape[axis];
  const auto rows = index.numel() / width;
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  DispatchCopy(input, index, [&](auto word, const auto* indices) {
    using Word = std::remove_pointer_t<decltype(word)>;
    auto* out = static_cast<Word*>(input.mutable_data_ptr());
    const auto* src = static_cast<const Word*>(source.const_data_ptr());
    if (width == 1) {
      ScatterSingle<<<Blocks(rows, kThreads), kThreads, 0, stream>>>(
          out, indices, src, rows, layout);
    } else {
      ScatterMultiple<<<Blocks(rows, kThreads / kWarpSize), kThreads, 0, stream>>>(
          out, indices, src, rows, layout);
    }
  });
}

}  // namespace

at::Tensor Gather(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                  bool /*sparse_grad*/) {
  CheckTensor(input, input.device(), "gather");
  CheckTensor(index, input.device(), "gather");
  const auto axis = at::maybe_wrap_dim(dim, input.dim());
  const c10::DeviceGuard guard(input.device());
  if (!index.numel()) return at::empty(index.sizes(), input.options());
  at::native::scatter_gather_dtype_check("gather", input, index);
  at::native::gather_shape_check(input, axis, index);
  const auto layout = MakeLayout(input, axis, index);
  auto output = at::empty(index.sizes(), input.options());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  DispatchCopy(input, index, [&](auto word, const auto* indices) {
    using Word = std::remove_pointer_t<decltype(word)>;
    GatherKernel<<<Blocks(index.numel(), kThreads), kThreads, 0, stream>>>(
        static_cast<Word*>(output.mutable_data_ptr()),
        static_cast<const Word*>(input.const_data_ptr()), indices, index.numel(), layout);
  });
  return output;
}

at::Tensor Scatter(const at::Tensor& input, int64_t dim, const at::Tensor& index,
                   const at::Tensor& source) {
  const auto axis = CheckScatter(input, dim, index, source);
  const c10::DeviceGuard guard(input.device());
  auto output = input.clone(at::MemoryFormat::Preserve);
  ScatterChecked(output, axis, index, source);
  return output;
}

at::Tensor& ScatterInplace(at::Tensor& input, int64_t dim, const at::Tensor& index,
                           const at::Tensor& source) {
  const auto axis = CheckScatter(input, dim, index, source);
  at::assert_no_internal_overlap(input);
  at::assert_no_overlap(input, index);
  at::assert_no_overlap(input, source);
  const c10::DeviceGuard guard(input.device());
  // Overlap analysis can be inconclusive for non-dense views of the same storage.
  const auto stable_index = index.is_alias_of(input) ? index.clone() : index;
  const auto stable_source = source.is_alias_of(input) ? source.clone() : source;
  ScatterChecked(input, axis, stable_index, stable_source);
  return input;
}

}  // namespace flagos::nvidia
