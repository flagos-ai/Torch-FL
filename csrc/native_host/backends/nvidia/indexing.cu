// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "indexing.h"

#include <ATen/MemoryOverlap.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/native/ScatterGatherChecks.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <c10/core/DeviceGuard.h>
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>
#include <flagos.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/transform.h>

#include <algorithm>
#include <type_traits>

namespace flagos::nvidia {
namespace {

constexpr int kMaxRank = 64;
constexpr int64_t kScatterChunkSize = 1 << 20;

// Copy storage words without converting the tensor's dtype or losing payload bits.
struct Word16 { uint64_t first, second; };

struct IndexLayout {
  int rank;
  int axis;
  int64_t axis_size;
  int64_t shape[kMaxRank];
  int64_t input_stride[kMaxRank];
  int64_t index_stride[kMaxRank];
};

template <typename Index>
struct IndexedOffset {
  const Index* index;
  IndexLayout layout;

  __host__ __device__ int64_t operator()(int64_t linear) const {
    int64_t input_offset = 0;
    int64_t index_offset = 0;
    for (int dim = layout.rank - 1; dim >= 0; --dim) {
      if (layout.shape[dim] == 1) continue;
      const auto coordinate = linear % layout.shape[dim];
      linear /= layout.shape[dim];
      if (dim != layout.axis) input_offset += coordinate * layout.input_stride[dim];
      index_offset += coordinate * layout.index_stride[dim];
    }
    const auto selected = int64_t(index[index_offset]);
    CUDA_KERNEL_ASSERT(selected >= 0 && selected < layout.axis_size);
    return input_offset + selected * layout.input_stride[layout.axis];
  }
};

template <typename Word>
struct SourceAt {
  const Word* data;
  const int64_t* sorted_positions;
  int rank;
  int64_t shape[kMaxRank]{};
  int64_t stride[kMaxRank]{};

  __host__ __device__ Word operator()(int64_t position) const {
    auto linear = sorted_positions ? sorted_positions[position] : position;
    int64_t offset = 0;
    for (int dim = rank - 1; dim >= 0; --dim) {
      if (shape[dim] == 1) continue;
      offset += (linear % shape[dim]) * stride[dim];
      linear /= shape[dim];
    }
    return data[offset];
  }
};

struct LastScatterWrite {
  const int64_t* offsets;
  int64_t count;

  __host__ __device__ bool operator()(int64_t i) const {
    return i == count - 1 || offsets[i] != offsets[i + 1];
  }
};

void CheckCuda(cudaError_t status, const char* operation) {
  TORCH_CHECK(status == cudaSuccess, operation, ": ", cudaGetErrorString(status));
}

void CheckTensor(const at::Tensor& tensor, c10::Device device, const char* op) {
  TORCH_CHECK(device.is_privateuseone() && tensor.device() == device &&
                  tensor.layout() == at::kStrided && !tensor.is_quantized(),
              op, "(): expected non-quantized strided tensors on the same FlagOS device");
}

IndexLayout MakeLayout(const at::Tensor& input, int64_t axis, const at::Tensor& index) {
  const auto rank = std::max<int64_t>(1, input.dim());
  TORCH_CHECK(rank <= kMaxRank, "NVIDIA indexing supports up to ", kMaxRank, " dimensions");
  IndexLayout layout{};
  layout.rank = static_cast<int>(rank);
  layout.axis = static_cast<int>(axis);
  layout.axis_size = input.dim() ? input.size(axis) : 1;
  TORCH_CHECK_INDEX(layout.axis_size > 0, "NVIDIA indexing cannot select from an empty dimension");
  for (int dim = 0; dim < layout.rank; ++dim) {
    layout.shape[dim] = index.dim() ? index.size(dim) : 1;
    layout.input_stride[dim] = input.dim() ? input.stride(dim) : 0;
    layout.index_stride[dim] = index.dim() ? index.stride(dim) : 0;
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
  CheckCuda(cudaGetLastError(), "NVIDIA indexing");
}

struct SortedOffsets {
  at::Tensor offsets;
  at::Tensor positions;
};

template <typename Index>
SortedOffsets SortScatterOffsets(int64_t begin, int count, const at::TensorOptions& options,
                                 IndexedOffset<Index> offset, cudaStream_t stream) {
  auto keys = at::empty({count}, options.dtype(at::kLong));
  auto positions = at::empty_like(keys);
  SortedOffsets sorted{at::empty_like(keys), at::empty_like(positions)};
  const auto policy = thrust::cuda::par_nosync.on(stream);
  const auto first = thrust::make_counting_iterator(begin);
  thrust::transform(policy, first, first + count, keys.data_ptr<int64_t>(), offset);
  thrust::sequence(policy, positions.data_ptr<int64_t>(), positions.data_ptr<int64_t>() + count, begin);

  size_t workspace_bytes = 0;
  const auto sort = [&](void* workspace) {
    CheckCuda(cub::DeviceRadixSort::SortPairs(
                  workspace, workspace_bytes, keys.const_data_ptr<int64_t>(),
                  sorted.offsets.data_ptr<int64_t>(), positions.const_data_ptr<int64_t>(),
                  sorted.positions.data_ptr<int64_t>(), count, 0, 64, stream),
              "CUB scatter offset sort");
  };
  sort(nullptr);
  auto workspace = at::empty({static_cast<int64_t>(workspace_bytes)}, options.dtype(at::kByte));
  sort(workspace.mutable_data_ptr());
  return sorted;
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
  const auto layout = MakeLayout(input, axis, index);
  const auto count = index.numel();
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(input.device().index()));
  const auto policy = thrust::cuda::par_nosync.on(stream);
  const auto first = thrust::make_counting_iterator(int64_t{0});
  DispatchCopy(input, index, [&](auto word, const auto* indices) {
    using Word = std::remove_pointer_t<decltype(word)>;
    using Index = std::remove_cv_t<std::remove_pointer_t<decltype(indices)>>;
    auto* out = static_cast<Word*>(input.mutable_data_ptr());
    SourceAt<Word> read{static_cast<const Word*>(source.const_data_ptr()), nullptr, layout.rank};
    for (int dim = 0; dim < layout.rank; ++dim) {
      read.shape[dim] = layout.shape[dim];
      read.stride[dim] = source.dim() ? source.stride(dim) : 0;
    }
    const IndexedOffset<Index> offset{indices, layout};
    if (layout.shape[axis] == 1) {
      // Separate slices address distinct destinations without sorting.
      const auto src = thrust::make_transform_iterator(first, read);
      const auto dst = thrust::make_transform_iterator(first, offset);
      thrust::scatter(policy, src, src + count, dst, out);
    } else {
      // Bound the workspace by sorting chunks. The stable sort preserves the
      // order within each chunk, and the stream preserves it across chunks.
      for (int64_t begin = 0; begin < count;) {
        const auto size = static_cast<int>(std::min(count - begin, kScatterChunkSize));
        const SortedOffsets sorted = SortScatterOffsets(begin, size, input.options(), offset, stream);
        const auto* dst = sorted.offsets.const_data_ptr<int64_t>();
        read.sorted_positions = sorted.positions.const_data_ptr<int64_t>();
        const auto src = thrust::make_transform_iterator(first, read);
        thrust::scatter_if(policy, src, src + size, dst, first, out, LastScatterWrite{dst, size});
        begin += size;
      }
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
  const auto policy = thrust::cuda::par_nosync.on(stream);
  const auto first = thrust::make_counting_iterator(int64_t{0});
  DispatchCopy(input, index, [&](auto word, const auto* indices) {
    using Word = std::remove_pointer_t<decltype(word)>;
    using Index = std::remove_cv_t<std::remove_pointer_t<decltype(indices)>>;
    const auto gather_indices = thrust::make_transform_iterator(first, IndexedOffset<Index>{indices, layout});
    thrust::gather(policy, gather_indices, gather_indices + index.numel(),
                   static_cast<const Word*>(input.const_data_ptr()),
                   static_cast<Word*>(output.mutable_data_ptr()));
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
