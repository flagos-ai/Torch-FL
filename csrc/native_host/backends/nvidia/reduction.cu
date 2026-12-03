// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "reduction.h"

#include <ATen/Dispatch.h>
#include <ATen/NamedTensorUtils.h>
#include <ATen/OpMathType.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/ops/empty.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/llvmMathExtras.h>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <cuda_runtime.h>
#include <flagos.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>

#include <algorithm>
#include <limits>

namespace flagos::nvidia {
namespace {

struct ReductionLayout {
  static constexpr int kMaxRank = 64;
  int rank;
  int64_t sizes[kMaxRank];
  int64_t strides[kMaxRank];
  int64_t length;
  int64_t reduction_stride;
  bool contiguous_rows;

  __host__ __device__ int64_t Offset(int64_t row) const {
    int64_t offset = 0;
    for (int axis = rank - 1; axis >= 0; --axis) {
      offset += (row % sizes[axis]) * strides[axis];
      row /= sizes[axis];
    }
    return offset;
  }
};

constexpr auto kNoIndex = std::numeric_limits<int64_t>::max();

template <typename Scalar>
using Candidate = thrust::tuple<Scalar, int64_t>;

template <typename Scalar>
struct SelectMax {
  __host__ __device__ Candidate<Scalar> operator()(Candidate<Scalar> left,
                                                   Candidate<Scalar> right) const {
    const auto left_index = thrust::get<1>(left);
    const auto right_index = thrust::get<1>(right);
    if (right_index == kNoIndex) return left;
    if (left_index == kNoIndex) return right;
    using Math = at::opmath_type<Scalar>;
    const auto a = static_cast<Math>(thrust::get<0>(left));
    const auto b = static_cast<Math>(thrust::get<0>(right));
    // Compare using opmath, but return the winning input's original bits.
    const bool a_nan = a != a;
    const bool b_nan = b != b;
    if (a_nan != b_nan) return b_nan ? right : left;
    if (!a_nan && a != b) return a < b ? right : left;
    return left_index < right_index ? left : right;
  }
};

template <typename Scalar>
struct ReadCandidate {
  const Scalar* input;
  ReductionLayout layout;

  __host__ __device__ Candidate<Scalar> operator()(int64_t offset) const {
    if (layout.contiguous_rows) {
      const auto mask = layout.length - 1;
      const auto column = (layout.length & mask) == 0 ? offset & mask : offset % layout.length;
      return {input[offset], column};
    }
    const auto row = offset / layout.length;
    const auto column = offset % layout.length;
    return {input[layout.Offset(row) + column * layout.reduction_stride], column};
  }
};

struct SegmentOffset {
  int64_t length;

  __host__ __device__ int64_t operator()(int64_t row) const {
    return row * length;
  }
};

struct PackedKey {
  int length;
  int power_of_two_shift;

  __host__ __device__ int operator()(int offset) const {
    return power_of_two_shift >= 0 ? offset >> power_of_two_shift : offset / length;
  }

  __host__ __device__ int Column(int offset) const {
    return power_of_two_shift >= 0 ? offset & (length - 1) : offset % length;
  }
};

template <typename Scalar>
struct ReadPackedCandidate {
  const Scalar* input;
  PackedKey key;

  __host__ __device__ Candidate<Scalar> operator()(int offset) const {
    return {input[offset], key.Column(offset)};
  }
};

void CheckCuda(cudaError_t status) {
  TORCH_CHECK(status == cudaSuccess, "NVIDIA CUB max.dim failed: ", cudaGetErrorString(status));
}

template <typename Scalar>
void SegmentedMax(const at::Tensor& input, const at::Tensor& values, const at::Tensor& indices,
                  const ReductionLayout& layout, int64_t rows, int64_t output_begin,
                  cudaStream_t stream) {
  const auto candidates = thrust::make_transform_iterator(
      thrust::counting_iterator<int64_t>(0), ReadCandidate<Scalar>{input.const_data_ptr<Scalar>(), layout});
  const auto outputs = thrust::make_zip_iterator(
      thrust::make_tuple(values.data_ptr<Scalar>() + output_begin,
                         indices.data_ptr<int64_t>() + output_begin));
  const auto offsets = thrust::make_transform_iterator(
      thrust::counting_iterator<int64_t>(0), SegmentOffset{layout.length});
  const Candidate<Scalar> initial{Scalar{}, kNoIndex};
  // CUB's segment count is int on older toolkits. Logical offsets stay 64-bit.
  for (int64_t row = 0; row < rows;) {
    const auto count = static_cast<int>(
        std::min<int64_t>(rows - row, std::numeric_limits<int>::max()));
    size_t scratch_bytes = 0;
    CheckCuda(cub::DeviceSegmentedReduce::Reduce(
        nullptr, scratch_bytes, candidates, outputs + row, count, offsets + row,
        offsets + row + 1, SelectMax<Scalar>{}, initial, stream));
    auto scratch = at::empty({static_cast<int64_t>(std::max(size_t{1}, scratch_bytes))},
                             input.options().dtype(at::kByte));
    CheckCuda(cub::DeviceSegmentedReduce::Reduce(
        scratch.data_ptr(), scratch_bytes, candidates, outputs + row, count, offsets + row,
        offsets + row + 1, SelectMax<Scalar>{}, initial, stream));
    row += count;
  }
}

template <typename Scalar>
void ReducePackedByKey(const at::Tensor& packed, const at::Tensor& values,
                       const at::Tensor& indices, const at::Tensor& num_runs,
                       int64_t output_begin, int64_t length, cudaStream_t stream) {
  // The packing buffer is capped below INT_MAX elements, so both iterator
  // arithmetic and CUB's item count can stay 32-bit on every toolkit.
  const auto size = static_cast<int>(packed.numel());
  const auto shift = (length & (length - 1)) == 0 ? static_cast<int>(c10::llvm::Log2_64(length)) : -1;
  const PackedKey key{static_cast<int>(length), shift};
  const auto offsets = thrust::counting_iterator<int>(0);
  const auto keys = thrust::make_transform_iterator(offsets, key);
  const auto candidates = thrust::make_transform_iterator(
      offsets, ReadPackedCandidate<Scalar>{packed.const_data_ptr<Scalar>(), key});
  const auto outputs = thrust::make_zip_iterator(
      thrust::make_tuple(values.data_ptr<Scalar>() + output_begin,
                         indices.data_ptr<int64_t>() + output_begin));
  size_t scratch_bytes = 0;
  auto* count = num_runs.data_ptr<int>();
  CheckCuda(cub::DeviceReduce::ReduceByKey(
      nullptr, scratch_bytes, keys, thrust::make_discard_iterator(), candidates,
      outputs, count, SelectMax<Scalar>{}, size, stream));
  auto scratch = at::empty({static_cast<int64_t>(std::max(size_t{1}, scratch_bytes))},
                           packed.options().dtype(at::kByte));
  CheckCuda(cub::DeviceReduce::ReduceByKey(
      scratch.data_ptr(), scratch_bytes, keys, thrust::make_discard_iterator(), candidates,
      outputs, count, SelectMax<Scalar>{}, size, stream));
}

template <typename Scalar>
void PackedSegmentedMax(const at::Tensor& input, const at::Tensor& values,
                        const at::Tensor& indices, const ReductionLayout& layout,
                        int64_t max_rows, cudaStream_t stream) {
  const auto length = layout.length;
  const auto inner = layout.reduction_stride;
  const auto outer = values.numel() / inner;
  const auto columns = std::min(inner, max_rows);
  const auto batches = std::min(outer, max_rows / columns);
  const auto source = input.view({outer, length, inner});
  // Keep the scratch allocation bounded even for a sparse head whose full
  // transposed input would take several GiB. Reuse it on the current stream.
  const auto scratch = at::empty({batches * columns * length}, input.options());
  const auto num_runs = at::empty({}, input.options().dtype(at::kInt));
  for (int64_t batch = 0; batch < outer; batch += batches) {
    const auto batch_count = std::min(batches, outer - batch);
    for (int64_t column = 0; column < inner; column += columns) {
      const auto count = std::min(columns, inner - column);
      const auto tile = source.narrow(0, batch, batch_count).narrow(2, column, count).transpose(1, 2);
      auto packed = scratch.narrow(0, 0, batch_count * count * length).view({batch_count, count, length});
      packed.copy_(tile);
      // When there are several batches in a tile, it spans the full inner axis.
      ReducePackedByKey<Scalar>(packed, values, indices, num_runs, batch * inner + column,
                                length, stream);
    }
  }
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> MaxDim(const at::Tensor& input, int64_t dim, bool keepdim) {
  TORCH_CHECK(input.device().is_privateuseone() && input.layout() == at::kStrided,
              "max(): expected a strided FlagOS input");
  TORCH_CHECK(!input.is_complex(), "max(): does not support complex input");
  dim = at::maybe_wrap_dim(dim, input.dim());
  const auto length = input.dim() == 0 ? 1 : input.size(dim);
  TORCH_CHECK_INDEX(length != 0, "max(): Expected reduction dim ", dim,
                    " to have non-zero size.");
  TORCH_CHECK(input.dim() <= ReductionLayout::kMaxRank, "max(): too many dimensions");
  const c10::DeviceGuard guard(input.device());
  const auto data = input.resolve_neg();
  ReductionLayout layout{};
  layout.length = length;
  layout.reduction_stride = data.dim() == 0 ? 0 : data.stride(dim);
  const bool dense = data.is_contiguous();
  layout.contiguous_rows = dense && (length == 1 || layout.reduction_stride <= 1);
  at::DimVector shape;
  for (int axis = 0; axis < data.dim(); ++axis) {
    if (axis == dim) {
      if (keepdim) shape.push_back(1);
      continue;
    }
    shape.push_back(data.size(axis));
    layout.sizes[layout.rank] = data.size(axis);
    layout.strides[layout.rank++] = data.stride(axis);
  }

  auto values = at::empty(shape, data.options());
  auto indices = at::empty(shape, data.options().dtype(at::kLong));
  if (values.numel() != 0) {
    const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(data.device().index()));
    constexpr int64_t kMaxPackingBytes = 256 * 1024 * 1024;
    constexpr size_t kMinPackingBytes = 8 * 1024 * 1024;
    const auto max_packed_rows = kMaxPackingBytes / data.element_size() / length;
    const auto dtype = data.scalar_type();
    const bool pack = dense && !data.has_names() && length >= 8 &&
        layout.reduction_stride >= 32 && max_packed_rows >= 32 &&
        data.nbytes() >= kMinPackingBytes &&
        (dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16);
    AT_DISPATCH_ALL_TYPES_AND3(at::kBool, at::kHalf, at::kBFloat16,
                               data.scalar_type(), "flagos_nvidia_max_dim", [&] {
      if (pack) {
        PackedSegmentedMax<scalar_t>(data, values, indices, layout, max_packed_rows, stream);
      } else {
        SegmentedMax<scalar_t>(data, values, indices, layout, values.numel(), 0, stream);
      }
    });
  }
  if (input.has_names()) {
    at::namedinference::propagate_names_for_reduction(values, input, {dim}, keepdim);
    at::namedinference::propagate_names_for_reduction(indices, input, {dim}, keepdim);
  }
  return {values, indices};
}

}  // namespace flagos::nvidia
