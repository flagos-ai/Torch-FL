// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "reduction.h"

#include <ATen/Dispatch.h>
#include <ATen/NamedTensorUtils.h>
#include <ATen/OpMathType.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/ops/empty.h>
#include <c10/core/DeviceGuard.h>
#include <cuda_runtime.h>
#include <flagos.h>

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

  __device__ int64_t Offset(int64_t row) const {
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
struct Candidate {
  Scalar value;
  int64_t index;
};

template <typename Scalar>
__device__ Candidate<Scalar> SelectMax(Candidate<Scalar> left, Candidate<Scalar> right) {
  if (right.index == kNoIndex) return left;
  if (left.index == kNoIndex) return right;
  using Math = at::opmath_type<Scalar>;
  const auto a = static_cast<Math>(left.value);
  const auto b = static_cast<Math>(right.value);
  // NaN wins over a number, and equal values (including NaNs and signed
  // zeros) select the earliest input. Retain the winning input's raw bits.
  const bool a_nan = a != a;
  const bool b_nan = b != b;
  if (a_nan != b_nan) return b_nan ? right : left;
  if (!a_nan && a != b) return a < b ? right : left;
  return left.index < right.index ? left : right;
}

template <typename Scalar, int Rows, int Readers>
__global__ void ReduceMax(const Scalar* input, Scalar* values, int64_t* indices,
                          int64_t rows, ReductionLayout layout) {
  __shared__ Candidate<Scalar> partials[Readers][Rows];
  const int column = threadIdx.x;
  const int reader = threadIdx.y;
  for (auto block = int64_t(blockIdx.x) * Rows; block < rows;
       block += int64_t(gridDim.x) * Rows) {
    const auto row = block + column;
    Candidate<Scalar> best{Scalar{}, kNoIndex};
    if (row < rows) {
      const auto offset = layout.Offset(row);
      for (auto pos = int64_t(reader); pos < layout.length; pos += Readers) {
        best = SelectMax(best, {input[offset + pos * layout.reduction_stride], pos});
      }
    }
    partials[reader][column] = best;
    __syncthreads();
    for (int span = Readers / 2; span > 0; span /= 2) {
      if (reader < span) {
        partials[reader][column] =
            SelectMax(partials[reader][column], partials[reader + span][column]);
      }
      __syncthreads();
    }
    if (reader == 0 && row < rows) {
      values[row] = partials[0][column].value;
      indices[row] = partials[0][column].index;
    }
    __syncthreads();
  }
}

template <typename Scalar, int Rows, int Readers>
void LaunchMax(const at::Tensor& input, const at::Tensor& values, const at::Tensor& indices,
               const ReductionLayout& layout, cudaStream_t stream) {
  const int64_t rows = values.numel();
  const auto blocks = std::min<int64_t>(65535, (rows - 1) / Rows + 1);
  ReduceMax<Scalar, Rows, Readers><<<blocks, dim3(Rows, Readers), 0, stream>>>(
      input.const_data_ptr<Scalar>(), values.data_ptr<Scalar>(), indices.data_ptr<int64_t>(),
      rows, layout);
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
    AT_DISPATCH_ALL_TYPES_AND3(at::kBool, at::kHalf, at::kBFloat16,
                               data.scalar_type(), "flagos_nvidia_max_dim", [&] {
      if (layout.reduction_stride == 1) {
        LaunchMax<scalar_t, 4, 32>(data, values, indices, layout, stream);
      } else {
        LaunchMax<scalar_t, 32, 8>(data, values, indices, layout, stream);
      }
    });
    const auto status = cudaGetLastError();
    TORCH_CHECK(status == cudaSuccess, "NVIDIA max.dim launch failed: ", cudaGetErrorString(status));
  }
  if (input.has_names()) {
    at::namedinference::propagate_names_for_reduction(values, input, {dim}, keepdim);
    at::namedinference::propagate_names_for_reduction(indices, input, {dim}, keepdim);
  }
  return {values, indices};
}

}  // namespace flagos::nvidia
