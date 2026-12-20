// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "copy.h"

#include <ATen/ops/_chunk_cat_native.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/split_with_sizes_copy_native.h>
#include <c10/core/DeviceGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <flagos.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace flagos::nvidia {
namespace {

// The communication buffer is a matrix. Each source (or destination for
// split) occupies one interval of columns in every row. Passing the small
// descriptor table by value avoids staging pointers or a second full buffer.
constexpr int kMaxParts = 64;
constexpr int kThreads = 256;
constexpr int kTile = kThreads * 4;

struct Part {
  const void* input;
  void* output;
  int64_t count;
  int64_t width;
  int64_t column;
  int64_t stride;
  int end_block;
};

struct Plan {
  Part parts[kMaxParts];
  int64_t rows;
};
static_assert(sizeof(Plan) + sizeof(int64_t) <= 4096);

template <bool Pack, typename Input, typename Output = Input>
__global__ void CopyRows(Plan plan, int64_t pitch) {
  int i = 0;
  while (blockIdx.x >= plan.parts[i].end_block) ++i;
  const Part part = plan.parts[i];
  const int block = blockIdx.x - (i ? plan.parts[i - 1].end_block : 0);
  const auto* src = static_cast<const Input*>(part.input);
  auto* dst = static_cast<Output*>(part.output);
  for (int64_t row = blockIdx.y; row < plan.rows; row += gridDim.y) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int64_t col = static_cast<int64_t>(block) * kTile + j * kThreads + threadIdx.x;
      if (col >= part.width) continue;
      const int64_t packed = row * pitch + part.column + col;
      const int64_t flat = row * part.width + col;
      if constexpr (!Pack) {
        dst[flat] = src[packed];
      } else if constexpr (std::is_same_v<Input, Output>) {
        dst[packed] = flat < part.count ? src[flat * part.stride] : Input{};
      } else {
        dst[packed] = flat < part.count ? __bfloat162float(src[flat]) : 0.0f;
      }
    }
  }
}

bool CanCopy(const at::Tensor& tensor, const at::Tensor& matrix, bool concatenate = false) {
  return tensor.device() == matrix.device() && tensor.layout() == at::kStrided &&
      !tensor.is_nested() && !tensor.is_conj() && !tensor.is_neg() &&
      !tensor._is_zerotensor() && !tensor.has_names() &&
      (tensor.is_contiguous() || (concatenate && tensor.dim() == 1 && tensor.stride(0) >= 0)) &&
      tensor.numel() > 0 && tensor.numel() <= INT32_MAX;
}

template <bool Pack>
bool TryCopy(const at::Tensor& matrix, at::TensorList parts, at::IntArrayRef sizes,
             bool concatenate = false) {
  if (parts.empty() || parts.size() > kMaxParts || !matrix.is_privateuseone() ||
      matrix.dim() != 2 || !CanCopy(matrix, matrix)) {
    return false;
  }
  const auto dtype = parts.front().scalar_type();
  const bool promote = Pack && dtype == at::kBFloat16 && matrix.scalar_type() == at::kFloat;
  if (!promote && matrix.scalar_type() != dtype) return false;
  // Ordinary cat has already checked that each part has a raw storage
  // width supported by CopyRows. Limit the collective ops to their own types.
  if (!concatenate && dtype != at::kByte && dtype != at::kBFloat16 &&
      dtype != at::kHalf && dtype != at::kFloat) return false;

  Plan plan{};
  const int64_t rows = matrix.size(0);
  plan.rows = rows;
  int64_t pitch = 0;
  const int64_t vector = 16 / matrix.element_size();
  bool aligned = !promote && reinterpret_cast<uintptr_t>(matrix.const_data_ptr()) % 16 == 0;
  for (size_t i = 0; i < parts.size(); ++i) {
    const auto& tensor = parts[i];
    if (!CanCopy(tensor, matrix, concatenate) || tensor.scalar_type() != dtype ||
        tensor.is_alias_of(matrix) || !tensor.dim()) return false;
    if constexpr (!Pack) {
      if (tensor.dim() != 2 || tensor.size(0) != rows || tensor.size(1) != sizes[i])
        return false;
      for (size_t j = 0; j < i; ++j)
        if (parts[j].is_alias_of(tensor)) return false;
    }
    const int64_t width = concatenate ? tensor.numel() / rows :
        ((tensor.size(0) + rows - 1) / rows) * (tensor.numel() / tensor.size(0));
    if (width > matrix.size(1) - pitch) return false;
    const int64_t stride = tensor.is_contiguous() ? 1 : tensor.stride(0);
    aligned &= stride == 1 && reinterpret_cast<uintptr_t>(tensor.const_data_ptr()) % 16 == 0 &&
        width % vector == 0 && tensor.numel() % vector == 0;
    plan.parts[i] = {Pack ? tensor.const_data_ptr() : matrix.const_data_ptr(),
                     Pack ? matrix.mutable_data_ptr() : tensor.mutable_data_ptr(),
                     tensor.numel(), width, pitch, stride, 0};
    pitch += width;
  }
  if (pitch != matrix.size(1)) return false;
  int blocks = 0;
  for (size_t i = 0; i < parts.size(); ++i) {
    auto& part = plan.parts[i];
    if (aligned) {
      part.width /= vector;
      part.column /= vector;
      part.count /= vector;
    }
    blocks += (part.width + kTile - 1) / kTile;
    part.end_block = blocks;
  }
  const c10::DeviceGuard guard(matrix.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(matrix.device().index()));
  const dim3 grid(blocks, std::min<int64_t>(rows, 65535));
  if (aligned) {
    CopyRows<Pack, uint4><<<grid, kThreads, 0, stream>>>(plan, pitch / vector);
  } else if (promote) {
    CopyRows<true, __nv_bfloat16, float><<<grid, kThreads, 0, stream>>>(plan, pitch);
  } else if (matrix.element_size() == 1) {
    CopyRows<Pack, uint8_t><<<grid, kThreads, 0, stream>>>(plan, pitch);
  } else if (matrix.element_size() == 2) {
    CopyRows<Pack, uint16_t><<<grid, kThreads, 0, stream>>>(plan, pitch);
  } else if (matrix.element_size() == 8) {
    CopyRows<Pack, uint64_t><<<grid, kThreads, 0, stream>>>(plan, pitch);
  } else {
    CopyRows<Pack, uint32_t><<<grid, kThreads, 0, stream>>>(plan, pitch);
  }
  const auto status = cudaGetLastError();
  TORCH_CHECK(status == cudaSuccess, "NVIDIA packed copy failed: ", cudaGetErrorString(status));
  return true;
}

void SplitOut(const at::Tensor& self, at::IntArrayRef sizes, int64_t dim, at::TensorList out) {
  if ((dim == 1 || dim == -1) && sizes.size() == out.size() && TryCopy<false>(self, out, sizes))
    return;
  at::native::split_with_sizes_copy_out(self, sizes, dim, out);
}

at::Tensor& ChunkOut(at::TensorList tensors, int64_t dim, int64_t chunks, at::Tensor& out) {
  if (dim == 0 && out.dim() == 2 && out.size(0) == chunks && TryCopy<true>(out, tensors, {}))
    return out;
  return at::native::_chunk_cat_out(tensors, dim, chunks, out);
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("split_with_sizes_copy.out", TORCH_FN(SplitOut));
  m.impl("_chunk_cat.out", TORCH_FN(ChunkOut));
}

}  // namespace

// Each part contributes a dense output interval per prefix, without chunk
// padding. Input vectors can be expanded or have a non-unit step.
at::Tensor TryPackedCat(const at::ITensorListRef& tensors, int64_t dim) {
  if (tensors.size() < 2) return {};
  const auto& first = *tensors.begin();
  if (first.layout() != at::kStrided || first.is_nested()) return {};
  const auto rank = first.dim();
  if (rank != 1 && tensors.size() > kMaxParts) return {};
  const auto dtype = first.scalar_type();
  if (dim < -rank || dim >= rank || !first.is_privateuseone()) return {};
  if (dtype != at::kBool && dtype != at::kByte && dtype != at::kChar &&
      dtype != at::kShort && dtype != at::kInt && dtype != at::kLong &&
      dtype != at::kHalf && dtype != at::kBFloat16 &&
      dtype != at::kFloat && dtype != at::kDouble) return {};
  if (dim < 0) dim += rank;
  auto shape = first.sizes().vec();
  shape[dim] = 0;
  int64_t total = 0;
  std::vector<at::Tensor> parts;
  parts.reserve(tensors.size());
  for (const auto& tensor : tensors) {
    if (tensor.dim() != rank || tensor.scalar_type() != dtype || !CanCopy(tensor, first, true) ||
        tensor.suggest_memory_format() != at::MemoryFormat::Contiguous ||
        tensor.numel() > INT32_MAX - total) return {};
    for (int64_t i = 0; i < rank; ++i)
      if (i != dim && tensor.size(i) != shape[i]) return {};
    shape[dim] += tensor.size(dim);
    total += tensor.numel();
    parts.emplace_back(tensor);
  }
  int64_t rows = 1;
  for (int64_t i = 0; i < dim; ++i) rows *= shape[i];
  auto result = at::empty(shape, first.options());
  if (parts.size() > kMaxParts) {
    // A rank-one list may be much larger than a kernel parameter table.
    // Write disjoint slices of the final tensor without a staging buffer.
    int64_t start = 0;
    for (size_t i = 0; i < parts.size(); i += kMaxParts) {
      const auto group = at::TensorList(parts).slice(i, std::min<size_t>(parts.size() - i, kMaxParts));
      int64_t width = 0;
      for (const auto& part : group) width += part.numel();
      auto matrix = result.narrow(0, start, width).view({1, width});
      if (!TryCopy<true>(matrix, group, {}, true)) return {};
      start += width;
    }
    return result;
  }
  if (!TryCopy<true>(result.view({rows, total / rows}), parts, {}, true)) return {};
  return result;
}

}  // namespace flagos::nvidia
