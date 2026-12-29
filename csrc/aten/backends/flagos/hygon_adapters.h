// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "hygon_primitives.h"
#include "../../index_bounds.h"

#include <ATen/WrapDimUtils.h>
#include <ATen/ops/empty.h>
#include <c10/core/DeviceGuard.h>
#include <flagos.h>

#include <algorithm>
#include <limits>
#include <optional>
#include <tuple>

namespace at::native::flagos::hygon {

inline void CheckLaunch(int status, const char* operation) {
  TORCH_CHECK(status == 0, "DTK ", operation, " failed with HIP status ", status);
}

inline std::tuple<at::Tensor, at::Tensor> SortVector(
    const at::Tensor& self, int64_t dim, bool descending) {
  at::maybe_wrap_dim(dim, self.dim());
  const c10::DeviceGuard guard(self.device());
  auto values = at::empty(self.sizes(), self.options());
  auto indices = at::empty(self.sizes(), self.options());
  if (self.numel() != 0) {
    const auto stream = ::GetCurrentStreamForDevice(self.device().index());
    size_t bytes = 0;
    const auto sort = [&](void* scratch) {
      CheckLaunch(SortPairs(scratch, bytes, self.const_data_ptr<int64_t>(),
                            values.data_ptr<int64_t>(), indices.data_ptr<int64_t>(),
                            static_cast<int>(self.numel()), descending, stream),
                  "radix_sort_pairs");
    };
    sort(nullptr);
    auto scratch = at::empty({static_cast<int64_t>(std::max<size_t>(1, bytes))},
                             self.options().dtype(at::kByte));
    sort(scratch.data_ptr());
  }
  return {values, indices};
}

template <typename Launch>
inline void WithScratch(const at::Tensor& input, Launch launch) {
  size_t bytes = 0;
  launch(nullptr, bytes);
  auto scratch = at::empty({static_cast<int64_t>(std::max<size_t>(1, bytes))},
                           input.options().dtype(at::kByte));
  launch(scratch.data_ptr(), bytes);
}

inline void ScanVector(const at::Tensor& input, at::Tensor& output) {
  if (!input.numel()) return;
  const c10::DeviceGuard guard(input.device());
  const auto stream = ::GetCurrentStreamForDevice(input.device().index());
  WithScratch(input, [&](void* scratch, size_t& bytes) {
    CheckLaunch(PrefixSum(scratch, bytes, input.const_data_ptr<int64_t>(),
                          output.data_ptr<int64_t>(), static_cast<int>(input.numel()), stream),
                "inclusive_scan");
  });
}

inline at::Tensor NonzeroVector(const at::Tensor& mask) {
  const c10::DeviceGuard guard(mask.device());
  const auto stream = ::GetCurrentStreamForDevice(mask.device().index());
  auto buffer = at::empty({mask.numel() + 1}, mask.options().dtype(at::kLong));
  auto* data = buffer.data_ptr<int64_t>();
  int64_t length = 0;
  WithScratch(mask, [&](void* scratch, size_t& bytes) {
    CheckLaunch(SelectIndices(scratch, bytes, mask.const_data_ptr<bool>(), data,
                              data + mask.numel(), static_cast<int>(mask.numel()), &length,
                              stream), "select");
  });
  return buffer.as_strided({length, 1}, {1, length});
}

inline at::Tensor RepeatVector(const at::Tensor& counts, std::optional<int64_t> expected) {
  const c10::DeviceGuard guard(counts.device());
  const auto n = counts.numel();
  if (!n) return at::empty({0}, counts.options());
  const auto stream = ::GetCurrentStreamForDevice(counts.device().index());
  auto prefix = at::empty({n + 1}, counts.options());
  int64_t status = 0;
  WithScratch(counts, [&](void* scratch, size_t& bytes) {
    CheckLaunch(ScanRepeats(scratch, bytes, counts.const_data_ptr<int64_t>(),
                            prefix.data_ptr<int64_t>(), static_cast<int>(n),
                            expected.has_value(), expected.value_or(0), &status, stream),
                "repeat_interleave scan");
  });
  TORCH_CHECK(status != -1, "repeats can not be negative");
  TORCH_CHECK(status != -2, "repeat_interleave output size overflow");
  TORCH_CHECK(status != -3, "allocated size does not match required size");
  auto result = at::empty({expected.value_or(status)}, counts.options());
  if (result.numel()) {
    CheckLaunch(ExpandRepeats(prefix.const_data_ptr<int64_t>(), result.data_ptr<int64_t>(),
                              static_cast<int>(n), stream), "repeat_interleave expand");
  }
  return result;
}

inline at::Tensor DoubleSoftmax(const at::Tensor& input, int64_t dim) {
  const auto axis = at::maybe_wrap_dim(dim, input.dim());
  const c10::DeviceGuard guard(input.device());
  if (input.numel() == 0) return at::empty(input.sizes(), input.options());
  const auto width = input.dim() ? input.size(axis) : 1;
  const auto rows = input.numel() / width;
  if (rows > std::numeric_limits<int>::max()) return {};
  // A contiguous singleton axis can have an arbitrary stride.
  const auto inner = width > 1 ? input.stride(axis) : 1;
  auto result = at::empty(input.sizes(), input.options());
  CheckLaunch(Softmax(input.const_data_ptr<double>(), result.data_ptr<double>(),
                      static_cast<int>(rows), width, inner,
                      ::GetCurrentStreamForDevice(input.device().index())), "softmax");
  return result;
}

inline at::Tensor TryScatterBins(const at::Tensor& self, int64_t dim, const at::Tensor& index,
                                 const at::Tensor& src, c10::string_view reduce, bool include_self) {
  if (self.scalar_type() != at::kDouble || src.scalar_type() != at::kDouble ||
      index.scalar_type() != at::kLong || self.dim() != 1 || self.numel() > 64 ||
      src.dim() != 1 || index.dim() != 1 || src.numel() < index.numel() ||
      src.device() != self.device() || index.device() != self.device() ||
      !self.is_contiguous() || !src.is_contiguous() || !index.is_contiguous()) {
    return {};
  }
  Reduction op;
  if (reduce == "amax") op = Reduction::Max;
  else if (reduce == "amin") op = Reduction::Min;
  else if (reduce == "sum") op = Reduction::Sum;
  else return {};

  at::maybe_wrap_dim(dim, self.dim());
  const c10::DeviceGuard guard(self.device());
  if (!index.numel()) return self.clone();
  const auto [lo, hi] = at::aminmax(index);
  const auto [first, last] = ReadIndexBounds(lo, hi);
  TORCH_CHECK(first >= 0 && last < self.numel(), "index ", first < 0 ? first : last,
              " is out of bounds for dimension 0 with size ", self.numel());

  auto result = at::empty(self.sizes(), self.options());
  CheckLaunch(Scatter(self.const_data_ptr<double>(), index.const_data_ptr<int64_t>(),
                      src.const_data_ptr<double>(), result.data_ptr<double>(),
                      static_cast<int>(self.numel()), index.numel(), op, include_self,
                      ::GetCurrentStreamForDevice(self.device().index())), "scatter_reduce");
  return result;
}

}  // namespace at::native::flagos::hygon
