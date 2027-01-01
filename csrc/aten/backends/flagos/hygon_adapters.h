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

inline at::Tensor CheckedIndex(const at::Tensor& src, const at::Tensor& index, bool wrap) {
  const c10::DeviceGuard guard(src.device());
  const auto size = index.numel();
  TORCH_CHECK_INDEX(!size || src.numel(), "index is out of bounds for dimension with size 0");
  auto result = at::empty({size}, src.options());
  if (!size) return result;
  auto error = at::empty({}, src.options().dtype(at::kInt));
  int position = 0;
  CheckLaunch(GatherVector(src.const_data_ptr<int64_t>(), src.numel(), src.stride(0),
                           index.const_data_ptr<int64_t>(), index.stride(0), static_cast<int>(size),
                           wrap, result.data_ptr<int64_t>(), error.data_ptr<int>(), &position,
                           ::GetCurrentStreamForDevice(src.device().index())), "checked gather");
  if (position) {
    const auto value = index.select(0, position - 1).item<int64_t>();
    TORCH_CHECK_INDEX(false, "index ", value, " is out of bounds for dimension 0 with size ",
                      src.numel());
  }
  return result;
}

inline bool SmallVector(const at::Tensor& x, at::ScalarType dtype = at::kLong) {
  return x.device().is_privateuseone() && x.scalar_type() == dtype && x.dim() == 1 &&
      x.is_contiguous() && !x.is_neg() && x.numel() > 0 && x.numel() <= 1024 * 1024;
}

inline at::Tensor VectorReduce(const at::Tensor& input, bool minimum = false) {
  const c10::DeviceGuard guard(input.device());
  auto result = at::empty({}, input.options());
  const auto stream = ::GetCurrentStreamForDevice(input.device().index());
  const int size = static_cast<int>(input.numel());
  WithScratch(input, [&](void* scratch, size_t& bytes) {
    if (input.scalar_type() == at::kBool) {
      CheckLaunch(ReduceAny(scratch, bytes, input.const_data_ptr<bool>(),
                            result.data_ptr<bool>(), size, stream), "any");
    } else {
      CheckLaunch(ReduceLong(scratch, bytes, input.const_data_ptr<int64_t>(),
                             result.data_ptr<int64_t>(), size, minimum, stream), "min/max");
    }
  });
  return result;
}

inline at::Tensor Different(const at::Tensor& lhs, const at::Tensor& rhs) {
  const c10::DeviceGuard guard(lhs.device());
  auto result = at::empty(lhs.sizes(), lhs.options().dtype(at::kBool));
  CheckLaunch(CompareLong(lhs.const_data_ptr<int64_t>(), rhs.const_data_ptr<int64_t>(),
                          result.data_ptr<bool>(), static_cast<int>(lhs.numel()),
                          ::GetCurrentStreamForDevice(lhs.device().index())), "ne");
  return result;
}

inline at::Tensor& ZeroVector(at::Tensor& x) {
  const c10::DeviceGuard guard(x.device());
  CheckLaunch(ClearLong(x.data_ptr<int64_t>(), static_cast<int>(x.numel()),
                        ::GetCurrentStreamForDevice(x.device().index())), "zero_");
  return x;
}

enum class Factory { Range, Zeros, Ones };

inline at::Tensor MakeVector(int64_t length, c10::Device device, Factory op) {
  const c10::DeviceGuard guard(device);
  auto result = at::empty({length}, at::TensorOptions().device(device).dtype(at::kLong));
  if (op == Factory::Zeros) {
    ZeroVector(result);
  } else {
    CheckLaunch(LongSequence(result.data_ptr<int64_t>(), static_cast<int>(length),
                             op == Factory::Ones, ::GetCurrentStreamForDevice(result.device().index())),
                "vector factory");
  }
  return result;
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

inline at::Tensor CompactVector(const at::Tensor& mask, const at::Tensor* source = nullptr) {
  const c10::DeviceGuard guard(mask.device());
  const auto stream = ::GetCurrentStreamForDevice(mask.device().index());
  auto buffer = at::empty({mask.numel() + 1}, mask.options().dtype(at::kLong));
  auto* data = buffer.data_ptr<int64_t>();
  int64_t length = 0;
  WithScratch(mask, [&](void* scratch, size_t& bytes) {
    CheckLaunch(SelectVector(scratch, bytes, mask.const_data_ptr<bool>(),
                              source ? source->const_data_ptr<int64_t>() : nullptr, data,
                              data + mask.numel(), static_cast<int>(mask.numel()), &length,
                              stream), "select");
  });
  if (source) return buffer.as_strided({length}, {1});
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
