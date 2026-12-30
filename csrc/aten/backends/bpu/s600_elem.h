// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Small element-access / broadcast helpers shared by the native S600 kernels.
//
// Device memory is host-mapped (hb_bpu_mem_alloc), so these kernels read and
// write tensor storage directly. This is not a torch CPU fallback: the loops
// run in this library over flagos tensors, without dispatching another aten
// op and without crossing to a CPU tensor. Matrix / reduce / softmax work
// still uses VPU/TAE kernels; these helpers are for the small enum/index/
// scalar/bitwise/copy ops where a VPU program would be pure overhead.


#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/Scalar.h>
#include <c10/util/Exception.h>
#include <c10/util/Half.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace flagos {
namespace bpu {
namespace s600 {
namespace elem {

inline bool IsFloatType(at::ScalarType t) {
  return t == at::kFloat || t == at::kHalf || t == at::kDouble;
}

inline bool IsIntType(at::ScalarType t) {
  return c10::isIntegralType(t, /*includeBool=*/false);
}

inline bool IsBoolType(at::ScalarType t) { return t == at::kBool; }

inline bool IsSupportedNumeric(at::ScalarType t) {
  return IsFloatType(t) || IsIntType(t) || IsBoolType(t);
}

inline int64_t Product(const std::vector<int64_t>& shape, size_t begin = 0) {
  int64_t n = 1;
  for (size_t i = begin; i < shape.size(); ++i) n *= shape[i];
  return n;
}

inline int64_t Product(at::IntArrayRef shape) {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

inline int64_t NormalizeDim(int64_t dim, int64_t ndim, const char* op) {
  TORCH_CHECK(ndim > 0, "s600ops: ", op, " expects a tensor with at least 1 dim");
  const int64_t d = dim < 0 ? dim + ndim : dim;
  TORCH_CHECK(d >= 0 && d < ndim, "s600ops: ", op, " dim ", dim,
              " out of range for rank ", ndim);
  return d;
}

inline std::vector<int64_t> ShapeOf(const at::Tensor& t) {
  return t.sizes().vec();
}

inline std::vector<int64_t> BroadcastShape(
    std::initializer_list<const at::Tensor*> operands) {
  std::vector<int64_t> out;
  for (const at::Tensor* t : operands) {
    if (t == nullptr || !t->defined()) continue;
    const auto sizes = t->sizes();
    const size_t ndim = std::max(out.size(), sizes.size());
    std::vector<int64_t> next(ndim, 1);
    for (size_t i = 0; i < ndim; ++i) {
      const int64_t a =
          i < ndim - out.size() ? 1 : out[i - (ndim - out.size())];
      const int64_t b =
          i < ndim - sizes.size() ? 1 : sizes[i - (ndim - sizes.size())];
      TORCH_CHECK(a == b || a == 1 || b == 1,
                  "s600ops: shapes cannot be broadcast: ", out, " and ",
                  sizes.vec());
      next[i] = a == 1 ? b : a;
    }
    out = next;
  }
  return out;
}

// Element strides of `t` broadcast to `out_shape`. A 0-dim/1-element tensor
// has all-zero effective strides, so its single element is read for every
// output lane (this also makes a CPU 0-dim scalar work).
inline std::vector<int64_t> EffStrides(const at::Tensor& t,
                                       const std::vector<int64_t>& out_shape) {
  std::vector<int64_t> eff(out_shape.size(), 0);
  if (t.numel() == 1) return eff;
  const int64_t lead =
      static_cast<int64_t>(out_shape.size()) - static_cast<int64_t>(t.dim());
  for (int64_t i = 0; i < t.dim(); ++i) {
    if (t.size(i) != 1) eff[static_cast<size_t>(lead + i)] = t.stride(i);
  }
  return eff;
}

inline int64_t Offset(int64_t linear, const std::vector<int64_t>& out_shape,
                      const std::vector<int64_t>& eff) {
  int64_t off = 0;
  for (size_t d = out_shape.size(); d-- > 0;) {
    const int64_t idx = linear % out_shape[d];
    linear /= out_shape[d];
    off += idx * eff[d];
  }
  return off;
}

inline void CheckDevice(const at::Tensor& t, const char* op) {
  TORCH_CHECK(t.defined(), "s600ops: ", op, " received an undefined tensor");
  TORCH_CHECK(t.device().is_privateuseone() ||
                  (t.device().is_cpu() && t.numel() <= 1),
              "s600ops: ", op, " expects flagos tensors (got ", t.device(),
              "); a CPU tensor may only be a 0-dim scalar");
}

inline void CheckDtype(const at::Tensor& t, const char* op) {
  TORCH_CHECK(IsSupportedNumeric(t.scalar_type()), "s600ops: ", op,
              " does not support dtype ", t.scalar_type(),
              " (supported: float32, float16, int64, int32, bool)");
}

inline double ReadD(const at::Tensor& t, int64_t off) {
  const void* p = t.const_data_ptr();
  switch (t.scalar_type()) {
    case at::kFloat:
      return static_cast<double>(static_cast<const float*>(p)[off]);
    case at::kHalf:
      return static_cast<double>(static_cast<const c10::Half*>(p)[off]);
    case at::kDouble:
      return static_cast<const double*>(p)[off];
    case at::kLong:
      return static_cast<double>(static_cast<const int64_t*>(p)[off]);
    case at::kInt:
      return static_cast<double>(static_cast<const int32_t*>(p)[off]);
    case at::kShort:
      return static_cast<double>(static_cast<const int16_t*>(p)[off]);
    case at::kChar:
      return static_cast<double>(static_cast<const int8_t*>(p)[off]);
    case at::kByte:
      return static_cast<double>(static_cast<const uint8_t*>(p)[off]);
    case at::kBool:
      return static_cast<const uint8_t*>(p)[off] != 0 ? 1.0 : 0.0;
    default:
      TORCH_CHECK(false, "s600ops: cannot read dtype ", t.scalar_type());
  }
}

inline int64_t ReadI(const at::Tensor& t, int64_t off) {
  const void* p = t.const_data_ptr();
  switch (t.scalar_type()) {
    case at::kLong:
      return static_cast<const int64_t*>(p)[off];
    case at::kInt:
      return static_cast<const int32_t*>(p)[off];
    case at::kShort:
      return static_cast<const int16_t*>(p)[off];
    case at::kChar:
      return static_cast<const int8_t*>(p)[off];
    case at::kByte:
      return static_cast<const uint8_t*>(p)[off];
    case at::kBool:
      return static_cast<const uint8_t*>(p)[off] != 0 ? 1 : 0;
    case at::kFloat:
      return static_cast<int64_t>(static_cast<const float*>(p)[off]);
    case at::kHalf:
      return static_cast<int64_t>(static_cast<const c10::Half*>(p)[off]);
    case at::kDouble:
      return static_cast<int64_t>(static_cast<const double*>(p)[off]);
    default:
      TORCH_CHECK(false, "s600ops: cannot read dtype ", t.scalar_type());
  }
}

inline bool ReadB(const at::Tensor& t, int64_t off) {
  if (t.scalar_type() == at::kBool) {
    return static_cast<const uint8_t*>(t.const_data_ptr())[off] != 0;
  }
  if (IsFloatType(t.scalar_type())) {
    return ReadD(t, off) != 0.0;
  }
  return ReadI(t, off) != 0;
}

inline void WriteD(const at::Tensor& t, int64_t off, double v) {
  void* p = t.data_ptr();
  switch (t.scalar_type()) {
    case at::kFloat:
      static_cast<float*>(p)[off] = static_cast<float>(v);
      return;
    case at::kHalf:
      static_cast<c10::Half*>(p)[off] =
          static_cast<c10::Half>(static_cast<float>(v));
      return;
    case at::kDouble:
      static_cast<double*>(p)[off] = v;
      return;
    case at::kLong:
      static_cast<int64_t*>(p)[off] = static_cast<int64_t>(v);
      return;
    case at::kInt:
      static_cast<int32_t*>(p)[off] = static_cast<int32_t>(v);
      return;
    case at::kShort:
      static_cast<int16_t*>(p)[off] = static_cast<int16_t>(v);
      return;
    case at::kChar:
      static_cast<int8_t*>(p)[off] = static_cast<int8_t>(v);
      return;
    case at::kByte:
      static_cast<uint8_t*>(p)[off] = static_cast<uint8_t>(v);
      return;
    case at::kBool:
      static_cast<uint8_t*>(p)[off] = v != 0.0 ? 1 : 0;
      return;
    default:
      TORCH_CHECK(false, "s600ops: cannot write dtype ", t.scalar_type());
  }
}

inline void WriteI(const at::Tensor& t, int64_t off, int64_t v) {
  switch (t.scalar_type()) {
    case at::kLong:
      static_cast<int64_t*>(t.data_ptr())[off] = v;
      return;
    case at::kInt:
      static_cast<int32_t*>(t.data_ptr())[off] = static_cast<int32_t>(v);
      return;
    case at::kShort:
      static_cast<int16_t*>(t.data_ptr())[off] = static_cast<int16_t>(v);
      return;
    case at::kChar:
      static_cast<int8_t*>(t.data_ptr())[off] = static_cast<int8_t>(v);
      return;
    case at::kByte:
      static_cast<uint8_t*>(t.data_ptr())[off] = static_cast<uint8_t>(v);
      return;
    case at::kBool:
      static_cast<uint8_t*>(t.data_ptr())[off] = v != 0 ? 1 : 0;
      return;
    default:
      WriteD(t, off, static_cast<double>(v));
      return;
  }
}

inline void WriteB(const at::Tensor& t, int64_t off, bool v) {
  if (t.scalar_type() == at::kBool) {
    static_cast<uint8_t*>(t.data_ptr())[off] = v ? 1 : 0;
    return;
  }
  WriteI(t, off, v ? 1 : 0);
}

inline void CopyElem(const at::Tensor& dst, int64_t doff, const at::Tensor& src,
                     int64_t soff) {
  const auto dt = dst.scalar_type();
  if (IsFloatType(dt)) {
    WriteD(dst, doff, ReadD(src, soff));
  } else if (IsBoolType(dt)) {
    WriteB(dst, doff, ReadB(src, soff));
  } else {
    WriteI(dst, doff, ReadI(src, soff));
  }
}

inline void WriteZero(const at::Tensor& t, int64_t off) {
  const auto k = t.scalar_type();
  if (k == at::kFloat || k == at::kHalf || k == at::kDouble) {
    WriteD(t, off, 0.0);
  } else {
    WriteI(t, off, 0);
  }
}

inline at::TensorOptions OptionsOn(const at::Tensor& ref,
                                   at::ScalarType dtype) {
  return ref.options().dtype(dtype);
}

inline at::TensorOptions FactoryOptions(
    std::optional<at::ScalarType> dtype, std::optional<at::Layout> layout,
    std::optional<at::Device> device, std::optional<bool> pin_memory,
    at::ScalarType default_dtype, const char* op) {
  (void)pin_memory;
  TORCH_CHECK(!layout.has_value() || *layout == at::kStrided, "s600ops: ", op,
              " only supports strided layouts");
  at::Device dev = device.has_value() ? *device : at::Device(at::kPrivateUse1);
  TORCH_CHECK(dev.is_privateuseone(), "s600ops: ", op,
              " factory got a non-flagos device ", dev,
              " (dispatch should have selected CPU)");
  return at::TensorOptions().dtype(dtype.value_or(default_dtype)).device(dev);
}

}  // namespace elem
}  // namespace s600
}  // namespace bpu
}  // namespace flagos
