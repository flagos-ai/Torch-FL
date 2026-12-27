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

// Shared mapped-memory primitives for the S600 BPU backend.
//
// These ops are enum/index/copy/scalar/bitwise/reduction helpers that Qwen3's
// prefill/decode/generate loops emit around the big VPU/TAE work. They read
// and write the flagos tensors' host-mapped device memory directly in C++
// (the same way the elementwise runtime materialises broadcast scratch). No
// torch CPU op is dispatched and no tensor is copied to a CPU tensor; matrix,
// mean/softmax/bmm and elementwise compute still go through VPU/TAE kernels.
// The linear-scan reductions (argmax/max/sum/any/all/cumsum) are documented as
// host-side ops for the small shapes Qwen3 uses.

#include <ATen/ATen.h>
#include <ATen/core/Tensor.h>
#include <c10/core/Scalar.h>
#include <c10/core/ScalarType.h>
#include <c10/util/Exception.h>
#include <c10/util/Half.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

#include "s600_elem.h"
#include "s600_native.h"
#include "s600_stream.h"

namespace at {
namespace native {
namespace flagos {
namespace bpu {

namespace elem = ::flagos::bpu::s600::elem;

using at::Tensor;

// Reusable host-mapped fill helper: the generated factory/fill_ kernels bind
// to this instead of re-implementing the dtype switch.
void FillConst(const Tensor& t, const at::Scalar& value) {
  ::flagos::bpu::s600::StreamSync("small_op:fill");
  const int64_t n = t.numel();
  const auto shape = t.sizes().vec();
  const auto eff = elem::EffStrides(t, shape);
  if (elem::IsFloatType(t.scalar_type())) {
    const double v = value.toDouble();
    for (int64_t i = 0; i < n; ++i) {
      elem::WriteD(t, elem::Offset(i, shape, eff), v);
    }
  } else if (elem::IsBoolType(t.scalar_type())) {
    const bool v = value.toBool();
    for (int64_t i = 0; i < n; ++i) {
      elem::WriteB(t, elem::Offset(i, shape, eff), v);
    }
  } else if (elem::IsIntType(t.scalar_type())) {
    const int64_t v = value.toLong();
    for (int64_t i = 0; i < n; ++i) {
      elem::WriteI(t, elem::Offset(i, shape, eff), v);
    }
  } else {
    TORCH_CHECK(false, "s600ops: fill does not support dtype ",
                t.scalar_type());
  }
}

// ---------------------------------------------------------------------------
// embedding / index_select (row gather)
// ---------------------------------------------------------------------------

Tensor TakeRows(const Tensor& table, const Tensor& index, int64_t dim,
                const char* op) {
  elem::CheckDevice(table, op);
  elem::CheckDevice(index, op);
  elem::CheckDtype(table, op);
  TORCH_CHECK(dim == 0, "s600ops: ", op, " only supports dim=0 (got ", dim,
              ")");
  TORCH_CHECK(index.scalar_type() == at::kLong || index.scalar_type() == at::kInt,
              "s600ops: ", op, " expects int64/int32 indices, got ",
              index.scalar_type());
  TORCH_CHECK(table.dim() >= 1, "s600ops: ", op, " table must have >=1 dim");
  const int64_t vocab = table.size(0);
  TORCH_CHECK(vocab > 0, "s600ops: ", op, " empty table (vocab=0)");
  const Tensor table_c = table.is_contiguous() ? table : table.contiguous();
  const int64_t row_elems = table_c.numel() / vocab;
  const size_t row_bytes =
      static_cast<size_t>(row_elems) * static_cast<size_t>(table_c.element_size());
  std::vector<int64_t> out_shape = index.sizes().vec();
  for (int64_t i = 1; i < table_c.dim(); ++i) out_shape.push_back(table_c.size(i));
  Tensor out = at::empty(out_shape, table_c.options());
  const int64_t n = index.numel();
  if (n == 0 || row_bytes == 0) return out;
  const std::vector<int64_t> idx_shape = index.sizes().vec();
  const auto eff = elem::EffStrides(index, idx_shape);
  const char* src = static_cast<const char*>(table_c.const_data_ptr());
  char* dst = static_cast<char*>(out.data_ptr());
  for (int64_t i = 0; i < n; ++i) {
    const int64_t off = elem::Offset(i, idx_shape, eff);
    const int64_t row = elem::ReadI(index, off);
    TORCH_CHECK(row >= 0 && row < vocab, "s600ops: ", op, " index ", row,
                " out of range [0, ", vocab, ")");
    std::memcpy(dst + static_cast<size_t>(i) * row_bytes,
                src + static_cast<size_t>(row) * row_bytes, row_bytes);
  }
  return out;
}

// ---------------------------------------------------------------------------
// factories / constants
// ---------------------------------------------------------------------------

Tensor MakeArange(const at::Scalar& start, const at::Scalar& end,
                  const at::Scalar& step,
                  std::optional<at::ScalarType> dtype,
                  std::optional<at::Layout> layout,
                  std::optional<at::Device> device,
                  std::optional<bool> pin_memory, const char* op) {
  ::flagos::bpu::s600::StreamSync("small_op:arange");
  const bool any_float = start.isFloatingPoint() || end.isFloatingPoint() ||
                         step.isFloatingPoint();
  const at::ScalarType dt =
      dtype.has_value() ? *dtype : (any_float ? at::kFloat : at::kLong);
  TORCH_CHECK(dt == at::kLong || dt == at::kInt || dt == at::kShort ||
                  dt == at::kFloat || dt == at::kHalf || dt == at::kDouble,
              "s600ops: ", op, " does not support dtype ", dt);
  TORCH_CHECK(!layout.has_value() || *layout == at::kStrided, "s600ops: ", op,
              " only supports strided layout");
  at::Device dev = device.has_value() ? *device : at::Device(at::kPrivateUse1);
  TORCH_CHECK(dev.is_privateuseone(), "s600ops: ", op,
              " expects device=flagos, got ", dev);
  auto opts = at::TensorOptions().dtype(dt).device(dev);
  const bool integral_out = elem::IsIntType(dt) || dt == at::kBool;
  const bool all_int_scalars = start.isIntegral(false) &&
                               end.isIntegral(false) && step.isIntegral(false);
  if (integral_out && all_int_scalars) {
    const int64_t s0 = start.toLong();
    const int64_t e0 = end.toLong();
    const int64_t st0 = step.toLong();
    TORCH_CHECK(st0 != 0, "s600ops: ", op, " step must be nonzero");
    int64_t n = 0;
    const int64_t diff = e0 - s0;
    if (diff != 0 && ((diff > 0) == (st0 > 0))) {
      const int64_t ast = st0 > 0 ? st0 : -st0;
      const int64_t adiff = diff > 0 ? diff : -diff;
      n = (adiff + ast - 1) / ast;
    }
    Tensor out = at::empty({n}, opts);
    for (int64_t i = 0; i < n; ++i) elem::WriteI(out, i, s0 + i * st0);
    return out;
  }
  const double s0 = start.toDouble();
  const double e0 = end.toDouble();
  const double st0 = step.toDouble();
  TORCH_CHECK(st0 != 0.0, "s600ops: ", op, " step must be nonzero");
  const double span = (e0 - s0) / st0;
  const int64_t n = span <= 0.0 ? 0 : static_cast<int64_t>(std::ceil(span - 1e-12));
  Tensor out = at::empty({n}, opts);
  for (int64_t i = 0; i < n; ++i) {
    const double v = s0 + static_cast<double>(i) * st0;
    if (integral_out) {
      elem::WriteI(out, i, static_cast<int64_t>(v));
    } else {
      elem::WriteD(out, i, v);
    }
  }
  return out;
}

Tensor CompareTensorImpl(const Tensor& self, const Tensor& other, int mode,
                         const char* op) {
  ::flagos::bpu::s600::StreamSync("small_op:compare_tensor");
  elem::CheckDevice(self, op);
  elem::CheckDevice(other, op);
  elem::CheckDtype(self, op);
  elem::CheckDtype(other, op);
  const auto out_shape = elem::BroadcastShape({&self, &other});
  const Tensor& dev_ref = self.device().is_privateuseone() ? self : other;
  Tensor out = at::empty(out_shape,
                         dev_ref.options().dtype(at::kBool));
  const int64_t n = out.numel();
  if (n == 0) return out;
  const auto es = elem::EffStrides(self, out_shape);
  const auto eo = elem::EffStrides(other, out_shape);
  const bool flt = elem::IsFloatType(self.scalar_type()) ||
                   elem::IsFloatType(other.scalar_type());
  for (int64_t i = 0; i < n; ++i) {
    const int64_t os = elem::Offset(i, out_shape, es);
    const int64_t oo = elem::Offset(i, out_shape, eo);
    bool r;
    if (flt) {
      const double a = elem::ReadD(self, os);
      const double b = elem::ReadD(other, oo);
      r = mode == 0 ? a <= b : mode == 1 ? a < b : mode == 2 ? a == b : a != b;
    } else {
      const int64_t a = elem::ReadI(self, os);
      const int64_t b = elem::ReadI(other, oo);
      r = mode == 0 ? a <= b : mode == 1 ? a < b : mode == 2 ? a == b : a != b;
    }
    elem::WriteB(out, i, r);
  }
  return out;
}

Tensor CompareScalarImpl(const Tensor& self, const at::Scalar& other, int mode,
                         const char* op) {
  ::flagos::bpu::s600::StreamSync("small_op:compare_scalar");
  elem::CheckDevice(self, op);
  elem::CheckDtype(self, op);
  Tensor out = at::empty(self.sizes(), self.options().dtype(at::kBool));
  const int64_t n = self.numel();
  if (n == 0) return out;
  const auto es = elem::EffStrides(self, self.sizes().vec());
  const bool flt = elem::IsFloatType(self.scalar_type());
  for (int64_t i = 0; i < n; ++i) {
    const int64_t os = elem::Offset(i, self.sizes().vec(), es);
    bool r;
    if (flt) {
      const double a = elem::ReadD(self, os);
      const double b = other.toDouble();
      r = mode == 0 ? a <= b : mode == 1 ? a < b : mode == 2 ? a == b : a != b;
    } else {
      const int64_t a = elem::ReadI(self, os);
      const int64_t b = other.toLong();
      r = mode == 0 ? a <= b : mode == 1 ? a < b : mode == 2 ? a == b : a != b;
    }
    elem::WriteB(out, i, r);
  }
  return out;
}

Tensor AnyAllImpl(const Tensor& self, std::optional<int64_t> dim, bool keepdim,
                  bool is_any, const char* op) {
  ::flagos::bpu::s600::StreamSync("small_op:any_all");
  elem::CheckDevice(self, op);
  elem::CheckDtype(self, op);
  const Tensor src = self.is_contiguous() ? self : self.contiguous();
  std::vector<int64_t> out_shape;
  bool reduce_all = !dim.has_value();
  int64_t d = -1;
  if (!reduce_all) {
    d = elem::NormalizeDim(*dim, src.dim(), op);
    if (keepdim) {
      out_shape = src.sizes().vec();
      out_shape[static_cast<size_t>(d)] = 1;
    } else {
      for (int64_t i = 0; i < src.dim(); ++i) {
        if (i != d) out_shape.push_back(src.size(i));
      }
    }
  }
  Tensor out = at::empty(out_shape, src.options().dtype(at::kBool));
  const int64_t n_out = out.numel();
  const int64_t n_in = src.numel();
  const bool init = !is_any;
  for (int64_t i = 0; i < n_out; ++i) elem::WriteB(out, i, init);
  if (n_in == 0) return out;
  const auto in_shape = src.sizes().vec();
  std::vector<int64_t> coords(in_shape.size(), 0);
  for (int64_t i = 0; i < n_in; ++i) {
    const bool v = elem::ReadB(src, i);
    int64_t oi = 0;
    if (reduce_all) {
      oi = 0;
    } else if (keepdim) {
      for (size_t k = 0; k < in_shape.size(); ++k) {
        if (static_cast<int64_t>(k) == d) continue;
        const int64_t sz = out_shape[k];
        oi = oi * sz + (sz == 1 ? 0 : coords[k]);
      }
    } else {
      int64_t od = 0;
      for (size_t k = 0; k < in_shape.size(); ++k) {
        if (static_cast<int64_t>(k) == d) continue;
        const int64_t sz = out_shape[static_cast<size_t>(od)];
        oi = oi * sz + (sz == 1 ? 0 : coords[k]);
        ++od;
      }
    }
    const bool cur = elem::ReadB(out, oi);
    elem::WriteB(out, oi, is_any ? (cur || v) : (cur && v));
    // advance coordinates
    for (size_t k = in_shape.size(); k-- > 0;) {
      if (++coords[k] < in_shape[k]) break;
      coords[k] = 0;
    }
  }
  return out;
}

Tensor BitwiseTensorImpl(const Tensor& self, const Tensor& other, int mode,
                         const char* op) {
  ::flagos::bpu::s600::StreamSync("small_op:bitwise_tensor");
  elem::CheckDevice(self, op);
  elem::CheckDevice(other, op);
  TORCH_CHECK((elem::IsIntType(self.scalar_type()) ||
               elem::IsBoolType(self.scalar_type())) &&
                  (elem::IsIntType(other.scalar_type()) ||
                   elem::IsBoolType(other.scalar_type())),
              "s600ops: ", op, " expects integer/bool operands, got ",
              self.scalar_type(), " and ", other.scalar_type());
  const Tensor& dev_ref =
      self.device().is_privateuseone() ? self : other;
  const at::ScalarType out_dtype =
      c10::promoteTypes(self.scalar_type(), other.scalar_type());
  const auto out_shape = elem::BroadcastShape({&self, &other});
  Tensor out = at::empty(out_shape, dev_ref.options().dtype(out_dtype));
  const int64_t n = out.numel();
  if (n == 0) return out;
  const auto es = elem::EffStrides(self, out_shape);
  const auto eo = elem::EffStrides(other, out_shape);
  const bool out_bool = out_dtype == at::kBool;
  for (int64_t i = 0; i < n; ++i) {
    const int64_t os = elem::Offset(i, out_shape, es);
    const int64_t oo = elem::Offset(i, out_shape, eo);
    if (out_bool) {
      const bool a = elem::ReadB(self, os);
      const bool b = elem::ReadB(other, oo);
      elem::WriteB(out, i, mode == 0 ? (a | b) : (a & b));
    } else {
      // Mixed int/bool (or int widths): bool reads as 0/1, then bitwise in
      // the promoted integer type (torch: int64 & bool -> int64).
      const int64_t a = elem::ReadI(self, os);
      const int64_t b = elem::ReadI(other, oo);
      elem::WriteI(out, i, mode == 0 ? (a | b) : (a & b));
    }
  }
  return out;
}

// Shared by argmax, max and max.dim. The generated caller chooses the
// reduction geometry and allocates only the requested output tensors.
void SelectMaxima(const Tensor& src, int64_t outer, int64_t width,
                  int64_t inner, Tensor* values, Tensor* indices) {
  const int64_t n = src.numel();
  if (n == 0) return;
  const bool flt = elem::IsFloatType(src.scalar_type());
  const void* data = src.const_data_ptr();
  const auto st = src.scalar_type();
  // Reading flag-0 (uncached) device memory element by element is ~85 ns per
  // f32; stage large contiguous inputs through a cacheable buffer first.
  std::vector<uint8_t> staged;
  if (n > 1024 &&
      (st == at::kFloat || st == at::kHalf || st == at::kLong ||
       st == at::kInt)) {
    staged.resize(static_cast<size_t>(n) *
                  static_cast<size_t>(src.element_size()));
    std::memcpy(staged.data(), data, staged.size());
    data = staged.data();
  }
  auto better = [&](int64_t ia, int64_t ib) -> bool {
    switch (st) {
      case at::kFloat:
        return static_cast<const float*>(data)[ia] >
               static_cast<const float*>(data)[ib];
      case at::kHalf:
        return static_cast<const c10::Half*>(data)[ia] >
               static_cast<const c10::Half*>(data)[ib];
      case at::kLong:
        return static_cast<const int64_t*>(data)[ia] >
               static_cast<const int64_t*>(data)[ib];
      case at::kInt:
        return static_cast<const int32_t*>(data)[ia] >
               static_cast<const int32_t*>(data)[ib];
      default:
        return flt ? elem::ReadD(src, ia) > elem::ReadD(src, ib)
                   : elem::ReadI(src, ia) > elem::ReadI(src, ib);
    }
  };
  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t k = 0; k < inner; ++k) {
      int64_t best_idx = o * width * inner + k;
      int64_t best = 0;
      for (int64_t j = 1; j < width; ++j) {
        const int64_t idx = (o * width + j) * inner + k;
        if (better(idx, best_idx)) {
          best_idx = idx;
          best = j;
        }
      }
      const int64_t oi = o * inner + k;
      if (values) elem::CopyElem(*values, oi, src, best_idx);
      if (indices) elem::WriteI(*indices, oi, best);
    }
  }
}

}  // namespace bpu

}  // namespace flagos
}  // namespace native
}  // namespace at
