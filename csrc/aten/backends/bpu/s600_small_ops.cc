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

// Native small-op kernels for the S600 BPU backend.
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
#include <unordered_set>
#include <vector>

#include "s600_elem.h"
#include "s600_runtime.h"
#include "s600_stream.h"

namespace at {
namespace native {
namespace flagos {
namespace {

namespace elem = ::flagos::bpu::s600::elem;

using at::Tensor;

void CopyElem(const Tensor& dst, int64_t doff, const Tensor& src,
              int64_t soff) {
  const auto dt = dst.scalar_type();
  if (elem::IsFloatType(dt)) {
    elem::WriteD(dst, doff, elem::ReadD(src, soff));
  } else if (elem::IsBoolType(dt)) {
    elem::WriteB(dst, doff, elem::ReadB(src, soff));
  } else {
    elem::WriteI(dst, doff, elem::ReadI(src, soff));
  }
}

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
// cat
// ---------------------------------------------------------------------------

}  // namespace

Tensor EmbeddingKernelBpu(const Tensor& weight, const Tensor& indices,
                          int64_t padding_idx, bool scale_grad_by_freq,
                          bool sparse) {
  ::flagos::bpu::s600::StreamSync("small_op:embedding");
  (void)padding_idx;
  (void)scale_grad_by_freq;
  (void)sparse;
  return TakeRows(weight, indices, 0, "embedding");
}

Tensor IndexSelectKernelBpu(const Tensor& self, int64_t dim,
                            const Tensor& index) {
  ::flagos::bpu::s600::StreamSync("small_op:index_select");
  return TakeRows(self, index, dim, "index_select");
}

Tensor CatKernelBpu(const at::ITensorListRef& tensors, int64_t dim) {
  ::flagos::bpu::s600::StreamSync("small_op:cat");
  std::vector<const Tensor*> all;
  int64_t rank = 0;
  for (const Tensor& t : tensors) {
    elem::CheckDevice(t, "cat");
    elem::CheckDtype(t, "cat");
    all.push_back(&t);
    rank = std::max<int64_t>(rank, t.dim());
  }
  TORCH_CHECK(!all.empty(), "s600ops: cat expects at least one tensor");
  TORCH_CHECK(rank > 0, "s600ops: cat expects tensors with rank >= 1");
  std::vector<const Tensor*> kept;
  for (const Tensor* t : all) {
    // torch.cat ignores a legacy 1-D empty tensor (0,) in a higher-rank cat;
    // Qwen3's prefill KV-cache update does exactly cat([empty(0), (1,8,16,128)]).
    if (t->numel() == 0 && t->dim() < rank) continue;
    kept.push_back(t);
  }
  TORCH_CHECK(!kept.empty(), "s600ops: cat has no non-skipped tensor");
  const int64_t d = elem::NormalizeDim(dim, rank, "cat");
  const auto dtype = kept[0]->scalar_type();
  const auto device = kept[0]->device();
  for (const Tensor* t : kept) {
    TORCH_CHECK(t->scalar_type() == dtype,
                "s600ops: cat dtype mismatch: ", t->scalar_type(), " vs ",
                dtype);
    TORCH_CHECK(t->device() == device, "s600ops: cat device mismatch");
    TORCH_CHECK(t->dim() == rank, "s600ops: cat rank mismatch: ", t->dim(),
                " vs ", rank);
  }
  std::vector<int64_t> out_shape(rank, 0);
  for (int64_t i = 0; i < rank; ++i) {
    if (i == d) {
      int64_t sum = 0;
      for (const Tensor* t : kept) sum += t->size(i);
      out_shape[i] = sum;
    } else {
      out_shape[i] = kept[0]->size(i);
      for (const Tensor* t : kept) {
        TORCH_CHECK(t->size(i) == out_shape[i], "s600ops: cat size mismatch at dim ",
                    i, ": ", t->size(i), " vs ", out_shape[i]);
      }
    }
  }
  Tensor out = at::empty(out_shape, kept[0]->options());
  if (out.numel() == 0) return out;
  std::vector<Tensor> holders;
  std::vector<const Tensor*> contig;
  holders.reserve(kept.size());  // keep &holders.back() stable
  contig.reserve(kept.size());
  for (const Tensor* t : kept) {
    if (t->is_contiguous()) {
      contig.push_back(t);
    } else {
      holders.push_back(t->contiguous());
      contig.push_back(&holders.back());
    }
  }
  const int64_t outer = elem::Product(out_shape, 0);
  int64_t prefix = 1;
  for (int64_t i = 0; i < d; ++i) prefix *= out_shape[i];
  int64_t inner = 1;
  for (int64_t i = d + 1; i < rank; ++i) inner *= out_shape[i];
  const size_t esize = static_cast<size_t>(out.element_size());
  char* dst = static_cast<char*>(out.data_ptr());
  const int64_t out_dim = out_shape[d];
  for (int64_t o = 0; o < prefix; ++o) {
    int64_t dim_off = 0;
    for (const Tensor* t : contig) {
      const int64_t tdim = t->size(d);
      const size_t bytes = static_cast<size_t>(tdim * inner) * esize;
      if (bytes > 0) {
        const char* src = static_cast<const char*>(t->const_data_ptr()) +
                          static_cast<size_t>(o * tdim * inner) * esize;
        char* dp = dst + static_cast<size_t>(o * out_dim * inner + dim_off * inner) * esize;
        std::memcpy(dp, src, bytes);
      }
      dim_off += tdim;
    }
  }
  (void)outer;
  return out;
}

// ---------------------------------------------------------------------------
// factories / constants
// ---------------------------------------------------------------------------

namespace {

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

}  // namespace

Tensor ArangeKernelBpu(const at::Scalar& end,
                       std::optional<at::ScalarType> dtype,
                       std::optional<at::Layout> layout,
                       std::optional<at::Device> device,
                       std::optional<bool> pin_memory) {
  return MakeArange(at::Scalar(0), end, at::Scalar(1), dtype, layout, device,
                    pin_memory, "arange");
}

Tensor ArangeStartKernelBpu(const at::Scalar& start, const at::Scalar& end,
                            std::optional<at::ScalarType> dtype,
                            std::optional<at::Layout> layout,
                            std::optional<at::Device> device,
                            std::optional<bool> pin_memory) {
  return MakeArange(start, end, at::Scalar(1), dtype, layout, device,
                    pin_memory, "arange.start");
}

Tensor ArangeStartStepKernelBpu(const at::Scalar& start, const at::Scalar& end,
                                const at::Scalar& step,
                                std::optional<at::ScalarType> dtype,
                                std::optional<at::Layout> layout,
                                std::optional<at::Device> device,
                                std::optional<bool> pin_memory) {
  return MakeArange(start, end, step, dtype, layout, device, pin_memory,
                    "arange.start_step");
}

Tensor OnesKernelBpu(at::IntArrayRef size,
                     std::optional<at::ScalarType> dtype,
                     std::optional<at::Layout> layout,
                     std::optional<at::Device> device,
                     std::optional<bool> pin_memory) {
  ::flagos::bpu::s600::StreamSync("small_op:ones");
  auto opts = elem::FactoryOptions(dtype, layout, device, pin_memory, at::kFloat,
                                   "ones");
  Tensor out = at::empty(size, opts);
  FillConst(out, at::Scalar(1));
  return out;
}

Tensor ZerosKernelBpu(at::IntArrayRef size,
                      std::optional<at::ScalarType> dtype,
                      std::optional<at::Layout> layout,
                      std::optional<at::Device> device,
                      std::optional<bool> pin_memory) {
  ::flagos::bpu::s600::StreamSync("small_op:zeros");
  auto opts = elem::FactoryOptions(dtype, layout, device, pin_memory, at::kFloat,
                                   "zeros");
  Tensor out = at::empty(size, opts);
  FillConst(out, at::Scalar(0));
  return out;
}

Tensor FullKernelBpu(at::IntArrayRef size, const at::Scalar& fill_value,
                     std::optional<at::ScalarType> dtype,
                     std::optional<at::Layout> layout,
                     std::optional<at::Device> device,
                     std::optional<bool> pin_memory) {
  ::flagos::bpu::s600::StreamSync("small_op:full");
  auto opts = elem::FactoryOptions(dtype, layout, device, pin_memory, at::kFloat,
                                   "full");
  Tensor out = at::empty(size, opts);
  FillConst(out, fill_value);
  return out;
}

Tensor ScalarTensorKernelBpu(const at::Scalar& s,
                             std::optional<at::ScalarType> dtype,
                             std::optional<at::Layout> layout,
                             std::optional<at::Device> device,
                             std::optional<bool> pin_memory) {
  ::flagos::bpu::s600::StreamSync("small_op:scalar_tensor");
  auto opts = elem::FactoryOptions(dtype, layout, device, pin_memory, at::kFloat,
                                   "scalar_tensor");
  Tensor out = at::empty({}, opts);
  FillConst(out, s);
  return out;
}

Tensor LiftFreshKernelBpu(const Tensor& self) { return self; }

Tensor& FillInplaceScalarKernelBpu(Tensor& self, const at::Scalar& value) {
  elem::CheckDevice(self, "fill_");
  elem::CheckDtype(self, "fill_");
  FillConst(self, value);
  return self;
}

Tensor& ZeroInplaceKernelBpu(Tensor& self) {
  elem::CheckDevice(self, "zero_");
  elem::CheckDtype(self, "zero_");
  FillConst(self, at::Scalar(0));
  return self;
}

// ---------------------------------------------------------------------------
// mask / comparison / select
// ---------------------------------------------------------------------------

namespace {

Tensor TrilImpl(const Tensor& self, int64_t diagonal) {
  ::flagos::bpu::s600::StreamSync("small_op:tril");
  elem::CheckDevice(self, "tril");
  elem::CheckDtype(self, "tril");
  TORCH_CHECK(self.dim() >= 2, "s600ops: tril expects rank >= 2");
  const Tensor src = self.is_contiguous() ? self : self.contiguous();
  Tensor out = at::empty(src.sizes(), src.options());
  const int64_t rows = src.size(-2);
  const int64_t cols = src.size(-1);
  const int64_t plane = rows * cols;
  const int64_t n = src.numel();
  const bool flt = elem::IsFloatType(src.scalar_type());
  const bool bl = elem::IsBoolType(src.scalar_type());
  for (int64_t i = 0; i < n; ++i) {
    const int64_t r = (i % plane) / cols;
    const int64_t c = i % cols;
    if (c <= r + diagonal) {
      if (flt) elem::WriteD(out, i, elem::ReadD(src, i));
      else if (bl) elem::WriteB(out, i, elem::ReadB(src, i));
      else elem::WriteI(out, i, elem::ReadI(src, i));
    } else {
      elem::WriteZero(out, i);
    }
  }
  return out;
}

Tensor WhereSelfImpl(const Tensor& condition, const Tensor& self,
                     const Tensor& other) {
  ::flagos::bpu::s600::StreamSync("small_op:where");
  elem::CheckDevice(condition, "where");
  elem::CheckDevice(self, "where");
  elem::CheckDevice(other, "where");
  TORCH_CHECK(condition.scalar_type() == at::kBool,
              "s600ops: where condition must be bool, got ",
              condition.scalar_type());
  elem::CheckDtype(self, "where");
  elem::CheckDtype(other, "where");
  const auto out_shape = elem::BroadcastShape({&condition, &self, &other});
  const Tensor& dev_ref =
      self.device().is_privateuseone() ? self : other;
  TORCH_CHECK(dev_ref.device().is_privateuseone(),
              "s600ops: where has no flagos value operand");
  at::ScalarType out_dtype;
  if (self.device().is_privateuseone() && other.device().is_privateuseone()) {
    out_dtype = c10::promoteTypes(self.scalar_type(), other.scalar_type());
  } else {
    out_dtype = dev_ref.scalar_type();
  }
  Tensor out = at::empty(out_shape, dev_ref.options().dtype(out_dtype));
  const int64_t n = out.numel();
  if (n == 0) return out;
  const auto ec = elem::EffStrides(condition, out_shape);
  const auto es = elem::EffStrides(self, out_shape);
  const auto eo = elem::EffStrides(other, out_shape);
  for (int64_t i = 0; i < n; ++i) {
    const bool c = elem::ReadB(condition, elem::Offset(i, out_shape, ec));
    if (c) CopyElem(out, i, self, elem::Offset(i, out_shape, es));
    else CopyElem(out, i, other, elem::Offset(i, out_shape, eo));
  }
  return out;
}

Tensor MaskedFillScalarImpl(const Tensor& self, const Tensor& mask,
                            const at::Scalar& value) {
  ::flagos::bpu::s600::StreamSync("small_op:masked_fill");
  elem::CheckDevice(self, "masked_fill");
  elem::CheckDevice(mask, "masked_fill");
  elem::CheckDtype(self, "masked_fill");
  TORCH_CHECK(mask.scalar_type() == at::kBool,
              "s600ops: masked_fill mask must be bool, got ",
              mask.scalar_type());
  const auto out_shape = self.sizes().vec();
  const auto checked = elem::BroadcastShape({&self, &mask});
  TORCH_CHECK(checked == out_shape, "s600ops: masked_fill mask shape ",
              mask.sizes(), " cannot broadcast to ", self.sizes());
  Tensor out = at::empty(out_shape, self.options());
  const int64_t n = self.numel();
  if (n == 0) return out;
  const auto es = elem::EffStrides(self, out_shape);
  const auto em = elem::EffStrides(mask, out_shape);
  const bool flt = elem::IsFloatType(self.scalar_type());
  const bool bl = elem::IsBoolType(self.scalar_type());
  for (int64_t i = 0; i < n; ++i) {
    const bool m = elem::ReadB(mask, elem::Offset(i, out_shape, em));
    if (m) {
      if (flt) elem::WriteD(out, i, value.toDouble());
      else if (bl) elem::WriteB(out, i, value.toBool());
      else elem::WriteI(out, i, value.toLong());
    } else {
      CopyElem(out, i, self, elem::Offset(i, out_shape, es));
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

Tensor IsNegInfImpl(const Tensor& self) {
  ::flagos::bpu::s600::StreamSync("small_op:isneginf");
  elem::CheckDevice(self, "isneginf");
  TORCH_CHECK(elem::IsFloatType(self.scalar_type()),
              "s600ops: isneginf expects float32/float16, got ",
              self.scalar_type());
  Tensor out = at::empty(self.sizes(), self.options().dtype(at::kBool));
  const int64_t n = self.numel();
  const auto es = elem::EffStrides(self, self.sizes().vec());
  for (int64_t i = 0; i < n; ++i) {
    const double v = elem::ReadD(self, elem::Offset(i, self.sizes().vec(), es));
    elem::WriteB(out, i, std::isinf(v) && v < 0.0);
  }
  return out;
}

// ---------------------------------------------------------------------------
// any / all / bitwise / isin / cumsum
// ---------------------------------------------------------------------------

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

Tensor BitwiseNotImpl(const Tensor& self) {
  ::flagos::bpu::s600::StreamSync("small_op:bitwise_not");
  elem::CheckDevice(self, "bitwise_not");
  TORCH_CHECK(elem::IsIntType(self.scalar_type()) ||
                  elem::IsBoolType(self.scalar_type()),
              "s600ops: bitwise_not expects integer/bool, got ",
              self.scalar_type());
  Tensor out = at::empty(self.sizes(), self.options());
  const int64_t n = self.numel();
  const auto es = elem::EffStrides(self, self.sizes().vec());
  const bool bl = elem::IsBoolType(self.scalar_type());
  for (int64_t i = 0; i < n; ++i) {
    const int64_t os = elem::Offset(i, self.sizes().vec(), es);
    if (bl) elem::WriteB(out, i, !elem::ReadB(self, os));
    else elem::WriteI(out, i, ~elem::ReadI(self, os));
  }
  return out;
}

Tensor IsInImpl(const Tensor& elements, const Tensor& test_elements,
                bool assume_unique, bool invert) {
  ::flagos::bpu::s600::StreamSync("small_op:isin");
  (void)assume_unique;
  elem::CheckDevice(elements, "isin");
  elem::CheckDevice(test_elements, "isin");
  elem::CheckDtype(elements, "isin");
  elem::CheckDtype(test_elements, "isin");
  const Tensor e = elements.contiguous();
  const Tensor te = test_elements.contiguous();
  Tensor out = at::empty(e.sizes(), e.options().dtype(at::kBool));
  const int64_t ne = e.numel();
  const int64_t nt = te.numel();
  if (ne == 0) return out;
  const bool flt = elem::IsFloatType(e.scalar_type()) ||
                   elem::IsFloatType(te.scalar_type());
  if (flt) {
    std::unordered_set<double> set;
    set.reserve(static_cast<size_t>(nt) * 2 + 1);
    for (int64_t i = 0; i < nt; ++i) set.insert(elem::ReadD(te, i));
    for (int64_t i = 0; i < ne; ++i) {
      const bool found = set.count(elem::ReadD(e, i)) != 0;
      elem::WriteB(out, i, invert ? !found : found);
    }
  } else {
    std::unordered_set<int64_t> set;
    set.reserve(static_cast<size_t>(nt) * 2 + 1);
    for (int64_t i = 0; i < nt; ++i) set.insert(elem::ReadI(te, i));
    for (int64_t i = 0; i < ne; ++i) {
      const bool found = set.count(elem::ReadI(e, i)) != 0;
      elem::WriteB(out, i, invert ? !found : found);
    }
  }
  return out;
}

Tensor CumsumImpl(const Tensor& self, int64_t dim,
                  std::optional<at::ScalarType> dtype) {
  ::flagos::bpu::s600::StreamSync("small_op:cumsum");
  elem::CheckDevice(self, "cumsum");
  elem::CheckDtype(self, "cumsum");
  const Tensor src = self.is_contiguous() ? self : self.contiguous();
  const int64_t d = elem::NormalizeDim(dim, src.dim(), "cumsum");
  const at::ScalarType dt =
      dtype.has_value() ? *dtype : src.scalar_type();
  TORCH_CHECK(elem::IsFloatType(dt) || elem::IsIntType(dt) ||
                  elem::IsBoolType(dt),
              "s600ops: cumsum does not support dtype ", dt);
  Tensor out = at::empty(src.sizes(), src.options().dtype(dt));
  const int64_t n = src.numel();
  if (n == 0) return out;
  const auto shape = src.sizes().vec();
  const int64_t inner = elem::Product(shape, static_cast<size_t>(d) + 1);
  int64_t outer = 1;
  for (int64_t i = 0; i < d; ++i) outer *= shape[static_cast<size_t>(i)];
  const int64_t dim_len = shape[static_cast<size_t>(d)];
  const bool out_float = elem::IsFloatType(dt);
  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t k = 0; k < inner; ++k) {
      double facc = 0.0;
      int64_t iacc = 0;
      for (int64_t j = 0; j < dim_len; ++j) {
        const int64_t idx = (o * dim_len + j) * inner + k;
        if (out_float) {
          facc += elem::ReadD(src, idx);
          elem::WriteD(out, idx, facc);
        } else {
          iacc += elem::ReadI(src, idx);
          elem::WriteI(out, idx, iacc);
        }
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// argmax / max / sum
// ---------------------------------------------------------------------------

Tensor ArgmaxImpl(const Tensor& self, std::optional<int64_t> dim,
                  bool keepdim) {
  ::flagos::bpu::s600::StreamSync("small_op:argmax");
  elem::CheckDevice(self, "argmax");
  elem::CheckDtype(self, "argmax");
  const Tensor src = self.is_contiguous() ? self : self.contiguous();
  const int64_t n = src.numel();
  TORCH_CHECK(n > 0, "s600ops: argmax on an empty tensor");
  const bool flt = elem::IsFloatType(src.scalar_type());
  std::vector<int64_t> out_shape;
  int64_t d = -1;
  if (!dim.has_value()) {
    if (keepdim) out_shape.assign(static_cast<size_t>(src.dim()), 1);
  } else {
    d = elem::NormalizeDim(*dim, src.dim(), "argmax");
    if (keepdim) {
      out_shape = src.sizes().vec();
      out_shape[static_cast<size_t>(d)] = 1;
    } else {
      for (int64_t i = 0; i < src.dim(); ++i) {
        if (i != d) out_shape.push_back(src.size(i));
      }
    }
  }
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
  if (!dim.has_value()) {
    int64_t best = 0;
    for (int64_t i = 1; i < n; ++i) {
      if (better(i, best)) best = i;
    }
    Tensor out = at::empty(out_shape, src.options().dtype(at::kLong));
    elem::WriteI(out, 0, best);
    return out;
  }
  Tensor out = at::empty(out_shape, src.options().dtype(at::kLong));
  const auto shape = src.sizes().vec();
  const int64_t inner = elem::Product(shape, static_cast<size_t>(d) + 1);
  int64_t outer = 1;
  for (int64_t i = 0; i < d; ++i) outer *= shape[static_cast<size_t>(i)];
  const int64_t dim_len = shape[static_cast<size_t>(d)];
  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t k = 0; k < inner; ++k) {
      int64_t best = 0;
      int64_t best_idx = o * dim_len * inner + k;
      for (int64_t j = 1; j < dim_len; ++j) {
        const int64_t idx = (o * dim_len + j) * inner + k;
        if (better(idx, best_idx)) {
          best_idx = idx;
          best = j;
        }
      }
      elem::WriteI(out, o * inner + k, best);
    }
  }
  return out;
}

Tensor MaxImpl(const Tensor& self) {
  ::flagos::bpu::s600::StreamSync("small_op:max");
  elem::CheckDevice(self, "max");
  elem::CheckDtype(self, "max");
  const Tensor src = self.is_contiguous() ? self : self.contiguous();
  const int64_t n = src.numel();
  TORCH_CHECK(n > 0, "s600ops: max on an empty tensor");
  const bool flt = elem::IsFloatType(src.scalar_type());
  const void* data = src.const_data_ptr();
  const auto st = src.scalar_type();
  std::vector<uint8_t> staged;
  if (n > 1024 &&
      (st == at::kFloat || st == at::kHalf || st == at::kLong ||
       st == at::kInt)) {
    staged.resize(static_cast<size_t>(n) *
                  static_cast<size_t>(src.element_size()));
    std::memcpy(staged.data(), data, staged.size());
    data = staged.data();
  }
  auto better = [&](int64_t a, int64_t b) -> bool {
    switch (st) {
      case at::kFloat:
        return static_cast<const float*>(data)[a] >
               static_cast<const float*>(data)[b];
      case at::kHalf:
        return static_cast<const c10::Half*>(data)[a] >
               static_cast<const c10::Half*>(data)[b];
      case at::kLong:
        return static_cast<const int64_t*>(data)[a] >
               static_cast<const int64_t*>(data)[b];
      case at::kInt:
        return static_cast<const int32_t*>(data)[a] >
               static_cast<const int32_t*>(data)[b];
      default:
        return flt ? elem::ReadD(src, a) > elem::ReadD(src, b)
                   : elem::ReadI(src, a) > elem::ReadI(src, b);
    }
  };
  int64_t best = 0;
  for (int64_t i = 1; i < n; ++i) {
    if (better(i, best)) best = i;
  }
  Tensor out = at::empty({}, src.options());
  if (flt) elem::WriteD(out, 0, elem::ReadD(src, best));
  else elem::WriteI(out, 0, elem::ReadI(src, best));
  return out;
}

std::tuple<Tensor, Tensor> MaxDimImpl(const Tensor& self, int64_t dim,
                                      bool keepdim) {
  ::flagos::bpu::s600::StreamSync("small_op:max_dim");
  elem::CheckDevice(self, "max.dim");
  elem::CheckDtype(self, "max.dim");
  const Tensor src = self.is_contiguous() ? self : self.contiguous();
  const int64_t d = elem::NormalizeDim(dim, src.dim(), "max.dim");
  const auto shape = src.sizes().vec();
  std::vector<int64_t> out_shape;
  if (keepdim) {
    out_shape = shape;
    out_shape[static_cast<size_t>(d)] = 1;
  } else {
    for (int64_t i = 0; i < src.dim(); ++i) {
      if (i != d) out_shape.push_back(src.size(i));
    }
  }
  Tensor values = at::empty(out_shape, src.options());
  Tensor indices = at::empty(out_shape, src.options().dtype(at::kLong));
  const int64_t inner = elem::Product(shape, static_cast<size_t>(d) + 1);
  int64_t outer = 1;
  for (int64_t i = 0; i < d; ++i) outer *= shape[static_cast<size_t>(i)];
  const int64_t dim_len = shape[static_cast<size_t>(d)];
  const bool flt = elem::IsFloatType(src.scalar_type());
  const void* data = src.const_data_ptr();
  const auto st = src.scalar_type();
  std::vector<uint8_t> staged;
  const int64_t total = src.numel();
  if (total > 1024 &&
      (st == at::kFloat || st == at::kHalf || st == at::kLong ||
       st == at::kInt)) {
    staged.resize(static_cast<size_t>(total) *
                  static_cast<size_t>(src.element_size()));
    std::memcpy(staged.data(), data, staged.size());
    data = staged.data();
  }
  auto better = [&](int64_t a, int64_t b) -> bool {
    switch (st) {
      case at::kFloat:
        return static_cast<const float*>(data)[a] >
               static_cast<const float*>(data)[b];
      case at::kHalf:
        return static_cast<const c10::Half*>(data)[a] >
               static_cast<const c10::Half*>(data)[b];
      case at::kLong:
        return static_cast<const int64_t*>(data)[a] >
               static_cast<const int64_t*>(data)[b];
      case at::kInt:
        return static_cast<const int32_t*>(data)[a] >
               static_cast<const int32_t*>(data)[b];
      default:
        return flt ? elem::ReadD(src, a) > elem::ReadD(src, b)
                   : elem::ReadI(src, a) > elem::ReadI(src, b);
    }
  };
  for (int64_t o = 0; o < outer; ++o) {
    for (int64_t k = 0; k < inner; ++k) {
      int64_t best_idx = o * dim_len * inner + k;
      int64_t best = 0;
      for (int64_t j = 1; j < dim_len; ++j) {
        const int64_t idx = (o * dim_len + j) * inner + k;
        if (better(idx, best_idx)) {
          best_idx = idx;
          best = j;
        }
      }
      const int64_t oi = o * inner + k;
      if (flt) elem::WriteD(values, oi, elem::ReadD(src, best_idx));
      else elem::WriteI(values, oi, elem::ReadI(src, best_idx));
      elem::WriteI(indices, oi, best);
    }
  }
  return {values, indices};
}

Tensor SumImpl(const Tensor& self, std::optional<at::ScalarType> dtype) {
  ::flagos::bpu::s600::StreamSync("small_op:sum");
  elem::CheckDevice(self, "sum");
  elem::CheckDtype(self, "sum");
  const Tensor src = self.is_contiguous() ? self : self.contiguous();
  const at::ScalarType dt =
      dtype.has_value() ? *dtype : src.scalar_type();
  Tensor out = at::empty({}, src.options().dtype(dt));
  const int64_t n = src.numel();
  if (elem::IsFloatType(dt)) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; ++i) acc += elem::ReadD(src, i);
    elem::WriteD(out, 0, acc);
  } else {
    int64_t acc = 0;
    for (int64_t i = 0; i < n; ++i) acc += elem::ReadI(src, i);
    elem::WriteI(out, 0, acc);
  }
  return out;
}

Tensor SumDimIntlistImpl(const Tensor& self, at::OptionalIntArrayRef dim,
                         bool keepdim,
                         std::optional<at::ScalarType> dtype) {
  ::flagos::bpu::s600::StreamSync("small_op:sum_dim");
  elem::CheckDevice(self, "sum.dim");
  elem::CheckDtype(self, "sum.dim");
  const Tensor src = self.is_contiguous() ? self : self.contiguous();
  const int64_t rank = src.dim();
  const at::ScalarType dt =
      dtype.has_value() ? *dtype : src.scalar_type();
  std::vector<bool> reduced(static_cast<size_t>(rank), false);
  bool reduce_all = !dim.has_value() || dim->empty();
  if (!reduce_all) {
    for (int64_t d : *dim) {
      reduced[static_cast<size_t>(elem::NormalizeDim(d, rank, "sum.dim"))] = true;
    }
  }
  std::vector<int64_t> out_shape;
  if (!reduce_all) {
    for (int64_t i = 0; i < rank; ++i) {
      if (reduced[static_cast<size_t>(i)]) {
        if (keepdim) out_shape.push_back(1);
      } else {
        out_shape.push_back(src.size(i));
      }
    }
  }
  Tensor out = at::empty(out_shape, src.options().dtype(dt));
  const int64_t n_out = out.numel();
  const bool out_float = elem::IsFloatType(dt);
  std::vector<double> facc(static_cast<size_t>(n_out), 0.0);
  std::vector<int64_t> iacc(static_cast<size_t>(n_out), 0);
  const auto in_shape = src.sizes().vec();
  std::vector<int64_t> coords(static_cast<size_t>(rank), 0);
  const int64_t n_in = src.numel();
  for (int64_t i = 0; i < n_in; ++i) {
    int64_t oi = 0;
    if (!reduce_all) {
      int64_t od = 0;
      for (int64_t k = 0; k < rank; ++k) {
        if (reduced[static_cast<size_t>(k)]) continue;
        const int64_t sz = keepdim ? out_shape[static_cast<size_t>(k)]
                                   : out_shape[static_cast<size_t>(od)];
        oi = oi * sz + (sz == 1 ? 0 : coords[static_cast<size_t>(k)]);
        ++od;
      }
    }
    if (out_float) facc[static_cast<size_t>(oi)] += elem::ReadD(src, i);
    else iacc[static_cast<size_t>(oi)] += elem::ReadI(src, i);
    for (int64_t k = rank; k-- > 0;) {
      if (++coords[static_cast<size_t>(k)] < in_shape[static_cast<size_t>(k)]) break;
      coords[static_cast<size_t>(k)] = 0;
    }
  }
  for (int64_t i = 0; i < n_out; ++i) {
    if (out_float) elem::WriteD(out, i, facc[static_cast<size_t>(i)]);
    else elem::WriteI(out, i, iacc[static_cast<size_t>(i)]);
  }
  return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// exported kernel wrappers
// ---------------------------------------------------------------------------

Tensor TrilKernelBpu(const Tensor& self, int64_t diagonal) {
  return TrilImpl(self, diagonal);
}

Tensor WhereSelfKernelBpu(const Tensor& condition, const Tensor& self,
                          const Tensor& other) {
  return WhereSelfImpl(condition, self, other);
}

Tensor MaskedFillScalarKernelBpu(const Tensor& self, const Tensor& mask,
                                 const at::Scalar& value) {
  return MaskedFillScalarImpl(self, mask, value);
}

Tensor IsNegInfKernelBpu(const Tensor& self) { return IsNegInfImpl(self); }

Tensor LeTensorKernelBpu(const Tensor& self, const Tensor& other) {
  return CompareTensorImpl(self, other, 0, "le");
}
Tensor LeScalarKernelBpu(const Tensor& self, const at::Scalar& other) {
  return CompareScalarImpl(self, other, 0, "le");
}
Tensor LtTensorKernelBpu(const Tensor& self, const Tensor& other) {
  return CompareTensorImpl(self, other, 1, "lt");
}
Tensor LtScalarKernelBpu(const Tensor& self, const at::Scalar& other) {
  return CompareScalarImpl(self, other, 1, "lt");
}
Tensor EqTensorKernelBpu(const Tensor& self, const Tensor& other) {
  return CompareTensorImpl(self, other, 2, "eq");
}
Tensor EqScalarKernelBpu(const Tensor& self, const at::Scalar& other) {
  return CompareScalarImpl(self, other, 2, "eq");
}
Tensor NeTensorKernelBpu(const Tensor& self, const Tensor& other) {
  return CompareTensorImpl(self, other, 3, "ne");
}
Tensor NeScalarKernelBpu(const Tensor& self, const at::Scalar& other) {
  return CompareScalarImpl(self, other, 3, "ne");
}

Tensor AnyKernelBpu(const Tensor& self) {
  return AnyAllImpl(self, std::nullopt, false, true, "any");
}
Tensor AnyDimKernelBpu(const Tensor& self, int64_t dim, bool keepdim) {
  return AnyAllImpl(self, dim, keepdim, true, "any.dim");
}
Tensor AllKernelBpu(const Tensor& self) {
  return AnyAllImpl(self, std::nullopt, false, false, "all");
}
Tensor AllDimKernelBpu(const Tensor& self, int64_t dim, bool keepdim) {
  return AnyAllImpl(self, dim, keepdim, false, "all.dim");
}

Tensor IsInTensorTensorKernelBpu(const Tensor& elements,
                                 const Tensor& test_elements,
                                 bool assume_unique, bool invert) {
  return IsInImpl(elements, test_elements, assume_unique, invert);
}

Tensor BitwiseOrTensorKernelBpu(const Tensor& self, const Tensor& other) {
  return BitwiseTensorImpl(self, other, 0, "bitwise_or");
}
Tensor BitwiseAndTensorKernelBpu(const Tensor& self, const Tensor& other) {
  return BitwiseTensorImpl(self, other, 1, "bitwise_and");
}
Tensor BitwiseNotKernelBpu(const Tensor& self) {
  return BitwiseNotImpl(self);
}

Tensor CumsumKernelBpu(const Tensor& self, int64_t dim,
                       std::optional<at::ScalarType> dtype) {
  return CumsumImpl(self, dim, dtype);
}

Tensor ArgmaxKernelBpu(const Tensor& self, std::optional<int64_t> dim,
                       bool keepdim) {
  return ArgmaxImpl(self, dim, keepdim);
}

Tensor MaxKernelBpu(const Tensor& self) { return MaxImpl(self); }

std::tuple<Tensor, Tensor> MaxDimKernelBpu(const Tensor& self, int64_t dim,
                                           bool keepdim) {
  return MaxDimImpl(self, dim, keepdim);
}

Tensor SumKernelBpu(const Tensor& self, std::optional<at::ScalarType> dtype) {
  return SumImpl(self, dtype);
}

Tensor SumDimIntlistKernelBpu(const Tensor& self,
                              at::OptionalIntArrayRef dim, bool keepdim,
                              std::optional<at::ScalarType> dtype) {
  return SumDimIntlistImpl(self, dim, keepdim, dtype);
}

at::Tensor MulScalarKernelBpu(const at::Tensor& self,
                              const at::Scalar& other) {
  return ::flagos::bpu::s600::BinaryScalar(
      self, other, 1.0, false, {"binary", "mul", nullptr},
      {"f16.binary", "mul", nullptr});
}

at::Tensor AddScalarKernelBpu(const at::Tensor& self, const at::Scalar& other,
                              const at::Scalar& alpha) {
  return ::flagos::bpu::s600::BinaryScalar(
      self, other, alpha, false, {"binary", "add", nullptr},
      {"f16.binary", "add", nullptr});
}

at::Tensor SubScalarKernelBpu(const at::Tensor& self, const at::Scalar& other,
                              const at::Scalar& alpha) {
  return ::flagos::bpu::s600::BinaryScalar(
      self, other, alpha, false, {"binary", "sub", nullptr},
      {"f16.binary", "sub", nullptr});
}

at::Tensor DivScalarKernelBpu(const at::Tensor& self,
                              const at::Scalar& other) {
  return ::flagos::bpu::s600::BinaryScalar(
      self, other, 1.0, false, {"736", "mul", "rec"}, {nullptr, nullptr, nullptr});
}

at::Tensor RsubScalarKernelBpu(const at::Tensor& self, const at::Scalar& other,
                               const at::Scalar& alpha) {
  return ::flagos::bpu::s600::BinaryScalar(
      self, other, alpha, true, {"binary", "sub", nullptr},
      {"f16.binary", "sub", nullptr});
}

}  // namespace flagos
}  // namespace native
}  // namespace at
