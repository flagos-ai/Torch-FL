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

// Native S600 reductions / softmax / batched matmul used by Qwen3 attention.
//
// libs600ops composes reduce/softmax from VPU kernels; bmm prefers the TAE
// matrix unit (s600_tae_bmm_f32, a single ACU program for B=16 Qwen3
// attention shapes) and falls back to the VPU bmm (s600_vpu_bmm_f32) when
// that symbol is absent or returns -1 for another shape. No CPU arithmetic
// is done for the reduction. The shapes covered are the Qwen3-0.6B
// prefill/decode ones listed in include/s600vpu.h and include/s600tae.h.
// Unsupported shapes raise TORCH_CHECK.

#include <ATen/ATen.h>
#include <ATen/core/Tensor.h>
#include <c10/util/Exception.h>

#include <dlfcn.h>

#include <climits>
#include <cstdint>
#include <mutex>
#include <string>

#include "s600_elem.h"
#include "s600_runtime.h"
#include "s600_stream.h"

namespace at {
namespace native {
namespace flagos {
namespace {

namespace s600 = ::flagos::bpu::s600;
namespace elem = ::flagos::bpu::s600::elem;

using ReduceFn = int (*)(void*, const char*, int, int, const float*, float*);
using SoftmaxFn = int (*)(void*, int, int, const float*, float*, int);
using BmmFn = int (*)(void*, int, int, int, int, const float*, const float*,
                      float*);

// Resolve only the helper the current op needs, so a libs600ops build that
// has reduce (mean) but not yet bmm still runs mean and names the missing
// symbol at the op that needs it.
template <typename Fn>
Fn Resolve(const char* name, const char* usage) {
  void* lib = s600::LibraryHandle();
  TORCH_CHECK(lib != nullptr, "s600ops: libs600ops.so is not loaded");
  void* sym = dlsym(lib, name);
  TORCH_CHECK(sym != nullptr, "s600ops: libs600ops is missing ", name,
              " (needed by ", usage, "); sync a newer s600-ops build");
  return reinterpret_cast<Fn>(sym);
}

int AsInt(int64_t v, const char* what, const at::Tensor& t) {
  TORCH_CHECK(v >= 0 && v <= INT_MAX, "s600ops: ", what, "=", v,
              " is out of range for shape ", t.sizes());
  return static_cast<int>(v);
}

at::Tensor MeanDimImpl(const at::Tensor& self,
                       at::OptionalIntArrayRef dim, bool keepdim,
                       std::optional<at::ScalarType> dtype) {
  s600::StreamSync("mean");
  elem::CheckDevice(self, "mean.dim");
  TORCH_CHECK(self.scalar_type() == at::kFloat,
              "s600ops: mean.dim only supports float32 (use .float() first "
              "for f16), got ", self.scalar_type());
  TORCH_CHECK(!dtype.has_value() || *dtype == at::kFloat,
              "s600ops: mean.dim only produces float32, got dtype ", *dtype);
  TORCH_CHECK(dim.has_value() && dim->size() == 1,
              "s600ops: mean.dim only supports a single dim (got ",
              dim.has_value() ? dim->size() : 0, " dims)");
  const int64_t d = elem::NormalizeDim((*dim)[0], self.dim(), "mean.dim");
  TORCH_CHECK(d == self.dim() - 1,
              "s600ops: mean.dim only supports the last dim (got dim ", (*dim)[0],
              " of rank ", self.dim(), ")");
  const at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  const int64_t cols = src.size(-1);
  const int64_t rows = cols == 0 ? 0 : src.numel() / cols;
  std::vector<int64_t> out_shape;
  if (keepdim) {
    out_shape = src.sizes().vec();
    out_shape.back() = 1;
  } else {
    out_shape.assign(src.sizes().begin(), src.sizes().end() - 1);
  }
  at::Tensor out = at::empty(out_shape, src.options());
  if (src.numel() == 0) return out;
  TORCH_CHECK(cols > 0, "s600ops: mean.dim on a zero-width last dim");
  const int r = AsInt(rows, "rows", src);
  const int c = AsInt(cols, "cols", src);
  std::lock_guard<std::recursive_mutex> lock(s600::RuntimeMutex());
  ReduceFn reduce =
      Resolve<ReduceFn>("s600_vpu_reduce_f32", "mean.dim");
  int rc = reduce(s600::RuntimeContext(), "mean", r, c,
                  static_cast<const float*>(src.const_data_ptr()),
                  static_cast<float*>(out.data_ptr()));
  TORCH_CHECK(rc == 0,
              "s600ops: s600_vpu_reduce_f32('mean') failed (rc=", rc,
              ") for shape ", self.sizes(), " (rows=", r, ", cols=", c, ")");
  return out;
}

at::Tensor SoftmaxImpl(const at::Tensor& self, int64_t dim,
                       bool half_to_float, int safe, const char* op) {
  s600::StreamSync("softmax");
  elem::CheckDevice(self, op);
  TORCH_CHECK(self.scalar_type() == at::kFloat,
              "s600ops: ", op, " only supports float32, got ",
              self.scalar_type());
  (void)half_to_float;
  const int64_t d = elem::NormalizeDim(dim, self.dim(), op);
  TORCH_CHECK(d == self.dim() - 1,
              "s600ops: ", op, " only supports the last dim (got dim ", dim,
              " of rank ", self.dim(), ")");
  const at::Tensor src = self.is_contiguous() ? self : self.contiguous();
  const int64_t cols = src.size(-1);
  const int64_t rows = cols == 0 ? 0 : src.numel() / cols;
  at::Tensor out = at::empty(src.sizes(), src.options());
  if (src.numel() == 0) return out;
  TORCH_CHECK(cols >= 1 && cols <= 64,
              "s600ops: ", op, " supports 1 <= cols <= 64 on the VPU, got "
              "shape ", self.sizes());
  const int r = AsInt(rows, "rows", src);
  const int c = AsInt(cols, "cols", src);
  std::lock_guard<std::recursive_mutex> lock(s600::RuntimeMutex());
  SoftmaxFn softmax = Resolve<SoftmaxFn>(
      "s600_vpu_row_softmax_f32", safe ? "_safe_softmax" : "_softmax");
  int rc = softmax(s600::RuntimeContext(), r, c,
                   static_cast<const float*>(src.const_data_ptr()),
                   static_cast<float*>(out.data_ptr()), safe);
  TORCH_CHECK(rc == 0, "s600ops: ", op, " failed (rc=", rc, ") for shape ",
              self.sizes(), " (rows=", r, ", cols=", c, ")");
  return out;
}

at::Tensor BmmImpl(const at::Tensor& self, const at::Tensor& mat2) {
  s600::StreamSync("bmm");
  elem::CheckDevice(self, "bmm");
  elem::CheckDevice(mat2, "bmm");
  TORCH_CHECK(self.scalar_type() == at::kFloat && mat2.scalar_type() == at::kFloat,
              "s600ops: bmm only supports float32, got ", self.scalar_type(),
              " and ", mat2.scalar_type());
  TORCH_CHECK(self.dim() == 3 && mat2.dim() == 3,
              "s600ops: bmm expects 3-D operands, got ", self.sizes(), " and ",
              mat2.sizes());
  const int64_t B = self.size(0);
  const int64_t M = self.size(1);
  const int64_t K = self.size(2);
  const int64_t K2 = mat2.size(1);
  const int64_t N = mat2.size(2);
  TORCH_CHECK(B == mat2.size(0) && K == K2,
              "s600ops: bmm shape mismatch: ", self.sizes(), " x ",
              mat2.sizes());
  const at::Tensor a = self.is_contiguous() ? self : self.contiguous();
  const at::Tensor b = mat2.is_contiguous() ? mat2 : mat2.contiguous();
  at::Tensor out = at::empty({B, M, N}, a.options());
  if (out.numel() == 0) return out;
  const int Bi = AsInt(B, "B", a);
  const int Mi = AsInt(M, "M", a);
  const int Ki = AsInt(K, "K", a);
  const int Ni = AsInt(N, "N", a);
  std::lock_guard<std::recursive_mutex> lock(s600::RuntimeMutex());
  const float* a_ptr = static_cast<const float*>(a.const_data_ptr());
  const float* b_ptr = static_cast<const float*>(b.const_data_ptr());
  float* out_ptr = static_cast<float*>(out.data_ptr());
  // Qwen3 attention bmm runs on the TAE matrix unit (single ACU program for
  // B=16, int8 hi/lo 3-term). s600_tae_bmm_f32 returns -1 for shapes outside
  // the four Qwen3 attention shapes, in which case (or when an older
  // libs600ops has no symbol) we fall back to the VPU bmm.
  void* lib = s600::LibraryHandle();
  TORCH_CHECK(lib != nullptr, "s600ops: libs600ops.so is not loaded");
  BmmFn tae_bmm = reinterpret_cast<BmmFn>(dlsym(lib, "s600_tae_bmm_f32"));
  if (tae_bmm != nullptr) {
    int rc = tae_bmm(s600::RuntimeContext(), Bi, Mi, Ki, Ni, a_ptr, b_ptr,
                     out_ptr);
    if (rc == 0) return out;
    TORCH_CHECK(rc == -1,
                "s600ops: s600_tae_bmm_f32 failed (rc=", rc, ") for ",
                self.sizes(), " x ", mat2.sizes());
    // rc == -1: unsupported shape, use the VPU fallback below.
  }
  BmmFn bmm = Resolve<BmmFn>("s600_vpu_bmm_f32", "bmm");
  int rc = bmm(s600::RuntimeContext(), Bi, Mi, Ki, Ni, a_ptr, b_ptr, out_ptr);
  TORCH_CHECK(rc == 0, "s600ops: bmm failed (rc=", rc, ") for ",
              self.sizes(), " x ", mat2.sizes(),
              " (the TAE matrix-unit bmm covers the four Qwen3 attention "
              "shapes; the VPU bmm is the fallback, see s600_vpu_bmm_f32)");
  return out;
}

}  // namespace

at::Tensor MeanDimKernelBpu(const at::Tensor& self,
                            at::OptionalIntArrayRef dim, bool keepdim,
                            std::optional<at::ScalarType> dtype) {
  return MeanDimImpl(self, dim, keepdim, dtype);
}

at::Tensor SafeSoftmaxKernelBpu(const at::Tensor& self, int64_t dim,
                                std::optional<at::ScalarType> dtype) {
  TORCH_CHECK(!dtype.has_value() || *dtype == at::kFloat,
              "s600ops: _safe_softmax only produces float32, got dtype ",
              dtype.has_value() ? *dtype : at::kFloat);
  return SoftmaxImpl(self, dim, false, /*safe=*/1, "_safe_softmax");
}

at::Tensor SoftmaxKernelBpu(const at::Tensor& self, int64_t dim,
                            bool half_to_float) {
  return SoftmaxImpl(self, dim, half_to_float, /*safe=*/0, "_softmax");
}

at::Tensor BmmKernelBpu(const at::Tensor& self, const at::Tensor& mat2) {
  return BmmImpl(self, mat2);
}

}  // namespace flagos
}  // namespace native
}  // namespace at
