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
#include <algorithm>
#include <cstring>
#include <cstdlib>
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
  if (s600::S600ReplayRecording()) {
    s600::S600ReplayTask t;
    t.kind = s600::kReplayVpuReduce;
    t.i0 = r;
    t.i1 = c;
    t.nbufs = 2;
    t.ptrs[0] = const_cast<void*>(src.const_data_ptr());
    t.ptrs[1] = out.data_ptr();
    t.sizes[0] = static_cast<size_t>(r) * static_cast<size_t>(c) * sizeof(float);
    t.sizes[1] = static_cast<size_t>(r) * static_cast<size_t>(c) * sizeof(float);
    t.roles[0] = 1;
    t.roles[1] = 2;
    t.name = "mean";
    s600::S600ReplayRecordTask(t);
  }
  auto mean_rows_supported = [](int rows, int cols) -> bool {
    if (cols == 64 || cols == 128 || cols == 1024) {
      return rows == 1 || rows == 8 || rows == 16 || rows == 128 || rows == 256;
    }
    return (cols == 16 && rows == 256) || (cols == 17 && rows == 16);
  };
  if (mean_rows_supported(r, c)) {
    int rc = reduce(s600::RuntimeContext(), "mean", r, c,
                    static_cast<const float*>(src.const_data_ptr()),
                    static_cast<float*>(out.data_ptr()));
    TORCH_CHECK(rc == 0,
                "s600ops: s600_vpu_reduce_f32('mean') failed (rc=", rc,
                ") for shape ", self.sizes(), " (rows=", r, ", cols=", c, ")");
    return out;
  }
  // The long-row mean kernel only has a few row buckets.  Prompt lengths
  // such as q_len=4 produce rows=4, which is not one of them; pad each
  // block up to the next supported bucket (1/8/16/128/256) and slice the
  // valid rows back.  Big row counts are chunked into 256-row blocks.
  const bool bucket_cols = (c == 64 || c == 128 || c == 1024);
  TORCH_CHECK(bucket_cols,
              "s600ops: s600_vpu_reduce_f32('mean') failed for shape ",
              self.sizes(), " (rows=", r, ", cols=", c,
              "); no supported row padding for this column count");
  const int chunk = r > 256 ? 256 : r;
  for (int off = 0; off < r; off += chunk) {
    const int valid = std::min(chunk, r - off);
    int pr = 1;
    if (valid > 1) {
      pr = valid <= 8 ? 8 : valid <= 16 ? 16 : valid <= 128 ? 128 : 256;
    }
    at::Tensor pin = at::empty({static_cast<int64_t>(pr) * c}, src.options());
    at::Tensor pout = at::empty({static_cast<int64_t>(pr)}, src.options());
    std::memcpy(pin.data_ptr(),
                static_cast<const char*>(src.const_data_ptr()) +
                    static_cast<size_t>(off) * c * sizeof(float),
                static_cast<size_t>(valid) * c * sizeof(float));
    if (pr > valid) {
      std::memset(static_cast<char*>(pin.data_ptr()) +
                      static_cast<size_t>(valid) * c * sizeof(float),
                  0, static_cast<size_t>(pr - valid) * c * sizeof(float));
    }
    const int rc = reduce(s600::RuntimeContext(), "mean", pr, c,
                          static_cast<const float*>(pin.const_data_ptr()),
                          static_cast<float*>(pout.data_ptr()));
    TORCH_CHECK(rc == 0,
                "s600ops: s600_vpu_reduce_f32('mean') failed (rc=", rc,
                ") for padded shape rows=", pr, ", cols=", c);
    std::memcpy(static_cast<char*>(out.data_ptr()) +
                    static_cast<size_t>(off) * sizeof(float),
                pout.const_data_ptr(),
                static_cast<size_t>(valid) * sizeof(float));
  }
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
  // The VPU row softmax covers cols 1..2048 since s600-ops 3e15ec8 (1
  // dispatch for cols<=64, a 5/7-dispatch composition above that); rows are
  // arbitrary and chunked internally.
  TORCH_CHECK(cols >= 1 && cols <= 2048,
              "s600ops: ", op, " supports 1 <= cols <= 2048 on the VPU, got "
              "shape ", self.sizes());
  const int r = AsInt(rows, "rows", src);
  const int c = AsInt(cols, "cols", src);
  std::lock_guard<std::recursive_mutex> lock(s600::RuntimeMutex());
  SoftmaxFn softmax = Resolve<SoftmaxFn>(
      "s600_vpu_row_softmax_f32", safe ? "_safe_softmax" : "_softmax");
  if (s600::S600ReplayRecording()) {
    s600::S600ReplayTask t;
    t.kind = s600::kReplayVpuSoftmax;
    t.i0 = r;
    t.i1 = c;
    t.i2 = safe;
    t.nbufs = 2;
    t.ptrs[0] = const_cast<void*>(src.const_data_ptr());
    t.ptrs[1] = out.data_ptr();
    t.sizes[0] = static_cast<size_t>(r) * static_cast<size_t>(c) * sizeof(float);
    t.sizes[1] = static_cast<size_t>(r) * static_cast<size_t>(c) * sizeof(float);
    t.roles[0] = 1;
    t.roles[1] = 2;
    t.name = op;
    s600::S600ReplayRecordTask(t);
  }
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
  TORCH_CHECK(tae_bmm != nullptr,
              "s600ops: bmm requires s600_tae_bmm_f32 from libs600ops; "
              "matrix operations must run on TAE (VPU bmm fallback is "
              "disabled)");
  {
    if (s600::S600ReplayRecording()) {
      s600::S600ReplayTask t;
      t.kind = s600::kReplayTaeBmm;
      t.i0 = Bi;
      t.i1 = Mi;
      t.i2 = Ki;
      t.i3 = Ni;
      t.nbufs = 3;
      t.ptrs[0] = const_cast<float*>(a_ptr);
      t.ptrs[1] = const_cast<float*>(b_ptr);
      t.ptrs[2] = out_ptr;
      t.sizes[0] =
          static_cast<size_t>(Bi) * static_cast<size_t>(Mi) * static_cast<size_t>(Ki) * sizeof(float);
      t.sizes[1] =
          static_cast<size_t>(Bi) * static_cast<size_t>(Ki) * static_cast<size_t>(Ni) * sizeof(float);
      t.sizes[2] =
          static_cast<size_t>(Bi) * static_cast<size_t>(Mi) * static_cast<size_t>(Ni) * sizeof(float);
      t.roles[0] = 1;
      t.roles[1] = 1;
      t.roles[2] = 2;
      t.name = "tae_bmm";
      s600::S600ReplayRecordTask(t);
    }
    int rc = tae_bmm(s600::RuntimeContext(), Bi, Mi, Ki, Ni, a_ptr, b_ptr,
                     out_ptr);
    if (rc == 0) return out;
    TORCH_CHECK(rc == -1,
                "s600ops: s600_tae_bmm_f32 failed (rc=", rc, ") for ",
                self.sizes(), " x ", mat2.sizes());
    // rc == -1: shape unsupported by TAE. Matrix ops must run on TAE; the
    // VPU bmm fallback is opt-in for debugging only.
    const char* allow_vpu = std::getenv("FLAGOS_S600_ALLOW_VPU_BMM");
    TORCH_CHECK(allow_vpu != nullptr && std::strcmp(allow_vpu, "1") == 0,
                "s600ops: bmm shape ", self.sizes(), " x ", mat2.sizes(),
                " (B=", Bi, " M=", Mi, " K=", Ki, " N=", Ni,
                ") is not supported by s600_tae_bmm_f32; VPU bmm fallback is "
                "disabled (matrix operations must use TAE; set "
                "FLAGOS_S600_ALLOW_VPU_BMM=1 only for debugging)");
  }
  BmmFn bmm = Resolve<BmmFn>("s600_vpu_bmm_f32", "bmm");
  int rc = bmm(s600::RuntimeContext(), Bi, Mi, Ki, Ni, a_ptr, b_ptr, out_ptr);
  TORCH_CHECK(rc == 0, "s600ops: VPU bmm debug fallback failed (rc=", rc,
              ") for ", self.sizes(), " x ", mat2.sizes());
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
