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

// Native S600 `aten::mm` for Qwen3 fp16 projections.
//
// libs600ops exports s600_tae_mm_f16* (TAE/ACU int8 hi/lo matmul). The
// operands are flagos fp16 tensors whose data_ptr() is host-mapped BPU
// memory, so A and C are passed straight through; B is preprocessed once by
// s600_tae_mm_f16_weight_prepare and cached by (data_ptr, K, N, layout).
// The TAE kernel table is the Qwen3-0.6B set with M in {1,16}; M=1/16 run
// directly and other M are split into 16-row blocks (tail 2..15 rows are
// zero-padded to 16, a single tail row uses M=1). Unsupported K/N still
// raises instead of falling back.

#include <ATen/ATen.h>
#include <ATen/core/Tensor.h>
#include <c10/core/Scalar.h>
#include <c10/util/Exception.h>

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "s600_runtime.h"
#include "s600_stream.h"

namespace at {
namespace native {
namespace flagos {
namespace {

namespace s600 = ::flagos::bpu::s600;

using SupportedFn = int (*)(int, int, int);
using PrepareFn = int (*)(int, int, const uint16_t*, int, void**);
using FreeFn = void (*)(void*);
using MmF16Fn = int (*)(void*, int, int, int, const uint16_t*, const void*,
                        uint16_t*, double*);

struct Symbols {
  SupportedFn supported = nullptr;
  PrepareFn prepare = nullptr;
  FreeFn free = nullptr;
  MmF16Fn mm = nullptr;
  bool initialized = false;
};

Symbols& GetSymbols() {
  static Symbols s;
  if (s.initialized) return s;
  void* lib = s600::LibraryHandle();
  TORCH_CHECK(lib != nullptr,
              "s600ops: libs600ops.so is not loaded; cannot call s600_tae_mm_f16");
  auto load = [&](const char* name) -> void* { return dlsym(lib, name); };
  s.supported = reinterpret_cast<SupportedFn>(load("s600_tae_mm_f16_supported"));
  s.prepare = reinterpret_cast<PrepareFn>(load("s600_tae_mm_f16_weight_prepare"));
  s.free = reinterpret_cast<FreeFn>(load("s600_tae_mm_f16_weight_free"));
  s.mm = reinterpret_cast<MmF16Fn>(load("s600_tae_mm_f16"));
  TORCH_CHECK(s.supported && s.prepare && s.free && s.mm,
              "s600ops: libs600ops is missing the s600_tae_mm_f16* symbols; "
              "sync a newer s600-ops build (mm needs s600_tae_mm_f16_supported, "
              "s600_tae_mm_f16_weight_prepare, s600_tae_mm_f16_weight_free, "
              "s600_tae_mm_f16)");
  s.initialized = true;
  return s;
}

struct CachedWeight {
  at::Tensor weight;
  void* handle = nullptr;
};

struct WeightCache {
  std::unordered_map<std::string, CachedWeight> entries;
  std::list<std::string> lru;
  // Qwen3-0.6B has 196 projection weights + lm_head; keep a full model's
  // worth so decode/generate reuse the prepared weights instead of
  // re-quantising ~130 s per forward. Bounded so a long-running process with
  // many distinct temporary weights still releases BPU memory.
  size_t max_entries = 256;
};

WeightCache& GetCache() {
  static WeightCache cache;
  return cache;
}

void Evict(WeightCache& cache, const std::string& key, FreeFn free_fn) {
  auto it = cache.entries.find(key);
  if (it == cache.entries.end()) return;
  if (it->second.handle && free_fn) free_fn(it->second.handle);
  cache.entries.erase(it);
  for (auto lit = cache.lru.begin(); lit != cache.lru.end(); ++lit) {
    if (*lit == key) {
      cache.lru.erase(lit);
      break;
    }
  }
}

void Touch(WeightCache& cache, const std::string& key) {
  for (auto lit = cache.lru.begin(); lit != cache.lru.end(); ++lit) {
    if (*lit == key) {
      cache.lru.splice(cache.lru.end(), cache.lru, lit);
      return;
    }
  }
}

at::Tensor MmF16Impl(const at::Tensor& self, const at::Tensor& mat2) {
  s600::StreamSync("mm");
  TORCH_CHECK(self.device().is_privateuseone() && mat2.device().is_privateuseone(),
              "s600ops: mm expects flagos tensors");
  TORCH_CHECK(self.scalar_type() == at::kHalf, "s600ops: mm only supports float16 A, got ",
              self.scalar_type());
  TORCH_CHECK(mat2.scalar_type() == at::kHalf,
              "s600ops: mm only supports float16 B, got ",
              mat2.scalar_type());
  TORCH_CHECK(self.dim() == 2 && mat2.dim() == 2,
              "s600ops: mm expects 2-D operands, got ", self.sizes(), " and ",
              mat2.sizes());
  const int64_t M64 = self.size(0);
  const int64_t K64 = self.size(1);
  const int64_t K2 = mat2.size(0);
  const int64_t N64 = mat2.size(1);
  TORCH_CHECK(K64 == K2, "s600ops: mm shape mismatch: ", self.sizes(), " x ",
              mat2.sizes());
  TORCH_CHECK(M64 >= 0 && K64 >= 0 && N64 >= 0 && M64 <= 2147483647LL &&
                  K64 <= 2147483647LL && N64 <= 2147483647LL,
              "s600ops: mm shape too large: ", self.sizes(), " x ",
              mat2.sizes());
  const int K = static_cast<int>(K64);
  const int N = static_cast<int>(N64);
  TORCH_CHECK(M64 > 0, "s600ops: mm only supports M >= 1, got M=", M64);

  // Normalize A to contiguous row-major (native device-side copy, no CPU
  // op). Weights normally stay contiguous; non-contiguous A is rare and small.
  const at::Tensor a_contig = self.is_contiguous() ? self : self.contiguous();
  TORCH_CHECK(a_contig.is_contiguous() && a_contig.data_ptr() != nullptr,
              "s600ops: mm could not make A contiguous");

  // B layout: contiguous K x N (b_nk=0, PyTorch mm(A, B)); or an N x K
  // contiguous weight viewed as B = weight.t() (b_nk=1, nn.Linear). Both
  // have a contiguous N*K/ K*N region at data_ptr(), which is what
  // s600_tae_mm_f16_weight_prepare expects.
  int b_nk = 0;
  const bool b_contig = mat2.is_contiguous();
  const bool b_transposed = mat2.stride(0) == 1 && mat2.stride(1) == K;
  if (b_contig) {
    b_nk = 0;
  } else if (b_transposed) {
    b_nk = 1;
  } else {
    TORCH_CHECK(false,
                "s600ops: mm only supports B contiguous KxN or contiguous NxK "
                "transposed view (strides (1,K)); got shape ", mat2.sizes(),
                " strides ", mat2.strides());
  }
  const uint16_t* b_ptr =
      reinterpret_cast<const uint16_t*>(mat2.const_data_ptr());
  TORCH_CHECK(b_ptr != nullptr, "s600ops: mm mat2 has a null data pointer");

  std::lock_guard<std::recursive_mutex> lock(s600::RuntimeMutex());
  Symbols& sym = GetSymbols();
  // The TAE table has M=1 and M=16 kernels. M=1/16 run directly; other M is
  // split into 16-row blocks (rows 2..15 or a block tail are zero-padded to
  // 16; a single tail row uses the M=1 kernel), with A/C row pointers passed
  // as contiguous slices of the caller buffers.
  const bool need_m1 = (M64 == 1) || (M64 % 16 == 1);
  const bool need_m16 = (M64 >= 2);
  if (need_m16) {
    TORCH_CHECK(sym.supported(16, K, N) != 0,
                "s600ops: mm shape M=", M64, ", K=", K, ", N=", N,
                " is not in the TAE fp16 kernel table (Qwen3-0.6B supported "
                "shapes: M in {1,16}, K/N in the Qwen3 projection/lm_head set)");
  }
  if (need_m1) {
    TORCH_CHECK(sym.supported(1, K, N) != 0,
                "s600ops: mm shape M=", M64, ", K=", K, ", N=", N,
                " is not in the TAE fp16 kernel table (M=1 is unsupported "
                "for this K/N)");
  }

  const std::string key =
      std::to_string(reinterpret_cast<uintptr_t>(b_ptr)) + "|" +
      std::to_string(K) + "|" + std::to_string(N) + "|" +
      std::to_string(b_nk);
  WeightCache& cache = GetCache();
  auto it = cache.entries.find(key);
  void* handle = nullptr;
  if (it != cache.entries.end()) {
    handle = it->second.handle;
    Touch(cache, key);
  } else {
    // Evict before preparing so a 1.5 GB lm_head scratch is freed before the
    // new weight's BPU allocation if needed.
    if (cache.entries.size() >= cache.max_entries) {
      // A queued mm may still reference the evicted weight handle. With async
      // enabled this drains the current stream before freeing it; no-op at 0.
      s600::StreamSync("mm_weight_evict");
      Evict(cache, cache.lru.front(), sym.free);
    }
    int rc = sym.prepare(K, N, b_ptr, b_nk, &handle);
    TORCH_CHECK(rc == 0 && handle != nullptr, "s600ops: mm weight_prepare failed (rc=",
                rc, ") for K=", K, ", N=", N, ", b_nk=", b_nk);
    CachedWeight cw;
    cw.weight = mat2;  // keep storage alive so data_ptr cannot be reused
    cw.handle = handle;
    cache.entries.emplace(key, std::move(cw));
    cache.lru.push_back(key);
  }

  at::Tensor out = at::empty({M64, N64}, self.options());
  TORCH_CHECK(out.is_contiguous(), "s600ops: mm output is not contiguous");
  void* ctx = s600::RuntimeContext();
  const uint16_t* a_ptr =
      reinterpret_cast<const uint16_t*>(a_contig.const_data_ptr());
  uint16_t* c_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());
  TORCH_CHECK(a_ptr != nullptr && c_ptr != nullptr,
              "s600ops: mm has a null A/out pointer");
  const size_t row_a_bytes = static_cast<size_t>(K) * sizeof(uint16_t);
  const size_t row_c_bytes = static_cast<size_t>(N) * sizeof(uint16_t);

  if (M64 == 1) {
    int rc = sym.mm(ctx, 1, K, N, a_ptr, handle, c_ptr, nullptr);
    TORCH_CHECK(rc == 0, "s600ops: s600_tae_mm_f16 failed (rc=", rc,
                ") for M=1, K=", K, ", N=", N);
    return out;
  }
  if (M64 == 16) {
    int rc = sym.mm(ctx, 16, K, N, a_ptr, handle, c_ptr, nullptr);
    TORCH_CHECK(rc == 0, "s600ops: s600_tae_mm_f16 failed (rc=", rc,
                ") for M=16, K=", K, ", N=", N);
    return out;
  }

  // General M: 16-row blocks, zero-padding the block tail. The weight handle
  // is independent of M and prepared once above.
  std::unique_ptr<at::Tensor> pad_a_holder;
  std::unique_ptr<at::Tensor> pad_c_holder;
  for (int64_t row = 0; row < M64; row += 16) {
    const int64_t rows = std::min<int64_t>(16, M64 - row);
    if (rows == 16) {
      int rc = sym.mm(ctx, 16, K, N, a_ptr + row * K, handle,
                      c_ptr + row * N, nullptr);
      TORCH_CHECK(rc == 0, "s600ops: s600_tae_mm_f16 failed (rc=", rc,
                  ") for M=16 block at row ", row, ", K=", K, ", N=", N);
      continue;
    }
    if (rows == 1) {
      int rc = sym.mm(ctx, 1, K, N, a_ptr + row * K, handle,
                      c_ptr + row * N, nullptr);
      TORCH_CHECK(rc == 0, "s600ops: s600_tae_mm_f16 failed (rc=", rc,
                  ") for M=1 tail at row ", row, ", K=", K, ", N=", N);
      continue;
    }
    // 2..15 tail rows: pad to 16, run the M=16 kernel, copy the valid rows.
    if (!pad_a_holder) pad_a_holder = std::make_unique<at::Tensor>(
        at::empty({16, K64}, self.options()));
    if (!pad_c_holder) pad_c_holder = std::make_unique<at::Tensor>(
        at::empty({16, N64}, self.options()));
    TORCH_CHECK(pad_a_holder->is_contiguous() && pad_c_holder->is_contiguous(),
                "s600ops: mm pad buffers are not contiguous");
    std::memset(pad_a_holder->data_ptr(), 0,
                static_cast<size_t>(16) * row_a_bytes);
    std::memcpy(pad_a_holder->data_ptr(), a_ptr + row * K,
                static_cast<size_t>(rows) * row_a_bytes);
    std::memset(pad_c_holder->data_ptr(), 0,
                static_cast<size_t>(16) * row_c_bytes);
    int rc = sym.mm(ctx, 16, K, N,
                    reinterpret_cast<const uint16_t*>(pad_a_holder->data_ptr()),
                    handle,
                    reinterpret_cast<uint16_t*>(pad_c_holder->data_ptr()),
                    nullptr);
    TORCH_CHECK(rc == 0, "s600ops: s600_tae_mm_f16 failed (rc=", rc,
                ") for padded M=16 tail at row ", row, ", rows=", rows,
                ", K=", K, ", N=", N);
    std::memcpy(c_ptr + row * N, pad_c_holder->data_ptr(),
                static_cast<size_t>(rows) * row_c_bytes);
  }
  return out;
}

}  // namespace

at::Tensor MmKernelBpu(const at::Tensor& self, const at::Tensor& mat2) {
  return MmF16Impl(self, mat2);
}

}  // namespace flagos
}  // namespace native
}  // namespace at
