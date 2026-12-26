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
#include <chrono>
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
struct TaeBatchJob {
  int M, K, N;
  const uint16_t* a_f16;
  const void* w;
  uint16_t* c_f16;
  float* c_f32;
};
using BatchFn = int (*)(void* const*, int, int, const TaeBatchJob*, double*);
using OpenMultiFn = int (*)(uint32_t, void**);
using CacheStatsFn = int (*)(void*, void*);
struct BatchCacheStats {
  uint64_t hits, misses, evictions, builds, binding_builds, rebinds,
      task_evictions, ntasks;
  uint32_t nsessions;
};

struct Symbols {
  SupportedFn supported = nullptr;
  PrepareFn prepare = nullptr;
  FreeFn free = nullptr;
  MmF16Fn mm = nullptr;
  BatchFn batch = nullptr;
  OpenMultiFn open_multi = nullptr;
  CacheStatsFn cache_stats = nullptr;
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
  s.batch = reinterpret_cast<BatchFn>(load("s600_tae_mm_f16_batch"));
  s.open_multi = reinterpret_cast<OpenMultiFn>(load("s600_open_multi"));
  s.cache_stats = reinterpret_cast<CacheStatsFn>(load("s600_get_cache_stats"));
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

  auto record_mm = [&](int m, int kk, int nn, const uint16_t* a,
                       void* h, uint16_t* c) {
    if (!s600::S600ReplayRecording()) return;
    s600::S600ReplayTask t;
    t.kind = s600::kReplayTaeMm;
    t.i0 = m;
    t.i1 = kk;
    t.i2 = nn;
    t.nbufs = 3;
    t.ptrs[0] = const_cast<uint16_t*>(a);
    t.ptrs[1] = h;
    t.ptrs[2] = c;
    t.sizes[0] = static_cast<size_t>(m) * static_cast<size_t>(kk) * 2;
    t.sizes[2] = static_cast<size_t>(m) * static_cast<size_t>(nn) * 2;
    t.roles[0] = 1;
    t.roles[1] = 8;  // opaque prepared-weight handle, never remap
    t.roles[2] = 2;
    t.name = "tae_mm";
    s600::S600ReplayRecordTask(t);
  };
  if (M64 == 1) {
    record_mm(1, K, N, a_ptr, handle, c_ptr);
    int rc = sym.mm(ctx, 1, K, N, a_ptr, handle, c_ptr, nullptr);
    TORCH_CHECK(rc == 0, "s600ops: s600_tae_mm_f16 failed (rc=", rc,
                ") for M=1, K=", K, ", N=", N);
    return out;
  }
  if (M64 == 16) {
    record_mm(16, K, N, a_ptr, handle, c_ptr);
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
      record_mm(16, K, N, a_ptr + row * K, handle, c_ptr + row * N);
      int rc = sym.mm(ctx, 16, K, N, a_ptr + row * K, handle,
                      c_ptr + row * N, nullptr);
      TORCH_CHECK(rc == 0, "s600ops: s600_tae_mm_f16 failed (rc=", rc,
                  ") for M=16 block at row ", row, ", K=", K, ", N=", N);
      continue;
    }
    if (rows == 1) {
      record_mm(1, K, N, a_ptr + row * K, handle, c_ptr + row * N);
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
    record_mm(16, K, N,
              reinterpret_cast<const uint16_t*>(pad_a_holder->data_ptr()),
              handle,
              reinterpret_cast<uint16_t*>(pad_c_holder->data_ptr()));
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

namespace {
struct BatchCtxState {
  void* ctxs[4] = {nullptr, nullptr, nullptr, nullptr};
  int ncores = 0;
  bool tried = false;
};
BatchCtxState& GetBatchCtxState() {
  static BatchCtxState state;
  return state;
}
// Lazily open the shared core-bound contexts used by TAE batch jobs; the
// returned handles are also reused by multi-core prefill attention.
void EnsureBatchCtxState(Symbols& sym, int want_req) {
  BatchCtxState& st = GetBatchCtxState();
  if (st.tried) return;
  st.tried = true;
  const int want = want_req > 0 ? want_req : 4;
  int n = 0;
  if (want > 1) {
    n = sym.open_multi(static_cast<uint32_t>(want), st.ctxs);
  }
  if (n < 1) {
    // Fallback: one core-bound context; batch still works serially.
    n = sym.open_multi(1, st.ctxs);
  }
  if (n < 1) {
    st.ctxs[0] = s600::RuntimeContext();
    n = 1;
  }
  st.ncores = n;
}
struct BatchProfileState {
  uint64_t calls = 0, jobs = 0, prep_ns = 0, batch_ns = 0, total_ns = 0,
           reported_us = 0;
};
BatchProfileState& GetBatchProfileState() {
  static BatchProfileState state;
  return state;
}

void* PrepareWeightForBatch(const at::Tensor& mat2, int K, int N,
                            Symbols& sym) {
  const uint16_t* b_ptr = nullptr;
  int b_nk = 0;
  bool ok = false;
  if (mat2.dim() == 2 && mat2.is_contiguous() && mat2.size(0) == N &&
      mat2.size(1) == K) {
    // nn.Linear weight [N, K] contiguous: treat as B = weight.t().
    b_nk = 1;
    b_ptr = reinterpret_cast<const uint16_t*>(mat2.const_data_ptr());
    ok = true;
  } else if (mat2.dim() == 2 && mat2.is_contiguous() && mat2.size(0) == K &&
             mat2.size(1) == N) {
    b_nk = 0;
    b_ptr = reinterpret_cast<const uint16_t*>(mat2.const_data_ptr());
    ok = true;
  } else if (mat2.dim() == 2 && mat2.stride(0) == 1 && mat2.stride(1) == K &&
             mat2.size(0) == K && mat2.size(1) == N) {
    b_nk = 1;
    b_ptr = reinterpret_cast<const uint16_t*>(mat2.const_data_ptr());
    ok = true;
  }
  TORCH_CHECK(ok, "s600ops: tae batch weight must be contiguous [N,K] or [K,N] "
                  "or transposed view (K,N) with strides (1,K); got shape ",
              mat2.sizes(), " strides ", mat2.strides());
  TORCH_CHECK(mat2.scalar_type() == at::kHalf,
              "s600ops: tae batch weight must be float16");
  const std::string key =
      std::to_string(reinterpret_cast<uintptr_t>(b_ptr)) + "|" +
      std::to_string(K) + "|" + std::to_string(N) + "|" +
      std::to_string(b_nk);
  WeightCache& cache = GetCache();
  auto it = cache.entries.find(key);
  if (it != cache.entries.end()) {
    Touch(cache, key);
    return it->second.handle;
  }
  if (cache.entries.size() >= cache.max_entries) {
    TORCH_CHECK(sym.free != nullptr, "s600ops: tae batch missing weight_free");
    Evict(cache, cache.lru.front(), sym.free);
  }
  void* handle = nullptr;
  int rc = sym.prepare(K, N, b_ptr, b_nk, &handle);
  TORCH_CHECK(rc == 0 && handle != nullptr,
              "s600ops: tae batch weight_prepare failed (rc=", rc,
              ") for K=", K, ", N=", N, ", b_nk=", b_nk);
  CachedWeight cw;
  cw.weight = mat2;
  cw.handle = handle;
  cache.entries.emplace(key, std::move(cw));
  cache.lru.push_back(key);
  return handle;
}
}  // namespace

std::vector<at::Tensor> TaeMmBatchImpl(const std::vector<at::Tensor>& inputs,
                                       const std::vector<at::Tensor>& weights,
                                       int ncores,
                                       const std::vector<at::Tensor>* outputs) {
  TORCH_CHECK(!inputs.empty() && inputs.size() == weights.size(),
              "s600ops: tae batch expects equal non-empty inputs/weights");
  TORCH_CHECK(inputs.size() <= 16, "s600ops: tae batch supports <=16 jobs");
  const auto prof0 = std::chrono::steady_clock::now();
  std::lock_guard<std::recursive_mutex> lock(s600::RuntimeMutex());
  Symbols& sym = GetSymbols();
  TORCH_CHECK(sym.batch && sym.open_multi && sym.cache_stats,
              "s600ops: libs600ops is missing batch/open_multi/cache_stats");
  BatchCtxState& st = GetBatchCtxState();
  EnsureBatchCtxState(sym, ncores);
  const int n_jobs = static_cast<int>(inputs.size());
  std::vector<at::Tensor> a_hold(n_jobs), c_hold(n_jobs);
  std::vector<const uint16_t*> a_ptrs(n_jobs);
  std::vector<void*> handles(n_jobs);
  std::vector<TaeBatchJob> jobs(n_jobs);
  for (int i = 0; i < n_jobs; ++i) {
    const at::Tensor& x = inputs[i];
    const at::Tensor& w = weights[i];
    TORCH_CHECK(x.scalar_type() == at::kHalf, "s600ops: tae batch A must be f16");
    TORCH_CHECK(x.dim() >= 1 && x.dim() <= 4,
                "s600ops: tae batch A must be [M,K] / [1,M,K] / [1,1,K]");
    TORCH_CHECK(w.dim() == 2, "s600ops: tae batch weight must be 2-D");
    const int64_t last = x.size(-1);
    int64_t K = 0, N = 0;
    if (w.size(1) == last) {
      K = w.size(1);
      N = w.size(0);
    } else if (w.size(0) == last) {
      K = w.size(0);
      N = w.size(1);
    } else {
      TORCH_CHECK(false, "s600ops: tae batch weight shape ", w.sizes(),
                  " incompatible with A last dim ", last);
    }
    TORCH_CHECK(K > 0 && K <= 2147483647LL, "s600ops: tae batch bad K=", K);
    TORCH_CHECK(x.numel() % K == 0, "s600ops: tae batch A numel ", x.numel(),
                " is not a multiple of K=", K);
    const int64_t M = x.numel() / K;
    TORCH_CHECK(M == 1 || M == 16,
                "s600ops: tae batch supports M=1 or M=16 only, got M=", M,
                " (A shape ", x.sizes(), ")");
    a_hold[i] = x.is_contiguous() ? x : x.contiguous();
    a_ptrs[i] = reinterpret_cast<const uint16_t*>(a_hold[i].const_data_ptr());
    handles[i] = PrepareWeightForBatch(w, static_cast<int>(K),
                                       static_cast<int>(N), sym);
    if (outputs != nullptr) {
      TORCH_CHECK(outputs->size() == inputs.size(),
                  "s600ops: tae batch outputs length mismatch");
      const at::Tensor& o = (*outputs)[i];
      TORCH_CHECK(o.scalar_type() == at::kHalf && o.is_contiguous() &&
                      o.numel() == M * N && o.device() == x.device(),
                  "s600ops: tae batch output ", i,
                  " must be contiguous f16 with numel=", M * N, " on flagos");
      c_hold[i] = o;
    } else {
      c_hold[i] = at::empty({M, N}, x.options());
    }
    jobs[i].M = static_cast<int>(M);
    jobs[i].K = static_cast<int>(K);
    jobs[i].N = static_cast<int>(N);
    jobs[i].a_f16 = a_ptrs[i];
    jobs[i].w = handles[i];
    jobs[i].c_f16 =
        reinterpret_cast<uint16_t*>(c_hold[i].data_ptr());
    jobs[i].c_f32 = nullptr;
  }
  const auto prof1 = std::chrono::steady_clock::now();
  double time_us = 0.0;
  int rc = sym.batch(st.ctxs, st.ncores, n_jobs, jobs.data(), &time_us);
  const auto prof2 = std::chrono::steady_clock::now();
  {
    BatchProfileState& ps = GetBatchProfileState();
    ps.calls += 1;
    ps.jobs += static_cast<uint64_t>(n_jobs);
    ps.prep_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                      prof1 - prof0).count();
    ps.batch_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                       prof2 - prof1).count();
    ps.total_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                       prof2 - prof0).count();
    if (time_us > 0) ps.reported_us += static_cast<uint64_t>(time_us);
  }
  TORCH_CHECK(rc == 0, "s600ops: s600_tae_mm_f16_batch failed (rc=", rc,
              ") n_jobs=", n_jobs, " ncores=", st.ncores);
  return c_hold;
}

std::vector<uint64_t> TaeMmBatchProfileImpl(bool reset) {
  std::lock_guard<std::recursive_mutex> lock(s600::RuntimeMutex());
  BatchProfileState& ps = GetBatchProfileState();
  std::vector<uint64_t> out{ps.calls, ps.jobs, ps.prep_ns, ps.batch_ns,
                            ps.total_ns, ps.reported_us};
  if (reset) ps = BatchProfileState{};
  return out;
}

std::vector<std::vector<uint64_t>> TaeMmBatchStatsImpl() {
  std::lock_guard<std::recursive_mutex> lock(s600::RuntimeMutex());
  Symbols& sym = GetSymbols();
  BatchCtxState& st = GetBatchCtxState();
  std::vector<std::vector<uint64_t>> out;
  if (!st.tried || !sym.cache_stats) return out;
  for (int i = 0; i < st.ncores; ++i) {
    BatchCacheStats cs{};
    if (sym.cache_stats(st.ctxs[i], &cs) != 0) {
      out.emplace_back();
      continue;
    }
    out.push_back({cs.hits, cs.misses, cs.evictions, cs.builds,
                   cs.binding_builds, cs.rebinds, cs.task_evictions,
                   cs.ntasks, cs.nsessions});
  }
  return out;
}

int TaeBatchContextsImpl(void** out, int want) {
  if (out == nullptr || want < 1) return 0;
  Symbols& sym = GetSymbols();
  if (sym.open_multi == nullptr) return 0;
  EnsureBatchCtxState(sym, want);
  BatchCtxState& st = GetBatchCtxState();
  const int n = st.ncores < want ? st.ncores : want;
  for (int i = 0; i < n; ++i) out[i] = st.ctxs[i];
  return n;
}

}  // namespace flagos
}  // namespace native
}  // namespace at

namespace flagos {
namespace bpu {
namespace s600 {
namespace {
using BmmF16QkFn = int (*)(void*, int, const uint16_t*, const uint16_t*, int,
                           size_t, float, float*);
using BmmF16PvFn = int (*)(void*, int, const float*, const uint16_t*, int,
                           size_t, uint16_t*);
using BmmF16PvF32Fn = int (*)(void*, int, const float*, const uint16_t*, int,
                              size_t, float*);
using StreamCreateFn = void* (*)(void*);
using PlanCreateFn = int (*)(void*, void*, void**);
using PlanDestroyFn = void (*)(void*);
using QkSubmitFn = int (*)(void*, int, const uint16_t*, const uint16_t*, int,
                           size_t, float);
using QkFinishFn = int (*)(void*, float*);
using PvSubmitFn = int (*)(void*, int, const float*, const uint16_t*, int,
                           size_t);
using PvFinishFn = int (*)(void*, uint16_t*);
struct BmmF16Syms {
  BmmF16QkFn qk = nullptr;
  BmmF16PvFn pv = nullptr;
  BmmF16PvF32Fn pv_f32 = nullptr;
  StreamCreateFn stream_create = nullptr;
  PlanCreateFn plan_create = nullptr;
  PlanDestroyFn plan_destroy = nullptr;
  QkSubmitFn qk_submit = nullptr;
  QkFinishFn qk_finish = nullptr;
  PvSubmitFn pv_submit = nullptr;
  PvFinishFn pv_finish = nullptr;
  void* plan = nullptr;
  bool plan_tried = false;
  bool tried = false;
};
BmmF16Syms& GetBmmF16Syms() {
  static BmmF16Syms s;
  if (!s.tried) {
    s.tried = true;
    void* lib = s600::LibraryHandle();
    if (lib) {
      s.qk = reinterpret_cast<BmmF16QkFn>(dlsym(lib, "s600_tae_bmm_f16_qk"));
      s.pv = reinterpret_cast<BmmF16PvFn>(dlsym(lib, "s600_tae_bmm_f16_pv"));
      s.pv_f32 = reinterpret_cast<BmmF16PvF32Fn>(
          dlsym(lib, "s600_tae_bmm_f16_pv_f32"));
      s.stream_create =
          reinterpret_cast<StreamCreateFn>(dlsym(lib, "s600_stream_create"));
      s.plan_create = reinterpret_cast<PlanCreateFn>(
          dlsym(lib, "s600_tae_bmm_f16_plan_create"));
      s.plan_destroy = reinterpret_cast<PlanDestroyFn>(
          dlsym(lib, "s600_tae_bmm_f16_plan_destroy"));
      s.qk_submit =
          reinterpret_cast<QkSubmitFn>(dlsym(lib, "s600_tae_bmm_f16_qk_submit"));
      s.qk_finish = reinterpret_cast<QkFinishFn>(
          dlsym(lib, "s600_tae_bmm_f16_qk_finish"));
      s.pv_submit =
          reinterpret_cast<PvSubmitFn>(dlsym(lib, "s600_tae_bmm_f16_pv_submit"));
      s.pv_finish = reinterpret_cast<PvFinishFn>(
          dlsym(lib, "s600_tae_bmm_f16_pv_finish"));
    }
  }
  return s;
}
}  // namespace
FLAGOS_EXPORT bool TaeBmmF32MultiAvailable() {
  void* lib = s600::LibraryHandle();
  if (!lib) return false;
  return dlsym(lib, "s600_tae_bmm_f32_multi") != nullptr &&
         dlsym(lib, "s600_open_multi") != nullptr;
}

FLAGOS_EXPORT bool TaeBmmF32Multi(const at::Tensor& a, const at::Tensor& b,
                                  at::Tensor& c, int B, int M, int K, int N) {
  TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat &&
                  c.scalar_type() == at::kFloat,
              "s600ops: bmm_f32_multi expects f32 tensors");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && c.is_contiguous(),
              "s600ops: bmm_f32_multi expects contiguous tensors");
  TORCH_CHECK(B > 0 && M > 0 && K > 0 && N > 0, "s600ops: bad multi bmm dims");
  TORCH_CHECK(a.numel() == static_cast<int64_t>(B) * M * K &&
                  b.numel() == static_cast<int64_t>(B) * K * N &&
                  c.numel() == static_cast<int64_t>(B) * M * N,
              "s600ops: bmm_f32_multi shape mismatch");
  void* lib = s600::LibraryHandle();
  if (!lib) return false;
  using OpenMultiFn = int (*)(uint32_t, void**);
  using MultiFn = int (*)(void* const*, int, int, int, int, int,
                          const float*, const float*, float*);
  auto open_multi = reinterpret_cast<OpenMultiFn>(dlsym(lib, "s600_open_multi"));
  auto multi = reinterpret_cast<MultiFn>(dlsym(lib, "s600_tae_bmm_f32_multi"));
  if (!open_multi || !multi) return false;
  static void* ctxs[4] = {nullptr, nullptr, nullptr, nullptr};
  static int ncores = 0;
  if (ncores == 0) {
    int n = open_multi(4, ctxs);
    if (n < 1) return false;
    ncores = n;
  }
  std::lock_guard<std::recursive_mutex> lock(s600::RuntimeMutex());
  const int rc = multi(ctxs, ncores, B, M, K, N,
                       reinterpret_cast<const float*>(a.const_data_ptr()),
                       reinterpret_cast<const float*>(b.const_data_ptr()),
                       reinterpret_cast<float*>(c.data_ptr()));
  return rc == 0;
}

FLAGOS_EXPORT bool TaeBmmF16Available() {
  BmmF16Syms& s = GetBmmF16Syms();
  return s.qk != nullptr && s.pv != nullptr;
}
FLAGOS_EXPORT bool TaeBmmF16AsyncAvailable() {
  BmmF16Syms& s = GetBmmF16Syms();
  return s.stream_create && s.plan_create && s.qk_submit && s.qk_finish &&
         s.pv_submit && s.pv_finish;
}
namespace {
void* EnsureBmmF16Plan(BmmF16Syms& s) {
  if (!s.plan_tried) {
    s.plan_tried = true;
    if (s.stream_create && s.plan_create) {
      void* st = s.stream_create(s600::RuntimeContext());
      if (st) {
        void* plan = nullptr;
        if (s.plan_create(s600::RuntimeContext(), st, &plan) == 0)
          s.plan = plan;
      }
    }
  }
  return s.plan;
}
void CheckQkSubmit(const at::Tensor& q, const at::Tensor& k_base, int L,
                   int nkv, int64_t stride) {
  TORCH_CHECK(q.scalar_type() == at::kHalf && q.is_contiguous() &&
                  q.numel() == 16 * 128,
              "s600ops: bmm_f16_qk_submit q must be contiguous f16 [16,128]");
  TORCH_CHECK(k_base.scalar_type() == at::kHalf && k_base.is_contiguous(),
              "s600ops: bmm_f16_qk_submit k must be contiguous f16 head-major");
  TORCH_CHECK(L >= 1 && nkv >= 1 && nkv <= 16 && stride >= 128,
              "s600ops: bad bmm_f16_qk_submit args");
}
void CheckPvSubmit(const at::Tensor& probs, const at::Tensor& v_base, int L,
                   int nkv, int64_t stride) {
  TORCH_CHECK(probs.scalar_type() == at::kFloat && probs.is_contiguous() &&
                  probs.numel() == static_cast<int64_t>(16) * L,
              "s600ops: bmm_f16_pv_submit probs must be contiguous f32 [16,L]");
  TORCH_CHECK(v_base.scalar_type() == at::kHalf && v_base.is_contiguous(),
              "s600ops: bmm_f16_pv_submit v must be contiguous f16 head-major");
  TORCH_CHECK(L >= 1 && nkv >= 1 && nkv <= 16 && stride >= 128,
              "s600ops: bad bmm_f16_pv_submit args");
}
}  // namespace
FLAGOS_EXPORT void TaeBmmF16QkSubmit(const at::Tensor& q,
                                     const at::Tensor& k_base, int L,
                                     int n_kv_heads, int64_t k_head_stride,
                                     float scale) {
  BmmF16Syms& s = GetBmmF16Syms();
  TORCH_CHECK(s.qk_submit && s.qk_finish,
              "s600ops: f16 bmm async API is missing");
  CheckQkSubmit(q, k_base, L, n_kv_heads, k_head_stride);
  s600::AsyncCtxSync();
  std::lock_guard<std::recursive_mutex> lock(s600::RuntimeMutex());
  void* plan = EnsureBmmF16Plan(s);
  TORCH_CHECK(plan != nullptr, "s600ops: f16 bmm plan create failed");
  int rc = s.qk_submit(plan, L,
                       reinterpret_cast<const uint16_t*>(q.const_data_ptr()),
                       reinterpret_cast<const uint16_t*>(k_base.const_data_ptr()),
                       n_kv_heads, static_cast<size_t>(k_head_stride), scale);
  TORCH_CHECK(rc == 0, "s600ops: s600_tae_bmm_f16_qk_submit failed (rc=", rc,
              ") L=", L);
}
FLAGOS_EXPORT void TaeBmmF16QkFinish(at::Tensor& scores, int L) {
  BmmF16Syms& s = GetBmmF16Syms();
  TORCH_CHECK(s.qk_finish, "s600ops: f16 bmm async API is missing");
  TORCH_CHECK(scores.scalar_type() == at::kFloat && scores.is_contiguous() &&
                  scores.numel() == static_cast<int64_t>(16) * L,
              "s600ops: bmm_f16_qk_finish scores must be contiguous f32 [16,L]");
  std::lock_guard<std::recursive_mutex> lock(s600::RuntimeMutex());
  void* plan = EnsureBmmF16Plan(s);
  TORCH_CHECK(plan != nullptr, "s600ops: f16 bmm plan create failed");
  int rc = s.qk_finish(plan, reinterpret_cast<float*>(scores.data_ptr()));
  TORCH_CHECK(rc == 0, "s600ops: s600_tae_bmm_f16_qk_finish failed (rc=", rc,
              ") L=", L);
}
FLAGOS_EXPORT void TaeBmmF16PvSubmit(const at::Tensor& probs,
                                     const at::Tensor& v_base, int L,
                                     int n_kv_heads, int64_t v_head_stride) {
  BmmF16Syms& s = GetBmmF16Syms();
  TORCH_CHECK(s.pv_submit && s.pv_finish,
              "s600ops: f16 bmm async API is missing");
  CheckPvSubmit(probs, v_base, L, n_kv_heads, v_head_stride);
  s600::AsyncCtxSync();
  std::lock_guard<std::recursive_mutex> lock(s600::RuntimeMutex());
  void* plan = EnsureBmmF16Plan(s);
  TORCH_CHECK(plan != nullptr, "s600ops: f16 bmm plan create failed");
  int rc = s.pv_submit(plan, L,
                       reinterpret_cast<const float*>(probs.const_data_ptr()),
                       reinterpret_cast<const uint16_t*>(v_base.const_data_ptr()),
                       n_kv_heads, static_cast<size_t>(v_head_stride));
  TORCH_CHECK(rc == 0, "s600ops: s600_tae_bmm_f16_pv_submit failed (rc=", rc,
              ") L=", L);
}
FLAGOS_EXPORT void TaeBmmF16PvFinish(at::Tensor& out) {
  BmmF16Syms& s = GetBmmF16Syms();
  TORCH_CHECK(s.pv_finish, "s600ops: f16 bmm async API is missing");
  TORCH_CHECK(out.scalar_type() == at::kHalf && out.is_contiguous() &&
                  out.numel() == 16 * 128,
              "s600ops: bmm_f16_pv_finish out must be contiguous f16 [16,128]");
  std::lock_guard<std::recursive_mutex> lock(s600::RuntimeMutex());
  void* plan = EnsureBmmF16Plan(s);
  TORCH_CHECK(plan != nullptr, "s600ops: f16 bmm plan create failed");
  int rc = s.pv_finish(plan, reinterpret_cast<uint16_t*>(out.data_ptr()));
  TORCH_CHECK(rc == 0, "s600ops: s600_tae_bmm_f16_pv_finish failed (rc=", rc,
              ")");
}
FLAGOS_EXPORT void TaeAttnF16(const at::Tensor& q, const at::Tensor& k_base,
                             const at::Tensor& v_base, at::Tensor& out,
                             int L, int n_kv_heads, int64_t stride, float scale) {
  std::lock_guard<std::recursive_mutex> lock(s600::RuntimeMutex());
  static at::Tensor scores_buf, probs_buf;
  const int64_t need = static_cast<int64_t>(16) * L;
  if (!scores_buf.defined() || scores_buf.device() != q.device() ||
      scores_buf.numel() < need) {
    scores_buf = at::empty({need}, q.options().dtype(at::kFloat));
    probs_buf = at::empty({need}, q.options().dtype(at::kFloat));
  }
  at::Tensor scores = scores_buf.narrow(0, 0, need).view({16, L});
  at::Tensor probs = probs_buf.narrow(0, 0, need).view({16, L});
  TaeBmmF16Qk(q, k_base, scores, L, n_kv_heads, stride, scale);
  at::_softmax_out(probs, scores, -1, false);
  TaeBmmF16Pv(probs, v_base, out, L, n_kv_heads, stride);
}

FLAGOS_EXPORT bool TaeBmmF16PvF32Available() {
  BmmF16Syms& s = GetBmmF16Syms();
  return s.qk != nullptr && s.pv_f32 != nullptr;
}
FLAGOS_EXPORT void TaeBmmF16PvF32(const at::Tensor& probs,
                                   const at::Tensor& v_base, at::Tensor& out,
                                   int L, int n_kv_heads,
                                   int64_t v_head_stride) {
  BmmF16Syms& s = GetBmmF16Syms();
  TORCH_CHECK(s.pv_f32 != nullptr,
              "s600ops: s600_tae_bmm_f16_pv_f32 is missing");
  TORCH_CHECK(probs.scalar_type() == at::kFloat && probs.is_contiguous() &&
                  probs.numel() == static_cast<int64_t>(16) * L,
              "s600ops: bmm_f16_pv_f32 probs must be contiguous f32 [16,L]");
  TORCH_CHECK(v_base.scalar_type() == at::kHalf && v_base.is_contiguous(),
              "s600ops: bmm_f16_pv_f32 v must be contiguous f16 head-major");
  TORCH_CHECK(out.scalar_type() == at::kFloat && out.is_contiguous() &&
                  out.numel() == 16 * 128,
              "s600ops: bmm_f16_pv_f32 out must be contiguous f32 [16,128]");
  TORCH_CHECK(L >= 1 && L <= 2147483647, "s600ops: bad L=", L);
  TORCH_CHECK(n_kv_heads >= 1 && n_kv_heads <= 16 &&
                  v_head_stride >= 128,
              "s600ops: bad n_kv_heads/stride");
  std::lock_guard<std::recursive_mutex> lock(s600::RuntimeMutex());
  s600::AsyncCtxSync();
  int rc = s.pv_f32(s600::RuntimeContext(), L,
                    reinterpret_cast<const float*>(probs.const_data_ptr()),
                    reinterpret_cast<const uint16_t*>(v_base.const_data_ptr()),
                    n_kv_heads, static_cast<size_t>(v_head_stride),
                    reinterpret_cast<float*>(out.data_ptr()));
  TORCH_CHECK(rc == 0, "s600ops: s600_tae_bmm_f16_pv_f32 failed (rc=", rc,
              ") L=", L);
  s600::AsyncCtxSync();
}
FLAGOS_EXPORT void TaeBmmF16Qk(const at::Tensor& q, const at::Tensor& k_base,
                               at::Tensor& scores, int L, int n_kv_heads,
                               int64_t k_head_stride, float scale) {
  BmmF16Syms& s = GetBmmF16Syms();
  TORCH_CHECK(s.qk != nullptr, "s600ops: s600_tae_bmm_f16_qk is missing");
  TORCH_CHECK(q.scalar_type() == at::kHalf && q.is_contiguous() &&
                  q.numel() == 16 * 128,
              "s600ops: bmm_f16_qk q must be contiguous f16 [16,128]");
  TORCH_CHECK(k_base.scalar_type() == at::kHalf && k_base.is_contiguous(),
              "s600ops: bmm_f16_qk k must be contiguous f16 head-major");
  TORCH_CHECK(scores.scalar_type() == at::kFloat && scores.is_contiguous() &&
                  scores.numel() == static_cast<int64_t>(16) * L,
              "s600ops: bmm_f16_qk scores must be contiguous f32 [16,L]");
  TORCH_CHECK(L >= 1 && L <= 2147483647, "s600ops: bad L=", L);
  TORCH_CHECK(n_kv_heads >= 1 && n_kv_heads <= 16 &&
                  k_head_stride >= 128,
              "s600ops: bad n_kv_heads/stride");
  std::lock_guard<std::recursive_mutex> lock(s600::RuntimeMutex());
  const char* aenv = std::getenv("FLAGOS_S600_ASYNC");
  const bool need_sync = aenv != nullptr && std::strcmp(aenv, "0") != 0;
  if (need_sync) s600::AsyncCtxSync();
  int rc = s.qk(s600::RuntimeContext(), L,
                reinterpret_cast<const uint16_t*>(q.const_data_ptr()),
                reinterpret_cast<const uint16_t*>(k_base.const_data_ptr()),
                n_kv_heads, static_cast<size_t>(k_head_stride), scale,
                reinterpret_cast<float*>(scores.data_ptr()));
  TORCH_CHECK(rc == 0, "s600ops: s600_tae_bmm_f16_qk failed (rc=", rc,
              ") L=", L, " n_kv_heads=", n_kv_heads);
}
FLAGOS_EXPORT void TaeBmmF16Pv(const at::Tensor& probs, const at::Tensor& v_base,
                               at::Tensor& out, int L, int n_kv_heads,
                               int64_t v_head_stride) {
  BmmF16Syms& s = GetBmmF16Syms();
  TORCH_CHECK(s.pv != nullptr, "s600ops: s600_tae_bmm_f16_pv is missing");
  TORCH_CHECK(probs.scalar_type() == at::kFloat && probs.is_contiguous() &&
                  probs.numel() == static_cast<int64_t>(16) * L,
              "s600ops: bmm_f16_pv probs must be contiguous f32 [16,L]");
  TORCH_CHECK(v_base.scalar_type() == at::kHalf && v_base.is_contiguous(),
              "s600ops: bmm_f16_pv v must be contiguous f16 head-major");
  TORCH_CHECK(out.scalar_type() == at::kHalf && out.is_contiguous() &&
                  out.numel() == 16 * 128,
              "s600ops: bmm_f16_pv out must be contiguous f16 [16,128]");
  TORCH_CHECK(L >= 1 && L <= 2147483647, "s600ops: bad L=", L);
  TORCH_CHECK(n_kv_heads >= 1 && n_kv_heads <= 16 &&
                  v_head_stride >= 128,
              "s600ops: bad n_kv_heads/stride");
  std::lock_guard<std::recursive_mutex> lock(s600::RuntimeMutex());
  const char* aenv = std::getenv("FLAGOS_S600_ASYNC");
  const bool need_sync = aenv != nullptr && std::strcmp(aenv, "0") != 0;
  if (need_sync) s600::AsyncCtxSync();
  int rc = s.pv(s600::RuntimeContext(), L,
                reinterpret_cast<const float*>(probs.const_data_ptr()),
                reinterpret_cast<const uint16_t*>(v_base.const_data_ptr()),
                n_kv_heads, static_cast<size_t>(v_head_stride),
                reinterpret_cast<uint16_t*>(out.data_ptr()));
  TORCH_CHECK(rc == 0, "s600ops: s600_tae_bmm_f16_pv failed (rc=", rc,
              ") L=", L, " n_kv_heads=", n_kv_heads);
}
FLAGOS_EXPORT std::vector<at::Tensor> TaeMmBatch(const std::vector<at::Tensor>& inputs,
                                   const std::vector<at::Tensor>& weights,
                                   int ncores) {
  return at::native::flagos::TaeMmBatchImpl(inputs, weights, ncores, nullptr);
}
FLAGOS_EXPORT std::vector<at::Tensor> TaeMmBatchInto(
    const std::vector<at::Tensor>& inputs,
    const std::vector<at::Tensor>& weights,
    const std::vector<at::Tensor>& outputs, int ncores) {
  return at::native::flagos::TaeMmBatchImpl(inputs, weights, ncores, &outputs);
}
FLAGOS_EXPORT std::vector<std::vector<uint64_t>> TaeMmBatchStats() {
  return at::native::flagos::TaeMmBatchStatsImpl();
}
FLAGOS_EXPORT std::vector<uint64_t> TaeMmBatchProfile(bool reset) {
  return at::native::flagos::TaeMmBatchProfileImpl(reset);
}
FLAGOS_EXPORT int TaeBatchContexts(void** out, int want) {
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  return at::native::flagos::TaeBatchContextsImpl(out, want);
}
}  // namespace s600
}  // namespace bpu
}  // namespace flagos
