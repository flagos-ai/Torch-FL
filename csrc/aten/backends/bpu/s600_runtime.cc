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

#include "s600_runtime.h"

#include <ATen/core/ScalarType.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/narrow.h>
#include <ATen/ops/view.h>
#include <c10/util/Exception.h>
#include <c10/util/Half.h>

#include "s600_elem.h"
#include "s600_stream.h"

#include <dlfcn.h>
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace flagos {
namespace bpu {
namespace s600 {
namespace {

// Must match include/s600ops.h and include/s600vpu.h from s600-ops. They are
// deliberately copied instead of included: the library is an external
// dependency loaded with dlopen, so a build host needs no s600-ops headers.
constexpr uint32_t kImageLen = 0x28000;  // S600_VPU_IMAGE_LEN
constexpr int kUsageIn = 1;
constexpr int kUsageOut = 2;

struct BufDesc {
  uint32_t idx;
  uint64_t size;
  int usage;
};

struct PatchDesc {
  uint8_t kind;
  uint32_t off;
  int32_t buf;
  uint64_t delta;
};

struct RelocDesc {
  uint32_t off;
  uint32_t kind;
};

struct KernelDesc {
  const char* name;
  const uint8_t* blob;
  size_t blob_len;
  const uint8_t* image;
  size_t image_len;
  const BufDesc* bufs;
  size_t nbufs;
  const PatchDesc* patches;
  size_t npatches;
  // Added by s600-ops 1322fd2 (arena image relocation). The VPU/TAE make_n
  // helpers fill these; they must be present or make_n overruns the stack.
  const RelocDesc* reloc;
  size_t nreloc;
};
static_assert(sizeof(KernelDesc) == 88, "s600_kernel_t ABI mismatch");

using OpenFn = void* (*)();
using CloseFn = void (*)(void*);
using RunExtFn = int (*)(void*, const KernelDesc*, void* const*, size_t, double*);
using RunCopyFn = int (*)(void*, const KernelDesc*, const void* const*, size_t,
                          void*, size_t, double*);
using StreamCreateFn = void* (*)(void*);
using StreamDestroyFn = int (*)(void*);
using StreamSyncFn = int (*)(void*);
using CtxSyncFn = int (*)(void*);
using RunExtAsyncFn = int (*)(void*, const KernelDesc*, void* const*, size_t,
                              uint64_t, uint64_t);
using RunAsyncFn = int (*)(void*, const KernelDesc*, const void* const*, size_t,
                           void*, size_t);
struct CacheStatsRaw {
  uint64_t hits;
  uint64_t misses;
  uint64_t evictions;
  uint64_t builds;
  uint64_t binding_builds;
  uint64_t rebinds;
  uint64_t task_evictions;
  uint64_t ntasks;
  uint32_t nsessions;
};
using CacheStatsFn = int (*)(void*, CacheStatsRaw*);
using MakeNFn = int (*)(const char*, int, const char* const*, const char* const*,
                        KernelDesc*, uint8_t*);
using LeakyFn = int (*)(float, int, KernelDesc*, uint8_t*);
using BucketFn = int (*)(const char*, int);
using BufSizeFn = size_t (*)(const char*, int);

bool IsDirectory(const std::string& path) {
  struct stat st {};
  return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::string LibraryPath() {
  if (const char* lib = std::getenv("S600OPS_LIB"); lib && *lib) {
    std::string path(lib);
    if (IsDirectory(path)) {
      return path + "/libs600ops.so";
    }
    return path;
  }
  if (const char* root = std::getenv("S600OPS_ROOT"); root && *root) {
    return std::string(root) + "/libs600ops.so";
  }
  return "libs600ops.so";
}

struct Entry {
  KernelDesc kernel{};
  std::vector<uint8_t> image;
};

class Runtime {
 public:
  static Runtime& Get() {
    static Runtime runtime;
    return runtime;
  }

  // Smallest VPU bucket for `n` elements and its per-buffer byte size.
  struct Shape {
    int bucket;
    size_t nbytes;
  };

  Shape ShapeFor(const std::string& kind, int64_t n, const char* op,
                 const at::Tensor& ref) {
    TORCH_CHECK(n <= 2147483647LL,
                "s600ops: op ", op, " tensor has ", n,
                " elements, too large for a 32-bit VPU bucket");
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    EnsureLoaded();
    Shape shape{0, 0};
    shape.bucket = bucket_n_(kind.c_str(), static_cast<int>(n));
    if (shape.bucket > 0) {
      shape.nbytes = buf_size_(kind.c_str(), static_cast<int>(n));
    }
    TORCH_CHECK(shape.bucket > 0,
                "s600ops: op ", op, " shape ", ref.sizes(), " has ", n,
                " elements, exceeds the largest '", kind, "' bucket (dtype ",
                ref.scalar_type(), ")");
    TORCH_CHECK(shape.nbytes > 0,
                "s600ops: op ", op, " has no buffer size for '", kind,
                "' at n=", n);
    return shape;
  }

  // Build or fetch the cached kernel and submit it. `input_ptrs` are in the
  // kernel's input order (the usage=IN buffers ordered by idx); `out_ptr` is
  // the first usage=OUT buffer. The output must hold `nbytes` bytes.
  void Submit(const std::string& kind, const std::string& op,
              const std::string& unys, int bucket, bool has_slope, float slope,
              const std::vector<void*>& input_ptrs, void* out_ptr,
              const at::Tensor& ref, const char* op_label, size_t out_bytes,
              bool allow_async = false) {
    // Resolve the runtime stream before taking RuntimeMutex: attaching the
    // torch-visible current stream can take the stream-registry lock, and the
    // stream bridge calls back into Runtime when it creates a stream.
    void* async_stream = allow_async ? CurrentRuntimeStream() : nullptr;
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    EnsureLoaded();
    if (!ctx_) {
      ctx_ = open_();
      TORCH_CHECK(ctx_ != nullptr, "s600ops: s600_open() failed");
    }
    std::string key = kind + "|" + op + "|" + unys + "|" +
                      std::to_string(bucket);
    if (has_slope) {
      uint32_t bits = 0;
      std::memcpy(&bits, &slope, sizeof(bits));
      key += "|s" + std::to_string(bits);
    }
    auto it = kernels_.find(key);
    Entry* entry = nullptr;
    if (it == kernels_.end()) {
      auto created = std::make_unique<Entry>();
      created->image.resize(kImageLen);
      const char* ops[4] = {op.c_str(), op.c_str(), op.c_str(), op.c_str()};
      const char* unys_arr[4] = {nullptr, nullptr, nullptr, nullptr};
      const char* const* unys_ptr = nullptr;
      if (!unys.empty()) {
        for (int i = 0; i < 4; ++i) {
          unys_arr[i] = unys.c_str();
        }
        unys_ptr = unys_arr;
      }
      int rc = 0;
      if (kind == "leaky_relu") {
        rc = leaky_(has_slope ? slope : 0.01f, bucket, &created->kernel,
                    created->image.data());
      } else {
        rc = make_n_(kind.c_str(), bucket, ops, unys_ptr, &created->kernel,
                     created->image.data());
      }
      TORCH_CHECK(rc == 0, "s600ops: failed to build kernel (kind='", kind,
                  "', op='", op, "', bucket=", bucket, ", slope=",
                  has_slope ? std::to_string(slope) : std::string("-"), ")");
      // Keep the image pointer owned by this entry's vector (the builder
      // stores it in kernel.image; assert the invariant for clarity).
      TORCH_CHECK(created->kernel.image == created->image.data(),
                  "s600ops: builder did not keep the caller image buffer");
      entry = created.get();
      kernels_.emplace(key, std::move(created));
    } else {
      entry = it->second.get();
    }

    const KernelDesc& k = entry->kernel;
    if (allow_async && async_stream == nullptr) {
      // The caller skipped its pre-op sync expecting an async enqueue, but the
      // current stream has no runtime stream (e.g. an older libs600ops dropped
      // the async symbols between checks). Drain before the synchronous path.
      StreamSync("async_fallback");
      allow_async = false;
    }
    bool has_workspace = false;
    for (size_t i = 0; i < k.nbufs; ++i) {
      if (k.bufs[i].usage & 4) {
        has_workspace = true;
        break;
      }
    }
    if (allow_async && has_workspace) {
      // Workspaces are host-zeroed before submission. Drain pending work, then
      // run this op synchronously so the workspace can stay local.
      StreamSync("ext_workspace");
      allow_async = false;
      async_stream = nullptr;
    }
    // The copy API keeps one fixed device buffer set per session, so its
    // binding never rebinds when caller pointers rotate. With the runtime's
    // binding capacity fixed (s600-ops 3fe1f56) the best Qwen3 mix is 64 KB:
    // warm prefill ~1.26 s / decode ~0.66 s, vs ext (0) 1.22 s / 0.75 s and
    // 256 KB 1.39 s / 0.68 s. Small buckets (<=64 KB) take copy; large ones
    // stay on the zero-copy ext path and its 640-binding cache. Override with
    // FLAGOS_S600_COPY_MAX_BYTES (0 forces ext, 262144 copies every bucket).
    size_t copy_max = copy_max_;
    if (const char* env = std::getenv("FLAGOS_S600_COPY_MAX_BYTES")) {
      char* end = nullptr;
      const long long v = std::strtoll(env, &end, 10);
      if (end != env && v >= 0) copy_max = static_cast<size_t>(v);
    }
    if (run_copy_ && out_bytes > 0 && out_bytes <= copy_max) {
      std::vector<std::pair<size_t, const void*>> ins;
      size_t cin = 0;
      bool cout = false;
      for (size_t i = 0; i < k.nbufs; ++i) {
        const BufDesc& d = k.bufs[i];
        if (d.usage & kUsageOut) {
          TORCH_CHECK(!cout, "s600ops: kernel has more than one output (", op,
                      ")");
          cout = true;
        } else if (d.usage & kUsageIn) {
          TORCH_CHECK(cin < input_ptrs.size(),
                      "s600ops: kernel expects more inputs (", op, ")");
          ins.emplace_back(d.idx, input_ptrs[cin++]);
        }
      }
      TORCH_CHECK(cout, "s600ops: kernel has no output buffer (", op, ")");
      TORCH_CHECK(cin == input_ptrs.size(), "s600ops: kernel expects ", cin,
                  " inputs, got ", input_ptrs.size(), " (", op, ")");
      std::sort(ins.begin(), ins.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
      std::vector<const void*> copy_inputs;
      copy_inputs.reserve(ins.size());
      for (const auto& p : ins) copy_inputs.push_back(p.second);
      if (allow_async && run_async_ != nullptr && async_stream != nullptr) {
        // s600_run_async copies inputs into its ring slot at enqueue but copies
        // the output back only at sync/drain. A later op in this chain that
        // consumes this output (or reuses its buffer) must therefore drain
        // first; the pending range check below enforces that.
        // Copy inputs are host-copied at enqueue and the output is host-written
        // only at drain/sync. Both must be free of any pending async producer
        // (ext or copy); otherwise drain before enqueuing.
        bool overlap = RangeOverlapsPending(pending_copy_out_, out_ptr, out_bytes) ||
                       RangeOverlapsPending(pending_ext_out_, out_ptr, out_bytes);
        for (const void* in : copy_inputs) {
          if (!overlap &&
              (PointerInPending(pending_copy_out_, in) ||
               PointerInPending(pending_ext_out_, in))) {
            overlap = true;
          }
        }
        if (overlap) {
          ++stat_dependency_syncs_;
          StreamSync("async_dependency");
        }
        int rc = run_async_(async_stream, &k, copy_inputs.data(),
                            copy_inputs.size(), out_ptr, out_bytes);
        TORCH_CHECK(rc == 0, "s600ops: s600_run_async failed (rc=", rc,
                    ") for ", op_label ? op_label : op.c_str());
        has_async_work_ = true;
        ++stat_copy_submits_;
        AddPendingRange(pending_copy_out_, out_ptr, out_bytes);
        return;
      }
      if (allow_async) {
        ++stat_fallbacks_;
        StreamSync("async_fallback");
        allow_async = false;
        async_stream = nullptr;
      }
      double time_us = 0.0;
      int rc = run_copy_(ctx_, &k, copy_inputs.data(), copy_inputs.size(),
                         out_ptr, out_bytes, &time_us);
      TORCH_CHECK(rc == 0, "s600ops: s600_run failed (rc=", rc,
                  ") for ", op_label ? op_label : op.c_str());
      return;
    }
    size_t max_idx = 0;
    for (size_t i = 0; i < k.nbufs; ++i) {
      max_idx = std::max<size_t>(max_idx, k.bufs[i].idx);
    }
    std::vector<void*> bufs(max_idx + 1, nullptr);
    std::vector<at::Tensor> workspaces;
    const int64_t itemsize = ref.element_size();
    size_t in_i = 0;
    bool out_set = false;
    for (size_t i = 0; i < k.nbufs; ++i) {
      const BufDesc& d = k.bufs[i];
      if (d.usage & kUsageOut) {
        TORCH_CHECK(!out_set, "s600ops: kernel has more than one output (", op,
                    ")");
        bufs[d.idx] = out_ptr;
        out_set = true;
      } else if (d.usage & kUsageIn) {
        TORCH_CHECK(in_i < input_ptrs.size(), "s600ops: kernel expects more inputs (",
                    op, ")");
        bufs[d.idx] = input_ptrs[in_i++];
      } else if (d.usage & 4) {  // S600_USAGE_WORKSPACE
        // The copy path (s600_run) zeroes every workspace before each call;
        // s600_run_ext expects the caller to supply and clean them. Allocate a
        // fresh zeroed buffer per call so a previous call's scratch never leaks
        // into this one.
        const int64_t elems = static_cast<int64_t>(
            (d.size + static_cast<size_t>(itemsize) - 1) /
            static_cast<size_t>(itemsize));
        at::Tensor ws = at::empty({std::max<int64_t>(elems, 1)}, ref.options());
        std::memset(ws.data_ptr(), 0, static_cast<size_t>(d.size));
        bufs[d.idx] = ws.data_ptr();
        workspaces.push_back(std::move(ws));
      } else {
        TORCH_CHECK(false, "s600ops: unsupported buffer usage ", d.usage,
                    " (", op, ")");
      }
    }
    TORCH_CHECK(out_set, "s600ops: kernel has no output buffer (", op, ")");
    TORCH_CHECK(in_i == input_ptrs.size(), "s600ops: kernel expects ", in_i,
                " inputs, got ", input_ptrs.size(), " (", op, ")");
    if (allow_async && run_ext_async_ != nullptr && async_stream != nullptr) {
      // Ext outputs are written in stream order, so an ext -> ext chain needs
      // no wait (hardware FIFO). What is unsafe is a pending copy-path output:
      // its host buffer is only written during drain/sync.
      bool overlap = RangeOverlapsPending(pending_copy_out_, out_ptr, out_bytes);
      if (!overlap) {
        for (void* buf : bufs) {
          if (PointerInPending(pending_copy_out_, buf)) {
            overlap = true;
            break;
          }
        }
      }
      if (overlap) {
        ++stat_dependency_syncs_;
        StreamSync("async_dependency");
      }
      // Mirror s600_run_ext: CLEAN every present buffer at enqueue and
      // INVALIDATE every output when the task completes during drain/sync.
      uint64_t clean_mask = 0;
      uint64_t invalidate_mask = 0;
      for (size_t i = 0; i < k.nbufs; ++i) {
        const BufDesc& d = k.bufs[i];
        if (d.idx >= 64) continue;
        clean_mask |= (uint64_t{1} << d.idx);
        if (d.usage & kUsageOut) {
          invalidate_mask |= (uint64_t{1} << d.idx);
        }
      }
      int rc = run_ext_async_(async_stream, &k, bufs.data(), bufs.size(),
                              clean_mask, invalidate_mask);
      TORCH_CHECK(rc == 0, "s600ops: s600_run_ext_async failed (rc=", rc,
                  ") for ", op_label ? op_label : op.c_str());
      has_async_work_ = true;
      ++stat_ext_submits_;
      AddPendingRange(pending_ext_out_, out_ptr, out_bytes);
      return;
    }
    if (allow_async) {
      ++stat_fallbacks_;
      StreamSync("async_fallback");
    }
    double time_us = 0.0;
    int rc = run_ext_(ctx_, &k, bufs.data(), bufs.size(), &time_us);
    TORCH_CHECK(rc == 0, "s600ops: s600_run_ext failed (rc=", rc, ") for ",
                op_label ? op_label : op.c_str());
  }

  const char* LastLoadError() const { return load_error_.c_str(); }

  // A bucket-sized buffer filled with one scalar value, cached by (dtype,
  // kernel family/op/bucket, value bits). Scalar overloads reuse it so they
  // never allocate or fill a broadcast scratch per call.
  at::Tensor ScalarBuffer(const at::Tensor& ref, const std::string& key,
                          float value, int64_t elems) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    auto it = scalar_cache_.find(key);
    if (it != scalar_cache_.end()) return it->second;
    StreamSync("scalar_cache_fill");
    at::Tensor s = at::empty({elems}, ref.options());
    if (ref.scalar_type() == at::kFloat) {
      float* p = static_cast<float*>(s.data_ptr());
      for (int64_t i = 0; i < elems; ++i) p[i] = value;
    } else {
      auto* p = static_cast<c10::Half*>(s.data_ptr());
      const c10::Half h = static_cast<c10::Half>(value);
      for (int64_t i = 0; i < elems; ++i) p[i] = h;
    }
    scalar_cache_.emplace(key, s);
    return s;
  }

  bool GetStats(CacheStatsRaw* cache, uint64_t* ext_submits,
                uint64_t* copy_submits, uint64_t* dependency_syncs,
                uint64_t* fallbacks) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    *ext_submits = stat_ext_submits_;
    *copy_submits = stat_copy_submits_;
    *dependency_syncs = stat_dependency_syncs_;
    *fallbacks = stat_fallbacks_;
    if (!cache) return false;
    if (cache_stats_ == nullptr || !ctx_) {
      try {
        EnsureLoaded();
      } catch (const std::exception&) {
        return false;
      }
      if (cache_stats_ == nullptr) return false;
      if (!ctx_) {
        ctx_ = open_();
        if (!ctx_) return false;
      }
    }
    return cache_stats_(ctx_, cache) == 0;
  }

  void ResetStats() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    stat_ext_submits_ = 0;
    stat_copy_submits_ = 0;
    stat_dependency_syncs_ = 0;
    stat_fallbacks_ = 0;
  }

  // --- async runtime bridge (s600_runtime.h) ---------------------------
  bool AsyncAvailable() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    try {
      EnsureLoaded();
    } catch (const std::exception&) {
      return false;
    }
    return AsyncAvailableNoLock();
  }

  void* CreateAsyncStream() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    try {
      EnsureLoaded();
    } catch (const std::exception&) {
      return nullptr;
    }
    if (!AsyncAvailableNoLock()) return nullptr;
    if (!ctx_) {
      ctx_ = open_();
      if (!ctx_) return nullptr;
    }
    return stream_create_(ctx_);
  }

  bool DestroyAsyncStream(void* stream) {
    if (!stream) return true;
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!stream_destroy_) return false;
    return stream_destroy_(stream) == 0;
  }

  bool SyncAsyncStream(void* stream) {
    if (!stream) return true;
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!has_async_work_ || !stream_sync_) return true;
    return stream_sync_(stream) == 0;
  }

  bool SyncAsyncCtx() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!has_async_work_ || !ctx_ || !ctx_sync_) {
      pending_copy_out_.clear();
      pending_ext_out_.clear();
      return true;
    }
    const bool ok = ctx_sync_(ctx_) == 0;
    if (ok) {
      pending_copy_out_.clear();
      pending_ext_out_.clear();
      has_async_work_ = false;
    }
    return ok;
  }

  bool AsyncWorkPending() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    return has_async_work_;
  }

  void ClearPendingRanges() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    pending_copy_out_.clear();
    pending_ext_out_.clear();
  }

  // Companion kernels (s600_mm.cc) hold RuntimeMutex() and then use these.
  std::recursive_mutex& Mutex() { return mutex_; }
  void* LibraryHandleLocked() {
    EnsureLoaded();
    return lib_;
  }
  void* ContextLocked() {
    EnsureLoaded();
    if (!ctx_) {
      ctx_ = open_();
      TORCH_CHECK(ctx_ != nullptr, "s600ops: s600_open() failed");
    }
    return ctx_;
  }

 private:
  Runtime() = default;

  struct PendingRange {
    uintptr_t begin;
    uintptr_t end;
  };

  bool AsyncAvailableNoLock() const {
    return lib_ != nullptr && stream_create_ != nullptr &&
           stream_destroy_ != nullptr && stream_sync_ != nullptr &&
           ctx_sync_ != nullptr && run_ext_async_ != nullptr &&
           run_async_ != nullptr;
  }

  static bool PointerInPending(const std::vector<PendingRange>& ranges,
                               const void* ptr) {
    if (ptr == nullptr) return false;
    const uintptr_t value = reinterpret_cast<uintptr_t>(ptr);
    for (const PendingRange& range : ranges) {
      if (value >= range.begin && value < range.end) return true;
    }
    return false;
  }

  static bool RangeOverlapsPending(const std::vector<PendingRange>& ranges,
                                   const void* ptr, size_t nbytes) {
    if (ptr == nullptr || nbytes == 0) return false;
    const uintptr_t begin = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t end = begin + nbytes;
    for (const PendingRange& range : ranges) {
      if (begin < range.end && range.begin < end) return true;
    }
    return false;
  }

  static void AddPendingRange(std::vector<PendingRange>& ranges,
                              const void* ptr, size_t nbytes) {
    if (ptr == nullptr || nbytes == 0) return;
    const uintptr_t begin = reinterpret_cast<uintptr_t>(ptr);
    ranges.push_back({begin, begin + nbytes});
  }

  void EnsureLoaded() {
    if (lib_ != nullptr || load_attempted_) {
      TORCH_CHECK(lib_ != nullptr, "s600ops: ", load_error_);
      return;
    }
    load_attempted_ = true;
    // dlopen with RTLD_GLOBAL so libs600ops' own libbpu symbol lookups resolve
    // against the process's already-loaded libbpu (the BPU runtime links it).
    const std::string path = LibraryPath();
    lib_ = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!lib_) {
      const char* err = dlerror();
      load_error_ =
          "cannot load " + path +
          " (set S600OPS_LIB to libs600ops.so or S600OPS_ROOT to its "
          "directory; the native S600 backend does not fall back to the CPU): " +
          (err ? err : "unknown dlopen error");
      return;
    }
    auto sym = [&](const char* name) -> void* { return dlsym(lib_, name); };
    open_ = reinterpret_cast<OpenFn>(sym("s600_open"));
    close_ = reinterpret_cast<CloseFn>(sym("s600_close"));
    run_ext_ = reinterpret_cast<RunExtFn>(sym("s600_run_ext"));
    run_copy_ = reinterpret_cast<RunCopyFn>(sym("s600_run"));
    // Async stream API (s600-ops >= cf4d2f7) is optional: older libraries keep
    // running synchronously and the stream layer falls back to placeholder
    // tokens.
    stream_create_ = reinterpret_cast<StreamCreateFn>(sym("s600_stream_create"));
    stream_destroy_ = reinterpret_cast<StreamDestroyFn>(sym("s600_stream_destroy"));
    stream_sync_ = reinterpret_cast<StreamSyncFn>(sym("s600_stream_sync"));
    ctx_sync_ = reinterpret_cast<CtxSyncFn>(sym("s600_ctx_sync"));
    run_ext_async_ = reinterpret_cast<RunExtAsyncFn>(sym("s600_run_ext_async"));
    run_async_ = reinterpret_cast<RunAsyncFn>(sym("s600_run_async"));
    cache_stats_ = reinterpret_cast<CacheStatsFn>(sym("s600_get_cache_stats"));
    make_n_ = reinterpret_cast<MakeNFn>(sym("s600_vpu_kernel_make_n"));
    leaky_ = reinterpret_cast<LeakyFn>(sym("s600_vpu_leaky_relu_make_n_slope"));
    bucket_n_ = reinterpret_cast<BucketFn>(sym("s600_vpu_bucket_n"));
    buf_size_ = reinterpret_cast<BufSizeFn>(sym("s600_vpu_buffer_size"));
    const char* missing = nullptr;
    if (!open_) missing = "s600_open";
    else if (!close_) missing = "s600_close";
    else if (!run_ext_) missing = "s600_run_ext";
    else if (!make_n_) missing = "s600_vpu_kernel_make_n";
    else if (!leaky_) missing = "s600_vpu_leaky_relu_make_n_slope";
    else if (!bucket_n_) missing = "s600_vpu_bucket_n";
    else if (!buf_size_) missing = "s600_vpu_buffer_size";
    (void)close_;
    if (missing) {
      dlclose(lib_);
      lib_ = nullptr;
      load_error_ = std::string("libs600ops is missing symbol ") + missing +
                    " (from " + path + ")";
    }
  }

  void* lib_ = nullptr;
  bool load_attempted_ = false;
  std::string load_error_;
  OpenFn open_ = nullptr;
  CloseFn close_ = nullptr;
  RunExtFn run_ext_ = nullptr;
  RunCopyFn run_copy_ = nullptr;
  StreamCreateFn stream_create_ = nullptr;
  StreamDestroyFn stream_destroy_ = nullptr;
  StreamSyncFn stream_sync_ = nullptr;
  CtxSyncFn ctx_sync_ = nullptr;
  RunExtAsyncFn run_ext_async_ = nullptr;
  RunAsyncFn run_async_ = nullptr;
  CacheStatsFn cache_stats_ = nullptr;
  size_t copy_max_ = 16 * 1024;
  MakeNFn make_n_ = nullptr;
  LeakyFn leaky_ = nullptr;
  BucketFn bucket_n_ = nullptr;
  BufSizeFn buf_size_ = nullptr;
  void* ctx_ = nullptr;
  std::recursive_mutex mutex_;
  std::unordered_map<std::string, std::unique_ptr<Entry>> kernels_;
  std::unordered_map<std::string, at::Tensor> scalar_cache_;
  // Copy-path outputs whose s600_run_async copy-out is deferred until the
  // runtime drains (sync). A later async submission that reads/writes one of
  // these ranges must drain first.
  std::vector<PendingRange> pending_copy_out_;
  std::vector<PendingRange> pending_ext_out_;
  bool has_async_work_ = false;
  uint64_t stat_ext_submits_ = 0;
  uint64_t stat_copy_submits_ = 0;
  uint64_t stat_dependency_syncs_ = 0;
  uint64_t stat_fallbacks_ = 0;
};

// --- shape / dtype helpers ------------------------------------------------

std::string ShapeStr(const std::vector<int64_t>& shape) {
  std::string s = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i) s += ", ";
    s += std::to_string(shape[i]);
  }
  s += "]";
  return s;
}

std::vector<int64_t> BroadcastShape(
    const std::vector<const at::Tensor*>& operands) {
  std::vector<int64_t> out;
  for (const at::Tensor* t : operands) {
    if (t == nullptr) continue;
    const auto sizes = t->sizes();
    const size_t ndim = std::max(out.size(), sizes.size());
    std::vector<int64_t> next(ndim, 1);
    for (size_t i = 0; i < ndim; ++i) {
      const int64_t a = i < ndim - out.size() ? 1 : out[i - (ndim - out.size())];
      const int64_t b = i < ndim - sizes.size() ? 1 : sizes[i - (ndim - sizes.size())];
      TORCH_CHECK(a == b || a == 1 || b == 1,
                  "s600ops: shapes cannot be broadcast: ", ShapeStr(out),
                  " and ", ShapeStr(sizes.vec()));
      next[i] = a == 1 ? b : a;
    }
    out = next;
  }
  return out;
}

int64_t Numel(const std::vector<int64_t>& shape) {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

// Fill `dst` (already zeroed for `nbytes`) with `t` broadcast to `out_shape`,
// multiplied by `scale`. Runs on the host over host-mapped BPU memory; the
// caller submits with s600_run_ext, which cleans the buffers before the VPU
// reads them.
void FillScratch(const at::Tensor& t, double scale, void* dst,
                 const std::vector<int64_t>& out_shape, int64_t n,
                 size_t itemsize, at::ScalarType dst_dtype) {
  if (n == 0) return;
  StreamSync("fill_scratch");
  // A CPU scalar may carry a promoted dtype (torch's wrapped scalar is a
  // float64 0-dim tensor even when `self` is float32/float16). Convert it
  // here instead of rejecting it; this is torch's scalar-promotion rule.
  if (t.scalar_type() != dst_dtype) {
    TORCH_CHECK(t.device().is_cpu() && t.numel() == 1 && !t.is_complex(),
                "s600ops: non-scalar operand dtype ", t.scalar_type(),
                " does not match ", dst_dtype);
    const double value = t.item<double>() * scale;
    if (dst_dtype == at::kFloat) {
      float* outp = static_cast<float*>(dst);
      for (int64_t i = 0; i < n; ++i) outp[i] = static_cast<float>(value);
    } else {
      auto* outp = static_cast<c10::Half*>(dst);
      const c10::Half half = static_cast<c10::Half>(static_cast<float>(value));
      for (int64_t i = 0; i < n; ++i) outp[i] = half;
    }
    return;
  }
  const auto sizes = t.sizes();
  const auto strides = t.strides();
  const bool same_shape = sizes.vec() == out_shape;
  if (same_shape && t.is_contiguous() && scale == 1.0) {
    std::memcpy(dst, t.const_data_ptr(), static_cast<size_t>(n) * itemsize);
    return;
  }
  const size_t out_ndim = out_shape.size();
  std::vector<int64_t> eff(out_ndim, 0);
  const size_t ndim = sizes.size();
  for (size_t d = 0; d < out_ndim; ++d) {
    const size_t src_d = d - (out_ndim - ndim);
    if (d < out_ndim - ndim) {
      eff[d] = 0;
    } else {
      eff[d] = sizes[src_d] == 1 ? 0 : strides[src_d];
    }
  }
  const bool f32 = t.scalar_type() == at::kFloat;
  const void* srcp = t.const_data_ptr();
  // Odometer over the output shape: no integer div/mod per element, and the
  // inner dimension is the common case (increment + wrap). The previous
  // per-element `%`/`/` over 4 dims cost ~50 ns/element on the uncached BPU
  // mapping, which dominated Qwen3's transposed inputs.
  std::vector<int64_t> coords(out_ndim, 0);
  int64_t off = 0;
  if (f32) {
    const float* src = static_cast<const float*>(srcp);
    float* outp = static_cast<float*>(dst);
    const float scale_f = static_cast<float>(scale);
    if (scale == 1.0) {
      for (int64_t i = 0; i < n; ++i) {
        outp[i] = src[off];
        for (size_t d = out_ndim; d-- > 0;) {
          if (++coords[d] < out_shape[d]) {
            off += eff[d];
            break;
          }
          off -= (coords[d] - 1) * eff[d];
          coords[d] = 0;
        }
      }
    } else {
      for (int64_t i = 0; i < n; ++i) {
        outp[i] = src[off] * scale_f;
        for (size_t d = out_ndim; d-- > 0;) {
          if (++coords[d] < out_shape[d]) {
            off += eff[d];
            break;
          }
          off -= (coords[d] - 1) * eff[d];
          coords[d] = 0;
        }
      }
    }
  } else {
    const c10::Half* src = static_cast<const c10::Half*>(srcp);
    c10::Half* outp = static_cast<c10::Half*>(dst);
    const float scale_f = static_cast<float>(scale);
    if (scale == 1.0) {
      for (int64_t i = 0; i < n; ++i) {
        outp[i] = src[off];
        for (size_t d = out_ndim; d-- > 0;) {
          if (++coords[d] < out_shape[d]) {
            off += eff[d];
            break;
          }
          off -= (coords[d] - 1) * eff[d];
          coords[d] = 0;
        }
      }
    } else {
      for (int64_t i = 0; i < n; ++i) {
        outp[i] = static_cast<c10::Half>(static_cast<float>(src[off]) * scale_f);
        for (size_t d = out_ndim; d-- > 0;) {
          if (++coords[d] < out_shape[d]) {
            off += eff[d];
            break;
          }
          off -= (coords[d] - 1) * eff[d];
          coords[d] = 0;
        }
      }
    }
  }
}

// True when `t` can be handed to s600_run_ext without a copy: same device and
// dtype, contiguous, exactly the broadcast shape, and its storage covers the
// full bucket byte size (the VPU kernel may touch the whole bucket buffer).
bool CanUseDirectly(const at::Tensor& t, const at::Tensor& ref,
                    const std::vector<int64_t>& out_shape, int64_t n,
                    const Runtime::Shape& shape, size_t itemsize) {
  if (!t.defined() || t.device() != ref.device() ||
      t.scalar_type() != ref.scalar_type() || !t.is_contiguous() ||
      t.sizes().vec() != out_shape) {
    return false;
  }
  // A pointwise kernel reads the whole bucket, so the caller buffer must cover
  // `shape.nbytes` from data_ptr(). The tensor may be a narrowed view whose
  // storage is bucket-padded (our own outputs are allocated at bucket width):
  // bytes past n are read as garbage but only affect padding output that the
  // caller never sees. This avoids a scratch copy between chained ops.
  const size_t avail =
      t.storage().nbytes() - static_cast<size_t>(t.storage_offset()) * itemsize;
  return avail >= shape.nbytes;
}

// --- tiny-tensor host fast path -------------------------------------------
//
// The VPU submits a 1024-element op in ~155 us (task/config/cache overhead),
// while a C++ loop over the same host-mapped BPU memory costs ~10-20 ns per
// element. For the tiny tensors Qwen3's decode emits (1..4096 elements,
// especially broadcasts like (1,1,1024)*(1,1,1)), doing the arithmetic in
// C++ on the flagos buffers is native (no torch CPU op, no CPU tensor) and
// much faster than a VPU submission. Larger tensors stay on the VPU.

struct HostSrc {
  const void* ptr = nullptr;
  std::vector<int64_t> eff;
  std::vector<int64_t> coords;
  int64_t off = 0;
  float scalar = 0.0f;
  double scale = 1.0;
  bool is_zero = false;
  bool is_scalar = false;
  bool same = false;
  bool f32 = true;
};

int HostOpCode(const std::string& kind, const std::string& op,
               const std::string& unys) {
  if (kind == "binary" || kind == "f16.binary") {
    if (op == "add") return 1;
    if (op == "sub") return 2;
    if (op == "mul") return 3;
    if (op == "max") return 4;
    if (op == "min") return 5;
    return 0;
  }
  if (kind == "736" && op == "mul" && unys == "rec") return 6;  // div
  if (kind == "pow" && op == "pow") return 7;
  if (kind == "mod" && op == "mod") return 8;
  return 0;
}

bool InitHostSrc(const at::Tensor* t, double scale,
                 const std::vector<int64_t>& out_shape, at::ScalarType dtype,
                 HostSrc* out) {
  out->scale = scale;
  out->f32 = dtype == at::kFloat;
  if (t == nullptr) {
    out->is_zero = true;
    return true;
  }
  if (t->scalar_type() != dtype) {
    if (!(t->device().is_cpu() && t->numel() == 1 && !t->is_complex())) {
      return false;
    }
    out->is_scalar = true;
    out->scalar = static_cast<float>(t->item<double>() * scale);
    return true;
  }
  if (t->numel() == 1) {
    // A 0-dim or 1-element device tensor acts as a scalar; read it once.
    out->is_scalar = true;
    const double v = dtype == at::kFloat
                         ? static_cast<double>(*static_cast<const float*>(
                               t->const_data_ptr()))
                         : static_cast<double>(*static_cast<const c10::Half*>(
                               t->const_data_ptr()));
    out->scalar = static_cast<float>(v * scale);
    return true;
  }
  out->ptr = t->const_data_ptr();
  out->same = t->sizes().vec() == out_shape && t->is_contiguous();
  if (!out->same) {
    out->eff = elem::EffStrides(*t, out_shape);
    out->coords.assign(out_shape.size(), 0);
  }
  return true;
}

inline float HostRead(const HostSrc& s, int64_t i) {
  if (s.is_zero) return 0.0f;
  if (s.is_scalar) return s.scalar;
  if (s.f32) {
    return static_cast<const float*>(s.ptr)[s.same ? i : s.off] *
           static_cast<float>(s.scale);
  }
  return static_cast<float>(
             static_cast<const c10::Half*>(s.ptr)[s.same ? i : s.off]) *
         static_cast<float>(s.scale);
}

inline void HostAdvance(HostSrc& s, const std::vector<int64_t>& out_shape) {
  if (s.same || s.is_scalar || s.is_zero) return;
  const size_t nd = out_shape.size();
  for (size_t d = nd; d-- > 0;) {
    if (++s.coords[d] < out_shape[d]) {
      s.off += s.eff[d];
      return;
    }
    s.off -= (s.coords[d] - 1) * s.eff[d];
    s.coords[d] = 0;
  }
}

inline float HostApply(int op, float a, float b) {
  switch (op) {
    case 1:
      return a + b;
    case 2:
      return a - b;
    case 3:
      return a * b;
    case 4:
      return (std::isnan(a) || std::isnan(b)) ? a + b : (a > b ? a : b);
    case 5:
      return (std::isnan(a) || std::isnan(b)) ? a + b : (a < b ? a : b);
    case 6:
      return a / b;
    case 7:
      return std::pow(a, b);
    case 8: {
      float r = std::fmod(a, b);
      if (r != 0.0f && ((r < 0.0f) != (b < 0.0f))) r += b;
      return r;
    }
    default:
      return 0.0f;
  }
}

int HostUnaryCode(const std::string& op) {
  if (op == "relu") return 1;
  if (op == "neg") return 2;
  if (op == "rsqrt") return 3;
  if (op == "silu" || op == "swish") return 4;
  if (op == "sigmoid") return 5;
  if (op == "abs") return 6;
  if (op == "exp") return 7;
  if (op == "log") return 8;
  if (op == "sqrt") return 9;
  if (op == "rec") return 10;
  if (op == "tanh") return 11;
  return 0;
}

inline float HostUnaryApply(int op, float x) {
  switch (op) {
    case 1:
      return x > 0.0f ? x : 0.0f;
    case 2:
      return -x;
    case 3:
      return 1.0f / std::sqrt(x);
    case 4:
      return x / (1.0f + std::exp(-x));
    case 5:
      return 1.0f / (1.0f + std::exp(-x));
    case 6:
      return std::fabs(x);
    case 7:
      return std::exp(x);
    case 8:
      return std::log(x);
    case 9:
      return std::sqrt(x);
    case 10:
      return 1.0f / x;
    case 11:
      return std::tanh(x);
    default:
      return x;
  }
}

bool TryRunUnaryHost(const at::Tensor& ref, const std::string& op,
                     const std::vector<const at::Tensor*>& inputs,
                     const std::vector<double>& scales,
                     const std::vector<int64_t>& out_shape, int64_t n,
                     at::ScalarType dtype, at::Tensor* out_tensor) {
  if (inputs.size() != 1) return false;
  const int opcode = HostUnaryCode(op);
  if (opcode == 0) return false;
  // Transcendental unary ops are slower per element than the VPU at ~3K
  // elements (silu n=3072: 0.55 ms host vs 0.37 ms VPU); keep the host path
  // for the tiny/cheap ones.
  if (n > 1024 && (opcode == 4 || opcode == 5 || opcode == 7 || opcode == 8 ||
                   opcode == 11)) {
    return false;
  }
  HostSrc a;
  if (!InitHostSrc(inputs[0], scales[0], out_shape, dtype, &a)) return false;
  at::Tensor out = at::empty(out_shape, ref.options());
  const bool f32 = dtype == at::kFloat;
  float* out_f = f32 ? static_cast<float*>(out.data_ptr()) : nullptr;
  c10::Half* out_h = f32 ? nullptr : static_cast<c10::Half*>(out.data_ptr());
  for (int64_t i = 0; i < n; ++i) {
    const float r = HostUnaryApply(opcode, HostRead(a, i));
    if (f32) {
      out_f[i] = r;
    } else {
      out_h[i] = static_cast<c10::Half>(r);
    }
    HostAdvance(a, out_shape);
  }
  *out_tensor = std::move(out);
  return true;
}

bool TryRunBinaryHost(const at::Tensor& ref, const std::string& kind,
                      const std::string& op, const std::string& unys,
                      const std::vector<const at::Tensor*>& inputs,
                      const std::vector<double>& scales,
                      const std::vector<int64_t>& out_shape, int64_t n,
                      at::ScalarType dtype, const char* op_label,
                      at::Tensor* out_tensor) {
  if (inputs.size() != 2) return false;
  const int opcode = HostOpCode(kind, op, unys);
  if (opcode == 0) return false;
  HostSrc a, b;
  if (!InitHostSrc(inputs[0], scales[0], out_shape, dtype, &a) ||
      !InitHostSrc(inputs[1], scales[1], out_shape, dtype, &b)) {
    return false;
  }
  at::Tensor out = at::empty(out_shape, ref.options());
  const bool f32 = dtype == at::kFloat;
  float* out_f = f32 ? static_cast<float*>(out.data_ptr()) : nullptr;
  c10::Half* out_h =
      f32 ? nullptr : static_cast<c10::Half*>(out.data_ptr());
  for (int64_t i = 0; i < n; ++i) {
    const float va = HostRead(a, i);
    const float vb = HostRead(b, i);
    const float r = HostApply(opcode, va, vb);
    if (f32) {
      out_f[i] = r;
    } else {
      out_h[i] = static_cast<c10::Half>(r);
    }
    HostAdvance(a, out_shape);
    HostAdvance(b, out_shape);
  }
  (void)op_label;
  *out_tensor = std::move(out);
  return true;
}

at::Tensor RunElementwise(const at::Tensor& ref_in, const OpSignature& f32,
                          const OpSignature& f16,
                          const std::vector<const at::Tensor*>& inputs,
                          const std::vector<double>& scales, bool has_slope,
                          float slope, const char* op_label) {
  TORCH_CHECK(ref_in.defined(), "s600ops: op ", op_label, " received an undefined tensor");
  // The destination always lives on the flagos device. A CPU 0-dim scalar may
  // be the `self` argument of a binary op (e.g. torch.tensor(2.0) + x), so
  // pick a device operand as the reference for dtype/device/options.
  const at::Tensor* ref_ptr = ref_in.device().is_privateuseone() ? &ref_in : nullptr;
  if (ref_ptr == nullptr) {
    for (const at::Tensor* t : inputs) {
      if (t != nullptr && t->defined() && t->device().is_privateuseone()) {
        ref_ptr = t;
        break;
      }
    }
  }
  TORCH_CHECK(ref_ptr != nullptr, "s600ops: op ", op_label,
              " has no flagos device operand");
  const at::Tensor& ref = *ref_ptr;
  const at::ScalarType dtype = ref.scalar_type();
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf,
              "s600ops: op ", op_label, " does not support dtype ", dtype,
              " (only float32 and float16 are mapped to VPU kernels)");
  const size_t itemsize = dtype == at::kFloat ? 4 : 2;
  const OpSignature& sig = dtype == at::kFloat ? f32 : f16;
  TORCH_CHECK(sig.kind != nullptr, "s600ops: op ", op_label,
              " does not support dtype ", dtype,
              " (no ", (dtype == at::kFloat ? "f32" : "f16"),
              " kernel is mapped; the native backend does not fall back to CPU)");
  std::string kind = sig.kind;
  std::string op = sig.op ? sig.op : "";
  std::string unys = sig.unys ? sig.unys : "";
  if (kind == "derived") {
    // f16 relu/neg have no unary528 family: relu = max(x, 0), neg = sub(0, x).
    kind = "f16.binary";
    op = (op == "relu") ? "max" : "sub";
  }

  TORCH_CHECK(!inputs.empty() && inputs.size() <= 2,
              "s600ops: internal error: op ", op_label, " has ", inputs.size(),
              " operands");
  TORCH_CHECK(scales.size() == inputs.size(),
              "s600ops: internal error: scale count mismatch for ", op_label);
  for (const at::Tensor* t : inputs) {
    if (t == nullptr || !t->defined()) continue;
    if (t->scalar_type() != dtype) {
      TORCH_CHECK(t->device().is_cpu() && t->numel() <= 1 && !t->is_complex(),
                  "s600ops: op ", op_label, " operand dtype ", t->scalar_type(),
                  " does not match ", dtype,
                  " (only a CPU scalar may carry a promoted dtype)");
    }
    if (t->device() != ref.device()) {
      TORCH_CHECK(t->device().is_cpu() && t->numel() <= 1,
                  "s600ops: op ", op_label, " operand is on ", t->device(),
                  " but the output is on ", ref.device(),
                  " (only a CPU scalar may cross devices)");
    }
  }

  const std::vector<int64_t> out_shape = BroadcastShape(inputs);
  const int64_t n = Numel(out_shape);
  if (n == 0) {
    return at::empty(out_shape, ref.options());
  }
  Runtime& rt = Runtime::Get();
  const Runtime::Shape shape = rt.ShapeFor(kind, n, op_label, ref);
  const size_t nbytes = shape.nbytes;
  const int64_t bucket_elems = static_cast<int64_t>(nbytes / itemsize);
  TORCH_CHECK(static_cast<size_t>(bucket_elems) * itemsize == nbytes,
              "s600ops: bucket byte size is not a multiple of the element size");

  bool synced = false;
  bool try_host = false;
  {
    const char* host_env = std::getenv("FLAGOS_S600_HOST_MAX_ELEMS");
    // Disabled by default: the strict "every op is a VPU submission"
    // contract stays the default. Set FLAGOS_S600_HOST_MAX_ELEMS=4096 to
    // evaluate the tiny-tensor C++ fast path.
    const long long host_max =
        host_env ? std::strtoll(host_env, nullptr, 10) : 0;
    try_host = host_max > 0 && n <= host_max;
  }
  if (try_host) {
    // The host fast path reads/writes mapped device memory directly.
    StreamSync("elementwise");
    synced = true;
    at::Tensor host_out;
    if (inputs.size() == 1) {
      if (!has_slope &&
          TryRunUnaryHost(ref, op, inputs, scales, out_shape, n, dtype,
                          &host_out)) {
        return host_out;
      }
    } else if (TryRunBinaryHost(ref, kind, op, unys, inputs, scales,
                                out_shape, n, dtype, op_label, &host_out)) {
      return host_out;
    }
  }

  // An async enqueue needs every input to come directly from the caller's
  // buffers (no host-filled broadcast/derived scratch) and the default stream.
  // Everything else is sync-first: wait, then let the host materialise scratch
  // or run the library call.
  bool needs_scratch = false;
  for (size_t i = 0; i < inputs.size(); ++i) {
    const at::Tensor* t = inputs[i];
    if (t == nullptr || !t->defined()) {
      needs_scratch = true;
      break;
    }
    if (!(scales[i] == 1.0) ||
        !CanUseDirectly(*t, ref, out_shape, n, shape, itemsize)) {
      needs_scratch = true;
      break;
    }
  }
  bool allow_async = !try_host && !needs_scratch && AsyncActiveForCurrent();
  if (!allow_async && !synced) {
    StreamSync("elementwise");
    synced = true;
  }

  // The output is always allocated at bucket width and handed straight to the
  // kernel; the returned tensor is a view of it, so there is no copy-out.
  at::Tensor out_buf = at::empty({bucket_elems}, ref.options());
  void* out_ptr = out_buf.data_ptr();

  std::vector<void*> in_ptrs;
  std::vector<at::Tensor> scratch;  // keeps materialised inputs alive
  in_ptrs.reserve(inputs.size());
  scratch.reserve(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    const at::Tensor* t = inputs[i];
    if (t == nullptr || !t->defined()) {
      if (allow_async) {
        StreamSync("elementwise_scratch");
        allow_async = false;
      }
      StreamSync("null_scratch");
      at::Tensor s = at::empty({bucket_elems}, ref.options());
      std::memset(s.data_ptr(), 0, nbytes);
      in_ptrs.push_back(s.data_ptr());
      scratch.push_back(std::move(s));
      continue;
    }
    const bool scalar_scale = scales[i] == 1.0;
    if (scalar_scale && CanUseDirectly(*t, ref, out_shape, n, shape, itemsize)) {
      in_ptrs.push_back(t->data_ptr());
      continue;
    }
    if (allow_async) {
      StreamSync("elementwise_scratch");
      allow_async = false;
    }
    at::Tensor s = at::empty({bucket_elems}, ref.options());
    // Elementwise output i only depends on input i, so bytes past the n
    // elements are never observed in the narrowed result; skip zeroing them.
    FillScratch(*t, scales[i], s.data_ptr(), out_shape, n, itemsize, dtype);
    in_ptrs.push_back(s.data_ptr());
    scratch.push_back(std::move(s));
  }

  rt.Submit(kind, op, unys, shape.bucket, has_slope, slope, in_ptrs, out_ptr,
            ref, op_label, nbytes, allow_async);

  at::Tensor out;
  if (n == bucket_elems) {
    out = out_buf.view(out_shape);
  } else {
    out = out_buf.narrow(0, 0, n).view(out_shape);
  }
  return out;
}

std::string SigName(const OpSignature& f32, const OpSignature& f16,
                    const at::Tensor& ref) {
  const OpSignature& sig = ref.scalar_type() == at::kHalf ? f16 : f32;
  if (sig.op) return sig.op;
  if (sig.kind) return sig.kind;
  return "s600ops";
}

}  // namespace

at::Tensor Unary(const at::Tensor& self, const OpSignature& f32,
                 const OpSignature& f16) {
  const std::string name = SigName(f32, f16, self);
  const OpSignature& sig = self.scalar_type() == at::kHalf ? f16 : f32;
  if (sig.kind && std::string(sig.kind) == "derived") {
    if (sig.op && std::string(sig.op) == "neg") {
      return RunElementwise(self, f32, f16, {nullptr, &self}, {1.0, 1.0}, false,
                            0.0f, name.c_str());
    }
    return RunElementwise(self, f32, f16, {&self, nullptr}, {1.0, 1.0}, false,
                          0.0f, name.c_str());
  }
  return RunElementwise(self, f32, f16, {&self}, {1.0}, false, 0.0f,
                        name.c_str());
}

namespace {

// Integer/bool binary ops (Qwen3 uses int64 add/sub for position ids and
// sampling). There is no VPU integer kernel; these are C++ loops over the
// flagos tensors' host-mapped device memory, not torch CPU fallbacks.
at::Tensor BinaryInt(const at::Tensor& self, const at::Tensor& other,
                     const at::Scalar& alpha, const OpSignature& f32,
                     const char* op_label) {
  StreamSync("binary_int");
  const at::Tensor& ref =
      self.device().is_privateuseone() || !other.device().is_privateuseone()
          ? self
          : other;
  TORCH_CHECK(ref.device().is_privateuseone(),
              "s600ops: op ", op_label, " has no flagos device operand");
  elem::CheckDevice(self, op_label);
  elem::CheckDevice(other, op_label);
  const at::ScalarType self_dt = self.scalar_type();
  const at::ScalarType other_dt = other.scalar_type();
  TORCH_CHECK((elem::IsIntType(self_dt) || elem::IsBoolType(self_dt)) &&
                  (elem::IsIntType(other_dt) || elem::IsBoolType(other_dt)),
              "s600ops: op ", op_label, " integer/bool path got dtypes ",
              self_dt, " and ", other_dt);
  // PyTorch promotes int/bool operands before the kernel in most cases, but
  // not always: HF generate multiplies an int64 tensor by a 0-dim bool
  // tensor. Match torch promotion here.
  const at::ScalarType dtype = c10::promoteTypes(self_dt, other_dt);
  const bool is_bool = dtype == at::kBool;
  TORCH_CHECK(is_bool || elem::IsIntType(dtype), "s600ops: op ", op_label,
              " does not support promoted dtype ", dtype);
  std::string op = f32.op ? f32.op : "";
  if (op == "mul" && f32.unys && std::string(f32.unys) == "rec") {
    op = "div";
  }
  TORCH_CHECK(op == "add" || op == "sub" || op == "mul" || op == "div" ||
                  op == "max" || op == "min" || op == "mod",
              "s600ops: op ", op_label, " does not support integer dtype ",
              dtype);
  const auto out_shape = elem::BroadcastShape({&self, &other});
  at::Tensor out = at::empty(out_shape, ref.options().dtype(dtype));
  const int64_t n = out.numel();
  if (n == 0) return out;
  const auto es = elem::EffStrides(self, out_shape);
  const auto eo = elem::EffStrides(other, out_shape);
  const int64_t a_i = alpha.toLong();
  if (is_bool) {
    const bool alpha_b = alpha.toBool();
    for (int64_t i = 0; i < n; ++i) {
      const bool a = elem::ReadB(self, elem::Offset(i, out_shape, es));
      const bool b = elem::ReadB(other, elem::Offset(i, out_shape, eo));
      bool r = false;
      if (op == "add") {
        r = a || (alpha_b && b);
      } else if (op == "mul") {
        r = a && b;
      } else if (op == "max") {
        r = a || b;
      } else if (op == "min") {
        r = a && b;
      } else {
        TORCH_CHECK(false, "s600ops: op ", op_label,
                    " does not support bool dtype (supported: add, mul, "
                    "max, min)");
      }
      elem::WriteB(out, i, r);
    }
    return out;
  }
  for (int64_t i = 0; i < n; ++i) {
    const int64_t a = elem::ReadI(self, elem::Offset(i, out_shape, es));
    const int64_t b = elem::ReadI(other, elem::Offset(i, out_shape, eo));
    int64_t r = 0;
    if (op == "add") {
      r = a + a_i * b;
    } else if (op == "sub") {
      r = a - a_i * b;
    } else if (op == "mul") {
      r = a * b;
    } else if (op == "max") {
      r = a > b ? a : b;
    } else if (op == "min") {
      r = a < b ? a : b;
    } else if (op == "div") {
      TORCH_CHECK(b != 0, "s600ops: integer division by zero");
      r = a / b;
    } else {  // mod: torch.remainder is floor-mod
      TORCH_CHECK(b != 0, "s600ops: integer remainder by zero");
      r = a % b;
      if (r != 0 && ((r < 0) != (b < 0))) r += b;
    }
    elem::WriteI(out, i, r);
  }
  return out;
}

}  // namespace

at::Tensor Binary(const at::Tensor& self, const at::Tensor& other,
                  const at::Scalar& alpha, const OpSignature& f32,
                  const OpSignature& f16) {
  const at::Tensor& ref =
      self.device().is_privateuseone() || !other.device().is_privateuseone()
          ? self
          : other;
  if (ref.scalar_type() != at::kFloat && ref.scalar_type() != at::kHalf) {
    const at::ScalarType promoted =
        c10::promoteTypes(self.scalar_type(), other.scalar_type());
    if (promoted == at::kFloat || promoted == at::kHalf) {
      const std::string name = SigName(f32, f16, ref);
      return RunElementwise(ref, f32, f16, {&self, &other},
                            {1.0, alpha.toDouble()}, false, 0.0f, name.c_str());
    }
    const char* label = f32.op ? f32.op : "binary";
    return BinaryInt(self, other, alpha, f32, label);
  }
  const std::string name = SigName(f32, f16, ref);
  return RunElementwise(ref, f32, f16, {&self, &other},
                        {1.0, alpha.toDouble()}, false, 0.0f, name.c_str());
}

// --- scalar overloads (mul.Scalar/add.Scalar/sub.Scalar/div.Scalar/rsub.Scalar)

at::Tensor BinaryScalar(const at::Tensor& self, const at::Scalar& other,
                        const at::Scalar& alpha, bool scalar_first,
                        const OpSignature& f32, const OpSignature& f16) {
  TORCH_CHECK(self.defined(), "s600ops: scalar op received an undefined tensor");
  TORCH_CHECK(self.device().is_privateuseone(),
              "s600ops: scalar op expects a flagos tensor, got ",
              self.device());
  const at::ScalarType dtype = self.scalar_type();
  if (dtype != at::kFloat && dtype != at::kHalf) {
    // Integer/bool scalar ops (e.g. HF generate's rsub on int64) keep the
    // existing native C++ path; create the 0-dim scalar on device without
    // going through the composite scalar_tensor + broadcast sequence.
    StreamSync("scalar_binary");
    at::Tensor st = at::empty({}, self.options());
    const auto dt = self.scalar_type();
    if (elem::IsBoolType(dt)) {
      elem::WriteB(st, 0, other.toBool());
    } else if (elem::IsFloatType(dt)) {
      elem::WriteD(st, 0, other.toDouble());
    } else {
      elem::WriteI(st, 0, other.toLong());
    }
    if (scalar_first) {
      return Binary(st, self, alpha, f32, f16);
    }
    return Binary(self, st, alpha, f32, f16);
  }
  const OpSignature& sig = dtype == at::kFloat ? f32 : f16;
  TORCH_CHECK(sig.kind != nullptr, "s600ops: scalar op does not support dtype ",
              dtype, " (no ",
              (dtype == at::kFloat ? "f32" : "f16"),
              " kernel is mapped; the native backend does not fall back to CPU)");
  std::string kind = sig.kind;
  std::string op = sig.op ? sig.op : "";
  std::string unys = sig.unys ? sig.unys : "";
  const char* label = sig.op ? sig.op : "scalar";
  if (kind == "derived") {
    kind = "f16.binary";
    op = (op == "relu") ? "max" : "sub";
  }
  const int64_t n = self.numel();
  const auto out_shape = self.sizes().vec();
  if (n == 0) return at::empty(out_shape, self.options());
  Runtime& rt = Runtime::Get();
  const Runtime::Shape shape = rt.ShapeFor(kind, n, label, self);
  const size_t nbytes = shape.nbytes;
  const size_t itemsize = dtype == at::kFloat ? 4 : 2;
  const int64_t bucket_elems = static_cast<int64_t>(nbytes / itemsize);
  TORCH_CHECK(static_cast<size_t>(bucket_elems) * itemsize == nbytes,
              "s600ops: bucket byte size is not a multiple of the element size");

  const double other_d = other.toDouble();
  const double alpha_d = alpha.toDouble();
  // sub with scalar_first computes `other - alpha * self`; the other scalar
  // ops compute `self <op> (other * alpha)`.
  const double scalar_val = scalar_first ? other_d : other_d * alpha_d;
  const double self_scale = scalar_first ? alpha_d : 1.0;
  const float scalar_f = static_cast<float>(scalar_val);
  const bool self_direct =
      self_scale == 1.0 &&
      CanUseDirectly(self, self, out_shape, n, shape, itemsize);

  bool synced = false;
  {
    const char* host_env = std::getenv("FLAGOS_S600_HOST_MAX_ELEMS");
    // Disabled by default: the strict "every op is a VPU submission"
    // contract stays the default. Set FLAGOS_S600_HOST_MAX_ELEMS=4096 to
    // evaluate the tiny-tensor C++ fast path.
    const long long host_max =
        host_env ? std::strtoll(host_env, nullptr, 10) : 0;
    const int opcode = HostOpCode(kind, op, unys);
    if (host_max > 0 && n <= host_max && opcode != 0) {
      // The host fast path reads/writes mapped device memory directly.
      StreamSync("scalar_binary");
      synced = true;
      HostSrc a, b;
      bool ok = false;
      if (scalar_first) {
        a.is_scalar = true;
        a.scalar = static_cast<float>(other.toDouble());
        ok = InitHostSrc(&self, alpha.toDouble(), out_shape, dtype, &b);
      } else {
        ok = InitHostSrc(&self, 1.0, out_shape, dtype, &a);
        b.is_scalar = true;
        b.scalar = static_cast<float>(other.toDouble() * alpha.toDouble());
      }
      if (ok) {
        at::Tensor out = at::empty(out_shape, self.options());
        const bool f32 = dtype == at::kFloat;
        float* out_f = f32 ? static_cast<float*>(out.data_ptr()) : nullptr;
        c10::Half* out_h =
            f32 ? nullptr : static_cast<c10::Half*>(out.data_ptr());
        for (int64_t i = 0; i < n; ++i) {
          const float r = HostApply(opcode, HostRead(a, i), HostRead(b, i));
          if (f32) {
            out_f[i] = r;
          } else {
            out_h[i] = static_cast<c10::Half>(r);
          }
          HostAdvance(a, out_shape);
          HostAdvance(b, out_shape);
        }
        return out;
      }
    }
  }

  // Scalar ops can enqueue asynchronously when `self` is already a direct
  // bucket-compatible buffer and the scalar value is (or is about to become)
  // a cached immutable device buffer. The first fill of that scalar buffer
  // syncs inside ScalarBuffer(); every later use is read-only and enqueueable.
  bool allow_async = !synced && self_direct && AsyncActiveForCurrent();
  if (!allow_async && !synced) {
    StreamSync("scalar_binary");
    synced = true;
  }

  at::Tensor out_buf = at::empty({bucket_elems}, self.options());
  uint32_t bits = 0;
  std::memcpy(&bits, &scalar_f, sizeof(bits));
  const std::string key = kind + "|" + op + "|" + unys + "|" +
                          std::to_string(static_cast<int>(dtype)) + "|" +
                          std::to_string(shape.bucket) + "|" +
                          std::to_string(bits);
  at::Tensor sbuf = rt.ScalarBuffer(self, key, scalar_f, bucket_elems);

  at::Tensor scratch;
  void* self_ptr = nullptr;
  if (self_direct) {
    self_ptr = self.data_ptr();
  } else {
    if (allow_async) {
      StreamSync("scalar_binary_scratch");
      allow_async = false;
    }
    scratch = at::empty({bucket_elems}, self.options());
    FillScratch(self, self_scale, scratch.data_ptr(), out_shape, n, itemsize,
                dtype);
    self_ptr = scratch.data_ptr();
  }
  std::vector<void*> in_ptrs;
  if (scalar_first) {
    in_ptrs = {sbuf.data_ptr(), self_ptr};
  } else {
    in_ptrs = {self_ptr, sbuf.data_ptr()};
  }
  rt.Submit(kind, op, unys, shape.bucket, false, 0.0f, in_ptrs,
            out_buf.data_ptr(), self, label, nbytes, allow_async);
  at::Tensor out;
  if (n == bucket_elems) {
    out = out_buf.view(out_shape);
  } else {
    out = out_buf.narrow(0, 0, n).view(out_shape);
  }
  return out;
}

// --- special elementwise ops ---------------------------------------------

at::Tensor LeakyRelu(const at::Tensor& self, const at::Scalar& negative_slope) {
  const OpSignature f32{"leaky_relu", "leaky_relu", nullptr};
  const OpSignature f16{nullptr, nullptr, nullptr};
  const float slope = static_cast<float>(negative_slope.toDouble());
  return RunElementwise(self, f32, f16, {&self}, {1.0}, true, slope,
                        "leaky_relu");
}

at::Tensor Elu(const at::Tensor& self, const at::Scalar& alpha,
               const at::Scalar& scale, const at::Scalar& input_scale) {
  TORCH_CHECK(alpha.toDouble() == 1.0, "s600ops: elu only implements alpha=1, got ",
              alpha.toDouble());
  TORCH_CHECK(scale.toDouble() == 1.0, "s600ops: elu only implements scale=1, got ",
              scale.toDouble());
  TORCH_CHECK(input_scale.toDouble() == 1.0,
              "s600ops: elu only implements input_scale=1, got ",
              input_scale.toDouble());
  const OpSignature f32{"elu", "elu", nullptr};
  const OpSignature f16{nullptr, nullptr, nullptr};
  return RunElementwise(self, f32, f16, {&self}, {1.0}, false, 0.0f, "elu");
}

at::Tensor Gelu(const at::Tensor& self, const std::string& approximate) {
  TORCH_CHECK(approximate.empty() || approximate == "none",
              "s600ops: gelu only implements approximate='none', got '",
              approximate, "'");
  const OpSignature f32{"gelu", "gelu", nullptr};
  const OpSignature f16{nullptr, nullptr, nullptr};
  return RunElementwise(self, f32, f16, {&self}, {1.0}, false, 0.0f, "gelu");
}

at::Tensor Softplus(const at::Tensor& self, const at::Scalar& beta,
                    const at::Scalar& threshold) {
  TORCH_CHECK(beta.toDouble() == 1.0,
              "s600ops: softplus only implements beta=1, got ", beta.toDouble());
  TORCH_CHECK(threshold.toDouble() == 20.0,
              "s600ops: softplus only implements threshold=20, got ",
              threshold.toDouble());
  const OpSignature f32{"softplus", "softplus", nullptr};
  const OpSignature f16{nullptr, nullptr, nullptr};
  return RunElementwise(self, f32, f16, {&self}, {1.0}, false, 0.0f,
                        "softplus");
}

at::Tensor PowTensorScalar(const at::Tensor& self, const at::Scalar& exponent) {
  const double dexp = exponent.toDouble();
  const bool is_int = std::isfinite(dexp) && dexp == std::floor(dexp) &&
                      std::fabs(dexp) <= 1e9;
  if (is_int) {
    const long long e = static_cast<long long>(dexp);
    if (e == 0) {
      // x**0 is 1 for every finite/infinite input; fill on the host over
      // device memory (this is a constant fill, not a compute fallback).
      StreamSync("pow_scalar");
      at::Tensor out = at::empty(self.sizes(), self.options());
      const int64_t n = out.numel();
      if (out.scalar_type() == at::kHalf) {
        auto* p = static_cast<c10::Half*>(out.data_ptr());
        for (int64_t i = 0; i < n; ++i) p[i] = static_cast<c10::Half>(1.0f);
      } else {
        auto* p = static_cast<float*>(out.data_ptr());
        for (int64_t i = 0; i < n; ++i) p[i] = 1.0f;
      }
      return out;
    }
    if (e >= 1 && e <= 3) {
      OpSignature mul_f32{"binary", "mul", nullptr};
      OpSignature mul_f16{"f16.binary", "mul", nullptr};
      at::Tensor result = self;
      for (long long i = 1; i < e; ++i) {
        result = RunElementwise(self, mul_f32, mul_f16, {&result, &self},
                                {1.0, 1.0}, false, 0.0f, "pow");
      }
      if (e == 1) {
        return self.clone();
      }
      return result;
    }
    if (e < 0 && e >= -3) {
      at::Tensor result = self;
      if (e == -1) {
        result = self;
      } else if (e == -2) {
        OpSignature mul_f32{"binary", "mul", nullptr};
        OpSignature mul_f16{"f16.binary", "mul", nullptr};
        result = RunElementwise(self, mul_f32, mul_f16, {&self, &self},
                                {1.0, 1.0}, false, 0.0f, "pow");
      } else {  // -3
        OpSignature mul_f32{"binary", "mul", nullptr};
        OpSignature mul_f16{"f16.binary", "mul", nullptr};
        at::Tensor square = RunElementwise(self, mul_f32, mul_f16,
                                           {&self, &self}, {1.0, 1.0}, false,
                                           0.0f, "pow");
        result = RunElementwise(self, mul_f32, mul_f16, {&square, &self},
                                {1.0, 1.0}, false, 0.0f, "pow");
      }
      OpSignature rec_f32{"unary560", "rec", nullptr};
      OpSignature rec_f16{"f16.unary560", "rec", nullptr};
      return RunElementwise(self, rec_f32, rec_f16, {&result}, {1.0}, false,
                            0.0f, "pow");
    }
  }
  // Non-integer / large exponents keep the log/exp pow kernel; its negative-
  // base limitation is documented in docs/vendors/bpu/s600ops.md.
  StreamSync("pow_scalar");
  at::Tensor exponent_tensor = at::empty({}, self.options());
  if (self.scalar_type() == at::kHalf) {
    *static_cast<c10::Half*>(exponent_tensor.data_ptr()) =
        static_cast<c10::Half>(dexp);
  } else {
    *static_cast<float*>(exponent_tensor.data_ptr()) = static_cast<float>(dexp);
  }
  const OpSignature f32{"pow", "pow", nullptr};
  const OpSignature f16{nullptr, nullptr, nullptr};
  return RunElementwise(self, f32, f16, {&self, &exponent_tensor},
                        {1.0, 1.0}, false, 0.0f, "pow");
}

std::recursive_mutex& RuntimeMutex() { return Runtime::Get().Mutex(); }
void* LibraryHandle() { return Runtime::Get().LibraryHandleLocked(); }
void* RuntimeContext() { return Runtime::Get().ContextLocked(); }

bool AsyncRuntimeAvailable() { return Runtime::Get().AsyncAvailable(); }
void* AsyncStreamCreate() { return Runtime::Get().CreateAsyncStream(); }
bool AsyncStreamDestroy(void* stream) {
  return Runtime::Get().DestroyAsyncStream(stream);
}
bool AsyncStreamSync(void* stream) { return Runtime::Get().SyncAsyncStream(stream); }
bool AsyncCtxSync() { return Runtime::Get().SyncAsyncCtx(); }
void AsyncClearPending() { Runtime::Get().ClearPendingRanges(); }
bool AsyncWorkPending() { return Runtime::Get().AsyncWorkPending(); }

bool RuntimeGetStats(RuntimeAsyncStats* out) {
  if (!out) return false;
  CacheStatsRaw cache{};
  bool have_cache = Runtime::Get().GetStats(
      &cache, &out->ext_submits, &out->copy_submits,
      &out->dependency_syncs, &out->fallbacks);
  if (have_cache) {
    out->hits = cache.hits;
    out->misses = cache.misses;
    out->task_evictions = cache.task_evictions;
    out->rebinds = cache.rebinds;
    out->ntasks = cache.ntasks;
    out->nsessions = cache.nsessions;
  }
  return have_cache;
}

void RuntimeResetStats() { Runtime::Get().ResetStats(); }

}  // namespace s600
}  // namespace bpu
}  // namespace flagos
