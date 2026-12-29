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
#include <ATen/native/TypeProperties.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/narrow.h>
#include <ATen/ops/view.h>
#include <c10/core/DefaultDtype.h>
#include <c10/util/Exception.h>
#include <c10/util/Half.h>

#include "s600_elem.h"
#include "s600_stream.h"
#include "s600_super.h"

#include <dlfcn.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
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
#include <utility>
#include <vector>

namespace flagos {
namespace bpu {
namespace s600 {

namespace {

struct ReplayState {
  bool recording = false;
  std::vector<S600ReplayTask> tasks;
};

ReplayState& ReplayStateGet() {
  static ReplayState state;
  return state;
}

}  // namespace

bool S600ReplayRecording() { return ReplayStateGet().recording; }

void S600ReplayStart() {
  auto& state = ReplayStateGet();
  state.tasks.clear();
  state.recording = true;
}

void S600ReplayStop() { ReplayStateGet().recording = false; }

size_t S600ReplayTaskCount() { return ReplayStateGet().tasks.size(); }

void S600ReplayRecordTask(const S600ReplayTask& task) {
  auto& state = ReplayStateGet();
  if (state.recording) state.tasks.push_back(task);
}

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
static_assert(sizeof(KernelDesc) == 88, "KernelDesc ABI mismatch");

S600ReplayTask MakeVpuReplayTask(const KernelDesc& k, int kind,
                                 const std::vector<void*>& bufs,
                                 void* out_ptr, size_t out_bytes) {
  S600ReplayTask t;
  t.kind = kind;
  t.kernel = &k;
  size_t max_idx = 0;
  for (size_t i = 0; i < k.nbufs; ++i) {
    max_idx = std::max<size_t>(max_idx, k.bufs[i].idx);
  }
  t.nbufs = static_cast<int>(max_idx + 1);
  TORCH_CHECK(t.nbufs <= 8, "s600ops: replay prototype supports <=8 buffers");
  for (size_t i = 0; i < k.nbufs; ++i) {
    const BufDesc& d = k.bufs[i];
    const uint32_t idx = d.idx;
    if (idx >= 8) continue;
    t.ptrs[idx] = (idx < bufs.size()) ? bufs[idx] : nullptr;
    t.sizes[idx] = d.size;
    t.roles[idx] = 0;
    if (d.usage & kUsageIn) t.roles[idx] |= 1;
    if (d.usage & kUsageOut) {
      t.roles[idx] |= 2;
      t.sizes[idx] = out_bytes;
      t.ptrs[idx] = out_ptr;
    }
    if (d.usage & 4) t.roles[idx] |= 4;
    if (idx < 64) {
      t.clean_mask |= (uint64_t{1} << idx);
      if (d.usage & kUsageOut) t.invalidate_mask |= (uint64_t{1} << idx);
    }
  }
  return t;
}


using OpenFn = void* (*)();
using CloseFn = void (*)(void*);
using RunExtFn = int (*)(void*, const KernelDesc*, void* const*, size_t, double*);
using RunCopyFn = int (*)(void*, const KernelDesc*, const void* const*, size_t,
                          void*, size_t, double*);
using StreamCreateFn = void* (*)(void*);
using StreamDestroyFn = int (*)(void*);
using StreamSyncFn = int (*)(void*);
using CtxSyncFn = int (*)(void*);
using EventCreateFn = void* (*)(void*);
using EventDestroyFn = void (*)(void*);
using EventRecordFn = int (*)(void*, void*);
using EventQueryFn = int (*)(const void*);
using EventSyncFn = int (*)(void*, int);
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
using ResetFn = void (*)(void*);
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
        if (S600ReplayRecording()) {
          size_t mx = 0;
          for (size_t i = 0; i < k.nbufs; ++i) {
            mx = std::max<size_t>(mx, k.bufs[i].idx);
          }
          std::vector<void*> fb(mx + 1, nullptr);
          for (const auto& p : ins) {
            if (p.first < fb.size()) fb[p.first] = const_cast<void*>(p.second);
          }
          for (size_t i = 0; i < k.nbufs; ++i) {
            if (k.bufs[i].usage & kUsageOut) fb[k.bufs[i].idx] = out_ptr;
          }
          S600ReplayTask t =
              MakeVpuReplayTask(k, kReplayVpuCopy, fb, out_ptr, out_bytes);
          S600ReplayRecordTask(t);
        }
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
        if (S600ReplayRecording()) {
          size_t mx = 0;
          for (size_t i = 0; i < k.nbufs; ++i) {
            mx = std::max<size_t>(mx, k.bufs[i].idx);
          }
          std::vector<void*> fb(mx + 1, nullptr);
          for (const auto& p : ins) {
            if (p.first < fb.size()) fb[p.first] = const_cast<void*>(p.second);
          }
          for (size_t i = 0; i < k.nbufs; ++i) {
            if (k.bufs[i].usage & kUsageOut) fb[k.bufs[i].idx] = out_ptr;
          }
          S600ReplayTask t =
              MakeVpuReplayTask(k, kReplayVpuCopy, fb, out_ptr, out_bytes);
          S600ReplayRecordTask(t);
        }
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
      if (S600ReplayRecording()) {
        S600ReplayTask t =
            MakeVpuReplayTask(k, kReplayVpuExt, bufs, out_ptr, out_bytes);
        S600ReplayRecordTask(t);
      }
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
    if (S600ReplayRecording()) {
      S600ReplayTask t =
          MakeVpuReplayTask(k, kReplayVpuExt, bufs, out_ptr, out_bytes);
      S600ReplayRecordTask(t);
    }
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

  void Reset() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!ctx_) return;
    if (!reset_) {
      EnsureLoaded();
      if (lib_) reset_ = reinterpret_cast<ResetFn>(dlsym(lib_, "s600_reset"));
    }
    if (reset_) {
      reset_(ctx_);
      pending_copy_out_.clear();
      pending_ext_out_.clear();
      has_async_work_ = false;
    }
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
    auto it = query_events_.find(stream);
    if (it != query_events_.end()) {
      if (event_destroy_) event_destroy_(it->second);
      query_events_.erase(it);
    }
    if (!stream_destroy_) return false;
    return stream_destroy_(stream) == 0;
  }

  bool SyncAsyncStream(void* stream, bool is_default) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!has_async_work_) return true;
    if (!stream || !stream_sync_ || stream_sync_(stream) != 0) return false;
    // Submission and retirement must share a critical section. Otherwise a
    // concurrent submit between the wait and the clear could be forgotten.
    if (is_default) ClearPendingRangesLocked();
    return true;
  }

  bool SyncAsyncCtx() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!has_async_work_) return true;
    if (!ctx_ || !ctx_sync_ || ctx_sync_(ctx_) != 0) return false;
    ClearPendingRangesLocked();
    return true;
  }

  bool AsyncWorkPending() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    return has_async_work_;
  }

  void ClearPendingRangesLocked() {
    pending_copy_out_.clear();
    pending_ext_out_.clear();
    has_async_work_ = false;
  }

  // --- runtime event bridge (s600_runtime.h) ---------------------------
  void* CreateAsyncEvent() {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    try {
      EnsureLoaded();
    } catch (const std::exception&) {
      return nullptr;
    }
    if (!EventAvailableNoLock()) return nullptr;
    if (!ctx_) {
      ctx_ = open_();
      if (!ctx_) return nullptr;
    }
    return event_create_(ctx_);
  }

  void DestroyAsyncEvent(void* event) {
    if (event == nullptr) return;
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (event_destroy_ != nullptr) event_destroy_(event);
  }

  bool RecordAsyncEvent(void* event, void* stream) {
    if (event == nullptr || stream == nullptr) return false;
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (event_record_ == nullptr) return false;
    return event_record_(event, stream) == 0;
  }

  int QueryAsyncEvent(void* event) {
    if (event == nullptr) return -1;
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (event_query_ == nullptr) return -1;
    return event_query_(event);
  }

  bool SyncAsyncEvent(void* event) {
    if (event == nullptr) return true;
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (event_sync_ == nullptr) return false;
    return event_sync_(event, -1) == 0;
  }

  // Report whether every submission queued on `stream` before this call has
  // completed, without draining it. A marker event is recorded on the stream
  // and queried: s600_event_query checks both the BPU task sequence and the
  // copy-engine sequence, so deferred copy-path outputs count as pending until
  // they have been copied out. There is no s600_stream_query in the SDK.
  int QueryAsyncStream(void* stream) {
    if (stream == nullptr) return -1;
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!has_async_work_) return 1;
    if (!EventAvailableNoLock() || ctx_ == nullptr) return -1;
    void* event = nullptr;
    auto it = query_events_.find(stream);
    if (it != query_events_.end()) {
      event = it->second;
    } else {
      event = event_create_(ctx_);
      if (event == nullptr) return -1;
      query_events_.emplace(stream, event);
    }
    if (event_record_(event, stream) != 0) return -1;
    return event_query_(event);
  }

  // Replay prototype: re-issue recorded device tasks from C++.
  std::vector<std::pair<std::string, double>> RunRecorded(int iters, bool remap, bool use_async);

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

  bool EventAvailableNoLock() const {
    return lib_ != nullptr && event_create_ != nullptr &&
           event_destroy_ != nullptr && event_record_ != nullptr &&
           event_query_ != nullptr && event_sync_ != nullptr;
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
    event_create_ = reinterpret_cast<EventCreateFn>(sym("s600_event_create"));
    event_destroy_ = reinterpret_cast<EventDestroyFn>(sym("s600_event_destroy"));
    event_record_ = reinterpret_cast<EventRecordFn>(sym("s600_event_record"));
    event_query_ = reinterpret_cast<EventQueryFn>(sym("s600_event_query"));
    event_sync_ = reinterpret_cast<EventSyncFn>(sym("s600_event_sync"));
    ctx_sync_ = reinterpret_cast<CtxSyncFn>(sym("s600_ctx_sync"));
    run_ext_async_ = reinterpret_cast<RunExtAsyncFn>(sym("s600_run_ext_async"));
    run_async_ = reinterpret_cast<RunAsyncFn>(sym("s600_run_async"));
    cache_stats_ = reinterpret_cast<CacheStatsFn>(sym("s600_get_cache_stats"));
    reset_ = reinterpret_cast<ResetFn>(sym("s600_reset"));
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
  EventCreateFn event_create_ = nullptr;
  EventDestroyFn event_destroy_ = nullptr;
  EventRecordFn event_record_ = nullptr;
  EventQueryFn event_query_ = nullptr;
  EventSyncFn event_sync_ = nullptr;
  CtxSyncFn ctx_sync_ = nullptr;
  RunExtAsyncFn run_ext_async_ = nullptr;
  RunAsyncFn run_async_ = nullptr;
  CacheStatsFn cache_stats_ = nullptr;
  ResetFn reset_ = nullptr;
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
  // Per-runtime-stream marker events used by QueryAsyncStream; destroyed with
  // the stream (DestroyAsyncStream) or the process.
  std::unordered_map<void*, void*> query_events_;
  bool has_async_work_ = false;
  uint64_t stat_ext_submits_ = 0;
  uint64_t stat_copy_submits_ = 0;
  uint64_t stat_dependency_syncs_ = 0;
  uint64_t stat_fallbacks_ = 0;
};

std::vector<std::pair<std::string, double>> Runtime::RunRecorded(int iters,
                                                                 bool remap,
                                                                 bool use_async) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  EnsureLoaded();
  if (!ctx_) {
    ctx_ = open_();
    TORCH_CHECK(ctx_ != nullptr, "s600ops: s600_open() failed");
  }
  const auto& tasks = ReplayStateGet().tasks;
  if (tasks.empty()) return {{"replay_ms", 0.0}, {"tasks", 0.0}};

  using MmFn = int (*)(void*, int, int, int, const uint16_t*, const void*,
                       uint16_t*, double*);
  using BmmFn = int (*)(void*, int, int, int, int, const float*, const float*,
                        float*);
  using ReduceFn = int (*)(void*, const char*, int, int, const float*, float*);
  using SoftmaxFn = int (*)(void*, int, int, const float*, float*, int);
  auto sym = [&](const char* name) -> void* { return dlsym(lib_, name); };
  MmFn tae_mm = reinterpret_cast<MmFn>(sym("s600_tae_mm_f16"));
  BmmFn tae_bmm = reinterpret_cast<BmmFn>(sym("s600_tae_bmm_f32"));
  BmmFn vpu_bmm = reinterpret_cast<BmmFn>(sym("s600_vpu_bmm_f32"));
  ReduceFn reduce = reinterpret_cast<ReduceFn>(sym("s600_vpu_reduce_f32"));
  SoftmaxFn softmax =
      reinterpret_cast<SoftmaxFn>(sym("s600_vpu_row_softmax_f32"));

  // Every recorded pointer (inputs, outputs, workspaces) is remapped to a
  // fresh zeroed buffer. This guarantees the replay never dereferences a stale
  // host/device pointer left behind by a temporary scratch tensor from the
  // recording step; it is a timing prototype (data is dummy), not a semantic
  // replay. TAE prepared-weight handles (role 8) are opaque and kept as-is.
  std::unordered_map<void*, size_t> need;
  if (remap) {
    for (const auto& t : tasks) {
      for (int i = 0; i < t.nbufs && i < 8; ++i) {
        if ((t.roles[i] & 7) == 0 || t.ptrs[i] == nullptr) continue;
        size_t sz = std::max<size_t>(t.sizes[i], 64);
        auto it = need.find(t.ptrs[i]);
        if (it == need.end()) {
          need.emplace(t.ptrs[i], sz);
        } else if (it->second < sz) {
          it->second = sz;
        }
      }
    }
  }
  std::vector<at::Tensor> keep;
  std::unordered_map<void*, void*> pmap;
  keep.reserve(need.size());
  if (!need.empty()) {
    auto opts = at::TensorOptions().dtype(at::kByte).device(at::kPrivateUse1);
    for (const auto& kv : need) {
      at::Tensor buf = at::empty({static_cast<int64_t>(kv.second)}, opts);
      std::memset(buf.data_ptr(), 0, kv.second);
      pmap.emplace(kv.first, buf.data_ptr());
      keep.push_back(std::move(buf));
    }
  }
  auto ptr = [&](void* p) -> void* {
    if (!remap || p == nullptr) return p;
    auto it = pmap.find(p);
    return it == pmap.end() ? p : it->second;
  };

  void* stream = nullptr;
  if (use_async && AsyncAvailableNoLock()) stream = stream_create_(ctx_);
  double drain_ms = 0.0;
  auto drain = [&]() {
    if (stream && has_async_work_ && stream_sync_) {
      const auto d0 = std::chrono::steady_clock::now();
      const int rc = stream_sync_(stream);
      const auto d1 = std::chrono::steady_clock::now();
      drain_ms += std::chrono::duration<double, std::milli>(d1 - d0).count();
      TORCH_CHECK(rc == 0, "s600ops: replay stream sync failed (rc=", rc, ")");
      has_async_work_ = false;
    }
  };
  std::unordered_map<int, double> kind_ms;

  const int n_iters = std::max(iters, 1);
  double total_ms = 0.0;
  for (int it = 0; it < n_iters; ++it) {
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& t : tasks) {
      const auto kt0 = std::chrono::steady_clock::now();
      switch (t.kind) {
        case kReplayOwnSilu:
        case kReplayVpuExt:
        case kReplayVpuCopy: {
          const KernelDesc* k = static_cast<const KernelDesc*>(t.kernel);
          void* bufs[8];
          for (int i = 0; i < t.nbufs && i < 8; ++i) {
            bufs[i] = ptr(t.ptrs[i]);
            if ((t.roles[i] & 4) != 0 && bufs[i] != nullptr) {
              std::memset(bufs[i], 0, t.sizes[i]);
            }
          }
          if (stream != nullptr && run_ext_async_ != nullptr) {
            const int rc = run_ext_async_(stream, k, bufs,
                                          static_cast<size_t>(t.nbufs),
                                          t.clean_mask, t.invalidate_mask);
            TORCH_CHECK(rc == 0, "s600ops: replay ext_async failed (rc=", rc,
                        ")");
            has_async_work_ = true;
          } else {
            double time_us = 0.0;
            const int rc = run_ext_(ctx_, k, bufs,
                                    static_cast<size_t>(t.nbufs), &time_us);
            TORCH_CHECK(rc == 0, "s600ops: replay ext failed (rc=", rc, ")");
          }
          break;
        }
        case kReplayTaeMm: {
          drain();
          TORCH_CHECK(tae_mm != nullptr, "s600ops: replay missing tae_mm");
          TORCH_CHECK(t.source_weight.defined() &&
                          t.source_weight.unsafeGetTensorImpl()->version_counter().current_version() ==
                              t.weight_version,
                      "s600ops: replay weight changed; capture the graph again");
          const int rc = tae_mm(ctx_, t.i0, t.i1, t.i2,
                                reinterpret_cast<const uint16_t*>(ptr(t.ptrs[0])),
                                t.ptrs[1],
                                reinterpret_cast<uint16_t*>(ptr(t.ptrs[2])),
                                nullptr);
          TORCH_CHECK(rc == 0, "s600ops: replay tae_mm failed (rc=", rc, ")");
          break;
        }
        case kReplayTaeBmm: {
          drain();
          TORCH_CHECK(tae_bmm != nullptr, "s600ops: replay missing tae_bmm");
          const float* a = reinterpret_cast<const float*>(ptr(t.ptrs[0]));
          const float* b = reinterpret_cast<const float*>(ptr(t.ptrs[1]));
          float* c = reinterpret_cast<float*>(ptr(t.ptrs[2]));
          int rc = tae_bmm(ctx_, t.i0, t.i1, t.i2, t.i3, a, b, c);
          if (rc == -1 && vpu_bmm != nullptr) {
            const char* allow = std::getenv("FLAGOS_S600_ALLOW_VPU_BMM");
            TORCH_CHECK(allow && std::strcmp(allow, "1") == 0,
                        "s600ops: unsupported replay bmm; set "
                        "FLAGOS_S600_ALLOW_VPU_BMM=1 only for debugging");
            rc = vpu_bmm(ctx_, t.i0, t.i1, t.i2, t.i3, a, b, c);
          }
          TORCH_CHECK(rc == 0, "s600ops: replay bmm failed (rc=", rc, ")");
          break;
        }
        case kReplayVpuReduce: {
          drain();
          TORCH_CHECK(reduce != nullptr, "s600ops: replay missing reduce");
          const char* name = t.name ? t.name : "mean";
          const int rc = reduce(ctx_, name, t.i0, t.i1,
                                reinterpret_cast<const float*>(ptr(t.ptrs[0])),
                                reinterpret_cast<float*>(ptr(t.ptrs[1])));
          TORCH_CHECK(rc == 0, "s600ops: replay reduce failed (rc=", rc, ")");
          break;
        }
        case kReplayVpuSoftmax: {
          drain();
          TORCH_CHECK(softmax != nullptr, "s600ops: replay missing softmax");
          const int rc = softmax(
              ctx_, t.i0, t.i1,
              reinterpret_cast<const float*>(ptr(t.ptrs[0])),
              reinterpret_cast<float*>(ptr(t.ptrs[1])), t.i2);
          TORCH_CHECK(rc == 0, "s600ops: replay softmax failed (rc=", rc, ")");
          break;
        }
        default:
          TORCH_CHECK(false, "s600ops: replay unknown task kind ", t.kind);
      }
      const auto kt1 = std::chrono::steady_clock::now();
      kind_ms[t.kind] += std::chrono::duration<double, std::milli>(kt1 - kt0).count();
    }
    drain();
    const auto t1 = std::chrono::steady_clock::now();
    total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
  if (stream != nullptr && stream_destroy_ != nullptr) {
    stream_destroy_(stream);
  }
  double n_vpu = 0, n_ext = 0, n_mm = 0, n_bmm = 0, n_reduce = 0, n_softmax = 0, n_own = 0;
  for (const auto& t : tasks) {
    if (t.kind == kReplayVpuExt) ++n_ext;
    else if (t.kind == kReplayVpuCopy) ++n_vpu;
    else if (t.kind == kReplayOwnSilu) ++n_own;
    else if (t.kind == kReplayTaeMm) ++n_mm;
    else if (t.kind == kReplayTaeBmm) ++n_bmm;
    else if (t.kind == kReplayVpuReduce) ++n_reduce;
    else if (t.kind == kReplayVpuSoftmax) ++n_softmax;
  }
  auto km = [&](int k) { return kind_ms[k] / n_iters; };
  return {{"replay_ms", total_ms / n_iters},
          {"tasks", static_cast<double>(tasks.size())},
          {"iters", static_cast<double>(n_iters)},
          {"buffers", static_cast<double>(keep.size())},
          {"vpu_ext", n_ext},
          {"vpu_copy", n_vpu},
          {"tae_mm", n_mm},
          {"tae_bmm", n_bmm},
          {"vpu_reduce", n_reduce},
          {"vpu_softmax", n_softmax},
          {"own_silu", n_own},
          {"ms_vpu_ext", km(kReplayVpuExt)},
          {"ms_vpu_copy", km(kReplayVpuCopy)},
          {"ms_tae_mm", km(kReplayTaeMm)},
          {"ms_tae_bmm", km(kReplayTaeBmm)},
          {"ms_vpu_reduce", km(kReplayVpuReduce)},
          {"ms_vpu_softmax", km(kReplayVpuSoftmax)},
          {"ms_own_silu", km(kReplayOwnSilu)},
          {"ms_drain", drain_ms / n_iters}};
}

// --- shape / dtype helpers ------------------------------------------------

// The SDK's f16.binary family has an exact 48K bucket. A scalar RHS can
// reuse one immutable bucket across all tiles of a contiguous activation.
constexpr int64_t kHalfScalarTile = 49152;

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

// Even a contiguous view can start just two bytes into its allocation. The
// VPU can silently read the wrong elements from such a binding. Keep the
// same conservative alignment for ordinary buckets and full scalar tiles.
bool IsVpuAligned(const void* ptr) {
  return reinterpret_cast<uintptr_t>(ptr) % 256 == 0;
}

// True when `t` can be handed to s600_run_ext without a copy: same device and
// dtype, contiguous, exactly the broadcast shape, and its storage covers the
// full bucket byte size (the VPU kernel may touch the whole bucket buffer).
bool CanUseDirectly(const at::Tensor& t, const at::Tensor& ref,
                    const std::vector<int64_t>& out_shape, int64_t n,
                    const Runtime::Shape& shape, size_t itemsize) {
  if (!t.defined() || t.device() != ref.device() ||
      t.scalar_type() != ref.scalar_type() || !t.is_contiguous() ||
      t.sizes().vec() != out_shape || !IsVpuAligned(t.const_data_ptr())) {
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

std::vector<std::pair<std::string, double>> S600ReplayRun(int iters,
                                                          bool remap,
                                                          bool use_async) {
  return Runtime::Get().RunRecorded(iters, remap, use_async);
}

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

bool IsTrueDivision(const OpSignature& sig) {
  return sig.op && sig.unys && std::strcmp(sig.op, "mul") == 0 &&
         std::strcmp(sig.unys, "rec") == 0;
}

// Integer operands use the same native, mapped-memory path as BinaryInt, but
// true division promotes *before* arithmetic. Do not truncate a scalar divisor
// to the numerator dtype or change the existing floating-point VPU path.
at::Tensor DivideIntegral(const at::Tensor& self, const at::Tensor* tensor,
                          const at::Scalar* scalar) {
  StreamSync("true_div");
  elem::CheckDevice(self, "div");
  elem::CheckDtype(self, "div");
  auto state = at::native::update_result_type_state(self, {});
  if (tensor) {
    elem::CheckDevice(*tensor, "div");
    elem::CheckDtype(*tensor, "div");
    state = at::native::update_result_type_state(*tensor, state);
  } else {
    state = at::native::update_result_type_state(*scalar, state);
  }
  auto dtype = at::native::result_type(state);
  if (c10::isIntegralType(dtype, /*includeBool=*/true)) {
    dtype = c10::get_default_dtype_as_scalartype();
  }
  TORCH_CHECK(elem::IsFloatType(dtype), "s600ops: unsupported div dtype ", dtype);
  const auto& ref = self.device().is_privateuseone() || !tensor ? self : *tensor;
  TORCH_CHECK(ref.device().is_privateuseone(), "s600ops: div requires a flagos tensor");
  const auto shape = elem::BroadcastShape({&self, tensor});
  auto out = at::empty(shape, ref.options().dtype(dtype));
  const auto es = elem::EffStrides(self, shape);
  const auto eo = tensor ? elem::EffStrides(*tensor, shape) : std::vector<int64_t>{};
  const double divisor = scalar ? scalar->toDouble() : 0.0;
  for (int64_t i = 0; i < out.numel(); ++i) {
    const double a = elem::ReadD(self, elem::Offset(i, shape, es));
    const double b = tensor ? elem::ReadD(*tensor, elem::Offset(i, shape, eo)) : divisor;
    elem::WriteD(out, i, dtype == at::kDouble ? a / b :
                   static_cast<float>(a) / static_cast<float>(b));
  }
  return out;
}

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
  TORCH_CHECK(op == "add" || op == "sub" || op == "mul" ||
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
  // Python scalar arithmetic normally reaches the tensor overload with a
  // wrapped CPU scalar. Keep this on the same VPU path as the scalar overload.
  if (self.is_privateuseone() && self.scalar_type() == at::kHalf &&
      self.numel() > kHalfScalarTile && other.is_cpu() && other.dim() == 0 &&
      !other.is_complex() && f16.kind && std::strcmp(f16.kind, "f16.binary") == 0) {
    return BinaryScalar(self, other.item(), alpha, false, f32, f16);
  }
  if (IsTrueDivision(f32) &&
      (c10::isIntegralType(self.scalar_type(), true) ||
       c10::isIntegralType(other.scalar_type(), true))) {
    return DivideIntegral(self, &other, nullptr);
  }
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
  if (IsTrueDivision(f32) && c10::isIntegralType(dtype, true)) {
    return DivideIntegral(self, nullptr, &other);
  }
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
  const bool tiled = kind == "f16.binary" && n > kHalfScalarTile &&
                     self.is_contiguous() && !scalar_first;
  const auto shape = rt.ShapeFor(kind, tiled ? kHalfScalarTile : n, label, self);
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

  uint32_t bits = 0;
  std::memcpy(&bits, &scalar_f, sizeof(bits));
  const std::string key = kind + "|" + op + "|" + unys + "|" +
                          std::to_string(static_cast<int>(dtype)) + "|" +
                          std::to_string(shape.bucket) + "|" +
                          std::to_string(bits);
  at::Tensor sbuf = rt.ScalarBuffer(self, key, scalar_f, bucket_elems);

  if (tiled) {
    TORCH_CHECK(!S600ReplayRecording(),
                "s600ops: tiled scalar operations cannot be recorded");
    TORCH_CHECK(bucket_elems == kHalfScalarTile,
                "s600ops: unexpected f16.binary tile capacity");
    // Only aligned full tiles can be read directly. Stage offset views and
    // short tails in a single buffer reused after each synchronous submission.
    StreamSync("scalar_tiles");
    const int64_t tail = n % bucket_elems;
    const int64_t padded = tail == 0 ? n : n + bucket_elems - tail;
    auto output = at::empty({padded}, self.options());
    auto* dst = output.data_ptr<c10::Half>();
    auto* src = self.data_ptr<c10::Half>();
    at::Tensor scratch;
    for (int64_t pos = 0; pos < n; pos += bucket_elems) {
      auto* tile = src + pos;
      const auto count = std::min(n - pos, bucket_elems);
      if (count < bucket_elems || !IsVpuAligned(tile)) {
        if (!scratch.defined()) scratch = at::empty({bucket_elems}, self.options());
        scratch.narrow(0, 0, count).copy_(self.view({n}).narrow(0, pos, count));
        tile = scratch.data_ptr<c10::Half>();
      }
      rt.Submit(kind, op, unys, shape.bucket, false, 0.0f,
                {tile, sbuf.data_ptr()}, dst + pos, self, label, nbytes);
    }
    return output.narrow(0, 0, n).view(out_shape);
  }

  at::Tensor out_buf = at::empty({bucket_elems}, self.options());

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

namespace {
struct OwnKernelSlot {
  std::unique_ptr<uint8_t[]> image;
  alignas(16) uint8_t desc[88];
};
std::mutex g_own_mu;
std::unordered_map<int, std::unique_ptr<OwnKernelSlot>> g_own_slots;
}  // namespace

int SiluPadElems(int n) {
  void* lib = LibraryHandle();
  if (!lib) return 0;
  using BufSizeFn = size_t (*)(int);
  auto bufsize = reinterpret_cast<BufSizeFn>(
      dlsym(lib, "s600_own_silu_mul_bufsize"));
  if (!bufsize) return 0;
  return static_cast<int>(bufsize(n) / 2);
}

bool OwnSiluRaw(const at::Tensor& gate_pad, const at::Tensor& up_pad,
                at::Tensor& out_pad, int n) {
  namespace elem = ::flagos::bpu::s600::elem;
  elem::CheckDevice(gate_pad, "silu_raw");
  elem::CheckDevice(up_pad, "silu_raw");
  elem::CheckDevice(out_pad, "silu_raw");
  TORCH_CHECK(gate_pad.scalar_type() == at::kHalf &&
                  up_pad.scalar_type() == at::kHalf &&
                  out_pad.scalar_type() == at::kHalf,
              "silu_raw expects f16");
  TORCH_CHECK(gate_pad.is_contiguous() && up_pad.is_contiguous() &&
                  out_pad.is_contiguous(),
              "silu_raw expects contiguous");
  const int pad = SiluPadElems(n);
  TORCH_CHECK(pad > 0 && gate_pad.numel() >= pad &&
                  up_pad.numel() >= pad && out_pad.numel() >= pad,
              "silu_raw padded buffers too small: need ", pad);
  void* lib = LibraryHandle();
  TORCH_CHECK(lib != nullptr, "s600ops: libs600ops.so is not loaded");
  using MakeNFn = int (*)(int, void*, uint8_t*);
  using RunExtExFn = int (*)(void*, const void*, void* const*, size_t,
                             uint64_t, uint64_t, double*);
  auto make_n = reinterpret_cast<MakeNFn>(
      dlsym(lib, "s600_own_silu_mul_make_n"));
  auto run_ext = reinterpret_cast<RunExtExFn>(dlsym(lib, "s600_run_ext_ex"));
  TORCH_CHECK(make_n && run_ext, "s600ops: missing silu_raw symbols");
  OwnKernelSlot* slot = nullptr;
  {
    std::lock_guard<std::mutex> gl(g_own_mu);
    auto it = g_own_slots.find(n);
    if (it == g_own_slots.end()) {
      auto s = std::make_unique<OwnKernelSlot>();
      s->image = std::make_unique<uint8_t[]>(kImageLen);
      std::memset(s->desc, 0, sizeof(s->desc));
      const int rc = make_n(n, s->desc, s->image.get());
      TORCH_CHECK(rc == 0, "silu_raw make_n failed (rc=", rc, ")");
      slot = s.get();
      g_own_slots.emplace(n, std::move(s));
    } else {
      slot = it->second.get();
    }
  }
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  double time_us = 0.0;
  void* bufs[3] = {gate_pad.data_ptr(), up_pad.data_ptr(),
                   out_pad.data_ptr()};
  const int rc = run_ext(RuntimeContext(), slot->desc, bufs, 3, 0x0ull,
                         0x0ull, &time_us);
  TORCH_CHECK(rc == 0, "s600ops: silu_raw failed (rc=", rc, ")");
  return true;
}

at::Tensor SiluMulOwn(const at::Tensor& gate, const at::Tensor& up, bool reuse_out) {
  namespace elem = ::flagos::bpu::s600::elem;
  elem::CheckDevice(gate, "silu_mul");
  elem::CheckDevice(up, "silu_mul");
  TORCH_CHECK(gate.scalar_type() == at::kHalf && up.scalar_type() == at::kHalf,
              "s600ops: silu_mul expects float16 tensors, got ",
              gate.scalar_type(), " and ", up.scalar_type());
  TORCH_CHECK(gate.sizes() == up.sizes(),
              "s600ops: silu_mul gate/up shapes differ: ", gate.sizes(),
              " vs ", up.sizes());
  TORCH_CHECK(gate.is_contiguous() && up.is_contiguous(),
              "s600ops: silu_mul expects contiguous inputs");
  const int64_t n64 = gate.numel();
  TORCH_CHECK(n64 >= 1 && n64 <= 49152,
              "s600ops: silu_mul supports n in 1..49152, got ", n64);
  const int n = static_cast<int>(n64);
  const char* aenv = std::getenv("FLAGOS_S600_ASYNC");
  const bool need_sync = aenv != nullptr && std::strcmp(aenv, "0") != 0;
  if (need_sync) StreamSync("silu_mul");
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  void* lib = LibraryHandle();
  TORCH_CHECK(lib != nullptr, "s600ops: libs600ops.so is not loaded");
  using BufSizeFn = size_t (*)(int);
  using MakeNFn = int (*)(int, void*, uint8_t*);
  using RunCopyFn = int (*)(void*, const void*, const void* const*, size_t,
                            void*, size_t, double*);
  BufSizeFn bufsize =
      reinterpret_cast<BufSizeFn>(dlsym(lib, "s600_own_silu_mul_bufsize"));
  MakeNFn make_n =
      reinterpret_cast<MakeNFn>(dlsym(lib, "s600_own_silu_mul_make_n"));
  RunCopyFn run_copy = reinterpret_cast<RunCopyFn>(dlsym(lib, "s600_run"));
  TORCH_CHECK(bufsize && make_n && run_copy,
              "s600ops: libs600ops is missing s600_own_silu_mul_* / s600_run; "
              "sync a newer s600-ops build");
  const size_t bs = bufsize(n);
  TORCH_CHECK(bs >= static_cast<size_t>(n) * 2,
              "s600ops: silu_mul bufsize(", n, ")=", bs, " too small");
  OwnKernelSlot* slot = nullptr;
  {
    std::lock_guard<std::mutex> gl(g_own_mu);
    auto it = g_own_slots.find(n);
    if (it == g_own_slots.end()) {
      auto s = std::make_unique<OwnKernelSlot>();
      s->image = std::make_unique<uint8_t[]>(kImageLen);
      std::memset(s->desc, 0, sizeof(s->desc));
      const int rc = make_n(n, s->desc, s->image.get());
      TORCH_CHECK(rc == 0, "s600ops: s600_own_silu_mul_make_n(", n,
                  ") failed (rc=", rc, ")");
      slot = s.get();
      g_own_slots.emplace(n, std::move(s));
    } else {
      slot = it->second.get();
    }
  }
  // The kernel processes the whole bucket (trailing elements included), so
  // inputs smaller than the bucket are staged in padded flag0 buffers.
  at::Tensor gate_pad, up_pad, out_pad;
  const void* gin = gate.const_data_ptr();
  const void* uin = up.const_data_ptr();
  {
    std::lock_guard<std::mutex> gl(g_own_mu);
    static std::unordered_map<int, at::Tensor> g_pad_g, g_pad_u, g_pad_o;
    if (static_cast<size_t>(gate.nbytes()) < bs) {
      auto& pg = g_pad_g[n];
      if (!pg.defined() || pg.device() != gate.device() ||
          pg.numel() != static_cast<int64_t>(bs / 2)) {
        pg = at::empty({static_cast<int64_t>(bs / 2)}, gate.options());
      }
      std::memcpy(pg.data_ptr(), gin, static_cast<size_t>(n) * 2);
      gate_pad = pg;
      gin = gate_pad.const_data_ptr();
    }
    if (static_cast<size_t>(up.nbytes()) < bs) {
      auto& pu = g_pad_u[n];
      if (!pu.defined() || pu.device() != up.device() ||
          pu.numel() != static_cast<int64_t>(bs / 2)) {
        pu = at::empty({static_cast<int64_t>(bs / 2)}, up.options());
      }
      std::memcpy(pu.data_ptr(), uin, static_cast<size_t>(n) * 2);
      up_pad = pu;
      uin = up_pad.const_data_ptr();
    }
    if (reuse_out) {
      auto& po = g_pad_o[n];
      if (!po.defined() || po.device() != gate.device() ||
          po.numel() != static_cast<int64_t>(bs / 2)) {
        po = at::empty({static_cast<int64_t>(bs / 2)}, gate.options());
      }
      out_pad = po;
    } else {
      out_pad = at::empty({static_cast<int64_t>(bs / 2)}, gate.options());
    }
  }
  const void* ins[2] = {gin, uin};
  double time_us = 0.0;
  if (S600ReplayRecording()) {
    const KernelDesc* kd = reinterpret_cast<const KernelDesc*>(slot->desc);
    std::vector<void*> bufs = {const_cast<void*>(gin), const_cast<void*>(uin),
                               out_pad.data_ptr()};
    S600ReplayTask t = MakeVpuReplayTask(*kd, kReplayOwnSilu, bufs,
                                         out_pad.data_ptr(), bs);
    S600ReplayRecordTask(t);
  }
  const int rc = run_copy(RuntimeContext(), slot->desc, ins, 2,
                          out_pad.data_ptr(), bs, &time_us);
  TORCH_CHECK(rc == 0, "s600ops: silu_mul own kernel failed (rc=", rc,
              ") for n=", n);
  return out_pad.narrow(0, 0, n).view(gate.sizes());
}

bool OwnRmsNormAvailable() {
  void* lib = LibraryHandle();
  if (!lib) return false;
  return dlsym(lib, "s600_own_rmsnorm_bufsize") &&
         dlsym(lib, "s600_own_rmsnorm_rows_bufsize") &&
         dlsym(lib, "s600_own_rmsnorm_make_n") &&
         dlsym(lib, "s600_own_rmsnorm_make_rows") &&
         dlsym(lib, "s600_run");
}

bool RmsNormOwnOut(const at::Tensor& x, const at::Tensor& w, at::Tensor& out,
                   int rows) {
  namespace elem = ::flagos::bpu::s600::elem;
  elem::CheckDevice(x, "rmsnorm_own");
  elem::CheckDevice(w, "rmsnorm_own");
  elem::CheckDevice(out, "rmsnorm_own");
  TORCH_CHECK(x.scalar_type() == at::kHalf && w.scalar_type() == at::kHalf &&
                  out.scalar_type() == at::kHalf,
              "rmsnorm_own expects f16 tensors");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && out.is_contiguous(),
              "rmsnorm_own expects contiguous tensors");
  TORCH_CHECK(rows >= 1 && x.numel() > 0 && x.numel() % rows == 0,
              "rmsnorm_own bad rows=", rows, " numel=", x.numel());
  const int d = static_cast<int>(x.numel() / rows);
  TORCH_CHECK(w.numel() == x.numel() && out.numel() == x.numel(),
              "rmsnorm_own w/out numel mismatch");
  TORCH_CHECK((rows == 1 && (d == 128 || d == 256 || d == 512 || d == 1024)) ||
                  (d == 128 && (rows == 4 || rows == 8 || rows == 16)) ||
                  (d == 1024 && rows == 2),
              "rmsnorm_own unsupported shape d=", d, " rows=", rows);
  void* lib = LibraryHandle();
  TORCH_CHECK(lib != nullptr, "s600ops: libs600ops.so is not loaded");
  using BufSizeFn = size_t (*)(int);
  using RowsBufSizeFn = size_t (*)(int, int);
  using MakeNFn = int (*)(int, void*, uint8_t*);
  using MakeRowsFn = int (*)(int, int, void*, uint8_t*);
  using RunCopyFn = int (*)(void*, const void*, const void* const*, size_t,
                            void*, size_t, double*);
  auto bufsize = reinterpret_cast<BufSizeFn>(
      dlsym(lib, "s600_own_rmsnorm_bufsize"));
  auto rows_bufsize = reinterpret_cast<RowsBufSizeFn>(
      dlsym(lib, "s600_own_rmsnorm_rows_bufsize"));
  auto make_n =
      reinterpret_cast<MakeNFn>(dlsym(lib, "s600_own_rmsnorm_make_n"));
  auto make_rows =
      reinterpret_cast<MakeRowsFn>(dlsym(lib, "s600_own_rmsnorm_make_rows"));
  auto run_copy = reinterpret_cast<RunCopyFn>(dlsym(lib, "s600_run"));
  TORCH_CHECK(bufsize && rows_bufsize && make_n && make_rows && run_copy,
              "s600ops: libs600ops is missing s600_own_rmsnorm_* / s600_run");
  const size_t bs = rows == 1 ? bufsize(d) : rows_bufsize(d, rows);
  TORCH_CHECK(bs >= static_cast<size_t>(x.numel()) * 2,
              "rmsnorm_own bufsize too small");
  TORCH_CHECK(static_cast<size_t>(x.nbytes()) >= bs &&
                  static_cast<size_t>(w.nbytes()) >= bs &&
                  static_cast<size_t>(out.nbytes()) >= bs,
              "rmsnorm_own buffers must be padded to ", bs, " bytes");
  const int key = rows * 10000 + d;
  OwnKernelSlot* slot = nullptr;
  {
    std::lock_guard<std::mutex> gl(g_own_mu);
    auto it = g_own_slots.find(key);
    if (it == g_own_slots.end()) {
      auto s = std::make_unique<OwnKernelSlot>();
      s->image = std::make_unique<uint8_t[]>(kImageLen);
      std::memset(s->desc, 0, sizeof(s->desc));
      const int rc = rows == 1 ? make_n(d, s->desc, s->image.get())
                               : make_rows(d, rows, s->desc, s->image.get());
      TORCH_CHECK(rc == 0, "rmsnorm_own make_n failed (rc=", rc,
                  ") d=", d, " rows=", rows);
      slot = s.get();
      g_own_slots.emplace(key, std::move(s));
    } else {
      slot = it->second.get();
    }
  }
  StreamSync("rmsnorm_own");
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  const void* ins[2] = {x.const_data_ptr(), w.const_data_ptr()};
  double time_us = 0.0;
  const int rc = run_copy(RuntimeContext(), slot->desc, ins, 2,
                          out.data_ptr(), bs, &time_us);
  TORCH_CHECK(rc == 0, "s600ops: rmsnorm own kernel failed (rc=", rc,
              ") d=", d, " rows=", rows);
  AsyncCtxSync();
  return true;
}

bool RmsNormOwnExt(const at::Tensor& x, const at::Tensor& w,
                   at::Tensor& out, int d, int rows) {
  void* lib = LibraryHandle();
  TORCH_CHECK(lib != nullptr, "s600ops: libs600ops.so is not loaded");
  using BufSizeFn = size_t (*)(int);
  using RowsBufSizeFn = size_t (*)(int, int);
  using MakeNFn = int (*)(int, void*, uint8_t*);
  using MakeRowsFn = int (*)(int, int, void*, uint8_t*);
  using RunExtExFn = int (*)(void*, const void*, void* const*, size_t,
                             uint64_t, uint64_t, double*);
  auto bufsize = reinterpret_cast<BufSizeFn>(dlsym(lib, "s600_own_rmsnorm_bufsize"));
  auto rows_bufsize = reinterpret_cast<RowsBufSizeFn>(dlsym(lib, "s600_own_rmsnorm_rows_bufsize"));
  auto make_n = reinterpret_cast<MakeNFn>(dlsym(lib, "s600_own_rmsnorm_make_n"));
  auto make_rows = reinterpret_cast<MakeRowsFn>(dlsym(lib, "s600_own_rmsnorm_make_rows"));
  auto run_ext = reinterpret_cast<RunExtExFn>(dlsym(lib, "s600_run_ext_ex"));
  TORCH_CHECK(bufsize && rows_bufsize && make_n && make_rows && run_ext,
              "s600ops: missing rmsnorm ext symbols");
  const size_t bs = rows == 1 ? bufsize(d) : rows_bufsize(d, rows);
  TORCH_CHECK(static_cast<size_t>(x.nbytes()) >= bs &&
                  static_cast<size_t>(w.nbytes()) >= bs &&
                  static_cast<size_t>(out.nbytes()) >= bs,
              "rmsnorm_ext buffers not padded");
  const int key = rows * 10000 + d;
  OwnKernelSlot* slot = nullptr;
  {
    std::lock_guard<std::mutex> gl(g_own_mu);
    auto it = g_own_slots.find(key);
    if (it == g_own_slots.end()) {
      auto s = std::make_unique<OwnKernelSlot>();
      s->image = std::make_unique<uint8_t[]>(kImageLen);
      std::memset(s->desc, 0, sizeof(s->desc));
      const int rc = rows == 1 ? make_n(d, s->desc, s->image.get())
                               : make_rows(d, rows, s->desc, s->image.get());
      TORCH_CHECK(rc == 0, "rmsnorm_ext make failed");
      slot = s.get(); g_own_slots.emplace(key, std::move(s));
    } else { slot = it->second.get(); }
  }
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  void* bufs[3] = {x.data_ptr(), w.data_ptr(), out.data_ptr()};
  double time_us = 0.0;
  const int rc = run_ext(RuntimeContext(), slot->desc, bufs, 3, 0x2ull,
                         0x0ull, &time_us);
  TORCH_CHECK(rc == 0, "s600ops: rmsnorm_ext failed (rc=", rc, ")");
  return true;
}

void KvWriteChunk(const at::Tensor& kv_k, const at::Tensor& kv_v,
                  const at::Tensor& k, const at::Tensor& v, int n_rep,
                  int layer, int pos, int t) {
  namespace elem = ::flagos::bpu::s600::elem;
  elem::CheckDevice(kv_k, "kv_write_chunk");
  elem::CheckDevice(k, "kv_write_chunk");
  TORCH_CHECK(kv_k.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf,
              "kv_write_chunk expects f16");
  TORCH_CHECK(kv_k.dim() == 4 && k.dim() == 3,
              "kv_write_chunk bad shapes");
  TORCH_CHECK(n_rep >= 1 && layer >= 0 && pos >= 0 && t >= 1,
              "kv_write_chunk bad args");
  TORCH_CHECK(kv_k.size(0) > layer && kv_k.is_contiguous() &&
                  kv_v.is_contiguous() && k.is_contiguous() &&
                  v.is_contiguous(),
              "kv_write_chunk expects contiguous tensors");
  const int64_t H = kv_k.size(1), S = kv_k.size(2), D = kv_k.size(3);
  const int64_t nkv = k.size(0);
  TORCH_CHECK(k.size(1) == t && k.size(2) == D && nkv * n_rep == H &&
                  v.sizes() == k.sizes(),
              "kv_write_chunk shape mismatch");
  TORCH_CHECK(pos + t <= S, "kv_write_chunk pos+t exceeds max_seq");
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  AsyncCtxSync();
  auto* dk = static_cast<uint16_t*>(kv_k.data_ptr());
  auto* dv = static_cast<uint16_t*>(kv_v.data_ptr());
  const auto* sk = static_cast<const uint16_t*>(k.const_data_ptr());
  const auto* sv = static_cast<const uint16_t*>(v.const_data_ptr());
  const size_t row = static_cast<size_t>(D) * sizeof(uint16_t);
  for (int64_t g = 0; g < nkv; ++g) {
    for (int64_t r = 0; r < n_rep; ++r) {
      const int64_t h = g * n_rep + r;
      for (int64_t n = 0; n < t; ++n) {
        const size_t src = ((g * t + n) * D) * sizeof(uint16_t);
        const size_t dst =
            (((static_cast<size_t>(layer) * H + h) * S + (pos + n)) * D) *
            sizeof(uint16_t);
        std::memcpy(reinterpret_cast<uint8_t*>(dk) + dst,
                    reinterpret_cast<const uint8_t*>(sk) + src, row);
        std::memcpy(reinterpret_cast<uint8_t*>(dv) + dst,
                    reinterpret_cast<const uint8_t*>(sv) + src, row);
      }
    }
  }
}

bool OwnRopeAvailable() {
  void* lib = LibraryHandle();
  if (!lib) return false;
  return dlsym(lib, "s600_own_rope_bufsize") &&
         dlsym(lib, "s600_own_rope_make_rows") && dlsym(lib, "s600_run");
}

bool OwnRopeF16Table() {
  void* lib = LibraryHandle();
  if (!lib) return false;
  return dlsym(lib, "s600_own_rope_f32_make_rows") != nullptr ||
         dlsym(lib, "s600_own_qknorm_make_rows") != nullptr;
}

bool RopeOwnOut(const at::Tensor& x, const at::Tensor& cs, at::Tensor& out,
                int rows) {
  namespace elem = ::flagos::bpu::s600::elem;
  elem::CheckDevice(x, "rope_own");
  elem::CheckDevice(cs, "rope_own");
  elem::CheckDevice(out, "rope_own");
  const bool f16tab = OwnRopeF16Table();
  TORCH_CHECK(x.scalar_type() == at::kHalf && out.scalar_type() == at::kHalf &&
                  cs.scalar_type() == (f16tab ? at::kHalf : at::kFloat),
              "rope_own expects f16 x/out and ",
              f16tab ? "f16 (new layout) cs" : "f32 (legacy layout) cs",
              ", got cs dtype ", cs.scalar_type());
  TORCH_CHECK(x.is_contiguous() && cs.is_contiguous() && out.is_contiguous(),
              "rope_own expects contiguous tensors");
  TORCH_CHECK(rows == 4 || rows == 8 || rows == 16,
              "rope_own rows must be 4/8/16, got ", rows);
  const int64_t cs_need = f16tab ? rows * 128 : rows * 64;
  TORCH_CHECK(x.numel() == rows * 128 && out.numel() == rows * 128 &&
                  cs.numel() == cs_need,
              "rope_own shape mismatch x=", x.numel(), " cs=", cs.numel(),
              " out=", out.numel(), " rows=", rows, " expect_cs=", cs_need);
  void* lib = LibraryHandle();
  TORCH_CHECK(lib != nullptr, "s600ops: libs600ops.so is not loaded");
  using BufSizeFn = size_t (*)(int);
  using MakeRowsFn = int (*)(int, void*, uint8_t*);
  using RunCopyFn = int (*)(void*, const void*, const void* const*, size_t,
                            void*, size_t, double*);
  auto bufsize =
      reinterpret_cast<BufSizeFn>(dlsym(lib, "s600_own_rope_bufsize"));
  auto make_rows =
      reinterpret_cast<MakeRowsFn>(dlsym(lib, "s600_own_rope_make_rows"));
  auto run_copy = reinterpret_cast<RunCopyFn>(dlsym(lib, "s600_run"));
  TORCH_CHECK(bufsize && make_rows && run_copy,
              "s600ops: libs600ops is missing s600_own_rope_* / s600_run");
  const size_t bs = bufsize(rows);
  TORCH_CHECK(bs == static_cast<size_t>(rows) * 256,
              "rope_own unexpected bufsize(", rows, ")=", bs);
  TORCH_CHECK(static_cast<size_t>(x.nbytes()) >= bs &&
                  static_cast<size_t>(cs.nbytes()) >= bs &&
                  static_cast<size_t>(out.nbytes()) >= bs,
              "rope_own buffers must be padded to ", bs, " bytes");
  const int key = 30000 + rows;
  OwnKernelSlot* slot = nullptr;
  {
    std::lock_guard<std::mutex> gl(g_own_mu);
    auto it = g_own_slots.find(key);
    if (it == g_own_slots.end()) {
      auto s = std::make_unique<OwnKernelSlot>();
      s->image = std::make_unique<uint8_t[]>(kImageLen);
      std::memset(s->desc, 0, sizeof(s->desc));
      const int rc = make_rows(rows, s->desc, s->image.get());
      TORCH_CHECK(rc == 0, "rope_own make_rows failed (rc=", rc,
                  ") rows=", rows);
      slot = s.get();
      g_own_slots.emplace(key, std::move(s));
    } else {
      slot = it->second.get();
    }
  }
  StreamSync("rope_own");
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  const void* ins[2] = {x.const_data_ptr(), cs.const_data_ptr()};
  double time_us = 0.0;
  const int rc = run_copy(RuntimeContext(), slot->desc, ins, 2,
                          out.data_ptr(), bs, &time_us);
  TORCH_CHECK(rc == 0, "s600ops: rope own kernel failed (rc=", rc,
              ") rows=", rows);
  AsyncCtxSync();
  return true;
}

bool OwnAddAvailable() {
  void* lib = LibraryHandle();
  if (!lib) return false;
  return dlsym(lib, "s600_own_add_bufsize") &&
         dlsym(lib, "s600_own_add_make") && dlsym(lib, "s600_run");
}

bool OwnAddOut(const at::Tensor& x, const at::Tensor& residual,
               at::Tensor& out) {
  namespace elem = ::flagos::bpu::s600::elem;
  elem::CheckDevice(x, "add_own");
  elem::CheckDevice(residual, "add_own");
  elem::CheckDevice(out, "add_own");
  TORCH_CHECK(x.scalar_type() == at::kHalf && residual.scalar_type() == at::kHalf &&
                  out.scalar_type() == at::kHalf,
              "add_own expects f16 tensors");
  TORCH_CHECK(x.is_contiguous() && residual.is_contiguous() && out.is_contiguous(),
              "add_own expects contiguous tensors");
  TORCH_CHECK(x.numel() == 1024 && residual.numel() == 1024 && out.numel() == 1024,
              "add_own currently supports 1024 f16 elements");
  void* lib = LibraryHandle();
  TORCH_CHECK(lib != nullptr, "s600ops: libs600ops.so is not loaded");
  using BufSizeFn = size_t (*)(void);
  using MakeFn = int (*)(void*, uint8_t*);
  using RunCopyFn = int (*)(void*, const void*, const void* const*, size_t,
                            void*, size_t, double*);
  auto bufsize = reinterpret_cast<BufSizeFn>(dlsym(lib, "s600_own_add_bufsize"));
  auto make = reinterpret_cast<MakeFn>(dlsym(lib, "s600_own_add_make"));
  auto run_copy = reinterpret_cast<RunCopyFn>(dlsym(lib, "s600_run"));
  TORCH_CHECK(bufsize && make && run_copy,
              "s600ops: libs600ops is missing s600_own_add_* / s600_run");
  const size_t bs = bufsize();
  TORCH_CHECK(bs >= 2048, "add_own unexpected bufsize ", bs);
  TORCH_CHECK(static_cast<size_t>(x.nbytes()) >= bs &&
                  static_cast<size_t>(residual.nbytes()) >= bs &&
                  static_cast<size_t>(out.nbytes()) >= bs,
              "add_own buffers must be padded to ", bs, " bytes");
  OwnKernelSlot* slot = nullptr;
  {
    std::lock_guard<std::mutex> gl(g_own_mu);
    auto it = g_own_slots.find(40000);
    if (it == g_own_slots.end()) {
      auto s = std::make_unique<OwnKernelSlot>();
      s->image = std::make_unique<uint8_t[]>(kImageLen);
      std::memset(s->desc, 0, sizeof(s->desc));
      const int rc = make(s->desc, s->image.get());
      TORCH_CHECK(rc == 0, "add_own make failed (rc=", rc, ")");
      slot = s.get();
      g_own_slots.emplace(40000, std::move(s));
    } else {
      slot = it->second.get();
    }
  }
  StreamSync("add_own");
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  const void* ins[2] = {x.const_data_ptr(), residual.const_data_ptr()};
  double time_us = 0.0;
  const int rc = run_copy(RuntimeContext(), slot->desc, ins, 2,
                          out.data_ptr(), bs, &time_us);
  TORCH_CHECK(rc == 0, "s600ops: add own kernel failed (rc=", rc, ")");
  AsyncCtxSync();
  return true;
}

bool OwnQkNormBigAvailable() {
  void* lib = LibraryHandle();
  if (!lib) return false;
  return dlsym(lib, "s600_own_qknorm_big_bufsize") &&
         dlsym(lib, "s600_own_qknorm_big_make_rows") &&
         dlsym(lib, "s600_run");
}

bool QkNormBigOut(const at::Tensor& x, const at::Tensor& wtab,
                  at::Tensor& out, int rows) {
  namespace elem = ::flagos::bpu::s600::elem;
  elem::CheckDevice(x, "qknorm_big");
  elem::CheckDevice(wtab, "qknorm_big");
  elem::CheckDevice(out, "qknorm_big");
  TORCH_CHECK(x.scalar_type() == at::kHalf && wtab.scalar_type() == at::kHalf &&
                  out.scalar_type() == at::kHalf,
              "qknorm_big expects f16 tensors");
  TORCH_CHECK(x.is_contiguous() && wtab.is_contiguous() && out.is_contiguous(),
              "qknorm_big expects contiguous tensors");
  TORCH_CHECK(rows == 32 || rows == 64 || rows == 128 || rows == 256,
              "qknorm_big rows must be 32/64/128/256, got ", rows);
  TORCH_CHECK(x.numel() == rows * 128 && out.numel() == rows * 128 &&
                  wtab.numel() == rows * 128,
              "qknorm_big shape mismatch x=", x.numel(), " wtab=", wtab.numel(),
              " out=", out.numel(), " rows=", rows);
  void* lib = LibraryHandle();
  TORCH_CHECK(lib != nullptr, "s600ops: libs600ops.so is not loaded");
  using BufSizeFn = size_t (*)(int);
  using MakeRowsFn = int (*)(int, void*, uint8_t*);
  using RunExtExFn = int (*)(void*, const void*, void* const*, size_t,
                             uint64_t, uint64_t, double*);
  using RunCopyFn = int (*)(void*, const void*, const void* const*, size_t,
                            void*, size_t, double*);
  auto bufsize = reinterpret_cast<BufSizeFn>(
      dlsym(lib, "s600_own_qknorm_big_bufsize"));
  auto make_rows = reinterpret_cast<MakeRowsFn>(
      dlsym(lib, "s600_own_qknorm_big_make_rows"));
  auto run_ext = reinterpret_cast<RunExtExFn>(dlsym(lib, "s600_run_ext_ex"));
  auto run_copy = reinterpret_cast<RunCopyFn>(dlsym(lib, "s600_run"));
  TORCH_CHECK(bufsize && make_rows && run_copy,
              "s600ops: libs600ops is missing s600_own_qknorm_big_* / s600_run");
  const size_t bs = bufsize(rows);
  TORCH_CHECK(bs == static_cast<size_t>(rows) * 256,
              "qknorm_big unexpected bufsize(", rows, ")=", bs);
  const int key = 70000 + rows;
  OwnKernelSlot* slot = nullptr;
  {
    std::lock_guard<std::mutex> gl(g_own_mu);
    auto it = g_own_slots.find(key);
    if (it == g_own_slots.end()) {
      auto s = std::make_unique<OwnKernelSlot>();
      s->image = std::make_unique<uint8_t[]>(kImageLen);
      std::memset(s->desc, 0, sizeof(s->desc));
      const int rc = make_rows(rows, s->desc, s->image.get());
      TORCH_CHECK(rc == 0, "qknorm_big make_rows failed (rc=", rc,
                  ") rows=", rows);
      slot = s.get();
      g_own_slots.emplace(key, std::move(s));
    } else {
      slot = it->second.get();
    }
  }
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  StreamSync("qknorm_big");
  double time_us = 0.0;
  int rc = -1;
  const char* ext_env = std::getenv("FLAGOS_S600_QKNORM_BIG_EXT");
  const bool use_ext = run_ext != nullptr &&
                       (ext_env == nullptr || std::strcmp(ext_env, "0") != 0);
  if (use_ext) {
    void* ptrs[3] = {x.data_ptr(), wtab.data_ptr(), out.data_ptr()};
    rc = run_ext(RuntimeContext(), slot->desc, ptrs, 3, 0x3ull, 0x4ull,
                 &time_us);
  } else {
    const void* pts[2] = {x.const_data_ptr(), wtab.const_data_ptr()};
    rc = run_copy(RuntimeContext(), slot->desc, pts, 2, out.data_ptr(), bs,
                  &time_us);
  }
  TORCH_CHECK(rc == 0, "s600ops: qknorm_big own kernel failed (rc=", rc,
              ") rows=", rows);
  AsyncCtxSync();
  return true;
}

bool OwnQkNormAvailable() {
  void* lib = LibraryHandle();
  if (!lib) return false;
  return dlsym(lib, "s600_own_qknorm_bufsize") &&
         dlsym(lib, "s600_own_qknorm_make_rows") && dlsym(lib, "s600_run");
}

bool QkNormRopeOut(const at::Tensor& x, const at::Tensor& wcs,
                   at::Tensor& out, int rows) {
  namespace elem = ::flagos::bpu::s600::elem;
  elem::CheckDevice(x, "qknorm_own");
  elem::CheckDevice(wcs, "qknorm_own");
  elem::CheckDevice(out, "qknorm_own");
  TORCH_CHECK(x.scalar_type() == at::kHalf && wcs.scalar_type() == at::kHalf &&
                  out.scalar_type() == at::kHalf,
              "qknorm_own expects f16 tensors");
  TORCH_CHECK(x.is_contiguous() && wcs.is_contiguous() && out.is_contiguous(),
              "qknorm_own expects contiguous tensors");
  TORCH_CHECK(rows == 4 || rows == 8 || rows == 16,
              "qknorm_own rows must be 4/8/16, got ", rows);
  TORCH_CHECK(x.numel() == rows * 128 && out.numel() == rows * 128 &&
                  wcs.numel() == rows * 128,
              "qknorm_own shape mismatch x=", x.numel(), " wcs=", wcs.numel(),
              " out=", out.numel(), " rows=", rows);
  void* lib = LibraryHandle();
  TORCH_CHECK(lib != nullptr, "s600ops: libs600ops.so is not loaded");
  using BufSizeFn = size_t (*)(int);
  using MakeRowsFn = int (*)(int, void*, uint8_t*);
  using RunCopyFn = int (*)(void*, const void*, const void* const*, size_t,
                            void*, size_t, double*);
  auto bufsize = reinterpret_cast<BufSizeFn>(
      dlsym(lib, "s600_own_qknorm_bufsize"));
  auto make_rows = reinterpret_cast<MakeRowsFn>(
      dlsym(lib, "s600_own_qknorm_make_rows"));
  auto run_copy = reinterpret_cast<RunCopyFn>(dlsym(lib, "s600_run"));
  TORCH_CHECK(bufsize && make_rows && run_copy,
              "s600ops: libs600ops is missing s600_own_qknorm_* / s600_run");
  const size_t bs = bufsize(rows);
  TORCH_CHECK(bs == static_cast<size_t>(rows) * 256,
              "qknorm_own unexpected bufsize(", rows, ")=", bs);
  TORCH_CHECK(static_cast<size_t>(x.nbytes()) >= bs &&
                  static_cast<size_t>(wcs.nbytes()) >= bs &&
                  static_cast<size_t>(out.nbytes()) >= bs,
              "qknorm_own buffers must be padded to ", bs, " bytes");
  const int key = 50000 + rows;
  OwnKernelSlot* slot = nullptr;
  {
    std::lock_guard<std::mutex> gl(g_own_mu);
    auto it = g_own_slots.find(key);
    if (it == g_own_slots.end()) {
      auto s = std::make_unique<OwnKernelSlot>();
      s->image = std::make_unique<uint8_t[]>(kImageLen);
      std::memset(s->desc, 0, sizeof(s->desc));
      const int rc = make_rows(rows, s->desc, s->image.get());
      TORCH_CHECK(rc == 0, "qknorm_own make_rows failed (rc=", rc,
                  ") rows=", rows);
      slot = s.get();
      g_own_slots.emplace(key, std::move(s));
    } else {
      slot = it->second.get();
    }
  }
  StreamSync("qknorm_own");
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  const void* ins[2] = {x.const_data_ptr(), wcs.const_data_ptr()};
  double time_us = 0.0;
  const int rc = run_copy(RuntimeContext(), slot->desc, ins, 2,
                          out.data_ptr(), bs, &time_us);
  TORCH_CHECK(rc == 0, "s600ops: qknorm own kernel failed (rc=", rc,
              ") rows=", rows);
  AsyncCtxSync();
  return true;
}

bool QkNormRopeExt(const at::Tensor& x, const at::Tensor& wcs,
                   at::Tensor& out, int rows) {
  void* lib = LibraryHandle();
  TORCH_CHECK(lib != nullptr, "s600ops: libs600ops.so is not loaded");
  using BufSizeFn = size_t (*)(int);
  using MakeRowsFn = int (*)(int, void*, uint8_t*);
  using RunExtExFn = int (*)(void*, const void*, void* const*, size_t,
                             uint64_t, uint64_t, double*);
  auto bufsize = reinterpret_cast<BufSizeFn>(dlsym(lib, "s600_own_qknorm_bufsize"));
  auto make_rows = reinterpret_cast<MakeRowsFn>(dlsym(lib, "s600_own_qknorm_make_rows"));
  auto run_ext = reinterpret_cast<RunExtExFn>(dlsym(lib, "s600_run_ext_ex"));
  TORCH_CHECK(bufsize && make_rows && run_ext, "s600ops: missing qknorm ext symbols");
  const size_t bs = bufsize(rows);
  TORCH_CHECK(static_cast<size_t>(x.nbytes()) >= bs &&
                  static_cast<size_t>(wcs.nbytes()) >= bs &&
                  static_cast<size_t>(out.nbytes()) >= bs,
              "qknorm_ext buffers not padded");
  const int key = 50000 + rows;
  OwnKernelSlot* slot = nullptr;
  {
    std::lock_guard<std::mutex> gl(g_own_mu);
    auto it = g_own_slots.find(key);
    if (it == g_own_slots.end()) {
      auto s = std::make_unique<OwnKernelSlot>();
      s->image = std::make_unique<uint8_t[]>(kImageLen);
      std::memset(s->desc, 0, sizeof(s->desc));
      const int rc = make_rows(rows, s->desc, s->image.get());
      TORCH_CHECK(rc == 0, "qknorm_ext make failed");
      slot = s.get(); g_own_slots.emplace(key, std::move(s));
    } else { slot = it->second.get(); }
  }
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  void* bufs[3] = {x.data_ptr(), wcs.data_ptr(), out.data_ptr()};
  double time_us = 0.0;
  const int rc = run_ext(RuntimeContext(), slot->desc, bufs, 3, 0x2ull,
                         0x0ull, &time_us);
  TORCH_CHECK(rc == 0, "s600ops: qknorm_ext failed (rc=", rc, ")");
  return true;
}

bool OwnAddRmsnormAvailable() {
  void* lib = LibraryHandle();
  if (!lib) return false;
  return dlsym(lib, "s600_own_add_rmsnorm_rows_bufsize") &&
         dlsym(lib, "s600_own_add_rmsnorm_make_rows") &&
         dlsym(lib, "s600_run");
}

bool OwnAddRmsnormRaw(const at::Tensor& packed_in, const at::Tensor& w,
                      at::Tensor& packed_out, int rows) {
  namespace elem = ::flagos::bpu::s600::elem;
  elem::CheckDevice(packed_in, "add_rmsnorm_raw");
  elem::CheckDevice(w, "add_rmsnorm_raw");
  elem::CheckDevice(packed_out, "add_rmsnorm_raw");
  TORCH_CHECK(packed_in.scalar_type() == at::kHalf &&
                  w.scalar_type() == at::kHalf &&
                  packed_out.scalar_type() == at::kHalf,
              "add_rmsnorm_raw expects f16");
  TORCH_CHECK(packed_in.is_contiguous() && w.is_contiguous() &&
                  packed_out.is_contiguous(),
              "add_rmsnorm_raw expects contiguous");
  TORCH_CHECK(rows == 1 || rows == 2 || rows == 4 || rows == 8 || rows == 16,
              "add_rmsnorm_raw bad rows");
  const int64_t np = static_cast<int64_t>(rows) * 2048;
  TORCH_CHECK(packed_in.numel() == np && packed_out.numel() == np &&
                  w.numel() == 1024,
              "add_rmsnorm_raw shape mismatch");
  void* lib = LibraryHandle();
  TORCH_CHECK(lib != nullptr, "s600ops: libs600ops.so is not loaded");
  using BufSizeFn = size_t (*)(int);
  using MakeRowsFn = int (*)(int, void*, uint8_t*);
  using RunExtExFn = int (*)(void*, const void*, void* const*, size_t,
                             uint64_t, uint64_t, double*);
  using RunCopyFn = int (*)(void*, const void*, const void* const*, size_t,
                            void*, size_t, double*);
  auto bufsize = reinterpret_cast<BufSizeFn>(
      dlsym(lib, "s600_own_add_rmsnorm_rows_bufsize"));
  auto make_rows = reinterpret_cast<MakeRowsFn>(
      dlsym(lib, "s600_own_add_rmsnorm_make_rows"));
  auto run_ext = reinterpret_cast<RunExtExFn>(dlsym(lib, "s600_run_ext_ex"));
  auto run_copy = reinterpret_cast<RunCopyFn>(dlsym(lib, "s600_run"));
  TORCH_CHECK(bufsize && make_rows && run_copy,
              "s600ops: missing add_rmsnorm own symbols");
  const size_t bs = bufsize(rows);
  TORCH_CHECK(bs == static_cast<size_t>(rows) * 4096,
              "add_rmsnorm_raw unexpected bufsize");
  const int key = 60000 + rows;
  OwnKernelSlot* slot = nullptr;
  {
    std::lock_guard<std::mutex> gl(g_own_mu);
    auto it = g_own_slots.find(key);
    if (it == g_own_slots.end()) {
      auto s = std::make_unique<OwnKernelSlot>();
      s->image = std::make_unique<uint8_t[]>(kImageLen);
      std::memset(s->desc, 0, sizeof(s->desc));
      const int rc = make_rows(rows, s->desc, s->image.get());
      TORCH_CHECK(rc == 0, "add_rmsnorm_raw make_rows failed (rc=", rc, ")");
      slot = s.get();
      g_own_slots.emplace(key, std::move(s));
    } else {
      slot = it->second.get();
    }
  }
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  struct WPackEntry { const void* src; int rows; at::Tensor packed; };
  static WPackEntry wcache[96];
  static int wcache_next = 0;
  at::Tensor wpack;
  const void* wkey = w.const_data_ptr();
  for (auto& e : wcache) {
    if (e.src == wkey && e.rows == rows) { wpack = e.packed; break; }
  }
  if (!wpack.defined()) {
    wpack = at::empty({static_cast<int64_t>(bs / 2)}, w.options());
    auto* pw0 = static_cast<uint8_t*>(wpack.data_ptr());
    const auto* pw = static_cast<const uint8_t*>(wkey);
    for (int i = 0; i < 2 * rows; ++i) std::memcpy(pw0 + i * 2048, pw, 2048);
    wcache[wcache_next % 96] = {wkey, rows, wpack};
    wcache_next++;
  }
  double time_us = 0.0;
  int rc = -1;
  if (run_ext) {
    void* bufs[3] = {packed_in.data_ptr(), wpack.data_ptr(),
                     packed_out.data_ptr()};
    rc = run_ext(RuntimeContext(), slot->desc, bufs, 3, 0x2ull, 0x0ull, &time_us);
  } else {
    const void* ins[2] = {packed_in.const_data_ptr(), wpack.const_data_ptr()};
    rc = run_copy(RuntimeContext(), slot->desc, ins, 2, packed_out.data_ptr(),
                  bs, &time_us);
  }
  TORCH_CHECK(rc == 0, "s600ops: add_rmsnorm_raw failed (rc=", rc, ")");
  return true;
}

bool OwnAddRmsnormOut(const at::Tensor& x, const at::Tensor& residual,
                      const at::Tensor& w, at::Tensor& h, at::Tensor& y,
                      int rows) {
  namespace elem = ::flagos::bpu::s600::elem;
  elem::CheckDevice(x, "add_rmsnorm_own");
  elem::CheckDevice(residual, "add_rmsnorm_own");
  elem::CheckDevice(w, "add_rmsnorm_own");
  elem::CheckDevice(h, "add_rmsnorm_own");
  elem::CheckDevice(y, "add_rmsnorm_own");
  TORCH_CHECK(x.scalar_type() == at::kHalf &&
                  residual.scalar_type() == at::kHalf &&
                  w.scalar_type() == at::kHalf &&
                  h.scalar_type() == at::kHalf && y.scalar_type() == at::kHalf,
              "add_rmsnorm_own expects f16 tensors");
  TORCH_CHECK(x.is_contiguous() && residual.is_contiguous() &&
                  w.is_contiguous() && h.is_contiguous() && y.is_contiguous(),
              "add_rmsnorm_own expects contiguous tensors");
  TORCH_CHECK(rows == 1 || rows == 2 || rows == 4 || rows == 8 || rows == 16,
              "add_rmsnorm_own rows must be 1/2/4/8/16, got ", rows);
  const int64_t n = static_cast<int64_t>(rows) * 1024;
  TORCH_CHECK(x.numel() == n && residual.numel() == n &&
                  h.numel() == n && y.numel() == n && w.numel() == 1024,
              "add_rmsnorm_own shape mismatch");
  void* lib = LibraryHandle();
  TORCH_CHECK(lib != nullptr, "s600ops: libs600ops.so is not loaded");
  using BufSizeFn = size_t (*)(int);
  using MakeRowsFn = int (*)(int, void*, uint8_t*);
  using RunCopyFn = int (*)(void*, const void*, const void* const*, size_t,
                            void*, size_t, double*);
  auto bufsize = reinterpret_cast<BufSizeFn>(
      dlsym(lib, "s600_own_add_rmsnorm_rows_bufsize"));
  auto make_rows = reinterpret_cast<MakeRowsFn>(
      dlsym(lib, "s600_own_add_rmsnorm_make_rows"));
  auto run_copy = reinterpret_cast<RunCopyFn>(dlsym(lib, "s600_run"));
  TORCH_CHECK(bufsize && make_rows && run_copy,
              "s600ops: libs600ops is missing s600_own_add_rmsnorm_* / s600_run");
  const size_t bs = bufsize(rows);
  TORCH_CHECK(bs == static_cast<size_t>(rows) * 4096,
              "add_rmsnorm_own unexpected bufsize(", rows, ")=", bs);
  const int key = 60000 + rows;
  OwnKernelSlot* slot = nullptr;
  {
    std::lock_guard<std::mutex> gl(g_own_mu);
    auto it = g_own_slots.find(key);
    if (it == g_own_slots.end()) {
      auto s = std::make_unique<OwnKernelSlot>();
      s->image = std::make_unique<uint8_t[]>(kImageLen);
      std::memset(s->desc, 0, sizeof(s->desc));
      const int rc = make_rows(rows, s->desc, s->image.get());
      TORCH_CHECK(rc == 0, "add_rmsnorm_own make_rows failed (rc=", rc,
                  ") rows=", rows);
      slot = s.get();
      g_own_slots.emplace(key, std::move(s));
    } else {
      slot = it->second.get();
    }
  }
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  static at::Tensor in, wt, out;
  if (!in.defined() || in.device() != x.device() ||
      in.numel() != static_cast<int64_t>(bs / 2)) {
    in = at::empty({static_cast<int64_t>(bs / 2)}, x.options());
    wt = at::empty({static_cast<int64_t>(bs / 2)}, x.options());
    out = at::empty({static_cast<int64_t>(bs / 2)}, x.options());
  }
  const char* async_env = std::getenv("FLAGOS_S600_ASYNC");
  const bool need_sync = async_env != nullptr && std::strcmp(async_env, "0") != 0;
  // Cache the packed weight ([w] repeated 2*rows times) by source pointer;
  // weights are static across steps and layers.
  struct WPackEntry { const void* src; int rows; at::Tensor packed; };
  static WPackEntry wcache[96];
  static int wcache_next = 0;
  at::Tensor wpack;
  const void* wkey = w.const_data_ptr();
  {
    std::lock_guard<std::recursive_mutex> lk(RuntimeMutex());
    for (auto& e : wcache) {
      if (e.src == wkey && e.rows == rows) { wpack = e.packed; break; }
    }
    if (!wpack.defined()) {
      wpack = at::empty({static_cast<int64_t>(bs / 2)}, x.options());
      auto* pw0 = static_cast<uint8_t*>(wpack.data_ptr());
      const auto* pw = static_cast<const uint8_t*>(wkey);
      for (int i = 0; i < 2 * rows; ++i) std::memcpy(pw0 + i * 2048, pw, 2048);
      wcache[wcache_next % 96] = {wkey, rows, wpack};
      wcache_next++;
    }
  }
  if (need_sync) StreamSync("add_rmsnorm_own");
  auto* pin = static_cast<uint8_t*>(in.data_ptr());
  auto* pout = static_cast<uint8_t*>(out.data_ptr());
  const auto* px = static_cast<const uint8_t*>(x.const_data_ptr());
  const auto* pr = static_cast<const uint8_t*>(residual.const_data_ptr());
  for (int r = 0; r < rows; ++r) {
    std::memcpy(pin + r * 4096, px + r * 2048, 2048);
    std::memcpy(pin + r * 4096 + 2048, pr + r * 2048, 2048);
  }
  using RunExtExFn = int (*)(void*, const void*, void* const*, size_t,
                             uint64_t, uint64_t, double*);
  auto run_ext = reinterpret_cast<RunExtExFn>(dlsym(lib, "s600_run_ext_ex"));
  const char* ext_env = std::getenv("FLAGOS_S600_ADDRMS_EXT");
  const bool use_ext = run_ext != nullptr &&
                       (ext_env == nullptr || std::strcmp(ext_env, "0") != 0);
  double time_us = 0.0;
  int rc = -1;
  if (use_ext) {
    void* bufs[3] = {in.data_ptr(), wpack.data_ptr(), out.data_ptr()};
    rc = run_ext(RuntimeContext(), slot->desc, bufs, 3, 0x3ull, 0x4ull, &time_us);
  } else {
    const void* ins[2] = {in.data_ptr(), wpack.data_ptr()};
    rc = run_copy(RuntimeContext(), slot->desc, ins, 2, out.data_ptr(), bs,
                  &time_us);
  }
  TORCH_CHECK(rc == 0, "s600ops: add_rmsnorm own kernel failed (rc=", rc, ")");
  if (need_sync) AsyncCtxSync();
  auto* ph = static_cast<uint8_t*>(h.data_ptr());
  auto* py = static_cast<uint8_t*>(y.data_ptr());
  for (int r = 0; r < rows; ++r) {
    std::memcpy(ph + r * 2048, pout + r * 4096, 2048);
    std::memcpy(py + r * 2048, pout + r * 4096 + 2048, 2048);
  }
  return true;
}

namespace {
struct OwnAsyncState {
  void* stream = nullptr;
  int key = 0;
  int pending = 0;
};
OwnAsyncState g_own_async;

void* EnsureOwnAsyncStream(void* lib) {
  if (g_own_async.stream == nullptr) {
    using CreateFn = void* (*)(void*);
    auto create = reinterpret_cast<CreateFn>(dlsym(lib, "s600_stream_create"));
    TORCH_CHECK(create != nullptr,
                "s600ops: libs600ops is missing s600_stream_create");
    g_own_async.stream = create(RuntimeContext());
    TORCH_CHECK(g_own_async.stream != nullptr,
                "s600ops: s600_stream_create failed");
  }
  return g_own_async.stream;
}

OwnKernelSlot* GetOwnAsyncSlot(int key, int kind, int rows, void* lib) {
  std::lock_guard<std::mutex> gl(g_own_mu);
  auto it = g_own_slots.find(key);
  if (it != g_own_slots.end()) return it->second.get();
  auto s = std::make_unique<OwnKernelSlot>();
  s->image = std::make_unique<uint8_t[]>(kImageLen);
  std::memset(s->desc, 0, sizeof(s->desc));
  int rc = -1;
  if (kind == 1) {
    using MakeRowsFn = int (*)(int, void*, uint8_t*);
    auto make_rows = reinterpret_cast<MakeRowsFn>(
        dlsym(lib, "s600_own_qknorm_make_rows"));
    TORCH_CHECK(make_rows != nullptr, "s600ops: missing qknorm make_rows");
    rc = make_rows(rows, s->desc, s->image.get());
  } else {
    using MakeRowsFn = int (*)(int, int, void*, uint8_t*);
    auto make_rows = reinterpret_cast<MakeRowsFn>(
        dlsym(lib, "s600_own_rmsnorm_make_rows"));
    TORCH_CHECK(make_rows != nullptr, "s600ops: missing rmsnorm make_rows");
    rc = make_rows(1024, rows, s->desc, s->image.get());
  }
  TORCH_CHECK(rc == 0, "s600ops: async own kernel make failed kind=", kind,
              " rows=", rows, " rc=", rc);
  OwnKernelSlot* slot = s.get();
  g_own_slots.emplace(key, std::move(s));
  return slot;
}
}  // namespace

void OwnAsyncBegin(int kind, int rows) {
  void* lib = LibraryHandle();
  TORCH_CHECK(lib != nullptr, "s600ops: libs600ops.so is not loaded");
  TORCH_CHECK((kind == 0 && rows == 2) || (kind == 1 && (rows == 8 || rows == 16)),
              "s600ops: unsupported own async kind/rows ", kind, "/", rows);
  const int key = (kind == 1 ? 50000 : 50000) + (kind == 1 ? rows : 2);
  if (g_own_async.pending > 0) OwnAsyncSync();
  EnsureOwnAsyncStream(lib);
  GetOwnAsyncSlot(key, kind, rows, lib);
  g_own_async.key = key;
  g_own_async.pending = 0;
}

static void OwnAsyncSubmitRaw(void* x, void* w, void* out, size_t nbytes) {
  void* lib = LibraryHandle();
  TORCH_CHECK(lib != nullptr, "s600ops: libs600ops.so is not loaded");
  TORCH_CHECK(g_own_async.stream != nullptr && g_own_async.key != 0,
              "s600ops: own async submit without begin");
  using RunExtAsyncFn = int (*)(void*, const void*, void* const*, size_t,
                                uint64_t, uint64_t);
  auto run_async = reinterpret_cast<RunExtAsyncFn>(
      dlsym(lib, "s600_run_ext_async"));
  TORCH_CHECK(run_async != nullptr,
              "s600ops: libs600ops is missing s600_run_ext_async");
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  OwnKernelSlot* slot = nullptr;
  {
    std::lock_guard<std::mutex> gl(g_own_mu);
    slot = g_own_slots.at(g_own_async.key).get();
  }
  if (g_own_async.pending >= 56) OwnAsyncSync();
  void* bufs[3] = {x, w, out};
  const int rc = run_async(g_own_async.stream, slot->desc, bufs, 3, 0ull,
                           (1ull << 2));
  TORCH_CHECK(rc == 0, "s600ops: own async submit failed rc=", rc);
  g_own_async.pending += 1;
}

void QkNormPrefillBatch(const at::Tensor& qin, const at::Tensor& qtab,
                        at::Tensor& qout, const at::Tensor& kin,
                        const at::Tensor& kpairtab, at::Tensor& kout,
                        int past, int t, int n_heads, int n_kv) {
  TORCH_CHECK(qin.scalar_type() == at::kHalf && qtab.scalar_type() == at::kHalf &&
                  qout.scalar_type() == at::kHalf && kin.scalar_type() == at::kHalf &&
                  kpairtab.scalar_type() == at::kHalf &&
                  kout.scalar_type() == at::kHalf,
              "qknorm prefill batch expects f16 tensors");
  TORCH_CHECK(qin.is_contiguous() && qtab.is_contiguous() &&
                  qout.is_contiguous() && kin.is_contiguous() &&
                  kpairtab.is_contiguous() && kout.is_contiguous(),
              "qknorm prefill batch expects contiguous tensors");
  TORCH_CHECK(n_heads == 16 && n_kv == 8 && (t % 2) == 0,
              "qknorm prefill batch expects Qwen3 16 heads / 8 kv and even T");
  TORCH_CHECK(past >= 0 && t >= 2 && qtab.dim() == 2 && kpairtab.dim() == 2 &&
                  qtab.size(1) == n_heads * 128 &&
                  kpairtab.size(1) == 2 * n_kv * 128,
              "qknorm prefill batch table shape mismatch");
  TORCH_CHECK(qin.numel() >= static_cast<int64_t>(t) * n_heads * 128 &&
                  qout.numel() >= static_cast<int64_t>(t) * n_heads * 128 &&
                  kin.numel() >= static_cast<int64_t>(t) * n_kv * 128 &&
                  kout.numel() >= static_cast<int64_t>(t) * n_kv * 128,
              "qknorm prefill batch activation shape mismatch");
  TORCH_CHECK(past + t <= qtab.size(0) && (past % 2) == 0 &&
                  (past / 2 + t / 2) <= kpairtab.size(0),
              "qknorm prefill batch position out of table range");
  OwnAsyncBegin(1, 16);
  auto* qx = static_cast<uint8_t*>(qin.data_ptr());
  auto* qw = static_cast<uint8_t*>(qtab.data_ptr());
  auto* qy = static_cast<uint8_t*>(qout.data_ptr());
  auto* kx = static_cast<uint8_t*>(kin.data_ptr());
  auto* kw = static_cast<uint8_t*>(kpairtab.data_ptr());
  auto* ky = static_cast<uint8_t*>(kout.data_ptr());
  const size_t qrow = static_cast<size_t>(n_heads) * 128 * 2;
  const size_t kpair = static_cast<size_t>(2 * n_kv) * 128 * 2;
  for (int i = 0; i < t; ++i) {
    OwnAsyncSubmitRaw(qx + static_cast<size_t>(i) * qrow,
                      qw + static_cast<size_t>(past + i) * qrow,
                      qy + static_cast<size_t>(i) * qrow, qrow);
  }
  for (int pp = 0; pp < t / 2; ++pp) {
    OwnAsyncSubmitRaw(kx + static_cast<size_t>(pp) * kpair,
                      kw + static_cast<size_t>(past / 2 + pp) * kpair,
                      ky + static_cast<size_t>(pp) * kpair, kpair);
  }
  OwnAsyncSync();
}

void OwnAsyncSubmit(const at::Tensor& x, const at::Tensor& w,
                    at::Tensor& out, int nbytes) {
  void* lib = LibraryHandle();
  TORCH_CHECK(lib != nullptr, "s600ops: libs600ops.so is not loaded");
  TORCH_CHECK(g_own_async.stream != nullptr && g_own_async.key != 0,
              "s600ops: own async submit without begin");
  TORCH_CHECK(x.scalar_type() == at::kHalf && w.scalar_type() == at::kHalf &&
                  out.scalar_type() == at::kHalf,
              "own async expects f16 tensors");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && out.is_contiguous(),
              "own async expects contiguous tensors");
  TORCH_CHECK(static_cast<int64_t>(x.nbytes()) >= nbytes &&
                  static_cast<int64_t>(w.nbytes()) >= nbytes &&
                  static_cast<int64_t>(out.nbytes()) >= nbytes,
              "own async buffer smaller than ", nbytes);
  using RunExtAsyncFn = int (*)(void*, const void*, void* const*, size_t,
                                uint64_t, uint64_t);
  auto run_async = reinterpret_cast<RunExtAsyncFn>(
      dlsym(lib, "s600_run_ext_async"));
  TORCH_CHECK(run_async != nullptr,
              "s600ops: libs600ops is missing s600_run_ext_async");
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  OwnKernelSlot* slot = nullptr;
  {
    std::lock_guard<std::mutex> gl(g_own_mu);
    slot = g_own_slots.at(g_own_async.key).get();
  }
  if (g_own_async.pending >= 56) OwnAsyncSync();
  void* bufs[3] = {x.data_ptr(), w.data_ptr(), out.data_ptr()};
  const int rc = run_async(g_own_async.stream, slot->desc, bufs, 3, 0ull,
                           (1ull << 2));
  TORCH_CHECK(rc == 0, "s600ops: own async submit failed rc=", rc);
  g_own_async.pending += 1;
}

void OwnAsyncSync() {
  if (g_own_async.stream == nullptr || g_own_async.pending == 0) return;
  void* lib = LibraryHandle();
  TORCH_CHECK(lib != nullptr, "s600ops: libs600ops.so is not loaded");
  using SyncFn = int (*)(void*);
  auto sync = reinterpret_cast<SyncFn>(dlsym(lib, "s600_stream_sync"));
  TORCH_CHECK(sync != nullptr, "s600ops: libs600ops is missing s600_stream_sync");
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  const int rc = sync(g_own_async.stream);
  TORCH_CHECK(rc == 0, "s600ops: own async stream_sync failed rc=", rc);
  g_own_async.pending = 0;
}

bool AsyncRuntimeAvailable() { return Runtime::Get().AsyncAvailable(); }
void* AsyncStreamCreate() { return Runtime::Get().CreateAsyncStream(); }
bool AsyncStreamDestroy(void* stream) {
  return Runtime::Get().DestroyAsyncStream(stream);
}
bool AsyncStreamSync(void* stream, bool is_default) {
  return Runtime::Get().SyncAsyncStream(stream, is_default);
}
void* AsyncEventCreate() { return Runtime::Get().CreateAsyncEvent(); }
void AsyncEventDestroy(void* event) {
  Runtime::Get().DestroyAsyncEvent(event);
}
bool AsyncEventRecord(void* event, void* stream) {
  return Runtime::Get().RecordAsyncEvent(event, stream);
}
int AsyncEventQuery(void* event) {
  return Runtime::Get().QueryAsyncEvent(event);
}
bool AsyncEventSync(void* event) { return Runtime::Get().SyncAsyncEvent(event); }
int AsyncStreamQuery(void* stream) {
  return Runtime::Get().QueryAsyncStream(stream);
}
bool AsyncCtxSync() { return Runtime::Get().SyncAsyncCtx(); }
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
void RuntimeReset() { Runtime::Get().Reset(); }

// ---------------------------------------------------------------------------
// Generic supertask loader / runner (see s600_super.h).
// ---------------------------------------------------------------------------

struct SuperKernel {
  std::string name;
  std::string dir;
  std::vector<uint8_t> image;
  std::vector<uint8_t> blob;
  std::vector<BufDesc> bufs;
  std::vector<std::string> names;
  std::vector<PatchDesc> patches;
  std::vector<RelocDesc> relocs;
  KernelDesc kern{};
  uint64_t all_mask = 0;
  int slots = 0;
};

namespace {

bool SuperReadFile(const std::string& path, std::vector<uint8_t>* out) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) return false;
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (n < 0) {
    std::fclose(f);
    return false;
  }
  out->resize(static_cast<size_t>(n));
  const bool ok = n == 0 || std::fread(out->data(), 1, static_cast<size_t>(n),
                                       f) == static_cast<size_t>(n);
  std::fclose(f);
  return ok;
}

std::string SuperPathJoin(const std::string& dir, const char* name) {
  if (dir.empty()) return std::string(name);
  if (dir.back() == '/') return dir + name;
  return dir + "/" + name;
}

bool SuperParseMeta(const std::string& path, SuperKernel* k, std::string* err) {
  FILE* f = std::fopen(path.c_str(), "r");
  if (f == nullptr) {
    *err = "cannot open " + path;
    return false;
  }
  size_t image_len = 0, blob_len = 0, nbufs_hdr = 0, npatches_hdr = 0,
         nrelocs_hdr = 0;
  char line[512];
  while (std::fgets(line, sizeof(line), f)) {
    char key[64];
    if (std::sscanf(line, "%63s", key) != 1) continue;
    if (std::strcmp(key, "name") == 0) {
      char nm[256];
      if (std::sscanf(line, "%*s %255s", nm) == 1) k->name = nm;
    } else if (std::strcmp(key, "image_len") == 0) {
      std::sscanf(line, "%*s %zu", &image_len);
    } else if (std::strcmp(key, "blob_len") == 0) {
      std::sscanf(line, "%*s %zu", &blob_len);
    } else if (std::strcmp(key, "nbufs") == 0) {
      std::sscanf(line, "%*s %zu", &nbufs_hdr);
    } else if (std::strcmp(key, "npatches") == 0) {
      std::sscanf(line, "%*s %zu", &npatches_hdr);
    } else if (std::strcmp(key, "nrelocs") == 0) {
      std::sscanf(line, "%*s %zu", &nrelocs_hdr);
    } else if (std::strcmp(key, "buf") == 0) {
      unsigned idx = 0, usage = 0;
      unsigned long long sz = 0;
      if (std::sscanf(line, "%*s %u %llu %u", &idx, &sz, &usage) == 3) {
        BufDesc b{};
        b.idx = idx;
        b.size = static_cast<uint64_t>(sz);
        b.usage = static_cast<int>(usage);
        k->bufs.push_back(b);
      }
    } else if (std::strcmp(key, "patch") == 0) {
      unsigned kind = 0, off = 0;
      int bi = 0;
      long long delta = 0;
      if (std::sscanf(line, "%*s %u %u %d %lld", &kind, &off, &bi, &delta) ==
          4) {
        PatchDesc p{};
        p.kind = static_cast<uint8_t>(kind);
        p.off = off;
        p.buf = bi;
        p.delta = static_cast<uint64_t>(delta);
        k->patches.push_back(p);
      }
    } else if (std::strcmp(key, "reloc") == 0) {
      unsigned off = 0, kind = 0;
      if (std::sscanf(line, "%*s %u %u", &off, &kind) == 2) {
        RelocDesc r{};
        r.off = off;
        r.kind = kind;
        k->relocs.push_back(r);
      }
    }
  }
  std::fclose(f);
  if (image_len != k->image.size() || blob_len != k->blob.size()) {
    *err = "image/blob length mismatch with meta (" +
           std::to_string(image_len) + "/" + std::to_string(blob_len) + " vs " +
           std::to_string(k->image.size()) + "/" +
           std::to_string(k->blob.size()) + ")";
    return false;
  }
  if (nbufs_hdr != 0 && nbufs_hdr != k->bufs.size()) {
    *err = "nbufs mismatch";
    return false;
  }
  if (npatches_hdr != 0 && npatches_hdr != k->patches.size()) {
    *err = "npatches mismatch";
    return false;
  }
  if (nrelocs_hdr != 0 && nrelocs_hdr != k->relocs.size()) {
    *err = "nrelocs mismatch";
    return false;
  }
  int slots = 0;
  for (const auto& b : k->bufs) {
    if (b.idx + 1 > static_cast<uint32_t>(slots)) slots = b.idx + 1;
    if (b.idx >= 64) {
      *err = "buffer idx >= 64 not supported";
      return false;
    }
  }
  if (slots > 64) {
    *err = "too many buffer slots";
    return false;
  }
  k->slots = slots;
  return true;
}

// Parser for both bufnames.json schemas:
//   flat:   {"0":"x_h","1":"x_attn",...}                    (super3)
//   nested: {"kernel":"...","buffers":{"0":{"name":"attn",...}}} (task2)
void SuperParseBufNames(const std::string& path, SuperKernel* k) {
  std::vector<uint8_t> raw;
  if (!SuperReadFile(path, &raw) || raw.empty()) return;
  std::string s(raw.begin(), raw.end());
  size_t pos = 0;
  while (true) {
    const size_t q1 = s.find('"', pos);
    if (q1 == std::string::npos) break;
    const size_t q2 = s.find('"', q1 + 1);
    if (q2 == std::string::npos) break;
    const std::string num = s.substr(q1 + 1, q2 - q1 - 1);
    size_t p = q2 + 1;
    bool digits = !num.empty();
    for (char c : num) {
      if (c < '0' || c > '9') digits = false;
    }
    if (!digits) {
      pos = p;
      continue;
    }
    const size_t colon = s.find(':', p);
    if (colon == std::string::npos) break;
    p = colon + 1;
    while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' ||
                            s[p] == '\t')) {
      ++p;
    }
    if (p >= s.size()) break;
    std::string nm;
    if (s[p] == '"') {
      const size_t e = s.find('"', p + 1);
      if (e == std::string::npos) break;
      nm = s.substr(p + 1, e - p - 1);
      pos = e + 1;
    } else if (s[p] == '{') {
      const size_t e = s.find('}', p);
      if (e == std::string::npos) break;
      const size_t nk = s.find("\"name\"", p);
      if (nk != std::string::npos && nk < e) {
        const size_t c2 = s.find(':', nk + 6);
        if (c2 != std::string::npos && c2 < e) {
          const size_t vq = s.find('"', c2 + 1);
          if (vq != std::string::npos && vq < e) {
            const size_t vq2 = s.find('"', vq + 1);
            if (vq2 != std::string::npos && vq2 <= e) {
              nm = s.substr(vq + 1, vq2 - vq - 1);
            }
          }
        }
      }
      pos = e + 1;
    } else {
      // Unknown value form; skip to the next comma/brace.
      const size_t e = s.find_first_of(",}", p);
      pos = e == std::string::npos ? s.size() : e + 1;
      continue;
    }
    if (nm.empty()) continue;
    const int idx = std::atoi(num.c_str());
    for (size_t i = 0; i < k->bufs.size(); ++i) {
      if (static_cast<int>(k->bufs[i].idx) == idx) {
        if (k->names.size() <= i) k->names.resize(i + 1);
        k->names[i] = nm;
      }
    }
  }
}

using SuperRunExtExFn = int (*)(void*, const void*, void* const*, size_t,
                                uint64_t, uint64_t, double*);

SuperRunExtExFn SuperRunExtEx() {
  static SuperRunExtExFn fn = []() -> SuperRunExtExFn {
    void* lib = LibraryHandle();
    if (lib == nullptr) return nullptr;
    return reinterpret_cast<SuperRunExtExFn>(
        dlsym(lib, "s600_run_ext_ex"));
  }();
  return fn;
}

}  // namespace

SuperKernel* SuperLoad(const std::string& dir, std::string* err) {
  std::string local_err;
  std::string* e = err != nullptr ? err : &local_err;
  auto* k = new SuperKernel();
  k->dir = dir;
  if (!SuperReadFile(SuperPathJoin(dir, "image.bin"), &k->image)) {
    *e = "cannot read image.bin in " + dir;
    delete k;
    return nullptr;
  }
  if (!SuperReadFile(SuperPathJoin(dir, "blob.bin"), &k->blob)) {
    *e = "cannot read blob.bin in " + dir;
    delete k;
    return nullptr;
  }
  if (!SuperParseMeta(SuperPathJoin(dir, "meta.txt"), k, e)) {
    delete k;
    return nullptr;
  }
  SuperParseBufNames(SuperPathJoin(dir, "bufnames.json"), k);
  k->names.resize(k->bufs.size());
  k->kern.name = k->name.c_str();
  k->kern.blob = k->blob.data();
  k->kern.blob_len = k->blob.size();
  k->kern.image = k->image.data();
  k->kern.image_len = k->image.size();
  k->kern.bufs = k->bufs.data();
  k->kern.nbufs = k->bufs.size();
  k->kern.patches = k->patches.empty() ? nullptr : k->patches.data();
  k->kern.npatches = k->patches.size();
  k->kern.reloc = k->relocs.empty() ? nullptr : k->relocs.data();
  k->kern.nreloc = k->relocs.size();
  uint64_t mask = 0;
  for (const auto& b : k->bufs) mask |= (1ull << b.idx);
  k->all_mask = mask;
  return k;
}

void SuperFree(SuperKernel* k) {
  if (k == nullptr) return;
  // The kernel's `name` points into k->name; nothing else aliases.
  delete k;
}

const char* SuperName(const SuperKernel* k) {
  return k != nullptr ? k->name.c_str() : "";
}
int SuperNumBufs(const SuperKernel* k) {
  return k != nullptr ? static_cast<int>(k->bufs.size()) : 0;
}
int SuperSlotCount(const SuperKernel* k) { return k != nullptr ? k->slots : 0; }
int SuperBufIndex(const SuperKernel* k, int i) {
  if (k == nullptr || i < 0 || i >= static_cast<int>(k->bufs.size())) return -1;
  return static_cast<int>(k->bufs[i].idx);
}
uint64_t SuperBufSize(const SuperKernel* k, int i) {
  if (k == nullptr || i < 0 || i >= static_cast<int>(k->bufs.size())) return 0;
  return k->bufs[i].size;
}
int SuperBufUsage(const SuperKernel* k, int i) {
  if (k == nullptr || i < 0 || i >= static_cast<int>(k->bufs.size())) return 0;
  return k->bufs[i].usage;
}
const char* SuperBufName(const SuperKernel* k, int i) {
  if (k == nullptr || i < 0 || i >= static_cast<int>(k->names.size())) return "";
  return k->names[i].c_str();
}
int SuperFindBuf(const SuperKernel* k, const char* name) {
  if (k == nullptr || name == nullptr) return -1;
  for (size_t i = 0; i < k->names.size(); ++i) {
    if (k->names[i] == name) return static_cast<int>(i);
  }
  return -1;
}
int SuperNumPatches(const SuperKernel* k) {
  return k != nullptr ? static_cast<int>(k->patches.size()) : 0;
}
int SuperNumRelocs(const SuperKernel* k) {
  return k != nullptr ? static_cast<int>(k->relocs.size()) : 0;
}

int SuperRun(SuperKernel* k, void* const* devs, double* time_us) {
  if (k == nullptr || devs == nullptr) return -1;
  SuperRunExtExFn fn = SuperRunExtEx();
  if (fn == nullptr) return -1;
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  return fn(RuntimeContext(), &k->kern, devs,
            static_cast<size_t>(k->slots), k->all_mask, k->all_mask, time_us);
}

int SuperRunMasks(SuperKernel* k, void* const* devs, uint64_t clean_mask,
                  uint64_t invalidate_mask, double* time_us) {
  if (k == nullptr || devs == nullptr) return -1;
  SuperRunExtExFn fn = SuperRunExtEx();
  if (fn == nullptr) return -1;
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  return fn(RuntimeContext(), &k->kern, devs,
            static_cast<size_t>(k->slots), clean_mask, invalidate_mask,
            time_us);
}

namespace {
using SuperStreamCreateFn = void* (*)(void*);
using SuperStreamSyncFn = int (*)(void*);
using SuperStreamDestroyFn = void (*)(void*);
using SuperRunExtAsyncFn = int (*)(void*, const KernelDesc*, void* const*,
                                   size_t, uint64_t, uint64_t);
struct SuperAsyncApi {
  SuperStreamCreateFn create = nullptr;
  SuperStreamSyncFn sync = nullptr;
  SuperStreamDestroyFn destroy = nullptr;
  SuperRunExtAsyncFn run_async = nullptr;
  bool ok = false;
};
using SuperEventCreateFn = void* (*)(void*);
using SuperEventDestroyFn = void (*)(void*);
using SuperEventRecordFn = int (*)(void*, void*);
using SuperEventSyncFn = int (*)(void*, int);
struct SuperEventApi {
  SuperEventCreateFn create = nullptr;
  SuperEventDestroyFn destroy = nullptr;
  SuperEventRecordFn record = nullptr;
  SuperEventSyncFn sync = nullptr;
  bool ok = false;
};
const SuperEventApi& SuperEventApiGet() {
  static const SuperEventApi api = [] {
    SuperEventApi a;
    void* lib = LibraryHandle();
    if (lib != nullptr) {
      a.create = reinterpret_cast<SuperEventCreateFn>(
          dlsym(lib, "s600_event_create"));
      a.destroy = reinterpret_cast<SuperEventDestroyFn>(
          dlsym(lib, "s600_event_destroy"));
      a.record = reinterpret_cast<SuperEventRecordFn>(
          dlsym(lib, "s600_event_record"));
      a.sync = reinterpret_cast<SuperEventSyncFn>(
          dlsym(lib, "s600_event_sync"));
      a.ok = a.create != nullptr && a.destroy != nullptr &&
             a.record != nullptr && a.sync != nullptr;
    }
    return a;
  }();
  return api;
}
const SuperAsyncApi& SuperAsyncApiGet() {
  static const SuperAsyncApi api = [] {
    SuperAsyncApi a;
    void* lib = LibraryHandle();
    if (lib != nullptr) {
      a.create = reinterpret_cast<SuperStreamCreateFn>(
          dlsym(lib, "s600_stream_create"));
      a.sync = reinterpret_cast<SuperStreamSyncFn>(
          dlsym(lib, "s600_stream_sync"));
      a.destroy = reinterpret_cast<SuperStreamDestroyFn>(
          dlsym(lib, "s600_stream_destroy"));
      a.run_async = reinterpret_cast<SuperRunExtAsyncFn>(
          dlsym(lib, "s600_run_ext_async"));
      a.ok = a.create != nullptr && a.sync != nullptr &&
             a.destroy != nullptr && a.run_async != nullptr;
    }
    return a;
  }();
  return api;
}
}  // namespace

void* SuperStreamCreate() {
  const SuperAsyncApi& a = SuperAsyncApiGet();
  if (!a.ok) return nullptr;
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  return a.create(RuntimeContext());
}
void SuperStreamDestroy(void* stream) {
  const SuperAsyncApi& a = SuperAsyncApiGet();
  if (!a.ok || stream == nullptr) return;
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  a.destroy(stream);
}
int SuperStreamSync(void* stream) {
  const SuperAsyncApi& a = SuperAsyncApiGet();
  if (!a.ok || stream == nullptr) return -1;
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  return a.sync(stream);
}
int SuperRunAsync(SuperKernel* k, void* const* devs, uint64_t clean_mask,
                  uint64_t invalidate_mask, void* stream) {
  if (k == nullptr || devs == nullptr || stream == nullptr) return -1;
  const SuperAsyncApi& a = SuperAsyncApiGet();
  if (!a.ok) return -1;
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  return a.run_async(stream, &k->kern, devs, static_cast<size_t>(k->slots),
                     clean_mask, invalidate_mask);
}

void* SuperEventCreate() {
  const SuperEventApi& e = SuperEventApiGet();
  if (!e.ok) return nullptr;
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  return e.create(RuntimeContext());
}
void SuperEventDestroy(void* ev) {
  const SuperEventApi& e = SuperEventApiGet();
  if (!e.ok || ev == nullptr) return;
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  e.destroy(ev);
}
int SuperEventRecord(void* ev, void* stream) {
  const SuperEventApi& e = SuperEventApiGet();
  if (!e.ok || ev == nullptr || stream == nullptr) return -1;
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  return e.record(ev, stream);
}
int SuperEventSync(void* ev) {
  const SuperEventApi& e = SuperEventApiGet();
  if (!e.ok || ev == nullptr) return -1;
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  return e.sync(ev, -1);
}

std::string SuperDescribe(const SuperKernel* k) {
  if (k == nullptr) return "";
  std::string s;
  char line[512];
  std::snprintf(line, sizeof(line),
                "%s|%zu|%zu|%zu|%zu|%zu|%d\n", k->name.c_str(),
                k->image.size(), k->blob.size(), k->bufs.size(),
                k->patches.size(), k->relocs.size(), k->slots);
  s += line;
  for (size_t i = 0; i < k->bufs.size(); ++i) {
    std::snprintf(line, sizeof(line),
                  "buf %zu idx=%u size=%llu usage=%d name=%s\n", i,
                  k->bufs[i].idx,
                  static_cast<unsigned long long>(k->bufs[i].size),
                  k->bufs[i].usage,
                  i < k->names.size() ? k->names[i].c_str() : "");
    s += line;
  }
  return s;
}

std::string SuperLayerDir(const std::string& root, int layer) {
  std::vector<uint8_t> probe;
  if (layer < 0) return root;
  const char* patterns[] = {"layer_%d", "layer%d", "layer_%02d", "L%d", "%d"};
  for (const char* pat : patterns) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), pat, layer);
    const std::string cand = SuperPathJoin(root, buf);
    if (SuperReadFile(SuperPathJoin(cand, "meta.txt"), &probe) ||
        SuperReadFile(SuperPathJoin(cand, "image.bin"), &probe) ||
        SuperReadFile(SuperPathJoin(cand, "Wo.bin"), &probe)) {
      return cand;
    }
  }
  if (SuperReadFile(SuperPathJoin(root, "meta.txt"), &probe)) return root;
  return SuperPathJoin(root, ("layer_" + std::to_string(layer)).c_str());
}

int SuperSelfTest(const std::string& dir, int iters, double* out_ms,
                  std::string* out_info) {
  if (iters < 1) iters = 1;
  std::string err;
  SuperKernel* k = SuperLoad(dir, &err);
  if (k == nullptr) {
    if (out_info != nullptr) *out_info = "load failed: " + err;
    return -1;
  }
  const int slots = k->slots;
  std::vector<at::Tensor> bufs(slots);
  std::vector<void*> devs(static_cast<size_t>(slots), nullptr);
  std::vector<std::vector<uint8_t>> inputs(k->bufs.size());
  std::vector<bool> has_input(k->bufs.size(), false);
  const auto opts =
      at::TensorOptions().dtype(at::kByte).device(at::kPrivateUse1);
  for (size_t i = 0; i < k->bufs.size(); ++i) {
    const int idx = static_cast<int>(k->bufs[i].idx);
    bufs[idx] = at::empty({static_cast<int64_t>(k->bufs[i].size)}, opts);
    devs[idx] = bufs[idx].data_ptr();
    std::memset(devs[idx], 0, static_cast<size_t>(k->bufs[i].size));
    const std::string p =
        SuperPathJoin(dir, ("in_" + std::to_string(idx) + ".bin").c_str());
    if (SuperReadFile(p, &inputs[i])) {
      has_input[i] = true;
      const size_t n = std::min<size_t>(inputs[i].size(),
                                        static_cast<size_t>(k->bufs[i].size));
      std::memcpy(devs[idx], inputs[i].data(), n);
    }
  }
  auto refill = [&]() {
    for (size_t i = 0; i < k->bufs.size(); ++i) {
      if (!has_input[i]) continue;
      const int idx = static_cast<int>(k->bufs[i].idx);
      const size_t n = std::min<size_t>(inputs[i].size(),
                                        static_cast<size_t>(k->bufs[i].size));
      std::memcpy(devs[idx], inputs[i].data(), n);
    }
  };
  // Output oracle: outs.txt + out_<idx>.bin.
  std::vector<int> outs;
  {
    FILE* f = std::fopen(SuperPathJoin(dir, "outs.txt").c_str(), "r");
    if (f != nullptr) {
      char line[128];
      while (std::fgets(line, sizeof(line), f)) {
        char tag[16];
        unsigned b = 0;
        if (std::sscanf(line, "%15s %u", tag, &b) == 2 &&
            std::strcmp(tag, "out") == 0) {
          outs.push_back(static_cast<int>(b));
        }
      }
      std::fclose(f);
    }
  }
  std::vector<std::vector<uint8_t>> oracles(outs.size());
  std::vector<bool> has_oracle(outs.size(), false);
  for (size_t oi = 0; oi < outs.size(); ++oi) {
    const std::string p =
        SuperPathJoin(dir, ("out_" + std::to_string(outs[oi]) + ".bin").c_str());
    has_oracle[oi] = SuperReadFile(p, &oracles[oi]);
  }
  double total_us = 0.0;
  int rc = 0;
  for (int it = 0; it < iters; ++it) {
    double t_us = 0.0;
    rc = SuperRun(k, devs.data(), &t_us);
    total_us += t_us;
    if (rc != 0) break;
    if (it + 1 < iters) refill();
  }
  std::string info;
  {
    char line[512];
    std::snprintf(line, sizeof(line),
                  "name=%s slots=%d nbufs=%zu npatches=%zu nrelocs=%zu "
                  "rc=%d iters=%d avg_ms=%.3f\n",
                  k->name.c_str(), slots, k->bufs.size(), k->patches.size(),
                  k->relocs.size(), rc, iters, total_us / (1000.0 * iters));
    info += line;
  }
  int bad = rc != 0 ? 1 : 0;
  double max_relL2 = 0.0;
  double max_abs = 0.0;
  for (size_t oi = 0; oi < outs.size(); ++oi) {
    const int idx = outs[oi];
    size_t sz = 0;
    for (const auto& b : k->bufs) {
      if (static_cast<int>(b.idx) == idx) sz = static_cast<size_t>(b.size);
    }
    if (!has_oracle[oi] || oi >= oracles.size()) {
      char line[256];
      std::snprintf(line, sizeof(line), "out %d size=%zu oracle=missing\n", idx,
                    sz);
      info += line;
      continue;
    }
    const auto& ref = oracles[oi];
    if (ref.size() < sz) {
      char line[256];
      std::snprintf(line, sizeof(line),
                    "out %d size=%zu oracle_size=%zu oracle=short\n", idx, sz,
                    ref.size());
      info += line;
      continue;
    }
    const uint8_t* got = static_cast<const uint8_t*>(devs[idx]);
    size_t neq = 0;
    double vmax = 0.0;
    double relL2 = 0.0;
    if (sz > 0 && sz % 4 == 0 && sz >= 256) {
      const float* gf = reinterpret_cast<const float*>(got);
      const float* rf = reinterpret_cast<const float*>(ref.data());
      double num = 0.0, den = 0.0;
      const size_t nf = sz / 4;
      for (size_t i = 0; i < nf; ++i) {
        const double d = static_cast<double>(gf[i]) - rf[i];
        if (d > vmax) vmax = d;
        if (-d > vmax) vmax = -d;
        num += d * d;
        den += static_cast<double>(rf[i]) * rf[i];
      }
      relL2 = std::sqrt(num / (den + 1e-30));
    }
    for (size_t i = 0; i < sz; ++i) {
      if (got[i] != ref[i]) ++neq;
    }
    if (relL2 > max_relL2) max_relL2 = relL2;
    if (vmax > max_abs) max_abs = vmax;
    const bool ok = neq == 0 || relL2 < 1e-5;
    if (!ok) bad = 1;
    char line[320];
    std::snprintf(line, sizeof(line),
                  "out %d size=%zu neq=%zu maxabs=%.3e relL2=%.3e %s\n", idx,
                  sz, neq, vmax, relL2, ok ? "OK" : "MISMATCH");
    info += line;
  }
  {
    char line[256];
    std::snprintf(line, sizeof(line),
                  "RESULT %s maxabs=%.3e max_relL2=%.3e\n",
                  bad == 0 ? "PASS" : "FAIL", max_abs, max_relL2);
    info += line;
  }
  if (out_ms != nullptr) *out_ms = total_us / (1000.0 * iters);
  if (out_info != nullptr) *out_info = info;
  for (int i = 0; i < slots; ++i) bufs[i].reset();
  SuperFree(k);
  return bad;
}

}  // namespace s600
}  // namespace bpu
}  // namespace flagos

extern "C" {
void* s600_super_load_c(const char* dir, char* err, int errlen) {
  std::string e;
  flagos::bpu::s600::SuperKernel* k =
      flagos::bpu::s600::SuperLoad(dir ? dir : "", &e);
  if (!k && err && errlen > 0) {
    std::snprintf(err, static_cast<size_t>(errlen), "%s", e.c_str());
  }
  return k;
}
void s600_super_free_c(void* k) {
  flagos::bpu::s600::SuperFree(
      static_cast<flagos::bpu::s600::SuperKernel*>(k));
}
int s600_super_nbufs_c(const void* k) {
  return flagos::bpu::s600::SuperNumBufs(
      static_cast<const flagos::bpu::s600::SuperKernel*>(k));
}
int s600_super_slots_c(const void* k) {
  return flagos::bpu::s600::SuperSlotCount(
      static_cast<const flagos::bpu::s600::SuperKernel*>(k));
}
int s600_super_bufinfo_c(const void* k, int i, int* idx,
                         unsigned long long* size, char* name, int namelen) {
  const auto* kk = static_cast<const flagos::bpu::s600::SuperKernel*>(k);
  if (idx) *idx = flagos::bpu::s600::SuperBufIndex(kk, i);
  if (size) {
    *size = static_cast<unsigned long long>(
        flagos::bpu::s600::SuperBufSize(kk, i));
  }
  if (name && namelen > 0) {
    std::snprintf(name, static_cast<size_t>(namelen), "%s",
                  flagos::bpu::s600::SuperBufName(kk, i));
  }
  return 0;
}
int s600_super_run_c(void* k, void* const* devs, double* us) {
  return flagos::bpu::s600::SuperRun(
      static_cast<flagos::bpu::s600::SuperKernel*>(k), devs, us);
}
}
