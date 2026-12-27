#include "s600_full_device.h"
#include <ATen/ops/embedding.h>
#include <chrono>
#include <dlfcn.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <cmath>
#include <c10/util/Half.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "attn_i8_scales.h"

namespace flagos::bpu::s600 {
namespace {
std::mutex g_fd_mu;

// ---- decode attention i8 (KV prequant) helpers --------------------------
inline float FdH2F(uint16_t h) {
  const uint32_t e = (h >> 10) & 0x1f;
  const uint32_t m = h & 0x3ff;
  float v;
  if (e == 0) {
    v = static_cast<float>(m) * (1.0f / 16777216.0f);  // m * 2^-24
  } else if (e == 31) {
    v = 0.0f;
  } else {
    const uint32_t bits = ((e + 112u) << 23) | (m << 13);
    float u;
    std::memcpy(&u, &bits, sizeof(u));
    v = u;
  }
  return (h & 0x8000u) ? -v : v;
}
inline int FdClampI(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}
// 2-term MR quant: x ~= s * (256*hi + lo), round half to even.
inline void FdQ2Pre(float x, float s, float inv_s, int* hi, int* lo) {
  const float y = x * inv_s;
  const int h = FdClampI(
      static_cast<int>(__builtin_nearbyintf(y * (1.0f / 256.0f))), -127, 127);
  const int l = FdClampI(
      static_cast<int>(__builtin_nearbyintf(y - 256.0f * static_cast<float>(h))),
      -127, 127);
  *hi = h;
  *lo = l;
}
inline void FdQ2(float x, float s, int* hi, int* lo) {
  FdQ2Pre(x, s, 1.0f / s, hi, lo);
}
// int8 dot product of 128 elements (used for the 4th Qlo*Klo term).
inline int32_t FdDotI8_128(const int8_t* a, const int8_t* b) {
#if defined(__aarch64__)
  int32x4_t acc = vdupq_n_s32(0);
  for (int i = 0; i < 128; i += 16) {
    const int8x16_t va = vld1q_s8(a + i);
    const int8x16_t vb = vld1q_s8(b + i);
    const int16x8_t lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
    const int16x8_t hi = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
    acc = vpadalq_s16(acc, lo);
    acc = vpadalq_s16(acc, hi);
  }
  return vaddvq_s32(acc);
#else
  int32_t acc = 0;
  for (int i = 0; i < 128; ++i) {
    acc += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
  }
  return acc;
#endif
}
inline uint16_t FdF2H(float f) { return c10::Half(f).x; }

// libbpu cacheable BPU memory helpers (resolved via dlsym on libs600ops, which
// links libbpu).
using Ai8AllocFn = uint64_t (*)(uint64_t, uint32_t);
using Ai8FreeFn = void (*)(uint64_t);
using Ai8FlushFn = void (*)(uint64_t, uint64_t, uint32_t);
using Ai8MemcpyFn = int32_t (*)(uint64_t, uint64_t, uint64_t, uint32_t);
constexpr uint32_t kAi8Cacheable = 1;  // BPU_CACHEABLE
constexpr uint32_t kAi8Clean = 2;      // BPU_MEM_CLEAN
constexpr uint32_t kAi8Inval = 1;      // BPU_MEM_INVALIDATE
inline void FdAi8Clean(FdPlan* p, const void* ptr, size_t bytes) {
  reinterpret_cast<Ai8FlushFn>(p->ai8_sym_flush)(
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)), bytes, kAi8Clean);
}
inline void FdAi8Inval(FdPlan* p, const void* ptr, size_t bytes) {
  reinterpret_cast<Ai8FlushFn>(p->ai8_sym_flush)(
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)), bytes, kAi8Inval);
}

// Pre-quantize one token's post-qknorm K and V into the persistent device
// b_qk/b_pv layouts (nblk=1, 64-key block).  Called from FdKvWrite after the
// f16 cache write, so the f16 cache stays valid for fallback.  Sets
// overflow[lay] when |x| exceeds the calibrated limit or pos+t > 64.
void FdAttnI8KvWrite(FdPlan* p, int lay, int pos, int t, const void* kptr,
                     const void* vptr) {
  if (!p->attn_i8_enabled || p->ai8_overflow[lay]) return;
  if (pos < 0 || pos + t > 64) {
    p->ai8_overflow[lay] = 1;
    if (!p->ai8_warned[lay]) {
      p->ai8_warned[lay] = 1;
      fprintf(stderr, "FD_ATTN_I8: layer %d pos=%d >64 -> f16 fallback\n", lay,
              pos);
    }
    return;
  }
  const auto pnow = [] { return std::chrono::steady_clock::now(); };
  const auto psince = [](std::chrono::steady_clock::time_point a,
                         std::chrono::steady_clock::time_point b) {
    return static_cast<unsigned long long>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
  };
  const bool prof = p->ai8_prof;
  const auto tp0 = prof ? pnow() : std::chrono::steady_clock::time_point{};
  const float sK = p->ai8_sK[lay], sV = p->ai8_sV[lay];
  const float inv_sK = 1.0f / sK, inv_sV = 1.0f / sV;
  const float limK = p->ai8_limK[lay], limV = p->ai8_limV[lay];
  uint8_t* qk = static_cast<uint8_t*>(p->ai8_qk_b) +
                static_cast<size_t>(lay) * 131072;
  uint8_t* pv = static_cast<uint8_t*>(p->ai8_pv_b) +
                static_cast<size_t>(lay) * 131072;
  int8_t* kl = p->ai8_kl.data() + static_cast<size_t>(lay) * 8 * 64 * 128;
  const uint8_t* kb = static_cast<const uint8_t*>(kptr);
  const uint8_t* vb = static_cast<const uint8_t*>(vptr);
  bool ovf = false;
  for (int n = 0; n < t; ++n) {
    uint16_t khost[1024];
    uint16_t vhost[1024];
    const auto tc0 = prof ? pnow() : std::chrono::steady_clock::time_point{};
    std::memcpy(khost, kb + static_cast<size_t>(n) * 8 * 128 * 2, 2048);
    std::memcpy(vhost, vb + static_cast<size_t>(n) * 8 * 128 * 2, 2048);
    const auto tc1 = prof ? pnow() : std::chrono::steady_clock::time_point{};
    if (prof) p->ai8p_step[0] += psince(tc0, tc1);
    const int nn = pos + n;
    for (int g = 0; g < 8; ++g) {
      const int off = g * 128;
      for (int d = 0; d < 128; ++d) {
        const float kx = FdH2F(khost[off + d]);
        ovf |= !(std::fabs(kx) <= limK);
        int hi, lo;
        FdQ2Pre(kx, sK, inv_sK, &hi, &lo);
        const size_t qbase = (static_cast<size_t>(g) * 128 + d) * 64 + nn;
        qk[qbase] = static_cast<uint8_t>(static_cast<int8_t>(hi));
        qk[qbase + 8 * 128 * 64] = static_cast<uint8_t>(static_cast<int8_t>(lo));
        kl[(static_cast<size_t>(g) * 64 + nn) * 128 + d] =
            static_cast<int8_t>(lo);
        const float vx = FdH2F(vhost[off + d]);
        ovf |= !(std::fabs(vx) <= limV);
        FdQ2Pre(vx, sV, inv_sV, &hi, &lo);
        const size_t pbase = (static_cast<size_t>(g) * 64 + nn) * 128 + d;
        pv[pbase] = static_cast<uint8_t>(static_cast<int8_t>(hi));
        pv[pbase + 8 * 64 * 128] =
            static_cast<uint8_t>(static_cast<int8_t>(lo));
      }
    }
    if (prof) p->ai8p_step[1] += psince(tc1, pnow());
    // p_v layout is [term][g][n][d]; only the 16 rows of this token are
    // dirty (2 KB), so clean those 128-byte rows instead of the whole block.
    for (int g = 0; g < 8; ++g) {
      FdAi8Clean(p, pv + (static_cast<size_t>(g) * 64 + nn) * 128, 128);
      FdAi8Clean(p, pv + (static_cast<size_t>(8 + g) * 64 + nn) * 128, 128);
    }
  }
  if (ovf) {
    p->ai8_overflow[lay] = 1;
    if (!p->ai8_warned[lay]) {
      p->ai8_warned[lay] = 1;
      fprintf(stderr,
              "FD_ATTN_I8: layer %d KV overflow (|x|>limit) -> f16 fallback\n",
              lay);
    }
  }
  const auto tcl0 = prof ? pnow() : std::chrono::steady_clock::time_point{};
  FdAi8Clean(p, qk, 131072);
  if (prof) p->ai8p_step[2] += psince(tcl0, pnow()) + psince(tp0, tp0);
}


void FdKvWrite(const at::Tensor& kv_k, const at::Tensor& kv_v,
               const at::Tensor& k, const at::Tensor& v, int n_rep, int nkv,
               int layer, int pos, int t, bool kv8, FdPlan* plan = nullptr) {
  if (kv8) {
    TORCH_CHECK(kv_k.scalar_type() == at::kHalf && kv_k.dim() == 4 &&
                    kv_k.is_contiguous() && kv_v.is_contiguous(),
                "fd kv_write: bad token-major KV");
    const int64_t S = kv_k.size(1), NKV = kv_k.size(2), D = kv_k.size(3);
    TORCH_CHECK(NKV == nkv && k.is_contiguous() && v.is_contiguous() &&
                    k.numel() == static_cast<int64_t>(t) * nkv * D &&
                    v.numel() == static_cast<int64_t>(t) * nkv * D,
                "fd kv_write: bad token-major k/v");
    TORCH_CHECK(layer >= 0 && layer < kv_k.size(0) && pos >= 0 && pos + t <= S,
                "fd kv_write: range");
    const char* kvenv = std::getenv("FLAGOS_S600_OWN_KV");
    void* lib = LibraryHandle();
    if (lib != nullptr && (kvenv == nullptr || std::strcmp(kvenv, "0") != 0)) {
      using TmFn = int (*)(void*, void*, const void*, const void*, int, int,
                           int, int, int, int);
      auto tmfn = reinterpret_cast<TmFn>(
          dlsym(lib, "s600_own_kv_write_f16_tm"));
      if (tmfn != nullptr) {
        int rc;
        {
          std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
          rc = tmfn(kv_k.data_ptr(), kv_v.data_ptr(), k.const_data_ptr(),
                    v.const_data_ptr(), layer, pos, t, static_cast<int>(S),
                    nkv, static_cast<int>(D));
        }
        TORCH_CHECK(rc == 0, "fd kv_write: tm kernel failed (rc=", rc, ")");
        if (plan != nullptr) {
          FdAttnI8KvWrite(plan, layer, pos, t, k.const_data_ptr(),
                          v.const_data_ptr());
        }
        return;
      }
    }
    AsyncCtxSync();
    const uint16_t* ks = reinterpret_cast<const uint16_t*>(k.const_data_ptr());
    const uint16_t* vs = reinterpret_cast<const uint16_t*>(v.const_data_ptr());
    uint16_t* kd = reinterpret_cast<uint16_t*>(kv_k.data_ptr());
    uint16_t* vd = reinterpret_cast<uint16_t*>(kv_v.data_ptr());
    const size_t bytes = static_cast<size_t>(nkv) * D * sizeof(uint16_t);
    for (int n = 0; n < t; ++n) {
      const int64_t dst = ((static_cast<int64_t>(layer) * S + (pos + n)) * NKV) * D;
      const int64_t src = static_cast<int64_t>(n) * nkv * D;
      std::memcpy(kd + dst, ks + src, bytes);
      std::memcpy(vd + dst, vs + src, bytes);
    }
    if (plan != nullptr) {
      FdAttnI8KvWrite(plan, layer, pos, t, k.const_data_ptr(),
                      v.const_data_ptr());
    }
    return;
  }
  const int64_t H = kv_k.size(1), S = kv_k.size(2), D = kv_k.size(3);
  TORCH_CHECK(kv_k.scalar_type() == at::kHalf && kv_k.dim() == 4,
              "fd kv_write: bad KV");
  TORCH_CHECK(k.is_contiguous() && v.is_contiguous() &&
                  k.numel() == static_cast<int64_t>(t) * nkv * D &&
                  v.numel() == static_cast<int64_t>(t) * nkv * D,
              "fd kv_write: bad k/v");
  TORCH_CHECK(layer >= 0 && layer < kv_k.size(0) && pos >= 0 && pos + t <= S,
              "fd kv_write: range");
  // isa2 device KV-write kernel when present (env FLAGOS_S600_OWN_KV=0
  // falls back to the temporary host memcpy path).
  const char* kvenv = std::getenv("FLAGOS_S600_OWN_KV");
  void* lib = LibraryHandle();
  if (lib != nullptr && kvenv != nullptr && std::strcmp(kvenv, "0") != 0) {
    using KvFn = int (*)(void*, void*, const void*, const void*, int, int,
                         int, int, int, int, int);
    static KvFn kvfn = reinterpret_cast<KvFn>(dlsym(lib, "s600_own_kv_write_f16"));
    if (kvfn != nullptr) {
      const int rc = kvfn(kv_k.data_ptr(), kv_v.data_ptr(), k.const_data_ptr(),
                          v.const_data_ptr(), n_rep, layer, pos, t,
                          static_cast<int>(H), static_cast<int>(S),
                          static_cast<int>(D));
      TORCH_CHECK(rc == 0, "fd kv_write: own kernel failed (rc=", rc, ")");
      return;
    }
  }
  AsyncCtxSync();
  const uint16_t* ks = reinterpret_cast<const uint16_t*>(k.const_data_ptr());
  const uint16_t* vs = reinterpret_cast<const uint16_t*>(v.const_data_ptr());
  uint16_t* kd = reinterpret_cast<uint16_t*>(kv_k.data_ptr());
  uint16_t* vd = reinterpret_cast<uint16_t*>(kv_v.data_ptr());
  const size_t row = static_cast<size_t>(D) * sizeof(uint16_t);
  for (int64_t h = 0; h < nkv; ++h) {
    for (int r = 0; r < n_rep; ++r) {
      const int64_t head = h * n_rep + r;
      for (int n = 0; n < t; ++n) {
        const int64_t dst =
            ((static_cast<int64_t>(layer) * H + head) * S + (pos + n)) * D;
        const int64_t src = (static_cast<int64_t>(n) * nkv + h) * D;
        std::memcpy(kd + dst, ks + src, row);
        std::memcpy(vd + dst, vs + src, row);
      }
    }
  }
}

// isa2 separate-pointer rows=16 add_rmsnorm (zero-copy: no host pack/unpack).
// x_dev/residual_dev/w_rep_dev/h_dev/y_dev are all [16,1024] f16 device rows;
// w_rep_dev holds the 1024-wide norm weight repeated 16 times.
bool FdSepAddRmsnorm(void* st, const at::Tensor& x, const at::Tensor& residual,
                     const at::Tensor& w_rep, at::Tensor& h, at::Tensor& y) {
  void* lib = LibraryHandle();
  if (lib == nullptr) return false;
  using RunFn = int (*)(void*, const void*, const void*, const void*, void*,
                        void*, double*);
  static RunFn run = reinterpret_cast<RunFn>(
      dlsym(lib, "s600_own_add_rmsnorm_sep_run"));
  if (run == nullptr) return false;
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  AsyncCtxSync();
  double us = 0.0;
  return run(st, x.const_data_ptr(), residual.const_data_ptr(),
             w_rep.const_data_ptr(), h.data_ptr(), y.data_ptr(), &us) == 0;
}

// isa2 device masked softmax (s600_own_softmax): scores/probs are device f32
// [T, Lpad] row-major blocks; the causal mask is applied in the kernel.
int FdOwnSoftmaxLpad(int T, int kv_len) {
  void* lib = LibraryHandle();
  if (lib == nullptr) return 0;
  using LpadFn = int (*)(int, int);
  auto fn = reinterpret_cast<LpadFn>(dlsym(lib, "s600_own_softmax_lpad"));
  return fn != nullptr ? fn(T, kv_len) : 0;
}

// Head-batched masked softmax ([H,T,Lpad], H=16; masked in-kernel).
bool FdOwnSoftmaxHeadsAvailable() {
  void* lib = LibraryHandle();
  if (lib == nullptr) return false;
  return dlsym(lib, "s600_own_softmax_heads_run") != nullptr;
}

bool FdOwnSoftmaxHeadsRun(void* scores, void* probs, void* param, int T, int H,
                          int kv_len, int past) {
  void* lib = LibraryHandle();
  if (lib == nullptr) return false;
  using RunFn = int (*)(void*, const void*, void*, void*, int, int, int, int,
                        double*);
  auto run = reinterpret_cast<RunFn>(
      dlsym(lib, "s600_own_softmax_heads_run"));
  if (run == nullptr) return false;
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  return run(RuntimeContext(), scores, probs, param, T, H, kv_len, past,
             nullptr) == 0;
}

// isa2 device argmax over f16 logits: the logits never leave device memory;
// the only host read is the 4-byte int32 token id returned in *tok.
bool FdOwnArgmax(void* st, const at::Tensor& logits, int vocab, int32_t* tok) {
  void* lib = LibraryHandle();
  if (lib == nullptr) return false;
  using Fn = int (*)(void*, const void*, int, int32_t*, int32_t*, double*);
  auto fn = reinterpret_cast<Fn>(dlsym(lib, "s600_own_argmax_f16"));
  if (fn == nullptr) return false;
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  double us = 0.0;
  return fn(st, logits.const_data_ptr(), vocab, nullptr, tok, &us) == 0;
}

bool FdReadAll(const std::string& path, std::vector<uint8_t>* out) {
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

std::string FdJoin(const std::string& dir, const std::string& name) {
  if (dir.empty()) return name;
  if (dir.back() == '/') return dir + name;
  return dir + "/" + name;
}

bool FdExists(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) return false;
  std::fclose(f);
  return true;
}

void FdDumpTensor(const at::Tensor& t, const std::string& path) {
  at::Tensor c = t.to(at::kCPU).contiguous();
  FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) return;
  std::fwrite(c.data_ptr(), 1, static_cast<size_t>(c.nbytes()), f);
  std::fclose(f);
}

int FdFindAlias(const SuperKernel* k, std::initializer_list<const char*> names) {
  for (const char* n : names) {
    const int i = SuperFindBuf(k, n);
    if (i >= 0) return i;
  }
  return -1;
}

// Load the supertask directory layout (Task2): either a single-layer dir
// (root/meta.txt) or per-layer dirs found by SuperLayerDir(root, l).
// Static buffer files are preloaded from in_<idx>.bin or <bufname>.bin;
// dynamic slots (state/attn/post_ln_w/next_in_ln_w) are bound per call.
void FdInitSuper(FdPlan* p, const std::string& root, bool smoke) {
  auto opt = p->embed_w.options();
  const auto byte_opts =
      at::TensorOptions().dtype(at::kByte).device(opt.device());
  // Zero-pad super buffer tails.  Older Task2 images over-read past declared
  // buffer ends (neighbours must be zero); the current split image does not,
  // so the default is 0 to keep the 28-layer set inside BPU memory.  env
  // FLAGOS_S600_SUPER_PAD=<bytes> still opts into a zero tail when > 0.
  size_t kSuperPad = 0;
  if (const char* pad_env = std::getenv("FLAGOS_S600_SUPER_PAD")) {
    const int v = std::atoi(pad_env);
    kSuperPad = v > 0 ? static_cast<size_t>(v) : 0;
  }
  // Share the layer-independent internal Task2 scratch across super layers
  // (env FLAGOS_S600_SUPER_SHARE_INTERNALS=0 keeps a private copy per layer).
  bool share_internals = true;
  if (const char* sh_env = std::getenv("FLAGOS_S600_SUPER_SHARE_INTERNALS")) {
    share_internals = std::strcmp(sh_env, "0") != 0;
  }
  // Only small vectors can be over-read past their declared end (weights are
  // >=2MB matrices, never over-read); padding a 2MB Wo allocation would make
  // the device allocator bump it to the next 2MB size class and OOM the
  // 28-layer set, so pad only buffers <= 64KB.
  auto pad_for = [&](size_t sz) -> size_t {
    return sz <= 65536 ? kSuperPad : 0;
  };
  auto is_internal_name = [](const char* n) {
    static const char* const kInternal[] = {
        "Aq", "O_f32", "O16", "X1", "G", "U", "G16", "U16", "ACT16"};
    if (n == nullptr) return false;
    for (const char* in : kInternal) {
      if (std::strcmp(n, in) == 0) return true;
    }
    return false;
  };
  auto has_meta = [](const std::string& d) {
    std::vector<uint8_t> probe;
    return FdReadAll(FdJoin(d, "meta.txt"), &probe);
  };
  const char* lenv = std::getenv("FLAGOS_S600_SUPER_LAYERS");
  int max_layers = p->n_layers;
  if (lenv != nullptr && std::atoi(lenv) > 0 && std::atoi(lenv) < max_layers) {
    max_layers = std::atoi(lenv);
  }
  const char* allenv = std::getenv("FLAGOS_S600_SUPER_ALL_LAYERS");
  const bool allow_share_all =
      allenv != nullptr && std::strcmp(allenv, "0") != 0;
  // Locate per-layer dirs and the shared meta/image/blob directory.
  std::vector<std::string> layer_dirs(p->n_layers, root);
  const bool root_has_meta = has_meta(root);
  std::string shared_dir = root_has_meta ? root : std::string();
  if (p->n_layers > 1) {
    for (int l = 0; l < p->n_layers; ++l) {
      layer_dirs[l] = SuperLayerDir(root, l);
      if (shared_dir.empty() && has_meta(layer_dirs[l])) {
        shared_dir = layer_dirs[l];
      }
    }
  }
  if (shared_dir.empty()) {
    fprintf(stderr, "FD_SUPER: no meta.txt found under %s -> super disabled\n",
            root.c_str());
    return;
  }
  bool any_layer_subdir = false;
  for (int l = 0; l < p->n_layers; ++l) {
    if (layer_dirs[l] != root) {
      any_layer_subdir = true;
      break;
    }
  }
  const bool single_dir_mode =
      root_has_meta && (p->n_layers == 1 || smoke || allow_share_all ||
                        !any_layer_subdir);
  if (single_dir_mode) {
    std::string err;
    SuperKernel* k = SuperLoad(root, &err);
    if (k == nullptr) {
      fprintf(stderr, "FD_SUPER: load %s failed: %s -> super disabled\n",
              root.c_str(), err.c_str());
      return;
    }
    p->super_kerns.push_back(k);
    p->super_owned.push_back(k);
    p->super_share_one = true;
  } else {
    // Layers that use the same directory for image/meta (task2_28_split has
    // one shared image/blob/meta at the root and only weights/rodata under
    // layer_<i>/) share a single SuperKernel: one arena image slot instead of
    // one per layer (~352KB each -> saves ~10MB for 28 layers) and one session
    // with 28 bindings instead of 28 sessions.
    SuperKernel* shared_kern = nullptr;
    std::string shared_kern_dir;
    auto is_owned = [&](SuperKernel* k) {
      for (auto* o : p->super_owned) {
        if (o == k) return true;
      }
      return false;
    };
    for (int l = 0; l < max_layers; ++l) {
      const std::string d = has_meta(layer_dirs[l]) ? layer_dirs[l] : shared_dir;
      SuperKernel* k = nullptr;
      if (shared_kern != nullptr && d == shared_kern_dir) {
        k = shared_kern;
      } else {
        std::string e;
        k = SuperLoad(d, &e);
        if (k == nullptr) {
          fprintf(stderr,
                  "FD_SUPER: layer %d load failed (%s): %s -> layers %d..%d "
                  "stay on old path\n",
                  l, d.c_str(), e.c_str(), l, p->n_layers - 1);
          break;
        }
        if (shared_kern == nullptr) {
          shared_kern = k;
          shared_kern_dir = d;
        }
        if (!is_owned(k)) p->super_owned.push_back(k);
      }
      p->super_kerns.push_back(k);
    }
    if (p->super_kerns.empty()) {
      fprintf(stderr, "FD_SUPER: no super layers loaded -> super disabled\n");
      return;
    }
    p->super_share_one = false;
  }
  const int n_super =
      p->super_share_one ? 1 : static_cast<int>(p->super_kerns.size());
  p->super_layers.resize(n_super);
  bool any_task2 = false;
  const int64_t attn_bytes_want =
      static_cast<int64_t>(p->n_heads) * p->head_dim * 2;
  const int64_t vec_bytes_want = static_cast<int64_t>(p->hidden) * 2;
  // Task2 full (16-segment) buffer table: 13 FD-visible + 9 internal.
  // Required visible names -> dynamic binding: attn/x/h/post_ln_w/next_in_ln_w;
  // static weight/rodata read from <layer_dir>/<name>.bin.
  auto is_dynamic_name = [](const char* n) {
    if (n == nullptr) return false;
    return std::strcmp(n, "attn") == 0 || std::strcmp(n, "x") == 0 ||
           std::strcmp(n, "h") == 0 || std::strcmp(n, "post_ln_w") == 0 ||
           std::strcmp(n, "next_in_ln_w") == 0;
  };
  const char* internal_names[] = {"Aq",  "O_f32", "O16",  "X1",   "G",
                                  "U",   "G16",   "U16",  "ACT16"};
  const char* weight_names[] = {"Wo",   "Wg",   "Wu",   "Wd",
                                "ro_o", "ro_g", "ro_u", "ro_d"};
  for (int l = 0; l < n_super; ++l) {
    auto& sl = p->super_layers[l];
    sl.kern = p->super_share_one ? p->super_kerns[0] : p->super_kerns[l];
    const std::string ldir = layer_dirs[p->super_share_one ? 0 : l];
    const int nb = SuperNumBufs(sl.kern);
    const int slots = SuperSlotCount(sl.kern);
    sl.devs.assign(slots, nullptr);
    sl.bufs.resize(slots);
    const int i_attn = FdFindAlias(sl.kern, {"attn"});
    const int i_x = FdFindAlias(sl.kern, {"x"});
    const int i_h = FdFindAlias(sl.kern, {"h"});
    const int i_post = FdFindAlias(sl.kern, {"post_ln_w", "post_ln"});
    const int i_next = FdFindAlias(sl.kern, {"next_in_ln_w", "next_in_ln",
                                             "next_ln_w"});
    int n_missing_weights = 0;
    for (const char* wn : weight_names) {
      if (SuperFindBuf(sl.kern, wn) < 0) ++n_missing_weights;
    }
    int n_missing_internal = 0;
    for (const char* in : internal_names) {
      if (SuperFindBuf(sl.kern, in) < 0) ++n_missing_internal;
    }
    int n_missing_wfiles = 0;
    for (const char* wn : weight_names) {
      const int wi = SuperFindBuf(sl.kern, wn);
      if (wi < 0) {
        ++n_missing_wfiles;
        continue;
      }
      const int widx = SuperBufIndex(sl.kern, wi);
      const std::string wname = std::string(wn) + ".bin";
      const std::string wib = "in_" + std::to_string(widx) + ".bin";
      bool found = FdExists(FdJoin(ldir, wname)) ||
                   FdExists(FdJoin(ldir, wib));
      if (!found && !shared_dir.empty() && shared_dir != ldir) {
        found = FdExists(FdJoin(shared_dir, wname)) ||
                FdExists(FdJoin(shared_dir, wib));
      }
      if (!found) ++n_missing_wfiles;
    }
    const int64_t attn_sz =
        i_attn >= 0 ? static_cast<int64_t>(SuperBufSize(sl.kern, i_attn)) : 0;
    const int64_t x_sz =
        i_x >= 0 ? static_cast<int64_t>(SuperBufSize(sl.kern, i_x)) : 0;
    const int64_t h_sz =
        i_h >= 0 ? static_cast<int64_t>(SuperBufSize(sl.kern, i_h)) : 0;
    const int64_t post_sz =
        i_post >= 0 ? static_cast<int64_t>(SuperBufSize(sl.kern, i_post)) : 0;
    const int64_t next_sz =
        i_next >= 0 ? static_cast<int64_t>(SuperBufSize(sl.kern, i_next)) : 0;
    const bool names_ok = i_attn >= 0 && i_x >= 0 && i_h >= 0 &&
                          i_post >= 0 && i_next >= 0 &&
                          n_missing_weights == 0 && n_missing_internal == 0 &&
                          n_missing_wfiles == 0 && nb == 22;
    const bool sizes_ok = attn_sz == attn_bytes_want &&
                          x_sz == vec_bytes_want && h_sz == vec_bytes_want &&
                          post_sz == vec_bytes_want && next_sz == vec_bytes_want;
    const bool bind_dyn = names_ok && sizes_ok;
    const int s_attn = bind_dyn ? SuperBufIndex(sl.kern, i_attn) : -1;
    const int s_x = bind_dyn ? SuperBufIndex(sl.kern, i_x) : -1;
    const int s_h = bind_dyn ? SuperBufIndex(sl.kern, i_h) : -1;
    const int s_post = bind_dyn ? SuperBufIndex(sl.kern, i_post) : -1;
    const int s_next = bind_dyn ? SuperBufIndex(sl.kern, i_next) : -1;
    // One backing arena per layer for all static buffers (weights + rodata,
    // plus private scratch if internal sharing is disabled).  A single ~11MB
    // allocation avoids the allocator rounding each 3MB weight matrix up to
    // a 4MB segment (saves ~2MB/layer, ~56MB for 28 layers).
    auto align_up = [](size_t v, size_t a) { return (v + a - 1) / a * a; };
    size_t arena_bytes = 0;
    for (int i = 0; i < nb; ++i) {
      const int idx = SuperBufIndex(sl.kern, i);
      const size_t sz = static_cast<size_t>(SuperBufSize(sl.kern, i));
      const char* nm = SuperBufName(sl.kern, i);
      if (bind_dyn && is_dynamic_name(nm)) continue;
      if (is_internal_name(nm) && share_internals) continue;
      (void)idx;
      arena_bytes += align_up(sz + pad_for(sz), 4096);
    }
    if (arena_bytes > 0) {
      sl.arena = at::empty({static_cast<int64_t>(arena_bytes)}, byte_opts);
      std::memset(sl.arena.data_ptr(), 0, arena_bytes);
    }
    uint8_t* arena_ptr = arena_bytes > 0
                             ? reinterpret_cast<uint8_t*>(sl.arena.data_ptr())
                             : nullptr;
    size_t arena_off = 0;
    for (int i = 0; i < nb; ++i) {
      const int idx = SuperBufIndex(sl.kern, i);
      const size_t sz = static_cast<size_t>(SuperBufSize(sl.kern, i));
      const char* nm = SuperBufName(sl.kern, i);
      const size_t pad_this = pad_for(sz);
      if (bind_dyn && is_dynamic_name(nm)) {
        // attn/x/h are bound per call from FD device pointers.  post_ln_w /
        // next_in_ln_w are layer-constant: copy into private zero-padded
        // buffers (older Task2 images over-read a few bytes past these 2048B
        // vectors, so they must not point at tightly packed weights).
        if (idx == s_post || idx == s_next) {
          sl.bufs[idx] =
              at::empty({static_cast<int64_t>(sz + pad_this)}, byte_opts);
          void* dp = sl.bufs[idx].data_ptr();
          sl.devs[idx] = dp;
          std::memset(dp, 0, sz + pad_this);
          const int wl = p->super_share_one ? 0 : l;
          const at::Tensor& wsrc =
              (idx == s_post)
                  ? p->layers[wl].post_norm
                  : ((wl + 1 < p->n_layers) ? p->layers[wl + 1].input_norm
                                            : p->final_norm_w);
          const size_t wn = std::min<size_t>(
              sz, static_cast<size_t>(wsrc.nbytes()));
          std::memcpy(dp, wsrc.const_data_ptr(), wn);
        }
        continue;
      }
      const bool is_internal = is_internal_name(nm);
      if (is_internal && share_internals) {
        // Internal Task2 scratch (Aq/O_f32/O16/X1/G/U/G16/U16/ACT16) is shared
        // across all super layers: only one synchronous SuperRun runs at a
        // time, and each layer task fully writes what it reads from it.
        if (static_cast<int>(p->super_shared_internal.size()) <= idx) {
          p->super_shared_internal.resize(static_cast<size_t>(idx) + 1);
        }
        at::Tensor& sh = p->super_shared_internal[idx];
        if (!sh.defined()) {
          sh = at::empty({static_cast<int64_t>(sz + pad_this)}, byte_opts);
          std::memset(sh.data_ptr(), 0, sz + pad_this);
        }
        if (static_cast<size_t>(sh.nbytes()) >= sz + pad_this) {
          sl.bufs[idx] = sh;  // shares storage; no per-layer allocation
          sl.devs[idx] = sh.data_ptr();
        } else {
          // Different kernel layout in this layer: keep a private buffer
          // rather than reallocating (which would move the shared address).
          sl.bufs[idx] = at::empty({static_cast<int64_t>(sz + pad_this)},
                                   byte_opts);
          std::memset(sl.bufs[idx].data_ptr(), 0, sz + pad_this);
          sl.devs[idx] = sl.bufs[idx].data_ptr();
        }
        continue;
      }
      // Static buffer: bump-allocate inside the layer's arena (zero tail if
      // requested; weights are >= 2MB and never padded).
      void* dp = arena_ptr + arena_off;
      arena_off += align_up(sz + pad_this, 4096);
      sl.devs[idx] = dp;
      std::vector<uint8_t> raw;
      const std::string idx_in = "in_" + std::to_string(idx) + ".bin";
      bool loaded = false;
      if (nm != nullptr && nm[0] != '\0') {
        loaded = FdReadAll(FdJoin(ldir, std::string(nm) + ".bin"), &raw);
      }
      if (!loaded) loaded = FdReadAll(FdJoin(ldir, idx_in), &raw);
      if (!loaded && !shared_dir.empty() && shared_dir != ldir) {
        if (nm != nullptr && nm[0] != '\0') {
          loaded = FdReadAll(FdJoin(shared_dir, std::string(nm) + ".bin"), &raw);
        }
        if (!loaded) loaded = FdReadAll(FdJoin(shared_dir, idx_in), &raw);
      }
      if (loaded) {
        const size_t n = std::min<size_t>(raw.size(), sz);
        std::memcpy(dp, raw.data(), n);
        if (raw.size() > sz) {
          fprintf(stderr,
                  "FD_SUPER: layer %d buf %d (%s) file %zu > size %zu, "
                  "truncated\n",
                  l, idx, nm != nullptr ? nm : "", raw.size(), sz);
        }
      }
    }
    if (std::getenv("FLAGOS_S600_SUPER_DEBUG") != nullptr) {
      for (int i = 0; i < nb; ++i) {
        const int idx = SuperBufIndex(sl.kern, i);
        const void* dp = sl.devs[idx];
        fprintf(stderr, "FD_SUPER_PTR l=%d buf=%2d %-13s ptr=%p a64=%d a256=%d a2048=%d\n",
                l, idx, SuperBufName(sl.kern, i), dp,
                dp ? static_cast<int>(reinterpret_cast<uintptr_t>(dp) % 64 == 0) : -1,
                dp ? static_cast<int>(reinterpret_cast<uintptr_t>(dp) % 256 == 0) : -1,
                dp ? static_cast<int>(reinterpret_cast<uintptr_t>(dp) % 2048 == 0) : -1);
      }
    }
    if (bind_dyn) {
      sl.devs[s_attn] = nullptr;
      sl.devs[s_x] = nullptr;
      sl.devs[s_h] = nullptr;
      sl.slot_attn = s_attn;
      sl.slot_x = s_x;
      sl.slot_h = s_h;
      sl.slot_post_ln = s_post;
      sl.slot_next_ln = s_next;
      sl.x_bytes = static_cast<size_t>(x_sz);
      sl.attn_bytes = static_cast<size_t>(attn_sz);
      sl.task2 = true;
      any_task2 = true;
      fprintf(stderr,
              "FD_SUPER: layer %d Task2 ready (%s, nbufs=%d attn=%lldB "
              "x=%lldB h=%lldB)\n",
              l, ldir.c_str(), nb, static_cast<long long>(attn_sz),
              static_cast<long long>(x_sz), static_cast<long long>(h_sz));
    } else {
      sl.task2 = false;
      if (!names_ok) {
        fprintf(stderr,
                "FD_SUPER: layer %d not Task2-ready (%s): missing "
                "(attn=%d x=%d h=%d post=%d next=%d; weight_names_missing=%d "
                "weight_files_missing=%d/8 internal_missing=%d/9 nbufs=%d/22)\n",
                l, ldir.c_str(), i_attn, i_x, i_h, i_post, i_next,
                n_missing_weights, n_missing_wfiles, n_missing_internal, nb);
      } else {
        fprintf(stderr,
                "FD_SUPER: layer %d not Task2-ready (%s): sizes attn=%lld "
                "(want %lld) x=%lld h=%lld (want %lld) post=%lld next=%lld\n",
                l, ldir.c_str(), static_cast<long long>(attn_sz),
                static_cast<long long>(attn_bytes_want),
                static_cast<long long>(x_sz), static_cast<long long>(h_sz),
                static_cast<long long>(vec_bytes_want),
                static_cast<long long>(post_sz),
                static_cast<long long>(next_sz));
      }
    }
  }
  {
    int n_ready = 0;
    size_t logical = 0, uniq = 0;
    std::vector<const void*> seen;
    for (auto& sl : p->super_layers) {
      if (sl.task2) ++n_ready;
      if (sl.arena.defined()) {
        logical += static_cast<size_t>(sl.arena.nbytes());
        uniq += static_cast<size_t>(sl.arena.nbytes());
        seen.push_back(sl.arena.const_data_ptr());
      }
      for (auto& t : sl.bufs) {
        if (!t.defined()) continue;
        logical += static_cast<size_t>(t.nbytes());
        const void* dp = t.const_data_ptr();
        bool dup = false;
        for (const void* q : seen) {
          if (q == dp) {
            dup = true;
            break;
          }
        }
        if (!dup && (sl.arena.defined() == false ||
                     dp != sl.arena.const_data_ptr())) {
          seen.push_back(dp);
          uniq += static_cast<size_t>(t.nbytes());
        }
      }
    }
    size_t image_len = 0, blob_len = 0;
    if (!p->super_kerns.empty()) {
      std::string d = SuperDescribe(p->super_kerns[0]);
      std::sscanf(d.c_str(), "%*[^|]|%zu|%zu", &image_len, &blob_len);
    }
    size_t shared_bytes = 0;
    for (auto& t : p->super_shared_internal) {
      if (t.defined()) shared_bytes += static_cast<size_t>(t.nbytes());
    }
    const size_t arena_saved =
        n_super > static_cast<int>(p->super_owned.size())
            ? static_cast<size_t>(n_super - static_cast<int>(p->super_owned.size())) *
                  image_len
            : 0;
    fprintf(stderr,
            "FD_SUPER: summary kernels=%zu layers=%d ready=%d logical_bufs=%zu "
            "unique_bufs=%zu shared_internal=%zu image=%zu blob=%zu pad=%zu "
            "share_internals=%d arena_saved_est=%zu\n",
            p->super_owned.size(), n_super, n_ready, logical, uniq, shared_bytes,
            image_len, blob_len, kSuperPad, share_internals ? 1 : 0,
            arena_saved);
  }
  p->super_loaded = true;
  p->super_task2 = any_task2;
  p->super_smoke = smoke;
  if (smoke) {
    fprintf(stderr, "FD_SUPER: smoke mode (call SuperRun once at lay0)\n");
  }
}

// Optional fused qk-norm+rope supertask (decode): one 6-buffer task replaces
// the two QkNormRopeExt calls (q and k) per layer.  Enabled by
// FLAGOS_S600_SUPER_QKNORM_DIR=<dir> (default off; independent of Task2).
// Buffers (meta order): 0 q(4096 in) 1 qtab(4096 in) 2 qn(4096 out)
//                        3 k(2048 in) 4 ktab(2048 in) 5 kn(2048 out)
void FdInitQkNormSuper(FdPlan* p) {
  const char* denv = std::getenv("FLAGOS_S600_SUPER_QKNORM_DIR");
  if (denv == nullptr || denv[0] == '\0') return;
  const char* onenv = std::getenv("FLAGOS_S600_SUPER_QKNORM");
  if (onenv != nullptr && std::strcmp(onenv, "0") == 0) {
    fprintf(stderr, "FD_QKNORM: disabled by FLAGOS_S600_SUPER_QKNORM=0\n");
    return;
  }
  const std::string dir(denv);
  std::string err;
  SuperKernel* k = SuperLoad(dir, &err);
  if (k == nullptr) {
    fprintf(stderr, "FD_QKNORM: load %s failed: %s -> qknorm super disabled\n",
            dir.c_str(), err.c_str());
    return;
  }
  static const uint64_t kWantSizes[6] = {4096, 4096, 4096, 2048, 2048, 2048};
  const int nb = SuperNumBufs(k);
  const int slots = SuperSlotCount(k);
  bool ok = nb == 6 && slots == 6;
  if (ok) {
    for (int i = 0; i < 6; ++i) {
      const int idx = SuperBufIndex(k, i);
      const uint64_t sz = SuperBufSize(k, i);
      if (idx != i || sz != kWantSizes[i]) {
        fprintf(stderr,
                "FD_QKNORM: buffer %d mismatch (idx=%d size=%llu want idx=%d "
                "size=%llu)\n",
                i, idx, static_cast<unsigned long long>(sz), i,
                static_cast<unsigned long long>(kWantSizes[i]));
        ok = false;
        break;
      }
    }
  } else {
    fprintf(stderr, "FD_QKNORM: unexpected meta nbufs=%d slots=%d (want 6/6)\n",
            nb, slots);
  }
  if (!ok) {
    SuperFree(k);
    fprintf(stderr, "FD_QKNORM: %s not usable -> qknorm super disabled\n",
            dir.c_str());
    return;
  }
  p->qkn_kern = k;
  p->qkn_devs.assign(static_cast<size_t>(slots), nullptr);
  p->qkn_enabled = true;
  fprintf(stderr,
          "FD_QKNORM: loaded %s name=%s bufs=6 q=4096 qtab=4096 qn=4096 "
          "k=2048 ktab=2048 kn=2048\n",
          dir.c_str(), SuperName(k));
}

// Optional decode attention i8 path (KV pre-quantized once at write time +
// device i8 QK/PV kernels).  env FLAGOS_S600_DEC_ATTN_I8=1 (default off);
// scales come from the generated attn_i8_scales.h, optionally overridden by
// FLAGOS_S600_ATTN_I8_SCALES=<file> (28 lines of "sQ sK sV").
void FdInitAttnI8(FdPlan* p) {
  const char* env = std::getenv("FLAGOS_S600_DEC_ATTN_I8");
  if (env == nullptr || env[0] == '\0' || std::strcmp(env, "0") == 0) return;
  if (!p->kv8 || p->n_heads != 16 || p->n_kv != 8 || p->head_dim != 128 ||
      p->n_layers > S600_ATTN_I8_LAYERS) {
    fprintf(stderr,
            "FD_ATTN_I8: disabled (needs kv8, H=16, G=8, D=128, n_layers<=28; "
            "got kv8=%d H=%d G=%d D=%d L=%d)\n",
            p->kv8 ? 1 : 0, p->n_heads, p->n_kv, p->head_dim, p->n_layers);
    return;
  }
  void* lib = LibraryHandle();
  if (lib == nullptr) {
    fprintf(stderr, "FD_ATTN_I8: disabled (libs600ops not loaded)\n");
    return;
  }
  void* f_qk = dlsym(lib, "s600_tae_bmm_qk_i8_2term_dev");
  void* f_pv = dlsym(lib, "s600_tae_bmm_pv_i8_2term_dev");
  void* f_sm = dlsym(lib, "s600_own_softmax_heads_run");
  const void* perm = dlsym(lib, "s600__tae_bmm_i8_qk_perm");
  const void* cmap = dlsym(lib, "s600__tae_bmm_i8_qk2_cmap");
  void* f_alloc = dlsym(lib, "hb_bpu_mem_alloc");
  void* f_free = dlsym(lib, "hb_bpu_mem_free");
  void* f_flush = dlsym(lib, "hb_bpu_mem_cache_flush");
  void* f_memcpy = dlsym(lib, "hb_bpu_memcpy");
  if (f_qk == nullptr || f_pv == nullptr || f_sm == nullptr || perm == nullptr ||
      cmap == nullptr || f_alloc == nullptr || f_free == nullptr ||
      f_flush == nullptr) {
    fprintf(stderr,
            "FD_ATTN_I8: disabled (missing symbols qk=%p pv=%p sm=%p perm=%p "
            "cmap=%p alloc=%p free=%p flush=%p)\n",
            f_qk, f_pv, f_sm, perm, cmap, f_alloc, f_free, f_flush);
    return;
  }
  memcpy(p->ai8_sQ, s600_attn_i8_sQ, sizeof(p->ai8_sQ));
  memcpy(p->ai8_sK, s600_attn_i8_sK, sizeof(p->ai8_sK));
  memcpy(p->ai8_sV, s600_attn_i8_sV, sizeof(p->ai8_sV));
  memcpy(p->ai8_limQ, s600_attn_i8_overflow_limit_Q, sizeof(p->ai8_limQ));
  memcpy(p->ai8_limK, s600_attn_i8_overflow_limit_K, sizeof(p->ai8_limK));
  memcpy(p->ai8_limV, s600_attn_i8_overflow_limit_V, sizeof(p->ai8_limV));
  const char* senv = std::getenv("FLAGOS_S600_ATTN_I8_SCALES");
  if (senv != nullptr && senv[0] != '\0') {
    FILE* f = std::fopen(senv, "r");
    if (f != nullptr) {
      int n = 0;
      float a = 0, b = 0, c = 0;
      while (n < p->n_layers &&
             std::fscanf(f, "%f %f %f", &a, &b, &c) == 3) {
        p->ai8_sQ[n] = a;
        p->ai8_sK[n] = b;
        p->ai8_sV[n] = c;
        p->ai8_limQ[n] = 32512.0f * a;
        p->ai8_limK[n] = 32512.0f * b;
        p->ai8_limV[n] = 32512.0f * c;
        ++n;
      }
      std::fclose(f);
      fprintf(stderr, "FD_ATTN_I8: loaded %d layers of scales from %s\n", n,
              senv);
    } else {
      fprintf(stderr, "FD_ATTN_I8: cannot open scales %s (using header)\n",
              senv);
    }
  }
  auto alloc = reinterpret_cast<Ai8AllocFn>(f_alloc);
  const size_t nblk_qk = static_cast<size_t>(p->n_layers) * 131072;
  p->ai8_qk_b = reinterpret_cast<void*>(static_cast<uintptr_t>(alloc(nblk_qk, kAi8Cacheable)));
  p->ai8_pv_b = reinterpret_cast<void*>(static_cast<uintptr_t>(alloc(nblk_qk, kAi8Cacheable)));
  p->ai8_a_qk = reinterpret_cast<void*>(static_cast<uintptr_t>(alloc(65536, kAi8Cacheable)));
  p->ai8_c_qk = reinterpret_cast<void*>(static_cast<uintptr_t>(alloc(196608, kAi8Cacheable)));
  p->ai8_a_pv = reinterpret_cast<void*>(static_cast<uintptr_t>(alloc(49152, kAi8Cacheable)));
  p->ai8_c_pv = reinterpret_cast<void*>(static_cast<uintptr_t>(alloc(393216, kAi8Cacheable)));
  p->ai8_scores = reinterpret_cast<void*>(static_cast<uintptr_t>(alloc(16 * 256 * 4, kAi8Cacheable)));
  p->ai8_probs = reinterpret_cast<void*>(static_cast<uintptr_t>(alloc(16 * 256 * 4, kAi8Cacheable)));
  p->ai8_attn = reinterpret_cast<void*>(static_cast<uintptr_t>(alloc(16 * 128 * 2, kAi8Cacheable)));
  if (!p->ai8_qk_b || !p->ai8_pv_b || !p->ai8_a_qk || !p->ai8_c_qk ||
      !p->ai8_a_pv || !p->ai8_c_pv || !p->ai8_scores || !p->ai8_probs ||
      !p->ai8_attn) {
    fprintf(stderr, "FD_ATTN_I8: disabled (hb_bpu_mem_alloc failed)\n");
    return;
  }
  std::memset(p->ai8_qk_b, 0, nblk_qk);
  std::memset(p->ai8_pv_b, 0, nblk_qk);
  std::memset(p->ai8_a_qk, 0, 65536);
  std::memset(p->ai8_a_pv, 0, 49152);
  std::memset(p->ai8_scores, 0, 16 * 256 * 4);
  std::memset(p->ai8_probs, 0, 16 * 256 * 4);
  p->ai8_overflow.assign(static_cast<size_t>(p->n_layers), 0);
  p->ai8_warned.assign(static_cast<size_t>(p->n_layers), 0);
  p->ai8_kl.assign(static_cast<size_t>(p->n_layers) * 8 * 64 * 128, 0);
  p->ai8_prof = std::getenv("FLAGOS_S600_AI8_PROF") != nullptr;
  p->ai8_sym_qk = f_qk;
  p->ai8_sym_pv = f_pv;
  p->ai8_sym_sm = f_sm;
  p->ai8_sym_alloc = f_alloc;
  p->ai8_sym_free = f_free;
  p->ai8_sym_flush = f_flush;
  p->ai8_sym_memcpy = f_memcpy;
  p->ai8_qk_perm = static_cast<const uint8_t*>(perm);
  p->ai8_qk2_cmap = static_cast<const int16_t(*)[3]>(cmap);
  p->attn_i8_enabled = true;
  fprintf(stderr,
          "FD_ATTN_I8: enabled layers=%d qk_b=%zuB pv_b=%zuB a_qk=65536 c_qk="
          "196608 a_pv=49152 c_pv=393216 (L<=64 nblk=1, cacheable)\n",
          p->n_layers, nblk_qk, nblk_qk);
}

// One layer of the decode i8 attention path (L<=64, nblk=1): online per-step
// Q scale + NEON 4th (Qlo*Klo) correction term; QK -> scores, softmax, probs
// pack -> PV -> f16 attn.  Writes p->dec_attn; returns false if Q is
// non-finite.
bool FdAttnI8Step(FdPlan* p, int lay, int L, int Lpad, float* /*scores*/,
                  float* /*probs*/, unsigned long long* out_qk_ns,
                  unsigned long long* out_sm_ns, unsigned long long* out_pv_ns) {
  using QkFn = int (*)(void*, int, int, const int8_t*, const int8_t*, float*);
  using PvFn = int (*)(void*, int, int, const int8_t*, const int8_t*, float*);
  using SmFn = int (*)(void*, const void*, void*, void*, int, int, int, int,
                       double*);
  auto fn_qk = reinterpret_cast<QkFn>(p->ai8_sym_qk);
  auto fn_pv = reinterpret_cast<PvFn>(p->ai8_sym_pv);
  auto fn_sm = reinterpret_cast<SmFn>(p->ai8_sym_sm);
  const auto now = [] { return std::chrono::steady_clock::now(); };
  auto since = [](std::chrono::steady_clock::time_point a,
                  std::chrono::steady_clock::time_point b) {
    return static_cast<unsigned long long>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
  };
  const bool prof = p->ai8_prof;
  const float sK = p->ai8_sK[lay], sV = p->ai8_sV[lay];
  auto* a_qk = static_cast<int8_t*>(p->ai8_a_qk);
  auto* c_qk = reinterpret_cast<float*>(p->ai8_c_qk);
  auto* a_pv = static_cast<int8_t*>(p->ai8_a_pv);
  auto* c_pv = reinterpret_cast<float*>(p->ai8_c_pv);
  auto* scores = reinterpret_cast<float*>(p->ai8_scores);
  auto* probs = reinterpret_cast<float*>(p->ai8_probs);
  const auto* b_qk = reinterpret_cast<const int8_t*>(p->ai8_qk_b) +
                     static_cast<size_t>(lay) * 131072;
  const auto* b_pv = reinterpret_cast<const int8_t*>(p->ai8_pv_b) +
                     static_cast<size_t>(lay) * 131072;
  // 0) online Q scale: amax over qn[2048] (per step/layer, no overflow)
  const auto tq0 = now();
  uint16_t qhost[2048];
  std::memcpy(qhost, p->qn.const_data_ptr(), 4096);
  if (prof) p->ai8p_step[3] += since(tq0, now());
  const auto tq1 = prof ? now() : std::chrono::steady_clock::time_point{};
  const uint16_t* qh = qhost;
  float qamax = 0.0f;
  for (int i = 0; i < 2048; ++i) {
    const float qx = FdH2F(qh[i]);
    if (std::isnan(qx) || std::isinf(qx)) return false;
    if (std::fabs(qx) > qamax) qamax = std::fabs(qx);
  }
  const float sQ = qamax > 0.0f ? qamax / 32512.0f : 1.0f;
  const float inv_sQ = 1.0f / sQ;
  // 1) Q: quantize qn [16,128] -> a_qk [2][16][M=16][128] (head order p).
  //    Only row m=0 of each slot is written (rows 1..15 stay zero).
  for (int h = 0; h < 16; ++h) {
    const int slot = p->ai8_qk_perm[h];
    uint8_t* hirow = reinterpret_cast<uint8_t*>(a_qk) +
                     static_cast<size_t>(slot) * 2048;
    uint8_t* lorow = reinterpret_cast<uint8_t*>(a_qk) +
                     static_cast<size_t>(16 + slot) * 2048;
    for (int d = 0; d < 128; ++d) {
      int hi, lo;
      FdQ2Pre(FdH2F(qh[h * 128 + d]), sQ, inv_sQ, &hi, &lo);
      hirow[d] = static_cast<uint8_t>(static_cast<int8_t>(hi));
      lorow[d] = static_cast<uint8_t>(static_cast<int8_t>(lo));
    }
  }
  FdAi8Clean(p, a_qk, 65536);
  if (prof) p->ai8p_step[4] += since(tq1, now());
  // 2) QK i8 kernel (M=16, row 0 valid)
  const auto t1 = now();
  {
    std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
    const int rc = fn_qk(RuntimeContext(), 16, 1, a_qk, b_qk, c_qk);
    TORCH_CHECK(rc == 0, "fd attn_i8: qk kernel failed (rc=", rc, ")");
  }
  const auto t1b = now();
  if (prof) p->ai8p_step[5] += since(t1, t1b);
  FdAi8Inval(p, c_qk, 196608);
  // 3) combine QK -> scores [16,Lpad] f32, with Qlo*Klo correction term
  const int8_t* kl_base =
      p->ai8_kl.data() + static_cast<size_t>(lay) * 8 * 64 * 128;
  for (int h = 0; h < 16; ++h) {
    const int s0 = p->ai8_qk2_cmap[h][0], s1 = p->ai8_qk2_cmap[h][1],
              s2 = p->ai8_qk2_cmap[h][2];
    const float* cb0 = c_qk + static_cast<size_t>(s0) * 16 * 64;
    const float* cb1 = c_qk + static_cast<size_t>(s1) * 16 * 64;
    const float* cb2 = c_qk + static_cast<size_t>(s2) * 16 * 64;
    const int slot = p->ai8_qk_perm[h];
    const int8_t* ql = reinterpret_cast<const int8_t*>(a_qk) +
                       static_cast<size_t>(16 + slot) * 2048;
    const int g = h >> 1;
    float* sc = scores + static_cast<size_t>(h) * Lpad;
    const int8_t* kl_g = kl_base + static_cast<size_t>(g) * 64 * 128;
    for (int n = 0; n < L; ++n) {
      const double o0 = cb0[n], o1 = cb1[n], o2 = cb2[n];
      const int32_t ll = FdDotI8_128(ql, kl_g + static_cast<size_t>(n) * 128);
      sc[n] = static_cast<float>(
          (65536.0 * o0 + 256.0 * (o1 + o2) + static_cast<double>(ll)) *
          (sQ * sK * p->scale));
    }
  }
  FdAi8Clean(p, scores, static_cast<size_t>(16) * Lpad * sizeof(float));
  const auto t2 = now();
  if (prof) p->ai8p_step[6] += since(t1b, t2);
  // 4) softmax (existing own T=1 H=16 heads task)
  {
    std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
    const int rc = fn_sm(RuntimeContext(), scores, probs,
                         p->pf_sm_param.data_ptr<float>(), 1, 16, L, L - 1,
                         nullptr);
    TORCH_CHECK(rc == 0, "fd attn_i8: heads softmax failed (rc=", rc,
                ") L=", L);
  }
  FdAi8Inval(p, probs, static_cast<size_t>(16) * Lpad * sizeof(float));
  const auto t3 = now();
  if (prof) p->ai8p_step[7] += since(t2, t3);
  // 5) probs 2-term per-row + pack a_pv [48][16][64] (rows >= L zero).
  //    Only row m=0 of each slot is written; rows m=1..15 stay zero.
  float pscale[16];
  for (int h = 0; h < 16; ++h) {
    const float* pr = probs + static_cast<size_t>(h) * Lpad;
    float pmax = 0.0f;
    for (int n = 0; n < L; ++n) {
      if (pr[n] > pmax) pmax = pr[n];
    }
    const float srow = pmax > 0.0f ? pmax / 32512.0f : 1.0f;
    const float inv_srow = 1.0f / srow;
    pscale[h] = srow;
    uint8_t hirow[64] = {0};
    uint8_t lorow[64] = {0};
    for (int n = 0; n < L; ++n) {
      int hi, lo;
      FdQ2Pre(pr[n], srow, inv_srow, &hi, &lo);
      hirow[n] = static_cast<uint8_t>(static_cast<int8_t>(hi));
      lorow[n] = static_cast<uint8_t>(static_cast<int8_t>(lo));
    }
    uint8_t* dst = reinterpret_cast<uint8_t*>(a_pv);
    std::memcpy(dst + static_cast<size_t>(3 * h + 0) * 1024, hirow, 64);
    std::memcpy(dst + static_cast<size_t>(3 * h + 1) * 1024, hirow, 64);
    std::memcpy(dst + static_cast<size_t>(3 * h + 2) * 1024, lorow, 64);
  }
  FdAi8Clean(p, a_pv, 49152);
  const auto t4 = now();
  if (prof) p->ai8p_step[8] += since(t3, t4);
  // 6) PV i8 kernel
  {
    std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
    const int rc = fn_pv(RuntimeContext(), 16, 1, a_pv, b_pv, c_pv);
    TORCH_CHECK(rc == 0, "fd attn_i8: pv kernel failed (rc=", rc, ")");
  }
  const auto t4b = now();
  if (prof) p->ai8p_step[9] += since(t4, t4b);
  FdAi8Inval(p, c_pv, 393216);
  // 7) combine PV -> f16 attn out [16,128] (cacheable dst, then copy)
  uint16_t* out = reinterpret_cast<uint16_t*>(p->ai8_attn);
  for (int h = 0; h < 16; ++h) {
    const float* c0 = c_pv + static_cast<size_t>(3 * h + 0) * 16 * 128;
    const float* c1 = c_pv + static_cast<size_t>(3 * h + 1) * 16 * 128;
    const float* c2 = c_pv + static_cast<size_t>(3 * h + 2) * 16 * 128;
    const float ps = pscale[h] * sV;
    for (int d = 0; d < 128; ++d) {
      const double acc = 65536.0 * c0[d] + 256.0 * (c1[d] + c2[d]);
      out[h * 128 + d] = FdF2H(static_cast<float>(acc * ps));
    }
  }
  FdAi8Clean(p, p->ai8_attn, 4096);
  const auto t5 = now();
  std::memcpy(p->dec_attn.data_ptr(), p->ai8_attn, 4096);
  const auto t6 = now();
  if (prof) {
    p->ai8p_step[10] += since(t4b, t5);
    p->ai8p_step[11] += since(t5, t6);
  }
  *out_qk_ns += since(tq0, t2);
  *out_sm_ns += since(t2, t3);
  *out_pv_ns += since(t3, t6);
  return true;
}
}  // namespace

FdPlan* FdCreate(std::vector<at::Tensor> const& flat,
                 std::vector<std::vector<at::Tensor>> const& qtab,
                 std::vector<std::vector<at::Tensor>> const& ktab,
                 int n_layers, int n_heads, int n_kv, int head_dim, int hidden,
                 int inter, int vocab, int max_seq, double eps, double scale,
                 int cores) {
  const int expected = 3 + n_layers * 11 + 2;
  TORCH_CHECK(static_cast<int>(flat.size()) == expected,
              "fd create: expected ", expected, " tensors, got ", flat.size());
  auto* p = new FdPlan();
  p->n_layers = n_layers; p->n_heads = n_heads; p->n_kv = n_kv;
  p->head_dim = head_dim; p->hidden = hidden; p->inter = inter;
  p->vocab = vocab; p->max_seq = max_seq; p->n_rep = n_heads / n_kv;
  p->cores = cores; p->eps = static_cast<float>(eps);
  p->scale = static_cast<float>(scale);
  const char* super_dir_env = std::getenv("FLAGOS_S600_SUPER_DIR");
  const char* super_on_env = std::getenv("FLAGOS_S600_SUPER");
  const char* super_smoke_env = std::getenv("FLAGOS_S600_SUPER_SMOKE");
  const bool want_super = super_dir_env != nullptr && super_dir_env[0] != '\0' &&
                          !(super_on_env != nullptr &&
                            std::strcmp(super_on_env, "0") == 0);
  const bool super_smoke = super_smoke_env != nullptr &&
                           std::strcmp(super_smoke_env, "0") != 0;
  const char* super_run_env = std::getenv("FLAGOS_S600_SUPER_RUN");
  const bool super_run = super_run_env != nullptr &&
                         std::strcmp(super_run_env, "0") != 0;
  const char* super_dump_env = std::getenv("FLAGOS_S600_SUPER_DUMP");
  if (super_dump_env != nullptr && super_dump_env[0] != '\0') {
    p->super_dump_dir = super_dump_env;
    const char* dpos = std::getenv("FLAGOS_S600_SUPER_DUMP_POS");
    if (dpos != nullptr) p->super_dump_pos = std::atoi(dpos);
  }
  p->embed_w = flat[0]; p->lm_head_w = flat[1]; p->final_norm_w = flat[2];
  int idx = 3;
  p->layers.resize(n_layers);
  for (int l = 0; l < n_layers; ++l) {
    auto& L = p->layers[l];
    L.q = flat[idx++]; L.k = flat[idx++]; L.v = flat[idx++];
    L.o = flat[idx++]; L.gate = flat[idx++]; L.up = flat[idx++];
    L.down = flat[idx++]; L.input_norm = flat[idx++];
    L.post_norm = flat[idx++]; L.q_norm = flat[idx++]; L.k_norm = flat[idx++];
  }
  p->kv_k = flat[idx++]; p->kv_v = flat[idx++];
  p->qtab = qtab; p->ktab = ktab;
  TORCH_CHECK(static_cast<int>(p->qtab.size()) == n_layers &&
                  static_cast<int>(p->ktab.size()) == n_layers,
              "fd create: table layer count");
  auto opt = p->embed_w.options();
  auto mk = [&](std::initializer_list<int64_t> sz) {
    return at::empty(sz, opt);
  };
  {
    const char* kvenv = std::getenv("FLAGOS_S600_KV_LAYOUT");
    p->kv8 = !(kvenv != nullptr && std::strcmp(kvenv, "16") == 0);
    if (p->kv8) {
      TORCH_CHECK(p->kv_k.dim() == 4 && p->kv_k.size(0) == n_layers &&
                      p->kv_k.size(1) == max_seq && p->kv_k.size(2) == n_kv &&
                      p->kv_k.size(3) == head_dim &&
                      p->kv_v.sizes() == p->kv_k.sizes() &&
                      p->kv_k.is_contiguous() && p->kv_v.is_contiguous(),
                  "fd create: kv8 expects KV [n_layers,max_seq,n_kv,head_dim]");
      auto optf = opt.dtype(at::kFloat);
      p->pf_sm_param = at::empty({32768}, optf);
      int64_t cap = 256;
      while (cap < max_seq) cap <<= 1;
      p->pf_lpad = static_cast<int>(cap);
      // Decode device attention needs [16, Lpad] scores/probs with
      // Lpad = heads_lpad(1,16,dec_L) <= next_pow2(max(256,max_seq)).
      p->dec_scores = at::zeros({16 * cap}, optf);
      p->dec_probs = at::empty({16 * cap}, optf);
      p->dec_attn = at::empty({n_heads * head_dim}, opt);
      // scores are zero-initialised so the softmax kernels never see NaN in
      // the padded tail columns that QK leaves untouched.
      p->pf_scores = at::zeros({16 * 16 * cap}, optf);
      p->pf_probs = at::empty({16 * 16 * cap}, optf);
    }
  }
  p->hidden_a = mk({1, 1, hidden}); p->hidden_b = mk({1, 1, hidden});
  p->norm = mk({1, 1, hidden});
  p->q = mk({1, n_heads, 1, head_dim}); p->k = mk({1, n_kv, 1, head_dim});
  p->v = mk({1, n_kv, 1, head_dim});
  p->qn = mk({1, n_heads, 1, head_dim}); p->kn = mk({1, n_kv, 1, head_dim});
  p->attn = mk({1, 1, n_heads * head_dim}); p->proj = mk({1, 1, hidden});
  p->silu_pad = SiluPadElems(inter);
  if (p->silu_pad <= 0) p->silu_pad = inter;
  p->gate = mk({1, 1, p->silu_pad}); p->up = mk({1, 1, p->silu_pad});
  p->mlp = mk({1, 1, p->silu_pad}); p->logits = mk({1, 1, vocab});
  p->state = mk({2 * hidden});
  p->scratch = mk({2 * hidden});
  p->state_h = p->state.narrow(0, 0, hidden).view({1, 1, hidden});
  p->state_n = p->state.narrow(0, hidden, hidden).view({1, 1, hidden});
  p->scratch_n = p->scratch.narrow(0, hidden, hidden).view({1, 1, hidden});
  // Prefill static buffers (chunk T=16; M=16 TAE; last-token lm_head).
  const int64_t T = 16;
  p->pf_hidden = at::empty({T, hidden}, opt);
  p->pf_hidden2 = at::empty({T, hidden}, opt);
  p->pf_zero = at::zeros({T, hidden}, opt);
  p->pf_norm = at::empty({T, hidden}, opt);
  p->pf_q = at::empty({T, n_heads * head_dim}, opt);
  p->pf_qn = at::empty({T, n_heads * head_dim}, opt);
  p->pf_k = at::empty({T, n_kv * head_dim}, opt);
  p->pf_kn = at::empty({T, n_kv * head_dim}, opt);
  p->pf_v = at::empty({T, n_kv * head_dim}, opt);
  p->pf_attn = at::empty({T, n_heads * head_dim}, opt);
  p->pf_proj = at::empty({T, hidden}, opt);
  {
    // Padded flat buffers for the OwnSiluRaw fast path (decode uses the
    // same kernel with n=inter).  For inter=3072, 16*inter=49152 is already
    // the largest silu bucket, so pad == 16*inter and the TAE [16,inter]
    // views cover the whole buffer.
    const int n16 = static_cast<int>(T * inter);
    int pad16 = SiluPadElems(n16);
    if (pad16 <= 0 || pad16 < n16) pad16 = n16;
    p->pf_silu_raw = (n16 <= 49152 && pad16 >= n16);
    p->pf_gate_pad = at::empty({pad16}, opt);
    p->pf_up_pad = at::empty({pad16}, opt);
    p->pf_mlp_pad = at::empty({pad16}, opt);
    p->pf_gate = p->pf_gate_pad.narrow(0, 0, n16).view({T, inter});
    p->pf_up = p->pf_up_pad.narrow(0, 0, n16).view({T, inter});
    p->pf_mlp = p->pf_mlp_pad.narrow(0, 0, n16).view({T, inter});
  }
  p->pf_logits = at::empty({1, 1, vocab}, opt);
  p->pf_qtab = at::empty({T * n_heads * head_dim}, opt);
  p->pf_ktab = at::empty({T * n_kv * head_dim}, opt);
  // Prefill rows=16 separate-pointer add_rmsnorm: create the kernel state and
  // one [16,1024] repeated-weight buffer per norm site (input/post per layer
  // plus the final norm).  FLAGOS_S600_OWN_ADDRMS=0 keeps the packed
  // OwnAddRmsnormOut fallback.
  {
    const char* adenv = std::getenv("FLAGOS_S600_OWN_ADDRMS");
    const bool want_sep = adenv == nullptr || std::strcmp(adenv, "0") != 0;
    if (want_sep && LibraryHandle() != nullptr) {
      using CreateFn = int (*)(void*, int, void**);
      auto create = reinterpret_cast<CreateFn>(
          dlsym(LibraryHandle(), "s600_own_add_rmsnorm_sep_create"));
      if (create != nullptr) {
        std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
        void* st = nullptr;
        if (create(RuntimeContext(), 16, &st) == 0 && st != nullptr) {
          p->pf_sep16 = st;
        }
      }
    }
    if (p->pf_sep16 != nullptr) {
      TORCH_CHECK(hidden == 1024, "fd create: sep add_rmsnorm expects hidden=1024");
      auto mk_rep = [&](const at::Tensor& w) {
        TORCH_CHECK(w.scalar_type() == at::kHalf && w.is_contiguous() &&
                        w.numel() == hidden,
                    "fd create: bad norm weight for sep add_rmsnorm");
        at::Tensor r = at::empty({16, hidden}, opt);
        auto* dst = static_cast<uint8_t*>(r.data_ptr());
        const auto* src = static_cast<const uint8_t*>(w.const_data_ptr());
        const size_t row = static_cast<size_t>(hidden) * sizeof(uint16_t);
        for (int i = 0; i < 16; ++i) std::memcpy(dst + i * row, src, row);
        return r;
      };
      p->pf_wrep16.resize(2 * n_layers + 1);
      for (int l = 0; l < n_layers; ++l) {
        p->pf_wrep16[2 * l] = mk_rep(p->layers[l].input_norm);
        p->pf_wrep16[2 * l + 1] = mk_rep(p->layers[l].post_norm);
      }
      p->pf_wrep16[2 * n_layers] = mk_rep(p->final_norm_w);
    }
  }
  if (LibraryHandle() != nullptr) {
    using CreateFn = int (*)(void*, void**);
    auto create = reinterpret_cast<CreateFn>(
        dlsym(LibraryHandle(), "s600_own_embed_create"));
    if (create != nullptr) {
      void* st = nullptr;
      if (create(RuntimeContext(), &st) == 0) p->embed_state = st;
    }
    // isa2 device argmax state (f16 logits -> int32 token, 4-byte host read).
    // env FLAGOS_S600_OWN_ARGMAX=0 keeps the host argmax fallback.
    const char* argenv = std::getenv("FLAGOS_S600_OWN_ARGMAX");
    if (argenv == nullptr || std::strcmp(argenv, "0") != 0) {
      using ArgCreateFn = int (*)(void*, int, void**);
      auto argcreate = reinterpret_cast<ArgCreateFn>(
          dlsym(LibraryHandle(), "s600_own_argmax_create"));
      if (argcreate != nullptr) {
        std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
        void* st = nullptr;
        if (argcreate(RuntimeContext(), vocab, &st) == 0 && st != nullptr) {
          p->argmax_state = st;
        }
      }
    }
  }
  // Multi-core prefill attention: borrow the core-bound contexts already
  // opened by TAE batch (FLAGOS_S600_PF_ATTN_CORES, default 4; 1 = legacy
  // single-core).  Needs both _multi_pad symbols in the loaded library.
  {
    const char* cenv = std::getenv("FLAGOS_S600_PF_ATTN_CORES");
    int want = 4;
    if (cenv != nullptr) {
      const int v = std::atoi(cenv);
      if (v > 0) want = v;
    }
    if (want > 4) want = 4;
    void* lib = LibraryHandle();
    if (want > 1 && lib != nullptr &&
        dlsym(lib, "s600_tae_bmm_qk_gqa_tm_multi_pad") != nullptr &&
        dlsym(lib, "s600_tae_bmm_pv_gqa_tm_multi_pad") != nullptr) {
      void* ctxs[4] = {nullptr, nullptr, nullptr, nullptr};
      int n = TaeBatchContexts(ctxs, want);
      if (n > want) n = want;
      p->pf_attn_ncores = n;
      for (int i = 0; i < n; ++i) p->pf_attn_ctxs[i] = ctxs[i];
    }
  }
  if (want_super) {
    FdInitSuper(p, super_dir_env, super_smoke);
    p->super_run = super_run;
    if (p->super_task2 && !super_run) {
      fprintf(stderr,
              "FD_SUPER: Task2 ready; set FLAGOS_S600_SUPER_RUN=1 to execute "
              "(currently old path)\n");
    }
  }
  FdInitQkNormSuper(p);
  FdInitAttnI8(p);
  return p;
}

void FdReset(FdPlan* p) {
  if (!p) return;
  p->position = 0;
  if (p->attn_i8_enabled) {
    std::fill(p->ai8_overflow.begin(), p->ai8_overflow.end(), 0);
  }
}
void FdGetStats(FdPlan* p, unsigned long long out[5]) {
  if (!p) return;
  out[0] = p->stat_steps; out[1] = p->stat_total_ns;
  out[2] = p->stat_embed_ns; out[3] = p->stat_kv_ns;
  out[4] = p->stat_argmax_ns;
}
int FdPosition(FdPlan* p) { return p ? p->position : 0; }
void FdDestroy(FdPlan* p) {
  if (!p) return;
  if (p->pf_sep16 != nullptr && LibraryHandle() != nullptr) {
    using DestroyFn = void (*)(void*);
    auto destroy = reinterpret_cast<DestroyFn>(
        dlsym(LibraryHandle(), "s600_own_add_rmsnorm_sep_destroy"));
    if (destroy != nullptr) destroy(p->pf_sep16);
    p->pf_sep16 = nullptr;
  }
  if (p->embed_state != nullptr && LibraryHandle() != nullptr) {
    using DestroyFn = void (*)(void*);
    auto destroy = reinterpret_cast<DestroyFn>(
        dlsym(LibraryHandle(), "s600_own_embed_destroy"));
    if (destroy != nullptr) destroy(p->embed_state);
    p->embed_state = nullptr;
  }
  if (p->argmax_state != nullptr && LibraryHandle() != nullptr) {
    using DestroyFn = void (*)(void*);
    auto destroy = reinterpret_cast<DestroyFn>(
        dlsym(LibraryHandle(), "s600_own_argmax_destroy"));
    if (destroy != nullptr) destroy(p->argmax_state);
    p->argmax_state = nullptr;
  }
  if (p->qkn_kern != nullptr) {
    SuperFree(p->qkn_kern);
    p->qkn_kern = nullptr;
  }
  if (p->attn_i8_enabled && p->ai8_sym_free != nullptr) {
    auto fr = reinterpret_cast<Ai8FreeFn>(p->ai8_sym_free);
    auto release = [&](void*& ptr) {
      if (ptr != nullptr) {
        fr(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
        ptr = nullptr;
      }
    };
    release(p->ai8_qk_b);
    release(p->ai8_pv_b);
    release(p->ai8_a_qk);
    release(p->ai8_c_qk);
    release(p->ai8_a_pv);
    release(p->ai8_c_pv);
    release(p->ai8_scores);
    release(p->ai8_probs);
    release(p->ai8_attn);
    p->attn_i8_enabled = false;
  }
  for (auto* k : p->super_owned) SuperFree(k);
  p->super_owned.clear();
  p->super_kerns.clear();
  p->super_shared_internal.clear();
  p->super_layers.clear();
  delete p;
}

int64_t FdDecode(FdPlan* p, const at::Tensor& token_ids) {
  TORCH_CHECK(p != nullptr, "fd decode: null plan");
  std::lock_guard<std::mutex> lock(g_fd_mu);
  const char* senv = std::getenv("FLAGOS_S600_FD_STATS");
  const bool stats = senv != nullptr && std::strcmp(senv, "0") != 0;
  const auto t_all0 = std::chrono::steady_clock::now();
  unsigned long long embed_ns = 0, kv_ns = 0, argmax_ns = 0;
  TORCH_CHECK(p->position >= 0 && p->position < p->max_seq,
              "fd decode: position out of range");
  const auto& first = p->layers[0];
  at::Tensor ids = token_ids.scalar_type() == at::kLong
                       ? token_ids
                       : token_ids.to(at::kLong);
  auto te0 = std::chrono::steady_clock::now();
  bool embedded = false;
  const char* eenv = std::getenv("FLAGOS_S600_OWN_EMBED");
  if (p->embed_state != nullptr && (eenv == nullptr || std::strcmp(eenv, "0") != 0) &&
      (token_ids.scalar_type() == at::kLong || token_ids.scalar_type() == at::kInt) &&
      p->hidden == 1024) {
    using LookupFn = int (*)(void*, const void*, const void*, int, int, int,
                             void*, int, int, double*);
    static LookupFn lookup = reinterpret_cast<LookupFn>(
        dlsym(LibraryHandle(), "s600_own_embedding_lookup"));
    if (lookup != nullptr) {
      double us = 0.0;
      const int i64 = token_ids.scalar_type() == at::kLong ? 1 : 0;
      const int rc = lookup(p->embed_state, p->embed_w.const_data_ptr(),
                            token_ids.const_data_ptr(), 1, i64, 1,
                            p->state_h.data_ptr(), p->hidden, p->vocab, &us);
      embedded = (rc == 0);
    }
  }
  if (!embedded) {
    at::Tensor emb = at::embedding(p->embed_w, ids);
    p->state_h.copy_(emb.view_as(p->state_h));
  }
  TORCH_CHECK(RmsNormOwnExt(p->state_h, first.input_norm, p->state_n, p->hidden, 1),
              "fd decode: initial rmsnorm failed");
  embed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                 std::chrono::steady_clock::now() - te0).count();
  const auto tnow = [] { return std::chrono::steady_clock::now(); };
  unsigned long long mm_ns = 0, qk_ns = 0, sm_ns = 0, pv_ns = 0,
                     nrm_ns = 0, silu_ns = 0, lm_ns = 0, rms_ns = 0,
                     qkn_ns = 0, super_ns = 0, super_dev_ns = 0;
  unsigned long long super_calls = 0;
  unsigned long long qkn_calls = 0, qkn_dev_ns = 0;
  unsigned long long ai8_used = 0, ai8_fb = 0;
  auto lap = [&](unsigned long long& acc,
                 std::chrono::steady_clock::time_point& t) {
    const auto n = tnow();
    acc += static_cast<unsigned long long>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(n - t).count());
    t = n;
  };
  const bool do_dump = !p->super_dump_dir.empty() &&
                       p->position == p->super_dump_pos;
  if (p->ai8_prof) std::memset(p->ai8p_step, 0, sizeof(p->ai8p_step));

  for (int lay = 0; lay < p->n_layers; ++lay) {
    auto& L = p->layers[lay];
    at::Tensor norm = p->state_n;
    auto tm = tnow();
    TaeMmBatchInto({norm, norm, norm}, {L.q, L.k, L.v},
                   {p->q.view({1, -1}), p->k.view({1, -1}), p->v.view({1, -1})},
                   p->cores);
    lap(mm_ns, tm);
    if (p->qkn_enabled) {
      // Fused qk-norm+rope supertask (decode): q/qtab/qn + k/ktab/kn in one
      // s600_run_ext_ex call.  qtab/ktab slices advance with position.
      p->qkn_devs[0] = p->q.data_ptr();
      p->qkn_devs[1] = p->qtab[lay][p->position].data_ptr();
      p->qkn_devs[2] = p->qn.data_ptr();
      p->qkn_devs[3] = p->k.data_ptr();
      p->qkn_devs[4] = p->ktab[lay][p->position].data_ptr();
      p->qkn_devs[5] = p->kn.data_ptr();
      double us = 0.0;
      const int rc = SuperRun(p->qkn_kern, p->qkn_devs.data(), &us);
      qkn_dev_ns += static_cast<unsigned long long>(us * 1000.0);
      ++qkn_calls;
      TORCH_CHECK(rc == 0, "fd decode: qknorm super failed (rc=", rc, ")");
    } else {
      TORCH_CHECK(QkNormRopeExt(p->q, p->qtab[lay][p->position], p->qn,
                                p->n_heads),
                  "fd decode: qknorm q failed");
      TORCH_CHECK(QkNormRopeExt(p->k, p->ktab[lay][p->position], p->kn, p->n_kv),
                  "fd decode: qknorm k failed");
    }
    lap(qkn_ns, tm);
    auto tkv0 = std::chrono::steady_clock::now();
    FdKvWrite(p->kv_k, p->kv_v, p->kn, p->v, p->n_rep, p->n_kv, lay,
              p->position, 1, p->kv8, p);
    kv_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - tkv0).count();
    const int dec_L = p->position + 1;
    at::Tensor attn_out = p->attn;
    if (p->kv8) {
      // 8-head compact token-major KV.  Default: all-device chain
      // qk_tm_dev (scores [16,Lpad] row stride Lpad) -> own T=1 heads
      // softmax (Lpad=heads_lpad(1,16,L)) -> pv_tm_dev (f16 [16,128]);
      // FLAGOS_S600_DEC_ATTN_DEV=0 keeps the old host-QK/PV + at::softmax
      // path.
      void* lib = LibraryHandle();
      TORCH_CHECK(lib != nullptr, "fd decode: libs600ops is not loaded");
      const int64_t layer_off = static_cast<int64_t>(lay) * p->max_seq *
                                p->n_kv * p->head_dim;
      const uint16_t* k_tm =
          reinterpret_cast<const uint16_t*>(p->kv_k.const_data_ptr()) +
          layer_off;
      const uint16_t* v_tm =
          reinterpret_cast<const uint16_t*>(p->kv_v.const_data_ptr()) +
          layer_off;
      float* scores = p->dec_scores.data_ptr<float>();
      float* probs = p->dec_probs.data_ptr<float>();
      auto tq = tnow();
      const char* denv = std::getenv("FLAGOS_S600_DEC_ATTN_DEV");
      const bool want_dev =
          (denv == nullptr || std::strcmp(denv, "0") != 0) &&
          p->dec_attn.defined() && p->n_heads == 16;
      using QkDevFn = int (*)(void*, int, int, const void*, const void*, int,
                              float, float*);
      using PvDevFn = int (*)(void*, int, int, const float*, const void*, int,
                              void*);
      using SmHeadsFn = int (*)(void*, const void*, void*, void*, int, int,
                                int, int, double*);
      using SmLpadFn = int (*)(int, int, int);
      auto qk_dev = want_dev
                        ? reinterpret_cast<QkDevFn>(dlsym(
                              lib, "s600_tae_bmm_f16_qk_tm_dev"))
                        : nullptr;
      auto pv_dev = want_dev
                        ? reinterpret_cast<PvDevFn>(dlsym(
                              lib, "s600_tae_bmm_f16_pv_tm_dev"))
                        : nullptr;
      auto sm_heads = want_dev
                          ? reinterpret_cast<SmHeadsFn>(dlsym(
                                lib, "s600_own_softmax_heads_run"))
                          : nullptr;
      auto sm_lpad = want_dev
                         ? reinterpret_cast<SmLpadFn>(dlsym(
                               lib, "s600_own_softmax_heads_lpad"))
                         : nullptr;
      int dev_lpad = 0;
      if (qk_dev && pv_dev && sm_heads && sm_lpad) {
        dev_lpad = sm_lpad(1, 16, dec_L);
        if (dev_lpad < dec_L ||
            16LL * dev_lpad > p->dec_scores.numel()) {
          dev_lpad = 0;
        }
      }
      bool used_i8 = false;
      if (p->attn_i8_enabled && dev_lpad > 0 && dec_L <= 64 &&
          p->n_heads == 16 && p->n_kv == 8 && !p->ai8_overflow[lay]) {
        used_i8 = FdAttnI8Step(p, lay, dec_L, dev_lpad, scores, probs, &qk_ns,
                               &sm_ns, &pv_ns);
      }
      if (used_i8) {
        attn_out = p->dec_attn;
        if (p->attn_i8_enabled) ++ai8_used;
      } else if (dev_lpad > 0) {
        if (p->attn_i8_enabled) ++ai8_fb;
        {
          std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
          const int rc = qk_dev(RuntimeContext(), dec_L, dev_lpad,
                                p->qn.const_data_ptr(), k_tm, p->n_kv,
                                p->scale, scores);
          TORCH_CHECK(rc == 0, "fd decode: qk_tm_dev failed (rc=", rc,
                      ") L=", dec_L, " Lpad=", dev_lpad);
        }
        lap(qk_ns, tq);
        {
          std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
          const int rc = sm_heads(RuntimeContext(), scores, probs,
                                  p->pf_sm_param.data_ptr<float>(), 1, 16,
                                  dec_L, dec_L - 1, nullptr);
          TORCH_CHECK(rc == 0, "fd decode: heads softmax failed (rc=", rc,
                      ") L=", dec_L, " Lpad=", dev_lpad);
        }
        lap(sm_ns, tq);
        {
          std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
          const int rc = pv_dev(RuntimeContext(), dec_L, dev_lpad, probs,
                                v_tm, p->n_kv, p->dec_attn.data_ptr());
          TORCH_CHECK(rc == 0, "fd decode: pv_tm_dev failed (rc=", rc,
                      ") L=", dec_L, " Lpad=", dev_lpad);
        }
        lap(pv_ns, tq);
        attn_out = p->dec_attn;
      } else {
        if (p->attn_i8_enabled) ++ai8_fb;
        using QkFn = int (*)(void*, int, const void*, const void*, int, float,
                             void*);
        using PvFn = int (*)(void*, int, const void*, const void*, int, void*);
        auto qk = reinterpret_cast<QkFn>(
            dlsym(lib, "s600_tae_bmm_f16_qk_tm"));
        auto pv = reinterpret_cast<PvFn>(
            dlsym(lib, "s600_tae_bmm_f16_pv_tm"));
        TORCH_CHECK(qk != nullptr && pv != nullptr,
                    "fd decode: missing s600_tae_bmm_f16_{qk,pv}_tm");
        {
          std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
          const int rc = qk(RuntimeContext(), dec_L, p->qn.const_data_ptr(),
                            k_tm, p->n_kv, p->scale, scores);
          TORCH_CHECK(rc == 0, "fd decode: qk_tm failed (rc=", rc,
                      ") L=", dec_L);
        }
        lap(qk_ns, tq);
        at::Tensor sc = p->dec_scores.narrow(0, 0, 16 * dec_L).view({16, dec_L});
        at::Tensor pr = p->dec_probs.narrow(0, 0, 16 * dec_L).view({16, dec_L});
        at::_softmax_out(pr, sc, -1, false);
        lap(sm_ns, tq);
        {
          std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
          const int rc = pv(RuntimeContext(), dec_L, probs, v_tm, p->n_kv,
                            p->attn.data_ptr());
          TORCH_CHECK(rc == 0, "fd decode: pv_tm failed (rc=", rc,
                      ") L=", dec_L);
        }
        lap(pv_ns, tq);
      }
    } else {
      auto tq = tnow();
      TaeAttnF16(p->qn, p->kv_k.select(0, lay), p->kv_v.select(0, lay),
                 p->attn, dec_L, p->n_kv, 2LL * p->max_seq * p->head_dim,
                 p->scale);
      lap(qk_ns, tq);
    }
    if (p->kv8 && lay == 0 && p->position == 8) {
      if (const char* ad = std::getenv("FLAGOS_S600_AI8_DUMP"); ad != nullptr) {
        auto wr = [&](const char* nm, const void* ptr, size_t n) {
          const std::string path = std::string(ad) + "/" + nm;
          FILE* f = std::fopen(path.c_str(), "wb");
          if (f != nullptr) { std::fwrite(ptr, 1, n, f); std::fclose(f); }
        };
        const int dl = 256;
        wr("scores_l0.bin", p->dec_scores.data_ptr(), 16ull * dl * 4);
        wr("probs_l0.bin", p->dec_probs.data_ptr(), 16ull * dl * 4);
        wr("attn_l0.bin", attn_out.const_data_ptr(), 16ull * 128 * 2);
        const float* sc = p->dec_scores.data_ptr<float>();
        const float* pr = p->dec_probs.data_ptr<float>();
        fprintf(stderr, "FD_AI8_DUMP lay0 i8=%d s[0..3]=%.5g %.5g %.5g %.5g p[0..3]=%.5g %.5g %.5g %.5g\n",
                (p->attn_i8_enabled && !p->ai8_overflow[lay]) ? 1 : 0,
                sc[0], sc[1], sc[2], sc[3], pr[0], pr[1], pr[2], pr[3]);
      }
    }
    // Supertask smoke test: run layer 0's prebuilt task once, print timing,
    // and keep the legacy path unchanged (tokens stay correct).
    if (p->super_smoke && lay == 0 && !p->super_smoke_done &&
        !p->super_layers.empty()) {
      p->super_smoke_done = true;
      auto& sl = p->super_layers[0];
      double us = 0.0;
      const auto ts0 = tnow();
      const int rc = SuperRun(sl.kern, sl.devs.data(), &us);
      const auto ts1 = tnow();
      const double wall_ms =
          std::chrono::duration<double, std::milli>(ts1 - ts0).count();
      fprintf(stderr,
              "FD_SUPER_SMOKE lay=0 rc=%d dev_ms=%.3f wall_ms=%.3f slots=%d\n",
              rc, us / 1000.0, wall_ms, SuperSlotCount(sl.kern));
    }
    if (do_dump && lay == 0) {
      FdDumpTensor(attn_out, FdJoin(p->super_dump_dir, "lay0_attn.bin"));
      FdDumpTensor(p->state, FdJoin(p->super_dump_dir, "lay0_state_in.bin"));
      FdDumpTensor(p->q, FdJoin(p->super_dump_dir, "lay0_q.bin"));
      FdDumpTensor(p->k, FdJoin(p->super_dump_dir, "lay0_k.bin"));
      FdDumpTensor(p->qn, FdJoin(p->super_dump_dir, "lay0_qn.bin"));
      FdDumpTensor(p->kn, FdJoin(p->super_dump_dir, "lay0_kn.bin"));
      FdDumpTensor(p->qtab[0][p->position],
                   FdJoin(p->super_dump_dir, "lay0_qtab.bin"));
      FdDumpTensor(p->ktab[0][p->position],
                   FdJoin(p->super_dump_dir, "lay0_ktab.bin"));
      fprintf(stderr,
              "FD_SUPER_DUMP lay=0 pos=%d attn=%p attn_bytes=%ld state=%p "
              "state_bytes=%ld mode=%s\n",
              p->position, attn_out.data_ptr(),
              static_cast<long>(attn_out.nbytes()), p->state.data_ptr(),
              static_cast<long>(p->state.nbytes()),
              (p->super_run && p->super_task2) ? "super" : "old");
    }
    // Task2 (env-gated): replace O + post norm + gate/up + silu + down + next
    // norm with one supertask; state=[x|h_norm] is updated in place to
    // [x2|h_next].
    bool used_super = false;
    if (p->super_run && !p->super_layers.empty()) {
      const int si = p->super_share_one ? 0 : lay;
      if (si >= 0 && si < static_cast<int>(p->super_layers.size())) {
        auto& sl = p->super_layers[si];
        if (sl.task2) {
          const auto ts0 = tnow();
          if (std::getenv("FLAGOS_S600_SUPER_DEBUG") != nullptr &&
              p->position == p->super_dump_pos && lay == 0) {
            fprintf(stderr, "FD_SUPER_PTR dyn attn=%p x=%p h=%p post=%p next=%p\n",
                    attn_out.data_ptr(), p->state.data_ptr(),
                    reinterpret_cast<uint8_t*>(p->state.data_ptr()) +
                        static_cast<int64_t>(p->hidden) * 2,
                    sl.devs[sl.slot_post_ln], sl.devs[sl.slot_next_ln]);
          }
          uint8_t* st = reinterpret_cast<uint8_t*>(p->state.data_ptr());
          sl.devs[sl.slot_x] = st;
          sl.devs[sl.slot_h] = st + static_cast<int64_t>(p->hidden) * 2;
          sl.devs[sl.slot_attn] = attn_out.data_ptr();
          double us = 0.0;
          const int rc = SuperRun(sl.kern, sl.devs.data(), &us);
          TORCH_CHECK(rc == 0, "fd decode: super Task2 failed (rc=", rc,
                      ") layer=", lay);
          super_ns += static_cast<unsigned long long>(
                          std::chrono::duration_cast<std::chrono::nanoseconds>(
                              tnow() - ts0)
                              .count());
          super_dev_ns += static_cast<unsigned long long>(us * 1000.0);
          ++super_calls;
          used_super = true;
        }
      }
    }
    if (used_super) {
      // state[0..2047] already holds [x2 | h_next] from the Task2 kernel.
    } else {
    // o_proj writes x directly into the second half of state (norm no longer
    // needed).  add_rmsnorm is commutative, so state=[h|x_o] is fed as packed
    // input and scratch becomes [h+y_norm].
    tm = tnow();
    TaeMmBatchInto({attn_out.view({1, -1})}, {L.o},
                   {p->state_n.view({1, -1})}, p->cores);
    lap(mm_ns, tm);
    TORCH_CHECK(OwnAddRmsnormRaw(p->state, L.post_norm, p->scratch, 1),
                "fd decode: post add_rmsnorm raw failed");
    lap(rms_ns, tm);
    at::Tensor norm2 = p->scratch_n;
    at::Tensor gate_out = p->gate.narrow(2, 0, p->inter).view({1, -1});
    at::Tensor up_out = p->up.narrow(2, 0, p->inter).view({1, -1});
    TaeMmBatchInto({norm2, norm2}, {L.gate, L.up}, {gate_out, up_out},
                   p->cores);
    lap(mm_ns, tm);
    TORCH_CHECK(OwnSiluRaw(p->gate, p->up, p->mlp, p->inter),
                "fd decode: silu_raw failed");
    lap(silu_ns, tm);
    at::Tensor mlp_in = p->mlp.narrow(2, 0, p->inter).view({1, -1});
    // down_proj overwrites scratch's norm half -> scratch=[h|x_down].
    TaeMmBatchInto({mlp_in}, {L.down}, {p->scratch_n.view({1, -1})},
                   p->cores);
    lap(mm_ns, tm);
    at::Tensor nw = (lay + 1 < p->n_layers)
                        ? p->layers[lay + 1].input_norm
                        : p->final_norm_w;
    TORCH_CHECK(OwnAddRmsnormRaw(p->scratch, nw, p->state, 1),
                "fd decode: next add_rmsnorm raw failed");
    lap(rms_ns, tm);
    }
    if (do_dump && lay == 0) {
      FdDumpTensor(p->state, FdJoin(p->super_dump_dir,
                                    used_super ? "lay0_state_out_super.bin"
                                               : "lay0_state_out_old.bin"));
    }
    if (do_dump && lay < 32) {
      char nb[32];
      std::snprintf(nb, sizeof(nb), "lay%02d_state.bin", lay);
      FdDumpTensor(p->state, FdJoin(p->super_dump_dir, nb));
    }
  }
  auto tlm = tnow();
  TaeMmBatchInto({p->state_n}, {p->lm_head_w}, {p->logits.view({1, -1})},
                 p->cores);
  lap(lm_ns, tlm);
  if (do_dump) {
    FdDumpTensor(p->logits, FdJoin(p->super_dump_dir, "logits.bin"));
  }
  auto ta0 = std::chrono::steady_clock::now();
  int64_t tok = -1;
  bool arg_ok = false;
  if (p->argmax_state != nullptr) {
    int32_t tok32 = -1;
    arg_ok = FdOwnArgmax(p->argmax_state, p->logits, p->vocab, &tok32);
    if (arg_ok) tok = static_cast<int64_t>(tok32);
  }
  if (!arg_ok) {
    at::Tensor lc = p->logits.to(at::kFloat);
    tok = lc.argmax(-1).cpu().item<int64_t>();
  }
  argmax_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - ta0).count();
  if (stats) {
    p->stat_steps++;
    p->stat_total_ns += static_cast<unsigned long long>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(tnow() - t_all0)
            .count());
    p->stat_embed_ns += embed_ns; p->stat_kv_ns += kv_ns;
    p->stat_argmax_ns += argmax_ns;
    p->dec_mm_ns += mm_ns; p->dec_qk_ns += qk_ns; p->dec_sm_ns += sm_ns;
    p->dec_pv_ns += pv_ns; p->dec_silu_ns += silu_ns;
    p->dec_lm_ns += lm_ns;
    p->dec_rms_ns += rms_ns; p->dec_qkn_ns += qkn_ns;
    p->dec_super_ns += super_ns;
    p->dec_super_dev_ns += super_dev_ns;
    p->dec_super_calls += super_calls;
    p->dec_ai8_used += ai8_used;
    p->dec_ai8_fb += ai8_fb;
    p->dec_qkn_calls += qkn_calls;
    p->dec_qkn_dev_ns += qkn_dev_ns;
    const char* dsenv = std::getenv("FLAGOS_S600_FD_SPLIT");
    if (dsenv != nullptr && std::strcmp(dsenv, "0") != 0) {
      fprintf(stderr,
              "FD_DEC_SPLIT mm=%.2f qk=%.2f sm=%.2f pv=%.2f rms=%.2f "
              "qkn=%.2f silu=%.2f lm=%.2f kv=%.2f embed=%.2f argmax=%.2f "
              "sup=%.2f sup_dev=%.2f sup_host=%.2f sup_calls=%llu "
              "qkn_dev=%.2f qkn_calls=%llu ai8=%llu/%llu "
              "total=%.2f\n",
              mm_ns / 1e6, qk_ns / 1e6, sm_ns / 1e6, pv_ns / 1e6,
              rms_ns / 1e6, qkn_ns / 1e6, silu_ns / 1e6, lm_ns / 1e6,
              kv_ns / 1e6, embed_ns / 1e6, argmax_ns / 1e6,
              super_ns / 1e6, super_dev_ns / 1e6,
              (super_ns > super_dev_ns
                   ? static_cast<double>(super_ns - super_dev_ns) / 1e6
                   : 0.0),
              super_calls,
              qkn_dev_ns / 1e6,
              qkn_calls,
              ai8_used, ai8_used + ai8_fb,
              static_cast<double>(p->stat_total_ns) /
                  static_cast<double>(p->stat_steps) / 1e6);
      if (p->ai8_prof) {
        fprintf(stderr,
                "FD_AI8P kv_cp=%.2f kv_q=%.2f kv_cln=%.2f q_cp=%.2f q_q=%.2f "
                "qk_ker=%.2f qk_cmb=%.2f sm=%.2f pv_pk=%.2f pv_ker=%.2f "
                "pv_cmb=%.2f out_cp=%.2f\n",
                p->ai8p_step[0] / 1e6, p->ai8p_step[1] / 1e6,
                p->ai8p_step[2] / 1e6, p->ai8p_step[3] / 1e6,
                p->ai8p_step[4] / 1e6, p->ai8p_step[5] / 1e6,
                p->ai8p_step[6] / 1e6, p->ai8p_step[7] / 1e6,
                p->ai8p_step[8] / 1e6, p->ai8p_step[9] / 1e6,
                p->ai8p_step[10] / 1e6, p->ai8p_step[11] / 1e6);
      }
    }
  }
  p->position++;
  return tok;
}
void FdPrefillStats(FdPlan* p, unsigned long long out[8]) {
  if (!p) return;
  out[0]=p->pf_chunks; out[1]=p->pf_total_ns; out[2]=p->pf_qkbuild_ns;
  out[3]=p->pf_qknorm_ns; out[4]=p->pf_kv_ns; out[5]=p->pf_attn_ns;
  out[6]=p->pf_norm_ns; out[7]=p->pf_tae_ns;
}

int64_t FdPrefill(FdPlan* p, const at::Tensor& ids16) {
  TORCH_CHECK(p != nullptr, "fd prefill: null plan");
  std::lock_guard<std::mutex> lock(g_fd_mu);
  const char* pfenv = std::getenv("FLAGOS_S600_FD_STATS");
  const bool pfstats = pfenv != nullptr && std::strcmp(pfenv, "0") != 0;
  const char* spenv = std::getenv("FLAGOS_S600_FD_SPLIT");
  const bool pf_split = spenv != nullptr && std::strcmp(spenv, "0") != 0;
  const auto pf_all0 = std::chrono::steady_clock::now();
  const auto ns_since = [](std::chrono::steady_clock::time_point t) {
    return static_cast<unsigned long long>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t).count());
  };
  unsigned long long qkbuild_ns=0, qknorm_ns=0, kv_ns=0, attn_ns=0, norm_ns=0, tae_ns=0;
  unsigned long long qk_ns=0, sm_ns=0, pv_ns=0, silu_ns=0;
  TORCH_CHECK(ids16.numel() == 16, "fd prefill: expects 16 token ids");
  const int64_t pos = p->position;
  TORCH_CHECK(pos % 16 == 0 && pos + 16 <= p->max_seq,
              "fd prefill: position out of range");
  const int64_t T = 16;
  at::Tensor ids = ids16.scalar_type() == at::kLong ? ids16 : ids16.to(at::kLong);
  // 1) embedding: isa device lookup for all 16 rows (fallback ATen).
  bool embedded = false;
  const char* eenv = std::getenv("FLAGOS_S600_OWN_EMBED");
  if (p->embed_state != nullptr && (eenv == nullptr || std::strcmp(eenv, "0") != 0) &&
      (ids.scalar_type() == at::kLong || ids.scalar_type() == at::kInt) &&
      p->hidden == 1024) {
    using LookupFn = int (*)(void*, const void*, const void*, int, int, int,
                             void*, int, int, double*);
    static LookupFn lookup = reinterpret_cast<LookupFn>(
        dlsym(LibraryHandle(), "s600_own_embedding_lookup"));
    if (lookup != nullptr) {
      double us = 0.0;
      const int i64 = ids.scalar_type() == at::kLong ? 1 : 0;
      embedded = lookup(p->embed_state, p->embed_w.const_data_ptr(),
                        ids.const_data_ptr(), 1, i64, static_cast<int>(T),
                        p->pf_hidden.data_ptr(), p->hidden, p->vocab, &us) == 0;
    }
  }
  if (!embedded) {
    at::Tensor emb = at::embedding(p->embed_w, ids.reshape({-1}));
    p->pf_hidden.copy_(emb.view({T, p->hidden}));
  }
  // Norm helper: separate-pointer rows=16 fast path when the isa kernel is
  // present (FLAGOS_S600_OWN_ADDRMS=0 or missing symbols -> packed fallback).
  const auto fd_norm = [&](const at::Tensor& x, const at::Tensor& res,
                           const at::Tensor& w, int wrep_idx,
                           at::Tensor& h, at::Tensor& y) -> bool {
    if (p->pf_sep16 != nullptr) {
      return FdSepAddRmsnorm(p->pf_sep16, x, res, p->pf_wrep16[wrep_idx],
                             h, y);
    }
    return OwnAddRmsnormOut(x, res, w, h, y, 16);
  };
  const auto& L0 = p->layers[0];
  TORCH_CHECK(fd_norm(p->pf_hidden, p->pf_zero, L0.input_norm, 0,
                      p->pf_hidden2, p->pf_norm),
              "fd prefill: initial norm failed");
  std::swap(p->pf_hidden, p->pf_hidden2);
  const int64_t kv_len = pos + T;
  // Build the 16-token q/k tables for all 28 layers once (56 cat ops) before
  // the layer loop; layers then use the contiguous chunk tables directly.
  auto tb0 = std::chrono::steady_clock::now();
  std::vector<at::Tensor> chunk_q, chunk_k;
  chunk_q.reserve(p->n_layers); chunk_k.reserve(p->n_layers);
  for (int lay = 0; lay < p->n_layers; ++lay) {
    std::vector<at::Tensor> vq, vk;
    vq.reserve(T); vk.reserve(T);
    for (int t = 0; t < T; ++t) {
      vq.push_back(p->qtab[lay][pos + t].reshape({-1}));
      vk.push_back(p->ktab[lay][pos + t].reshape({-1}));
    }
    chunk_q.push_back(at::cat(vq, 0));
    chunk_k.push_back(at::cat(vk, 0));
  }
  qkbuild_ns += ns_since(tb0);
  auto q3 = p->pf_q.view({T, p->n_heads, p->head_dim});
  auto qn3 = p->pf_qn.view({T, p->n_heads, p->head_dim});
  auto k3 = p->pf_k.view({T, p->n_kv, p->head_dim});
  auto kn3 = p->pf_kn.view({T, p->n_kv, p->head_dim});
  auto v3 = p->pf_v.view({T, p->n_kv, p->head_dim});
  const auto optf = p->pf_hidden.options().dtype(at::kFloat);
  // kv8 path: TAE token-major GQA attention.  Default softmax is the packed
  // [16,T,kv_len] mask add + at::softmax path.  Opt-in:
  // FLAGOS_S600_OWN_SOFTMAX_HEADS=1 selects the isa2 head-batched masked
  // softmax ([H,T,Lpad], Lpad=next_pow2(max(256,kv_len))) for Lpad<=1024;
  // Lpad=2048 always falls back to packed.
  const bool use_tm8 = p->kv8;
  const char* smenv = std::getenv("FLAGOS_S600_OWN_SOFTMAX_HEADS");
  // Head-batched own softmax is opt-in: FLAGOS_S600_OWN_SOFTMAX_HEADS=1.
  // Default (packed mask+at::softmax) is faster in wall time for short kv_len
  // because heads_run uses the s600_run copy path + per-call param fill/flush.
  const bool want_heads = smenv != nullptr && std::strcmp(smenv, "0") != 0;
  int sm_lpad = 0;
  bool use_heads_sm = false;
  if (use_tm8 && want_heads) {
    sm_lpad = FdOwnSoftmaxLpad(16, static_cast<int>(kv_len));
    TORCH_CHECK(sm_lpad >= kv_len && sm_lpad > 0,
                "fd prefill: own softmax unsupported kv_len=", kv_len);
    use_heads_sm = sm_lpad <= 1024 && FdOwnSoftmaxHeadsAvailable();
  }
  int pf_used_lpad = 0;
  using QkPadFn = int (*)(void*, int, int, int, const void*, const void*,
                          int, int, float, float*, int);
  using PvPadFn = int (*)(void*, int, int, int, const float*, int,
                          const void*, int, float*, uint16_t*, int);
  using QkMultiFn = int (*)(void* const*, int, int, int, int, const void*,
                            const void*, int, int, float, float*, int);
  using PvMultiFn = int (*)(void* const*, int, int, int, int, const float*,
                            int, const void*, int, float*, uint16_t*, int);
  QkPadFn qk_single = nullptr;
  PvPadFn pv_single = nullptr;
  QkMultiFn qk_multi = nullptr;
  PvMultiFn pv_multi = nullptr;
  if (use_tm8) {
    void* lib = LibraryHandle();
    TORCH_CHECK(lib != nullptr, "fd prefill: libs600ops is not loaded");
    qk_single = reinterpret_cast<QkPadFn>(
        dlsym(lib, "s600_tae_bmm_qk_gqa_tm_pad"));
    pv_single = reinterpret_cast<PvPadFn>(
        dlsym(lib, "s600_tae_bmm_pv_gqa_tm_pad"));
    TORCH_CHECK(qk_single != nullptr && pv_single != nullptr,
                "fd prefill: missing token-major GQA pad bmm symbols");
    if (p->pf_attn_ncores > 1) {
      qk_multi = reinterpret_cast<QkMultiFn>(
          dlsym(lib, "s600_tae_bmm_qk_gqa_tm_multi_pad"));
      pv_multi = reinterpret_cast<PvMultiFn>(
          dlsym(lib, "s600_tae_bmm_pv_gqa_tm_multi_pad"));
      if (qk_multi == nullptr || pv_multi == nullptr) {
        qk_multi = nullptr;
        pv_multi = nullptr;
      }
    }
  }
  // Causal mask on device (0 / -inf).  Legacy path: [1,1,16,kv_len];
  // tm8 packed-at::softmax path: [1,16,kv_len] broadcast over 16 heads.
  at::Tensor mask;
  if (!use_tm8) {
    auto qpos = at::arange(T, optf) + static_cast<double>(pos);
    auto kpos = at::arange(kv_len, optf);
    mask = at::where(qpos.reshape({T, 1}) >= kpos.reshape({1, kv_len}),
                     at::zeros({T, kv_len}, optf),
                     at::full({T, kv_len}, -1e30f, optf))
               .view({1, 1, T, kv_len});
  } else if (!use_heads_sm) {
    auto qpos = at::arange(T, optf) + static_cast<double>(pos);
    auto kpos = at::arange(kv_len, optf);
    mask = at::where(qpos.reshape({T, 1}) >= kpos.reshape({1, kv_len}),
                     at::zeros({T, kv_len}, optf),
                     at::full({T, kv_len}, -1e30f, optf))
               .view({1, T, kv_len});
  }
  for (int lay = 0; lay < p->n_layers; ++lay) {
    auto& L = p->layers[lay];
    // 2) TAE M=16 QKV.
    auto tt0 = std::chrono::steady_clock::now();
    TaeMmBatchInto({p->pf_norm, p->pf_norm, p->pf_norm}, {L.q, L.k, L.v},
                   {p->pf_q, p->pf_k, p->pf_v}, p->cores);
    tae_ns += ns_since(tt0);
    auto tq0 = std::chrono::steady_clock::now();
    TORCH_CHECK(QkNormBigOut(p->pf_q, chunk_q[lay], p->pf_qn, 256),
                "fd prefill: qknorm_big q failed");
    TORCH_CHECK(QkNormBigOut(p->pf_k, chunk_k[lay], p->pf_kn, 128),
                "fd prefill: qknorm_big k failed");
    qknorm_ns += ns_since(tq0);
    // 3) KV write chunk (head-major, existing KvWriteChunk; host memcpy for
    //    now); one call/layer instead of per-token.
    auto tkv0 = std::chrono::steady_clock::now();
    if (use_tm8) {
      FdKvWrite(p->kv_k, p->kv_v, p->pf_kn, p->pf_v, p->n_rep, p->n_kv, lay,
                static_cast<int>(pos), static_cast<int>(T), true, p);
    } else {
      at::Tensor k_hm = kn3.transpose(0, 1).contiguous();
      at::Tensor v_hm = v3.transpose(0, 1).contiguous();
      KvWriteChunk(p->kv_k, p->kv_v, k_hm, v_hm, p->n_rep, lay,
                   static_cast<int>(pos), static_cast<int>(T));
    }
    kv_ns += ns_since(tkv0);
    // 4) Attention chunk-level: f32 QK bmm (B=16) -> mask -> softmax -> PV.
    auto ta0 = std::chrono::steady_clock::now();
    if (use_tm8) {
      // Multi-core key-parallel QK/PV for long chunks: bmm_prefill_*_multi
      // splits the key axis into 64-key chunks across the core-bound ctxs.
      // M=16 is a single mblock, so fewer than 2 key chunks (kv_len <= 64)
      // stays on the single-core path.
      int attn_nc = 0;
      if (qk_multi != nullptr && pv_multi != nullptr) {
        const int kchunks = static_cast<int>((kv_len + 63) / 64);
        attn_nc = kchunks < p->pf_attn_ncores ? kchunks : p->pf_attn_ncores;
        if (attn_nc < 1) attn_nc = 1;
      }
      const int64_t layer_off = static_cast<int64_t>(lay) * p->max_seq *
                                p->n_kv * p->head_dim;
      const uint16_t* k_tm =
          reinterpret_cast<const uint16_t*>(p->kv_k.const_data_ptr()) +
          layer_off;
      const uint16_t* v_tm =
          reinterpret_cast<const uint16_t*>(p->kv_v.const_data_ptr()) +
          layer_off;
      float* scores = p->pf_scores.data_ptr<float>();
      float* probs = p->pf_probs.data_ptr<float>();
      const int lpad = use_heads_sm ? sm_lpad : static_cast<int>(kv_len);
      pf_used_lpad = lpad;
      auto ts0 = std::chrono::steady_clock::now();
      {
        std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
        int rc = 0;
        if (attn_nc > 1) {
          rc = qk_multi(p->pf_attn_ctxs, attn_nc, static_cast<int>(T),
                        static_cast<int>(kv_len), lpad,
                        p->pf_qn.const_data_ptr(), k_tm, 1, 1, p->scale,
                        scores, 0);
        } else {
          rc = qk_single(RuntimeContext(), static_cast<int>(T),
                         static_cast<int>(kv_len), lpad,
                         p->pf_qn.const_data_ptr(), k_tm, 1, 1, p->scale,
                         scores, 0);
        }
        TORCH_CHECK(rc == 0, "fd prefill: qk_gqa_tm_pad failed (rc=", rc,
                    ") kv_len=", kv_len);
      }
      auto ts1 = std::chrono::steady_clock::now();
      qk_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(ts1 - ts0).count();
      if (use_heads_sm) {
        // isa2 head-batched masked softmax: [H=16, T=16, Lpad] in one call;
        // no mask add, no at::softmax.
        TORCH_CHECK(FdOwnSoftmaxHeadsRun(scores, probs,
                                         p->pf_sm_param.data_ptr<float>(), T,
                                         p->n_heads,
                                         static_cast<int>(kv_len),
                                         static_cast<int>(pos)),
                    "fd prefill: head-batched own softmax failed");
      } else {
        // Packed head-major [16, T, kv_len]: causal mask add + VPU softmax.
        // Process head groups so each elementwise/softmax op stays within the
        // largest VPU f32 bucket (32768 elements) for long contexts.
        const int64_t nelem = 16 * T * kv_len;
        at::Tensor sv = p->pf_scores.narrow(0, 0, nelem).view({16, T, kv_len});
        at::Tensor pv_view =
            p->pf_probs.narrow(0, 0, nelem).view({16, T, kv_len});
        int hchunk = static_cast<int>(
            std::max<int64_t>(1, 32768 / (T * kv_len)));
        if (hchunk > p->n_heads) hchunk = p->n_heads;
        for (int h0 = 0; h0 < p->n_heads; h0 += hchunk) {
          const int nh = std::min<int>(hchunk, p->n_heads - h0);
          at::Tensor masked = sv.narrow(0, h0, nh) + mask;
          at::Tensor dst = pv_view.narrow(0, h0, nh);
          at::_softmax_out(dst, masked, -1, false);
        }
      }
      auto ts2 = std::chrono::steady_clock::now();
      sm_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(ts2 - ts1).count();
      {
        std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
        int rc = 0;
        if (attn_nc > 1) {
          rc = pv_multi(p->pf_attn_ctxs, attn_nc, static_cast<int>(T),
                        static_cast<int>(kv_len), lpad, probs, 0, v_tm, 1,
                        nullptr,
                        reinterpret_cast<uint16_t*>(p->pf_attn.data_ptr()),
                        1);
        } else {
          rc = pv_single(RuntimeContext(), static_cast<int>(T),
                         static_cast<int>(kv_len), lpad, probs, 0, v_tm, 1,
                         nullptr,
                         reinterpret_cast<uint16_t*>(p->pf_attn.data_ptr()),
                         1);
        }
        TORCH_CHECK(rc == 0, "fd prefill: pv_gqa_tm_pad failed (rc=", rc,
                    ") kv_len=", kv_len);
      }
      auto ts3 = std::chrono::steady_clock::now();
      pv_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(ts3 - ts2).count();
    } else {
      at::Tensor qf = qn3.to(at::kFloat).mul(p->scale).permute({1, 0, 2})
                          .contiguous().view({1, p->n_heads, T, p->head_dim});
      at::Tensor kf = p->kv_k.select(0, lay)
                          .narrow(1, 0, kv_len).to(at::kFloat)
                          .view({1, p->n_heads, kv_len, p->head_dim})
                          .transpose(2, 3).contiguous();
      at::Tensor vf = p->kv_v.select(0, lay)
                          .narrow(1, 0, kv_len).to(at::kFloat)
                          .view({1, p->n_heads, kv_len, p->head_dim})
                          .contiguous();
      at::Tensor sc = at::matmul(qf, kf) + mask;
      at::Tensor pr = at::softmax(sc, -1);
      at::Tensor pv = at::matmul(pr, vf);
      p->pf_attn.copy_(
          pv.to(at::kHalf).view({p->n_heads, T, p->head_dim})
            .permute({1, 0, 2}).contiguous().view({T, p->n_heads * p->head_dim}));
    }
    attn_ns += ns_since(ta0);
    // 5) O proj + post norm + gate/up + silu + down + next norm (M=16).
    tt0 = std::chrono::steady_clock::now();
    TaeMmBatchInto({p->pf_attn}, {L.o}, {p->pf_proj}, p->cores);
    tae_ns += ns_since(tt0);
    auto tn0 = std::chrono::steady_clock::now();
    TORCH_CHECK(fd_norm(p->pf_hidden, p->pf_proj, L.post_norm, 2 * lay + 1,
                        p->pf_hidden2, p->pf_norm),
                "fd prefill: post norm failed");
    std::swap(p->pf_hidden, p->pf_hidden2);
    norm_ns += ns_since(tn0);
    tt0 = std::chrono::steady_clock::now();
    TaeMmBatchInto({p->pf_norm, p->pf_norm}, {L.gate, L.up},
                   {p->pf_gate, p->pf_up}, p->cores);
    tae_ns += ns_since(tt0);
    auto tsi0 = std::chrono::steady_clock::now();
    {
      const char* srenv = std::getenv("FLAGOS_S600_PF_SILU_RAW");
      const bool use_raw = p->pf_silu_raw &&
                           (srenv == nullptr || std::strcmp(srenv, "0") != 0);
      if (use_raw) {
        TORCH_CHECK(OwnSiluRaw(p->pf_gate_pad, p->pf_up_pad, p->pf_mlp_pad,
                               static_cast<int>(T * p->inter)),
                    "fd prefill: silu_raw failed");
      } else {
        at::Tensor y = SiluMulOwn(p->pf_gate, p->pf_up, false);
        p->pf_mlp.copy_(y.view_as(p->pf_mlp));
      }
    }
    silu_ns += ns_since(tsi0);
    tt0 = std::chrono::steady_clock::now();
    TaeMmBatchInto({p->pf_mlp}, {L.down}, {p->pf_proj}, p->cores);
    tae_ns += ns_since(tt0);
    tn0 = std::chrono::steady_clock::now();
    at::Tensor nw = (lay + 1 < p->n_layers) ? p->layers[lay + 1].input_norm
                                            : p->final_norm_w;
    const int nw_idx = (lay + 1 < p->n_layers) ? 2 * (lay + 1)
                                               : 2 * p->n_layers;
    TORCH_CHECK(fd_norm(p->pf_hidden, p->pf_proj, nw, nw_idx,
                        p->pf_hidden2, p->pf_norm),
                "fd prefill: next norm failed");
    std::swap(p->pf_hidden, p->pf_hidden2);
    norm_ns += ns_since(tn0);
  }
  at::Tensor last = p->pf_norm.narrow(0, T - 1, 1).view({1, 1, p->hidden});
  TaeMmBatchInto({last}, {p->lm_head_w}, {p->pf_logits}, p->cores);
  const auto tam0 = std::chrono::steady_clock::now();
  int64_t tok = -1;
  bool arg_ok = false;
  if (p->argmax_state != nullptr) {
    int32_t tok32 = -1;
    arg_ok = FdOwnArgmax(p->argmax_state, p->pf_logits, p->vocab, &tok32);
    if (arg_ok) tok = static_cast<int64_t>(tok32);
  }
  if (!arg_ok) {
    tok = p->pf_logits.to(at::kFloat).argmax(-1).cpu().item<int64_t>();
  }
  const unsigned long long argmax_ns = ns_since(tam0);
  p->position += 16;
  if (pfstats) {
    p->pf_chunks++; p->pf_qkbuild_ns += qkbuild_ns; p->pf_qknorm_ns += qknorm_ns;
    p->pf_kv_ns += kv_ns; p->pf_attn_ns += attn_ns; p->pf_norm_ns += norm_ns;
    p->pf_tae_ns += tae_ns; p->pf_total_ns += ns_since(pf_all0);
    p->pf_qk_ns += qk_ns; p->pf_sm_ns += sm_ns; p->pf_pv_ns += pv_ns;
    p->pf_argmax_ns += argmax_ns;
    p->pf_silu_ns += silu_ns;
    if (pf_split) {
      fprintf(stderr,
              "FD_PF_SPLIT chunk=%llu kv_len=%lld lpad=%d qk=%.2f sm=%.2f "
              "pv=%.2f silu=%.2f argmax=%.2f ms (sum qk=%.2f sm=%.2f "
              "pv=%.2f silu=%.2f am=%.2f)\n",
              p->pf_chunks, static_cast<long long>(kv_len), pf_used_lpad,
              qk_ns / 1e6, sm_ns / 1e6, pv_ns / 1e6, silu_ns / 1e6,
              argmax_ns / 1e6, p->pf_qk_ns / 1e6, p->pf_sm_ns / 1e6,
              p->pf_pv_ns / 1e6, p->pf_silu_ns / 1e6, p->pf_argmax_ns / 1e6);
    }
  }
  return tok;
}
}  // namespace flagos::bpu::s600
