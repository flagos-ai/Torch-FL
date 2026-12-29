#include "s600_full_device.h"
#include <ATen/ops/embedding.h>
#include <chrono>
#include <dlfcn.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <map>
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
inline void FdA2taFlush(FdPlan* p, const void* ptr, size_t bytes,
                        uint32_t op = kAi8Clean) {
  if (p->a2ta_sym_flush == nullptr || !p->a2ta_cacheable) return;
  reinterpret_cast<Ai8FlushFn>(p->a2ta_sym_flush)(
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)), bytes, op);
}
// Hardware f16<->f32 conversion (aarch64 fcvt); ~10x faster than the
// bit-twiddling FdH2F used elsewhere.  Inputs here are always normal-range
// activations, so flush-to-zero / rounding behaviour is not an issue.
inline float FdH2FFast(uint16_t h) {
#if defined(__aarch64__)
  __fp16 x;
  std::memcpy(&x, &h, sizeof(x));
  return static_cast<float>(x);
#else
  return FdH2F(h);
#endif
}
inline uint16_t FdF2HFast(float f) {
#if defined(__aarch64__)
  __fp16 y = static_cast<__fp16>(f);
  uint16_t h;
  std::memcpy(&h, &y, sizeof(h));
  return h;
#else
  return FdF2H(f);
#endif
}
#if defined(__aarch64__)
// NEON 2-term MR quant of 4 floats: hi=clamp(FCVTN(y/256),-127,127),
// lo=clamp(FCVTN(y-256*hi),-127,127), y=x*inv (FCVTN = round to nearest even,
// same as __builtin_nearbyintf under the default FPCR).
inline void A2taQ2Vec(float32x4_t x, float inv, int32x4_t* hi,
                      int32x4_t* lo) {
  const float32x4_t y = vmulq_n_f32(x, inv);
  int32x4_t h = vcvtnq_s32_f32(vmulq_n_f32(y, 1.0f / 256.0f));
  h = vminq_s32(vmaxq_s32(h, vdupq_n_s32(-127)), vdupq_n_s32(127));
  int32x4_t l =
      vcvtnq_s32_f32(vsubq_f32(y, vmulq_n_f32(vcvtq_f32_s32(h), 256.0f)));
  l = vminq_s32(vmaxq_s32(l, vdupq_n_s32(-127)), vdupq_n_s32(127));
  *hi = h;
  *lo = l;
}
inline int8x8_t A2taPack8(int32x4_t a, int32x4_t b) {
  return vqmovn_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b)));
}
#endif

// fine-grained profiling for Task-A host phases (enabled by
// FLAGOS_S600_TASK_A_PROF=1): 0 kvq, 1 kvw, 2 kvf, 3 prep, 4 fin, 5 run,
// 6 inv
static bool g_a2ta_prof = false;
static unsigned long long g_a2ta_p[10] = {0};
inline unsigned long long A2taNow() {
  return static_cast<unsigned long long>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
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

// ---- Task-A fused attention supertask (prototype; env FLAGOS_S600_DEC_TASK_A)
// 15 buffers of a2_full_final: per-layer {1 params_qk 16K, 3 sm_param 16K,
// 7 params_pv 16K, 9 dummy 16K, 10 qk_a 4K, 12 qk_b 128K, 13 pv_b 192K};
// shared {0 c_qk 16K, 2 scores 16K, 4 probs_i8 16K, 5 a_pv 16K, 6 c_pv 24K,
// 8 attn_lo 16K, 11 attn_hi 16K}; 14 c_pv_hi = c_pv + 12288.
static const size_t kA2taSmallPerLayer = 69632;  // 17 * 4096: params only
static const size_t kA2taKvPerLayer = 327680;     // 80 * 4096: qk_b+pv_b
static const size_t kA2taPerLayer = 397312;  // 97 * 4096 (total per layer)
static const size_t kA2taShared = 122880;    // 30 * 4096
static const int kA2taOffPqk = 0, kA2taOffSm = 16384, kA2taOffPpv = 32768,
                 kA2taOffDummy = 49152, kA2taOffQka = 65536,
                 kA2taOffQkb = 69632, kA2taOffPvb = 200704;
static const int kA2taShCqk = 0, kA2taShScores = 16384,
                 kA2taShProbs = 32768, kA2taShApv = 49152,
                 kA2taShCpv = 65536, kA2taShAlo = 90112,
                 kA2taShAhi = 106496, kA2taShCpvHi = 77824;
static const int kA2taPerm[16] = {0, 2, 1, 3, 4, 6, 5, 7,
                                  8, 10, 9, 11, 12, 14, 13, 15};

static bool A2taReadFile(const std::string& path, void* dst, size_t n,
                         const char* what) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) {
    fprintf(stderr, "FD_TASK_A: cannot open %s (%s)\n", path.c_str(), what);
    return false;
  }
  const size_t got = std::fread(dst, 1, n, f);
  std::fclose(f);
  if (got != n) {
    fprintf(stderr, "FD_TASK_A: short read %s (%zu != %zu) (%s)\n",
            path.c_str(), got, n, what);
    return false;
  }
  return true;
}

void FdInitTaskA(FdPlan* p) {
  const char* tl = std::getenv("FLAGOS_S600_TASK_A_TARGET_L");
  if (tl != nullptr && tl[0] != '\0') p->a2ta_target_L = std::atoi(tl);
  const char* od = std::getenv("FLAGOS_S600_TASK_A_DUMP_OLD");
  if (od != nullptr && od[0] != '\0') p->a2ta_old_dump_dir = od;
  const char* env = std::getenv("FLAGOS_S600_DEC_TASK_A");
  if (env == nullptr || env[0] == '\0' || std::strcmp(env, "0") == 0) return;
  const char* allen = std::getenv("FLAGOS_S600_TASK_A_ALL");
  p->a2ta_all = (allen != nullptr && allen[0] != '\0' &&
                 std::strcmp(allen, "0") != 0);
  const char* llenv = std::getenv("FLAGOS_S600_TASK_A_LAYER");
  if (llenv != nullptr && llenv[0] != '\0') p->a2ta_layer = std::atoi(llenv);
  if (!p->kv8 || p->n_heads != 16 || p->n_kv != 8 || p->head_dim != 128 ||
      p->n_layers > 28) {
    fprintf(stderr, "FD_TASK_A: disabled (needs kv8 H=16 G=8 D=128 L<=28)\n");
    return;
  }
  void* lib = LibraryHandle();
  if (lib == nullptr) {
    fprintf(stderr, "FD_TASK_A: disabled (libs600ops not loaded)\n");
    return;
  }
  auto alloc = reinterpret_cast<Ai8AllocFn>(dlsym(lib, "hb_bpu_mem_alloc"));
  if (alloc == nullptr) {
    fprintf(stderr, "FD_TASK_A: disabled (no hb_bpu_mem_alloc)\n");
    return;
  }
  void* f_flush = dlsym(lib, "hb_bpu_mem_cache_flush");
  const char* cenv = std::getenv("FLAGOS_S600_TASK_A_CACHE");
  bool cacheable = (f_flush != nullptr) &&
                   !(cenv != nullptr && std::strcmp(cenv, "0") == 0);
  {
    const char* penv = std::getenv("FLAGOS_S600_TASK_A_PROF");
    g_a2ta_prof = (penv != nullptr && std::strcmp(penv, "0") != 0);
    for (int i = 0; i < 10; ++i) g_a2ta_p[i] = 0;
  }
  std::string dir = env;
  if (dir == "1") dir = "/tmp/a2fd/model_full_final";
  std::string err;
  SuperKernel* k = SuperLoad(dir, &err);
  if (k == nullptr) {
    fprintf(stderr, "FD_TASK_A: load %s failed: %s\n", dir.c_str(),
            err.c_str());
    return;
  }
  static const uint64_t want[15] = {16384, 16384, 16384, 16384, 16384, 16384,
                                    24576, 16384, 16384, 16384, 4096,  16384,
                                    131072, 196608, 16384};
  bool ok = SuperNumBufs(k) == 15 && SuperSlotCount(k) == 15;
  if (ok) {
    for (int i = 0; i < 15; ++i) {
      if (SuperBufIndex(k, i) != i || SuperBufSize(k, i) != want[i]) {
        ok = false;
        break;
      }
    }
  }
  if (!ok) {
    fprintf(stderr, "FD_TASK_A: %s meta mismatch (nbufs=%d slots=%d)\n",
            dir.c_str(), SuperNumBufs(k), SuperSlotCount(k));
    SuperFree(k);
    return;
  }
  const size_t nlay = static_cast<size_t>(p->n_layers);
  const size_t total = nlay * kA2taPerLayer + kA2taShared;
  // Split allocation (tae a2kv_hostbench): qk_b/pv_b are written byte-wise and
  // must stay NON-cacheable (cacheable+flush is slower); only the small
  // host-written params block (qk_a 4K + params_qk 4K + sm 256B per layer) is
  // cacheable with explicit flushes; shared kernel work buffers are
  // non-cacheable and never host-read except via bulk memcpy.
  uint8_t* arena = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(
      alloc(nlay * kA2taSmallPerLayer, cacheable ? kAi8Cacheable : 0u)));
  uint8_t* kv_arena = reinterpret_cast<uint8_t*>(
      static_cast<uintptr_t>(alloc(nlay * kA2taKvPerLayer, 0u)));
  uint8_t* sh = reinterpret_cast<uint8_t*>(
      static_cast<uintptr_t>(alloc(kA2taShared, 0u)));
  if (arena == nullptr || kv_arena == nullptr || sh == nullptr) {
    fprintf(stderr, "FD_TASK_A: alloc %zu failed\n", total);
    auto fr = reinterpret_cast<Ai8FreeFn>(dlsym(lib, "hb_bpu_mem_free"));
    if (fr != nullptr) {
      if (arena) fr(reinterpret_cast<uint64_t>(arena));
      if (kv_arena) fr(reinterpret_cast<uint64_t>(kv_arena));
      if (sh) fr(reinterpret_cast<uint64_t>(sh));
    }
    SuperFree(k);
    return;
  }
  std::memset(arena, 0, nlay * kA2taSmallPerLayer);
  std::memset(kv_arena, 0, nlay * kA2taKvPerLayer);
  std::memset(sh, 0, kA2taShared);
  p->a2ta_kern = k;
  p->a2ta_arena = arena;
  p->a2ta_kv_arena = kv_arena;
  p->a2ta_sh_arena = sh;
  p->a2ta_layer_stride = kA2taSmallPerLayer;
  p->a2ta_cacheable = cacheable;
  p->a2ta_sym_flush = f_flush;
  p->a2ta_devs.assign(nlay * 15, nullptr);
  p->a2ta_sK.assign(nlay * 8, 1.0f);
  {
    const char* senv = std::getenv("FLAGOS_S600_TASK_A_SCALES");
    std::string sp = senv != nullptr && senv[0] ? senv : "/tmp/a2fd/a2ta_sK.bin";
    if (!A2taReadFile(sp, p->a2ta_sK.data(), nlay * 8 * sizeof(float), "sK")) {
      p->a2ta_devs.clear();
      auto fr = reinterpret_cast<Ai8FreeFn>(dlsym(lib, "hb_bpu_mem_free"));
      if (fr != nullptr) {
        fr(reinterpret_cast<uint64_t>(arena));
        fr(reinterpret_cast<uint64_t>(kv_arena));
        fr(reinterpret_cast<uint64_t>(sh));
      }
      p->a2ta_arena = p->a2ta_kv_arena = p->a2ta_sh_arena = nullptr;
      SuperFree(k);
      p->a2ta_kern = nullptr;
      return;
    }
  }
  const char* patenv = std::getenv("FLAGOS_S600_TASK_A_INPUTS");
  const std::string pat =
      patenv != nullptr && patenv[0] ? patenv : "/tmp/a2fd/inputs_pvfix_l%d";
  for (size_t l = 0; l < nlay; ++l) {
    uint8_t* lb = arena + l * kA2taSmallPerLayer;
    uint8_t* kbl = kv_arena + l * kA2taKvPerLayer;
    void** d = &p->a2ta_devs[l * 15];
    d[0] = sh + kA2taShCqk;       d[1] = lb + kA2taOffPqk;
    d[2] = sh + kA2taShScores;    d[3] = lb + kA2taOffSm;
    d[4] = sh + kA2taShProbs;     d[5] = sh + kA2taShApv;
    d[6] = sh + kA2taShCpv;       d[7] = lb + kA2taOffPpv;
    d[8] = sh + kA2taShAlo;       d[9] = lb + kA2taOffDummy;
    d[10] = lb + kA2taOffQka;     d[11] = sh + kA2taShAhi;
    d[12] = kbl;                  d[13] = kbl + 131072;
    d[14] = sh + kA2taShCpvHi;
    char fd[512];
    std::snprintf(fd, sizeof(fd), pat.c_str(), static_cast<int>(l));
    std::string base(fd);
    ok = A2taReadFile(base + "/b_12_qk_b.bin", d[12], 131072, "qk_b") &&
         A2taReadFile(base + "/b_13_pv_b.bin", d[13], 196608, "pv_b") &&
         A2taReadFile(base + "/b_7_params_pv.bin", d[7], 16384, "params_pv");
    if (!ok) break;
    float* pq = static_cast<float*>(d[1]);
    for (int i = 1024; i < 1088; ++i) pq[i] = 65536.0f;
    for (int i = 1088; i < 1152; ++i) pq[i] = 256.0f;
  }
  if (!ok) {
    auto fr = reinterpret_cast<Ai8FreeFn>(dlsym(lib, "hb_bpu_mem_free"));
    if (fr != nullptr) {
      fr(reinterpret_cast<uint64_t>(arena));
      fr(reinterpret_cast<uint64_t>(kv_arena));
      fr(reinterpret_cast<uint64_t>(sh));
    }
    p->a2ta_arena = p->a2ta_kv_arena = p->a2ta_sh_arena = nullptr;
    p->a2ta_devs.clear();
    SuperFree(k);
    p->a2ta_kern = nullptr;
    return;
  }
  // sV[g] recovered from params_pv (written as sV/32512 replicated at 64*h)
  p->a2ta_sV.assign(nlay * 8, 1.0f);
  for (size_t l = 0; l < nlay; ++l) {
    const float* ppv = static_cast<const float*>(p->a2ta_devs[l * 15 + 7]);
    for (int g = 0; g < 8; ++g) {
      p->a2ta_sV[l * 8 + g] = ppv[64 * (2 * g)] * 32512.0f;
    }
  }
  p->a2ta_ovf.assign(nlay, 0);
  if (p->a2ta_cacheable) {
    FdA2taFlush(p, arena, nlay * kA2taSmallPerLayer, kAi8Clean);
  }
  p->a2ta_enabled = true;
  fprintf(stderr,
          "FD_TASK_A: loaded %s bufs=15 layers=%zu target_L=%d layer=%d "
          "all=%d cacheable=%d arena=%.2fMB (small %zu + kv %zu + shared %zu)\n",
          dir.c_str(), nlay, p->a2ta_target_L, p->a2ta_layer,
          p->a2ta_all ? 1 : 0, p->a2ta_cacheable ? 1 : 0,
          static_cast<double>(total) / 1048576.0, kA2taSmallPerLayer,
          kA2taKvPerLayer, kA2taShared);
}

// Incremental KV write into Task-A's qk_b/pv_b layouts using the per-layer
// fixed sK/sV (same q2 as taskA_real_ref.quantize): called once per decode
// step for the new token (t=1).  qk_b: [16][128][64] slots g=Khi, 8+g=Klo;
// pv_b: [24][64][128] per-g slots {3g:Vhi, 3g+1:Vhi, 3g+2:Vlo}.
void FdTaskAKvWrite(FdPlan* p, int lay, int pos, const void* kptr,
                    const void* vptr) {
  if (!p->a2ta_enabled || pos < 0 || pos >= 64) {
    if (pos >= 64) p->a2ta_ovf[lay] = 1;
    return;
  }
  uint8_t* __restrict qk = static_cast<uint8_t*>(p->a2ta_devs[lay * 15 + 12]);
  uint8_t* __restrict pv = static_cast<uint8_t*>(p->a2ta_devs[lay * 15 + 13]);
  // p->kn / p->v are BPU (uncached) memory: bulk-copy the 2KB+2KB to the
  // stack first (scalar 16-bit uncached reads cost ~150ns each).
  uint16_t kh[1024], vh[1024];
  std::memcpy(kh, kptr, sizeof(kh));
  std::memcpy(vh, vptr, sizeof(vh));
  const uint16_t* kb = kh;
  const uint16_t* vb = vh;
  const float* sKa = &p->a2ta_sK[static_cast<size_t>(lay) * 8];
  const float* sVa = &p->a2ta_sV[static_cast<size_t>(lay) * 8];
  const unsigned long long t0 = g_a2ta_prof ? A2taNow() : 0;
  float kmaxg[8], vmaxg[8];
  for (int g = 0; g < 8; ++g) kmaxg[g] = vmaxg[g] = 0.0f;
  int8_t khi[128], klo[128], vhi[128], vlo[128];
  for (int g = 0; g < 8; ++g) {
    const float sK = sKa[g], sV = sVa[g];
    const float invK = 1.0f / sK, invV = 1.0f / sV;
    float kmax = 0.0f, vmax = 0.0f;
#if defined(__aarch64__)
    {
      const __fp16* kg16 = reinterpret_cast<const __fp16*>(kb + g * 128);
      const __fp16* vg16 = reinterpret_cast<const __fp16*>(vb + g * 128);
      float32x4_t kmv = vdupq_n_f32(0.0f), vmv = vdupq_n_f32(0.0f);
      for (int d = 0; d < 128; d += 8) {
        const float16x8_t hk = vld1q_f16(kg16 + d);
        const float16x8_t hv = vld1q_f16(vg16 + d);
        const float32x4_t k0 = vcvt_f32_f16(vget_low_f16(hk));
        const float32x4_t k1 = vcvt_f32_f16(vget_high_f16(hk));
        const float32x4_t v0 = vcvt_f32_f16(vget_low_f16(hv));
        const float32x4_t v1 = vcvt_f32_f16(vget_high_f16(hv));
        kmv = vmaxq_f32(kmv, vmaxq_f32(vabsq_f32(k0), vabsq_f32(k1)));
        vmv = vmaxq_f32(vmv, vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)));
        int32x4_t h0, l0, h1, l1;
        A2taQ2Vec(k0, invK, &h0, &l0);
        A2taQ2Vec(k1, invK, &h1, &l1);
        vst1_s8(khi + d, A2taPack8(h0, h1));
        vst1_s8(klo + d, A2taPack8(l0, l1));
        A2taQ2Vec(v0, invV, &h0, &l0);
        A2taQ2Vec(v1, invV, &h1, &l1);
        vst1_s8(vhi + d, A2taPack8(h0, h1));
        vst1_s8(vlo + d, A2taPack8(l0, l1));
      }
      kmax = vmaxvq_f32(kmv);
      vmax = vmaxvq_f32(vmv);
    }
#else
    {
      const uint16_t* __restrict kg = kb + g * 128;
      const uint16_t* __restrict vg = vb + g * 128;
      for (int d = 0; d < 128; ++d) {
        const float kx = FdH2FFast(kg[d]);
        const float vx = FdH2FFast(vg[d]);
        const float ak = kx < 0.0f ? -kx : kx;
        const float av = vx < 0.0f ? -vx : vx;
        if (ak > kmax) kmax = ak;
        if (av > vmax) vmax = av;
        int h8 = 0, l8 = 0;
        FdQ2Pre(kx, sK, invK, &h8, &l8);
        khi[d] = static_cast<int8_t>(h8);
        klo[d] = static_cast<int8_t>(l8);
        FdQ2Pre(vx, sV, invV, &h8, &l8);
        vhi[d] = static_cast<int8_t>(h8);
        vlo[d] = static_cast<int8_t>(l8);
      }
    }
#endif
    // scatter K columns (stride 64: 1 byte per row)
    uint8_t* __restrict qkh = qk + static_cast<size_t>(g) * 128 * 64 + pos;
    uint8_t* __restrict qkl = qk + static_cast<size_t>(8 + g) * 128 * 64 + pos;
    for (int d = 0; d < 128; ++d) {
      qkh[d * 64] = static_cast<uint8_t>(khi[d]);
      qkl[d * 64] = static_cast<uint8_t>(klo[d]);
    }
    // pv rows for this token: contiguous 128-byte rows
    uint8_t* __restrict p0 =
        pv + (static_cast<size_t>(3 * g + 0) * 64 + pos) * 128;
    uint8_t* __restrict p1 =
        pv + (static_cast<size_t>(3 * g + 1) * 64 + pos) * 128;
    uint8_t* __restrict p2 =
        pv + (static_cast<size_t>(3 * g + 2) * 64 + pos) * 128;
    std::memcpy(p0, vhi, 128);
    std::memcpy(p1, vhi, 128);
    std::memcpy(p2, vlo, 128);
    kmaxg[g] = kmax;
    vmaxg[g] = vmax;
  }
  if (g_a2ta_prof) g_a2ta_p[0] += A2taNow() - t0;
  int ovf = 0;
  for (int g = 0; g < 8; ++g) {
    if (kmaxg[g] > 32512.0f * sKa[g] || vmaxg[g] > 32512.0f * sVa[g]) ovf = 1;
  }
  if (ovf) p->a2ta_ovf[lay] = 1;
  // qk_b/pv_b are non-cacheable (tae: cacheable+flush is slower).
}

bool FdTaskAStep(FdPlan* p, int lay, int L, unsigned long long* out_host_ns,
                 unsigned long long* out_dev_ns) {
  if (lay < 0 || lay >= p->n_layers) return false;
  void** d = &p->a2ta_devs[static_cast<size_t>(lay) * 15];
  const auto t0 = std::chrono::steady_clock::now();
  const unsigned long long kp0 = g_a2ta_prof ? A2taNow() : 0;
  uint8_t* qka = static_cast<uint8_t*>(d[10]);
  float* pqk = static_cast<float*>(d[1]);
  // 1) qn f16 [16][128] -> qk_a [32][128] (PERM) + params_qk f[h]
  //    Build both in local buffers, then copy in bulk (BPU memory is
  //    non-cacheable: per-element stores are ~50x slower than memcpy).
  uint16_t qn[16 * 128];
  int8_t qka_l[32 * 128];
  float pqk_l[16 * 64];
  std::memcpy(qn, p->qn.const_data_ptr(), sizeof(qn));
  for (int s = 0; s < 16; ++s) {
    const int h = kA2taPerm[s];
    int8_t* hi = qka_l + s * 128;
    int8_t* lo = qka_l + (16 + s) * 128;
    float sQ = 1.0f, inv = 1.0f;
#if defined(__aarch64__)
    {
      const __fp16* q16 = reinterpret_cast<const __fp16*>(qn + h * 128);
      float32x4_t amv = vdupq_n_f32(0.0f);
      for (int d = 0; d < 128; d += 8) {
        const float16x8_t hq = vld1q_f16(q16 + d);
        amv = vmaxq_f32(amv, vmaxq_f32(vabsq_f32(vcvt_f32_f16(vget_low_f16(hq))),
                                        vabsq_f32(vcvt_f32_f16(vget_high_f16(hq)))));
      }
      const float am = vmaxvq_f32(amv);
      sQ = am > 0.0f ? am / 32512.0f : 1.0f;
      inv = 1.0f / sQ;
      for (int d = 0; d < 128; d += 8) {
        const float16x8_t hq = vld1q_f16(q16 + d);
        int32x4_t h0, l0, h1, l1;
        A2taQ2Vec(vcvt_f32_f16(vget_low_f16(hq)), inv, &h0, &l0);
        A2taQ2Vec(vcvt_f32_f16(vget_high_f16(hq)), inv, &h1, &l1);
        vst1_s8(hi + d, A2taPack8(h0, h1));
        vst1_s8(lo + d, A2taPack8(l0, l1));
      }
    }
#else
    {
      float v[128];
      float am = 0.0f;
      for (int i = 0; i < 128; ++i) {
        v[i] = FdH2FFast(qn[h * 128 + i]);
        const float a = v[i] < 0.0f ? -v[i] : v[i];
        if (a > am) am = a;
      }
      sQ = am > 0.0f ? am / 32512.0f : 1.0f;
      inv = 1.0f / sQ;
      for (int i = 0; i < 128; ++i) {
        int h8 = 0, l8 = 0;
        FdQ2Pre(v[i], sQ, inv, &h8, &l8);
        hi[i] = static_cast<int8_t>(h8);
        lo[i] = static_cast<int8_t>(l8);
      }
    }
#endif
    const float fq =
        sQ * p->a2ta_sK[static_cast<size_t>(lay) * 8 + (h >> 1)] * p->scale;
    for (int i = 0; i < 64; ++i) pqk_l[64 * h + i] = fq;
  }
  std::memcpy(qka, qka_l, sizeof(qka_l));
  std::memcpy(pqk, pqk_l, sizeof(pqk_l));
  // 2) sm_param hdr for current L (uint32 ((L-1)<<16)|(L-1), 64 words)
  {
    float* sm = static_cast<float*>(d[3]);
    const uint32_t hdr = (static_cast<uint32_t>(L - 1) << 16) |
                         static_cast<uint32_t>(L - 1);
    uint32_t tmp[64];
    for (int i = 0; i < 64; ++i) tmp[i] = hdr;
    std::memcpy(sm + 3840, tmp, sizeof(tmp));
  }
  if (g_a2ta_prof) g_a2ta_p[3] += A2taNow() - kp0;
  const unsigned long long fi0 = g_a2ta_prof ? A2taNow() : 0;
  if (p->a2ta_cacheable) {
    // host-written inputs for this layer/step
    FdA2taFlush(p, qka, 4096);
    FdA2taFlush(p, pqk, 4096);
    FdA2taFlush(p, static_cast<float*>(d[3]) + 3840, 256);
  }
  if (g_a2ta_prof) g_a2ta_p[4] += A2taNow() - fi0;
  // 3) run the fused 7-segment supertask (masks=0: cacheability is managed
  //    explicitly above / below; the shared work buffers are kernel-only and
  //    never read by the host except the invalidated probs_i8/attn_lo/hi)
  double us = 0.0;
  int rc = 0;
  const unsigned long long r0 = g_a2ta_prof ? A2taNow() : 0;
  {
    std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
    if (p->a2ta_cacheable) {
      rc = SuperRunMasks(p->a2ta_kern, d, 0, 0, &us);
    } else {
      rc = SuperRun(p->a2ta_kern, d, &us);
    }
  }
  if (g_a2ta_prof) g_a2ta_p[5] += A2taNow() - r0;
  // probs_i8 / attn_lo / attn_hi live in non-cacheable shared buffers: no
  // invalidate needed before the host reads them.
  if (rc != 0) {
    fprintf(stderr, "FD_TASK_A: SuperRun failed rc=%d lay=%d\n", rc, lay);
    return false;
  }
  // 4) single-pass fixed-pscale trick: params_pv = sV/32512 (static), so the
  //    kernel output is attn/rowmax; read s_row from probs_i8 and rescale.
  //    Bulk-copy the kernel outputs (BPU memory) to locals, then one 4KB
  //    memcpy back into p->dec_attn.
  const unsigned long long po0 = g_a2ta_prof ? A2taNow() : 0;
  const uint8_t* probs = static_cast<const uint8_t*>(d[4]);
  uint16_t alo[1024], ahi[1024], out_l[2048];
  std::memcpy(alo, d[8], sizeof(alo));
  std::memcpy(ahi, d[11], sizeof(ahi));
  for (int h = 0; h < 16; ++h) {
    float srow = 0.0f;
    std::memcpy(&srow, probs + h * 1024 + 256, sizeof(srow));
    const float rowmax = srow * 32512.0f;
    const uint16_t* src = (h < 8) ? (alo + h * 128) : (ahi + (h - 8) * 128);
    uint16_t* dst = out_l + h * 128;
    for (int i = 0; i < 128; ++i) dst[i] = FdF2HFast(FdH2FFast(src[i]) * rowmax);
  }
  std::memcpy(p->dec_attn.data_ptr(), out_l, sizeof(out_l));
  if (g_a2ta_prof) g_a2ta_p[7] += A2taNow() - po0;
  const auto t1 = std::chrono::steady_clock::now();
  if (out_host_ns != nullptr) {
    *out_host_ns += static_cast<unsigned long long>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
            .count());
  }
  if (out_dev_ns != nullptr) {
    *out_dev_ns += static_cast<unsigned long long>(us * 1000.0);
  }
  return true;
}

// ===================== A3 decode pipeline (env: FLAGOS_S600_A3=1) =====================
// Production data flow per token / per layer:
//   P' (a3qkv8s_k: int8 A3 QKV matmuls + k qknorm -> q0/q1/k/v/kn)
//   -> A1 (a1q4b: qknorm+rope+amax -> qk_a/scales)
//   -> host QK4 writer (qk_b/pv_b/sm_param/params_qk; hidden under A1 in async)
//   -> A2 (a2qk4a: QK4 attention -> shared ATT directly)
//   -> T1 (o-proj + residual) -> T2 (gate/up + silu) -> T3 (down + residual + norm).
// Models live in the model package root (FLAGOS_S600_A3_MODELS); weights
// (W2 bcat/scale, A3 QKV slices, norm) in the weights root
// (FLAGOS_S600_A3_WEIGHTS, subdirs w2/ qkv/ norm/).  See
// docs/vendors/bpu/s600_a3_decode.md.  All A3 code is gated behind
// FLAGOS_S600_A3=1; the default (0) leaves every existing path untouched.
// Set FLAGOS_S600_A3_DEBUG_DIR (and the FLAGOS_S600_A3_SMOKE* / _LOAD=fixture /
// _NLAYERS / _RO / _CACHE_A2IN envs) only for developer smoke validation.
static Ai8AllocFn g_a3_alloc = nullptr;
static void (*g_a3_free)(uint64_t) = nullptr;
static bool g_a3_warned = false;

static bool A3EnvOn(const char* name, bool defval) {
  const char* e = std::getenv(name);
  if (e == nullptr || e[0] == '\0') return defval;
  return std::strcmp(e, "0") != 0;
}
static std::string A3EnvStr(const char* name, const std::string& defval) {
  const char* e = std::getenv(name);
  return (e != nullptr && e[0] != '\0') ? std::string(e) : defval;
}
static std::string A3ExpandHome(const std::string& path) {
  if (path.empty() || path[0] != '~') return path;
  const char* h = std::getenv("HOME");
  return std::string(h != nullptr ? h : "/tmp") + path.substr(1);
}
// A3 production default for FREE_F16: ON when A3 is enabled (28-layer arenas
// need the f16 q/k/v/o/gate/up/down tensors dropped), OFF when A3 is off (the
// legacy FD path needs them).  An explicit env value always wins.
static bool A3FreeF16Default() {
  const char* e = std::getenv("FLAGOS_S600_A3_FREE_F16");
  if (e != nullptr && e[0] != '\0') return std::strcmp(e, "0") != 0;
  return A3EnvOn("FLAGOS_S600_A3", false);
}
static bool A3CopyFileToDev(const std::string& path, void* dev, size_t bytes) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) return false;
  std::fseek(f, 0, SEEK_END);
  const long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  // These files represent entire fixed-size input slots. A short read would
  // otherwise leave part of the slot uninitialised and still enable decode.
  if (sz < 0 || static_cast<size_t>(sz) != bytes) {
    std::fclose(f);
    return false;
  }
  std::vector<uint8_t> tmp(static_cast<size_t>(sz));
  const size_t n = std::fread(tmp.data(), 1, tmp.size(), f);
  std::fclose(f);
  if (n != tmp.size()) return false;
  std::memcpy(dev, tmp.data(), tmp.size());
  return true;
}
static bool A3ReadRoles(const std::string& dir, std::map<std::string, int>* out);
static bool A3LoadTask(const std::string& dir, int nlay, FdA3Task* t,
                       std::string* err, int kind = 0) {
  t->loaded = false;
  t->kern = nullptr;
  t->slots = 0;
  t->arena = nullptr;
  t->sh_cache_arena = nullptr;
  t->layer_cache_arena = nullptr;
  SuperKernel* k = SuperLoad(dir, err);
  if (k == nullptr) return false;
  const int slots = SuperSlotCount(k);
  if (slots <= 0 || slots > 64) {
    *err = "bad slots";
    SuperFree(k);
    return false;
  }
  t->kern = k;
  t->slots = slots;
  t->sizes.assign(slots, 0);
  t->usage.assign(slots, 0);
  t->offs.assign(slots, 0);
  for (int i = 0; i < SuperNumBufs(k); ++i) {
    const int idx = SuperBufIndex(k, i);
    if (idx < 0 || idx >= slots) continue;
    t->sizes[idx] = static_cast<size_t>(SuperBufSize(k, i));
    t->usage[idx] = static_cast<uint32_t>(SuperBufUsage(k, i));
  }
  // usage==1 buffers (weights/ro/per-layer inputs) get a per-layer region;
  // usage!=1 buffers (scratch / outputs / aliases) are shared across layers
  // (layers run sequentially, consumers run before the next layer reuses them).
  // Task-internal scratch (never host-touched nor shared with another task) is
  // allocated BPU-cacheable; everything else stays non-cacheable (no cache
  // maintenance needed at task/host boundaries).
  //   kind: 1=P', 2=A1, 3=A2, 4=T1, 5=T2, 6=T3 (0=generic: none cacheable)
  std::vector<uint8_t> cache(static_cast<size_t>(slots), 0);
  {
    const char* cenv = std::getenv("FLAGOS_S600_A3_CACHE");
    const bool cache_on = cenv == nullptr || cenv[0] == '\0' || std::strcmp(cenv, "0") != 0;
    if (cache_on && kind >= 1 && kind <= 6) {
      std::map<std::string, int> roles;
      const bool has_roles = A3ReadRoles(dir, &roles);
      if (has_roles && kind >= 1 && kind <= 3) {
        static const char* kP[] = {"C", "ALIAS", "P", "S"};
        static const char* kA1[] = {"qn0", "qn1", "qn", "TH", "TL"};
        static const char* kA2[] = {"c_qk", "scores", "probs_i8", "a_pv", "c_pv",
                                    "params_pv"};
        static const char* kA2in[] = {"qk_b", "pv_b", "params_qk", "sm_param", "sv"};
        const char** names = kind == 1 ? kP : (kind == 2 ? kA1 : kA2);
        int nn = kind == 1 ? 4 : (kind == 2 ? 5 : 6);
        for (int j = 0; j < nn; ++j) {
          auto it = roles.find(names[j]);
          if (it != roles.end() && it->second >= 0 && it->second < slots)
            cache[static_cast<size_t>(it->second)] = 1;
        }
        if (kind == 3) {
          const char* ein = std::getenv("FLAGOS_S600_A3_CACHE_A2IN");
          if (ein != nullptr && std::strcmp(ein, "1") == 0) {
            for (int j = 0; j < 5; ++j) {
              auto it = roles.find(kA2in[j]);
              if (it != roles.end() && it->second >= 0 && it->second < slots)
                cache[static_cast<size_t>(it->second)] = 1;
            }
          }
        }
      } else if (!has_roles && kind >= 4 && kind <= 6) {
        static const int kWired[3][6] = {{2, 13, 5, 9, -1, -1},
                                         {12, 23, 24, 25, -1, -1},
                                         {16, 17, 19, 20, 21, 22}};
        for (int i = 0; i < slots; ++i) {
          if (t->usage[i] != 2) continue;
          bool wired = false;
          for (int j = 0; j < 6; ++j)
            if (kWired[kind - 4][j] == i) wired = true;
          if (!wired) cache[static_cast<size_t>(i)] = 1;
        }
      }
    }
  }
  size_t off = 0, shoff = 0, choff = 0, lcoff = 0;
  static const size_t kShFlag = static_cast<size_t>(1) << 62;
  static const size_t kCacheFlag = static_cast<size_t>(1) << 61;
  for (int i = 0; i < slots; ++i) {
    if (t->usage[i] == 1 && cache[static_cast<size_t>(i)] != 0) {
      lcoff = (lcoff + 255u) & ~static_cast<size_t>(255u);
      t->offs[i] = lcoff | kCacheFlag;
      lcoff += t->sizes[i];
    } else if (t->usage[i] == 1) {
      off = (off + 255u) & ~static_cast<size_t>(255u);
      t->offs[i] = off;
      off += t->sizes[i];
    } else if (cache[static_cast<size_t>(i)] != 0) {
      choff = (choff + 255u) & ~static_cast<size_t>(255u);
      t->offs[i] = choff | kShFlag | kCacheFlag;
      choff += t->sizes[i];
    } else {
      shoff = (shoff + 255u) & ~static_cast<size_t>(255u);
      t->offs[i] = shoff | kShFlag;
      shoff += t->sizes[i];
    }
  }
  t->layer_stride = (off + 4095u) & ~static_cast<size_t>(4095u);
  t->sh_stride = (shoff + 4095u) & ~static_cast<size_t>(4095u);
  t->sh_cache_stride = (choff + 4095u) & ~static_cast<size_t>(4095u);
  t->layer_cache_stride = (lcoff + 4095u) & ~static_cast<size_t>(4095u);
  t->aliases.clear();
  {
    const std::string ap = dir + "/alias.txt";
    FILE* f = std::fopen(ap.c_str(), "r");
    if (f != nullptr) {
      char line[256];
      while (std::fgets(line, sizeof(line), f) != nullptr) {
        long dst = -1, src = -1, delta = 0;
        if (std::sscanf(line, "alias %ld %ld %ld", &dst, &src, &delta) == 3 &&
            dst >= 0 && dst < slots && src >= 0 && src < slots) {
          t->aliases.push_back(dst);
          t->aliases.push_back(src);
          t->aliases.push_back(delta);
        }
      }
      std::fclose(f);
    }
  }
  const size_t total = t->layer_stride * static_cast<size_t>(nlay) + t->sh_stride;
  if (g_a3_alloc == nullptr) {
    *err = "no alloc fn";
    SuperFree(k);
    t->kern = nullptr;
    return false;
  }
  t->arena = reinterpret_cast<void*>(g_a3_alloc(total, 0));
  if (t->arena == nullptr) {
    char eb[96];
    std::snprintf(eb, sizeof(eb), "bpu alloc failed (need %.1f MB, %d layers)", total / 1048576.0, nlay);
    *err = eb;
    SuperFree(k);
    t->kern = nullptr;
    return false;
  }
  std::memset(t->arena, 0, total);
  if (t->sh_cache_stride > 0) {
    t->sh_cache_arena = reinterpret_cast<void*>(g_a3_alloc(t->sh_cache_stride, 1u));
    if (t->sh_cache_arena == nullptr) {
      g_a3_free(reinterpret_cast<uint64_t>(t->arena));
      t->arena = nullptr;
      *err = "cacheable shared alloc failed";
      SuperFree(k);
      t->kern = nullptr;
      return false;
    }
    std::memset(t->sh_cache_arena, 0, t->sh_cache_stride);
  }
  if (t->layer_cache_stride > 0) {
    const size_t lctotal = t->layer_cache_stride * static_cast<size_t>(nlay);
    t->layer_cache_arena = reinterpret_cast<void*>(g_a3_alloc(lctotal, 1u));
    if (t->layer_cache_arena == nullptr) {
      if (t->sh_cache_arena != nullptr)
        g_a3_free(reinterpret_cast<uint64_t>(t->sh_cache_arena));
      t->sh_cache_arena = nullptr;
      g_a3_free(reinterpret_cast<uint64_t>(t->arena));
      t->arena = nullptr;
      *err = "cacheable layer alloc failed";
      SuperFree(k);
      t->kern = nullptr;
      return false;
    }
    std::memset(t->layer_cache_arena, 0, lctotal);
  }
  t->devs.assign(nlay, std::vector<void*>(slots, nullptr));
  uint8_t* shbase = static_cast<uint8_t*>(t->arena) +
                    t->layer_stride * static_cast<size_t>(nlay);
  uint8_t* cbase = static_cast<uint8_t*>(t->sh_cache_arena);
  uint8_t* lcbase = static_cast<uint8_t*>(t->layer_cache_arena);
  for (int l = 0; l < nlay; ++l) {
    uint8_t* base =
        static_cast<uint8_t*>(t->arena) + t->layer_stride * static_cast<size_t>(l);
    for (int i = 0; i < slots; ++i) {
      const size_t o = t->offs[i];
      if (o & kShFlag) {
        t->devs[l][i] = (o & kCacheFlag) ? (cbase + (o & ~(kShFlag | kCacheFlag)))
                                         : (shbase + (o & ~kShFlag));
      } else if (o & kCacheFlag) {
        t->devs[l][i] = lcbase + t->layer_cache_stride * static_cast<size_t>(l) +
                        (o & ~kCacheFlag);
      } else {
        t->devs[l][i] = base + o;
      }
    }
    for (size_t a = 0; a + 2 < t->aliases.size(); a += 3) {
      const long d = t->aliases[a], s = t->aliases[a + 1],
                 dl = t->aliases[a + 2];
      t->devs[l][d] = static_cast<uint8_t*>(t->devs[l][s]) + dl;
    }
  }
  t->loaded = true;
  return true;
}
static void A3FreeTask(FdA3Task* t) {
  if (t->kern != nullptr) SuperFree(t->kern);
  if (t->arena != nullptr && g_a3_free != nullptr)
    g_a3_free(reinterpret_cast<uint64_t>(t->arena));
  if (t->sh_cache_arena != nullptr && g_a3_free != nullptr)
    g_a3_free(reinterpret_cast<uint64_t>(t->sh_cache_arena));
  if (t->layer_cache_arena != nullptr && g_a3_free != nullptr)
    g_a3_free(reinterpret_cast<uint64_t>(t->layer_cache_arena));
  t->kern = nullptr;
  t->arena = nullptr;
  t->sh_cache_arena = nullptr;
  t->layer_cache_arena = nullptr;
  t->sh_stride = 0;
  t->sh_cache_stride = 0;
  t->layer_cache_stride = 0;
  t->loaded = false;
  t->devs.clear();
}
// Release every A3 allocation and return the plan to the "not configured"
// state.  Safe on partially initialised plans and after an in-flight error:
// any queued stream work is drained before the arenas are freed.
static void A3Teardown(FdPlan* p) {
  if (p->a3_stream != nullptr) {
    (void)SuperStreamSync(p->a3_stream);
    SuperStreamDestroy(p->a3_stream);
    p->a3_stream = nullptr;
  }
  if (p->a3_ev_p != nullptr) {
    SuperEventDestroy(p->a3_ev_p);
    p->a3_ev_p = nullptr;
  }
  A3FreeTask(&p->a3_p);
  A3FreeTask(&p->a3_a);
  A3FreeTask(&p->a3_t1);
  A3FreeTask(&p->a3_t2);
  A3FreeTask(&p->a3_t3);
  A3FreeTask(&p->a3_a1);
  A3FreeTask(&p->a3_a2);
  if (p->a3_qktab_dev != nullptr && g_a3_free != nullptr)
    g_a3_free(reinterpret_cast<uint64_t>(p->a3_qktab_dev));
  p->a3_qktab_dev = nullptr;
  if (p->a3_shared != nullptr && g_a3_free != nullptr)
    g_a3_free(reinterpret_cast<uint64_t>(p->a3_shared));
  p->a3_shared = nullptr;
  p->a3_enabled = false;
  p->a3_wired = false;
  p->a3_nlayers = 0;
}

// ---- A3 quant: x(f16) -> rows [hi|lo|a2] (int8, 3*K) + s = amax/127 ----
#if defined(__aarch64__)
inline void A3QVec(float32x4_t x, float inv_s, int32x4_t* hi, int32x4_t* lo,
                   int32x4_t* a2) {
  const float32x4_t y = vmulq_n_f32(x, inv_s);
  int32x4_t h = vcvtnq_s32_f32(y);
  h = vminq_s32(vmaxq_s32(h, vdupq_n_s32(-127)), vdupq_n_s32(127));
  const float32x4_t res = vsubq_f32(y, vcvtq_f32_s32(h));
  const float32x4_t r256 = vmulq_n_f32(res, 256.0f);
  int32x4_t l = vcvtnq_s32_f32(r256);
  l = vminq_s32(vmaxq_s32(l, vdupq_n_s32(-128)), vdupq_n_s32(127));
  const float32x4_t res2 = vsubq_f32(r256, vcvtq_f32_s32(l));
  int32x4_t a = vcvtnq_s32_f32(vmulq_n_f32(res2, 4.0f));
  a = vminq_s32(vmaxq_s32(a, vdupq_n_s32(-2)), vdupq_n_s32(2));
  *hi = h;
  *lo = l;
  *a2 = a;
}
#endif
static void A3QuantF16(const uint16_t* x, int K, int8_t* out, float* out_s) {
  float amax = 0.0f;
#if defined(__aarch64__)
  float32x4_t vmax = vdupq_n_f32(0.0f);
  for (int d = 0; d + 8 <= K; d += 8) {
    const float16x8_t h = vld1q_f16(reinterpret_cast<const __fp16*>(x + d));
    const float32x4_t a = vabsq_f32(vcvt_f32_f16(vget_low_f16(h)));
    const float32x4_t b = vabsq_f32(vcvt_f32_f16(vget_high_f16(h)));
    vmax = vmaxq_f32(vmax, vmaxq_f32(a, b));
  }
  amax = vmaxvq_f32(vmax);
#else
  for (int d = 0; d < K; ++d) {
    const float v = std::fabs(FdH2F(x[d]));
    amax = v > amax ? v : amax;
  }
#endif
  const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
  const float inv = 1.0f / s;
  *out_s = s;
  int8_t* hi = out;
  int8_t* lo = out + K;
  int8_t* a2 = out + 2 * K;
#if defined(__aarch64__)
  for (int d = 0; d + 8 <= K; d += 8) {
    const float16x8_t h = vld1q_f16(reinterpret_cast<const __fp16*>(x + d));
    int32x4_t h0, l0, a0, h1, l1, a1;
    A3QVec(vcvt_f32_f16(vget_low_f16(h)), inv, &h0, &l0, &a0);
    A3QVec(vcvt_f32_f16(vget_high_f16(h)), inv, &h1, &l1, &a1);
    vst1_s8(hi + d, A2taPack8(h0, h1));
    vst1_s8(lo + d, A2taPack8(l0, l1));
    vst1_s8(a2 + d, A2taPack8(a0, a1));
  }
#else
  for (int d = 0; d < K; ++d) {
    const float y = FdH2F(x[d]) * inv;
    int h = static_cast<int>(std::nearbyintf(y));
    if (h > 127) h = 127;
    if (h < -127) h = -127;
    const float res = y - static_cast<float>(h);
    const float r256 = res * 256.0f;
    int l = static_cast<int>(std::nearbyintf(r256));
    if (l > 127) l = 127;
    if (l < -128) l = -128;
    const float res2 = r256 - static_cast<float>(l);
    int a = static_cast<int>(std::nearbyintf(res2 * 4.0f));
    if (a > 2) a = 2;
    if (a < -2) a = -2;
    hi[d] = static_cast<int8_t>(h);
    lo[d] = static_cast<int8_t>(l);
    a2[d] = static_cast<int8_t>(a);
  }
#endif
}

// ---- shared activation connector offsets (inside p->a3_shared) ----
static const size_t kA3ShX = 0;         // T1 X / T3 X2   (f16 1024, 8KB slot)
static const size_t kA3ShAtt = 8192;    // T1 ATT         (f16 2048, 8KB slot)
static const size_t kA3ShAout = 16384;  // T1 AOUT -> T2  (48KB)
static const size_t kA3ShX1 = 65536;    // T1 X1 -> T3    (2KB)
static const size_t kA3ShHn = 67584;    // T3 HN out      (2KB)
static const size_t kA3ShAct = 69632;   // T2 ACT[0..2] -> T3 AC[0..2] (3x8KB)
static const size_t kA3ShAq3 = 94208;   // P' Aq3         (16KB)
static const size_t kA3ShBytes = 114688;

static void A3BuildRo(const float* sB, int N, uint8_t* dst) {
  // ro[c] = [0, sB[c%N]/4096, 1, 0] for c in 0..2N-1 (T1/T2/T3 convention)
  std::vector<float> ro(static_cast<size_t>(2 * N) * 4);
  for (int c = 0; c < 2 * N; ++c) {
    ro[4 * c + 0] = 0.0f;
    ro[4 * c + 1] = sB[c % N] * (1.0f / 4096.0f);
    ro[4 * c + 2] = 1.0f;
    ro[4 * c + 3] = 0.0f;
  }
  std::memcpy(dst, ro.data(), ro.size() * sizeof(float));
}
static bool A3LoadF32(const std::string& path, int n, std::vector<float>* out) {
  out->assign(static_cast<size_t>(n), 0.0f);
  FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) return false;
  const size_t got = std::fread(out->data(), sizeof(float), static_cast<size_t>(n), f);
  std::fclose(f);
  return got == static_cast<size_t>(n);
}
// Load a [K, 2*Ntot] bcat and write cols [c0,c0+N) (hi) + [Ntot+c0, Ntot+c0+N)
// (lo) as [K, 2N] rows into dst (K==Ksrc contiguous copy allowed).
static bool A3LoadBcatCols(const std::string& path, int K, int Ntot, int c0,
                           int N, void* dst) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) return false;
  const size_t row_bytes = static_cast<size_t>(2 * Ntot);
  std::vector<uint8_t> src(row_bytes * static_cast<size_t>(K));
  const size_t got = std::fread(src.data(), 1, src.size(), f);
  std::fclose(f);
  if (got != src.size()) return false;
  uint8_t* d = static_cast<uint8_t*>(dst);
  for (int k = 0; k < K; ++k) {
    std::memcpy(d + static_cast<size_t>(k) * 2 * N,
                src.data() + static_cast<size_t>(k) * row_bytes + c0,
                static_cast<size_t>(N));
    std::memcpy(d + static_cast<size_t>(k) * 2 * N + N,
                src.data() + static_cast<size_t>(k) * row_bytes + Ntot + c0,
                static_cast<size_t>(N));
  }
  return true;
}
static bool A3LoadBcatRows(const std::string& path, int Ktot, int Ntot,
                           int k0, int K, void* dst) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) return false;
  const size_t row_bytes = static_cast<size_t>(2 * Ntot);
  std::fseek(f, static_cast<long>(static_cast<size_t>(k0) * row_bytes), SEEK_SET);
  std::vector<uint8_t> tmp(row_bytes * static_cast<size_t>(K));
  const size_t got = std::fread(tmp.data(), 1, tmp.size(), f);
  std::fclose(f);
  if (got != tmp.size()) return false;
  std::memcpy(dst, tmp.data(), tmp.size());
  return true;
}

// ---- P' binding: parse bufroles.txt, support static (Wq0..) and split (Whi/Wlo) ----
static bool A3ReadRoles(const std::string& dir, std::map<std::string, int>* out) {
  out->clear();
  FILE* f = std::fopen((dir + "/bufroles.txt").c_str(), "r");
  if (f == nullptr) return false;
  char line[256];
  while (std::fgets(line, sizeof(line), f) != nullptr) {
    int idx = -1;
    char name[64];
    if (std::sscanf(line, "%d %63s", &idx, name) == 2 && idx >= 0)
      (*out)[name] = idx;
  }
  std::fclose(f);
  return !out->empty();
}
static bool A3InitPLayout(FdPlan* p, const std::string& pdir, std::string* err) {
  static const char* kS[4] = {"q0", "q1", "k", "v"};
  std::map<std::string, int> m;
  if (!A3ReadRoles(pdir, &m)) {
    *err = "P' bufroles.txt missing";
    return false;
  }
  const int slots = p->a3_p.slots;
  auto need = [&](const char* name, int* out) {
    auto it = m.find(name);
    if (it == m.end() || it->second < 0 || it->second >= slots) {
      *err = std::string("P' bufroles: missing/invalid role ") + name;
      return false;
    }
    *out = it->second;
    return true;
  };
  auto opt = [&](const char* name, int* out) {
    auto it = m.find(name);
    if (it == m.end()) {
      *out = -1;
      return true;
    }
    if (it->second < 0 || it->second >= slots) {
      *err = std::string("P' bufroles: invalid role ") + name;
      return false;
    }
    *out = it->second;
    return true;
  };
  if (!need("Aq3", &p->a3_p_i_aq3)) return false;
  if (m.count("Wq0")) {
    p->a3_p_layout = 1;
    const char* w[4] = {"Wq0", "Wq1", "Wk", "Wv"};
    for (int i = 0; i < 4; ++i) {
      if (!need(w[i], &p->a3_p_i_w[i][0])) return false;
      p->a3_p_i_w[i][1] = -1;
      const std::string ro = std::string("ro_") + kS[i];
      if (!need(ro.c_str(), &p->a3_p_i_ro[i])) return false;
      if (!need(kS[i], &p->a3_p_i_out[i])) return false;
    }
  } else if (m.count("Whi_q0")) {
    p->a3_p_layout = 2;
    const char* w[4] = {"q0", "q1", "k", "v"};
    for (int i = 0; i < 4; ++i) {
      const std::string whi = std::string("Whi_") + w[i];
      const std::string wlo = std::string("Wlo_") + w[i];
      const std::string ro = std::string("ro_") + w[i];
      if (!need(whi.c_str(), &p->a3_p_i_w[i][0]) ||
          !need(wlo.c_str(), &p->a3_p_i_w[i][1]) ||
          !need(ro.c_str(), &p->a3_p_i_ro[i]) ||
          !need(w[i], &p->a3_p_i_out[i]))
        return false;
    }
  } else {
    *err = "P' bufroles: neither Wq0 nor Whi_q0 found";
    return false;
  }
  if (!opt("ktab", &p->a3_p_i_ktab) || !opt("kn", &p->a3_p_i_kn)) return false;
  return true;
}
// P' weights: qdir has layXX_{q0,q1,k,v}_{Whi,Wlo,scale}.bin (A3 QKV export).
static bool A3LoadPWeights(FdPlan* p, int nlay, const std::string& qdir,
                           int* n_loaded, std::string* fail_path = nullptr) {
  static const char* kSlice[4] = {"q0", "q1", "k", "v"};
  const bool split = (p->a3_p_layout == 2);
  if (!p->a3_p_ro_static)
    p->a3_qkv_sB.assign(static_cast<size_t>(nlay) * 4 * 1024, 0.0f);
  int loaded = 0;
  std::vector<int8_t> whi(1048576), wlo(1048576), bcat(2097152);
  auto note_fail = [&](const std::string& path) {
    if (fail_path != nullptr) *fail_path = path;
  };
  for (int l = 0; l < nlay; ++l) {
    bool ok = true;
    for (int i = 0; i < 4 && ok; ++i) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "/lay%02d_%s_Whi.bin", l, kSlice[i]);
      if (qdir.empty()) {
        note_fail("<FLAGOS_S600_A3_QKV_WEIGHTS is empty>");
        ok = false;
        break;
      }
      FILE* f = std::fopen((qdir + buf).c_str(), "rb");
      if (f == nullptr) {
        note_fail(qdir + buf);
        ok = false;
        break;
      }
      ok = std::fread(whi.data(), 1, whi.size(), f) == whi.size();
      std::fclose(f);
      if (!ok) {
        note_fail(qdir + buf);
        break;
      }
      std::snprintf(buf, sizeof(buf), "/lay%02d_%s_Wlo.bin", l, kSlice[i]);
      f = std::fopen((qdir + buf).c_str(), "rb");
      if (f == nullptr) {
        note_fail(qdir + buf);
        ok = false;
        break;
      }
      ok = std::fread(wlo.data(), 1, wlo.size(), f) == wlo.size();
      std::fclose(f);
      if (!ok) {
        note_fail(qdir + buf);
        break;
      }
      std::vector<float> sB;
      std::snprintf(buf, sizeof(buf), "/lay%02d_%s_scale.bin", l, kSlice[i]);
      if (!A3LoadF32(qdir + buf, 1024, &sB)) {
        note_fail(qdir + buf);
        ok = false;
        break;
      }
      if (split) {
        std::memcpy(p->a3_p.devs[l][p->a3_p_i_w[i][0]], whi.data(), whi.size());
        std::memcpy(p->a3_p.devs[l][p->a3_p_i_w[i][1]], wlo.data(), wlo.size());
        if (p->a3_p_ro_static) {
          // static ro: 1024 rows x 4 f32: [0, sB/4096, 1, 0]  (16KB)
          std::vector<float> ro(1024 * 4);
          for (int r = 0; r < 1024; ++r) {
            ro[4 * r] = 0.0f; ro[4 * r + 1] = sB[r] * (1.0f / 4096.0f);
            ro[4 * r + 2] = 1.0f; ro[4 * r + 3] = 0.0f;
          }
          std::memcpy(p->a3_p.devs[l][p->a3_p_i_ro[i]], ro.data(), ro.size() * 4);
        } else {
          std::memcpy(&p->a3_qkv_sB[(static_cast<size_t>(l) * 4 + i) * 1024],
                      sB.data(), 1024 * sizeof(float));
        }
      } else {
        // static bcat layout: W [K=1024, 2N=2048] row k = [Whi[k,:] | Wlo[k,:]]
        for (int k = 0; k < 1024; ++k) {
          std::memcpy(&bcat[static_cast<size_t>(k) * 2048], &whi[static_cast<size_t>(k) * 1024], 1024);
          std::memcpy(&bcat[static_cast<size_t>(k) * 2048 + 1024], &wlo[static_cast<size_t>(k) * 1024], 1024);
        }
        std::memcpy(p->a3_p.devs[l][p->a3_p_i_w[i][0]], bcat.data(), bcat.size());
        // static ro: 2048 rows x 4 f32: [0, sB[r%1024]/4096, 1, 0] (32KB)
        std::vector<float> ro(2048 * 4);
        for (int r = 0; r < 2048; ++r) {
          ro[4 * r] = 0.0f; ro[4 * r + 1] = sB[r % 1024] * (1.0f / 4096.0f);
          ro[4 * r + 2] = 1.0f; ro[4 * r + 3] = 0.0f;
        }
        std::memcpy(p->a3_p.devs[l][p->a3_p_i_ro[i]], ro.data(), ro.size() * 4);
      }
    }
    if (ok) ++loaded;
  }
  *n_loaded = loaded;
  return loaded == nlay;
}
// ---- T1/T2/T3 real weights: w2/ (O/gate/up/down bcat+scale) + norm/ ----
static bool A3LoadTWeightsReal(FdPlan* p, int nlay, const std::string& wdir,
                               const std::string& ndir, std::string* msg,
                               std::string* fail_path = nullptr) {
  int ok_t1 = 0, ok_t2 = 0, ok_t3 = 0;
  std::vector<float> sB;
  auto note_fail = [&](const std::string& path) {
    if (fail_path != nullptr) *fail_path = path;
  };
  for (int l = 0; l < nlay; ++l) {
    char path[512], path2[512];
    // ---- T1: WO=o_bcat(2048x2048), RO from o_scale, PW=postnorm ----
    if (p->a3_t1.loaded) {
      std::snprintf(path, sizeof(path), "%s/lay%02d_o_bcat.bin", wdir.c_str(), l);
      std::snprintf(path2, sizeof(path2), "%s/lay%02d_o_scale.bin", wdir.c_str(), l);
      bool ok = A3CopyFileToDev(path, p->a3_t1.devs[l][0], 4194304);
      if (!ok) {
        note_fail(path);
      } else {
        ok = A3LoadF32(path2, 1024, &sB);
        if (!ok) note_fail(path2);
      }
      if (ok) {
        A3BuildRo(sB.data(), 1024, static_cast<uint8_t*>(p->a3_t1.devs[l][1]));
        std::snprintf(path, sizeof(path), "%s/lay%02d_postnorm.bin", ndir.c_str(), l);
        ok = A3CopyFileToDev(path, p->a3_t1.devs[l][11], 2048);
        if (!ok) note_fail(path);
      }
      if (ok) ++ok_t1;
    }
    // ---- T2: gate/up chunks (K=1024,N=3072 -> 3 chunks of N=1024) ----
    if (p->a3_t2.loaded) {
      bool ok = true;
      for (int j = 0; j < 3 && ok; ++j) {
        std::snprintf(path, sizeof(path), "%s/lay%02d_gate_bcat.bin", wdir.c_str(), l);
        ok = A3LoadBcatCols(path, 1024, 3072, j * 1024, 1024, p->a3_t2.devs[l][j]);
        if (!ok) { note_fail(path); break; }
        std::snprintf(path2, sizeof(path2), "%s/lay%02d_gate_scale.bin", wdir.c_str(), l);
        ok = A3LoadF32(path2, 3072, &sB);
        if (ok) {
          std::vector<float> sub(sB.begin() + j * 1024, sB.begin() + (j + 1) * 1024);
          A3BuildRo(sub.data(), 1024, static_cast<uint8_t*>(p->a3_t2.devs[l][6 + j]));
        } else {
          note_fail(path2);
          break;
        }
        std::snprintf(path, sizeof(path), "%s/lay%02d_up_bcat.bin", wdir.c_str(), l);
        ok = A3LoadBcatCols(path, 1024, 3072, j * 1024, 1024, p->a3_t2.devs[l][3 + j]);
        if (!ok) { note_fail(path); break; }
        std::snprintf(path2, sizeof(path2), "%s/lay%02d_up_scale.bin", wdir.c_str(), l);
        ok = A3LoadF32(path2, 3072, &sB);
        if (ok) {
          std::vector<float> sub(sB.begin() + j * 1024, sB.begin() + (j + 1) * 1024);
          A3BuildRo(sub.data(), 1024, static_cast<uint8_t*>(p->a3_t2.devs[l][9 + j]));
        } else {
          note_fail(path2);
          break;
        }
      }
      if (ok) ++ok_t2;
    }
    // ---- T3: down chunks (K=3072,N=1024 -> 3 chunks K=1024) ----
    if (p->a3_t3.loaded) {
      bool ok = true;
      std::snprintf(path, sizeof(path), "%s/lay%02d_down_bcat.bin", wdir.c_str(), l);
      for (int j = 0; j < 3 && ok; ++j) {
        ok = A3LoadBcatRows(path, 3072, 1024, j * 1024, 1024, p->a3_t3.devs[l][j]);
        if (!ok) note_fail(path);
      }
      std::snprintf(path2, sizeof(path2), "%s/lay%02d_down_scale.bin", wdir.c_str(), l);
      if (ok) {
        ok = A3LoadF32(path2, 1024, &sB);
        if (!ok) note_fail(path2);
      }
      if (ok) {
        A3BuildRo(sB.data(), 1024, static_cast<uint8_t*>(p->a3_t3.devs[l][3]));
      }
      // NW: next layer input_norm, or final_norm for the last layer
      if (ok) {
        if (l + 1 < nlay)
          std::snprintf(path, sizeof(path), "%s/lay%02d_inputnorm.bin", ndir.c_str(), l + 1);
        else
          std::snprintf(path, sizeof(path), "%s/final_norm.bin", ndir.c_str());
        ok = A3CopyFileToDev(path, p->a3_t3.devs[l][18], 2048);
        if (!ok) note_fail(path);
      }
      if (ok) ++ok_t3;
    }
  }
  char b[160];
  std::snprintf(b, sizeof(b), "t1=%d/%d t2=%d/%d t3=%d/%d", ok_t1, nlay, ok_t2, nlay, ok_t3, nlay);
  *msg = b;
  return ok_t1 == nlay && ok_t2 == nlay && ok_t3 == nlay;
}
static bool A3LoadTFix(FdPlan* p, int nlay, const std::string& fixdir,
                       std::string* fail_path = nullptr) {
  bool ok = true;
  auto copy = [&](const std::string& path, void* dst, size_t max_bytes) {
    if (!ok) return;
    ok = A3CopyFileToDev(path, dst, max_bytes);
    if (!ok && fail_path != nullptr) *fail_path = path;
  };
  if (p->a3_t1.loaded) {
    copy(fixdir + "/a3_t1/in_0.bin", p->a3_t1.devs[0][0], 4194304);
    copy(fixdir + "/a3_t1/in_1.bin", p->a3_t1.devs[0][1], 32768);
    copy(fixdir + "/a3_t1/in_11.bin", p->a3_t1.devs[0][11], 2048);
  }
  if (p->a3_t2.loaded) {
    for (int j = 0; j < 3; ++j) {
      char b[64];
      std::snprintf(b, sizeof(b), "/a3_t2/in_%d.bin", j);
      copy(fixdir + b, p->a3_t2.devs[0][j], 2097152);
      std::snprintf(b, sizeof(b), "/a3_t2/in_%d.bin", 3 + j);
      copy(fixdir + b, p->a3_t2.devs[0][3 + j], 2097152);
      std::snprintf(b, sizeof(b), "/a3_t2/in_%d.bin", 6 + j);
      copy(fixdir + b, p->a3_t2.devs[0][6 + j], 32768);
      std::snprintf(b, sizeof(b), "/a3_t2/in_%d.bin", 9 + j);
      copy(fixdir + b, p->a3_t2.devs[0][9 + j], 32768);
    }
  }
  if (p->a3_t3.loaded) {
    for (int j = 0; j < 3; ++j) {
      char b[64];
      std::snprintf(b, sizeof(b), "/a3_t3/in_%d.bin", j);
      copy(fixdir + b, p->a3_t3.devs[0][j], 2097152);
    }
    copy(fixdir + "/a3_t3/in_3.bin", p->a3_t3.devs[0][3], 32768);
    copy(fixdir + "/a3_t3/in_18.bin", p->a3_t3.devs[0][18], 2048);
  }
  return ok;
}

static int A3Run(FdA3Task* t, int lay, double* us) {
  std::lock_guard<std::recursive_mutex> lock(RuntimeMutex());
  return SuperRunMasks(t->kern, t->devs[lay].data(), 0, 0, us);
}
static int A3RunAsync(FdA3Task* t, int lay, void* stream) {
  return SuperRunAsync(t->kern, t->devs[lay].data(), 0, 0, stream);
}

// Host A3 pre-quant of p->a3_hnorm[1024] -> P'.Aq3 (+ ro only in dynamic mode).
// Static-ro P' (T1/T2/T3 convention): Aq3 rows [hi|lo|a2] (3KB) + s=amax/127
// replicated 256x (1KB) at Aq3[3K]; ro is init-only.
static void A3QuantHidden(FdPlan* p, int lay) {
  if (!p->a3_p.loaded) return;
  std::vector<int8_t> A(3 * 1024);
  float s = 0.0f;
  A3QuantF16(p->a3_hnorm.data(), 1024, A.data(), &s);
  uint8_t* aq = static_cast<uint8_t*>(p->a3_p.devs[lay][p->a3_p_i_aq3]);
  std::memcpy(aq, A.data(), A.size());
  if (p->a3_p_ro_static) {
    std::vector<float> sv(256, s);
    std::memcpy(aq + 3 * 1024, sv.data(), 1024);
    return;
  }
  const float sA = s / 256.0f;
  std::vector<float> tmp(4096);
  for (int i = 0; i < 4; ++i) {
    const float* sB = &p->a3_qkv_sB[(static_cast<size_t>(lay) * 4 + i) * 1024];
    for (int r = 0; r < 1024; ++r) {
      tmp[4 * r + 0] = 0.0f;
      tmp[4 * r + 1] = sA * sB[r];
      tmp[4 * r + 2] = 1.0f;
      tmp[4 * r + 3] = 0.0f;
    }
    std::memcpy(p->a3_p.devs[lay][p->a3_p_i_ro[i]], tmp.data(), tmp.size() * sizeof(float));
  }
}
// ---- split A' (A1 + host KV/params write + A2 = QK4 task-A) ----
#define A3_NPOS 64
// Host writer: kn (A1 output, f16 8x128) + v (P' output, f16 8x128) ->
//   qk_b 20-slot QK4 layout [slot][128][64]: 0..7 Khi0..7, 8 Khi0, 9 Khi7,
//                                            10..17 Klo0..7, 18 Klo0, 19 Klo1
//   pv_b 24-slot [3g+{0,1,2}][64][128] {Vhi,Vhi,Vlo}
//   sm_param header f32[3840..3904] = uint32((L-1)<<16|(L-1)), L = pos+1
static bool A3HostAttnWriteRaw(FdPlan* p, int lay, int pos, const void* knptr,
                               const void* vptr) {
  if (p == nullptr || knptr == nullptr || vptr == nullptr) return false;
  if (lay < 0 || lay >= p->a3_nlayers || pos < 0 || pos >= A3_NPOS) return false;
  const int max_slot = std::max(
      {p->a3_a2_i_qkb, p->a3_a2_i_pvb, p->a3_a2_i_sm, p->a3_a2_i_alo,
       p->a3_a2_i_ahi});
  if (max_slot < 0 || p->a3_a2.devs.empty() ||
      p->a3_a2.devs[static_cast<size_t>(lay)].size() <=
          static_cast<size_t>(max_slot))
    return false;
  if (p->a3_sK.size() < (static_cast<size_t>(lay) + 1) * 8 ||
      p->a3_sV.size() < (static_cast<size_t>(lay) + 1) * 8)
    return false;
  uint8_t* __restrict qk =
      static_cast<uint8_t*>(p->a3_a2.devs[lay][p->a3_a2_i_qkb]);
  uint8_t* __restrict pv =
      static_cast<uint8_t*>(p->a3_a2.devs[lay][p->a3_a2_i_pvb]);
  uint16_t kh[1024], vh[1024];
  std::memcpy(kh, knptr, sizeof(kh));
  std::memcpy(vh, vptr, sizeof(vh));
  const float* sKa = &p->a3_sK[static_cast<size_t>(lay) * 8];
  const float* sVa = &p->a3_sV[static_cast<size_t>(lay) * 8];
  int8_t khi[128], klo[128], vhi[128], vlo[128];
  for (int g = 0; g < 8; ++g) {
    const float sK = sKa[g], sV = sVa[g];
    const float invK = 1.0f / sK, invV = 1.0f / sV;
#if defined(__aarch64__)
    {
      const __fp16* kg16 = reinterpret_cast<const __fp16*>(kh + g * 128);
      const __fp16* vg16 = reinterpret_cast<const __fp16*>(vh + g * 128);
      for (int d = 0; d < 128; d += 8) {
        const float16x8_t hk = vld1q_f16(kg16 + d);
        const float16x8_t hv = vld1q_f16(vg16 + d);
        int32x4_t h0, l0, h1, l1;
        A2taQ2Vec(vcvt_f32_f16(vget_low_f16(hk)), invK, &h0, &l0);
        A2taQ2Vec(vcvt_f32_f16(vget_high_f16(hk)), invK, &h1, &l1);
        vst1_s8(khi + d, A2taPack8(h0, h1));
        vst1_s8(klo + d, A2taPack8(l0, l1));
        A2taQ2Vec(vcvt_f32_f16(vget_low_f16(hv)), invV, &h0, &l0);
        A2taQ2Vec(vcvt_f32_f16(vget_high_f16(hv)), invV, &h1, &l1);
        vst1_s8(vhi + d, A2taPack8(h0, h1));
        vst1_s8(vlo + d, A2taPack8(l0, l1));
      }
    }
#else
    {
      const uint16_t* __restrict kg = kh + g * 128;
      const uint16_t* __restrict vg = vh + g * 128;
      for (int d = 0; d < 128; ++d) {
        int h8 = 0, l8 = 0;
        FdQ2Pre(FdH2FFast(kg[d]), sK, invK, &h8, &l8);
        khi[d] = static_cast<int8_t>(h8);
        klo[d] = static_cast<int8_t>(l8);
        FdQ2Pre(FdH2FFast(vg[d]), sV, invV, &h8, &l8);
        vhi[d] = static_cast<int8_t>(h8);
        vlo[d] = static_cast<int8_t>(l8);
      }
    }
#endif
    uint8_t* qh0 = qk + static_cast<size_t>(g) * 8192 + pos;
    uint8_t* ql0 = qk + static_cast<size_t>(10 + g) * 8192 + pos;
    uint8_t* qhx1 = (g == 0) ? qk + 8 * 8192 + pos : nullptr;
    uint8_t* qhx2 = (g == 7) ? qk + 9 * 8192 + pos : nullptr;
    uint8_t* qlx1 = (g == 0) ? qk + 18 * 8192 + pos : nullptr;
    uint8_t* qlx2 = (g == 1) ? qk + 19 * 8192 + pos : nullptr;
    for (int d = 0; d < 128; ++d) {
      const size_t o = static_cast<size_t>(d) * 64;
      qh0[o] = static_cast<uint8_t>(khi[d]);
      ql0[o] = static_cast<uint8_t>(klo[d]);
      if (qhx1 != nullptr) qhx1[o] = static_cast<uint8_t>(khi[d]);
      if (qhx2 != nullptr) qhx2[o] = static_cast<uint8_t>(khi[d]);
      if (qlx1 != nullptr) qlx1[o] = static_cast<uint8_t>(klo[d]);
      if (qlx2 != nullptr) qlx2[o] = static_cast<uint8_t>(klo[d]);
    }
    uint8_t* p0 = pv + (static_cast<size_t>(3 * g + 0) * 64 + pos) * 128;
    uint8_t* p1 = pv + (static_cast<size_t>(3 * g + 1) * 64 + pos) * 128;
    uint8_t* p2 = pv + (static_cast<size_t>(3 * g + 2) * 64 + pos) * 128;
    std::memcpy(p0, vhi, 128);
    std::memcpy(p1, vhi, 128);
    std::memcpy(p2, vlo, 128);
  }
  {
    float* sm = static_cast<float*>(p->a3_a2.devs[lay][p->a3_a2_i_sm]);
    if (sm == nullptr) return false;
    const uint32_t hdr =
        (static_cast<uint32_t>(pos) << 16) | static_cast<uint32_t>(pos);
    uint32_t tmp[64];
    for (int i = 0; i < 64; ++i) tmp[i] = hdr;
    std::memcpy(sm + 3840, tmp, sizeof(tmp));
  }
  return true;
}
// params_qk from A1 online sQ (= 1/inv in the scales buffer) * calibrated sK * scale
static bool A3WriteParamsQK(FdPlan* p, int lay) {
  if (p->a3_a1_i_scales < 0) return true;
  if (lay < 0 || lay >= p->a3_nlayers || p->a3_a1.devs.empty() ||
      p->a3_a2.devs.empty() ||
      p->a3_a1.devs[static_cast<size_t>(lay)].size() <=
          static_cast<size_t>(p->a3_a1_i_scales) ||
      p->a3_a2.devs[static_cast<size_t>(lay)].size() <=
          static_cast<size_t>(p->a3_a2_i_pqk) ||
      p->a3_sK.size() < (static_cast<size_t>(lay) + 1) * 8)
    return false;
  const float* sc =
      static_cast<const float*>(p->a3_a1.devs[lay][p->a3_a1_i_scales]);
  void* dst = p->a3_a2.devs[lay][p->a3_a2_i_pqk];
  if (sc == nullptr || dst == nullptr) return false;
  const float* sK = &p->a3_sK[static_cast<size_t>(lay) * 8];
  float pq[16 * 64];
  for (int h = 0; h < 16; ++h) {
    const int idx = 256 * (h / 4) + 64 * ((h % 4) / 2) + 32 * (h % 2);
    const float inv = sc[idx];
    const float sQ = inv != 0.0f ? (1.0f / inv) : 1.0f;
    const float fq = sQ * sK[h >> 1] * p->scale;
    for (int i = 0; i < 64; ++i) pq[64 * h + i] = fq;
  }
  std::memcpy(dst, pq, sizeof(pq));
  return true;
}
static bool A3HostAttnWrite(FdPlan* p, int lay, int pos) {
  if (p == nullptr || lay < 0 || lay >= p->a3_nlayers) return false;
  if (p->a3_kn_from_p && (p->a3_p_i_kn < 0 || p->a3_p_i_out[3] < 0))
    return false;
  if (!p->a3_kn_from_p && p->a3_a1_i_kn < 0) return false;
  if (p->a3_p.devs.empty() ||
      p->a3_p.devs[static_cast<size_t>(lay)].size() <=
          static_cast<size_t>(std::max(p->a3_p_i_out[3], p->a3_p_i_kn)))
    return false;
  if (!p->a3_kn_from_p &&
      (p->a3_a1.devs.empty() ||
       p->a3_a1.devs[static_cast<size_t>(lay)].size() <=
           static_cast<size_t>(p->a3_a1_i_kn)))
    return false;
  const void* kn = p->a3_kn_from_p
                       ? p->a3_p.devs[lay][p->a3_p_i_kn]
                       : p->a3_a1.devs[lay][p->a3_a1_i_kn];
  return A3HostAttnWriteRaw(p, lay, pos, kn,
                            p->a3_p.devs[lay][p->a3_p_i_out[3]]);
}
// A2 host-written inputs are cacheable; invalidate their BPU cache lines right
// before A2 runs (host just wrote DDR: qk_b, pv_b, params_qk, sm_param).
static void A3Inval(FdPlan* p, const void* ptr, size_t n) {
  if (p->a3_sym_flush != nullptr && ptr != nullptr)
    reinterpret_cast<Ai8FlushFn>(p->a3_sym_flush)(
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)), n, kAi8Inval);
}
static void A3Clean(FdPlan* p, const void* ptr, size_t n) {
  if (p->a3_sym_flush != nullptr && ptr != nullptr)
    reinterpret_cast<Ai8FlushFn>(p->a3_sym_flush)(
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)), n, kAi8Clean);
}
static bool A3PreA2Inval(FdPlan* p, int lay) {
  if (!p->a3_wired || !p->a3_cache_a2in) return true;
  if (p->a3_sym_flush == nullptr) return false;
  if (lay < 0 || lay >= p->a3_nlayers || p->a3_a2.devs.empty() ||
      p->a3_a2.devs[static_cast<size_t>(lay)].size() <=
          static_cast<size_t>(std::max({p->a3_a2_i_qkb, p->a3_a2_i_pvb,
                                        p->a3_a2_i_pqk, p->a3_a2_i_sm})))
    return false;
  A3Inval(p, p->a3_a2.devs[lay][p->a3_a2_i_qkb], 163840);
  A3Inval(p, p->a3_a2.devs[lay][p->a3_a2_i_pvb], 196608);
  A3Inval(p, p->a3_a2.devs[lay][p->a3_a2_i_pqk], 16384);
  A3Inval(p, p->a3_a2.devs[lay][p->a3_a2_i_sm], 16384);
  return true;
}
// Copy the current (layer,pos) rope/qknorm tables into the fixed per-layer
// qtab/ktab buffers (P'.ktab for a3qkv8s_k, A1 qtab/ktab when present).
// Keeping device pointers constant per layer is essential: s600ops caches
// EXT bindings by exact pointer set, and varying qtab/ktab per token would
// make every A1/P' call a binding miss (~+60-120us/call).
static bool A3CopyTables(FdPlan* p, int lay, int pos) {
  if (p == nullptr || p->a3_qktab_dev == nullptr || lay < 0 ||
      lay >= p->a3_nlayers || pos < 0 || pos >= A3_NPOS)
    return false;
  const uint8_t* tab = static_cast<const uint8_t*>(p->a3_qktab_dev) +
                       (static_cast<size_t>(lay) * A3_NPOS + pos) * 4096;
  if (p->a3_p_i_ktab >= 0 && p->a3_p.loaded) {
    if (p->a3_p.devs.empty() ||
        p->a3_p.devs[static_cast<size_t>(lay)].size() <=
            static_cast<size_t>(p->a3_p_i_ktab))
      return false;
    std::memcpy(p->a3_p.devs[lay][p->a3_p_i_ktab], tab + 2048, 2048);
  }
  if (p->a3_a1_i_qtab >= 0 && p->a3_a1.loaded) {
    if (p->a3_a1.devs.empty() ||
        p->a3_a1.devs[static_cast<size_t>(lay)].size() <=
            static_cast<size_t>(p->a3_a1_i_qtab))
      return false;
    std::memcpy(p->a3_a1.devs[lay][p->a3_a1_i_qtab], tab, 2048);
  }
  if (p->a3_a1_i_ktab >= 0 && p->a3_a1.loaded) {
    if (p->a3_a1.devs.empty() ||
        p->a3_a1.devs[static_cast<size_t>(lay)].size() <=
            static_cast<size_t>(p->a3_a1_i_ktab))
      return false;
    std::memcpy(p->a3_a1.devs[lay][p->a3_a1_i_ktab], tab + 2048, 2048);
  }
  return true;
}
// A1 (qknorm+rope+amax+repack -> qk_a/scales) -> host KV write -> A2
static bool A3RunA1A2(FdPlan* p, int lay, int pos, std::string* err) {
  if (p == nullptr || !p->a3_wired) {
    if (err != nullptr) *err = "A3 task not wired";
    return false;
  }
  auto fail = [&](const char* what, int rc) {
    if (err != nullptr)
      *err = std::string("layer ") + std::to_string(lay) + " pos " +
             std::to_string(pos) + ": " + what + " failed (rc=" +
             std::to_string(rc) + ")";
    return false;
  };
  double us = 0.0;
  unsigned long long t0 = A2taNow();
  int rc = A3Run(&p->a3_a1, lay, &us);
  if (rc != 0) return fail("A1 sync run", rc);
  unsigned long long t1 = A2taNow();
  p->a3_task_ns[1] += t1 - t0;
  if (!A3WriteParamsQK(p, lay))
    return fail("params_qk write", -1);
  if (!A3HostAttnWrite(p, lay, pos))
    return fail("host KV write", -1);
  if (!A3PreA2Inval(p, lay))
    return fail("A2 cache invalidate", -1);
  unsigned long long t2 = A2taNow();
  p->a3_task_ns[2] += t2 - t1;
  rc = A3Run(&p->a3_a2, lay, &us);
  if (rc != 0) return fail("A2 sync run", rc);
  if (!p->a3_att_direct) {
    uint8_t* sh = static_cast<uint8_t*>(p->a3_shared);
    if (sh == nullptr) return fail("shared ATT copy", -1);
    std::memcpy(sh + kA3ShAtt, p->a3_a2.devs[lay][p->a3_a2_i_alo], 2048);
    std::memcpy(sh + kA3ShAtt + 2048, p->a3_a2.devs[lay][p->a3_a2_i_ahi], 2048);
  }
  p->a3_task_ns[3] += A2taNow() - t2;
  return true;
}
// Layer pipeline: P' -> A1 -> host KV/params -> A2 -> T1 -> T2 -> T3
static bool A3RunLayer(FdPlan* p, int lay, bool do_p, int pos,
                       std::string* err) {
  if (p == nullptr) {
    if (err != nullptr) *err = "null A3 plan";
    return false;
  }
  auto at = [&]() {
    return "layer " + std::to_string(lay) + " pos " + std::to_string(pos) + ": ";
  };
  auto fail = [&](const std::string& msg, bool drain = true) {
    // Do not leave queued supertasks running against buffers we may free or
    // reuse after the error: drain the stream, keeping the first error.
    if (drain && p->a3_wired && p->a3_stream != nullptr)
      (void)SuperStreamSync(p->a3_stream);
    if (err != nullptr) *err = msg;
    return false;
  };
  if (lay < 0 || lay >= p->a3_nlayers)
    return fail("A3 layer out of range: " + std::to_string(lay), false);
  if (pos < 0 || pos >= A3_NPOS)
    return fail("A3 position out of range [0, " + std::to_string(A3_NPOS) +
                    "): " + std::to_string(pos),
                false);
  if (p->a3_stream != nullptr && p->a3_wired) {
    const unsigned long long t0 = A2taNow();
    auto run_async = [&](FdA3Task* t, const char* name) {
      const int rc = A3RunAsync(t, lay, p->a3_stream);
      if (rc != 0) {
        fail(at() + name + " async submit failed (rc=" + std::to_string(rc) +
             ")");
        return false;
      }
      return true;
    };
    auto sync_stream = [&](const char* name) {
      const int rc = SuperStreamSync(p->a3_stream);
      if (rc != 0) {
        fail(at() + name + " async wait failed (rc=" + std::to_string(rc) +
                 ")",
             false);
        return false;
      }
      return true;
    };
    if (!A3CopyTables(p, lay, pos))
      return fail(at() + "rope/qknorm table copy failed");
    if (p->a3_kn_from_p && p->a3_ev_p != nullptr) {
      // Path A (a3qkv8s_k + a1q4b): P' outputs kn/v; record event after P',
      // enqueue A1, wait only P' (ev), then host writes qk_b/pv_b/sm while
      // A1 is running; after A1's scales are ready write params_qk (4KB).
      if (do_p && p->a3_p.loaded && !run_async(&p->a3_p, "P'")) return false;
      int rc = SuperEventRecord(p->a3_ev_p, p->a3_stream);
      if (rc != 0)
        return fail(at() + "P' event record failed (rc=" +
                    std::to_string(rc) + ")");
      if (!run_async(&p->a3_a1, "A1")) return false;
      rc = SuperEventSync(p->a3_ev_p);  // P' done, A1 running
      if (rc != 0)
        return fail(at() + "P' event wait failed (rc=" +
                    std::to_string(rc) + ")");
      const unsigned long long t1 = A2taNow();
      p->a3_task_ns[0] += t1 - t0;  // P' (+ table copy, wait P')
      if (!A3HostAttnWrite(p, lay, pos))
        return fail(at() + "host KV write failed");
      if (!A3PreA2Inval(p, lay))
        return fail(at() + "A2 cache invalidate failed");
      const unsigned long long t2 = A2taNow();
      p->a3_task_ns[2] += t2 - t1;  // host KV write (overlapped with A1)
      if (!sync_stream("A1")) return false;  // A1 done
      if (!A3WriteParamsQK(p, lay))
        return fail(at() + "params_qk write failed");
      const unsigned long long t2b = A2taNow();
      p->a3_task_ns[2] += t2b - t2;
      if (!run_async(&p->a3_a2, "A2")) return false;
      if (!p->a3_att_direct) {
        if (!sync_stream("A2")) return false;
        uint8_t* sh = static_cast<uint8_t*>(p->a3_shared);
        if (sh == nullptr) return fail(at() + "shared ATT copy failed");
        std::memcpy(sh + kA3ShAtt, p->a3_a2.devs[lay][p->a3_a2_i_alo], 2048);
        std::memcpy(sh + kA3ShAtt + 2048, p->a3_a2.devs[lay][p->a3_a2_i_ahi], 2048);
      }
      const unsigned long long t3 = A2taNow();
      p->a3_task_ns[3] += t3 - t2b;  // A2 (+ attn copy if any)
      if (p->a3_t1.loaded && !run_async(&p->a3_t1, "T1")) return false;
      if (p->a3_t2.loaded && !run_async(&p->a3_t2, "T2")) return false;
      if (p->a3_t3.loaded && !run_async(&p->a3_t3, "T3")) return false;
      if (!sync_stream("T3")) return false;
      p->a3_task_ns[4] += A2taNow() - t3;  // A2(remaining)+T1+T2+T3
      ++p->a3_calls;
      return true;
    }
    // Legacy async (P' without kn, A1 with k/ktab/kn): P'+A1 one wait.
    if (do_p && p->a3_p.loaded && !run_async(&p->a3_p, "P'")) return false;
    if (!run_async(&p->a3_a1, "A1")) return false;
    if (!sync_stream("P'/A1")) return false;
    const unsigned long long t1 = A2taNow();
    p->a3_task_ns[0] += t1 - t0;  // P'+A1
    if (!A3WriteParamsQK(p, lay))
      return fail(at() + "params_qk write failed");
    if (!A3HostAttnWrite(p, lay, pos))
      return fail(at() + "host KV write failed");
    if (!A3PreA2Inval(p, lay))
      return fail(at() + "A2 cache invalidate failed");
    const unsigned long long t2 = A2taNow();
    p->a3_task_ns[2] += t2 - t1;
    if (!run_async(&p->a3_a2, "A2")) return false;
    if (!p->a3_att_direct) {
      if (!sync_stream("A2")) return false;
      uint8_t* sh = static_cast<uint8_t*>(p->a3_shared);
      if (sh == nullptr) return fail(at() + "shared ATT copy failed");
      std::memcpy(sh + kA3ShAtt, p->a3_a2.devs[lay][p->a3_a2_i_alo], 2048);
      std::memcpy(sh + kA3ShAtt + 2048, p->a3_a2.devs[lay][p->a3_a2_i_ahi], 2048);
    }
    const unsigned long long t3 = A2taNow();
    p->a3_task_ns[3] += t3 - t2;
    if (p->a3_t1.loaded && !run_async(&p->a3_t1, "T1")) return false;
    if (p->a3_t2.loaded && !run_async(&p->a3_t2, "T2")) return false;
    if (p->a3_t3.loaded && !run_async(&p->a3_t3, "T3")) return false;
    if (!sync_stream("T3")) return false;
    p->a3_task_ns[4] += A2taNow() - t3;
    ++p->a3_calls;
    return true;
  }
  double us = 0.0;
  auto run_sync = [&](FdA3Task* t, const char* name) {
    const int rc = A3Run(t, lay, &us);
    if (rc != 0) {
      fail(at() + name + " sync run failed (rc=" + std::to_string(rc) + ")",
           false);
      return false;
    }
    return true;
  };
  const unsigned long long t0 = A2taNow();
  if (!A3CopyTables(p, lay, pos))
    return fail(at() + "rope/qknorm table copy failed");
  if (do_p && p->a3_p.loaded) {
    if (!run_sync(&p->a3_p, "P'")) return false;
    p->a3_task_ns[0] += A2taNow() - t0;
  }
  if (p->a3_wired && !A3RunA1A2(p, lay, pos, err)) return false;
  if (p->a3_t1.loaded) {
    const unsigned long long t1 = A2taNow();
    if (!run_sync(&p->a3_t1, "T1")) return false;
    p->a3_task_ns[4] += A2taNow() - t1;
  }
  if (p->a3_t2.loaded) {
    const unsigned long long t2 = A2taNow();
    if (!run_sync(&p->a3_t2, "T2")) return false;
    p->a3_task_ns[5] += A2taNow() - t2;
  }
  if (p->a3_t3.loaded) {
    const unsigned long long t3 = A2taNow();
    if (!run_sync(&p->a3_t3, "T3")) return false;
    p->a3_task_ns[6] += A2taNow() - t3;
  }
  ++p->a3_calls;
  return true;
}
static bool A3BindA1A2(FdPlan* p, const std::string& a1dir, const std::string& a2dir,
                       const std::string& mdir, int nlay, std::string* msg) {
  std::map<std::string, int> m1, m2;
  if (!A3ReadRoles(a1dir, &m1)) { *msg = "A1 bufroles missing"; return false; }
  if (!A3ReadRoles(a2dir, &m2)) { *msg = "A2 bufroles missing"; return false; }
  const int s1 = p->a3_a1.slots, s2 = p->a3_a2.slots;
  auto role = [&](const std::map<std::string, int>& m, int slots, const char* nm,
                  int* out, bool required) {
    auto it = m.find(nm);
    if (it == m.end()) {
      if (!required) { *out = -1; return true; }
      *msg = std::string("role ") + nm + " missing";
      return false;
    }
    if (it->second < 0 || it->second >= slots) {
      *msg = std::string("role ") + nm + " index " +
             std::to_string(it->second) + " out of range";
      return false;
    }
    *out = it->second;
    return true;
  };
  auto need = [&](const std::map<std::string, int>& m, int slots,
                  const char* nm, int* out) {
    return role(m, slots, nm, out, true);
  };
  auto opt = [&](const std::map<std::string, int>& m, int slots,
                 const char* nm, int* out) {
    return role(m, slots, nm, out, false);
  };
  if (!need(m1, s1, "q0", &p->a3_a1_i_q0) ||
      !need(m1, s1, "q1", &p->a3_a1_i_q1) ||
      !need(m1, s1, "qk_a", &p->a3_a1_i_qka)) {
    *msg = "A1 roles (q0/q1/qk_a)";
    return false;
  }
  if (!opt(m1, s1, "k", &p->a3_a1_i_k) ||
      !opt(m1, s1, "qtab", &p->a3_a1_i_qtab) ||
      !opt(m1, s1, "ktab", &p->a3_a1_i_ktab) ||
      !opt(m1, s1, "kn", &p->a3_a1_i_kn) ||
      !opt(m1, s1, "scales", &p->a3_a1_i_scales) ||
      !opt(m1, s1, "qn", &p->a3_a1_i_qn) ||
      !opt(m1, s1, "sk", &p->a3_a1_i_sk) ||
      !opt(m1, s1, "params_qk", &p->a3_a1_i_pqk))
    return false;
  p->a3_kn_from_p = (p->a3_p_i_kn >= 0 && p->a3_a1_i_k < 0);
  if (!p->a3_kn_from_p && p->a3_a1_i_kn < 0) {
    *msg = "no kn source (neither P'.kn nor A1.kn)";
    return false;
  }
  if (p->a3_kn_from_p && p->a3_p_i_ktab < 0) {
    *msg = "P' has kn but no ktab";
    return false;
  }
  if (!need(m2, s2, "c_qk", &p->a3_a2_i_cqk) ||
      !need(m2, s2, "params_qk", &p->a3_a2_i_pqk) ||
      !need(m2, s2, "scores", &p->a3_a2_i_scores) ||
      !need(m2, s2, "sm_param", &p->a3_a2_i_sm) ||
      !need(m2, s2, "probs_i8", &p->a3_a2_i_probs) ||
      !need(m2, s2, "a_pv", &p->a3_a2_i_apv) ||
      !need(m2, s2, "c_pv", &p->a3_a2_i_cpv) ||
      !need(m2, s2, "params_pv", &p->a3_a2_i_ppv) ||
      !need(m2, s2, "sv", &p->a3_a2_i_sv) ||
      !need(m2, s2, "qk_a", &p->a3_a2_i_qka) ||
      !need(m2, s2, "qk_b", &p->a3_a2_i_qkb) ||
      !need(m2, s2, "pv_b", &p->a3_a2_i_pvb)) {
    *msg = "A2 roles";
    return false;
  }
  {
    int attn = -1, attn_lo = -1;
    if (!opt(m2, s2, "attn", &attn) || !opt(m2, s2, "attn_lo", &attn_lo) ||
        !opt(m2, s2, "attn_hi", &p->a3_a2_i_ahi) ||
        !opt(m2, s2, "c_pv_hi", &p->a3_a2_i_cpvhi))
      return false;
    if (attn >= 0) {  // a2qk4a: single contiguous [lo|hi] output
      p->a3_a2_i_alo = attn;
      p->a3_att_direct = true;
    } else {
      if (attn_lo < 0) { *msg = "A2 attn/attn_lo missing"; return false; }
      p->a3_a2_i_alo = attn_lo;
      p->a3_att_direct = false;
    }
    if (!p->a3_att_direct && p->a3_a2_i_ahi < 0) {
      *msg = "A2 attn_hi missing";
      return false;
    }
  }
  // rope/qknorm tables: [nlay][A3_NPOS][qtab 2048 | ktab 2048]
  const std::string tp =
      A3ExpandHome(A3EnvStr("FLAGOS_S600_A3_QKTAB", mdir + "/qktab.bin"));
  const size_t tbytes = static_cast<size_t>(nlay) * A3_NPOS * 4096;
  {
    FILE* f = std::fopen(tp.c_str(), "rb");
    if (f == nullptr) { *msg = "cannot open qktab " + tp; return false; }
    std::vector<uint8_t> tmp(tbytes);
    const size_t got = std::fread(tmp.data(), 1, tbytes, f);
    std::fclose(f);
    if (got != tbytes) { *msg = "short qktab"; return false; }
    p->a3_qktab_dev = reinterpret_cast<void*>(g_a3_alloc(tbytes, 0));
    if (p->a3_qktab_dev == nullptr) { *msg = "qktab alloc failed"; return false; }
    std::memcpy(p->a3_qktab_dev, tmp.data(), tbytes);
  }
  p->a3_sK.assign(static_cast<size_t>(nlay) * 8, 1.0f);
  p->a3_sV.assign(static_cast<size_t>(nlay) * 8, 1.0f);
  const std::string skp =
      A3ExpandHome(A3EnvStr("FLAGOS_S600_A3_SK", mdir + "/a3_sK.bin"));
  const std::string svp =
      A3ExpandHome(A3EnvStr("FLAGOS_S600_A3_SV", mdir + "/a3_sV.bin"));
  if (!A3LoadF32(skp, 8 * nlay, &p->a3_sK) || !A3LoadF32(svp, 8 * nlay, &p->a3_sV)) {
    *msg = "cannot load sK/sV";
    return false;
  }
  for (int l = 0; l < nlay; ++l) {
    if (p->a3_a1_i_sk >= 0) {
      std::vector<float> sk(4096, 0.0f);
      for (int g = 0; g < 8; ++g)
        for (int i = 0; i < 64; ++i)
          sk[g * 64 + i] = p->a3_sK[static_cast<size_t>(l) * 8 + g];
      const float sc = 1.0f / std::sqrt(128.0f);
      for (int i = 0; i < 64; ++i) sk[512 + i] = sc;
      std::memcpy(p->a3_a1.devs[l][p->a3_a1_i_sk], sk.data(), sk.size() * 4);
    }
    std::vector<float> sv(4096, 0.0f);
    for (int k = 0; k < 4; ++k) {
      const float a = p->a3_sV[static_cast<size_t>(l) * 8 + 2 * k];
      const float b = p->a3_sV[static_cast<size_t>(l) * 8 + 2 * k + 1];
      for (int i = 0; i < 64; ++i) { sv[256 * k + i] = a; sv[256 * k + 64 + i] = b; }
    }
    std::memcpy(p->a3_a2.devs[l][p->a3_a2_i_sv], sv.data(), sv.size() * 4);
    std::memset(p->a3_a2.devs[l][p->a3_a2_i_sm], 0, 16384);
    p->a3_a1.devs[l][p->a3_a1_i_q0] = p->a3_p.devs[l][p->a3_p_i_out[0]];
    p->a3_a1.devs[l][p->a3_a1_i_q1] = p->a3_p.devs[l][p->a3_p_i_out[1]];
    if (p->a3_a1_i_k >= 0)
      p->a3_a1.devs[l][p->a3_a1_i_k] = p->a3_p.devs[l][p->a3_p_i_out[2]];
    // params_qk is written by FD from A1's sQ (A1's own params_qk output is
    // not reliable in the current A1 build): constants 65536/256 once here,
    // per-step fq[16] (4KB) in A3WriteParamsQK.
    {
      std::vector<float> pq(4096, 0.0f);
      for (int i = 1024; i < 1088; ++i) pq[i] = 65536.0f;
      for (int i = 1088; i < 1152; ++i) pq[i] = 256.0f;
      std::memcpy(p->a3_a2.devs[l][p->a3_a2_i_pqk], pq.data(), pq.size() * 4);
    }
    p->a3_a2.devs[l][p->a3_a2_i_qka] = p->a3_a1.devs[l][p->a3_a1_i_qka];
    if (p->a3_att_direct) {
      // a2qk4a: buf "attn" writes [heads0-7|heads8-15] = T1 ATT layout
      // directly into the shared 8KB ATT slot (attn_hi aliases attn+2048).
      p->a3_a2.devs[l][p->a3_a2_i_alo] = static_cast<uint8_t*>(p->a3_shared) + kA3ShAtt;
      if (p->a3_a2_i_ahi >= 0)
        p->a3_a2.devs[l][p->a3_a2_i_ahi] =
            static_cast<uint8_t*>(p->a3_a2.devs[l][p->a3_a2_i_alo]) + 2048;
    }
    if (p->a3_a2_i_cpvhi >= 0)
      p->a3_a2.devs[l][p->a3_a2_i_cpvhi] =
          static_cast<uint8_t*>(p->a3_a2.devs[l][p->a3_a2_i_cpv]) + 12288;
    // invalidate cacheable host-written A2 inputs (sv/sm/params_qk/qk_b/pv_b)
    if (p->a3_cache_a2in) {
      A3Inval(p, p->a3_a2.devs[l][p->a3_a2_i_sv], 16384);
    A3Inval(p, p->a3_a2.devs[l][p->a3_a2_i_sm], 16384);
    A3Inval(p, p->a3_a2.devs[l][p->a3_a2_i_pqk], 16384);
    A3Inval(p, p->a3_a2.devs[l][p->a3_a2_i_qkb], 163840);
      A3Inval(p, p->a3_a2.devs[l][p->a3_a2_i_pvb], 196608);
    }
  }
  *msg = "ok";
  return true;
}

// DEBUG-ONLY smoke validation (never invoked unless FLAGOS_S600_A3_SMOKE=1;
// not part of the production decode path).  Fixture/oracle data is expected
// under FLAGOS_S600_A3_DEBUG_DIR (default ~/.cache/torch_fl/s600ops/a3_debug).
static void A3Smoke(FdPlan* p, bool fixture) {
  const std::string dbg = A3ExpandHome(
      A3EnvStr("FLAGOS_S600_A3_DEBUG_DIR", "~/.cache/torch_fl/s600ops/a3_debug"));
  const std::string sdir = A3ExpandHome(A3EnvStr("FLAGOS_S600_A3_SMOKE_DIR", dbg + "/smoke"));
  const std::string ndir = p->a3_ndir;
  auto read_f16 = [&](const std::string& path, std::vector<uint16_t>* v, int n) {
    v->assign(static_cast<size_t>(n), 0);
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    const bool ok = std::fread(v->data(), 2, static_cast<size_t>(n), f) == static_cast<size_t>(n);
    std::fclose(f);
    return ok;
  };
  auto write_file = [&](const std::string& path, const void* ptr, size_t n) {
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (fp != nullptr) { std::fwrite(ptr, 1, n, fp); std::fclose(fp); }
  };
  auto rel_f16 = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
      const double x = FdH2F(a[i]), y = FdH2F(b[i]);
      num += (x - y) * (x - y);
      den += y * y;
    }
    return den > 0 ? std::sqrt(num / den) : 0.0;
  };
  std::vector<uint16_t> h;
  const bool have_h = read_f16(ndir + "/h_norm_l00.bin", &h, 1024);
  fprintf(stderr, "FD_A3_SMOKE: start (h_norm fixture: %s) dir=%s layout=%d ro=%s\n",
          have_h ? "ok" : "MISSING", sdir.c_str(), p->a3_p_layout,
          p->a3_p_ro_static ? "static" : "dynamic");
  std::filesystem::create_directories(sdir);
  // S1: L0 quant (NEON) correctness + timing
  if (have_h) {
    std::vector<int8_t> A(3 * 1024, 0);
    float s = 0.0f;
    const unsigned long long t0 = A2taNow();
    const int iters = 200;
    for (int i = 0; i < iters; ++i) A3QuantF16(h.data(), 1024, A.data(), &s);
    const double q_us = static_cast<double>(A2taNow() - t0) / 1000.0 / iters;
    write_file(sdir + "/aq3.bin", A.data(), A.size());
    write_file(sdir + "/aq3_s.bin", &s, 4);
    fprintf(stderr, "FD_A3_SMOKE: S1 quant(1024 f16->A3) %.2f us/call (s=%.7g)\n", q_us, s);
    p->a3_hnorm = h;
    const unsigned long long t1 = A2taNow();
    for (int i = 0; i < 50; ++i) A3QuantHidden(p, 0);
    const double qh_us = static_cast<double>(A2taNow() - t1) / 1000.0 / 50.0;
    fprintf(stderr, "FD_A3_SMOKE: S1b prequant+write(Aq3) %.2f us/call\n", qh_us);
  }
  // S2: P' (layer0, real QKV weights)
  if (have_h && p->a3_p.loaded) {
    A3QuantHidden(p, 0);
    double us = 0.0;
    int rc = A3Run(&p->a3_p, 0, &us);
    const int iters = 100;
    double tot = 0.0;
    for (int i = 0; i < iters; ++i) {
      double u = 0.0;
      A3Run(&p->a3_p, 0, &u);
      tot += u;
    }
    static const char* nm[4] = {"q0", "q1", "k", "v"};
    for (int i = 0; i < 4; ++i)
      write_file(sdir + "/p_" + nm[i] + ".bin", p->a3_p.devs[0][p->a3_p_i_out[i]], 2048);
    fprintf(stderr, "FD_A3_SMOKE: S2 P' rc=%d dev=%.1f us avg(dev, %d iters)=%.1f us\n",
            rc, us, iters, tot / iters);
  }
  // S3: T1 -> T2 -> T3 fixture chain (only meaningful with fixture weights)
  if (fixture && p->a3_t1.loaded && p->a3_t2.loaded && p->a3_t3.loaded) {
    uint8_t* sh = static_cast<uint8_t*>(p->a3_shared);
    const std::string fix = A3ExpandHome(A3EnvStr("FLAGOS_S600_A3_FIX", dbg + "/fix"));
    A3CopyFileToDev(fix + "/a3_t1/in_2.bin", sh + kA3ShX, 2048);
    A3CopyFileToDev(fix + "/a3_t1/in_13.bin", sh + kA3ShAtt, 4096);
    A3Run(&p->a3_t1, 0, nullptr);
    A3Run(&p->a3_t2, 0, nullptr);
    A3Run(&p->a3_t3, 0, nullptr);
    struct Dump { const char* name; const void* ptr; size_t n; };
    const Dump dumps[] = {
        {"t1_5.bin", sh + kA3ShAout, 49152}, {"t1_8.bin", p->a3_t1.devs[0][8], 2048},
        {"t1_9.bin", sh + kA3ShX1, 2048}, {"t1_10.bin", p->a3_t1.devs[0][10], 8192},
        {"t2_17.bin", p->a3_t2.devs[0][17], 8192}, {"t2_18.bin", p->a3_t2.devs[0][18], 8192},
        {"t2_19.bin", p->a3_t2.devs[0][19], 8192}, {"t2_20.bin", p->a3_t2.devs[0][20], 8192},
        {"t2_21.bin", p->a3_t2.devs[0][21], 8192}, {"t2_22.bin", p->a3_t2.devs[0][22], 8192},
        {"t2_23.bin", p->a3_t2.devs[0][23], 8192}, {"t2_24.bin", p->a3_t2.devs[0][24], 8192},
        {"t2_25.bin", p->a3_t2.devs[0][25], 8192}, {"t3_15.bin", p->a3_t3.devs[0][15], 2048},
        {"t3_17.bin", sh + kA3ShX, 2048}, {"t3_19.bin", sh + kA3ShHn, 2048},
    };
    for (const Dump& d : dumps) write_file(sdir + "/" + d.name, d.ptr, d.n);
    const int iters = 100;
    double t1s = 0, t2s = 0, t3s = 0;
    for (int i = 0; i < iters; ++i) { double u = 0.0; A3Run(&p->a3_t1, 0, &u); t1s += u; }
    for (int i = 0; i < iters; ++i) { double u = 0.0; A3Run(&p->a3_t2, 0, &u); t2s += u; }
    for (int i = 0; i < iters; ++i) { double u = 0.0; A3Run(&p->a3_t3, 0, &u); t3s += u; }
    fprintf(stderr, "FD_A3_SMOKE: S3 T1=%.1f us T2=%.1f us T3=%.1f us (dev avg/%d)\n",
            t1s / iters, t2s / iters, t3s / iters, iters);
  }
  // S4: real weights across all a3_nlayers (host prequant from HN; P' and T-chain)
  if (A3EnvOn("FLAGOS_S600_A3_SMOKE4", false) && p->a3_nlayers > 1) {
    const int nlay = p->a3_nlayers;
    uint8_t* sh = static_cast<uint8_t*>(p->a3_shared);
    const std::string d4 = sdir + "/s4";
    std::filesystem::create_directories(d4);
    std::vector<uint16_t> hn(1024), x(1024), att(2048), tmp(1024), x2(1024);
    double p_sum = 0, q_sum = 0, t_sum[3] = {0, 0, 0};
    double q4_sum = 0;
    // ---- Phase A: P' for every layer (h_norm fixture -> host quant -> Aq3 -> P') ----
    if (p->a3_p.loaded) {
      for (int l = 0; l < nlay; ++l) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/h_norm_l%02d.bin", ndir.c_str(), l);
        if (!read_f16(path, &hn, 1024)) { fprintf(stderr, "FD_A3_SMOKE: S4 missing %s\n", path); break; }
        p->a3_hnorm = hn;
        const unsigned long long tq = A2taNow();
        A3QuantHidden(p, l);
        q4_sum += static_cast<double>(A2taNow() - tq) / 1e6;
        double u = 0.0;
        A3Run(&p->a3_p, l, &u);
        p_sum += u;
        std::snprintf(path, sizeof(path), "%s/p_l%02d_q0.bin", d4.c_str(), l);
        write_file(path, p->a3_p.devs[l][p->a3_p_i_out[0]], 2048);
        std::snprintf(path, sizeof(path), "%s/p_l%02d_q1.bin", d4.c_str(), l);
        write_file(path, p->a3_p.devs[l][p->a3_p_i_out[1]], 2048);
        std::snprintf(path, sizeof(path), "%s/p_l%02d_k.bin", d4.c_str(), l);
        write_file(path, p->a3_p.devs[l][p->a3_p_i_out[2]], 2048);
        std::snprintf(path, sizeof(path), "%s/p_l%02d_v.bin", d4.c_str(), l);
        write_file(path, p->a3_p.devs[l][p->a3_p_i_out[3]], 2048);
        std::snprintf(path, sizeof(path), "%s/aq3_l%02d.bin", d4.c_str(), l);
        write_file(path, p->a3_p.devs[l][p->a3_p_i_aq3], 16384);
      }
    }
    // ---- Phase B: T1/T2/T3 chain over all layers with real weights ----
    std::vector<double> drift_x, drift_hn;
    if (p->a3_t1.loaded && p->a3_t2.loaded && p->a3_t3.loaded) {
      char path[512];
      std::snprintf(path, sizeof(path), "%s/x_l00.bin", ndir.c_str());
      if (read_f16(path, &x, 1024)) std::memcpy(sh + kA3ShX, x.data(), 2048);
      for (int l = 0; l < nlay; ++l) {
        std::snprintf(path, sizeof(path), "%s/attn_l%02d.bin", ndir.c_str(), l);
        if (read_f16(path, &att, 2048)) std::memcpy(sh + kA3ShAtt, att.data(), 4096);
        double u0 = 0, u1 = 0, u2 = 0;
        A3Run(&p->a3_t1, l, &u0);
        A3Run(&p->a3_t2, l, &u1);
        A3Run(&p->a3_t3, l, &u2);
        t_sum[0] += u0; t_sum[1] += u1; t_sum[2] += u2;
        std::memcpy(x2.data(), sh + kA3ShX, 2048);
        std::memcpy(hn.data(), sh + kA3ShHn, 2048);
        std::snprintf(path, sizeof(path), "%s/x2_l%02d.bin", d4.c_str(), l);
        write_file(path, x2.data(), 2048);
        std::snprintf(path, sizeof(path), "%s/hn_l%02d.bin", d4.c_str(), l);
        write_file(path, hn.data(), 2048);
        // host prequant of T3 HN -> Aq3 for next layer (existing skeleton loop)
        if (l + 1 < nlay && p->a3_p.loaded) {
          p->a3_hnorm = hn;
          const unsigned long long tq = A2taNow();
          A3QuantHidden(p, l + 1);
          q_sum += static_cast<double>(A2taNow() - tq) / 1e6;
          std::snprintf(path, sizeof(path), "%s/aq3h_l%02d.bin", d4.c_str(), l + 1);
          write_file(path, p->a3_p.devs[l + 1][p->a3_p_i_aq3], 16384);
        }
        // drift vs HF fixtures
        if (l + 1 < nlay) {
          std::snprintf(path, sizeof(path), "%s/x_l%02d.bin", ndir.c_str(), l + 1);
          if (read_f16(path, &tmp, 1024)) drift_x.push_back(rel_f16(x2, tmp));
          std::snprintf(path, sizeof(path), "%s/h_norm_l%02d.bin", ndir.c_str(), l + 1);
          if (read_f16(path, &tmp, 1024)) drift_hn.push_back(rel_f16(hn, tmp));
        }
      }
    }
    fprintf(stderr,
            "FD_A3_SMOKE: S4 nlay=%d P'=%.1f us/lay (quant %.2f us/lay, A %.1f us/lay) "
            "T1=%.1f T2=%.1f T3=%.1f us/lay (chain, real weights)\n",
            nlay, p_sum / nlay, q_sum / (nlay > 0 ? nlay : 1) * 1000.0 / (nlay > 1 ? nlay - 1 : 1) * (nlay - 1) / nlay,
            0.0, t_sum[0] / nlay, t_sum[1] / nlay, t_sum[2] / nlay);
    fprintf(stderr, "FD_A3_SMOKE: S4 prequant avg %.2f us/lay (P' phase %.2f us/lay, HN-chain %.2f us/lay)\n",
            (q4_sum + q_sum) / nlay * 1000.0, q4_sum / nlay * 1000.0, q_sum / (nlay > 1 ? nlay - 1 : 1) * 1000.0);
    if (!drift_x.empty()) {
      double mx = 0, mh = 0;
      for (double v : drift_x) mx = v > mx ? v : mx;
      for (double v : drift_hn) mh = v > mh ? v : mh;
      fprintf(stderr, "FD_A3_SMOKE: S4 chain drift vs HF fixtures: X2 relL2 layer1..%d max=%.3e (last=%.3e); HN max=%.3e (last=%.3e)\n",
              nlay - 1, mx, drift_x.back(), mh, drift_hn.back());
    }
  }
  // S5: split A' (A1 + host KV/params + A2) validation against ref fixtures
  if (A3EnvOn("FLAGOS_S600_A3_SMOKE5", false) && p->a3_wired) {
    const std::string fixdir = A3ExpandHome(A3EnvStr("FLAGOS_S600_A3_A2FIX", dbg + "/a2fix_L0"));
    const std::string kvfile = ndir + "/attn_kv_l00.bin";
    auto rfile = [&](const std::string& path, void* dst, size_t n) {
      FILE* f = std::fopen(path.c_str(), "rb");
      if (f == nullptr) return false;
      const bool ok = std::fread(dst, 1, n, f) == n;
      std::fclose(f);
      return ok;
    };
    const int l = 0;
    uint8_t* a1qk = static_cast<uint8_t*>(p->a3_a1.devs[l][p->a3_a1_i_qka]);
    uint8_t* a1pq = static_cast<uint8_t*>(p->a3_a1.devs[l][p->a3_a1_i_pqk]);
    uint8_t* a2sm = static_cast<uint8_t*>(p->a3_a2.devs[l][p->a3_a2_i_sm]);
    uint8_t* a2sv = static_cast<uint8_t*>(p->a3_a2.devs[l][p->a3_a2_i_sv]);
    uint8_t* a2qk = static_cast<uint8_t*>(p->a3_a2.devs[l][p->a3_a2_i_qkb]);
    uint8_t* a2pv = static_cast<uint8_t*>(p->a3_a2.devs[l][p->a3_a2_i_pvb]);
    a1pq = static_cast<uint8_t*>(p->a3_a2.devs[l][p->a3_a2_i_pqk]);
    const bool okfix = rfile(fixdir + "/b_10_qk_a.bin", a1qk, 4096) &&
                       rfile(fixdir + "/b_1_params_qk.bin", a1pq, 16384) &&
                       rfile(fixdir + "/b_3_sm_param.bin", a2sm, 16384) &&
                       rfile(fixdir + "/b_9_sv.bin", a2sv, 16384) &&
                       rfile(fixdir + "/b_12_qk_b.bin", a2qk, 163840) &&
                       rfile(fixdir + "/b_13_pv_b.bin", a2pv, 196608);
    if (okfix) {
      double us = 0.0;
      (void)A3PreA2Inval(p, l);
      A3Run(&p->a3_a2, l, &us);
      write_file(sdir + "/a2fix_attn_lo.bin", p->a3_a2.devs[l][p->a3_a2_i_alo], 2048);
      write_file(sdir + "/a2fix_attn_hi.bin", p->a3_a2.devs[l][p->a3_a2_i_ahi], 2048);
      fprintf(stderr, "FD_A3_SMOKE: S5a A2 fixture run ok (dev %.1f us)\n", us);
      std::memset(a2qk, 0, 163840);
      std::memset(a2pv, 0, 196608);
      std::memset(a2sm, 0, 16384);
      std::vector<uint8_t> kv(24 * 4096);
      if (rfile(kvfile, kv.data(), kv.size())) {
        const unsigned long long tw0 = A2taNow();
        for (int t = 0; t < 24; ++t)
          (void)A3HostAttnWriteRaw(p, l, t, &kv[t * 4096], &kv[t * 4096 + 2048]);
        const double w_us = static_cast<double>(A2taNow() - tw0) / 1000.0;
        (void)A3PreA2Inval(p, l);
        write_file(sdir + "/a2fd_qk_b.bin", a2qk, 163840);
        write_file(sdir + "/a2fd_pv_b.bin", a2pv, 196608);
        write_file(sdir + "/a2fd_sm.bin", a2sm, 16384);
        A3Run(&p->a3_a2, l, &us);
        write_file(sdir + "/a2fd_attn_lo.bin", p->a3_a2.devs[l][p->a3_a2_i_alo], 2048);
        write_file(sdir + "/a2fd_attn_hi.bin", p->a3_a2.devs[l][p->a3_a2_i_ahi], 2048);
        fprintf(stderr,
                "FD_A3_SMOKE: S5a2 host writer 24 tokens layer0: %.1f us (%.2f us/tok)\n",
                w_us, w_us / 24.0);
      } else {
        fprintf(stderr, "FD_A3_SMOKE: S5a2 missing %s\n", kvfile.c_str());
      }
    } else {
      fprintf(stderr, "FD_A3_SMOKE: S5a missing fixture files in %s\n", fixdir.c_str());
    }
    // S5b: A1 on P' outputs (layer0, pos 23) from s4 dumps
    {
      const std::string p4 =
          A3ExpandHome(A3EnvStr("FLAGOS_S600_A3_SMOKE28_DIR", dbg + "/smoke28")) + "/s4";
      std::vector<uint8_t> q0(2048), q1(2048), kk(2048);
      if (rfile(p4 + "/p_l00_q0.bin", q0.data(), 2048) &&
          rfile(p4 + "/p_l00_q1.bin", q1.data(), 2048) &&
          rfile(p4 + "/p_l00_k.bin", kk.data(), 2048)) {
        std::memcpy(p->a3_p.devs[0][p->a3_p_i_out[0]], q0.data(), 2048);
        std::memcpy(p->a3_p.devs[0][p->a3_p_i_out[1]], q1.data(), 2048);
        std::memcpy(p->a3_p.devs[0][p->a3_p_i_out[2]], kk.data(), 2048);
        const int pos = 23;
        const uint8_t* tab = static_cast<const uint8_t*>(p->a3_qktab_dev) +
                             (static_cast<size_t>(0) * A3_NPOS + pos) * 4096;
        if (p->a3_a1_i_qtab >= 0)
          std::memcpy(p->a3_a1.devs[0][p->a3_a1_i_qtab], tab, 2048);
        if (p->a3_a1_i_ktab >= 0)
          std::memcpy(p->a3_a1.devs[0][p->a3_a1_i_ktab], tab + 2048, 2048);
        double us = 0.0;
        A3Run(&p->a3_a1, 0, &us);
        if (p->a3_a1_i_qn >= 0) A3Clean(p, p->a3_a1.devs[0][p->a3_a1_i_qn], 8192);
        write_file(sdir + "/a1_qk_a.bin", p->a3_a1.devs[0][p->a3_a1_i_qka], 4096);
        if (p->a3_a1_i_kn >= 0)
          write_file(sdir + "/a1_kn.bin", p->a3_a1.devs[0][p->a3_a1_i_kn], 2048);
        (void)A3WriteParamsQK(p, 0);
        write_file(sdir + "/a2_params_qk.bin", p->a3_a2.devs[0][p->a3_a2_i_pqk], 16384);
        if (p->a3_a1_i_scales >= 0)
          write_file(sdir + "/a1_scales.bin", p->a3_a1.devs[0][p->a3_a1_i_scales], 16384);
        if (p->a3_a1_i_qn >= 0)
          write_file(sdir + "/a1_qn.bin", p->a3_a1.devs[0][p->a3_a1_i_qn], 8192);
        fprintf(stderr,
                "FD_A3_SMOKE: S5b A1 layer0 pos23 dev=%.1f us (qk_a/kn/scales/params_qk dumped)\n",
                us);
      } else {
        fprintf(stderr, "FD_A3_SMOKE: S5b missing P' dumps in %s\n", p4.c_str());
      }
    }
  }
  // S6: full 28-layer A3 chain (P' -> A1 -> host -> A2 -> T1 -> T2 -> T3), pos=23, KV prefilled
  if (A3EnvOn("FLAGOS_S600_A3_SMOKE6", false) && p->a3_wired && p->a3_t3.loaded &&
      p->a3_nlayers > 1) {
    const int nlay = p->a3_nlayers;
    const std::string d6 = sdir + "/s6";
    std::filesystem::create_directories(d6);
    uint8_t* sh6 = static_cast<uint8_t*>(p->a3_shared);
    std::vector<uint16_t> x2(1024), hnw(1024), tmp(1024);
    for (int i = 0; i < 8; ++i) p->a3_task_ns[i] = 0;
    const int pos = 23;
    double quant_ns = 0.0;
    std::vector<double> dx, dh;
    if (!read_f16(ndir + "/h_norm_l00.bin", &hnw, 1024)) {
      fprintf(stderr, "FD_A3_SMOKE: S6 missing h_norm_l00\n");
    } else {
      p->a3_hnorm = hnw;
      {
        // residual hidden x_0 -> shared X (T1 input)
        std::vector<uint16_t> x0(1024);
        if (read_f16(ndir + "/x_l00.bin", &x0, 1024))
          std::memcpy(sh6 + kA3ShX, x0.data(), 2048);
      }
      for (int l = 0; l < nlay; ++l) {
        unsigned long long tq = A2taNow();
        A3QuantHidden(p, l);
        quant_ns += static_cast<double>(A2taNow() - tq);
        {
          char kp[512];
          std::snprintf(kp, sizeof(kp), "%s/attn_kv_l%02d.bin", ndir.c_str(), l);
          FILE* f = std::fopen(kp, "rb");
          if (f != nullptr) {
            std::vector<uint8_t> kv(23 * 4096);
            const size_t got = std::fread(kv.data(), 1, kv.size(), f);
            std::fclose(f);
            if (got == kv.size()) {
              for (int t = 0; t < 23; ++t)
                (void)A3HostAttnWriteRaw(p, l, t, &kv[t * 4096],
                                         &kv[t * 4096 + 2048]);
            } else {
              fprintf(stderr, "FD_A3_SMOKE: S6 short kv %s\n", kp);
            }
          } else {
            fprintf(stderr, "FD_A3_SMOKE: S6 missing %s\n", kp);
          }
        }
        std::string lerr;
        if (!A3RunLayer(p, l, true, pos, &lerr)) {
          fprintf(stderr, "FD_A3_SMOKE: S6 layer %d failed: %s\n", l,
                  lerr.c_str());
          break;
        }
        std::memcpy(x2.data(), sh6 + kA3ShX, 2048);
        std::memcpy(hnw.data(), sh6 + kA3ShHn, 2048);
        p->a3_hnorm = hnw;
        if (l == 0 || l == 13 || l == nlay - 1) {
          char fp[512];
          std::snprintf(fp, sizeof(fp), "%s/x2_l%02d.bin", d6.c_str(), l);
          write_file(fp, x2.data(), 2048);
          std::snprintf(fp, sizeof(fp), "%s/hn_l%02d.bin", d6.c_str(), l);
          write_file(fp, hnw.data(), 2048);
        }
        if (l + 1 < nlay) {
          char fp[512];
          std::snprintf(fp, sizeof(fp), "%s/x_l%02d.bin", ndir.c_str(), l + 1);
          if (read_f16(fp, &tmp, 1024)) dx.push_back(rel_f16(x2, tmp));
          std::snprintf(fp, sizeof(fp), "%s/h_norm_l%02d.bin", ndir.c_str(), l + 1);
          if (read_f16(fp, &tmp, 1024)) dh.push_back(rel_f16(hnw, tmp));
        }
      }
      double tot = 0;
      for (int i = 0; i < 7; ++i) tot += p->a3_task_ns[i];
      const double lay = static_cast<double>(nlay);
      fprintf(stderr,
              "FD_A3_SMOKE: S6 nlay=%d pos=%d per-layer us: P'=%.1f A1=%.1f host=%.1f A2=%.1f "
              "T1=%.1f T2=%.1f T3=%.1f quant=%.1f | sum=%.3f ms/layer (%.1f us) -> %.2f ms/step\n",
              nlay, pos, p->a3_task_ns[0] / 1000.0 / lay, p->a3_task_ns[1] / 1000.0 / lay,
              p->a3_task_ns[2] / 1000.0 / lay, p->a3_task_ns[3] / 1000.0 / lay,
              p->a3_task_ns[4] / 1000.0 / lay, p->a3_task_ns[5] / 1000.0 / lay,
              p->a3_task_ns[6] / 1000.0 / lay, quant_ns / 1000.0 / lay,
              (tot + quant_ns) / 1e6 / lay, (tot + quant_ns) / 1000.0 / lay,
              (tot + quant_ns) / 1e6);
      if (!dx.empty()) {
        double mx = 0, mh = 0;
        for (double v : dx) mx = v > mx ? v : mx;
        for (double v : dh) mh = v > mh ? v : mh;
        fprintf(stderr,
                "FD_A3_SMOKE: S6 chain drift vs HF: X2 max=%.3e last=%.3e | HN max=%.3e last=%.3e\n",
                mx, dx.back(), mh, dh.back());
      }
    }
  }
  std::fprintf(stderr, "FD_A3_SMOKE: done (outputs in %s)\n", sdir.c_str());
}

static void FdInitA3(FdPlan* p) {
  if (!A3EnvOn("FLAGOS_S600_A3", false)) return;
  auto fail = [&](const std::string& msg) {
    fprintf(stderr, "FD_A3: ERROR: %s\n", msg.c_str());
    A3Teardown(p);
    p->a3_failed = true;
    p->a3_error = msg;
  };
  void* lib = LibraryHandle();
  if (lib == nullptr) {
    fail("libs600ops not loaded");
    return;
  }
  g_a3_alloc = reinterpret_cast<Ai8AllocFn>(dlsym(lib, "hb_bpu_mem_alloc"));
  g_a3_free = reinterpret_cast<void (*)(uint64_t)>(dlsym(lib, "hb_bpu_mem_free"));
  p->a3_sym_flush = dlsym(lib, "hb_bpu_mem_cache_flush");
  p->a3_cache_a2in = A3EnvStr("FLAGOS_S600_A3_CACHE_A2IN", "0") == "1";
  if (g_a3_alloc == nullptr || g_a3_free == nullptr) {
    fail("missing hb_bpu_mem_alloc/free");
    return;
  }
  const int env_nl = std::atoi(A3EnvStr("FLAGOS_S600_A3_NLAYERS", "0").c_str());
  const int nlay = std::min(p->n_layers, env_nl > 0 ? env_nl : p->n_layers);
  p->a3_nlayers = nlay;
  if (p->a3_cache_a2in && p->a3_sym_flush == nullptr) {
    fail("FLAGOS_S600_A3_CACHE_A2IN=1 requires hb_bpu_mem_cache_flush");
    return;
  }
  // Debug-only knobs (see docs/vendors/bpu/s600_a3_decode.md): _LOAD=fixture,
  // _FIX, _NLAYERS, _RO, _CACHE_A2IN, _SMOKE*, _MEMPROBE.  Production runs with
  // none of them set.
  const bool load_fix = A3EnvStr("FLAGOS_S600_A3_LOAD", "real") == "fixture";
  const std::string dbg = A3ExpandHome(
      A3EnvStr("FLAGOS_S600_A3_DEBUG_DIR", "~/.cache/torch_fl/s600ops/a3_debug"));
  const std::string models = A3ExpandHome(A3EnvStr(
      "FLAGOS_S600_A3_MODELS",
      "~/.cache/torch_fl/s600ops/models/qwen3-0.6b-a3-0.3.0"));
  const std::string weights_root = A3ExpandHome(A3EnvStr(
      "FLAGOS_S600_A3_WEIGHTS",
      "~/.cache/torch_fl/s600ops/weights/qwen3-0.6b-a3-0.3.0"));
  const std::string fix = A3ExpandHome(A3EnvStr("FLAGOS_S600_A3_FIX", dbg + "/fix"));
  auto has_meta = [](const std::string& d) {
    FILE* f = std::fopen((d + "/meta.txt").c_str(), "r");
    if (f != nullptr) { std::fclose(f); return true; }
    return false;
  };
  // P': default a3qkv8s_k; fall back to legacy a3qkv8s if the package still has it.
  std::string pdir = A3EnvStr("FLAGOS_S600_A3_P_DIR", "");
  if (pdir.empty()) {
    pdir = models + "/a3qkv8s_k";
    if (!has_meta(pdir) && has_meta(models + "/a3qkv8s")) pdir = models + "/a3qkv8s";
  }
  const std::string adir = A3EnvStr("FLAGOS_S600_A3_A_DIR", "");
  auto pick_opt = [&](const char* envn, const char* sub, const char* legacy) {
    const std::string e = A3EnvStr(envn, "");
    if (!e.empty()) return e;
    const std::string cand = models + "/" + sub;
    if (legacy != nullptr && !has_meta(cand) && has_meta(models + "/" + legacy))
      return models + "/" + legacy;
    return cand;
  };
  const std::string a1dir = pick_opt("FLAGOS_S600_A3_A1_DIR", "a1q4b", "a3_a1");
  const std::string a2dir = pick_opt("FLAGOS_S600_A3_A2_DIR", "a2qk4a", "a3_a2");
  auto pick_tdir = [&](const char* envn, const std::string& sub) {
    const std::string e = A3EnvStr(envn, "");
    if (!e.empty()) return e;
    const std::string cand = models + "/" + sub;
    if (!has_meta(cand) && load_fix && has_meta(fix + "/" + sub))
      return fix + "/" + sub;
    return cand;
  };
  const std::string t1dir = pick_tdir("FLAGOS_S600_A3_T1_DIR", "a3_t1");
  const std::string t2dir = pick_tdir("FLAGOS_S600_A3_T2_DIR", "a3_t2");
  const std::string t3dir = pick_tdir("FLAGOS_S600_A3_T3_DIR", "a3_t3");
  const std::string wdir = A3ExpandHome(A3EnvStr("FLAGOS_S600_A3_W2_DIR", weights_root + "/w2"));
  const std::string qdir = A3ExpandHome(A3EnvStr("FLAGOS_S600_A3_QKV_WEIGHTS", weights_root + "/qkv"));
  const std::string ndir = A3ExpandHome(A3EnvStr("FLAGOS_S600_A3_NORM_WEIGHTS", weights_root + "/norm"));
  const std::string qktab_path = A3ExpandHome(A3EnvStr("FLAGOS_S600_A3_QKTAB", models + "/qktab.bin"));
  const std::string sk_path = A3ExpandHome(A3EnvStr("FLAGOS_S600_A3_SK", models + "/a3_sK.bin"));
  const std::string sv_path = A3ExpandHome(A3EnvStr("FLAGOS_S600_A3_SV", models + "/a3_sV.bin"));
  const bool a1a2_on = A3EnvStr("FLAGOS_S600_A3_A1A2", "1") != "0";
  // Validate the package before touching the BPU heaps: a missing file should
  // name itself and the env var that moves it, not fail mid-load.
  {
    auto chk = [](const std::string& path, const char* what, std::string* miss) {
      FILE* f = std::fopen(path.c_str(), "rb");
      if (f != nullptr) { std::fclose(f); return true; }
      *miss += "  - [" + std::string(what) + "] " + path + "\n";
      return false;
    };
    std::string miss;
    chk(pdir + "/meta.txt", "P' model dir", &miss);
    if (a1a2_on) {
      chk(a1dir + "/meta.txt", "A1 model dir", &miss);
      chk(a2dir + "/meta.txt", "A2 model dir", &miss);
      chk(qktab_path, "rope/qknorm tables", &miss);
      chk(sk_path, "K scale table", &miss);
      chk(sv_path, "V scale table", &miss);
    }
    chk(t1dir + "/meta.txt", "T1 model dir", &miss);
    chk(t2dir + "/meta.txt", "T2 model dir", &miss);
    chk(t3dir + "/meta.txt", "T3 model dir", &miss);
    if (!load_fix) {
      chk(qdir + "/lay00_q0_Whi.bin", "A3 QKV weights (qkv/)", &miss);
      chk(qdir + "/lay00_v_Wlo.bin", "A3 QKV weights (qkv/)", &miss);
      chk(wdir + "/lay00_o_bcat.bin", "W2 o-proj weights (w2/)", &miss);
      chk(wdir + "/lay00_gate_bcat.bin", "W2 gate/up weights (w2/)", &miss);
      chk(wdir + "/lay00_down_bcat.bin", "W2 down weights (w2/)", &miss);
      chk(ndir + "/lay00_postnorm.bin", "norm/ weights", &miss);
      chk(ndir + "/final_norm.bin", "norm/ weights", &miss);
    } else {
      chk(fix + "/a3_t1/in_0.bin", "debug fixture dir (FLAGOS_S600_A3_FIX)", &miss);
    }
    if (!miss.empty()) {
      fprintf(stderr,
              "FD_A3: ERROR: incomplete A3 model package / weights; missing files:\n%s"
              "  model package root : %s  (FLAGOS_S600_A3_MODELS; contains a3qkv8s_k/ a1q4b/ a2qk4a/ a3_t1/ a3_t2/ a3_t3/ qktab.bin a3_sK.bin a3_sV.bin)\n"
              "  weights root       : %s  (FLAGOS_S600_A3_WEIGHTS; subdirs w2/ qkv/ norm/)\n"
              "  overrides          : FLAGOS_S600_A3_{P_DIR,A1_DIR,A2_DIR,T1_DIR,T2_DIR,T3_DIR,QKTAB,SK,SV,W2_DIR,QKV_WEIGHTS,NORM_WEIGHTS}\n",
              miss.c_str(), models.c_str(), weights_root.c_str());
      fail("incomplete A3 model package / weights:\n" + miss);
      return;
    }
  }
  p->a3_ndir = ndir;
  if (A3EnvOn("FLAGOS_S600_A3_MEMPROBE", false)) {
    int best = 0;
    for (int mb = 64; mb <= 2560; mb += 64) {
      void* q = reinterpret_cast<void*>(g_a3_alloc(static_cast<uint64_t>(mb) * 1048576ULL, 0));
      if (q == nullptr) break;
      g_a3_free(reinterpret_cast<uint64_t>(q));
      best = mb;
    }
    fprintf(stderr, "FD_A3_MEMPROBE: max single alloc at FdInitA3 entry = %d MB\n", best);
  }
  p->a3_hnorm.assign(1024, 0);
  p->a3_hidden.assign(1024, 0);
  p->a3_shared = reinterpret_cast<void*>(g_a3_alloc(kA3ShBytes, 0));
  if (p->a3_shared == nullptr) {
    fail("A3 shared activation alloc failed");
    return;
  }
  std::memset(p->a3_shared, 0, kA3ShBytes);
  std::string err;
  if (!A3LoadTask(pdir, nlay, &p->a3_p, &err, 1)) {
    fail("P' task load failed (" + pdir + "): " + err);
    return;
  }
  if (!A3InitPLayout(p, pdir, &err)) {
    fail("P' task bind failed (" + pdir + "): " + err);
    return;
  }
  {
    const std::string romode = A3EnvStr("FLAGOS_S600_A3_RO", "auto");
    p->a3_p_ro_static = (p->a3_p_layout == 1);
    if (romode == "static") p->a3_p_ro_static = 1;
    if (romode == "dynamic") p->a3_p_ro_static = 0;
  }
  if (!adir.empty() && !A3LoadTask(adir, nlay, &p->a3_a, &err))
    fprintf(stderr, "FD_A3: A' load %s failed: %s (placeholder)\n", adir.c_str(), err.c_str());
  if (!A3LoadTask(t1dir, nlay, &p->a3_t1, &err, 4)) {
    fail("T1 task load failed (" + t1dir + "): " + err);
    return;
  }
  if (!A3LoadTask(t2dir, nlay, &p->a3_t2, &err, 5)) {
    fail("T2 task load failed (" + t2dir + "): " + err);
    return;
  }
  if (!A3LoadTask(t3dir, nlay, &p->a3_t3, &err, 6)) {
    fail("T3 task load failed (" + t3dir + "): " + err);
    return;
  }
  // The T-chain connector wiring and weight loaders use fixed buffer indices
  // from the Qwen3-0.6B model contract; reject truncated task tables before
  // touching any of those slots.
  if (p->a3_t1.loaded && p->a3_t1.slots < 14) {
    fail("T1 task has too few slots (" + std::to_string(p->a3_t1.slots) +
         " < 14)");
    return;
  }
  if (p->a3_t2.loaded && p->a3_t2.slots < 26) {
    fail("T2 task has too few slots (" + std::to_string(p->a3_t2.slots) +
         " < 26)");
    return;
  }
  if (p->a3_t3.loaded && p->a3_t3.slots < 23) {
    fail("T3 task has too few slots (" + std::to_string(p->a3_t3.slots) +
         " < 23)");
    return;
  }
  // shared connector wiring (all layers share one activation set)
  uint8_t* sh = static_cast<uint8_t*>(p->a3_shared);
  for (int l = 0; l < nlay; ++l) {
    if (p->a3_p.loaded) p->a3_p.devs[l][p->a3_p_i_aq3] = sh + kA3ShAq3;
    if (p->a3_t1.loaded) {
      p->a3_t1.devs[l][2] = sh + kA3ShX;
      p->a3_t1.devs[l][13] = sh + kA3ShAtt;
      p->a3_t1.devs[l][5] = sh + kA3ShAout;
      p->a3_t1.devs[l][9] = sh + kA3ShX1;
    }
    if (p->a3_t2.loaded) {
      p->a3_t2.devs[l][12] = sh + kA3ShAout;
      for (int j = 0; j < 3; ++j) p->a3_t2.devs[l][23 + j] = sh + kA3ShAct + 8192 * j;
    }
    if (p->a3_t3.loaded) {
      p->a3_t3.devs[l][16] = sh + kA3ShX1;
      p->a3_t3.devs[l][17] = sh + kA3ShX;
      p->a3_t3.devs[l][19] = sh + kA3ShHn;
      for (int j = 0; j < 3; ++j) p->a3_t3.devs[l][20 + j] = sh + kA3ShAct + 8192 * j;
    }
  }
  // weights
  int np = 0;
  std::string wmsg = "(not loaded)";
  std::string wfail;
  if (p->a3_p.loaded) {
    if (!A3LoadPWeights(p, nlay, qdir, &np, &wfail)) {
      fail("P' weight load failed (" + wfail + ")");
      return;
    }
  }
  if (p->a3_t1.loaded || p->a3_t2.loaded || p->a3_t3.loaded) {
    if (load_fix) {
      bool fix_ok = A3LoadTFix(p, nlay, fix, &wfail);
      if (fix_ok && !A3CopyFileToDev(fix + "/a3_t1/in_2.bin", sh + kA3ShX,
                                     2048)) {
        wfail = fix + "/a3_t1/in_2.bin";
        fix_ok = false;
      }
      if (fix_ok && !A3CopyFileToDev(fix + "/a3_t1/in_13.bin", sh + kA3ShAtt,
                                     4096)) {
        wfail = fix + "/a3_t1/in_13.bin";
        fix_ok = false;
      }
      if (!fix_ok) {
        fail("T fixture weight load failed (" + wfail + ")");
        return;
      }
      wmsg = "fixture";
    } else {
      if (!A3LoadTWeightsReal(p, nlay, wdir, ndir, &wmsg, &wfail)) {
        fail("T1/T2/T3 weight load failed (" + wfail + "; " + wmsg + ")");
        return;
      }
    }
  }
  // ---- split A' (A1 + A2 QK4) ----
  std::string a12msg = "(disabled)";
  if (a1a2_on && p->a3_p.loaded &&
      p->a3_t1.loaded && p->a3_t2.loaded && p->a3_t3.loaded) {
    std::string err1;
    if (!A3LoadTask(a1dir, nlay, &p->a3_a1, &err1, 2)) {
      fail("A1 task load failed (" + a1dir + "): " + err1);
      return;
    }
    if (!A3LoadTask(a2dir, nlay, &p->a3_a2, &err1, 3)) {
      fail("A2 task load failed (" + a2dir + "): " + err1);
      return;
    }
    if (!A3BindA1A2(p, a1dir, a2dir, models, nlay, &a12msg)) {
      fail("A1/A2 task bind failed: " + a12msg);
      return;
    }
    p->a3_wired = true;
  }
  p->a3_enabled = true;
  if (p->a3_wired && A3EnvStr("FLAGOS_S600_A3_ASYNC", "1") != "0") {
    p->a3_stream = SuperStreamCreate();
    if (p->a3_stream != nullptr && p->a3_kn_from_p) {
      p->a3_ev_p = SuperEventCreate();
      if (p->a3_ev_p == nullptr) {
        fprintf(stderr, "FD_A3: event create failed; falling back to sync path\n");
        SuperStreamDestroy(p->a3_stream);
        p->a3_stream = nullptr;
      }
    }
    if (p->a3_stream == nullptr)
      fprintf(stderr, "FD_A3: async stream unavailable; using sync path\n");
  }
  auto task_mb = [&](const FdA3Task& t) {
    return t.loaded ? (t.layer_stride * nlay + t.sh_stride + t.sh_cache_stride) / 1048576.0
                    : 0.0;
  };
  double cache_mb = 0.0;
  for (const FdA3Task* t : {&p->a3_p, &p->a3_t1, &p->a3_t2, &p->a3_t3, &p->a3_a1, &p->a3_a2})
    if (t->loaded) cache_mb += t->sh_cache_stride / 1048576.0;
  const double arena_mb = task_mb(p->a3_p) + task_mb(p->a3_a) + task_mb(p->a3_t1) +
                          task_mb(p->a3_t2) + task_mb(p->a3_t3) +
                          task_mb(p->a3_a1) + task_mb(p->a3_a2);
  fprintf(stderr,
          "FD_A3: loaded nlay=%d P'=%s(layout=%d ro=%s %d/%d qkv w) A'=%s(A1=%s A2=%s wired=%d) "
          "T1=%s T2=%s T3=%s load=%s w=%s weights=(%s) shared=%.1fKB arenas=%.1fMB "
          "cacheable=%.2fMB a12=%s qktab=%s\n",
          nlay, p->a3_p.loaded ? "ok" : "no", p->a3_p_layout,
          p->a3_p_ro_static ? "static" : "dynamic", np, p->a3_p.loaded ? nlay : 0,
          p->a3_wired ? "ok" : (p->a3_a.loaded ? "ok" : "placeholder"),
          p->a3_a1.loaded ? "ok" : "no", p->a3_a2.loaded ? "ok" : "no",
          p->a3_wired ? 1 : 0, p->a3_t1.loaded ? "ok" : "no",
          p->a3_t2.loaded ? "ok" : "no", p->a3_t3.loaded ? "ok" : "no",
          load_fix ? "fixture" : "real", wmsg.c_str(), qdir.c_str(), kA3ShBytes / 1024.0,
          arena_mb, cache_mb, a12msg.c_str(),
          p->a3_qktab_dev != nullptr ? "loaded" : "none");
  if (p->a3_stream != nullptr)
    fprintf(stderr, "FD_A3: async=1%s (kn from %s)\n",
            p->a3_kn_from_p ? " pathA(ev-p)" : " legacy",
            p->a3_kn_from_p ? "P'" : "A1");
  if (p->a3_wired && A3FreeF16Default()) {
    p->a3_free_f16 = true;
    for (int l = 0; l < p->n_layers; ++l) {
      FdLayer& L = p->layers[l];
      L.q = at::Tensor(); L.k = at::Tensor(); L.v = at::Tensor();
      L.o = at::Tensor(); L.gate = at::Tensor(); L.up = at::Tensor();
      L.down = at::Tensor();
    }
    fprintf(stderr, "FD_A3: released f16 q/k/v/o/gate/up/down tensors (FREE_F16=1)\n");
  }
  if (A3EnvOn("FLAGOS_S600_A3_SMOKE", false)) A3Smoke(p, load_fix);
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
  const bool a3_on0 = A3EnvOn("FLAGOS_S600_A3", false);
  const bool a3_free = a3_on0 && A3FreeF16Default();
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
  if (!a3_free) {
    TORCH_CHECK(static_cast<int>(p->qtab.size()) == n_layers &&
                    static_cast<int>(p->ktab.size()) == n_layers,
                "fd create: table layer count");
  }
  auto opt = p->embed_w.options();
  auto mk = [&](std::initializer_list<int64_t> sz) {
    return at::empty(sz, opt);
  };
  {
    const char* kvenv = std::getenv("FLAGOS_S600_KV_LAYOUT");
    p->kv8 = !(kvenv != nullptr && std::strcmp(kvenv, "16") == 0);
    // A3+free mode: no f16 KV cache needed (A' uses int8 qk_b/pv_b in its own
    // arenas) -> skip allocation/validation of the 73MB f16 KV.
    if (a3_free) p->kv8 = false;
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
  if (!a3_free) {
    FdInitQkNormSuper(p);
    FdInitAttnI8(p);
    FdInitTaskA(p);
  }
  FdInitA3(p);
  // Reflect what the caller passed: when free16 is on the f16 layer weights
  // are absent even if A3 setup later fails, so nothing may fall back to them.
  p->a3_free_f16 = a3_free;
  return p;
}

void FdReset(FdPlan* p) {
  if (!p) return;
  p->position = 0;
  if (p->a3_wired) {
    for (int l = 0; l < p->a3_nlayers; ++l) {
      std::memset(p->a3_a2.devs[l][p->a3_a2_i_qkb], 0, 163840);
      std::memset(p->a3_a2.devs[l][p->a3_a2_i_pvb], 0, 196608);
      std::memset(p->a3_a2.devs[l][p->a3_a2_i_sm], 0, 16384);
    }
    for (int i = 0; i < 8; ++i) p->a3_task_ns[i] = 0;
    p->a3_calls = 0;
  }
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
  A3Teardown(p);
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
  if (p->a2ta_kern != nullptr) {
    SuperFree(p->a2ta_kern);
    p->a2ta_kern = nullptr;
  }
  if (LibraryHandle() != nullptr) {
    auto fr = reinterpret_cast<Ai8FreeFn>(dlsym(LibraryHandle(), "hb_bpu_mem_free"));
    if (fr != nullptr) {
      for (void* a : {p->a2ta_arena, p->a2ta_kv_arena, p->a2ta_sh_arena}) {
        if (a != nullptr) {
          fr(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(a)));
        }
      }
    }
    p->a2ta_arena = nullptr;
    p->a2ta_kv_arena = nullptr;
    p->a2ta_sh_arena = nullptr;
  }
  for (auto* k : p->super_owned) SuperFree(k);
  p->super_owned.clear();
  p->super_kerns.clear();
  p->super_shared_internal.clear();
  p->super_layers.clear();
  delete p;
}

// ---- Full A3 decode step: embed -> L0 quant -> nlay x (P'->A1->host->A2->T1->T2->T3)
//      -> lm_head -> argmax ----
static int64_t FdDecodeA3(FdPlan* p, const at::Tensor& token_ids) {
  // FdDecode holds g_fd_mu through the failure check and the whole step.
  const auto t_all0 = std::chrono::steady_clock::now();
  TORCH_CHECK(p->position >= 0 && p->position < p->max_seq,
              "fd decode: position out of range");
  TORCH_CHECK(p->position < A3_NPOS,
              "fd decode(A3): position ", p->position,
              " is out of range; A3 supports positions [0, ", A3_NPOS,
              ") (64 tokens) regardless of max_seq; reset or use a shorter context");
  const int pos = p->position;
  uint8_t* sh = static_cast<uint8_t*>(p->a3_shared);
  TORCH_CHECK(sh != nullptr, "fd decode(A3): A3 shared buffers are missing");
  for (int i = 0; i < 8; ++i) p->a3_task_ns[i] = 0;
  const auto& first = p->layers[0];
  at::Tensor ids = token_ids.scalar_type() == at::kLong
                       ? token_ids
                       : token_ids.to(at::kLong);
  const unsigned long long te0 = A2taNow();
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
      embedded = (lookup(p->embed_state, p->embed_w.const_data_ptr(),
                         token_ids.const_data_ptr(), 1, i64, 1,
                         p->state_h.data_ptr(), p->hidden, p->vocab, &us) == 0);
    }
  }
  if (!embedded) {
    at::Tensor emb = at::embedding(p->embed_w, ids);
    p->state_h.copy_(emb.view_as(p->state_h));
  }
  TORCH_CHECK(RmsNormOwnExt(p->state_h, first.input_norm, p->state_n, p->hidden, 1),
              "fd decode(A3): initial rmsnorm failed");
  // x_0 (residual hidden, unnormed) -> shared X; h_norm_0 -> Aq3
  std::memcpy(sh + kA3ShX, p->state_h.const_data_ptr(), 2048);
  std::memcpy(p->a3_hnorm.data(), p->state_n.const_data_ptr(), 2048);
  if (pos == 0) {
    for (int l = 0; l < p->a3_nlayers; ++l) {
      std::memset(p->a3_a2.devs[l][p->a3_a2_i_qkb], 0, 163840);
      std::memset(p->a3_a2.devs[l][p->a3_a2_i_pvb], 0, 196608);
      std::memset(p->a3_a2.devs[l][p->a3_a2_i_sm], 0, 16384);
    }
  }
  unsigned long long tq = A2taNow();
  A3QuantHidden(p, 0);
  p->a3_task_ns[7] += A2taNow() - tq;
  std::string a3err;
  for (int l = 0; l < p->a3_nlayers; ++l) {
    if (!A3RunLayer(p, l, true, pos, &a3err)) {
      p->a3_failed = true;
      p->a3_error = a3err;
      TORCH_CHECK(false, "fd decode(A3): ", a3err);
    }
    if (l + 1 < p->a3_nlayers) {
      std::memcpy(p->a3_hnorm.data(), sh + kA3ShHn, 2048);
      tq = A2taNow();
      A3QuantHidden(p, l + 1);
      p->a3_task_ns[7] += A2taNow() - tq;
    }
  }
  std::memcpy(p->state_n.data_ptr(), sh + kA3ShHn, 2048);
  tq = A2taNow();
  TaeMmBatchInto({p->state_n}, {p->lm_head_w}, {p->logits.view({1, -1})},
                 p->cores);
  p->a3_task_ns[7] += A2taNow() - tq;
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
  const auto t_end = std::chrono::steady_clock::now();
  const double embed_ms = static_cast<double>(A2taNow() - te0) / 1e6;
  p->position++;
  const double tot_ms =
      std::chrono::duration<double, std::milli>(t_end - t_all0).count();
  if (A3EnvOn("FLAGOS_S600_A3_STATS", false) && p->a3_stream != nullptr) {
    fprintf(stderr,
            "FD_A3_DECODE[async] pos=%d tok=%lld total=%.3fms | P'A1=%.3f host=%.3f "
            "A2=%.3f T1-3=%.3f misc=%.3f (BPU=%.3f)\n",
            pos, static_cast<long long>(tok), tot_ms, p->a3_task_ns[0] / 1e6,
            p->a3_task_ns[2] / 1e6, p->a3_task_ns[3] / 1e6,
            p->a3_task_ns[4] / 1e6, p->a3_task_ns[7] / 1e6,
            (p->a3_task_ns[0] + p->a3_task_ns[2] + p->a3_task_ns[3] +
             p->a3_task_ns[4]) / 1e6);
  } else if (A3EnvOn("FLAGOS_S600_A3_STATS", false)) {
    fprintf(stderr,
            "FD_A3_DECODE pos=%d tok=%lld total=%.3fms | P'=%.3f A1=%.3f host=%.3f A2=%.3f "
            "T1=%.3f T2=%.3f T3=%.3f misc=%.3f (A'=%.3f P'+T=%.3f emb=%.3f)\\n",
            pos, static_cast<long long>(tok), tot_ms, p->a3_task_ns[0] / 1e6,
            p->a3_task_ns[1] / 1e6, p->a3_task_ns[2] / 1e6, p->a3_task_ns[3] / 1e6,
            p->a3_task_ns[4] / 1e6, p->a3_task_ns[5] / 1e6, p->a3_task_ns[6] / 1e6,
            p->a3_task_ns[7] / 1e6,
            (p->a3_task_ns[1] + p->a3_task_ns[2] + p->a3_task_ns[3]) / 1e6,
            (p->a3_task_ns[0] + p->a3_task_ns[4] + p->a3_task_ns[5] +
             p->a3_task_ns[6]) / 1e6,
            embed_ms);
  }
  return tok;
}
int64_t FdDecode(FdPlan* p, const at::Tensor& token_ids) {
  TORCH_CHECK(p != nullptr, "fd decode: null plan");
  std::lock_guard<std::mutex> lock(g_fd_mu);
  if (p->a3_failed) {
    TORCH_CHECK(false, "fd decode(A3): A3 is unavailable after setup/execution "
                       "failure: ", p->a3_error);
  }
  if (p->a3_enabled && p->a3_wired) {
    return FdDecodeA3(p, token_ids);
  }
  if (p->a3_enabled && !g_a3_warned) {
    g_a3_warned = true;
    std::fprintf(stderr,
                 "FD_A3: skeleton loaded (P'/T1/T2/T3) but Task-A' is not wired "
                 "yet; decode uses the existing FD path\n");
  }
  if (p->a3_free_f16) {
    TORCH_CHECK(false,
                "FD_A3: FLAGOS_S600_A3_FREE_F16 dropped the f16 layer weights "
                "but the A3 decode path is not available: ",
                p->a3_error.empty() ? "Task-A' is not wired" : p->a3_error);
  }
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
  unsigned long long a2ta_calls = 0, a2ta_host_ns = 0, a2ta_dev_ns = 0;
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
    if (p->a2ta_enabled && p->kv8) {
      FdTaskAKvWrite(p, lay, p->position, p->kn.const_data_ptr(),
                     p->v.const_data_ptr());
    }
    kv_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - tkv0).count();
    const int dec_L = p->position + 1;
    if (const char* kd = std::getenv("FLAGOS_S600_TASK_A_DUMP_KV")) {
      if (kd[0] != '\0' && dec_L == p->a2ta_target_L) {
        char path[600];
        std::snprintf(path, sizeof(path), "%s/qn_l%02d.bin", kd, lay);
        FILE* f = std::fopen(path, "wb");
        if (f != nullptr) {
          std::fwrite(p->qn.const_data_ptr(), 1, 16ull * 128 * 2, f);
          std::fclose(f);
        }
        const size_t row = static_cast<size_t>(p->max_seq) * p->n_kv *
                           p->head_dim * 2;
        const size_t off = static_cast<size_t>(lay) * row;
        std::snprintf(path, sizeof(path), "%s/k_l%02d.bin", kd, lay);
        f = std::fopen(path, "wb");
        if (f != nullptr) {
          std::fwrite(static_cast<const uint8_t*>(p->kv_k.const_data_ptr()) + off,
                      1, static_cast<size_t>(p->a2ta_target_L) * 8 * 128 * 2, f);
          std::fclose(f);
        }
        std::snprintf(path, sizeof(path), "%s/v_l%02d.bin", kd, lay);
        f = std::fopen(path, "wb");
        if (f != nullptr) {
          std::fwrite(static_cast<const uint8_t*>(p->kv_v.const_data_ptr()) + off,
                      1, static_cast<size_t>(p->a2ta_target_L) * 8 * 128 * 2, f);
          std::fclose(f);
        }
      }
    }
    at::Tensor attn_out = p->attn;
    bool used_ta = false;
    if (p->a2ta_enabled && p->kv8 &&
        (p->a2ta_all || dec_L == p->a2ta_target_L) && !p->a2ta_ovf[lay] &&
        (p->a2ta_layer < 0 || p->a2ta_layer == lay)) {
      unsigned long long hns = 0, dns = 0;
      if (FdTaskAStep(p, lay, dec_L, &hns, &dns)) {
        used_ta = true;
        ++a2ta_calls;
        a2ta_host_ns += hns;
        a2ta_dev_ns += dns;
        attn_out = p->dec_attn;
      }
    }
    if (used_ta) {
      // Task-A replaced the whole attention block for this layer.
    } else if (p->kv8) {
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
    if (used_ta) {
      const char* dd = std::getenv("FLAGOS_S600_TASK_A_DUMP");
      if (dd != nullptr && dd[0] != '\0') {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/taskA_attn_l%02d.bin", dd, lay);
        FILE* f = std::fopen(path, "wb");
        if (f != nullptr) {
          std::fwrite(attn_out.const_data_ptr(), 1, 16ull * 128 * 2, f);
          std::fclose(f);
        }
      }
    } else if (!p->a2ta_old_dump_dir.empty() && dec_L == p->a2ta_target_L) {
      char path[512];
      std::snprintf(path, sizeof(path), "%s/old_attn_l%02d.bin",
                    p->a2ta_old_dump_dir.c_str(), lay);
      FILE* f = std::fopen(path, "wb");
      if (f != nullptr) {
        std::fwrite(attn_out.const_data_ptr(), 1, 16ull * 128 * 2, f);
        std::fclose(f);
      }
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
    p->a2ta_total_calls += a2ta_calls;
    if (a2ta_calls > 0) {
      fprintf(stderr,
              "FD_TASK_A L=%d calls=%llu host_us=%.2f dev_us=%.2f\n",
              p->position + 1, a2ta_calls, a2ta_host_ns / 1e3,
              a2ta_dev_ns / 1e3);
      if (g_a2ta_prof) {
        fprintf(stderr,
                "FD_TASK_A_PROF L=%d kvq=%.2f kvw=%.2f kvf=%.2f prep=%.2f "
                "fin=%.2f run=%.2f inv=%.2f post=%.2f (ms/step)\n",
                p->position + 1, g_a2ta_p[0] / 1e6, g_a2ta_p[1] / 1e6,
                g_a2ta_p[2] / 1e6, g_a2ta_p[3] / 1e6, g_a2ta_p[4] / 1e6,
                g_a2ta_p[5] / 1e6, g_a2ta_p[6] / 1e6, g_a2ta_p[7] / 1e6);
        for (int i = 0; i < 10; ++i) g_a2ta_p[i] = 0;
      }
      if (p->a2ta_all && p->position == p->a2ta_target_L - 1) {
        int ovf = 0;
        for (auto v : p->a2ta_ovf) ovf += (v != 0);
        fprintf(stderr, "FD_TASK_A_ALL layers_overflow=%d\n", ovf);
      }
    }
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
  TORCH_CHECK(!p->a3_failed && !p->a3_free_f16 && !p->a3_wired,
              "fd prefill: A3 is decode-only; feed prompt tokens through decode");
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
