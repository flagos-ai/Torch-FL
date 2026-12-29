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

// Native S600 VPU kernel runtime for the BPU aten kernels.
//
// The generated kernels in generated/bpu_kernels.cc describe each op as one
// (or two) VPU kernel families -- a legacy slot family ("binary", "unary560",
// "unary528", "736", "f16.binary", "f16.unary560") or an elementwise program
// op name ("log", "sigmoid", ...). This layer:
//
//   * dlopens libs600ops.so (S600OPS_LIB / S600OPS_ROOT, or the loader path),
//   * builds and caches a VPU kernel + its S600_VPU_IMAGE_LEN image per
//     (kind, op, unys, bucket, slope); every cache entry owns its buffers,
//   * implements aten's broadcasting / scalar / non-contiguous semantics in
//     C++ over the host-mapped BPU memory and submits with s600_run_ext, so a
//     contiguous same-shape bucket-sized tensor is used in place (zero copy)
//     and anything else is materialised into a bucket-sized scratch,
//   * throws a c10::Error (TORCH_CHECK) on every unsupported dtype, shape or
//     parameter instead of falling back to the CPU.
//
// There is no Python and no NumPy in this path.

#pragma once

#include <ATen/core/Tensor.h>
#include <c10/core/Scalar.h>
#include <flagos.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace flagos {
namespace bpu {
namespace s600 {

// One kernel family selected for a dtype. kind == nullptr means the dtype is
// not supported by that op (the runtime raises a clear TORCH_CHECK).
struct OpSignature {
  const char* kind;
  const char* op;
  const char* unys;
};

// Generic elementwise entry points used by generated/bpu_kernels.cc.
at::Tensor Unary(const at::Tensor& self, const OpSignature& f32,
                 const OpSignature& f16);
at::Tensor Binary(const at::Tensor& self, const at::Tensor& other,
                  const at::Scalar& alpha, const OpSignature& f32,
                  const OpSignature& f16);
// Scalar-second (or scalar-first for rsub) elementwise ops. Avoids the
// composite scalar_tensor + broadcast materialisation for mul.Scalar etc.
at::Tensor BinaryScalar(const at::Tensor& self, const at::Scalar& other,
                        const at::Scalar& alpha, bool scalar_first,
                        const OpSignature& f32, const OpSignature& f16);

// Parameterised / special elementwise ops. Their per-operator wrappers are
// generated into generated/bpu_kernels.cc and registered through the generated
// bpu_register.inc; these runtime functions hold the shared implementation.
at::Tensor LeakyRelu(const at::Tensor& self, const at::Scalar& negative_slope);
at::Tensor Elu(const at::Tensor& self, const at::Scalar& alpha,
               const at::Scalar& scale, const at::Scalar& input_scale);
at::Tensor Gelu(const at::Tensor& self, const std::string& approximate);
at::Tensor Softplus(const at::Tensor& self, const at::Scalar& beta,
                    const at::Scalar& threshold);
at::Tensor PowTensorScalar(const at::Tensor& self, const at::Scalar& exponent);

// Library/context access for the hand-written companion kernels (s600_mm.cc).
// The caller must hold RuntimeMutex() around LibraryHandle()/RuntimeContext()
// and around any libs600ops call that uses the shared s600_ctx. Recursive so a
// sync hook (which may drain the runtime) can be called from a path that
// already holds it.
std::recursive_mutex& RuntimeMutex();
void* LibraryHandle();
void* RuntimeContext();

// Multi-core TAE fp16 matmul batch used by the Qwen3 plan executor.
// `inputs[i]` is M=1 f16 (K elems, shape [1,K] or [1,1,K]); `weights[i]` is
// f16 [N,K] (nn.Linear) or [K,N] (mm).  Opens all available cores once with
// s600_open_multi(0, ...) and keeps the core-bound contexts process-wide.
FLAGOS_EXPORT std::vector<at::Tensor> TaeMmBatch(const std::vector<at::Tensor>& inputs,
                                   const std::vector<at::Tensor>& weights,
                                   int ncores);
// Like TaeMmBatch but writes each result into the caller's preallocated
// contiguous f16 output tensor (keeps the caller pointer set stable so the
// per-core task bindings are reused instead of rebound every call).
FLAGOS_EXPORT std::vector<at::Tensor> TaeMmBatchInto(
    const std::vector<at::Tensor>& inputs,
    const std::vector<at::Tensor>& weights,
    const std::vector<at::Tensor>& outputs, int ncores);
// Per-core s600_get_cache_stats() for the batch contexts (ntasks/rebinds...).
FLAGOS_EXPORT std::vector<std::vector<uint64_t>> TaeMmBatchStats();
// f16/head-major TAE bmm (s600_tae_bmm_f16_qk/pv). Returns true when the
// loaded libs600ops exports both symbols.  strides are in uint16 elements.
FLAGOS_EXPORT bool TaeBmmF16Available();
FLAGOS_EXPORT void TaeBmmF16Qk(const at::Tensor& q, const at::Tensor& k_base,
                               at::Tensor& scores, int L, int n_kv_heads,
                               int64_t k_head_stride, float scale);
FLAGOS_EXPORT void TaeBmmF16Pv(const at::Tensor& probs, const at::Tensor& v_base,
                               at::Tensor& out, int L, int n_kv_heads,
                               int64_t v_head_stride);
FLAGOS_EXPORT bool TaeBmmF16AsyncAvailable();
FLAGOS_EXPORT void TaeBmmF16QkSubmit(const at::Tensor& q, const at::Tensor& k_base,
                                     int L, int n_kv_heads,
                                     int64_t k_head_stride, float scale);
FLAGOS_EXPORT void TaeBmmF16QkFinish(at::Tensor& scores, int L);
FLAGOS_EXPORT void TaeBmmF16PvSubmit(const at::Tensor& probs,
                                     const at::Tensor& v_base, int L,
                                     int n_kv_heads, int64_t v_head_stride);
FLAGOS_EXPORT void TaeBmmF16PvFinish(at::Tensor& out);
FLAGOS_EXPORT bool TaeBmmF16PvF32Available();
FLAGOS_EXPORT void TaeBmmF16PvF32(const at::Tensor& probs,
                                   const at::Tensor& v_base, at::Tensor& out,
                                   int L, int n_kv_heads,
                                   int64_t v_head_stride);

// isa fused rmsnorm_f16 (single-row D=128/256/512/1024; D=128 rows=4/8/16).
// out must not alias x/w. Returns true on success; availability false when
// the loaded libs600ops predates s600_own_rmsnorm_*.
FLAGOS_EXPORT bool OwnRmsNormAvailable();
FLAGOS_EXPORT bool RmsNormOwnOut(const at::Tensor& x, const at::Tensor& w,
                                 at::Tensor& out, int rows);
// ext_ex zero-copy variants (padded static slots; no host copy/sync)
FLAGOS_EXPORT bool RmsNormOwnExt(const at::Tensor& x, const at::Tensor& w,
                                 at::Tensor& out, int d, int rows);
// isa fused rope_f16 (rows in {4,8,16}, head_dim 128, f32 math -> f16 out).
FLAGOS_EXPORT void KvWriteChunk(const at::Tensor& kv_k, const at::Tensor& kv_v,
                                const at::Tensor& k, const at::Tensor& v,
                                int n_rep, int layer, int pos, int t);
FLAGOS_EXPORT bool OwnRopeAvailable();
// True when the loaded SDK uses the new f16 rope table layout (every 4 rows
// 1024B: [cos128 f16 | sin128 f16 | pad]); false for the legacy f32 layout.
FLAGOS_EXPORT bool OwnRopeF16Table();
FLAGOS_EXPORT bool RopeOwnOut(const at::Tensor& x, const at::Tensor& cs,
                              at::Tensor& out, int rows);
FLAGOS_EXPORT bool OwnAddAvailable();
FLAGOS_EXPORT bool OwnAddOut(const at::Tensor& x, const at::Tensor& residual,
                             at::Tensor& out);
FLAGOS_EXPORT void TaeAttnF16(const at::Tensor& q, const at::Tensor& k_base,
                             const at::Tensor& v_base, at::Tensor& out,
                             int L, int n_kv_heads, int64_t stride, float scale);
FLAGOS_EXPORT bool TaeBmmF32MultiAvailable();
FLAGOS_EXPORT bool TaeBmmF32Multi(const at::Tensor& a, const at::Tensor& b,
                                  at::Tensor& c, int B, int M, int K, int N);
FLAGOS_EXPORT bool OwnQkNormBigAvailable();
FLAGOS_EXPORT bool QkNormBigOut(const at::Tensor& x, const at::Tensor& wtab,
                                at::Tensor& out, int rows);
FLAGOS_EXPORT bool OwnQkNormAvailable();
FLAGOS_EXPORT bool QkNormRopeOut(const at::Tensor& x, const at::Tensor& wcs,
                                 at::Tensor& out, int rows);
FLAGOS_EXPORT bool QkNormRopeExt(const at::Tensor& x, const at::Tensor& wcs,
                                 at::Tensor& out, int rows);
FLAGOS_EXPORT void OwnAsyncBegin(int kind, int rows);
FLAGOS_EXPORT void OwnAsyncSubmit(const at::Tensor& x, const at::Tensor& w,
                                  at::Tensor& out, int nbytes);
FLAGOS_EXPORT void OwnAsyncSync();
FLAGOS_EXPORT void QkNormPrefillBatch(const at::Tensor& qin,
                                      const at::Tensor& qtab,
                                      at::Tensor& qout,
                                      const at::Tensor& kin,
                                      const at::Tensor& kpairtab,
                                      at::Tensor& kout, int past, int t,
                                      int n_heads, int n_kv);
FLAGOS_EXPORT bool OwnAddRmsnormAvailable();
FLAGOS_EXPORT bool OwnAddRmsnormOut(const at::Tensor& x,
                                    const at::Tensor& residual,
                                    const at::Tensor& w, at::Tensor& h,
                                    at::Tensor& y, int rows);
// Zero-copy packed form: packed_in/out are per-row [x|residual] / [h|y]
// f16 buffers (rows*2048 elements); w is the raw 1024 f16 weight.
FLAGOS_EXPORT bool OwnAddRmsnormRaw(const at::Tensor& packed_in,
                                    const at::Tensor& w,
                                    at::Tensor& packed_out, int rows);

// Cumulative batch profile: calls, jobs, prep_ns, batch_call_ns, total_ns,
// libs600ops-reported time_us. Pass reset=true to clear after reading.
FLAGOS_EXPORT std::vector<uint64_t> TaeMmBatchProfile(bool reset);

// Core-bound contexts owned by the TAE batch layer (opened via
// s600_open_multi); returns up to `want` handles in `out`.  Used by the FD
// prefill multi-core attention path so it shares the same per-core contexts
// instead of opening a second set.
FLAGOS_EXPORT int TaeBatchContexts(void** out, int want);

// Async runtime bridge used by s600_stream.cc. Each returns false / nullptr
// when the loaded libs600ops predates the async stream API, so stream creation
// falls back to the Phase 0 placeholder tokens and the ops stay synchronous.
bool AsyncRuntimeAvailable();
void* AsyncStreamCreate();
bool AsyncStreamDestroy(void* stream);
bool AsyncStreamSync(void* stream, bool is_default);
FLAGOS_EXPORT bool AsyncCtxSync();
// Completion queries for the stream layer. StreamQuery records a marker event
// on the runtime stream and asks the runtime whether everything queued before
// it has completed; EventCreate/Record/Query/Sync/Destroy back torch events
// with real s600_event_* handles so a pending submission is never reported as
// complete. When the loaded libs600ops predates the event API, callers
// keep the conservative recorded/stream-sync
// fallback. Query results are 1 = complete, 0 = pending, -1 = error/unrecorded.
void* AsyncEventCreate();
void AsyncEventDestroy(void* event);
bool AsyncEventRecord(void* event, void* stream);
int AsyncEventQuery(void* event);
bool AsyncEventSync(void* event);
int AsyncStreamQuery(void* stream);
bool AsyncWorkPending();

// Diagnostics for Phase 1: async submission counters plus the runtime's
// s600_get_cache_stats() (task/binding budget pressure). Returns false when
// the loaded libs600ops has no cache-stats symbol; the counters are still set.
struct RuntimeAsyncStats {
  uint64_t ext_submits = 0;
  uint64_t copy_submits = 0;
  uint64_t dependency_syncs = 0;
  uint64_t fallbacks = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t task_evictions = 0;
  uint64_t rebinds = 0;
  uint64_t ntasks = 0;
  uint32_t nsessions = 0;
};
FLAGOS_EXPORT bool RuntimeGetStats(RuntimeAsyncStats* out);
FLAGOS_EXPORT void RuntimeResetStats();
// Drop the main Runtime context's cached sessions/bindings (s600_reset);
// frees per-ctx task handles while keeping the core/context open.
FLAGOS_EXPORT void RuntimeReset();

// isa's self-developed fused silu_mul_f16 kernel from libs600ops
// (s600_own_silu_mul_make_n + s600_run).  Buffers are padded to the kernel
// bucket internally; returns a tensor with the exact input shape/dtype.
FLAGOS_EXPORT at::Tensor SiluMulOwn(const at::Tensor& gate,
                                    const at::Tensor& up,
                                    bool reuse_out = false);
// Zero-copy padded form for graph/capture: gate/up/out hold the whole
// kernel bucket (SiluPadElems(n) f16); only the first n outputs are useful.
FLAGOS_EXPORT int SiluPadElems(int n);
FLAGOS_EXPORT bool OwnSiluRaw(const at::Tensor& gate_pad,
                              const at::Tensor& up_pad, at::Tensor& out_pad,
                              int n);

// ---------------------------------------------------------------------------
// Minimal device-task record/replay prototype (working tree, env-gated).
//
// Records the device submissions of one eager decode step so a C++ replay
// loop can re-issue them without Python/ATen/allocator/hook overhead. Host
// ops (cat/clone/to_copy/embedding/views) are not device tasks and are not
// recorded; the plan/IR work replaces them with static KV writes and fused
// kernels. This is a timing prototype for measuring the replay ceiling, not
// yet the production plan executor.
// ---------------------------------------------------------------------------
enum S600ReplayKind : int {
  kReplayVpuExt = 1,     // VPU elementwise via run_ext/run_ext_async
  kReplayVpuCopy = 2,    // VPU elementwise recorded on copy path
  kReplayTaeMm = 3,      // s600_tae_mm_f16
  kReplayTaeBmm = 4,     // s600_tae_bmm_f32
  kReplayVpuReduce = 5,  // s600_vpu_reduce_f32
  kReplayVpuSoftmax = 6, // s600_vpu_row_softmax_f32
  kReplayOwnSilu = 7,    // s600_own_silu_mul_make_n + run_ext
};

struct S600ReplayTask {
  // Pin a recorded TAE handle independently of the weight LRU. Versioned
  // inputs must not change between capture and replay.
  std::shared_ptr<void> prepared_weight;
  at::Tensor source_weight;
  uint32_t weight_version = 0;
  int kind = 0;
  const void* kernel = nullptr;  // KernelDesc* for VPU tasks
  int nbufs = 0;
  void* ptrs[8] = {nullptr};
  size_t sizes[8] = {0};
  unsigned char roles[8] = {0};  // 1=input, 2=output, 4=workspace
  int i0 = 0;
  int i1 = 0;
  int i2 = 0;
  int i3 = 0;
  uint64_t clean_mask = 0;
  uint64_t invalidate_mask = 0;
  const char* name = nullptr;
};

FLAGOS_EXPORT bool S600ReplayRecording();
FLAGOS_EXPORT void S600ReplayStart();
FLAGOS_EXPORT void S600ReplayStop();
FLAGOS_EXPORT size_t S600ReplayTaskCount();
FLAGOS_EXPORT void S600ReplayRecordTask(const S600ReplayTask& task);
// Replays the recorded tasks `iters` times. When `remap` is true every
// output/workspace gets a fresh buffer (old->new pointer map) so the runtime
// does not serialize on identical binding pointer sets. Returns name/value
// pairs (replay_ms, tasks, etc.).
FLAGOS_EXPORT std::vector<std::pair<std::string, double>> S600ReplayRun(int iters, bool remap, bool use_async = true);


}  // namespace s600
}  // namespace bpu
}  // namespace flagos
