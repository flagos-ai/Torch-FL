#pragma once
// C++ full-device decode executor skeleton (Qwen3 S600).
// PlanHandle owns weights/KV/tables and static activations; Python performs
// one call per decode step.  Embedding/argmax are ATen placeholders until
// isa device kernels land.
#include "s600_runtime.h"
#include "s600_super.h"
#include <ATen/ATen.h>
#include <cstdint>
#include <vector>

namespace flagos::bpu::s600 {
struct FdLayer {
  at::Tensor q, k, v, o, gate, up, down, input_norm, post_norm, q_norm, k_norm;
};
// One layer's supertask (Task2: O+post norm+gate/up+silu+down+next norm).
struct FdSuperLayer {
  SuperKernel* kern = nullptr;
  // Backing arena for this layer's static buffers (weights + rodata): one
  // allocation per layer instead of 8-12 small/medium ones so the device
  // allocator does not round each 3MB weight matrix up to a 4MB segment.
  at::Tensor arena;
  std::vector<at::Tensor> bufs;  // per-slot persistent tensor (empty if borrowed)
  std::vector<void*> devs;       // per-slot device pointer
  int slot_attn = -1;
  int slot_x = -1;
  int slot_h = -1;
  int slot_post_ln = -1;
  int slot_next_ln = -1;
  size_t x_bytes = 0;
  size_t attn_bytes = 0;
  bool task2 = false;
};
struct FdPlan {
  int n_layers = 0, n_heads = 0, n_kv = 0, head_dim = 0, hidden = 0;
  int inter = 0, vocab = 0, max_seq = 0, n_rep = 0, cores = 4, position = 0;
  float eps = 1e-6f, scale = 0.08838834764831845f;
  at::Tensor embed_w, lm_head_w, final_norm_w;
  std::vector<FdLayer> layers;
  std::vector<std::vector<at::Tensor>> qtab, ktab;
  at::Tensor kv_k, kv_v;
  at::Tensor hidden_a, hidden_b, norm, q, k, v, qn, kn, attn, proj, gate, up, mlp, logits;
  at::Tensor dec_attn;  // f16 [n_heads*head_dim] device PV output (decode dev chain)
  at::Tensor state, scratch, state_h, state_n, scratch_n;
  // Supertask (Task2) integration: env FLAGOS_S600_SUPER_DIR (+SUPER=0
  // fallback).  Task2 takes separate x/h pointers into the existing 4096B
  // `state` ([state_h | state_n]) and updates them in place, so no extra
  // state buffer is needed.
  std::vector<SuperKernel*> super_kerns;  // per super-layer (may alias)
  std::vector<SuperKernel*> super_owned;  // unique loaded kernels (owned)
  // Internal Task2 scratch buffers (Aq/O_f32/.../ACT16) shared by all super
  // layers: only one synchronous SuperRun is in flight at a time, so the
  // layer tasks can reuse the same scratch.  Indexed by buffer slot.
  std::vector<at::Tensor> super_shared_internal;
  std::vector<FdSuperLayer> super_layers;
  // Optional fused qk-norm+rope supertask (env FLAGOS_S600_SUPER_QKNORM_DIR):
  // 6 buffers q/qtab/qn/k/ktab/kn, all bound from FD tensors per call.
  SuperKernel* qkn_kern = nullptr;  // owned
  std::vector<void*> qkn_devs;      // SuperSlotCount() entries
  bool qkn_enabled = false;
  bool super_loaded = false;
  bool super_task2 = false;
  bool super_run = false;  // FLAGOS_S600_SUPER_RUN=1 required to execute
  bool super_smoke = false;
  bool super_smoke_done = false;
  bool super_share_one = false;
  // Debug dump (env FLAGOS_S600_SUPER_DUMP=<dir> [+SUPER_DUMP_POS=8]):
  // writes lay0 attn / state_in / state_out_{old,super} for A/B comparison.
  std::string super_dump_dir;
  int super_dump_pos = 8;
  int silu_pad = 0;  // padded element count for silu gate/up/mlp (bucket)
  void* embed_state = nullptr;  // isa s600_embed (device embedding)
  at::Tensor pf_hidden, pf_hidden2, pf_zero, pf_norm, pf_q, pf_qn, pf_k, pf_kn, pf_v;
  at::Tensor pf_attn, pf_proj, pf_gate, pf_up, pf_mlp, pf_logits;
  // Padded flat buffers backing pf_gate/up/mlp for the OwnSiluRaw fast path
  // (numel = SiluPadElems(T*inter)); views pf_gate/up/mlp cover the first
  // T*inter elements for the TAE batches.
  at::Tensor pf_gate_pad, pf_up_pad, pf_mlp_pad;
  bool pf_silu_raw = false;
  at::Tensor pf_qtab, pf_ktab;
  void* pf_sep16 = nullptr;   // isa separate-pointer add_rmsnorm rows=16
  // Per-layer + final norm weight repeated 16 times: [16,1024] f16.
  // Layout: 2*l = input_norm of layer l, 2*l+1 = post_norm of layer l,
  // 2*n_layers = final norm.
  std::vector<at::Tensor> pf_wrep16;
  // 8-head compact token-major KV layout [n_layers, max_seq, n_kv, head_dim]
  // (env FLAGOS_S600_KV_LAYOUT=16 keeps the legacy 16-head head-major layout).
  bool kv8 = true;
  at::Tensor dec_scores, dec_probs;  // f32 [16 * max_seq] decode attention scratch
  at::Tensor pf_scores, pf_probs;    // f32 [16 * 16 * lpad] prefill head-major scratch
  at::Tensor pf_sm_param;            // own masked-softmax param buffer
  int pf_lpad = 0;
  void* argmax_state = nullptr;  // isa device argmax (f16 logits -> int32 token)
  // Multi-core prefill attention: core-bound contexts shared with TAE batch
  // (env FLAGOS_S600_PF_ATTN_CORES, default 4, 1 = legacy single-core).
  void* pf_attn_ctxs[4] = {nullptr, nullptr, nullptr, nullptr};
  int pf_attn_ncores = 0;
  unsigned long long pf_chunks = 0, pf_total_ns = 0, pf_qkbuild_ns = 0,
                             pf_qknorm_ns = 0, pf_kv_ns = 0, pf_attn_ns = 0,
                             pf_norm_ns = 0, pf_tae_ns = 0,
                             pf_qk_ns = 0, pf_sm_ns = 0, pf_pv_ns = 0,
                             pf_argmax_ns = 0, pf_silu_ns = 0;
  // env-gated FD debug stats (FLAGOS_S600_FD_STATS=1)
  unsigned long long stat_steps = 0, stat_total_ns = 0, stat_embed_ns = 0,
                             stat_kv_ns = 0, stat_argmax_ns = 0;
  // decode split accumulators (FLAGOS_S600_FD_SPLIT=1 prints per step)
  unsigned long long dec_mm_ns = 0, dec_qk_ns = 0, dec_sm_ns = 0,
                             dec_pv_ns = 0, dec_norm_ns = 0, dec_silu_ns = 0,
                             dec_lm_ns = 0, dec_rms_ns = 0, dec_qkn_ns = 0,
                             dec_super_ns = 0, dec_super_dev_ns = 0;
  unsigned long long dec_super_calls = 0;
  unsigned long long dec_qkn_calls = 0, dec_qkn_dev_ns = 0;
  // Decode attention with pre-quantized KV + device i8 QK/PV
  // (env FLAGOS_S600_DEC_ATTN_I8=1, default off).  Requires kv8 and
  // n_heads/n_kv/head_dim = 16/8/128; L<=64 uses nblk=1, overflow/L>64 falls
  // back to the f16 KV path.
  bool attn_i8_enabled = false;
  // Cacheable BPU buffers (hb_bpu_mem_alloc BPU_CACHEABLE): host writes/reads
  // hit cache and are flushed with hb_bpu_mem_cache_flush.
  void* ai8_qk_b = nullptr;  // [n_layers][2][8][128][64] int8
  void* ai8_pv_b = nullptr;  // [n_layers][2][8][64][128] int8
  void* ai8_a_qk = nullptr;  // 65536 B
  void* ai8_c_qk = nullptr;  // 196608 B (f32 48*16*64)
  void* ai8_a_pv = nullptr;  // 49152 B
  void* ai8_c_pv = nullptr;  // 393216 B (f32 48*16*128)
  void* ai8_scores = nullptr;  // 16*256 f32
  void* ai8_probs = nullptr;   // 16*256 f32
  void* ai8_attn = nullptr;    // 2048 f16
  std::vector<uint8_t> ai8_overflow;  // per layer: f16 fallback
  std::vector<uint8_t> ai8_warned;    // per layer: overflow logged once
  std::vector<int8_t> ai8_kl;  // host copy of K low-term: [lay][g][n][d]
  void* ai8_sym_qk = nullptr;
  void* ai8_sym_pv = nullptr;
  void* ai8_sym_sm = nullptr;
  void* ai8_sym_alloc = nullptr;
  void* ai8_sym_free = nullptr;
  void* ai8_sym_flush = nullptr;
  void* ai8_sym_memcpy = nullptr;
  const uint8_t* ai8_qk_perm = nullptr;
  const int16_t (*ai8_qk2_cmap)[3] = nullptr;
  float ai8_sQ[28] = {}, ai8_sK[28] = {}, ai8_sV[28] = {};
  float ai8_limQ[28] = {}, ai8_limK[28] = {}, ai8_limV[28] = {};
  unsigned long long dec_ai8_used = 0, dec_ai8_fb = 0;
  bool ai8_prof = false;  // FLAGOS_S600_AI8_PROF=1 stage timers
  unsigned long long ai8p_step[16] = {};
};
FLAGOS_EXPORT FdPlan* FdCreate(std::vector<at::Tensor> const& flat,
                              std::vector<std::vector<at::Tensor>> const& qtab,
                              std::vector<std::vector<at::Tensor>> const& ktab,
                              int n_layers, int n_heads, int n_kv, int head_dim,
                              int hidden, int inter, int vocab, int max_seq,
                              double eps, double scale, int cores);
FLAGOS_EXPORT int64_t FdDecode(FdPlan* p, const at::Tensor& token_ids);
FLAGOS_EXPORT void FdReset(FdPlan* p);
FLAGOS_EXPORT void FdDestroy(FdPlan* p);
FLAGOS_EXPORT int FdPosition(FdPlan* p);
FLAGOS_EXPORT int64_t FdPrefill(FdPlan* p, const at::Tensor& ids16);
FLAGOS_EXPORT void FdPrefillStats(FdPlan* p, unsigned long long out[8]);
FLAGOS_EXPORT void FdGetStats(FdPlan* p, unsigned long long out[5]);
}  // namespace flagos::bpu::s600
