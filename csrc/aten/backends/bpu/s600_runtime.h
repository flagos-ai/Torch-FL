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

#include <cstdint>
#include <mutex>
#include <string>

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

// Parameterised / special elementwise ops (the kernels are hand-written in
// s600_special.cc and registered through the generated bpu_register.inc).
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

// Async runtime bridge used by s600_stream.cc. Each returns false / nullptr
// when the loaded libs600ops predates the async stream API, so stream creation
// falls back to the Phase 0 placeholder tokens and the ops stay synchronous.
bool AsyncRuntimeAvailable();
void* AsyncStreamCreate();
bool AsyncStreamDestroy(void* stream);
bool AsyncStreamSync(void* stream);
bool AsyncCtxSync();
// Drop the pending copy-path output ranges once a ctx/stream sync has drained
// them (called by s600_stream.cc after a successful sync).
void AsyncClearPending();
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

}  // namespace s600
}  // namespace bpu
}  // namespace flagos
