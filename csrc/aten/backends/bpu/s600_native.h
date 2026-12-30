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

#ifndef FLAGOS_CSRC_ATEN_BACKENDS_BPU_S600_NATIVE_H_
#define FLAGOS_CSRC_ATEN_BACKENDS_BPU_S600_NATIVE_H_

// Reusable native helpers behind the generated BPU operator kernels.
//
// scripts/codegen/codegen_bpu.py owns every aten::* kernel registered on
// PrivateUse1, including the per-op signature adaptation and the selection of
// the operation a category performs (comparison mode, any/all flag, scalar
// binary family, gather/cat/reduction/softmax/matmul binding, ...). The
// generated wrappers in generated/bpu_kernels.cc call the helpers declared
// here for the parts that are shared primitives rather than per-operator
// policy: device/tensor validation, broadcast and host-mapped element loops,
// VPU/TAE submission and the small enum/copy/bitwise primitives.
//
// A new operator that fits an existing category is a registry-only change in
// codegen_bpu.py. A new primitive operation belongs in this helper layer; no
// per-operator wrapper belongs in the shared .cc files.

#include <ATen/ATen.h>
#include <ATen/core/Tensor.h>
#include <c10/core/Scalar.h>

#include <optional>

namespace at {
namespace native {
namespace flagos {
namespace bpu {

// -------------------------------------------------------------------------
// copy / gather / fill helpers (s600_small_ops.cc)
// -------------------------------------------------------------------------

// Fill `t` with `value` over its logical layout.
void FillConst(const at::Tensor& t, const at::Scalar& value);

// Row gather shared by embedding and index_select (dim must be 0).
at::Tensor TakeRows(const at::Tensor& table, const at::Tensor& index,
                    int64_t dim, const char* op);

// Shared arange implementation for the three arange overloads.
at::Tensor MakeArange(const at::Scalar& start, const at::Scalar& end,
                      const at::Scalar& step,
                      std::optional<at::ScalarType> dtype,
                      std::optional<at::Layout> layout,
                      std::optional<at::Device> device,
                      std::optional<bool> pin_memory, const char* op);

// -------------------------------------------------------------------------
// comparison / bool / bitwise helpers (s600_small_ops.cc)
// -------------------------------------------------------------------------

// mode: 0 = le, 1 = lt, 2 = eq, 3 = ne.
at::Tensor CompareTensorImpl(const at::Tensor& self, const at::Tensor& other,
                             int mode, const char* op);
at::Tensor CompareScalarImpl(const at::Tensor& self, const at::Scalar& other,
                             int mode, const char* op);

// `dim == std::nullopt` reduces the whole tensor; `is_any` selects any/all.
at::Tensor AnyAllImpl(const at::Tensor& self, std::optional<int64_t> dim,
                      bool keepdim, bool is_any, const char* op);

// mode: 0 = bitwise_or, 1 = bitwise_and.
at::Tensor BitwiseTensorImpl(const at::Tensor& self, const at::Tensor& other,
                             int mode, const char* op);

void SelectMaxima(const at::Tensor& src, int64_t outer, int64_t width,
                  int64_t inner, at::Tensor* values, at::Tensor* indices);

// Hardware dispatch and replay: the generated kernels own ATen shape checks,
// layout selection and output allocation.
void RunMeanRows(const at::Tensor& src, at::Tensor& out, int64_t rows,
                 int64_t cols);
void RunBatchedGemm(const at::Tensor& a, const at::Tensor& b, at::Tensor& out);
void RunPackedGemm(const at::Tensor& a, const at::Tensor& weight,
                   at::Tensor& out, int b_nk);
at::Tensor SoftmaxImpl(const at::Tensor& self, int64_t dim,
                       bool half_to_float, int safe, const char* op);

}  // namespace bpu
}  // namespace flagos
}  // namespace native
}  // namespace at

#endif  // FLAGOS_CSRC_ATEN_BACKENDS_BPU_S600_NATIVE_H_
