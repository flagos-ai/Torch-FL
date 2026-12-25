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

// Hand-written kernels for the parameterised elementwise ops. The generated
// bpu_kernels.h declares them and bpu_register.inc registers them; the actual
// logic lives in s600_runtime.cc so it can share the kernel cache, broadcast
// materialisation and strict error handling with the generic ops.

#include "s600_runtime.h"

#include <string>
#include <string_view>

namespace at {
namespace native {
namespace flagos {

at::Tensor LeakyReluKernelBpu(const at::Tensor& self,
                             const at::Scalar& negative_slope) {
  return ::flagos::bpu::s600::LeakyRelu(self, negative_slope);
}

at::Tensor EluKernelBpu(const at::Tensor& self, const at::Scalar& alpha,
                        const at::Scalar& scale,
                        const at::Scalar& input_scale) {
  return ::flagos::bpu::s600::Elu(self, alpha, scale, input_scale);
}

at::Tensor GeluKernelBpu(const at::Tensor& self, std::string_view approximate) {
  return ::flagos::bpu::s600::Gelu(self, std::string(approximate));
}

at::Tensor SoftplusKernelBpu(const at::Tensor& self, const at::Scalar& beta,
                            const at::Scalar& threshold) {
  return ::flagos::bpu::s600::Softplus(self, beta, threshold);
}

at::Tensor PowTensorScalarKernelBpu(const at::Tensor& self,
                                   const at::Scalar& exponent) {
  return ::flagos::bpu::s600::PowTensorScalar(self, exponent);
}

}  // namespace flagos
}  // namespace native
}  // namespace at
