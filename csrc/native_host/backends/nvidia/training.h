// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace flagos::nvidia {

cudaError_t LaunchOrderedLayerNorm(const float* input, const float* weight, const float* bias,
                                   float* output, float* mean, float* rstd,
                                   int rows, int width, float epsilon, cudaStream_t stream);
cudaError_t LaunchOrderedLayerNormBackward(
    const float* gradient, const float* input, const float* mean, const float* rstd,
    const float* weight, float* grad_input, float* grad_weight, float* grad_bias,
    int rows, int width, cudaStream_t stream);
cudaError_t LaunchOrderedSoftmax(const float* input, const float* gradient, float* output,
                                  int rows, int width, bool log, cudaStream_t stream);
cudaError_t LaunchOrderedGelu(const float* input, const float* gradient, float* output,
                               int64_t count, cudaStream_t stream);
cudaError_t LaunchOrderedAddProduct(float* input, const float* left, const float* right,
                                     int64_t count, float value, bool divide, cudaStream_t stream);
cudaError_t LaunchOrderedNeg(const float* input, float* output, int64_t count, cudaStream_t stream);
cudaError_t LaunchAllLast(const bool* input, bool* output, int64_t rows, int width, cudaStream_t stream);

}  // namespace flagos::nvidia
