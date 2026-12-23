// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#define USE_CUDA 1

#include <torch/csrc/inductor/aoti_include/common.h>

#include <cstdint>

#define aoti_torch_device_type_cuda() static_cast<int32_t>(at::kPrivateUse1)
#define aoti_torch_flagos_mm_out aoti_torch_mm_out
#define aoti_torch_flagos_convolution aoti_torch_convolution

// Bind the generated CUDA guard calls to the PrivateUse1 runtime.
extern "C" {
int32_t flagos_aoti_create_cuda_guard(int32_t, CUDAGuardHandle*);
int32_t flagos_aoti_delete_cuda_guard(CUDAGuardHandle);
int32_t flagos_aoti_cuda_guard_set_index(CUDAGuardHandle, int32_t);
int32_t flagos_aoti_create_cuda_stream_guard(void*, int32_t, CUDAStreamGuardHandle*);
int32_t flagos_aoti_delete_cuda_stream_guard(CUDAStreamGuardHandle);
int32_t flagos_aoti_get_current_cuda_stream(int32_t, void**);
int32_t aoti_torch_flagos__scaled_dot_product_efficient_attention(
    AtenTensorHandle query,
    AtenTensorHandle key,
    AtenTensorHandle value,
    AtenTensorHandle* bias,
    int32_t compute_log_sumexp,
    double dropout_p,
    int32_t is_causal,
    double* scale,
    AtenTensorHandle* out,
    AtenTensorHandle* lse,
    AtenTensorHandle* seed,
    AtenTensorHandle* offset);
}
#define aoti_torch_create_cuda_guard flagos_aoti_create_cuda_guard
#define aoti_torch_delete_cuda_guard flagos_aoti_delete_cuda_guard
#define aoti_torch_cuda_guard_set_index flagos_aoti_cuda_guard_set_index
#define aoti_torch_create_cuda_stream_guard flagos_aoti_create_cuda_stream_guard
#define aoti_torch_delete_cuda_stream_guard flagos_aoti_delete_cuda_stream_guard
#define aoti_torch_get_current_cuda_stream flagos_aoti_get_current_cuda_stream
#include <torch/csrc/inductor/aoti_runtime/utils_cuda.h>
#define aoti_torch_flagos_bmm_out aoti_torch_bmm_out
