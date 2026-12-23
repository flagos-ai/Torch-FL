// Copyright (c) 2026, BAAI. All rights reserved.
//
// Adopted from https://github.com/pytorch/pytorch/tree/main/test/cpp_extensions/open_registration_extension/torch_openreg
// Below is the original copyright:
// Copyright (c) Meta Platforms, Inc. and affiliates.

#pragma once

#include <c10/core/Allocator.h>

#if defined(FLAGOS_NATIVE_NVIDIA_GRAPHS) || defined(USE_ASCEND)
#include <ATen/core/TensorBase.h>
#include <c10/core/Stream.h>
#include <flagos.h>
#endif

namespace c10::flagos {

c10::Allocator* GetHostAllocator();

#if defined(FLAGOS_NATIVE_NVIDIA_GRAPHS) || defined(USE_ASCEND)
void CopyPinnedAsync(
    const at::TensorBase& dst, const at::TensorBase& src, size_t bytes,
    MemcpyKind direction, c10::Stream stream);
void ReleaseCompletedPinnedCopies();
#endif

} // namespace c10::flagos
