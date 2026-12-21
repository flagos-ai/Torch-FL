// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <c10/hip/HIPCachingAllocator.h>
#include <c10/hip/HIPFunctions.h>

namespace c10::flagos {

c10::DeviceAllocator* GetHygonCachingAllocator() {
  static auto* allocator = []() {
    // The official CPU torch can load DTK libraries while its CUDA hooks
    // still point to the CPU stub. Initialize the DTK allocator directly.
    c10::hip::HIPCachingAllocator::init(c10::hip::device_count());
    return c10::hip::HIPCachingAllocator::get();
  }();
  return allocator;
}

}  // namespace c10::flagos
