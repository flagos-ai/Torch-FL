// Copyright (c) 2026, BAAI. All rights reserved.
//
// Copied from https://github.com/pytorch/pytorch/tree/main/test/cpp_extensions/open_registration_extension/torch_openreg/csrc/runtime/OpenRegGenerator.cpp
// with namespace c10::openreg renamed to c10::flagos, OpenRegGeneratorImpl renamed to GeneratorImpl,
// and getDefaultOpenRegGenerator renamed to getDefaultGenerator.
// Below is the original copyright:
// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "generator.h"

#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
#include <native_host/cuda_graph.h>
#endif

#include <mutex>

// Default, global generators, one per device.
static std::vector<at::Generator> default_generators;

#if defined(USE_ASCEND)
#include <aten/backends/ascend/acl_graph.h>
#endif

namespace c10::flagos {

const at::Generator& GetDefaultGenerator(c10::DeviceIndex device_index) {
  static bool flag [[maybe_unused]] = []() {
    auto device_nums = DeviceCount();
    if (device_nums > 0) {
      default_generators.resize(device_nums);
      for (c10::DeviceIndex i = 0; i < device_nums; i++) {
        default_generators[i] = at::make_generator<GeneratorImpl>(i);
        default_generators[i].seed();
      }
    }
    return true;
  }();

  const auto device_nums =
      static_cast<c10::DeviceIndex>(default_generators.size());
  TORCH_CHECK(
      device_nums > 0,
      "Cannot get default flagos generator when no flagos devices are available.");

  c10::DeviceIndex idx = device_index;
  if (idx == -1) {
    idx = CurrentDevice();
  }
  TORCH_CHECK(
      idx >= 0 && idx < device_nums,
      "Invalid device index ",
      static_cast<int>(idx),
      " for ",
      static_cast<int>(device_nums),
      " flagos device(s).");
  return default_generators[idx];
}

uint64_t ReserveSeed(
    const std::optional<at::Generator>& generator,
    c10::DeviceIndex device_index) {
#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
  check_cuda_graph_rng();
#elif defined(USE_ASCEND)
  check_ascend_graph_rng();
#endif
  at::Generator gen = generator.has_value() && generator->defined()
      ? *generator
      : GetDefaultGenerator(device_index);
  TORCH_CHECK(
      gen.device().type() == c10::DeviceType::PrivateUse1,
      "Expected a flagos generator, but found ",
      gen.device());
  if (device_index >= 0 && gen.device().has_index()) {
    TORCH_CHECK(
        gen.device().index() == device_index,
        "Expected a generator for flagos:",
        static_cast<int>(device_index),
        ", but found ",
        gen.device());
  }

  // A device-less flagos Generator follows the current device, matching
  // torch.Generator(device="flagos") semantics.
  std::lock_guard<std::mutex> lock(gen.mutex());
  return gen.get<at::CPUGeneratorImpl>()->random64();
}

} // namespace c10::flagos
