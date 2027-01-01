// Copyright (c) 2026, BAAI. All rights reserved.
//
// Adopted from https://github.com/pytorch/pytorch/tree/main/test/cpp_extensions/open_registration_extension/torch_openreg
// Below is the original copyright:
// Copyright (c) Meta Platforms, Inc. and affiliates.

#include "fallback.h"
#include "route.h"

#include <ATen/MemoryOverlap.h>
#include <runtime/generator.h>

#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
#include <native_host/cuda_graph.h>
#endif

#include <ATen/core/op_registration/adaption.h>
#include <ATen/native/CPUFallback.h>
#include <flagos_env.h>
#include <torch/library.h>

namespace at::native::flagos {

TORCH_LIBRARY_FRAGMENT(flagos, m) {
  m.def("strict_host_routes(bool enabled) -> ()", [](bool enabled) {
    SetStrictHostRoutes(enabled);
  });
  m.def("route_stats(bool reset=False) -> Dict(str, int)", [](bool reset) {
    c10::Dict<std::string, int64_t> result;
    for (const auto& item : RouteStats(reset)) result.insert(item.first, item.second);
    return result;
  });
  m.def("cpu_fallback_allowed() -> bool", &CpuFallbackAllowed);
}

// Unregistered NLL operators bypass the generated device checks. Once fallback
// copies the arguments to CPU, a misplaced target or gradient is indistinguishable.
static void CheckNllDevices(const c10::FunctionSchema& schema, const torch::jit::Stack& stack) {
  const auto& name = schema.name();
  const bool backward = name == "aten::nll_loss_backward" || name == "aten::nll_loss2d_backward";
  if (!backward && name != "aten::nll_loss_forward" && name != "aten::nll_loss2d_forward") {
    return;
  }
  const auto& args = schema.arguments();
  const size_t self = backward ? 1 : 0;
  std::optional<c10::Device> device = torch::jit::peek(stack, self, args.size()).toTensor().device();
  for (size_t i = 0; i < args.size(); ++i) {
    const auto& value = torch::jit::peek(stack, i, args.size());
    if (i != self && value.isTensor()) {
      c10::impl::check_and_update_common_device(
          device, value.toTensor(), name.c_str(), args[i].name().c_str());
    }
  }
}

void cpu_fallback(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
  std::optional<RouteEvent> event;
  if (RouteStatsEnabled()) {
    // This is the boxed catch-all. A config lookup could load a table on
    // paths that never use it and would not prove registration.
    const auto& schema = op.schema();
    auto name = schema.name().c_str();
    if (schema.name().rfind("aten::", 0) == 0) name += 6;
    event.emplace(name, "unregistered", "none", "device_check",
                  schema.overload_name().c_str());
  }
#if defined(FLAGOS_NATIVE_CUDA_GRAPHS)
  if (event) event->reason = "graph_capture";
  TORCH_CHECK(!c10::flagos::cuda_graph_capture_active(),
              "CPU fallback is unavailable during CUDA Graph capture: ", op.schema());
  if (event) event->reason = "device_check";
#endif
  // Validate before CPU staging erases the original devices, including
  // those of empty tensors in a mixed cat argument list.
  if (op.schema().name() == "aten::cat") {
    const auto& args = op.schema().arguments();
    const auto& tensors = torch::jit::peek(*stack, 0, args.size());
    if (tensors.isTensorList()) {
      std::optional<c10::Device> device;
      // CPU staging makes independent copies and loses output aliases.
      at::Tensor out;
      if (op.schema().overload_name() == "out") {
        out = torch::jit::peek(*stack, 2, args.size()).toTensor();
        at::assert_no_internal_overlap(out);
      }
      for (const auto& tensor : tensors.toTensorVector()) {
        c10::impl::check_and_update_common_device(
            device, tensor, "aten::cat", "tensors");
        if (out.defined()) at::assert_no_overlap(out, tensor);
      }
    }
  }
  CheckNllDevices(op.schema(), *stack);
  if (event) event->reason = "cpu_fallback_disallowed";
  TORCH_CHECK(CpuFallbackAllowed(),
              "native FlagGems hosts do not permit CPU fallback: ", op.schema());
  static const bool log_enabled = LogEnabled("fallback");
  if (log_enabled) {
    const auto& schema = op.schema();
    const auto name = schema.overload_name().empty()
        ? schema.name()
        : schema.name() + "." + schema.overload_name();
    fprintf(stderr, "[flagos cpu_fallback] %s\n", name.c_str());
  }
  // If the wheel leaves random_.from unclaimed, CPU staging must consume
  // the selected device generator without advancing the global CPU stream.
  const auto& schema = op.schema();
  if (schema.name() == "aten::random_" && schema.overload_name() == "from") {
    const auto count = schema.arguments().size();
    const auto& output = torch::jit::peek(*stack, 0, count).toTensor();
    if (output.numel() != 0) {
      at::assert_no_internal_overlap(output);
      // Validate bounds with ATen before reserving a seed, including casts.
      const auto low = torch::jit::peek(*stack, 1, count).toInt();
      const auto high = torch::jit::peek(*stack, 2, count).toOptional<int64_t>();
      at::empty({0}, output.options().device(at::kCPU)).random_(low, high);
      auto& generator = torch::jit::peek(*stack, 3, count);
      const auto seed = c10::flagos::ReserveSeed(
          generator.toOptional<at::Generator>(), output.get_device());
      generator = at::detail::createCPUGenerator(seed);
    }
  }
  if (event) {
    event->effective = "cpu_fallback";
    event->reason = "unregistered";
  }
  if (schema.name() == "aten::fill_") {
    auto& target = torch::jit::peek(*stack, 0, schema.arguments().size());
    auto self = target.toTensor();
    if (self.numel() && at::has_internal_overlap(self) == at::MemOverlap::Yes) {
      // A constant fill can write each broadcast location once. The generic
      // fallback's copy-back would reject the original expanded destination.
      auto sizes = self.sizes().vec();
      for (int64_t d = 0; d < self.dim(); ++d) {
        if (self.stride(d) == 0) sizes[d] = 1;
      }
      target = self.as_strided(sizes, self.strides());
      at::native::cpu_fallback(op, stack);
      stack->back() = self;
      return;
    }
  }
  at::native::cpu_fallback(op, stack);
}

} // namespace at::native::flagos
