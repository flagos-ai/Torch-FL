// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <xpu/defs.h>
#include <xpu/refactor/context/xpukernel_newcontext.h>
#include <xpu/refactor/xpukernel_math.h>
#include <xpu/runtime.h>
#include <xdnn_pytorch/xdnn_pytorch.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void check(const char* stage, int status) {
  std::printf("%s: %d\n", stage, status);
  if (status != XPU_SUCCESS) {
    std::fprintf(stderr, "%s failed: %s (%d)\n", stage, xpu_strerror(status), status);
    std::exit(EXIT_FAILURE);
  }
}

class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t bytes) {
    check("xpu_malloc", xpu_malloc(&data_, bytes, XPU_MEM_MAIN));
  }
  ~DeviceBuffer() {
    if (data_ != nullptr) {
      xpu_free(data_);
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  float* data() const { return static_cast<float*>(data_); }

 private:
  void* data_ = nullptr;
};
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc != 2) {
    return EXIT_FAILURE;
  }
  const int target = std::atoi(argv[1]);
  int count = 0;
  check("xpu_device_count", xpu_device_count(&count));
  if (target < 0 || target >= count) {
    std::fprintf(stderr, "Requested device %d outside the %d visible devices\n", target, count);
    return EXIT_FAILURE;
  }
  check("xpu_set_device", xpu_set_device(target));
  int active = -1;
  check("xpu_current_device", xpu_current_device(&active));
  std::printf("XRE device %d of %d; active device %d\n", target, count, active);
  if (active != target) {
    return EXIT_FAILURE;
  }

  constexpr int size = 128;
  constexpr int iterations = 64;
  const std::vector<int64_t> shape{size};
  std::array<float, size> left{}, right{}, output{};
  for (int i = 0; i < size; ++i) {
    left[i] = static_cast<float>(i);
    right[i] = 7.0f;
  }
  DeviceBuffer a(sizeof(left)), b(sizeof(right)), result(sizeof(output));
  check("host-to-device left", xpu_memcpy(a.data(), left.data(), sizeof(left), XPU_HOST_TO_DEVICE));
  check("host-to-device right", xpu_memcpy(b.data(), right.data(), sizeof(right), XPU_HOST_TO_DEVICE));

  XPUStream stream = nullptr;
  check("xpu_stream_create", xpu_stream_create(&stream));
  auto* context = xpytorch::xpu::api::create_context();
  if (context == nullptr) {
    std::fprintf(stderr, "XDNN create_context failed\n");
    return EXIT_FAILURE;
  }
  context->set_stream(stream);
  for (int iteration = 0; iteration < iterations; ++iteration) {
    std::printf("iteration %d: submitting native FP32 broadcast_add\n", iteration + 1);
    check("broadcast_add", xpytorch::xpu::api::broadcast_add(
        context, a.data(), b.data(), result.data(), shape, shape));
    std::puts("waiting on the XRE stream");
    check("xpu_wait", xpu_wait(stream));
  }
  check("device-to-host", xpu_memcpy(output.data(), result.data(), sizeof(output), XPU_DEVICE_TO_HOST));
  for (int i = 0; i < size; ++i) {
    if (output[i] != left[i] + right[i]) {
      std::fprintf(stderr, "Value mismatch at element %d: %g\n", i, output[i]);
      return EXIT_FAILURE;
    }
  }
  context->set_stream(nullptr);
  check("xpu_stream_destroy", xpu_stream_destroy(stream));
  std::printf("verified %d elements after %d native adds and explicit waits\n", size, iterations);
  return EXIT_SUCCESS;
}
