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
#include <string>
#include <vector>

namespace {
void require_success(const char* stage, int status) {
  if (status != XPU_SUCCESS) {
    std::fprintf(stderr, "%s failed: %s (%d)\n", stage, xpu_strerror(status), status);
    std::exit(EXIT_FAILURE);
  }
}

std::string pci_address(int device) {
  uint64_t address = 0;
  require_success("reading PCI address", xpu_device_get_attr(&address, XPUATTR_PCI_ADDRESS, device));
  const auto packed = static_cast<unsigned>(address);
  std::array<char, 16> name{};
  std::snprintf(name.data(), name.size(), "%04x:%02x:%02x.%x", packed >> 16,
                (packed >> 8) & 0xff, (packed >> 3) & 0x1f, packed & 7);
  return name.data();
}

class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t bytes) {
    require_success("xpu_malloc", xpu_malloc(&data_, bytes, XPU_MEM_MAIN));
  }
  ~DeviceBuffer() { xpu_free(data_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  float* data() const { return static_cast<float*>(data_); }

 private:
  void* data_ = nullptr;
};

void wait_for_stream(XPUStream stream) {
  const auto status = xpu_wait(stream);
  if (status != XPU_SUCCESS) {
    std::fprintf(stderr, "xpu_wait failed: %s (%d)\n", xpu_strerror(status), status);
    std::exit(2);
  }
}

void check_fp16_matmul(xpytorch::xpu::api::Context* context) {
  constexpr int width = 4;
  constexpr uint16_t one = 0x3c00;
  constexpr uint16_t four = 0x4400;
  const std::vector<int64_t> shape{width, width};
  const std::vector<int64_t> strides{width, 1};
  std::array<uint16_t, width * width> values{};
  values.fill(one);
  DeviceBuffer left(sizeof(values)), right(sizeof(values)), result(sizeof(values));
  require_success("copy FP16 left operand", xpu_memcpy(left.data(), values.data(), sizeof(values), XPU_HOST_TO_DEVICE));
  require_success("copy FP16 right operand", xpu_memcpy(right.data(), values.data(), sizeof(values), XPU_HOST_TO_DEVICE));
  const auto tensor = [&](DeviceBuffer& buffer) {
    return xdnn_pytorch::Tensor(xdnn_pytorch::Shape(shape), xdnn_pytorch::Stride(strides),
                                xdnn_pytorch::ScalarType::kfloat16, buffer.data(),
                                xdnn_pytorch::MemoryFormat::Default, 0, false);
  };
  const auto a = tensor(left);
  const auto b = tensor(right);
  auto output = tensor(result);

  // Match the default SDK stream and FP16 shape used by the portable test.
  context->set_stream(nullptr);
  std::puts("XPU FP16 matmul started");
  wait_for_stream(nullptr);
  require_success("FP16 matmul", xdnn_pytorch::matmul(context, a, b, output));
  wait_for_stream(nullptr);
  std::puts("XPU FP16 matmul completed");
  require_success("copy FP16 output", xpu_memcpy(values.data(), result.data(), sizeof(values), XPU_DEVICE_TO_HOST));
  for (const auto value : values) {
    if (value != four) {
      std::fprintf(stderr, "Unexpected FP16 matrix product: 0x%04x\n", static_cast<unsigned>(value));
      std::exit(EXIT_FAILURE);
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  int count = 0;
  require_success("xpu_device_count", xpu_device_count(&count));
  if (argc == 2 && std::string(argv[1]) == "--list") {
    for (int device = 0; device < count; ++device) {
      std::printf("XPU PCI %s\n", pci_address(device).c_str());
    }
    return EXIT_SUCCESS;
  }
  if (argc != 3 || count == 0 || count != std::atoi(argv[2]) || pci_address(0) != argv[1]) {
    std::fprintf(stderr, "XRE visibility does not match the requested PCI address and count\n");
    return EXIT_FAILURE;
  }
  require_success("xpu_set_device", xpu_set_device(0));

  constexpr int size = 128;
  constexpr int iterations = 64;
  const std::vector<int64_t> shape{size};
  std::array<float, size> left{}, right{}, output{};
  for (int i = 0; i < size; ++i) {
    left[i] = static_cast<float>(i);
    right[i] = 7.0f;
  }
  DeviceBuffer a(sizeof(left)), b(sizeof(right)), result(sizeof(output));
  require_success("host-to-device left", xpu_memcpy(a.data(), left.data(), sizeof(left), XPU_HOST_TO_DEVICE));
  require_success("host-to-device right", xpu_memcpy(b.data(), right.data(), sizeof(right), XPU_HOST_TO_DEVICE));

  XPUStream stream = nullptr;
  require_success("xpu_stream_create", xpu_stream_create(&stream));
  auto* context = xpytorch::xpu::api::create_context();
  if (context == nullptr) {
    std::fprintf(stderr, "XDNN create_context failed\n");
    return EXIT_FAILURE;
  }
  context->set_stream(stream);
  for (int i = 0; i < iterations; ++i) {
    require_success("broadcast_add", xpytorch::xpu::api::broadcast_add(
        context, a.data(), b.data(), result.data(), shape, shape));
    std::puts("XPU stream wait started");
    wait_for_stream(stream);
    std::puts("XPU stream wait completed");
  }
  require_success("device-to-host", xpu_memcpy(output.data(), result.data(), sizeof(output), XPU_DEVICE_TO_HOST));
  for (int i = 0; i < size; ++i) {
    if (output[i] != left[i] + right[i]) {
      std::fprintf(stderr, "Value mismatch at element %d: %g\n", i, output[i]);
      return EXIT_FAILURE;
    }
  }
  context->set_stream(nullptr);
  require_success("xpu_stream_destroy", xpu_stream_destroy(stream));
  check_fp16_matmul(context);
  std::printf("XPU %s verified %d native adds and FP16 matmul\n", argv[1], iterations);
  return EXIT_SUCCESS;
}
