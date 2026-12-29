// Copyright (c) 2026, BAAI. All rights reserved.

#pragma once

#include <flagos.h>
#include <sublas.h>

#include <c10/util/Exception.h>

namespace at::native::flagos::biren {

inline void Check(sublasStatus_t status, const char* op) {
  TORCH_CHECK(
      status == SUBLAS_STATUS_SUCCESS,
      op,
      " failed: ",
      sublasGetStatusString(status));
}

class BlasHandle {
 public:
  explicit BlasHandle(int device) {
    auto stream = GetCurrentStreamForDevice(device);
    TORCH_CHECK(
        stream != nullptr, "Current stream for device ", device, " is null");
    Check(sublasCreate(&handle_), "sublasCreate");
    const sublasStatus_t status =
        sublasSetStream(handle_, reinterpret_cast<suStream_t>(stream));
    if (status != SUBLAS_STATUS_SUCCESS) {
      sublasDestroy(handle_);
      handle_ = nullptr;
    }
    Check(status, "sublasSetStream");
  }

  ~BlasHandle() {
    if (handle_ != nullptr) sublasDestroy(handle_);
  }

  BlasHandle(const BlasHandle&) = delete;
  BlasHandle& operator=(const BlasHandle&) = delete;

  sublasHandle_t get() const {
    return handle_;
  }

 private:
  sublasHandle_t handle_ = nullptr;
};

}  // namespace at::native::flagos::biren
