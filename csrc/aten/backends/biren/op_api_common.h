// Copyright (c) 2026, BAAI. All rights reserved.

#pragma once

#include <flagos.h>
#include <sublas.h>
#include <sudnn/sudnn_eager.h>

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

inline void CheckDnn(sudnnStatus_t status, const char* op) {
  TORCH_CHECK(status == SUDNN_STATUS_SUCCESS, op, " failed: ", sudnnGetErrorString(status));
}

// Create the resources after construction so partial setup is exception-safe.
struct ActivationResources {
  sudnnHandle_t handle = nullptr;
  sudnnTensorDescriptor_t tensor = nullptr;
  sudnnActivationDescriptor_t activation = nullptr;

  ActivationResources() = default;
  ActivationResources(const ActivationResources&) = delete;
  ActivationResources& operator=(const ActivationResources&) = delete;

  ~ActivationResources() {
    if (activation) sudnnDestroyActivationDescriptor(activation);
    if (tensor) sudnnDestroyTensorDescriptor(tensor);
    if (handle) sudnnDestroy(handle);
  }

  void Init(suStream_t stream, sudnnTensorDataType_t dtype, int count,
            sudnnActivationMode_t mode) {
    CheckDnn(sudnnCreate(&handle), "sudnnCreate");
    CheckDnn(sudnnSetStream(handle, stream), "sudnnSetStream");
    CheckDnn(sudnnCreateTensorDescriptor(&tensor), "sudnnCreateTensorDescriptor");
    CheckDnn(sudnnSetTensor4dDescriptor(tensor, SUDNN_TENSOR_NCHW, dtype, 1, 1, 1, count),
             "sudnnSetTensor4dDescriptor");
    CheckDnn(sudnnCreateActivationDescriptor(&activation), "sudnnCreateActivationDescriptor");
    CheckDnn(sudnnSetActivationDescriptor(activation, mode, SUDNN_NANPROPAGATION_TRUE,
                                          mode == SUDNN_ACTIVATION_SWISH ? 1.0 : 0.0),
             "sudnnSetActivationDescriptor");
  }
};

}  // namespace at::native::flagos::biren
