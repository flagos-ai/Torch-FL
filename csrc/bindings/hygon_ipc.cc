// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#define PY_SSIZE_T_CLEAN

#include <ATen/EmptyTensor.h>
#include <ATen/core/TensorBase.h>
#include <c10/core/Storage.h>
#include <c10/core/TensorImpl.h>
#include <hip/hip_runtime_api.h>
#include <torch/csrc/Dtype.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/utils/object_ptr.h>
#include <torch/csrc/utils/python_numbers.h>

#include <fcntl.h>
#include <unistd.h>

#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

void check(hipError_t error, const char* operation) {
  TORCH_CHECK(error == hipSuccess, operation, ": ", hipGetErrorString(error));
}

// Destructors may run on a different thread or while the HIP runtime shuts down.
class DeviceScope {
 public:
  explicit DeviceScope(int device)
      : valid_(hipGetDevice(&previous_) == hipSuccess),
        changed_(valid_ && previous_ != device),
        status_(valid_ ? (changed_ ? hipSetDevice(device) : hipSuccess)
                       : hipErrorInvalidDevice) {}
  ~DeviceScope() {
    if (changed_ && status_ == hipSuccess) hipSetDevice(previous_);
  }
  hipError_t status() const { return status_; }

 private:
  int previous_ = 0;
  bool valid_;
  bool changed_;
  hipError_t status_;
};

constexpr char lease_name[] = "torch_fl.hygon_ipc_lease";
using Allocation = std::shared_ptr<c10::DataPtr>;

void delete_allocation(void* context) {
  delete static_cast<Allocation*>(context);
}

void delete_capsule(PyObject* capsule) {
  delete_allocation(PyCapsule_GetPointer(capsule, lease_name));
}

// Keep the original allocation alive even if the sender releases the tensor or
// replaces its storage pointer. Multiple exports can retain the same owner.
Allocation retain_allocation(c10::StorageImpl* storage) {
  const auto& data = storage->data_ptr();
  if (auto* allocation = data.cast_context<Allocation>(delete_allocation)) {
    return *allocation;
  }
  auto allocation = std::make_shared<c10::DataPtr>();
  auto context = std::make_unique<Allocation>(allocation);
  c10::DataPtr shared(data.get(), context.release(), delete_allocation, data.device());
  *allocation = storage->set_data_ptr(std::move(shared));
  return allocation;
}

struct Mapping {
  explicit Mapping(int device) : device(device) {}
  ~Mapping() {
    DeviceScope scope(device);
    if (base && scope.status() == hipSuccess) hipIpcCloseMemHandle(base);
  }
  int device;
  void* base = nullptr;
};

std::shared_ptr<Mapping> open_mapping(int device, const hipIpcMemHandle_t& handle) {
  static std::mutex mutex;
  static std::unordered_map<std::string, std::weak_ptr<Mapping>> mappings;
  std::string key(reinterpret_cast<const char*>(&device), sizeof(device));
  key.append(reinterpret_cast<const char*>(&handle), sizeof(handle));
  const std::lock_guard<std::mutex> lock(mutex);
  for (auto it = mappings.begin(); it != mappings.end();) {
    if (it->second.expired()) {
      it = mappings.erase(it);
    } else {
      ++it;
    }
  }
  if (auto existing = mappings[key].lock()) return existing;
  auto mapping = std::make_shared<Mapping>(device);
  check(hipIpcOpenMemHandle(&mapping->base, handle, hipIpcMemLazyEnablePeerAccess),
        "hipIpcOpenMemHandle");
  mappings[key] = mapping;
  return mapping;
}

struct ImportedStorage {
  ImportedStorage(std::shared_ptr<Mapping> mapping, int peer)
      : mapping(std::move(mapping)), peer(peer) {}
  ~ImportedStorage() {
    DeviceScope scope(mapping->device);
    // FlagOS work can use streams that PyTorch's CUDA stream registry cannot see.
    if (scope.status() == hipSuccess) hipDeviceSynchronize();
    mapping.reset();
    close(peer);
  }
  std::shared_ptr<Mapping> mapping;
  int peer;
};

void delete_import(void* context) {
  delete static_cast<ImportedStorage*>(context);
}

std::vector<int64_t> tuple_ints(PyObject* tuple) {
  std::vector<int64_t> values;
  values.reserve(PyTuple_GET_SIZE(tuple));
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(tuple); ++i) {
    values.push_back(THPUtils_unpackLong(PyTuple_GET_ITEM(tuple, i)));
  }
  return values;
}

}  // namespace

PyObject* export_hygon_ipc(PyObject*, PyObject* argument) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPVariable_Check(argument), "Expected a FlagOS tensor");
  auto tensor = THPVariable_Unpack(argument);
  TORCH_CHECK(tensor.is_privateuseone(), "Expected a FlagOS tensor");
  auto* storage = tensor.storage().unsafeGetStorageImpl();
  int device = tensor.device().index();
  auto bytes = storage->nbytes();
  const unsigned long long size = bytes;
  if (bytes == 0) {
    return Py_BuildValue("((iy#KKK)O)", device, "", Py_ssize_t{0}, 0ULL, 0ULL,
                         0ULL, Py_None);
  }
  TORCH_CHECK(storage->data_ptr().get_deleter() != delete_import,
              "Cannot send a FlagOS tensor imported from another process. Clone it first.");
  DeviceScope scope(device);
  check(scope.status(), "hipSetDevice");
  check(hipDeviceSynchronize(), "hipDeviceSynchronize");
  void* ptr = storage->mutable_data();
  hipDeviceptr_t base = nullptr;
  size_t segment_bytes = 0;
  check(hipMemGetAddressRange(&base, &segment_bytes, ptr), "hipMemGetAddressRange");
  auto offset = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(base);
  TORCH_CHECK(offset <= segment_bytes && bytes <= segment_bytes - offset,
              "FlagOS storage exceeds its HIP allocation");
  hipIpcMemHandle_t handle;
  check(hipIpcGetMemHandle(&handle, base), "hipIpcGetMemHandle");
  auto owner = std::make_unique<Allocation>(retain_allocation(storage));
  THPObjectPtr lease(PyCapsule_New(owner.get(), lease_name, delete_capsule));
  if (!lease) return nullptr;
  owner.release();
  return Py_BuildValue("((iy#KKK)N)", device, reinterpret_cast<const char*>(&handle),
                       static_cast<Py_ssize_t>(sizeof(handle)),
                       static_cast<unsigned long long>(offset), size,
                       static_cast<unsigned long long>(segment_bytes), lease.release());
  END_HANDLE_TH_ERRORS
}

PyObject* import_hygon_ipc(PyObject*, PyObject* arguments) {
  HANDLE_TH_ERRORS
  PyObject *payload, *shape, *strides, *dtype;
  unsigned long long tensor_offset;
  int lease_fd;
  if (!PyArg_ParseTuple(arguments, "O!O!O!OKi", &PyTuple_Type, &payload,
                        &PyTuple_Type, &shape, &PyTuple_Type, &strides,
                        &dtype, &tensor_offset, &lease_fd)) {
    return nullptr;
  }
  int device;
  const char* handle_bytes;
  Py_ssize_t handle_size;
  unsigned long long offset, bytes, segment_bytes;
  if (!PyArg_ParseTuple(payload, "iy#KKK", &device, &handle_bytes, &handle_size,
                        &offset, &bytes, &segment_bytes)) {
    return nullptr;
  }
  TORCH_CHECK(THPDtype_Check(dtype), "Expected a tensor dtype");
  TORCH_CHECK(device >= 0 && device <= std::numeric_limits<c10::DeviceIndex>::max(),
              "Invalid FlagOS device");
  TORCH_CHECK(tensor_offset <= std::numeric_limits<int64_t>::max(),
              "Invalid FlagOS tensor storage offset");
  const auto scalar = reinterpret_cast<THPDtype*>(dtype)->scalar_type;
  auto sizes = tuple_ints(shape);
  auto stride = tuple_ints(strides);
  TORCH_CHECK(sizes.size() == stride.size(), "Mismatched FlagOS shape and strides");
  for (size_t i = 0; i < sizes.size(); ++i) {
    TORCH_CHECK(sizes[i] >= 0 && stride[i] >= 0, "Invalid FlagOS shape or stride");
  }
  TORCH_CHECK(at::detail::computeStorageNbytes(
                  sizes, stride, c10::elementSize(scalar), tensor_offset) <= bytes,
              "FlagOS tensor exceeds its IPC storage");
  const auto target = c10::Device(c10::kPrivateUse1, static_cast<c10::DeviceIndex>(device));
  c10::DataPtr data(nullptr, target);
  if (bytes > 0) {
    hipIpcMemHandle_t handle;
    TORCH_CHECK(handle_size == sizeof(handle) && lease_fd >= 0 &&
                    offset <= segment_bytes && bytes <= segment_bytes - offset,
                "Invalid FlagOS HIP IPC allocation");
    std::memcpy(&handle, handle_bytes, sizeof(handle));
    DeviceScope scope(device);
    check(scope.status(), "hipSetDevice");
    auto mapping = open_mapping(device, handle);
    auto* ptr = static_cast<char*>(mapping->base) + offset;
    auto context = std::make_unique<ImportedStorage>(std::move(mapping), -1);
    context->peer = fcntl(lease_fd, F_DUPFD_CLOEXEC, 0);
    TORCH_CHECK(context->peer >= 0, "Could not retain the FlagOS HIP IPC lease");
    data = c10::DataPtr(ptr, context.release(), delete_import, target);
  } else {
    TORCH_CHECK(handle_size == 0 && lease_fd == -1, "Invalid empty FlagOS IPC storage");
  }
  auto storage = c10::Storage(c10::Storage::use_byte_size_t(), bytes, std::move(data),
                              nullptr, /*resizable=*/false);
  auto tensor = at::detail::make_tensor_base<c10::TensorImpl>(
      std::move(storage), c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
      c10::scalarTypeToTypeMeta(scalar));
  tensor.unsafeGetTensorImpl()->set_storage_offset(tensor_offset);
  tensor.unsafeGetTensorImpl()->set_sizes_and_strides(sizes, stride);
  return THPVariable_Wrap(tensor);
  END_HANDLE_TH_ERRORS
}
