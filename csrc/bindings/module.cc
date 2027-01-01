// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <ATen/Context.h>
#include <ATen/ops/from_blob.h>
#include <algorithm>
#include <cstring>
#include <vector>
#include <ATen/core/TensorBase.h>
#include <c10/core/Storage.h>
#include <c10/core/TensorImpl.h>
#include <c10/core/ScalarType.h>
#include <torch/csrc/autograd/variable.h>
#include <torch/csrc/autograd/function.h>
#include <torch/csrc/autograd/generated/variable_factories.h>

#include <memory>
#include <mutex>
#include <flagos.h>

#ifdef USE_MUSA
#include <musa_runtime.h>
#endif

#ifdef USE_GCU
#include <tops_runtime_api.h>
#endif

#ifdef USE_ILUVATAR
// corex ships the CUDA-shaped C runtime, and this build links the CPU torch
// wheel, so the device properties, the current stream and the stream-priority
// range below come from the runtime itself rather than from torch.cuda.
#include <cuda_runtime.h>
#include <flagos.h>
#endif

#ifdef USE_KUNLUNXIN
// The XPU runtime's per-attribute query, which is the whole of what this build
// can ask a P800 about itself: see _getKunlunxinDeviceProperties below.
#include <cstdio>

#include <xpu/runtime.h>
#endif

#include <torch/csrc/Exceptions.h>
#include <torch/csrc/utils.h>
#include <torch/csrc/utils/device_lazy_init.h>
#include <torch/csrc/utils/object_ptr.h>
#include <torch/csrc/utils/python_numbers.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/Generator.h>

#include <runtime/functions.h>
#include <runtime/generator.h>
#include <macros.h>
#include <runtime/allocator/caching_device_allocator.h>

#ifdef USE_BPU
#include "aten/backends/bpu/s600_runtime.h"
#include "aten/backends/bpu/s600_super.h"
#include "aten/backends/bpu/s600_full_device.h"
#include "aten/backends/bpu/s600_stream.h"
#endif

#ifdef FLAGOS_NATIVE_CUDA_GRAPHS
#include <native_host/cuda_graph.h>
#endif

#ifdef FLAGOS_NATIVE_ASCEND_GRAPHS
#include <aten/backends/ascend/acl_graph.h>
#endif

#include <aten/route.h>
#include <aten/cuda_tensor_view.h>

#include "dataparallel.h"

#ifdef FLAGOS_METAL_BINDINGS
int InitMetalBindings(PyObject* mod);
#endif

#ifdef FLAGOS_HYGON_IPC
PyObject* export_hygon_ipc(PyObject*, PyObject*);
PyObject* import_hygon_ipc(PyObject*, PyObject*);
#endif

namespace {

// Zero-copy view conversion: CUDA -> flagos
// This version keeps a reference to the original CUDA tensor to prevent memory from being freed
at::Tensor cuda_to_flagos_view_impl(const at::Tensor& self, int device_index) {
  TORCH_CHECK(self.is_cuda(), "Expected CUDA tensor, got ", self.device());

  if (device_index < 0) {
    device_index = self.device().index();
    if (device_index < 0) device_index = 0;
  }

  // Get storage info from the original tensor directly (no contiguous call)
  auto storage_impl = self.storage().unsafeGetStorageImpl();
  auto data_ptr = storage_impl->data_ptr().get();
  auto nbytes = storage_impl->nbytes();

  // Keep a copy of the original tensor to prevent its storage from being freed
  // When the flagos tensor is destroyed, this shared_ptr will be decremented,
  // and only when it reaches 0 will the CUDA memory be freed
  auto cuda_tensor_holder = std::make_shared<at::Tensor>(self);

  // Create flagos storage sharing the same data pointer
  // The deleter captures the shared_ptr to keep the CUDA tensor alive
  auto storage = c10::Storage(
      c10::Storage::use_byte_size_t(),
      nbytes,
      c10::DataPtr(
          data_ptr,
          new std::shared_ptr<at::Tensor>(cuda_tensor_holder),
          [](void* ctx) {
            // Release the reference to the CUDA tensor
            delete static_cast<std::shared_ptr<at::Tensor>*>(ctx);
          },
          c10::Device(c10::kPrivateUse1, device_index)
      ),
      nullptr,
      false
  );

  // Get the correct TypeMeta from the source tensor
  auto dtype = self.scalar_type();
  auto meta = c10::scalarTypeToTypeMeta(dtype);

  // Use at::detail::make_tensor_base to create a tensor directly with storage
  // This avoids the set_() call which has issues on flagos device
  auto flagos_tensor = at::detail::make_tensor_base<c10::TensorImpl>(
      std::move(storage),
      c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
      meta
  );

  // Set the correct offset, sizes and strides
  flagos_tensor.unsafeGetTensorImpl()->set_storage_offset(self.storage_offset());
  flagos_tensor.unsafeGetTensorImpl()->set_sizes_and_strides(
      self.sizes().vec(), self.strides().vec());

  // Handle autograd: share the autograd metadata from the CUDA tensor
  // Since the tensors share the same memory, gradients will flow correctly
  auto* src_autograd_meta = torch::autograd::impl::get_autograd_meta(self);
  if (src_autograd_meta && src_autograd_meta->grad_fn_) {
    // Share the same grad_fn - gradients computed on CUDA will be accumulated
    // on the CUDA tensor, which shares memory with the flagos tensor
    auto new_meta = std::make_unique<torch::autograd::AutogradMeta>(
        flagos_tensor.unsafeGetTensorImpl(),
        true  // requires_grad
    );
    new_meta->grad_fn_ = src_autograd_meta->grad_fn_;
    new_meta->output_nr_ = src_autograd_meta->output_nr_;

    flagos_tensor.unsafeGetTensorImpl()->set_autograd_meta(std::move(new_meta));
  } else if (self.requires_grad()) {
    // Leaf tensor with requires_grad=True
    auto new_meta = std::make_unique<torch::autograd::AutogradMeta>(
        flagos_tensor.unsafeGetTensorImpl(),
        true  // requires_grad
    );
    flagos_tensor.unsafeGetTensorImpl()->set_autograd_meta(std::move(new_meta));
  }

  return flagos_tensor;
}

} // anonymous namespace

static PyObject* _initExtension(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS

  at::globalContext().lazyInitDevice(c10::DeviceType::PrivateUse1);

  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* _getDefaultGenerator(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "_get_default_generator expects an int, but got ",
      THPUtils_typename(arg));
  auto idx = static_cast<int>(THPUtils_unpackLong(arg));

  return THPGenerator_initDefaultGenerator(
      at::globalContext().defaultGenerator(
          c10::Device(c10::DeviceType::PrivateUse1, idx)));

  END_HANDLE_TH_ERRORS
}

static PyObject* _reserveRngSeed(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  int device_index;
  PyObject* generator_obj = Py_None;
  int allow_cpu_generator = 0;
  if (!PyArg_ParseTuple(args, "i|Op", &device_index, &generator_obj, &allow_cpu_generator)) {
    return nullptr;
  }

  std::optional<at::Generator> generator;
  if (generator_obj != Py_None) {
    TORCH_CHECK(
        THPGenerator_Check(generator_obj),
        "_reserve_rng_seed expects a torch.Generator or None, but got ",
        THPUtils_typename(generator_obj));
    generator = THPGenerator_Unwrap(generator_obj);
  }
  if (allow_cpu_generator && generator && generator->device().is_cpu()) {
#ifdef FLAGOS_NATIVE_CUDA_GRAPHS
    c10::flagos::check_cuda_graph_rng();
#elif defined(FLAGOS_NATIVE_ASCEND_GRAPHS)
    c10::flagos::check_ascend_graph_rng();
#endif
    std::lock_guard<std::mutex> lock(generator->mutex());
    return PyLong_FromUnsignedLongLong(generator->get<at::CPUGeneratorImpl>()->random64());
  }
  auto seed = c10::flagos::ReserveSeed(generator, device_index);
  return PyLong_FromUnsignedLongLong(seed);
  END_HANDLE_TH_ERRORS
}

static PyObject* _getMusaDeviceProperties(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
#ifdef USE_MUSA
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "_get_musa_device_properties expects an int, but got ",
      THPUtils_typename(arg));
  auto idx = static_cast<int>(THPUtils_unpackLong(arg));
  TORCH_CHECK(
      idx >= 0 && idx < c10::flagos::DeviceCount(),
      "MUSA device index ", idx, " is out of range");

  musaDeviceProp prop{};
  auto err = musaGetDeviceProperties(&prop, idx);
  TORCH_CHECK(
      err == musaSuccess,
      "musaGetDeviceProperties failed for device ",
      idx,
      ": ",
      musaGetErrorString(err));

  // The trailing fields are what Inductor's Triton heuristics and its
  // benchmarking buffer read. Report the SDK's own values rather than letting
  // Python invent them: a fabricated zero L2 size produces an empty flush
  // buffer, which mudnn's Fill rejects with NOT_SUPPORTED.
  return Py_BuildValue(
      "{s:s,s:K,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:K}",
      "name",
      prop.name,
      "total_memory",
      static_cast<unsigned long long>(prop.totalGlobalMem),
      "multi_processor_count",
      prop.multiProcessorCount,
      "major",
      prop.major,
      "minor",
      prop.minor,
      "warp_size",
      prop.warpSize,
      "l2_cache_size",
      prop.l2CacheSize,
      "max_threads_per_multi_processor",
      prop.maxThreadsPerMultiProcessor,
      "regs_per_block",
      prop.regsPerBlock,
      "shared_memory_per_multiprocessor",
      static_cast<unsigned long long>(prop.sharedMemPerMultiprocessor));
#else
  TORCH_CHECK(false, "MUSA device properties are unavailable in this build");
#endif
  END_HANDLE_TH_ERRORS
}

static PyObject* _getOwnedRawStream(PyObject* arg, bool use_default) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPUtils_checkLong(arg), "native stream expects a device index");
  return PyLong_FromUnsignedLongLong(
      c10::flagos::OwnedStreamHandle(THPUtils_unpackLong(arg), use_default));
  END_HANDLE_TH_ERRORS
}

static PyObject* _getNativeCurrentRawStream(PyObject*, PyObject* arg) {
  return _getOwnedRawStream(arg, false);
}

#ifdef USE_GCU
static PyObject* _getEnflameDeviceIdentity(PyObject*, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPUtils_checkLong(arg), "Enflame device identity expects a device index");
  const auto index = static_cast<int>(THPUtils_unpackLong(arg));
  topsDevice_t device{};
  const auto status = topsDeviceGet(&device, index);
  TORCH_CHECK(status == topsSuccess, "topsDeviceGet failed for device ", index,
              ": ", topsGetErrorString(status));

  char name[256] = {};
  char bus_id[32] = {};
  if (topsDeviceGetName(name, sizeof(name), device) != topsSuccess)
    name[0] = '\0';
  if (topsDeviceGetPCIBusId(bus_id, sizeof(bus_id), index) != topsSuccess)
    bus_id[0] = '\0';
  return Py_BuildValue("(ss)", name, bus_id);
  END_HANDLE_TH_ERRORS
}
#endif

static PyObject* _getNativeDefaultRawStream(PyObject*, PyObject* arg) {
  return _getOwnedRawStream(arg, true);
}

static PyObject* _getCurrentRawStream(PyObject*, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPUtils_checkLong(arg), "current stream expects a device index");
  return PyLong_FromUnsignedLongLong(
      c10::flagos::CurrentStreamHandle(THPUtils_unpackLong(arg)));
  END_HANDLE_TH_ERRORS
}

// Retain the CoreX shim's raw stream entry point over its device registry.
static PyObject* _getIluvatarCurrentRawStream(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
#ifdef USE_ILUVATAR
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "_get_iluvatar_current_raw_stream expects an int, but got ",
      THPUtils_typename(arg));
  const auto idx = static_cast<int>(THPUtils_unpackLong(arg));
  auto stream = GetCurrentStreamForDevice(idx);
  return PyLong_FromUnsignedLongLong(reinterpret_cast<unsigned long long>(stream));
#else
  TORCH_CHECK(false, "Iluvatar streams are unavailable in this build");
#endif
  END_HANDLE_TH_ERRORS
}

// Iluvatar device properties, in the same dict shape as the MUSA getter so
// torch.flagos._DeviceProperties can read either. Corex ships a complete
// cuda_runtime.h, so this is cudaGetDeviceProperties rather than the stand-in
// the Ascend-shaped arms fall back to: inductor derives warp size and the
// launch-grid limits from it, and a falsely narrow device produces kernels that
// cannot be launched.
static PyObject* _getIluvatarDeviceProperties(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
#ifdef USE_ILUVATAR
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "_get_iluvatar_device_properties expects an int, but got ",
      THPUtils_typename(arg));
  const auto idx = static_cast<int>(THPUtils_unpackLong(arg));
  cudaDeviceProp prop;
  TORCH_CHECK(
      cudaGetDeviceProperties(&prop, idx) == cudaSuccess,
      "cudaGetDeviceProperties failed for device ",
      idx);
  return Py_BuildValue(
      "{s:s,s:i,s:K,s:i,s:i,s:i,s:K,s:i,s:i,s:K}",
      "name",
      prop.name,
      "multi_processor_count",
      prop.multiProcessorCount,
      "total_memory",
      static_cast<unsigned long long>(prop.totalGlobalMem),
      "major",
      prop.major,
      "minor",
      prop.minor,
      "warp_size",
      prop.warpSize,
      "l2_cache_size",
      static_cast<unsigned long long>(prop.l2CacheSize),
      "max_threads_per_multi_processor",
      prop.maxThreadsPerMultiProcessor,
      "regs_per_block",
      prop.regsPerBlock,
      "shared_memory_per_multiprocessor",
      static_cast<unsigned long long>(prop.sharedMemPerMultiprocessor));
#else
  TORCH_CHECK(false, "Iluvatar device properties are unavailable in this build");
#endif
  END_HANDLE_TH_ERRORS
}

#ifdef USE_KUNLUNXIN
// One device attribute, as the XPU runtime answers it. The SDK has no
// per-device property struct -- xpu_device_get_attr is the entire query surface
// -- and no free-memory or device-name entry point (names live in XPUML, which
// this wheel does not link), so the properties below are assembled from the
// individual attributes the runtime does report.
static uint64_t KunlunxinDeviceAttr(XPUDeviceAttr attr, int idx) {
  uint64_t value = 0;
  const int err = xpu_device_get_attr(&value, attr, idx);
  TORCH_CHECK(
      err == 0,
      "xpu_device_get_attr(",
      static_cast<int>(attr),
      ") failed for device ",
      idx,
      " with error ",
      err);
  return value;
}
#endif

// Kunlunxin device properties, in the same dict shape as the MUSA and iluvatar
// getters. What the XPU runtime reports is much narrower than a cudaDeviceProp,
// so this is a genuine subset rather than a stand-in: before it existed,
// torch.flagos._DeviceProperties fell through to the Ascend-shaped arm and
// described a P800 as an "Ascend NPU" with 0 bytes -- which is what Inductor
// saw when it sized its workspace.
static PyObject* _getKunlunxinDeviceProperties(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
#ifdef USE_KUNLUNXIN
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "_get_kunlunxin_device_properties expects an int, but got ",
      THPUtils_typename(arg));
  auto idx = static_cast<int>(THPUtils_unpackLong(arg));
  TORCH_CHECK(
      idx >= 0 && idx < c10::flagos::DeviceCount(),
      "Kunlunxin device index ",
      idx,
      " is out of range");

  const auto total_memory = KunlunxinDeviceAttr(XPUATTR_MEM_MAIN_CAPACITY, idx);
  const auto l3_capacity = KunlunxinDeviceAttr(XPUATTR_MEM_L3_CAPACITY, idx);
  const auto cluster_count = KunlunxinDeviceAttr(XPUATTR_NUM_CLUSTER, idx);
  // The board product number. It is the only identity libxpurt reports, so the
  // name is built from it rather than invented; it reaches Inductor's cache key
  // purely as a string.
  const auto model = KunlunxinDeviceAttr(XPUATTR_MODEL, idx);

  char name[64];
  std::snprintf(
      name,
      sizeof(name),
      "Kunlunxin XPU %llu",
      static_cast<unsigned long long>(model));

  // The trailing fields are what Inductor's Triton heuristics and its
  // benchmarking buffer read.
  return Py_BuildValue(
      "{s:s,s:K,s:i,s:i,s:i}",
      "name",
      name,
      "total_memory",
      static_cast<unsigned long long>(total_memory),
      "multi_processor_count",
      static_cast<int>(cluster_count),
      // A fabricated zero leaves that flush buffer empty. The XPU reports the
      // on-die L3 (96 MiB on a P800), the cache level these kernels' working
      // set lives in; the SDK has no separate L2 query.
      "l2_cache_size",
      static_cast<int>(l3_capacity),
      "model",
      static_cast<int>(model));
#else
  TORCH_CHECK(false, "Kunlunxin device properties are unavailable in this build");
#endif
  END_HANDLE_TH_ERRORS
}

// The cnrt queue FlagGems' kernels must launch on. Triton's mlu driver reads it
// as ``torch.mlu.current_stream(idx).mlu_stream``, and torch.mlu on this
// platform is torch_fl's shim, so the value comes from here rather than from a
// vendor plugin. Unlike MUSA, a cnrt queue is not a fixed handle: the runtime
// layer creates one per device on demand (runtime/accelerator/cambricon/
// stream.cc), which is why this asks for it instead of returning 0.
static PyObject* _getCambriconCurrentRawStream(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
#ifdef USE_CAMBRICON
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "_get_cambricon_current_raw_stream expects an int, but got ",
      THPUtils_typename(arg));
  auto idx = static_cast<int>(THPUtils_unpackLong(arg));
  auto stream = GetCurrentStreamForDevice(idx);
  return PyLong_FromUnsignedLongLong(
      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(stream)));
#else
  TORCH_CHECK(false, "Cambricon streams are unavailable in this build");
#endif
  END_HANDLE_TH_ERRORS
}

PyObject* _setDevice(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPUtils_checkLong(arg), "invalid argument to setDevice");
  auto device = THPUtils_unpackLong(arg);

  torch::utils::device_lazy_init(at::kPrivateUse1);
  c10::flagos::SetCurrentDevice(static_cast<c10::DeviceIndex>(device));

  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _exchangeDevice(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPUtils_checkLong(arg), "invalid argument to exchangeDevice");
  auto device_index = THPUtils_unpackDeviceIndex(arg);
  if (device_index < 0) {
    return THPUtils_packInt32(-1);
  }

  torch::utils::device_lazy_init(at::kPrivateUse1);
  auto current_device = c10::flagos::ExchangeDevice(device_index);

  return THPUtils_packDeviceIndex(current_device);
  END_HANDLE_TH_ERRORS
}

PyObject* _getDevice(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  torch::utils::device_lazy_init(at::kPrivateUse1);
  auto device = static_cast<int32_t>(c10::flagos::CurrentDevice());
  return THPUtils_packInt32(device);
  END_HANDLE_TH_ERRORS
}

#ifdef FLAGOS_NATIVE_NVIDIA_BINDINGS
PyObject* _getNativeCurrentDevice(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  // The CUDA compatibility shim answers metadata while FlagGems imports.
  return THPUtils_packInt32(static_cast<int32_t>(c10::flagos::CurrentDevice()));
  END_HANDLE_TH_ERRORS
}
#endif

PyObject* _getDeviceCount(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  return THPUtils_packUInt64(c10::flagos::DeviceCount());
  END_HANDLE_TH_ERRORS
}

PyObject* _synchronize(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  const auto status = ::DeviceSynchronize();
  TORCH_CHECK(
      status == Success, "flagos: device synchronization failed (",
      static_cast<int>(status), ")");
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _flagos_to_cuda_view(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPVariable_Check(arg), "Expected a tensor argument");
  auto tensor = THPVariable_Unpack(arg);
  auto result = at::native::flagos::FlagosToCudaView(tensor);
  return THPVariable_Wrap(result);
  END_HANDLE_TH_ERRORS
}

PyObject* _cuda_to_flagos_view(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* tensor_obj;
  int device_index = -1;
  if (!PyArg_ParseTuple(args, "O|i", &tensor_obj, &device_index)) {
    return nullptr;
  }
  TORCH_CHECK(THPVariable_Check(tensor_obj), "Expected a tensor argument");
  auto tensor = THPVariable_Unpack(tensor_obj);
  auto result = cuda_to_flagos_view_impl(tensor, device_index);
  return THPVariable_Wrap(result);
  END_HANDLE_TH_ERRORS
}

PyObject* _flagos_identity_view(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPVariable_Check(arg), "Expected a tensor argument");
  // Identity view: return the tensor unchanged. This allows FlagCX's MUSA
  // adaptor to receive privateuseone tensors directly, bypassing the need for
  // a zero-copy flagos->musa storage view. FlagCX extracts data_ptr() and the
  // musaStream_t from the tensor without validating device().type(), so a
  // privateuseone tensor works as-is. Verified with FlagCX main branch
  // (flagcx/adaptor/device/musa_adaptor.cc + plugin/torch/flagcx/src/).
  Py_INCREF(arg);
  return arg;
  END_HANDLE_TH_ERRORS
}

#ifdef USE_BPU
#include <ATen/ops/from_blob.h>
#include <flagos.h>

// Adopt memory the caller already owns as a flagos tensor, without copying.
//
// The BPU kernel only accepts addresses inside a hbUCPMallocCached allocation
// (a plain buffer is rejected with rc=-100001), and hbm_runtime hands its
// output back as exactly such a mapping. Without this entry point the eager
// path has to copy that output into a fresh device tensor before the next op
// can read it -- one full tensor-width memcpy per operator, which measured
// 5.6 ms for a 3.2 MB activation against 0.23 ms for the copy-free wrap.
//
// Borrowed storage is not owned by the tensor: the caller keeps the bytes alive
// for as long as the tensor is used. `borrowed` registers the block with the
// runtime allocator so cache maintenance and PointerGetAttributes see it, and
// so a Free of this pointer never releases memory it did not allocate.
PyObject* _flagos_from_blob(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  void* ptr = nullptr;
  PyObject* sizes_obj = nullptr;
  int dtype = 0;
  int borrowed = 1;
  if (!PyArg_ParseTuple(
          args, "KO!i|p", &ptr, &PyTuple_Type, &sizes_obj, &dtype, &borrowed)) {
    return nullptr;
  }
  TORCH_CHECK(ptr != nullptr, "from_blob: null pointer");

  std::vector<int64_t> sizes;
  const Py_ssize_t ndim = PyTuple_Size(sizes_obj);
  int64_t numel = 1;
  for (Py_ssize_t i = 0; i < ndim; ++i) {
    const int64_t dim = PyLong_AsLongLong(PyTuple_GetItem(sizes_obj, i));
    TORCH_CHECK(dim >= 0, "from_blob: negative size");
    sizes.push_back(dim);
    numel *= dim;
  }
  const auto scalar_type = static_cast<c10::ScalarType>(dtype);

  if (borrowed) {
    Borrow(ptr, static_cast<size_t>(numel) * c10::elementSize(scalar_type), 0);
  }

  auto options = at::TensorOptions()
                     .dtype(scalar_type)
                     .device(c10::Device(c10::DeviceType::PrivateUse1, 0));
  auto tensor = at::from_blob(ptr, at::IntArrayRef(sizes), options);
  return THPVariable_Wrap(tensor);
  END_HANDLE_TH_ERRORS
}

// Debug counters for FLAGOS_S600_ASYNC_DEBUG: per-reason StreamSync hook
// counts, plus a reset for tests/profiling sessions.
PyObject* _s600_async_debug_stats(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  PyObject* dict = PyDict_New();
  if (!dict) return nullptr;
  for (const auto& entry : flagos::bpu::s600::AsyncDebugStats()) {
    PyObject* value = PyLong_FromUnsignedLongLong(
        static_cast<unsigned long long>(entry.second));
    if (!value || PyDict_SetItemString(dict, entry.first.c_str(), value) < 0) {
      Py_XDECREF(value);
      Py_DECREF(dict);
      return nullptr;
    }
    Py_DECREF(value);
  }
  return dict;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_async_debug_reset(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  flagos::bpu::s600::ResetAsyncDebugStats();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_async_drain_stats(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  const auto stats = flagos::bpu::s600::AsyncDrainStats();
  PyObject* dict = PyDict_New();
  if (!dict) return nullptr;
  for (const auto& kv : stats) {
    PyObject* value = PyLong_FromUnsignedLongLong(kv.second);
    if (!value || PyDict_SetItemString(dict, kv.first.c_str(), value) < 0) {
      Py_XDECREF(value);
      Py_DECREF(dict);
      return nullptr;
    }
    Py_DECREF(value);
  }
  return dict;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_async_drain_reset(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  flagos::bpu::s600::ResetAsyncDrainStats();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_runtime_stats(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  flagos::bpu::s600::RuntimeAsyncStats stats;
  const bool have_cache = flagos::bpu::s600::RuntimeGetStats(&stats);
  PyObject* dict = PyDict_New();
  if (!dict) return nullptr;
  auto put = [&](const char* key, unsigned long long value) -> bool {
    PyObject* item = PyLong_FromUnsignedLongLong(value);
    if (!item || PyDict_SetItemString(dict, key, item) < 0) {
      Py_XDECREF(item);
      return false;
    }
    Py_DECREF(item);
    return true;
  };
  const bool ok =
      put("ext_submits", stats.ext_submits) &&
      put("copy_submits", stats.copy_submits) &&
      put("dependency_syncs", stats.dependency_syncs) &&
      put("fallbacks", stats.fallbacks) &&
      put("hits", stats.hits) && put("misses", stats.misses) &&
      put("task_evictions", stats.task_evictions) &&
      put("rebinds", stats.rebinds) && put("ntasks", stats.ntasks) &&
      put("nsessions", stats.nsessions) &&
      put("cache_stats_available", have_cache ? 1 : 0);
  if (!ok) {
    Py_DECREF(dict);
    return nullptr;
  }
  return dict;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_own_rmsnorm_available(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  if (flagos::bpu::s600::OwnRmsNormAvailable()) Py_RETURN_TRUE;
  Py_RETURN_FALSE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_rmsnorm_own_out(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* px = nullptr; PyObject* pw = nullptr; PyObject* po = nullptr;
  int rows = 1;
  if (!PyArg_ParseTuple(args, "OOOi", &px, &pw, &po, &rows)) return nullptr;
  TORCH_CHECK(THPVariable_Check(px) && THPVariable_Check(pw) &&
                  THPVariable_Check(po),
              "s600ops: rmsnorm_own_out expects tensors");
  at::Tensor x = THPVariable_Unpack(px);
  at::Tensor w = THPVariable_Unpack(pw);
  at::Tensor out = THPVariable_Unpack(po);
  if (!flagos::bpu::s600::RmsNormOwnOut(x, w, out, rows)) Py_RETURN_FALSE;
  Py_RETURN_TRUE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_own_rope_f16_table(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  if (flagos::bpu::s600::OwnRopeF16Table()) Py_RETURN_TRUE;
  Py_RETURN_FALSE;
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_own_add_available(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  if (flagos::bpu::s600::OwnAddAvailable()) Py_RETURN_TRUE;
  Py_RETURN_FALSE;
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_own_add_out(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject *px=nullptr,*pr=nullptr,*po=nullptr;
  if (!PyArg_ParseTuple(args, "OOO", &px,&pr,&po)) return nullptr;
  TORCH_CHECK(THPVariable_Check(px)&&THPVariable_Check(pr)&&THPVariable_Check(po), "own_add_out expects tensors");
  at::Tensor x=THPVariable_Unpack(px), r=THPVariable_Unpack(pr), o=THPVariable_Unpack(po);
  if (!flagos::bpu::s600::OwnAddOut(x,r,o)) Py_RETURN_FALSE;
  Py_RETURN_TRUE;
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_own_qknorm_available(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  if (flagos::bpu::s600::OwnQkNormAvailable()) Py_RETURN_TRUE;
  Py_RETURN_FALSE;
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_qknorm_own_out(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject *px=nullptr,*pw=nullptr,*po=nullptr; int rows=16;
  if (!PyArg_ParseTuple(args, "OOOi", &px,&pw,&po,&rows)) return nullptr;
  TORCH_CHECK(THPVariable_Check(px)&&THPVariable_Check(pw)&&THPVariable_Check(po), "qknorm_own_out expects tensors");
  at::Tensor x=THPVariable_Unpack(px), w=THPVariable_Unpack(pw), o=THPVariable_Unpack(po);
  if (!flagos::bpu::s600::QkNormRopeOut(x,w,o,rows)) Py_RETURN_FALSE;
  Py_RETURN_TRUE;
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_own_add_rmsnorm_available(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  if (flagos::bpu::s600::OwnAddRmsnormAvailable()) Py_RETURN_TRUE;
  Py_RETURN_FALSE;
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_own_add_rmsnorm_out(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject *px=nullptr,*pr=nullptr,*pw=nullptr,*ph=nullptr,*py=nullptr; int rows=1;
  if (!PyArg_ParseTuple(args, "OOOOOi", &px,&pr,&pw,&ph,&py,&rows)) return nullptr;
  TORCH_CHECK(THPVariable_Check(px)&&THPVariable_Check(pr)&&THPVariable_Check(pw)&&THPVariable_Check(ph)&&THPVariable_Check(py), "own_add_rmsnorm_out expects tensors");
  at::Tensor x=THPVariable_Unpack(px), r=THPVariable_Unpack(pr), w=THPVariable_Unpack(pw), h=THPVariable_Unpack(ph), y=THPVariable_Unpack(py);
  if (!flagos::bpu::s600::OwnAddRmsnormOut(x,r,w,h,y,rows)) Py_RETURN_FALSE;
  Py_RETURN_TRUE;
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_own_async_begin(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  int kind=0, rows=0;
  if (!PyArg_ParseTuple(args, "ii", &kind, &rows)) return nullptr;
  flagos::bpu::s600::OwnAsyncBegin(kind, rows);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_own_async_submit(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject *px=nullptr,*pw=nullptr,*po=nullptr; int nbytes=0;
  if (!PyArg_ParseTuple(args, "OOOi", &px,&pw,&po,&nbytes)) return nullptr;
  TORCH_CHECK(THPVariable_Check(px)&&THPVariable_Check(pw)&&THPVariable_Check(po), "own_async_submit expects tensors");
  at::Tensor x=THPVariable_Unpack(px), w=THPVariable_Unpack(pw), o=THPVariable_Unpack(po);
  flagos::bpu::s600::OwnAsyncSubmit(x,w,o,nbytes);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_qknorm_prefill_batch(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject *a=nullptr,*b=nullptr,*c=nullptr,*d=nullptr,*e=nullptr,*f=nullptr; int past=0,t=0,nh=0,nkv=0;
  if (!PyArg_ParseTuple(args, "OOOOOOiiii", &a,&b,&c,&d,&e,&f,&past,&t,&nh,&nkv)) return nullptr;
  TORCH_CHECK(THPVariable_Check(a)&&THPVariable_Check(b)&&THPVariable_Check(c)&&THPVariable_Check(d)&&THPVariable_Check(e)&&THPVariable_Check(f), "qknorm_prefill_batch expects tensors");
  at::Tensor qin=THPVariable_Unpack(a), qtab=THPVariable_Unpack(b), qout=THPVariable_Unpack(c), kin=THPVariable_Unpack(d), kpair=THPVariable_Unpack(e), kout=THPVariable_Unpack(f);
  flagos::bpu::s600::QkNormPrefillBatch(qin,qtab,qout,kin,kpair,kout,past,t,nh,nkv);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_own_async_sync(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  flagos::bpu::s600::OwnAsyncSync();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
static std::vector<at::Tensor> fd_parse_tensors(PyObject* obj) {
  std::vector<at::Tensor> out;
  PyObject* seq = PySequence_Fast(obj, "fd: expected tensor sequence");
  TORCH_CHECK(seq != nullptr, "fd: expected tensor sequence");
  const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  out.reserve(n);
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject* it = PySequence_Fast_GET_ITEM(seq, i);
    TORCH_CHECK(THPVariable_Check(it), "fd: non-tensor in list");
    out.push_back(THPVariable_Unpack(it));
  }
  Py_DECREF(seq);
  return out;
}
static std::vector<std::vector<at::Tensor>> fd_parse_nested(PyObject* obj) {
  std::vector<std::vector<at::Tensor>> out;
  PyObject* seq = PySequence_Fast(obj, "fd: expected nested tensor sequence");
  TORCH_CHECK(seq != nullptr, "fd: expected nested tensor sequence");
  const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  out.reserve(n);
  for (Py_ssize_t i = 0; i < n; ++i) {
    out.push_back(fd_parse_tensors(PySequence_Fast_GET_ITEM(seq, i)));
  }
  Py_DECREF(seq);
  return out;
}
static void fd_capsule_destructor(PyObject* cap) {
  auto* p = static_cast<flagos::bpu::s600::FdPlan*>(PyCapsule_GetPointer(cap, "s600_fd_plan"));
  if (p) flagos::bpu::s600::FdDestroy(p);
}
PyObject* _s600_fd_create(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject *pt=nullptr,*pq=nullptr,*pk=nullptr;
  int n_layers=0,n_heads=0,n_kv=0,head_dim=0,hidden=0,inter=0,vocab=0,max_seq=0,cores=4;
  double eps=1e-6, scale=0.08838834764831845;
  if (!PyArg_ParseTuple(args, "OOOiiiiiiiiidd", &pt,&pq,&pk,&n_layers,&n_heads,&n_kv,
                        &head_dim,&hidden,&inter,&vocab,&max_seq,&cores,
                        &eps,&scale)) return nullptr;
  auto flat = fd_parse_tensors(pt);
  auto qtab = fd_parse_nested(pq);
  auto ktab = fd_parse_nested(pk);
  auto* p = flagos::bpu::s600::FdCreate(flat, qtab, ktab, n_layers, n_heads, n_kv,
                                        head_dim, hidden, inter, vocab, max_seq,
                                        eps, scale, cores);
  return PyCapsule_New(p, "s600_fd_plan", fd_capsule_destructor);
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_fd_decode(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject *pc=nullptr,*ptok=nullptr;
  if (!PyArg_ParseTuple(args, "OO", &pc, &ptok)) return nullptr;
  auto* p = static_cast<flagos::bpu::s600::FdPlan*>(PyCapsule_GetPointer(pc, "s600_fd_plan"));
  TORCH_CHECK(p != nullptr, "fd: bad handle");
  TORCH_CHECK(THPVariable_Check(ptok), "fd: token tensor expected");
  int64_t tok = flagos::bpu::s600::FdDecode(p, THPVariable_Unpack(ptok));
  return PyLong_FromLongLong(tok);
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_fd_reset(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* pc=nullptr; if (!PyArg_ParseTuple(args, "O", &pc)) return nullptr;
  auto* p = static_cast<flagos::bpu::s600::FdPlan*>(PyCapsule_GetPointer(pc, "s600_fd_plan"));
  if (p) flagos::bpu::s600::FdReset(p);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_fd_prefill(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject *pc=nullptr,*pids=nullptr;
  if (!PyArg_ParseTuple(args, "OO", &pc, &pids)) return nullptr;
  auto* p = static_cast<flagos::bpu::s600::FdPlan*>(PyCapsule_GetPointer(pc, "s600_fd_plan"));
  TORCH_CHECK(p != nullptr, "fd prefill: bad handle");
  TORCH_CHECK(THPVariable_Check(pids), "fd prefill: ids tensor expected");
  int64_t tok = flagos::bpu::s600::FdPrefill(p, THPVariable_Unpack(pids));
  return PyLong_FromLongLong(tok);
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_fd_pf_stats(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* pc=nullptr; if (!PyArg_ParseTuple(args, "O", &pc)) return nullptr;
  auto* p = static_cast<flagos::bpu::s600::FdPlan*>(PyCapsule_GetPointer(pc, "s600_fd_plan"));
  unsigned long long st[8] = {0,0,0,0,0,0,0,0};
  if (p) flagos::bpu::s600::FdPrefillStats(p, st);
  return Py_BuildValue("(KKKKKKKK)", st[0],st[1],st[2],st[3],st[4],st[5],st[6],st[7]);
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_fd_stats(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* pc=nullptr; if (!PyArg_ParseTuple(args, "O", &pc)) return nullptr;
  auto* p = static_cast<flagos::bpu::s600::FdPlan*>(PyCapsule_GetPointer(pc, "s600_fd_plan"));
  unsigned long long st[5] = {0,0,0,0,0};
  if (p) flagos::bpu::s600::FdGetStats(p, st);
  return Py_BuildValue("(KKKKK)", st[0],st[1],st[2],st[3],st[4]);
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_fd_position(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* pc=nullptr; if (!PyArg_ParseTuple(args, "O", &pc)) return nullptr;
  auto* p = static_cast<flagos::bpu::s600::FdPlan*>(PyCapsule_GetPointer(pc, "s600_fd_plan"));
  return PyLong_FromLong(p ? flagos::bpu::s600::FdPosition(p) : 0);
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_attn_f16_out(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject *pq=nullptr,*pk=nullptr,*pv=nullptr,*po=nullptr; int L=0,nkv=0; long long stride=0; double scale=0.0;
  if (!PyArg_ParseTuple(args, "OOOOiiLd", &pq,&pk,&pv,&po,&L,&nkv,&stride,&scale)) return nullptr;
  TORCH_CHECK(THPVariable_Check(pq)&&THPVariable_Check(pk)&&THPVariable_Check(pv)&&THPVariable_Check(po), "attn_f16_out expects tensors");
  at::Tensor q=THPVariable_Unpack(pq), k=THPVariable_Unpack(pk), v=THPVariable_Unpack(pv), o=THPVariable_Unpack(po);
  flagos::bpu::s600::TaeAttnF16(q,k,v,o,L,nkv,stride,static_cast<float>(scale));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_tae_bmm_f32_multi_available(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  if (flagos::bpu::s600::TaeBmmF32MultiAvailable()) Py_RETURN_TRUE;
  Py_RETURN_FALSE;
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_tae_bmm_f32_multi(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject *pa=nullptr,*pb=nullptr,*pc=nullptr; int B=0,M=0,K=0,N=0;
  if (!PyArg_ParseTuple(args, "OOOiiii", &pa,&pb,&pc,&B,&M,&K,&N)) return nullptr;
  TORCH_CHECK(THPVariable_Check(pa)&&THPVariable_Check(pb)&&THPVariable_Check(pc), "bmm_f32_multi expects tensors");
  at::Tensor a=THPVariable_Unpack(pa), b=THPVariable_Unpack(pb), c=THPVariable_Unpack(pc);
  if (flagos::bpu::s600::TaeBmmF32Multi(a,b,c,B,M,K,N)) Py_RETURN_TRUE;
  Py_RETURN_FALSE;
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_own_qknorm_big_available(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  if (flagos::bpu::s600::OwnQkNormBigAvailable()) Py_RETURN_TRUE;
  Py_RETURN_FALSE;
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_qknorm_big_own_out(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject *px=nullptr,*pw=nullptr,*po=nullptr; int rows=256;
  if (!PyArg_ParseTuple(args, "OOOi", &px,&pw,&po,&rows)) return nullptr;
  TORCH_CHECK(THPVariable_Check(px)&&THPVariable_Check(pw)&&THPVariable_Check(po), "qknorm_big_own_out expects tensors");
  at::Tensor x=THPVariable_Unpack(px), w=THPVariable_Unpack(pw), o=THPVariable_Unpack(po);
  if (!flagos::bpu::s600::QkNormBigOut(x,w,o,rows)) Py_RETURN_FALSE;
  Py_RETURN_TRUE;
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_kv_write_chunk(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject *pkk=nullptr,*pkv=nullptr,*pk=nullptr,*pv=nullptr;
  int nrep=1, layer=0, pos=0, t=0;
  if (!PyArg_ParseTuple(args, "OOOOiiii", &pkk,&pkv,&pk,&pv,&nrep,&layer,&pos,&t)) return nullptr;
  TORCH_CHECK(THPVariable_Check(pkk)&&THPVariable_Check(pkv)&&THPVariable_Check(pk)&&THPVariable_Check(pv), "kv_write_chunk expects tensors");
  flagos::bpu::s600::KvWriteChunk(THPVariable_Unpack(pkk), THPVariable_Unpack(pkv), THPVariable_Unpack(pk), THPVariable_Unpack(pv), nrep, layer, pos, t);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_own_rope_available(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  if (flagos::bpu::s600::OwnRopeAvailable()) Py_RETURN_TRUE;
  Py_RETURN_FALSE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_rope_own_out(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* px = nullptr; PyObject* pc = nullptr; PyObject* po = nullptr;
  int rows = 16;
  if (!PyArg_ParseTuple(args, "OOOi", &px, &pc, &po, &rows)) return nullptr;
  TORCH_CHECK(THPVariable_Check(px) && THPVariable_Check(pc) &&
                  THPVariable_Check(po),
              "s600ops: rope_own_out expects tensors");
  at::Tensor x = THPVariable_Unpack(px);
  at::Tensor cs = THPVariable_Unpack(pc);
  at::Tensor out = THPVariable_Unpack(po);
  if (!flagos::bpu::s600::RopeOwnOut(x, cs, out, rows)) Py_RETURN_FALSE;
  Py_RETURN_TRUE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_runtime_reset(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  flagos::bpu::s600::RuntimeReset();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_runtime_reset_stats(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  flagos::bpu::s600::RuntimeResetStats();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_own_silu_mul_fast(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* a = nullptr;
  PyObject* b = nullptr;
  if (!PyArg_ParseTuple(args, "OO", &a, &b)) return nullptr;
  TORCH_CHECK(THPVariable_Check(a) && THPVariable_Check(b),
              "s600ops: silu_mul_fast expects two tensors");
  at::Tensor gate = THPVariable_Unpack(a);
  at::Tensor up = THPVariable_Unpack(b);
  at::Tensor out = flagos::bpu::s600::SiluMulOwn(gate, up, true);
  return THPVariable_Wrap(out);
  END_HANDLE_TH_ERRORS
}
PyObject* _s600_own_silu_mul(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* a = nullptr;
  PyObject* b = nullptr;
  if (!PyArg_ParseTuple(args, "OO", &a, &b)) return nullptr;
  TORCH_CHECK(THPVariable_Check(a) && THPVariable_Check(b),
              "s600ops: silu_mul expects two tensors");
  at::Tensor gate = THPVariable_Unpack(a);
  at::Tensor up = THPVariable_Unpack(b);
  return THPVariable_Wrap(flagos::bpu::s600::SiluMulOwn(gate, up));
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_tae_bmm_f16_available(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  if (flagos::bpu::s600::TaeBmmF16Available()) Py_RETURN_TRUE;
  Py_RETURN_FALSE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_tae_bmm_f16_qk(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* pq = nullptr; PyObject* pk = nullptr; PyObject* ps = nullptr;
  int L = 0; int nkv = 8; long long stride = 0; double scale = 0.0;
  if (!PyArg_ParseTuple(args, "OOOiiLd", &pq, &pk, &ps, &L, &nkv, &stride,
                        &scale)) return nullptr;
  TORCH_CHECK(THPVariable_Check(pq) && THPVariable_Check(pk) &&
                  THPVariable_Check(ps),
              "s600ops: bmm_f16_qk expects tensors");
  at::Tensor q = THPVariable_Unpack(pq);
  at::Tensor k = THPVariable_Unpack(pk);
  at::Tensor scores = THPVariable_Unpack(ps);
  flagos::bpu::s600::TaeBmmF16Qk(q, k, scores, L, nkv,
                                 static_cast<int64_t>(stride),
                                 static_cast<float>(scale));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_tae_bmm_f16_async_available(PyObject* self,
                                            PyObject* noargs) {
  HANDLE_TH_ERRORS
  if (flagos::bpu::s600::TaeBmmF16AsyncAvailable()) Py_RETURN_TRUE;
  Py_RETURN_FALSE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_tae_bmm_f16_qk_submit(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* pq = nullptr; PyObject* pk = nullptr;
  int L = 0; int nkv = 8; long long stride = 0; double scale = 0.0;
  if (!PyArg_ParseTuple(args, "OOiiLd", &pq, &pk, &L, &nkv, &stride, &scale))
    return nullptr;
  TORCH_CHECK(THPVariable_Check(pq) && THPVariable_Check(pk),
              "s600ops: bmm_f16_qk_submit expects tensors");
  at::Tensor q = THPVariable_Unpack(pq);
  at::Tensor k = THPVariable_Unpack(pk);
  flagos::bpu::s600::TaeBmmF16QkSubmit(q, k, L, nkv,
                                       static_cast<int64_t>(stride),
                                       static_cast<float>(scale));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_tae_bmm_f16_qk_finish(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* ps = nullptr; int L = 0;
  if (!PyArg_ParseTuple(args, "Oi", &ps, &L)) return nullptr;
  TORCH_CHECK(THPVariable_Check(ps), "s600ops: qk_finish expects tensor");
  at::Tensor scores = THPVariable_Unpack(ps);
  flagos::bpu::s600::TaeBmmF16QkFinish(scores, L);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_tae_bmm_f16_pv_submit(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* pp = nullptr; PyObject* pv = nullptr;
  int L = 0; int nkv = 8; long long stride = 0;
  if (!PyArg_ParseTuple(args, "OOiiL", &pp, &pv, &L, &nkv, &stride))
    return nullptr;
  TORCH_CHECK(THPVariable_Check(pp) && THPVariable_Check(pv),
              "s600ops: bmm_f16_pv_submit expects tensors");
  at::Tensor probs = THPVariable_Unpack(pp);
  at::Tensor v = THPVariable_Unpack(pv);
  flagos::bpu::s600::TaeBmmF16PvSubmit(probs, v, L, nkv,
                                       static_cast<int64_t>(stride));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_tae_bmm_f16_pv_finish(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* po = nullptr;
  if (!PyArg_ParseTuple(args, "O", &po)) return nullptr;
  TORCH_CHECK(THPVariable_Check(po), "s600ops: pv_finish expects tensor");
  at::Tensor out = THPVariable_Unpack(po);
  flagos::bpu::s600::TaeBmmF16PvFinish(out);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_tae_bmm_f16_pv_f32_available(PyObject* self,
                                             PyObject* noargs) {
  HANDLE_TH_ERRORS
  if (flagos::bpu::s600::TaeBmmF16PvF32Available()) Py_RETURN_TRUE;
  Py_RETURN_FALSE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_tae_bmm_f16_pv_f32(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* pp = nullptr; PyObject* pv = nullptr; PyObject* po = nullptr;
  int L = 0; int nkv = 8; long long stride = 0;
  if (!PyArg_ParseTuple(args, "OOOiiL", &pp, &pv, &po, &L, &nkv, &stride))
    return nullptr;
  TORCH_CHECK(THPVariable_Check(pp) && THPVariable_Check(pv) &&
                  THPVariable_Check(po),
              "s600ops: bmm_f16_pv_f32 expects tensors");
  at::Tensor probs = THPVariable_Unpack(pp);
  at::Tensor v = THPVariable_Unpack(pv);
  at::Tensor out = THPVariable_Unpack(po);
  flagos::bpu::s600::TaeBmmF16PvF32(probs, v, out, L, nkv,
                                     static_cast<int64_t>(stride));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_tae_bmm_f16_pv(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* pp = nullptr; PyObject* pv = nullptr; PyObject* po = nullptr;
  int L = 0; int nkv = 8; long long stride = 0;
  if (!PyArg_ParseTuple(args, "OOOiiL", &pp, &pv, &po, &L, &nkv, &stride))
    return nullptr;
  TORCH_CHECK(THPVariable_Check(pp) && THPVariable_Check(pv) &&
                  THPVariable_Check(po),
              "s600ops: bmm_f16_pv expects tensors");
  at::Tensor probs = THPVariable_Unpack(pp);
  at::Tensor v = THPVariable_Unpack(pv);
  at::Tensor out = THPVariable_Unpack(po);
  flagos::bpu::s600::TaeBmmF16Pv(probs, v, out, L, nkv,
                                 static_cast<int64_t>(stride));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_kv_write(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* pk = nullptr; PyObject* pv = nullptr; PyObject* pkk = nullptr;
  PyObject* pvv = nullptr; int n_rep = 1; int layer = 0; int pos = 0;
  if (!PyArg_ParseTuple(args, "OOOOiii", &pk, &pv, &pkk, &pvv, &n_rep,
                        &layer, &pos)) return nullptr;
  TORCH_CHECK(THPVariable_Check(pk) && THPVariable_Check(pv) &&
                  THPVariable_Check(pkk) && THPVariable_Check(pvv),
              "s600ops: kv_write expects tensors");
  at::Tensor kk = THPVariable_Unpack(pk);
  at::Tensor vv = THPVariable_Unpack(pv);
  at::Tensor k = THPVariable_Unpack(pkk);
  at::Tensor v = THPVariable_Unpack(pvv);
  TORCH_CHECK(kk.scalar_type() == at::kHalf && vv.scalar_type() == at::kHalf &&
                  k.scalar_type() == at::kHalf && v.scalar_type() == at::kHalf,
              "s600ops: kv_write expects f16 tensors");
  TORCH_CHECK(kk.dim() == 4 && vv.dim() == 4,
              "s600ops: kv_write KV must be [L,H,S,D]");
  const int64_t L = kk.size(0), H = kk.size(1), S = kk.size(2), D = kk.size(3);
  TORCH_CHECK(vv.sizes() == kk.sizes(), "s600ops: kv_write K/V shape mismatch");
  TORCH_CHECK(n_rep >= 1 && H % n_rep == 0, "s600ops: kv_write bad n_rep");
  const int64_t nkv = H / n_rep;
  TORCH_CHECK(k.is_contiguous() && v.is_contiguous() &&
                  k.numel() == nkv * D && v.numel() == nkv * D,
              "s600ops: kv_write k/v must be contiguous with nkv*D elements");
  TORCH_CHECK(layer >= 0 && layer < L && pos >= 0 && pos < S,
              "s600ops: kv_write layer/pos out of range");
  TORCH_CHECK(kk.is_contiguous() && vv.is_contiguous(),
              "s600ops: kv_write KV must be contiguous");
  flagos::bpu::s600::AsyncCtxSync();
  const uint16_t* ksrc = reinterpret_cast<const uint16_t*>(k.const_data_ptr());
  const uint16_t* vsrc = reinterpret_cast<const uint16_t*>(v.const_data_ptr());
  uint16_t* kdst = reinterpret_cast<uint16_t*>(kk.data_ptr());
  uint16_t* vdst = reinterpret_cast<uint16_t*>(vv.data_ptr());
  const size_t row_bytes = static_cast<size_t>(D) * sizeof(uint16_t);
  for (int64_t h = 0; h < nkv; ++h) {
    for (int64_t r = 0; r < n_rep; ++r) {
      const int64_t head = h * n_rep + r;
      const int64_t dst = ((static_cast<int64_t>(layer) * H + head) * S +
                           static_cast<int64_t>(pos)) * D;
      std::memcpy(kdst + dst, ksrc + h * D, row_bytes);
      std::memcpy(vdst + dst, vsrc + h * D, row_bytes);
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_tae_mm_batch(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* pin = nullptr;
  PyObject* pwin = nullptr;
  int ncores = 4;
  if (!PyArg_ParseTuple(args, "OO|i", &pin, &pwin, &ncores)) return nullptr;
  PyObject* in_seq = PySequence_Fast(pin, "inputs must be a sequence");
  if (!in_seq) return nullptr;
  PyObject* w_seq = PySequence_Fast(pwin, "weights must be a sequence");
  if (!w_seq) { Py_DECREF(in_seq); return nullptr; }
  const Py_ssize_t n = PySequence_Fast_GET_SIZE(in_seq);
  if (PySequence_Fast_GET_SIZE(w_seq) != n) {
    Py_DECREF(in_seq); Py_DECREF(w_seq);
    PyErr_SetString(PyExc_ValueError, "inputs and weights length mismatch");
    return nullptr;
  }
  std::vector<at::Tensor> inputs, weights;
  inputs.reserve(n); weights.reserve(n);
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject* ai = PySequence_Fast_GET_ITEM(in_seq, i);
    PyObject* wi = PySequence_Fast_GET_ITEM(w_seq, i);
    if (!THPVariable_Check(ai) || !THPVariable_Check(wi)) {
      Py_DECREF(in_seq); Py_DECREF(w_seq);
      PyErr_SetString(PyExc_TypeError, "inputs/weights must be tensors");
      return nullptr;
    }
    inputs.push_back(THPVariable_Unpack(ai));
    weights.push_back(THPVariable_Unpack(wi));
  }
  Py_DECREF(in_seq); Py_DECREF(w_seq);
  auto outs = flagos::bpu::s600::TaeMmBatch(inputs, weights, ncores);
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(outs.size()));
  if (!list) return nullptr;
  for (size_t i = 0; i < outs.size(); ++i) {
    PyObject* o = THPVariable_Wrap(outs[i]);
    if (!o) { Py_DECREF(list); return nullptr; }
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), o);
  }
  return list;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_tae_mm_batch_out(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* pin = nullptr; PyObject* pwin = nullptr; PyObject* pout = nullptr;
  int ncores = 4;
  if (!PyArg_ParseTuple(args, "OOO|i", &pin, &pwin, &pout, &ncores)) return nullptr;
  auto seq_to_tensors = [](PyObject* obj, const char* what,
                           std::vector<at::Tensor>& out) -> bool {
    PyObject* seq = PySequence_Fast(obj, what);
    if (!seq) return false;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    out.reserve(n);
    for (Py_ssize_t i = 0; i < n; ++i) {
      PyObject* it = PySequence_Fast_GET_ITEM(seq, i);
      if (!THPVariable_Check(it)) {
        Py_DECREF(seq);
        PyErr_SetString(PyExc_TypeError, what);
        return false;
      }
      out.push_back(THPVariable_Unpack(it));
    }
    Py_DECREF(seq);
    return true;
  };
  std::vector<at::Tensor> inputs, weights, outputs;
  if (!seq_to_tensors(pin, "inputs must be tensors", inputs) ||
      !seq_to_tensors(pwin, "weights must be tensors", weights) ||
      !seq_to_tensors(pout, "outputs must be tensors", outputs)) {
    return nullptr;
  }
  auto outs = flagos::bpu::s600::TaeMmBatchInto(inputs, weights, outputs, ncores);
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(outs.size()));
  if (!list) return nullptr;
  for (size_t i = 0; i < outs.size(); ++i) {
    PyObject* o = THPVariable_Wrap(outs[i]);
    if (!o) { Py_DECREF(list); return nullptr; }
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), o);
  }
  return list;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_tae_batch_profile(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  int reset = 0;
  if (!PyArg_ParseTuple(args, "|i", &reset)) return nullptr;
  auto p = flagos::bpu::s600::TaeMmBatchProfile(reset != 0);
  const char* keys[] = {"calls", "jobs", "prep_ns", "batch_ns", "total_ns",
                        "reported_us"};
  PyObject* d = PyDict_New();
  if (!d) return nullptr;
  for (size_t i = 0; i < p.size() && i < 6; ++i) {
    PyObject* v = PyLong_FromUnsignedLongLong(p[i]);
    if (!v || PyDict_SetItemString(d, keys[i], v) < 0) {
      Py_XDECREF(v); Py_DECREF(d); return nullptr;
    }
    Py_DECREF(v);
  }
  return d;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_tae_batch_stats(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  auto stats = flagos::bpu::s600::TaeMmBatchStats();
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(stats.size()));
  if (!list) return nullptr;
  const char* keys[] = {"hits", "misses", "evictions", "builds",
                        "binding_builds", "rebinds", "task_evictions",
                        "ntasks", "nsessions"};
  for (size_t i = 0; i < stats.size(); ++i) {
    PyObject* d = PyDict_New();
    if (!d) { Py_DECREF(list); return nullptr; }
    for (size_t k = 0; k < stats[i].size() && k < 9; ++k) {
      PyObject* v = PyLong_FromUnsignedLongLong(stats[i][k]);
      if (!v || PyDict_SetItemString(d, keys[k], v) < 0) {
        Py_XDECREF(v); Py_DECREF(d); Py_DECREF(list); return nullptr;
      }
      Py_DECREF(v);
    }
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), d);
  }
  return list;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_super_probe(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  const char* dir = nullptr;
  if (!PyArg_ParseTuple(args, "s", &dir)) return nullptr;
  std::string err;
  auto* k = flagos::bpu::s600::SuperLoad(dir, &err);
  if (k == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, err.c_str());
    return nullptr;
  }
  PyObject* d = PyDict_New();
  auto setull = [&](const char* name, unsigned long long v) {
    PyObject* p = PyLong_FromUnsignedLongLong(v);
    if (p) { PyDict_SetItemString(d, name, p); Py_DECREF(p); }
  };
  if (d) {
    PyDict_SetItemString(d, "name", PyUnicode_FromString(
        flagos::bpu::s600::SuperName(k)));
    setull("nbufs", flagos::bpu::s600::SuperNumBufs(k));
    setull("slots", flagos::bpu::s600::SuperSlotCount(k));
    setull("npatches", flagos::bpu::s600::SuperNumPatches(k));
    setull("nrelocs", flagos::bpu::s600::SuperNumRelocs(k));
    PyObject* bufs = PyList_New(flagos::bpu::s600::SuperNumBufs(k));
    for (int i = 0; i < flagos::bpu::s600::SuperNumBufs(k); ++i) {
      PyObject* b = PyDict_New();
      PyDict_SetItemString(b, "index",
          PyLong_FromLong(flagos::bpu::s600::SuperBufIndex(k, i)));
      PyDict_SetItemString(b, "size", PyLong_FromUnsignedLongLong(
          flagos::bpu::s600::SuperBufSize(k, i)));
      PyDict_SetItemString(b, "usage",
          PyLong_FromLong(flagos::bpu::s600::SuperBufUsage(k, i)));
      PyDict_SetItemString(b, "name", PyUnicode_FromString(
          flagos::bpu::s600::SuperBufName(k, i)));
      PyList_SET_ITEM(bufs, i, b);
    }
    PyDict_SetItemString(d, "bufs", bufs);
    Py_DECREF(bufs);
    PyDict_SetItemString(d, "describe", PyUnicode_FromString(
        flagos::bpu::s600::SuperDescribe(k).c_str()));
  }
  flagos::bpu::s600::SuperFree(k);
  return d;
  END_HANDLE_TH_ERRORS
}

PyObject* _s600_super_selftest(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  const char* dir = nullptr;
  int iters = 1;
  if (!PyArg_ParseTuple(args, "s|i", &dir, &iters)) return nullptr;
  double ms = 0.0;
  std::string info;
  const int rc =
      flagos::bpu::s600::SuperSelfTest(dir, iters, &ms, &info);
  PyObject* d = PyDict_New();
  if (d) {
    PyObject* v = PyLong_FromLong(rc);
    if (v) { PyDict_SetItemString(d, "rc", v); Py_DECREF(v); }
    v = PyFloat_FromDouble(ms);
    if (v) { PyDict_SetItemString(d, "ms", v); Py_DECREF(v); }
    v = PyUnicode_FromString(info.c_str());
    if (v) { PyDict_SetItemString(d, "info", v); Py_DECREF(v); }
  }
  return d;
  END_HANDLE_TH_ERRORS
}

#endif  // USE_BPU

#ifdef FLAGOS_NATIVE_CUDA_GRAPHS
namespace {
constexpr auto kCudaGraphCapsule = "torch_fl.NativeCudaGraph";

c10::flagos::NativeCudaGraph* getCudaGraph(PyObject* capsule) {
  return static_cast<c10::flagos::NativeCudaGraph*>(
      PyCapsule_GetPointer(capsule, kCudaGraphCapsule));
}

void destroyCudaGraph(PyObject* capsule) {
  delete getCudaGraph(capsule);
}
}  // namespace

PyObject* _is_current_cuda_stream_capturing(PyObject*, PyObject*) {
  HANDLE_TH_ERRORS
  return PyBool_FromLong(c10::flagos::is_current_cuda_stream_capturing());
  END_HANDLE_TH_ERRORS
}

PyObject* _begin_cuda_graph(PyObject*, PyObject* global) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(PyBool_Check(global), "Expected a boolean graph capture mode");
  auto graph = std::make_unique<c10::flagos::NativeCudaGraph>(global == Py_True);
  auto* capsule = PyCapsule_New(graph.get(), kCudaGraphCapsule, destroyCudaGraph);
  if (capsule) graph.release();
  return capsule;
  END_HANDLE_TH_ERRORS
}

PyObject* _end_cuda_graph(PyObject*, PyObject* capsule) {
  HANDLE_TH_ERRORS
  auto* graph = getCudaGraph(capsule);
  if (!graph) return nullptr;
  graph->end_capture();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _capture_cuda_graph(PyObject*, PyObject* operation) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(PyCallable_Check(operation), "CUDA Graph capture expects a callable");
  auto graph = std::make_unique<c10::flagos::NativeCudaGraph>();
  THPObjectPtr result(PyObject_CallNoArgs(operation));
  if (!result) {
    return nullptr;
  }
  graph->end_capture();
  PyObject* capsule = PyCapsule_New(graph.get(), kCudaGraphCapsule, destroyCudaGraph);
  if (capsule == nullptr) {
    return nullptr;
  }
  graph.release();
  return Py_BuildValue("NN", capsule, result.release());
  END_HANDLE_TH_ERRORS
}

PyObject* _replay_cuda_graph(PyObject*, PyObject* capsule) {
  HANDLE_TH_ERRORS
  auto* graph = getCudaGraph(capsule);
  if (!graph) {
    return nullptr;
  }
  graph->replay();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _reset_cuda_graph(PyObject*, PyObject* capsule) {
  HANDLE_TH_ERRORS
  auto* graph = getCudaGraph(capsule);
  if (!graph) {
    return nullptr;
  }
  graph->reset();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _check_cuda_graph_rng(PyObject*, PyObject*) {
  HANDLE_TH_ERRORS
  c10::flagos::check_cuda_graph_rng();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
#endif

#ifdef FLAGOS_NATIVE_ASCEND_GRAPHS
namespace {
constexpr auto kAscendGraphCapsule = "torch_fl.NativeAscendGraph";

c10::flagos::NativeAscendGraph* getAscendGraph(PyObject* capsule) {
  return static_cast<c10::flagos::NativeAscendGraph*>(
      PyCapsule_GetPointer(capsule, kAscendGraphCapsule));
}

void destroyAscendGraph(PyObject* capsule) {
  delete getAscendGraph(capsule);
}
}  // namespace

PyObject* _capture_acl_graph(PyObject*, PyObject* operation) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(PyCallable_Check(operation), "ACLGraph capture expects a callable");
  auto graph = std::make_unique<c10::flagos::NativeAscendGraph>();
  THPObjectPtr result(PyObject_CallNoArgs(operation));
  if (!result) {
    return nullptr;
  }
  graph->end_capture();
  PyObject* capsule = PyCapsule_New(graph.get(), kAscendGraphCapsule, destroyAscendGraph);
  if (capsule == nullptr) {
    return nullptr;
  }
  graph.release();
  return Py_BuildValue("NN", capsule, result.release());
  END_HANDLE_TH_ERRORS
}

PyObject* _replay_acl_graph(PyObject*, PyObject* capsule) {
  HANDLE_TH_ERRORS
  auto* graph = getAscendGraph(capsule);
  if (!graph) {
    return nullptr;
  }
  graph->replay();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _reset_acl_graph(PyObject*, PyObject* capsule) {
  HANDLE_TH_ERRORS
  auto* graph = getAscendGraph(capsule);
  if (!graph) {
    return nullptr;
  }
  graph->reset();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

#endif

// --- Caching Allocator APIs ---

PyObject* _empty_cache(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  if (c10::flagos::CachingDeviceAllocator::is_enabled()) {
    c10::flagos::GetCachingAllocator()->empty_cache();
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _prepare_stream_destroy(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "_prepare_stream_destroy expects an int, but got ",
      THPUtils_typename(arg));
  auto stream = static_cast<Stream_t>(PyLong_AsVoidPtr(arg));
  if (PyErr_Occurred()) return nullptr;
  if (stream && c10::flagos::CachingDeviceAllocator::is_enabled()) {
    c10::flagos::GetCachingAllocator()->prepare_stream_destroy(stream);
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _shutdown_allocator(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  if (c10::flagos::CachingDeviceAllocator::is_enabled()) {
    c10::flagos::GetCachingAllocator()->shutdown();
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* _memory_stats(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  int device = THPUtils_unpackInt(arg);
  PyObject* dict = PyDict_New();
  if (c10::flagos::CachingDeviceAllocator::is_enabled()) {
    auto stats = c10::flagos::GetCachingAllocator()->get_stats(device);
    PyDict_SetItemString(dict, "allocated_bytes",
        PyLong_FromSize_t(stats.bytes_allocated));
    PyDict_SetItemString(dict, "reserved_bytes",
        PyLong_FromSize_t(stats.bytes_reserved));
    PyDict_SetItemString(dict, "peak_allocated_bytes",
        PyLong_FromSize_t(stats.peak_allocated));
    PyDict_SetItemString(dict, "peak_reserved_bytes",
        PyLong_FromSize_t(stats.peak_reserved));
    PyDict_SetItemString(dict, "num_alloc_calls",
        PyLong_FromSize_t(stats.num_alloc_calls));
    PyDict_SetItemString(dict, "num_free_calls",
        PyLong_FromSize_t(stats.num_free_calls));
    PyDict_SetItemString(dict, "num_device_malloc",
        PyLong_FromSize_t(stats.num_device_malloc));
    PyDict_SetItemString(dict, "num_device_free",
        PyLong_FromSize_t(stats.num_device_free));
    PyDict_SetItemString(dict, "num_alloc_retries",
        PyLong_FromSize_t(stats.num_alloc_retries));
  }
  return dict;
  END_HANDLE_TH_ERRORS
}

PyObject* _memory_allocated(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  int device = THPUtils_unpackInt(arg);
  size_t result = 0;
  if (c10::flagos::CachingDeviceAllocator::is_enabled()) {
    auto stats = c10::flagos::GetCachingAllocator()->get_stats(device);
    result = stats.bytes_allocated;
  }
  return PyLong_FromSize_t(result);
  END_HANDLE_TH_ERRORS
}

PyObject* _mem_get_info(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  const int device = THPUtils_unpackInt(arg);
  auto [free, total] = c10::flagos::GetCachingAllocator()->get_memory_info(device);
  return Py_BuildValue("(KK)", static_cast<unsigned long long>(free),
                       static_cast<unsigned long long>(total));
  END_HANDLE_TH_ERRORS
}

PyObject* _memory_reserved(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  int device = THPUtils_unpackInt(arg);
  size_t result = 0;
  if (c10::flagos::CachingDeviceAllocator::is_enabled()) {
    auto stats = c10::flagos::GetCachingAllocator()->get_stats(device);
    result = stats.bytes_reserved;
  }
  return PyLong_FromSize_t(result);
  END_HANDLE_TH_ERRORS
}

PyObject* _reset_peak_memory_stats(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  int device = THPUtils_unpackInt(arg);
  if (c10::flagos::CachingDeviceAllocator::is_enabled()) {
    c10::flagos::GetCachingAllocator()->reset_peak_stats(device);
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

// torch_fl._select_backend_config() resolves the conf path at import time and
// hands it over here instead of writing os.environ["FLAGOS_BACKEND_CONFIG"].
// The environment write is what made "the user overrode the conf" and "the
// wheel chose its own conf" the same observable state for the rest of the
// process. Called before the first dispatch builds the routing table.
PyObject* _set_backend_config_path(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  if (!PyUnicode_Check(arg)) {
    PyErr_SetString(PyExc_TypeError, "_set_backend_config_path expects a str");
    return nullptr;
  }
  const char* path = PyUnicode_AsUTF8(arg);
  if (path == nullptr) return nullptr;
  at::native::flagos::SetBackendConfigPath(path);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

// Publishes the flagos implementations of torch._C's DataParallel comm
// primitives. See csrc/bindings/dataparallel.cc for what they are and why
// they cannot be left to the CUDA ones. Safe to call more than once.
PyObject* _init_data_parallel_comm(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  torch_fl::comm::InitDataParallelComm();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

// Marks this thread as scattering on behalf of a flagos-placed DataParallel and
// returns the value it replaced, so a wrapper can restore it in a `finally`.
PyObject* _set_scatter_scope(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  const bool previous = torch_fl::comm::SetScatterScope(THPUtils_unpackBool(arg));
  if (previous) {
    Py_RETURN_TRUE;
  }
  Py_RETURN_FALSE;
  END_HANDLE_TH_ERRORS
}

static PyMethodDef methods[] = {
    {"_init", _initExtension, METH_NOARGS, nullptr},
    {"_get_default_generator", _getDefaultGenerator, METH_O, nullptr},
    {"_reserve_rng_seed", _reserveRngSeed, METH_VARARGS, nullptr},
#ifdef FLAGOS_NATIVE_NVIDIA_BINDINGS
    {"_get_nvidia_current_device", _getNativeCurrentDevice, METH_NOARGS, nullptr},
    {"_get_nvidia_current_raw_stream", _getNativeCurrentRawStream, METH_O, nullptr},
    {"_get_nvidia_default_raw_stream", _getNativeDefaultRawStream, METH_O, nullptr},
#endif
#ifdef USE_MUSA
    {"_get_musa_device_properties", _getMusaDeviceProperties, METH_O, nullptr},
    {"_get_musa_current_raw_stream", _getCurrentRawStream, METH_O, nullptr},
#endif
#ifdef USE_GCU
    {"_get_enflame_device_identity", _getEnflameDeviceIdentity, METH_O, nullptr},
#endif
#ifdef USE_ILUVATAR
    {"_get_iluvatar_device_properties", _getIluvatarDeviceProperties, METH_O,
     nullptr},
    {"_get_iluvatar_current_raw_stream", _getIluvatarCurrentRawStream, METH_O,
     nullptr},
#endif
#ifdef USE_KUNLUNXIN
    {"_get_kunlunxin_device_properties", _getKunlunxinDeviceProperties, METH_O,
     nullptr},
#endif
#ifdef USE_CAMBRICON
    {"_get_cambricon_current_raw_stream", _getCambriconCurrentRawStream, METH_O,
     nullptr},
#endif
    {"_get_device", _getDevice, METH_NOARGS, nullptr},
    {"_set_device", _setDevice, METH_O, nullptr},
    {"_exchangeDevice", _exchangeDevice, METH_O, nullptr},
    {"_get_device_count", _getDeviceCount, METH_NOARGS, nullptr},
    {"_synchronize", _synchronize, METH_NOARGS, nullptr},
#ifdef FLAGOS_HYGON_IPC
    {"_export_hygon_ipc", export_hygon_ipc, METH_O, nullptr},
    {"_import_hygon_ipc", import_hygon_ipc, METH_VARARGS, nullptr},
#endif
    {"_flagos_to_cuda_view", _flagos_to_cuda_view, METH_O, nullptr},
    {"_cuda_to_flagos_view", _cuda_to_flagos_view, METH_VARARGS, nullptr},
    {"_flagos_identity_view", _flagos_identity_view, METH_O, nullptr},
#ifdef USE_BPU
    {"_flagos_from_blob", _flagos_from_blob, METH_VARARGS, nullptr},
    {"_s600_async_debug_stats", _s600_async_debug_stats, METH_NOARGS, nullptr},
    {"_s600_async_debug_reset", _s600_async_debug_reset, METH_NOARGS, nullptr},
    {"_s600_async_drain_stats", _s600_async_drain_stats, METH_NOARGS, nullptr},
    {"_s600_async_drain_reset", _s600_async_drain_reset, METH_NOARGS, nullptr},
    {"_s600_runtime_stats", _s600_runtime_stats, METH_NOARGS, nullptr},
    {"_s600_runtime_reset", _s600_runtime_reset, METH_NOARGS, nullptr},
    {"_s600_own_rope_available", _s600_own_rope_available, METH_NOARGS, nullptr},
    {"_s600_own_rope_f16_table", _s600_own_rope_f16_table, METH_NOARGS, nullptr},
    {"_s600_own_add_available", _s600_own_add_available, METH_NOARGS, nullptr},
    {"_s600_own_add_out", _s600_own_add_out, METH_VARARGS, nullptr},
    {"_s600_own_qknorm_available", _s600_own_qknorm_available, METH_NOARGS, nullptr},
    {"_s600_own_qknorm_big_available", _s600_own_qknorm_big_available, METH_NOARGS, nullptr},
    {"_s600_tae_bmm_f32_multi_available", _s600_tae_bmm_f32_multi_available, METH_NOARGS, nullptr},
    {"_s600_attn_f16_out", _s600_attn_f16_out, METH_VARARGS, nullptr},
    {"_s600_fd_create", _s600_fd_create, METH_VARARGS, nullptr},
    {"_s600_fd_decode", _s600_fd_decode, METH_VARARGS, nullptr},
    {"_s600_fd_reset", _s600_fd_reset, METH_VARARGS, nullptr},
    {"_s600_fd_position", _s600_fd_position, METH_VARARGS, nullptr},
    {"_s600_fd_stats", _s600_fd_stats, METH_VARARGS, nullptr},
    {"_s600_fd_pf_stats", _s600_fd_pf_stats, METH_VARARGS, nullptr},
    {"_s600_fd_prefill", _s600_fd_prefill, METH_VARARGS, nullptr},
    {"_s600_tae_bmm_f32_multi", _s600_tae_bmm_f32_multi, METH_VARARGS, nullptr},
    {"_s600_qknorm_big_own_out", _s600_qknorm_big_own_out, METH_VARARGS, nullptr},
    {"_s600_own_add_rmsnorm_available", _s600_own_add_rmsnorm_available, METH_NOARGS, nullptr},
    {"_s600_own_async_begin", _s600_own_async_begin, METH_VARARGS, nullptr},
    {"_s600_own_async_submit", _s600_own_async_submit, METH_VARARGS, nullptr},
    {"_s600_own_async_sync", _s600_own_async_sync, METH_NOARGS, nullptr},
    {"_s600_qknorm_prefill_batch", _s600_qknorm_prefill_batch, METH_VARARGS, nullptr},
    {"_s600_own_add_rmsnorm_out", _s600_own_add_rmsnorm_out, METH_VARARGS, nullptr},
    {"_s600_qknorm_own_out", _s600_qknorm_own_out, METH_VARARGS, nullptr},
    {"_s600_kv_write_chunk", _s600_kv_write_chunk, METH_VARARGS, nullptr},
    {"_s600_rope_own_out", _s600_rope_own_out, METH_VARARGS, nullptr},
    {"_s600_own_rmsnorm_available", _s600_own_rmsnorm_available, METH_NOARGS, nullptr},
    {"_s600_rmsnorm_own_out", _s600_rmsnorm_own_out, METH_VARARGS, nullptr},
    {"_s600_runtime_reset_stats", _s600_runtime_reset_stats, METH_NOARGS, nullptr},
    {"_s600_own_silu_mul", _s600_own_silu_mul, METH_VARARGS, nullptr},
    {"_s600_own_silu_mul_fast", _s600_own_silu_mul_fast, METH_VARARGS, nullptr},
    {"_s600_tae_mm_batch", _s600_tae_mm_batch, METH_VARARGS, nullptr},
    {"_s600_kv_write", _s600_kv_write, METH_VARARGS, nullptr},
    {"_s600_tae_bmm_f16_available", _s600_tae_bmm_f16_available, METH_NOARGS, nullptr},
    {"_s600_tae_bmm_f16_qk", _s600_tae_bmm_f16_qk, METH_VARARGS, nullptr},
    {"_s600_tae_bmm_f16_pv", _s600_tae_bmm_f16_pv, METH_VARARGS, nullptr},
    {"_s600_tae_bmm_f16_pv_f32_available", _s600_tae_bmm_f16_pv_f32_available, METH_NOARGS, nullptr},
    {"_s600_tae_bmm_f16_async_available", _s600_tae_bmm_f16_async_available, METH_NOARGS, nullptr},
    {"_s600_tae_bmm_f16_qk_submit", _s600_tae_bmm_f16_qk_submit, METH_VARARGS, nullptr},
    {"_s600_tae_bmm_f16_qk_finish", _s600_tae_bmm_f16_qk_finish, METH_VARARGS, nullptr},
    {"_s600_tae_bmm_f16_pv_submit", _s600_tae_bmm_f16_pv_submit, METH_VARARGS, nullptr},
    {"_s600_tae_bmm_f16_pv_finish", _s600_tae_bmm_f16_pv_finish, METH_VARARGS, nullptr},
    {"_s600_tae_bmm_f16_pv_f32", _s600_tae_bmm_f16_pv_f32, METH_VARARGS, nullptr},
    {"_s600_tae_mm_batch_out", _s600_tae_mm_batch_out, METH_VARARGS, nullptr},
    {"_s600_tae_batch_stats", _s600_tae_batch_stats, METH_NOARGS, nullptr},
    {"_s600_super_probe", _s600_super_probe, METH_VARARGS, nullptr},
    {"_s600_super_selftest", _s600_super_selftest, METH_VARARGS, nullptr},
    {"_s600_tae_batch_profile", _s600_tae_batch_profile, METH_VARARGS, nullptr},
#endif
#ifdef FLAGOS_NATIVE_CUDA_GRAPHS
    {"_is_current_cuda_stream_capturing", _is_current_cuda_stream_capturing, METH_NOARGS, nullptr},
    {"_begin_cuda_graph", _begin_cuda_graph, METH_O, nullptr},
    {"_end_cuda_graph", _end_cuda_graph, METH_O, nullptr},
    {"_capture_cuda_graph", _capture_cuda_graph, METH_O, nullptr},
    {"_replay_cuda_graph", _replay_cuda_graph, METH_O, nullptr},
    {"_reset_cuda_graph", _reset_cuda_graph, METH_O, nullptr},
    {"_check_cuda_graph_rng", _check_cuda_graph_rng, METH_NOARGS, nullptr},
#endif
#ifdef FLAGOS_NATIVE_ASCEND_GRAPHS
    {"_capture_acl_graph", _capture_acl_graph, METH_O, nullptr},
    {"_replay_acl_graph", _replay_acl_graph, METH_O, nullptr},
    {"_reset_acl_graph", _reset_acl_graph, METH_O, nullptr},
#endif
    {"_empty_cache", _empty_cache, METH_NOARGS, nullptr},
    {"_prepare_stream_destroy", _prepare_stream_destroy, METH_O, nullptr},
    {"_shutdown_allocator", _shutdown_allocator, METH_NOARGS, nullptr},
    {"_memory_stats", _memory_stats, METH_O, nullptr},
    {"_memory_allocated", _memory_allocated, METH_O, nullptr},
    {"_memory_reserved", _memory_reserved, METH_O, nullptr},
    {"_mem_get_info", _mem_get_info, METH_O, nullptr},
    {"_reset_peak_memory_stats", _reset_peak_memory_stats, METH_O, nullptr},
    {"_set_backend_config_path", _set_backend_config_path, METH_O, nullptr},
    {"_init_dataparallel_comm", _init_data_parallel_comm, METH_NOARGS, nullptr},
    {"_set_scatter_scope", _set_scatter_scope, METH_O, nullptr},
    {nullptr, nullptr, 0, nullptr}};

extern "C" FLAGOS_EXPORT PyObject* initFlagosModule(void) {
  static struct PyModuleDef flagos_C_module = {
      PyModuleDef_HEAD_INIT, "torch_fl._C", nullptr, -1, methods};
  PyObject* mod = PyModule_Create(&flagos_C_module);
  static PyMethodDef guardedStreamMethods[] = {
      {"_get_current_raw_stream", _getCurrentRawStream, METH_O, nullptr},
      {nullptr, nullptr, 0, nullptr}};
  if (mod && c10::flagos::HasGuardedStreams() &&
      PyModule_AddFunctions(mod, guardedStreamMethods) < 0) {
    Py_DECREF(mod);
    return nullptr;
  }
  static PyMethodDef nativeStreamMethods[] = {
      {"_get_native_current_raw_stream", _getNativeCurrentRawStream, METH_O, nullptr},
      {"_get_native_default_raw_stream", _getNativeDefaultRawStream, METH_O, nullptr},
      {nullptr, nullptr, 0, nullptr}};
  if (mod && c10::flagos::HasOwnedStreams() &&
      PyModule_AddFunctions(mod, nativeStreamMethods) < 0) {
    Py_DECREF(mod);
    return nullptr;
  }
#ifdef FLAGOS_METAL_BINDINGS
  if (mod && InitMetalBindings(mod) < 0) {
    Py_DECREF(mod);
    return nullptr;
  }
#endif
  return mod;
}
