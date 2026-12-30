# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set(LIBRARY_NAME torch_bindings)

add_library(${LIBRARY_NAME} SHARED
    dataparallel.cc
    module.cc
)

if(FLAGOS_PLATFORM_VENDOR STREQUAL "apple" AND FLAGOS_BUILD_VENDOR)
  target_sources(${LIBRARY_NAME} PRIVATE metal.cc)
  target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_METAL_BINDINGS=1)
endif()

if(_flagos_is_cuda)
  # Runtime target defines do not propagate to these Python bindings. Expose
  # native device and stream queries to the CPU-Torch CUDA shim.
  target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_NATIVE_NVIDIA_BINDINGS=1)
endif()

if(_flagos_is_dcu OR _flagos_is_metax OR (FLAGOS_NATIVE_HOSTS AND (_flagos_is_cuda OR _flagos_is_ppu OR _flagos_is_musa OR _flagos_corex_graphs)))
  target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_NATIVE_CUDA_GRAPHS=1)
endif()

if(_flagos_is_ascend)
  target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_NATIVE_ASCEND_GRAPHS=1)
endif()

if(FLAGOS_ACCELERATOR STREQUAL "bpu")
  # module.cc's _flagos_from_blob is the only caller of the runtime's Borrow,
  # which the BPU memory manager implements and no other platform defines. The
  # binding has to be gated on the same switch or every non-BPU build fails to
  # link with `symbol not found in flat namespace '_Borrow'`.
  target_compile_definitions(${LIBRARY_NAME} PRIVATE USE_BPU=1)
elseif(FLAGOS_ACCELERATOR STREQUAL "dcu")
  target_sources(${LIBRARY_NAME} PRIVATE hygon_ipc.cc)
  target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_HYGON_IPC=1)
  set_source_files_properties(hygon_ipc.cc PROPERTIES COMPILE_DEFINITIONS "__HIP_PLATFORM_AMD__=1")
  target_include_directories(${LIBRARY_NAME} PRIVATE "${ROCM_PATH}/include" "${ROCM_PATH}/hip/include")
  find_library(FLAGOS_HIP_IPC_LIBRARY NAMES galaxyhip amdhip64
      HINTS "${ROCM_PATH}/lib" "${ROCM_PATH}/hip/lib" "${ROCM_PATH}/lib64" REQUIRED)
  target_link_libraries(${LIBRARY_NAME} PRIVATE "${FLAGOS_HIP_IPC_LIBRARY}")
elseif(FLAGOS_ACCELERATOR STREQUAL "metax")
  # maca torch headers are gated on USE_MACA (see csrc/CMakeLists.txt).
  target_compile_definitions(${LIBRARY_NAME} PRIVATE USE_MACA=1)
elseif(_flagos_is_gcu)
  target_compile_definitions(${LIBRARY_NAME} PRIVATE USE_GCU=1)
  target_link_libraries(${LIBRARY_NAME} PRIVATE cuda_runtime_compat)
elseif(FLAGOS_ACCELERATOR STREQUAL "iluvatar")
  # The device-properties / current-stream / priority-range bindings in
  # module.cc read corex directly: this build links the CPU torch wheel, so
  # there is no torch.cuda to ask. The capability they report is load-bearing --
  # a stand-in value makes Triton compile for the wrong ISA, and a kernel
  # compiled for sm_80 does not merely fail on a sm_71 BI-V150, it wedges the
  # device.
  target_compile_definitions(${LIBRARY_NAME} PRIVATE USE_ILUVATAR=1)
  target_include_directories(${LIBRARY_NAME} PRIVATE "${COREX_PATH}/include")
  target_link_libraries(${LIBRARY_NAME} PRIVATE cuda_runtime_compat)
elseif(FLAGOS_ACCELERATOR STREQUAL "kunlunxin")
  # module.cc's device-properties binding queries xpu_device_get_attr from
  # <xpu/runtime.h>. The SDK root and the runtime's library directory are both
  # resolved for this accelerator by the top-level CMakeLists, and libxpurt is
  # where those attributes come from; the rest of the native XPU surface stays in
  # csrc/, so nothing else here needs the vendor headers.
  target_compile_definitions(${LIBRARY_NAME} PRIVATE USE_KUNLUNXIN=1)
  target_include_directories(${LIBRARY_NAME} PRIVATE "${XPU_ROOT}/include")
  target_link_directories(${LIBRARY_NAME} PRIVATE "${XPU_LIB_DIR}")
  target_link_libraries(${LIBRARY_NAME} PRIVATE xpurt)
elseif(_flagos_is_biren)
  target_compile_definitions(${LIBRARY_NAME} PRIVATE USE_BIREN=1)
elseif(FLAGOS_ACCELERATOR STREQUAL "cambricon")
  # module.cc's _get_cambricon_current_raw_stream is how Triton's mlu driver
  # learns which cnrt queue to launch on: it reads
  # torch.mlu.current_stream(idx).mlu_stream, and torch.mlu here is torch_fl's
  # shim over flagos. Without the define the binding is compiled out, the Python
  # side falls back to mlu_stream = 0, and Triton's kernels go to a null queue
  # while the CNNL kernels in csrc/aten/backends/cambricon use the queue
  # GetCurrentStreamForDevice hands back. Two queues with no ordering between
  # them is a race: inputs read half-written, which shows up as a wrong value
  # rather than a crash, and in training as a sporadic NaN.
  #
  # Nothing else is needed here: GetCurrentStreamForDevice is declared in
  # csrc/include/flagos.h and lives in torch_fl, which is linked below.
  target_compile_definitions(${LIBRARY_NAME} PRIVATE USE_CAMBRICON=1)
elseif(FLAGOS_ACCELERATOR STREQUAL "musa")
  target_compile_definitions(${LIBRARY_NAME} PRIVATE USE_MUSA=1)
  if(NOT MUSA_HOME)
    set(MUSA_HOME "$ENV{MUSA_HOME}")
  endif()
  if(NOT MUSA_HOME)
    set(MUSA_HOME "/usr/local/musa")
  endif()
  target_include_directories(${LIBRARY_NAME} PRIVATE "${MUSA_HOME}/include")
  target_link_directories(${LIBRARY_NAME} PRIVATE "${MUSA_HOME}/lib")
endif()

target_link_libraries(${LIBRARY_NAME} PRIVATE torch_python_library torch_fl)

if(FLAGOS_ACCELERATOR STREQUAL "musa")
  target_link_libraries(${LIBRARY_NAME} PRIVATE musart)
endif()

if(WIN32)
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    target_link_libraries(${LIBRARY_NAME} PRIVATE ${Python3_LIBRARIES})
elseif(APPLE)
    set_target_properties(${LIBRARY_NAME} PROPERTIES LINK_FLAGS "-undefined dynamic_lookup")
endif()

target_link_directories(${LIBRARY_NAME} PRIVATE ${PYTORCH_INSTALL_DIR}/lib)

# Same reasoning as csrc/CMakeLists.txt: keep the build machine's torch/lib out
# of the installed RUNPATH and resolve a bundled forked libtorch via $ORIGIN.
# libtorch_bindings.so is loaded as torch_fl._C, i.e. always after
# torch_fl/__init__.py has imported torch.
flagos_set_portable_rpath(${LIBRARY_NAME})

install(TARGETS ${LIBRARY_NAME}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
