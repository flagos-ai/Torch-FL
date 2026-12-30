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

set(LIBRARY_NAME torch_fl)

# The main library owns ATen, profiling, and the common runtime. Each
# accelerator runtime, the Python bindings, and the AOT hosts have their own
# build entry points.
file(GLOB_RECURSE SOURCE_FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/aten/*.cc"
    "${CMAKE_CURRENT_SOURCE_DIR}/aten/*.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/profiler/*.cc"
    "${CMAKE_CURRENT_SOURCE_DIR}/profiler/*.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/allocator/*.cc"
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/allocator/*.cu"
)
file(GLOB _runtime_sources
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/*.cc"
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/*.cu"
)
list(APPEND SOURCE_FILES ${_runtime_sources})
list(SORT SOURCE_FILES)
list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/cuda_bfloat16_silu\\.cu$")
if(_flagos_is_ppu AND FLAGOS_NATIVE_HOSTS AND FLAGOS_BUILD_VENDOR)
  # The PPU SDK driver requires its explicit compile form for a device object.
  set(_silu_source "${CMAKE_CURRENT_SOURCE_DIR}/aten/generated/cuda_bfloat16_silu.cu")
  set(_silu_object "${CMAKE_CURRENT_BINARY_DIR}/cuda_bfloat16_silu.o")
  add_custom_command(
    OUTPUT "${_silu_object}"
    COMMAND "${CMAKE_CUDA_COMPILER}" -std=c++17 -arch=sm_80 -O2 -Xcompiler=-fPIC
      -c "${_silu_source}" -o "${_silu_object}"
    DEPENDS "${_silu_source}"
    VERBATIM
  )
  set_source_files_properties("${_silu_object}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  list(APPEND SOURCE_FILES "${_silu_object}")
endif()

# The TsingMicro rocprofiler tool is built as its own shared library (below)
# and must never be linked into libtorch_fl.so: rocprofiler dlopens its tools
# during its own initialization, and the main library pulls in libhpgr.so.
list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/tsingmicro_profiler_tool\\.cc$")

# Apple Metal. The operator layer under aten/backends/apple/ is Objective-C++
# (.mm) because MPSGraph is an Objective-C API, and the globs above only pick up
# *.cc/*.cu. Objective-C++ is an Apple-only language, so this is gated on the
# platform rather than run for every build -- exactly as the runtime's own .mm
# glob is (csrc/runtime/accelerator/CMakeLists.txt).
#
# Keyed on the vendor, not on FLAGOS_ACCELERATOR: that variable holds whichever
# spelling the build was invoked with (`FLAGOS_ACCELERATOR=apple` is the vendor
# name, `mps` its alias), and setup.py passes the vendor whenever it was given
# one. Comparing against the id here silently dropped these .mm files from an
# apple build, leaving libtorch_fl with undefined MpsGraph symbols.
if(FLAGOS_PLATFORM_VENDOR STREQUAL "apple")
  file(GLOB_RECURSE MPS_ATEN_OBJCXX_SOURCES
      "${CMAKE_CURRENT_SOURCE_DIR}/aten/backends/apple/*.mm"
  )
  list(APPEND SOURCE_FILES ${MPS_ATEN_OBJCXX_SOURCES})
endif()

# Select exactly one vendor-specific DeviceTracer implementation. CUDA and PPU
# use the CUPTI-compatible tracer, MetaX uses that same tracer against MCPTI,
# DCU uses ROCtracer, Ascend uses CANN MSPTI, and MUSA uses MUPTI. Iluvatar uses
# the CUPTI-compatible tracer against corex's CUDA-shaped runtime
# (libcupti.so.10.2 + cupti_activity.h; the shim dlopens CUPTI, so there is no
# link-time dependency). TsingMicro uses rocprofiler-sdk through a standalone
# tool library (profiler/tsingmicro_profiler_tool.cc); the tracer half is
# compiled only when the SDK headers are found. Platforms without a supported
# activity API use the unavailable implementation -- that includes Kunlunxin,
# whose native XPU backend keeps its kernels off the CUDA dispatch key the CUPTI
# tracer reads, so the tracer would report an empty device timeline rather than
# the XPU one.
#
# Each source defines the same factory.
#
# Every accelerator in cmake/flagos_platforms.json must land in exactly one arm;
# tests/unit/test_device_tracer_selection.py pins the resulting mapping.
# Iluvatar's corex SDK ships a CUPTI-named facade over IXPTI whose cuptiGetVersion
# reports CUPTI API 13 -- the record layout cupti_shim.h assumes -- and it dlopens
# by the bare soname `libcupti.so`, which corex provides. Measured on a BI-V150
# (ub22): the shim binds and cuptiActivityRegisterCallbacks resolves, so the CUPTI
# arm is the correct one for iluvatar.
if(_flagos_is_cuda
   OR _flagos_is_metax
   OR _flagos_is_ppu
   OR _flagos_is_iluvatar)
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/roctracer_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/cann_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/musa_mupti_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/gcu_topspti_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/unavailable_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/tsingmicro_device_tracer\\.cc$")
elseif(_flagos_is_dcu)
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/cupti_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/cann_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/musa_mupti_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/gcu_topspti_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/unavailable_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/tsingmicro_device_tracer\\.cc$")
elseif(_flagos_is_ascend)
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/cupti_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/roctracer_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/musa_mupti_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/gcu_topspti_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/unavailable_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/tsingmicro_device_tracer\\.cc$")
elseif(_flagos_is_musa)
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/cupti_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/roctracer_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/cann_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/unavailable_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/gcu_topspti_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/tsingmicro_device_tracer\\.cc$")
elseif(_flagos_is_gcu)
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/cupti_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/roctracer_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/cann_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/musa_mupti_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/unavailable_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/tsingmicro_device_tracer\\.cc$")
elseif(_flagos_is_tsingmicro)
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/cupti_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/roctracer_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/cann_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/musa_mupti_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/gcu_topspti_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/unavailable_device_tracer\\.cc$")
else()
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/cupti_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/roctracer_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/cann_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/musa_mupti_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/gcu_topspti_device_tracer\\.cc$")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/profiler/tsingmicro_device_tracer\\.cc$")
endif()

# CANN's public MSPTI headers are optional. The tracer is still compiled with a
# small unavailable implementation when a CPU-only build has no toolkit, while
# the Python import path likewise treats libmspti.so as optional.
if(_flagos_is_ascend)
  find_path(MSPTI_INCLUDE_DIR
    NAMES mspti.h
    PATHS
      "$ENV{ASCEND_HOME}/tools/mspti/include"
      "$ENV{ASCEND_HOME_PATH}/tools/mspti/include"
      /usr/local/Ascend/ascend-toolkit/latest/tools/mspti/include
      /usr/local/Ascend/cann-9.0.0/tools/mspti/include)
  if(MSPTI_INCLUDE_DIR)
    include_directories(${MSPTI_INCLUDE_DIR})
    add_compile_definitions(FLAGOS_HAVE_MSPTI=1)
    message(STATUS "mspti.h found: ${MSPTI_INCLUDE_DIR}")
  else()
    message(STATUS "mspti.h NOT found; Ascend profiler will be unavailable")
  endif()
elseif(_flagos_is_musa)
  find_path(MUPTI_INCLUDE_DIR
    NAMES mupti_activity.h
    PATHS
      "$ENV{MUSA_HOME}/include"
      /usr/local/musa/include
      /usr/local/musa-5.1.0/include)
  if(MUPTI_INCLUDE_DIR)
    include_directories(${MUPTI_INCLUDE_DIR})
    add_compile_definitions(FLAGOS_HAVE_MUPTI=1)
    message(STATUS "mupti_activity.h found: ${MUPTI_INCLUDE_DIR}")
  else()
    message(STATUS "mupti_activity.h NOT found; MUSA profiler will be unavailable")
  endif()
elseif(_flagos_is_gcu)
  find_path(TOPSPTI_INCLUDE_DIR
    NAMES topspti_activity.h
    PATHS
      "$ENV{TOPS_HOME}/extras/TOPSPTI/include"
      "$ENV{TOPS_HOME}/include/gcu/topspti"
      /opt/tops/extras/TOPSPTI/include
      /opt/tops/include/gcu/topspti)
  if(TOPSPTI_INCLUDE_DIR)
    include_directories(${TOPSPTI_INCLUDE_DIR})
    add_compile_definitions(FLAGOS_HAVE_TOPSPTI=1)
    message(STATUS "topspti_activity.h found: ${TOPSPTI_INCLUDE_DIR}")
  else()
    message(STATUS "topspti_activity.h NOT found; GCU profiler will be unavailable")
  endif()
elseif(_flagos_is_tsingmicro)
  # rocprofiler-sdk headers (Kuiper's tsm8-profiler). The tracer reads only the
  # kernel dispatch record layout from them; every rocprofiler function is
  # called inside the separate tool library, so libtorch_fl.so does not link
  # the SDK. When the headers are absent the tracer compiles its unavailable
  # form and no tool library is built.
  find_path(TSMPROFILER_INCLUDE_DIR
    NAMES rocprofiler-sdk/buffer_tracing.h
    PATHS
      "${KUIPER_ROOT}/tsm8-profiler/include"
      /usr/local/kuiper/tsm8-profiler/include)
  if(TSMPROFILER_INCLUDE_DIR)
    include_directories(${TSMPROFILER_INCLUDE_DIR})
    add_compile_definitions(FLAGOS_HAVE_TSMPROFILER=1)
    message(STATUS "rocprofiler-sdk found: ${TSMPROFILER_INCLUDE_DIR}")
  else()
    message(STATUS "rocprofiler-sdk NOT found; TsingMicro profiler will be unavailable")
  endif()
endif()

# Vendor native kernels, gated by FLAGOS_BUILD_VENDOR and by FLAGOS_ACCELERATOR: only the
# current accelerator's backend directory is ever compiled in (cuda/
# bpu/ppu ship no backend directory, so the switch is a no-op there; tsingmicro
# ships only the host-draw RNG kernels and pins the switch ON). This replaces the
# old per-vendor METAX/ASCEND/GCU/MUSA_KERNEL
# switches, which could never be meaningfully combined anyway -- exactly one
# vendor is ever enabled per build.
#
# MetaX has no native kernel directory: it is a CUDA-boxing vendor, so the
# hand-written mxcc kernels were removed (git history retains them). Kunlunxin
# is native: aten/backends/kunlunxin/ wraps the XPU op library (xdnn_pytorch)
# directly instead of boxing onto CUDA. Iluvatar is native too:
# aten/backends/iluvatar/ wraps corex's CUDA-named C ABI (ixdnn/ixblas)
# directly, with FlagGems still owning the ops it covers.
#
# Which trees are the platform's own comes from the table and the platform's
# names (cmake/FlagosPlatforms.cmake), not from FLAGOS_ACCELERATOR alone: a lane
# names its platform either way, and a row may keep kernels another row names.
#
# The off arm excludes them all at once, and the alternation is built here:
# inside a quoted regex a `;`-joined list is three literal semicolons after the
# first name, which matches nothing, so it dropped no tree at all.
#
# Cambricon is native too, but its CNNL kernel tree holds only the generated
# FlagGems register -- there is no vendor operator tree to keep or drop yet -- so
# it needs no arm here and builds with FlagGems only until aten/backends/
# cambricon/ gains the CNNL kernels.
if(NOT FLAGOS_BUILD_VENDOR)
  string(REPLACE ";" "|" _flagos_vendor_dirs "${FLAGOS_ATEN_VENDOR_DIRS}")
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/aten/backends/(${_flagos_vendor_dirs})/.*")
  message(STATUS "FLAGOS_BUILD_VENDOR=OFF: no vendor native kernels")
else()
  # The platform's own trees are kept (the table says which: the platform's
  # kernels are not in a directory its id or vendor names when it borrows
  # another's); every other vendor's goes.
  foreach(_vendor_dir ${FLAGOS_ATEN_VENDOR_DIRS})
    if(NOT _vendor_dir IN_LIST FLAGOS_PLATFORM_ATEN_DIRS)
      list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/aten/backends/${_vendor_dir}/.*")
    endif()
  endforeach()
  message(STATUS "FLAGOS_BUILD_VENDOR=ON for accelerator: ${FLAGOS_ACCELERATOR} (vendor ${FLAGOS_PLATFORM_VENDOR})")
endif()

# The FlagGems and TileOPs wrappers call their Python kernels through this
# bridge. MetaX and GCU also use it from their runtime.
set(_needs_python_op_caller OFF)
if(FLAGOS_BUILD_FLAGGEMS_CPP OR FLAGOS_BUILD_FLAGGEMS OR FLAGOS_BUILD_TILEOPS)
  set(_needs_python_op_caller ON)
endif()
if(_flagos_is_metax AND NOT FLAGOS_BUILD_VENDOR)
  set(_needs_python_op_caller ON)
endif()
if(_flagos_is_gcu)
  set(_needs_python_op_caller ON)
endif()
if(NOT _needs_python_op_caller)
  list(FILTER SOURCE_FILES EXCLUDE REGEX ".*/aten/backends/flagos/.*")
endif()

set(_torch_fl_sources ${SOURCE_FILES})

add_library(${LIBRARY_NAME} SHARED ${_torch_fl_sources})

if(_flagos_is_musa AND FLAGOS_BUILD_VENDOR)
  find_program(FLAGOS_MUSA_COMPILER NAMES mcc
    HINTS "$ENV{MUSA_HOME}/bin" "/usr/local/musa/bin" REQUIRED)
  # The device compiler can select a different GCC installation from CMake's
  # host compiler. Use the host compiler's C++ headers for the generated object.
  set(_musa_host_include_flags)
  foreach(_host_include IN LISTS CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES)
    if(_host_include MATCHES "/c[+][+](/|$)")
      list(APPEND _musa_host_include_flags -isystem "${_host_include}")
    endif()
  endforeach()
  set(_musa_foreach_dir "${CMAKE_CURRENT_SOURCE_DIR}/aten/backends/mthreads/generated")
  set(_musa_foreach_object "${CMAKE_CURRENT_BINARY_DIR}/musa_foreach_device.o")
  add_custom_command(
    OUTPUT "${_musa_foreach_object}"
    COMMAND "${FLAGOS_MUSA_COMPILER}" -x musa -std=c++17 -O3 -fPIC
      --offload-arch=mp_22 --offload-arch=mp_31 -ffp-contract=off
      ${_musa_host_include_flags}
      -c "${_musa_foreach_dir}/musa_foreach.mu" -o "${_musa_foreach_object}"
    DEPENDS "${_musa_foreach_dir}/musa_foreach.mu" "${_musa_foreach_dir}/musa_foreach.h"
    VERBATIM)
  set_source_files_properties("${_musa_foreach_object}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
  target_sources(${LIBRARY_NAME} PRIVATE "${_musa_foreach_object}")
endif()
if(_flagos_is_metax AND FLAGOS_NATIVE_HOSTS AND FLAGOS_BUILD_VENDOR)
  find_program(FLAGOS_MACA_COMPILER NAMES mxcc
    HINTS "${MACA_PATH}/mxgpu_llvm/bin" "${MACA_PATH}/bin" REQUIRED)
  find_library(FLAGOS_MACA_RUNTIME NAMES mcruntime
    HINTS "${MACA_PATH}/lib" "${MACA_PATH}/lib64" REQUIRED)
  set(_metax_generated "${CMAKE_CURRENT_SOURCE_DIR}/aten/backends/metax/generated")
  foreach(_kind IN ITEMS foreach cat)
    set(_metax_device_object "${CMAKE_CURRENT_BINARY_DIR}/metax_${_kind}_device.o")
    add_custom_command(
      OUTPUT "${_metax_device_object}"
      COMMAND "${FLAGOS_MACA_COMPILER}" -x maca -offload-arch=xcore1000
        "--maca-path=${MACA_PATH}" -std=c++17 -O3 -fPIC -ffp-contract=off
        -c "${_metax_generated}/${_kind}.mc" -o "${_metax_device_object}"
      DEPENDS "${_metax_generated}/${_kind}.mc" "${_metax_generated}/${_kind}.h"
      VERBATIM)
    set_source_files_properties("${_metax_device_object}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    target_sources(${LIBRARY_NAME} PRIVATE "${_metax_device_object}")
  endforeach()
  target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_METAX_NATIVE_CAT=1)
  target_link_libraries(${LIBRARY_NAME} PRIVATE "${FLAGOS_MACA_RUNTIME}")
endif()
if(_flagos_is_iluvatar AND FLAGOS_NATIVE_HOSTS AND FLAGOS_BUILD_VENDOR)
  find_program(FLAGOS_COREX_COMPILER NAMES clang++
    PATHS "${COREX_PATH}/bin" NO_DEFAULT_PATH REQUIRED)
  set(_iluvatar_generated "${CMAKE_CURRENT_SOURCE_DIR}/aten/backends/iluvatar/generated")
  set(_iluvatar_device_object "${CMAKE_CURRENT_BINARY_DIR}/iluvatar_foreach_device.o")
  add_custom_command(
    OUTPUT "${_iluvatar_device_object}"
    COMMAND "${FLAGOS_COREX_COMPILER}" -x ivcore "--cuda-path=${COREX_PATH}"
      --cuda-gpu-arch=ivcore11 -std=c++17 -O3 -fPIC -ffp-contract=off
      -c "${_iluvatar_generated}/foreach.ivcore" -o "${_iluvatar_device_object}"
    DEPENDS "${_iluvatar_generated}/foreach.ivcore" "${_iluvatar_generated}/foreach.h"
    VERBATIM)
  set_source_files_properties("${_iluvatar_device_object}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
  target_sources(${LIBRARY_NAME} PRIVATE "${_iluvatar_device_object}")
  target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_NATIVE_ILUVATAR_KERNELS=1)
endif()
set_target_properties(${LIBRARY_NAME} PROPERTIES POSITION_INDEPENDENT_CODE ON)

# CUPTI headers for the profiler child (Stage B). Runtime symbols are dlopen'd,
# so we only need the include path, not the link library.
#
# CRITICAL: the header MUST match the CUDA runtime actually running in the
# process (cu12.8 via the external libtorch_cuda.so + pip nvidia-*-cu12 wheels),
# NOT the system CUDA-13.0 toolkit. The activity-record struct layouts and the
# CUpti_ActivityKind enum values DIFFER between major versions (e.g.
# CONCURRENT_KERNEL is 10 in cu12 but 9 elsewhere); using the wrong header
# decodes kernel timestamps/names as garbage. So probe the pip cu12 CUPTI
# include dir first, then fall back to system paths.
execute_process(
  COMMAND "${PYTHON_EXECUTABLE}" -c
    "import importlib.util,os,sys; s=importlib.util.find_spec('nvidia'); \
d=[os.path.join(b,'cuda_cupti','include') for b in (s.submodule_search_locations or []) \
if os.path.exists(os.path.join(b,'cuda_cupti','include','cupti_activity.h'))]; \
sys.stdout.write(d[0] if d else '')"
  OUTPUT_VARIABLE CUPTI_CU12_INCLUDE_DIR
  ERROR_QUIET)
find_path(CUPTI_INCLUDE_DIR cupti_activity.h
  PATHS ${CUPTI_CU12_INCLUDE_DIR}
        /usr/local/cuda-13.0/targets/x86_64-linux/include
        /usr/local/cuda/extras/CUPTI/include
  NO_DEFAULT_PATH)
find_path(CUPTI_INCLUDE_DIR cupti_activity.h
  PATHS /usr/local/cuda-13.0/targets/x86_64-linux/include
        /usr/local/cuda/extras/CUPTI/include)
if(CUPTI_INCLUDE_DIR)
  # A profiler toolkit can contain a different cublas_v2.h than CoreX.
  # Keep both profiler search paths local to the only translation unit using them.
  set_property(SOURCE profiler/cupti_device_tracer.cc APPEND PROPERTY
    INCLUDE_DIRECTORIES "${CUPTI_INCLUDE_DIR}")
endif()

# cuda_occupancy.h -- CUDA's occupancy calculator, used by the device tracer to
# compute the kernel "est. achieved occupancy %" that torch-cuda's trace carries.
#
# Unlike the CUPTI headers above this is genuinely version-INsensitive: it is a
# pure-header calculator with no linking, no CUDA context, and no dependence on
# activity-record layouts -- it takes device attributes and a launch config as
# plain integers. So any toolkit's copy will do, and no cu12-vs-cu13 hazard
# applies. Note it ships in the CUDA *runtime* include dir, NOT alongside the
# CUPTI headers, hence a separate search.
#
# Optional by design: without it we simply omit the three occupancy fields
# rather than fail the build, so a machine with no CUDA toolkit headers still
# gets everything else in the trace.
set(CUDA_OCCUPANCY_SEARCH_PATHS
  "$ENV{CUDA_HOME}/include"
  "$ENV{CUDA_HOME}/targets/x86_64-linux/include"
  /usr/local/cuda/include
  /usr/local/cuda/targets/x86_64-linux/include
  /usr/local/cuda-13.0/targets/x86_64-linux/include)
if(_flagos_is_metax)
  list(APPEND CUDA_OCCUPANCY_SEARCH_PATHS
    "${MACA_PATH}/tools/cu-bridge/include")
endif()
find_path(CUDA_OCCUPANCY_INCLUDE_DIR cuda_occupancy.h
  PATHS ${CUDA_OCCUPANCY_SEARCH_PATHS})
if(CUDA_OCCUPANCY_INCLUDE_DIR)
  set_property(SOURCE profiler/cupti_device_tracer.cc APPEND PROPERTY
    INCLUDE_DIRECTORIES "${CUDA_OCCUPANCY_INCLUDE_DIR}")
  set_property(SOURCE profiler/cupti_device_tracer.cc APPEND PROPERTY
    COMPILE_DEFINITIONS FLAGOS_HAVE_CUDA_OCCUPANCY=1)
  message(STATUS "cuda_occupancy.h found: ${CUDA_OCCUPANCY_INCLUDE_DIR}")
else()
  message(STATUS "cuda_occupancy.h NOT found; kernel occupancy fields will be omitted")
endif()

# Fast replay of captured Triton kernels (csrc/aten/backends/flagos/fast_plan.cc).
# It launches a cubin through the CUDA driver API on the current CUDA stream, so it is
# compiled only for the CUDA accelerator; every other platform builds the stub that
# declines to register a plan and keeps the Python route.
if(_flagos_is_cuda)
  target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_HAVE_FAST_PLAN=1)
  message(STATUS "fast plan replay: enabled (CUDA)")
else()
  message(STATUS "fast plan replay: stubbed (not a CUDA build)")
endif()

# Use the generated device copy bridge for strided views on these runtimes.
if(FLAGOS_BUILD_FLAGGEMS AND (_flagos_is_cuda OR _flagos_is_dcu OR _flagos_is_metax OR _flagos_is_ppu OR FLAGOS_NATIVE_HOSTS))
  target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_GEMS_DEVICE_COPY=1)
endif()

# ROCtracer headers for DCU profiler support. Similar to CUPTI above, we only
# need headers at build time; runtime symbols are resolved via dlopen.
#
# ROCtracer ships with the DTK (DCU ToolKit) at /opt/dtk. The headers live in
# /opt/dtk/roctracer/include, and the library is at /opt/dtk/lib/libroctracer64.so.
# Unlike CUPTI's version-sensitivity, ROCtracer 4.1 is stable across DTK releases.
if(_flagos_is_dcu)
  find_path(ROCTRACER_INCLUDE_DIR
    NAMES roctracer.h
    PATHS
      $ENV{ROCM_PATH}/roctracer/include
      $ENV{ROCM_PATH}/roctracer/include
      /opt/dtk/roctracer/include
      /opt/rocm/roctracer/include
    NO_DEFAULT_PATH)
  find_path(ROCTRACER_INCLUDE_DIR
    NAMES roctracer.h
    PATHS
      /opt/dtk/roctracer/include
      /opt/rocm/roctracer/include)

  if(ROCTRACER_INCLUDE_DIR)
    target_include_directories(${LIBRARY_NAME} PRIVATE ${ROCTRACER_INCLUDE_DIR})
    target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_HAVE_ROCTRACER=1)
    target_compile_definitions(${LIBRARY_NAME} PRIVATE __HIP_PLATFORM_AMD__=1)
    message(STATUS "roctracer.h found: ${ROCTRACER_INCLUDE_DIR}")

    # Find the roctracer library for linking
    find_library(ROCTRACER_LIBRARY
      NAMES roctracer64
      PATHS
        $ENV{ROCM_PATH}/lib
        $ENV{ROCM_PATH}/lib
        /opt/dtk/lib
        /opt/rocm/lib
      NO_DEFAULT_PATH)
    find_library(ROCTRACER_LIBRARY
      NAMES roctracer64
      PATHS
        /opt/dtk/lib
        /opt/rocm/lib)

    if(ROCTRACER_LIBRARY)
      message(STATUS "libroctracer64.so found: ${ROCTRACER_LIBRARY}")
    else()
      message(WARNING "libroctracer64.so NOT found; profiler may fail at runtime")
    endif()
  else()
    message(STATUS "roctracer.h NOT found; DCU profiler will be unavailable")
  endif()
endif()

if(_flagos_is_ascend)
  target_sources(${LIBRARY_NAME} PRIVATE aten/backends/ascend/acl_graph.cc)
endif()

# Build stream_api as a standalone shared lib so liboperators.so can resolve it at runtime
if(FLAGOS_BUILD_FLAGGEMS_CPP AND _flagos_is_ascend)
  add_library(stream_api SHARED "${CMAKE_CURRENT_SOURCE_DIR}/runtime/accelerator/ascend/stream_api.cc")
  target_compile_definitions(stream_api PRIVATE USE_ASCEND=1)
  target_include_directories(stream_api PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${ASCEND_HOME}/include
  )
  find_library(ASCENDCL_LIB ascendcl
      PATHS ${ASCEND_HOME}/lib64)
  target_link_libraries(stream_api PRIVATE torch_cpu_library ${ASCENDCL_LIB})
  install(TARGETS stream_api
      LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  )
endif()

target_compile_definitions(${LIBRARY_NAME} PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:FLAGOS_SOURCE_ROOT=\"${CMAKE_SOURCE_DIR}\">"
)

# Compile the generated FlagGems Python-path kernels (guarded by this macro) and
# python_op_caller only when the Python FlagGems path is requested.
if(FLAGOS_BUILD_FLAGGEMS)
  target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_FLAGGEMS_PYTHON)
endif()
if(FLAGOS_NATIVE_HOSTS)
  if(NOT FLAGOS_BUILD_FLAGGEMS OR FLAGOS_BUILD_FLAGGEMS_CPP OR FLAGOS_BUILD_TILEOPS)
    message(FATAL_ERROR "Native hosts require FlagGems with FlagGems C++ and TileOPs disabled")
  endif()
  target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_NATIVE_HOSTS=1)
  if(_flagos_is_metax AND FLAGOS_BUILD_VENDOR)
    target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_NATIVE_METAX_VENDOR=1)
  endif()
  if(_flagos_is_ppu AND FLAGOS_BUILD_VENDOR)
    get_filename_component(_thead_sdk_root "${CUDAToolkit_ROOT}" DIRECTORY)
    set(_thead_sdk_hints "$ENV{PPU_SDK}" "$ENV{PPU_HOME}" "${_thead_sdk_root}" "/usr/local/PPU_SDK")
    find_path(FLAGOS_THEAD_BLAS_INCLUDE acblas_v2.h
      HINTS ${_thead_sdk_hints} PATH_SUFFIXES include NO_DEFAULT_PATH REQUIRED)
    find_library(FLAGOS_THEAD_BLAS_LIBRARY acblas
      HINTS ${_thead_sdk_hints} PATH_SUFFIXES lib lib64 NO_DEFAULT_PATH REQUIRED)
    target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_NATIVE_THEAD_VENDOR=1)
    target_include_directories(${LIBRARY_NAME} PRIVATE "${FLAGOS_THEAD_BLAS_INCLUDE}")
    target_link_libraries(${LIBRARY_NAME} PRIVATE "${FLAGOS_THEAD_BLAS_LIBRARY}")
  endif()
endif()

# Select the generated claims after the SDK and build switches are resolved.
include("${PROJECT_SOURCE_DIR}/cmake/FlagosRegistration.cmake")
flagos_write_registration("${CMAKE_CURRENT_SOURCE_DIR}/aten"
    "${CMAKE_CURRENT_BINARY_DIR}/register_ops.inc")
target_include_directories(${LIBRARY_NAME} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")

# Compile the FlagGems C++ dispatch kernels (flaggems_cpp_kernels.cc, guarded by
# this macro) only when linking against liboperators.so is requested.
if(FLAGOS_BUILD_FLAGGEMS_CPP)
  target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_FLAGGEMS_CPP)
endif()

# Compile the generated TileOPs kernels (guarded by this macro). Like the
# FlagGems Python path they call into the interpreter via python_op_caller, so
# there is nothing to link against -- TileOPs is a pure-Python (TileLang)
# package, and its absence at runtime is handled by the shims falling back to
# aten. Building them in costs nothing when unused: the conf files decide
# whether any op actually routes to Backend::kTileOps.
if(FLAGOS_BUILD_TILEOPS)
  target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_TILEOPS)
endif()

# Dispatch diagnostics and wheel metadata use the same configured kernel sets.
flagos_write_build_config("${PROJECT_BINARY_DIR}/build-config.json" _kernel_sets)
list(JOIN _kernel_sets "," FLAGOS_BUILTIN_KERNELS)
message(STATUS "torch_fl kernel sets: ${FLAGOS_BUILTIN_KERNELS}")
target_compile_definitions(${LIBRARY_NAME} PRIVATE
    FLAGOS_BUILTIN_KERNELS="${FLAGOS_BUILTIN_KERNELS}"
)

# The CPU torch wheel omits c10/cuda/impl/cuda_cmake_macros.h. The platform
# table selects this define for builds that can include those CUDA headers.
if(FLAGOS_PLATFORM_C10_CUDA_CONFIGURE)
  target_compile_definitions(${LIBRARY_NAME} PRIVATE C10_CUDA_NO_CMAKE_CONFIGURE_FILE)
endif()

# The platform's USE_* macro (USE_ASCEND, USE_DCU, USE_MUSA, ...), from the table.
# Selects the per-platform runtime/ATen headers in the C++ sources.
if(NOT FLAGOS_PLATFORM_USE_MACRO STREQUAL "")
  target_compile_definitions(${LIBRARY_NAME} PRIVATE ${FLAGOS_PLATFORM_USE_MACRO}=1)
endif()

# Publish the platform identifier to the native code.
string(TOUPPER "${FLAGOS_ACCELERATOR}" _FLAGOS_ACCEL_UPPER)
target_compile_definitions(${LIBRARY_NAME} PRIVATE
    FLAGOS_ACCEL_${_FLAGOS_ACCEL_UPPER}=1
)

if(_flagos_is_metax)
  # maca's torch headers are a hard fork gated on USE_MACA (e.g. C10_WARP_SIZE,
  # Context.h allow_tf32_cudnn). Without it the headers hit static_assert(0).
  # MCPTI callback ids use a different namespace from NVIDIA CUPTI ids.
  target_compile_definitions(${LIBRARY_NAME} PRIVATE
    FLAGOS_METAX_MCPTI=1
    FLAGOS_SOFT_LOWP=1)
elseif(_flagos_is_dcu)
  target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_SOFT_LOWP=1)
  # DTK's libtorch_hip.so carries no index-value bounds check: index.Tensor,
  # index_select, index_fill, index_add, index_copy and index_reduce all accept
  # an out-of-range index and read or write outside the tensor (silently wrong
  # data, or a VMFault that aborts the process -- issue #381). The check cannot
  # be added back to ATen, so the generated PrivateUse1 wrappers run it instead.
  # See csrc/aten/index_bounds.h; the call sites cost nothing where this macro
  # is absent.
  target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_INDEX_BOUNDS_CHECK=1)
endif()

# Does this wheel's torch carry ATen's CUDA kernels? A CPU-only pip torch -- the
# default NVIDIA build, and the one CI measures -- has an empty CUDA
# DispatchStub, so a cast that boxes a flagos tensor to CUDA and calls
# at::native::copy_ aborts with "DispatchStub: missing kernel for cuda"
# (copy_ops.cc::_to_copy, run 40285867035 test_compile_dtypes[float16]). When
# the found torch does ship libtorch_cuda.so the same cast is served on-device,
# which is worth a lot of cudaMemcpy (see the comment at the call site). The
# probe reads the directory of the torch this link actually uses, so it answers
# for the torch in the build environment rather than for a directory the
# conditions below might fall back to.
set(FLAGOS_TORCH_LINKS_LIBTORCH_CUDA OFF)
get_target_property(_flagos_torch_links torch_cpu_library INTERFACE_LINK_LIBRARIES)
if("torch" IN_LIST _flagos_torch_links AND TARGET torch_cuda)
  get_target_property(_flagos_torch_cuda torch_cuda IMPORTED_LOCATION_RELEASE)
  if(NOT _flagos_torch_cuda)
    get_target_property(_flagos_torch_cuda torch_cuda IMPORTED_LOCATION)
  endif()
  get_filename_component(_flagos_torch_cuda_name "${_flagos_torch_cuda}" NAME)
  if(_flagos_torch_cuda_name STREQUAL "libtorch_cuda.so" AND EXISTS "${_flagos_torch_cuda}")
    set(FLAGOS_TORCH_LINKS_LIBTORCH_CUDA ON)
  endif()
endif()
message(STATUS "torch_fl: torch links libtorch_cuda.so: ${FLAGOS_TORCH_LINKS_LIBTORCH_CUDA}")
if(FLAGOS_TORCH_LINKS_LIBTORCH_CUDA)
  message(FATAL_ERROR "Build Torch-FL against CPU-only PyTorch.")
endif()

set(_torch_fl_link_libs torch_cpu_library torch_python_library flagos ${CUDA_RUNTIME_LIB})
if(_flagos_is_dcu OR _flagos_is_metax OR (FLAGOS_NATIVE_HOSTS AND (_flagos_is_cuda OR _flagos_is_ppu OR _flagos_is_musa OR _flagos_corex_graphs)))
  target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_NATIVE_CUDA_GRAPHS=1)
  target_sources(${LIBRARY_NAME} PRIVATE native_host/cuda_graph.cc)
  install(FILES include/flagos_cuda_graph.h DESTINATION include)
endif()
if(_flagos_is_cuda)
  if(FLAGOS_NATIVE_HOSTS)
    target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_NATIVE_NVIDIA_GRAPHS=1)
    if(NOT "$ENV{FLAGOS_NVIDIA_FA3_SOURCE}" STREQUAL "")
      include("${CMAKE_SOURCE_DIR}/cmake/nvidia_fa3.cmake")
      flagos_add_nvidia_fa3(${LIBRARY_NAME} "$ENV{FLAGOS_NVIDIA_FA3_SOURCE}")
    endif()
    target_sources(${LIBRARY_NAME} PRIVATE
      native_host/backends/nvidia/indexing.cu
      native_host/backends/nvidia/linalg.cc
      native_host/backends/nvidia/normalization.cu
      native_host/backends/nvidia/pointwise.cc
      native_host/backends/nvidia/generated_pointwise.cu
      native_host/backends/nvidia/random.cu
      native_host/backends/nvidia/reduction.cu)
    set_source_files_properties(
      native_host/backends/nvidia/random.cu
      native_host/backends/nvidia/reduction.cu
      PROPERTIES COMPILE_OPTIONS "--expt-relaxed-constexpr")
    include("${CMAKE_SOURCE_DIR}/cmake/nvidia_native_host.cmake")
    flagos_configure_nvidia_native_host_architectures(${LIBRARY_NAME})
    list(APPEND _torch_fl_link_libs ${CMAKE_DL_LIBS})
    find_path(FLAGOS_NVIDIA_CUDNN_FRONTEND_INCLUDE_DIR cudnn_frontend.h
      HINTS ENV CUDNN_FRONTEND_INCLUDE_DIR PATH_SUFFIXES cudnn_frontend include)
    find_path(FLAGOS_NVIDIA_CUDNN_INCLUDE_DIR cudnn.h HINTS ENV CUDNN_INCLUDE_DIR)
    find_library(FLAGOS_NVIDIA_CUDNN_LIBRARY NAMES cudnn libcudnn.so.9
      HINTS ENV CUDNN_LIBRARY_DIR)
    if(FLAGOS_NVIDIA_CUDNN_FRONTEND_INCLUDE_DIR AND FLAGOS_NVIDIA_CUDNN_INCLUDE_DIR
       AND FLAGOS_NVIDIA_CUDNN_LIBRARY)
      target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_HAVE_NVIDIA_CUDNN=1)
      target_include_directories(${LIBRARY_NAME} PRIVATE
        ${FLAGOS_NVIDIA_CUDNN_FRONTEND_INCLUDE_DIR} ${FLAGOS_NVIDIA_CUDNN_INCLUDE_DIR})
      target_sources(${LIBRARY_NAME} PRIVATE native_host/backends/nvidia/cudnn_attention.cc)
      list(APPEND _torch_fl_link_libs ${FLAGOS_NVIDIA_CUDNN_LIBRARY})
    endif()
    find_path(FLAGOS_NVIDIA_CUTLASS_INCLUDE_DIR cutlass/cutlass.h
      HINTS ENV CUTLASS_INCLUDE_DIR ENV CUTLASS_PATH PATH_SUFFIXES include)
    find_path(FLAGOS_NVIDIA_CURAND_INCLUDE_DIR curand_kernel.h
      HINTS ENV CURAND_INCLUDE_DIR ${CUDAToolkit_INCLUDE_DIRS} PATH_SUFFIXES include)
    if(FLAGOS_NVIDIA_CUTLASS_INCLUDE_DIR AND FLAGOS_NVIDIA_CURAND_INCLUDE_DIR)
      target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_HAVE_NVIDIA_CUTLASS=1)
      target_include_directories(${LIBRARY_NAME} PRIVATE
        ${FLAGOS_NVIDIA_CUTLASS_INCLUDE_DIR} ${FLAGOS_NVIDIA_CURAND_INCLUDE_DIR})
      target_sources(${LIBRARY_NAME} PRIVATE
        native_host/backends/nvidia/cutlass_attention.cc
        native_host/backends/nvidia/cutlass_attention_kernel.cu)
      set_source_files_properties(native_host/backends/nvidia/cutlass_attention_kernel.cu
        PROPERTIES COMPILE_OPTIONS "--expt-relaxed-constexpr")
    endif()
  endif()
endif()
if(FLAGOS_BUILD_FLAGGEMS_CPP)
  if(TARGET FlagGems::operators)
    list(APPEND _torch_fl_link_libs FlagGems::operators)
  elseif(TARGET operators)
    list(APPEND _torch_fl_link_libs operators)
  endif()
endif()

if(_flagos_is_ascend)
  find_library(OPAPI_LIB opapi
      PATHS $ENV{ASCEND_HOME}/lib64
            /usr/local/Ascend/ascend-toolkit/latest/lib64)
  find_library(NNOPBASE_LIB nnopbase
      PATHS $ENV{ASCEND_HOME}/lib64
            /usr/local/Ascend/ascend-toolkit/latest/lib64)
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${_torch_fl_link_libs})
  if(OPAPI_LIB)
    target_link_libraries(${LIBRARY_NAME} PRIVATE ${OPAPI_LIB})
  endif()
  if(NNOPBASE_LIB)
    target_link_libraries(${LIBRARY_NAME} PRIVATE ${NNOPBASE_LIB})
  endif()
elseif(_flagos_is_tsingmicro)
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${_torch_fl_link_libs})
elseif(_flagos_is_dcu)
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${_torch_fl_link_libs})
  if(FLAGOS_BUILD_VENDOR)
    set_source_files_properties(aten/backends/hygon/fft.cc PROPERTIES
      INCLUDE_DIRECTORIES "${ROCM_PATH}/include")
    target_link_libraries(${LIBRARY_NAME} PRIVATE "${ROCM_PATH}/lib/librocfft.so")
  endif()
  if(FLAGOS_BUILD_FLAGGEMS AND NOT FLAGOS_NATIVE_HOSTS)
    # Build for the DTK installation's complete device set, even on a CPU
    # builder. hipcc's default target depends on the visible accelerator.
    file(GLOB _dtk_images "${ROCM_PATH}/lib/hipkernel.bin.gfx*")
    set(_dtk_arch_flags "")
    foreach(_image IN LISTS _dtk_images)
      if(_image MATCHES "[.](gfx[0-9a-f]+)$")
        list(APPEND _dtk_arch_flags "--offload-arch=${CMAKE_MATCH_1}")
      endif()
    endforeach()
    set(_hipcc "${ROCM_PATH}/bin/hipcc")
    set(_hip_lib "${ROCM_PATH}/lib/libamdhip64.so")
    if(_dtk_arch_flags AND EXISTS "${_hipcc}" AND EXISTS "${_hip_lib}"
        AND EXISTS "${ROCM_PATH}/include/rocprim/device/device_radix_sort.hpp")
      set(_primitives "${CMAKE_CURRENT_SOURCE_DIR}/aten/backends/flagos/hygon_primitives")
      set(_obj "${CMAKE_CURRENT_BINARY_DIR}/hygon_primitives.o")
      add_custom_command(OUTPUT "${_obj}"
        COMMAND "${_hipcc}" -std=c++17 -O3 -fPIC ${_dtk_arch_flags}
          -c "${_primitives}.hip" -o "${_obj}"
        DEPENDS "${_primitives}.hip" "${_primitives}.h"
        VERBATIM)
      set_source_files_properties("${_obj}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
      target_sources(${LIBRARY_NAME} PRIVATE "${_obj}")
      target_link_libraries(${LIBRARY_NAME} PRIVATE "${_hip_lib}")
      target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_HAVE_HYGON_ROCPRIM=1)
    else()
      message(STATUS "DTK rocPRIM development files unavailable, retaining FlagGems routes")
    endif()
  endif()
  # Link roctracer library for profiler support
  if(ROCTRACER_LIBRARY)
    target_link_libraries(${LIBRARY_NAME} PRIVATE ${ROCTRACER_LIBRARY})
  endif()
elseif(_flagos_is_kunlunxin)
  # These solvers depend only on XRE and the XPU compiler shipped by FlagTree.
  execute_process(COMMAND "${PYTHON_EXECUTABLE}" -c
    "from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec('triton').origin).parent / 'backends/xpu/llvm19/bin/clang')"
    OUTPUT_VARIABLE _xpu_clang OUTPUT_STRIP_TRAILING_WHITESPACE)
  set(FLAGOS_XPU_CLANG "${_xpu_clang}" CACHE FILEPATH "Kunlunxin XPU Clang")
  if(NOT EXISTS "${FLAGOS_XPU_CLANG}")
    message(FATAL_ERROR "Install the Kunlunxin FlagTree wheel or set FLAGOS_XPU_CLANG")
  endif()
  set(_dense_dir "${CMAKE_CURRENT_SOURCE_DIR}/aten/backends/kunlunxin")
  set(_dense_obj "${CMAKE_CURRENT_BINARY_DIR}/kunlunxin_dense.o")
  add_custom_command(OUTPUT "${_dense_obj}"
    COMMAND "${FLAGOS_XPU_CLANG}" -x xpu --xpu-arch=xpu3 -std=c++17 -O2 -fPIC
      "-I${XPU_ROOT}/include" -c "${_dense_dir}/dense.xpu" -o "${_dense_obj}"
    DEPENDS "${_dense_dir}/dense.xpu" "${FLAGOS_XPU_CLANG}" VERBATIM)
  target_sources(${LIBRARY_NAME} PRIVATE "${_dense_obj}")
  if(NOT FLAGOS_BUILD_VENDOR)
    target_sources(${LIBRARY_NAME} PRIVATE "${_dense_dir}/dense.cc")
  endif()
  # Kunlunxin is native, not CUDA-boxing: aten/backends/kunlunxin/ wraps the
  # vendor xdnn op library directly, so no tensor reaches the CUDA dispatch key
  # and the generated boxing kernels are not built. The runtime dependency is
  # libxpurt (via ${CUDA_RUNTIME_LIB} in ${_torch_fl_link_libs}), not libcudart's
  # kernels -- cudart is on that line only for hooks.h's pinned-pointer probe.
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${_torch_fl_link_libs})
  if(FLAGOS_BUILD_VENDOR)
    target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_KUNLUNXIN_KERNEL=1)
    target_include_directories(${LIBRARY_NAME} PRIVATE
        ${XDNN_PYTORCH_INCLUDE_DIRS})
    target_link_libraries(${LIBRARY_NAME} PRIVATE ${XDNN_PYTORCH_LIB})
    find_path(FLAGOS_XFA_INCLUDE flash_api.h
      PATHS "${XDNN_ROOT}/xhpc/xfa/include" NO_DEFAULT_PATH)
    find_path(FLAGOS_XFA_XDNN_INCLUDE xpu/refactor/context/newcontext.h
      PATHS "${XDNN_ROOT}/xhpc/xdnn/include" NO_DEFAULT_PATH)
    find_library(FLAGOS_XFA_LIB xpu_flash_attention
      PATHS "${XDNN_ROOT}" "${XDNN_ROOT}/lib" NO_DEFAULT_PATH)
    find_library(FLAGOS_XPUAPI_LIB xpuapi PATHS "${XDNN_ROOT}" "${XDNN_ROOT}/lib" NO_DEFAULT_PATH)
    if(FLAGOS_XFA_INCLUDE AND FLAGOS_XFA_XDNN_INCLUDE AND
        FLAGOS_XFA_LIB AND FLAGOS_XPUAPI_LIB)
      target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_KUNLUNXIN_XFA=1)
      target_include_directories(${LIBRARY_NAME} PRIVATE
        "${FLAGOS_XFA_INCLUDE}" "${FLAGOS_XFA_XDNN_INCLUDE}")
      target_link_libraries(${LIBRARY_NAME} PRIVATE
        "${FLAGOS_XFA_LIB}" "${FLAGOS_XPUAPI_LIB}")
    endif()
    find_path(FLAGOS_XBLASLT_INCLUDE xblas_lt_api.h
      PATHS "${XDNN_ROOT}/xhpc/xblas/include" NO_DEFAULT_PATH)
    find_library(FLAGOS_XBLASLT_LIB xpu_blas
      PATHS "${XDNN_ROOT}" "${XDNN_ROOT}/lib" NO_DEFAULT_PATH)
    if(FLAGOS_XBLASLT_INCLUDE AND FLAGOS_XBLASLT_LIB)
      target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_KUNLUNXIN_XBLASLT=1)
      target_include_directories(${LIBRARY_NAME} PRIVATE "${FLAGOS_XBLASLT_INCLUDE}")
      target_link_libraries(${LIBRARY_NAME} PRIVATE "${FLAGOS_XBLASLT_LIB}")
      if(FLAGOS_NATIVE_HOSTS)
        if(FLAGOS_XPUAPI_LIB AND EXISTS "${FLAGOS_XBLASLT_INCLUDE}/xblas_legacy_api.h"
            AND EXISTS "${FLAGOS_XBLASLT_INCLUDE}/newcontext.h")
          target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_KUNLUNXIN_SCALED_LINEAR=1)
          target_link_libraries(${LIBRARY_NAME} PRIVATE "${FLAGOS_XPUAPI_LIB}")
        endif()
      endif()
    endif()
  endif()
elseif(_flagos_is_iluvatar)
  # Iluvatar owns its runtime: backends/iluvatar_memory.h (no c10::cuda caching
  # delegation) and runtime/accelerator/iluvatar/ (its own stream registry). The
  # corex CUDA runtime shim rides ${CUDA_RUNTIME_LIB} inside
  # ${_torch_fl_link_libs}; nothing on that line resolves to libtorch_cuda.so or
  # libc10_cuda.so, so the wheel installs against a CPU torch.
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${_torch_fl_link_libs})
  if(FLAGOS_BUILD_VENDOR)
    target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_ILUVATAR_KERNEL=1)
    target_include_directories(${LIBRARY_NAME} PRIVATE
        ${FLAGOS_ILUVATAR_VENDOR_INCLUDE_DIR})
    target_link_libraries(${LIBRARY_NAME} PRIVATE
        ${FLAGOS_ILUVATAR_CUDNN_LIB} ${FLAGOS_ILUVATAR_CUBLAS_LIB})
    # The fused attention entry points are resolved with dlopen at first use
    # (backends/iluvatar/fused_attention.h): libixattnbkd ships with CoreX 4.5.0
    # but not with older SDKs, and a wheel that failed to import without it
    # would trade every op for one. Only the loader is linked here.
    target_link_libraries(${LIBRARY_NAME} PRIVATE ${CMAKE_DL_LIBS})
  endif()
elseif(_flagos_is_musa)
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${_torch_fl_link_libs})
  if(FLAGOS_BUILD_VENDOR)
    target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_MUSA_KERNEL=1)
    # mudnn's headers and library both live in the MUSA toolkit, already on the
    # include path via cuda_runtime_compat. Nothing vendor-specific to stage: no
    # torch_musa tree, and so none of the header-shadowing hazards it brought
    # (it re-shipped ~1341 of torch's own ATen/ops/*_ops.h frozen at the
    # vendor's torch version).
    target_link_libraries(${LIBRARY_NAME} PRIVATE ${MUDNN_LIB} ${MURAND_LIB})
  endif()
elseif(_flagos_is_bpu)
  # The native operator layer (backends/bpu/s600_runtime.cc) dlopens
  # libs600ops.so on first use; libbpu/libhbucp are linked through the runtime
  # accelerator target. A build host without the board libraries still links.
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${_torch_fl_link_libs} ${CMAKE_DL_LIBS})
elseif(_flagos_is_biren)
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${_torch_fl_link_libs} biren_runtime)
  if(FLAGOS_BUILD_VENDOR)
    target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_BIREN_KERNEL=1)
    # sudnn_eager.h and sudnn_share.h live in separate component include dirs.
    target_include_directories(${LIBRARY_NAME} PRIVATE
        "${SUBLAS_INCLUDE_DIR}"
        "${SUDNN_EAGER_INCLUDE_DIR}"
        "${SULIB_INCLUDE_DIR}")
    target_link_libraries(${LIBRARY_NAME} PRIVATE
        "${SUBLAS_LIB}" "${SUDNN_EAGER_LIB}" "${SULIB_LIB}")
    # suDNN's transitive libraries have no search path of their own. Use
    # DT_RPATH so the SDK directories also resolve those dependencies.
    target_link_options(${LIBRARY_NAME} PRIVATE "LINKER:--disable-new-dtags")
    set(_biren_cast_src "${CMAKE_CURRENT_SOURCE_DIR}/aten/backends/biren/generated/biren_cast.su")
    set(_biren_cast_obj "${CMAKE_CURRENT_BINARY_DIR}/biren_cast.o")
    # BRCC must device-link the fat binary before the host linker sees the
    # object. A compile-only (-c) object leaves __supa_fatbin unresolved.
    add_custom_command(
        OUTPUT "${_biren_cast_obj}"
        COMMAND "${CMAKE_COMMAND}" -E env "SUPA_PATH=${SUPA_HOME}"
                "${BIREN_BRCC}" -nostdlib -r -x supa -std=c++17 -O2 -fPIC
                "-I${SUPA_HOME}/include" "${_biren_cast_src}" -o "${_biren_cast_obj}"
        DEPENDS "${_biren_cast_src}" "${BIREN_BRCC}"
        VERBATIM)
    target_sources(${LIBRARY_NAME} PRIVATE "${_biren_cast_obj}")
  endif()
elseif(_flagos_is_cambricon)
  # Cambricon MLU is native and FlagGems-primary, with CNNL as the vendor slot:
  # aten/backends/cambricon/ will wrap CNNL directly over the cnrt runtime, so no
  # tensor reaches the CUDA dispatch key and the generated boxing kernels are not
  # built. The runtime dependency is libcnrt (via ${CUDA_RUNTIME_LIB} in
  # ${_torch_fl_link_libs}).
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${_torch_fl_link_libs})
  if(FLAGOS_BUILD_VENDOR)
    target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_CAMBRICON_KERNEL=1)
    target_link_libraries(${LIBRARY_NAME} PRIVATE ${CNNL_LIB})
    # libcnnl_extra carries the fused transformer ops. It is optional, and the
    # attention kernel is gated on having it: without the macro the kernel is
    # not compiled, so nothing references a symbol the toolkit lacks.
    if(CNNL_EXTRA_LIB)
      target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_CAMBRICON_CNNL_EXTRA=1)
      target_link_libraries(${LIBRARY_NAME} PRIVATE ${CNNL_EXTRA_LIB})
    endif()
  endif()
  find_path(HOBOT_UCP_INCLUDE_DIR hb_ucp_sys.h
      PATHS ${HOBOT_INCLUDE_DIR} /usr/include/hobot)
  if(HOBOT_UCP_INCLUDE_DIR)
    target_include_directories(${LIBRARY_NAME} PRIVATE
        ${HOBOT_UCP_INCLUDE_DIR} ${HOBOT_UCP_INCLUDE_DIR}/dnn)
  endif()
elseif(_flagos_is_gcu)
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${_torch_fl_link_libs})
  if(FLAGOS_BUILD_VENDOR)
    target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_GCU_KERNEL=1)
    target_include_directories(${LIBRARY_NAME} PRIVATE
        ${TOPSATEN_INCLUDE_DIRS})
    target_link_libraries(${LIBRARY_NAME} PRIVATE ${TOPSATEN_LIB})
  endif()
elseif(_flagos_is_mps)
  # Apple Metal. The operator layer (backends/apple/, an MPSGraph-first wrapper
  # set) is Objective-C++ and links the Metal frameworks on top of the
  # Metal/Foundation pair the runtime already links: MPSNDArray (the
  # offset-capable tensor description) lives in MetalPerformanceShaders, and the
  # graph itself in MetalPerformanceShadersGraph. All four ship with the macOS
  # SDK, so there is no vendor toolkit to find.
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${_torch_fl_link_libs})
  if(FLAGOS_BUILD_VENDOR)
    find_library(METAL_FRAMEWORK Metal REQUIRED)
    find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
    # MPSNDArray/MPSNDArrayDescriptor (the offset-capable tensor description
    # the marshalling layer uses) live in MetalPerformanceShaders, while the
    # graph itself is MetalPerformanceShadersGraph. Both are needed.
    find_library(MPS_FRAMEWORK MetalPerformanceShaders REQUIRED)
    find_library(MPSGRAPH_FRAMEWORK MetalPerformanceShadersGraph REQUIRED)
    target_link_libraries(${LIBRARY_NAME} PRIVATE
        ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK} ${MPS_FRAMEWORK} ${MPSGRAPH_FRAMEWORK})
  endif()
else()
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${_torch_fl_link_libs})
endif()

target_include_directories(${LIBRARY_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

if(_flagos_is_metax)
  target_include_directories(${LIBRARY_NAME} PRIVATE
    "${MACA_PATH}/tools/cu-bridge/include"
    "${MACA_PATH}/include"
    "${MACA_PATH}/include/mcr")

  find_library(MCBLAS_LIB mcblas
      PATHS "${MACA_PATH}/lib"
            "${MACA_PATH}/lib64"
            "/opt/maca/lib"
            "/opt/maca/lib64")
  if(MCBLAS_LIB)
    target_link_libraries(${LIBRARY_NAME} PRIVATE ${MCBLAS_LIB})
    target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_HAS_MCBLAS=1)
  elseif(FLAGOS_NATIVE_HOSTS AND FLAGOS_BUILD_VENDOR)
    message(FATAL_ERROR "Native MetaX precision requires the MACA BLAS SDK")
  else()
    message(WARNING "mcblas not found, MetaX mm will fallback to naive kernel")
  endif()

endif()

# Self-contained wheel: the installed libtorch_fl.so must NOT bake the build
# machine's absolute torch/lib path into its RUNPATH -- that path does not exist
# on a target machine, and on one where it does exist it silently overrides the
# interpreter actually running. Resolve a bundled forked libtorch via $ORIGIN
# instead. Everything else the backend put on CMAKE_INSTALL_RPATH is kept,
# including FlagGems' liboperators.so dir, so the C++ FlagGems path
# (FLAGOS_BUILD_FLAGGEMS_CPP, kFlagOs) still resolves without LD_LIBRARY_PATH. Mirrors the
# patchelf pass in scripts/vendor/bundle_*_libtorch.sh.
flagos_set_portable_rpath(${LIBRARY_NAME})

install(TARGETS ${LIBRARY_NAME}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(_flagos_is_tsingmicro AND TSMPROFILER_INCLUDE_DIR)
  # The rocprofiler tool is a separate library on purpose: rocprofiler dlopens
  # its tools, and libtorch_fl.so depends on libflagos.so -> libhpgr.so, so a
  # tool living in the main library would make rocprofiler pull the runtime in
  # while it is still initializing -- and the tool would never get a client
  # id. This library therefore links rocprofiler-sdk and nothing else.
  #
  # Installed next to libtorch_fl.so, where the tracer's dlopen finds it, and
  # named in ROCP_TOOL_LIBRARIES by the user (see
  # docs/vendors/tsingmicro/installation.md).
  add_library(torch_fl_profiler SHARED
      "${CMAKE_CURRENT_SOURCE_DIR}/profiler/tsingmicro_profiler_tool.cc"
  )
  target_include_directories(torch_fl_profiler PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${TSMPROFILER_INCLUDE_DIR}"
      # rocprofiler-sdk's tsm/api_args.h pulls in tx_runtime.h. Header only --
      # nothing from the runtime is linked.
      "${KUIPER_ROOT}/include"
  )
  target_link_directories(torch_fl_profiler PRIVATE
      "${KUIPER_ROOT}/tsm8-profiler/lib"
  )
  target_link_libraries(torch_fl_profiler PRIVATE tsmprofiler-sdk)
  set_target_properties(torch_fl_profiler PROPERTIES
      BUILD_RPATH "${KUIPER_ROOT}/tsm8-profiler/lib"
      INSTALL_RPATH "${KUIPER_ROOT}/tsm8-profiler/lib"
  )
  install(TARGETS torch_fl_profiler
      LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  )
endif()

if(FLAGOS_PLATFORM_WRITES_MARKER)
  # Which platforms land here is the `writes_platform_marker` flag in
  # cmake/flagos_platforms.json. torch_fl/__init__.py pins backends_nvidia.conf by
  # default, which on GCU/MUSA/BPU/Ascend/TsingMicro would route every op to the
  # (absent) CUDA kernels -- on a tsingmicro wheel that is a hard failure, not a
  # fallback, since the config routes to `cuda` and the CPU-torch build cannot
  # init CUDA.
  # Record the platform next to the libs so the Python side can pick
  # backends_<platform>.conf instead. BPU additionally uses the marker to decide
  # whether to register the "bpu" torch.compile backend. Ascend previously
  # relied on runtime /dev/davinci* detection in torch_fl/__init__.py instead of
  # this marker (see _select_backend_config()); that detection can silently
  # fall through on a build/host where /dev is not enumerable, which also
  # makes tests/integration/platform_support.py misclassify the platform as
  # "cuda". Writing the marker makes Ascend identification explicit, matching
  # the other native platforms, while the davinci-based detection stays as a
  # fallback for wheels built before this change.
  set(_flagos_platform_marker "${CMAKE_CURRENT_BINARY_DIR}/flagos_platform")
  file(WRITE "${_flagos_platform_marker}" "${FLAGOS_ACCELERATOR}\n")
  install(FILES "${_flagos_platform_marker}"
      DESTINATION ${CMAKE_INSTALL_LIBDIR})
else()
  # Platforms that do not write a marker must also not inherit one. The install
  # directory is the source tree's torch_fl/lib/, which is never cleaned between
  # builds, and tests/unit/test_ascend_platform_marker.py leaves an "mps" marker
  # there (its fake tree is a copy that keeps the real lib/). A MetaX build then
  # kept that marker, torch_fl/__init__.py read backends_apple.conf from it, and
  # every op the empty conf does not list raised "routed to 'none'" instead of
  # taking its FlagGems route.
  #
  # The marker always lives in <prefix>/lib, whatever the bundle dir is: this
  # glob's library is installed there and the Python side looks it up there.
  #
  # It has no installed library of its own (it is an install(FILES) entry), so
  # nothing in the install rules forces it up to date -- and a second
  # `cmake --install` over an up-to-date build reports nothing to do and would
  # skip an install(CODE). Three moments cover it instead: configure (the tree
  # is wrong the moment it is configured), the install, and a build that stops
  # before installing anything.
  file(REMOVE "${CMAKE_SOURCE_DIR}/torch_fl/${CMAKE_INSTALL_LIBDIR}/flagos_platform")
  install(CODE "file(REMOVE \"$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/flagos_platform\")")
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/drop_platform_marker.cmake"
       CONTENT "file(REMOVE \"${CMAKE_SOURCE_DIR}/torch_fl/${CMAKE_INSTALL_LIBDIR}/flagos_platform\")\n")
  install(SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/drop_platform_marker.cmake")
endif()
