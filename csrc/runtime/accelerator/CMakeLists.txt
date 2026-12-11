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

cmake_minimum_required(VERSION 3.19 FATAL_ERROR)

# project() languages and the source subdir come from the shared platform table
# (cmake/flagos_platforms.json, loaded by the top-level CMakeLists): CUDA CXX C
# for the CUDA-toolchain platforms, CXX C otherwise.
project(FLAGOS_RUNTIME ${FLAGOS_PLATFORM_LANGUAGES})

set(LIBRARY_NAME flagos)

# The runtime sources live under <runtime_dir>/ -- DCU's row names "nvidia",
# since it reuses the CUDA runtime sources (DTK's CUDA compatibility toolkit
# provides cuda_runtime.h and a libcudart shim over libgalaxyhip, so they build
# unchanged) and adds its own DTK-core ABI shim from hygon/ below. A row is globbed
# as it stands, so hygon/ holds the shim and nothing else: this target is the
# whole flagos ABI, and a row pointing here would build a library of stubs.
# Iluvatar used to reuse the CUDA sources too and no longer does:
# its sources are a copy of the CUDA ones with the stream half replaced by the
# platform's own registry, so the build needs no c10::cuda (see iluvatar/stream.cc).
file(GLOB_RECURSE SOURCE_FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/${FLAGOS_PLATFORM_RUNTIME_DIR}/*.cc"
)

# Apple Metal is an Objective-C API, so the mps runtime is Objective-C++ (.mm).
# Objective-C++ is an Apple-only language, so the glob is gated on the platform
# rather than run for every build. Keyed on the vendor (see the same glob in
# csrc/CMakeLists.txt).
if(FLAGOS_PLATFORM_VENDOR STREQUAL "apple")
  file(GLOB_RECURSE MPS_OBJCXX_SOURCES
      "${CMAKE_CURRENT_SOURCE_DIR}/${FLAGOS_PLATFORM_RUNTIME_DIR}/*.mm"
  )
  list(APPEND SOURCE_FILES ${MPS_OBJCXX_SOURCES})
endif()

add_library(${LIBRARY_NAME} SHARED ${SOURCE_FILES})

# The platform's USE_* macro (USE_ASCEND, USE_DCU, ...), from the table: the
# runtime sources gate their per-platform headers on it.
if(NOT FLAGOS_PLATFORM_USE_MACRO STREQUAL "")
  target_compile_definitions(${LIBRARY_NAME} PRIVATE ${FLAGOS_PLATFORM_USE_MACRO}=1)
endif()
if(FLAGOS_PLATFORM_VENDOR STREQUAL "hygon")
  target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_HYGON_NATIVE_STREAM=1)
endif()

# This cascade picks the SDK to find and what to link, and it compares both
# spellings of the platform (the table id and its vendor): FLAGOS_ACCELERATOR is
# whichever the build was invoked with, so a lane moved from `mps` to `apple`
# fell through to the CUDA branch. The first arm that matches wins, and only the
# platform's own arms can match, so an arm guarded by both spellings is no less
# exclusive than one guarded by the id alone.
set(_flagos_is_ascend FALSE)
set(_flagos_is_metax FALSE)
set(_flagos_is_tsingmicro FALSE)
set(_flagos_is_dcu FALSE)
set(_flagos_is_gcu FALSE)
set(_flagos_is_musa FALSE)
set(_flagos_is_bpu FALSE)
set(_flagos_is_kunlunxin FALSE)
set(_flagos_is_iluvatar FALSE)
set(_flagos_is_apple FALSE)
foreach(_name ascend metax tsingmicro dcu gcu musa bpu kunlunxin iluvatar mps)
  string(JSON _name_vendor GET "${_flagos_platforms}" accelerators "${_name}" vendor)
  if(FLAGOS_ACCELERATOR STREQUAL "${_name}"
     OR FLAGOS_PLATFORM_VENDOR STREQUAL "${_name_vendor}")
    set(_flagos_is_${_name} TRUE)
  endif()
endforeach()

if(_flagos_is_ascend)
  find_path(CANN_INCLUDE_DIR acl/acl.h
      PATHS $ENV{ASCEND_HOME}/include
            /usr/local/Ascend/ascend-toolkit/latest/include)
  find_library(ACL_LIB ascendcl
      PATHS $ENV{ASCEND_HOME}/lib64
            /usr/local/Ascend/ascend-toolkit/latest/lib64)

  if(NOT CANN_INCLUDE_DIR OR CANN_INCLUDE_DIR STREQUAL "CANN_INCLUDE_DIR-NOTFOUND")
    message(FATAL_ERROR
        "Ascend runtime selected, but CANN headers were not found. "
        "Set ASCEND_HOME to a valid Ascend installation or install the toolkit "
        "under /usr/local/Ascend/ascend-toolkit/latest.")
  endif()
  if(NOT ACL_LIB OR ACL_LIB STREQUAL "ACL_LIB-NOTFOUND")
    message(FATAL_ERROR
        "Ascend runtime selected, but the ascendcl library was not found. "
        "Set ASCEND_HOME to a valid Ascend installation or install the toolkit "
        "under /usr/local/Ascend/ascend-toolkit/latest.")
  endif()

  target_include_directories(${LIBRARY_NAME} PUBLIC
      ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR} ${CANN_INCLUDE_DIR})
  # memory.cc drains the shared default ACL stream (acl_stream.h) before any
  # host-visible memcpy now that ops dispatch asynchronously.
  find_package(Threads REQUIRED)
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${ACL_LIB} Threads::Threads)
elseif(_flagos_is_metax)
  target_include_directories(${LIBRARY_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR})
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${CUDA_RUNTIME_LIB})
elseif(_flagos_is_tsingmicro)
  target_include_directories(${LIBRARY_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR} /usr/local/kuiper/include)
  target_link_directories(${LIBRARY_NAME} PRIVATE /usr/local/kuiper/lib)
  target_link_libraries(${LIBRARY_NAME} PRIVATE hpgr)
elseif(_flagos_is_dcu)
  # hygon/ holds only the DTK-core ABI shim below; the runtime sources
  # themselves are the NVIDIA ones (FLAGOS_PLATFORM_RUNTIME_DIR == "nvidia").
  target_include_directories(${LIBRARY_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR})
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${CUDA_RUNTIME_LIB})

  if(NOT FLAGOS_HYGON_SDK_ONLY)
    add_library(flagos_dtk_core_compat SHARED
        "${CMAKE_CURRENT_SOURCE_DIR}/hygon/dtk_core_compat.cc")
    set_target_properties(flagos_dtk_core_compat PROPERTIES
        POSITION_INDEPENDENT_CODE ON)
    flagos_set_portable_rpath(flagos_dtk_core_compat)
    install(TARGETS flagos_dtk_core_compat
        LIBRARY DESTINATION lib_hygon)
  endif()
elseif(_flagos_is_gcu)
  target_include_directories(${LIBRARY_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR} ${TOPS_ROOT}/include)
  target_link_directories(${LIBRARY_NAME} PRIVATE ${TOPS_ROOT}/lib)
  target_link_libraries(${LIBRARY_NAME} PRIVATE topsrt)
elseif(_flagos_is_musa)
  # Moore Threads MUSA. The toolkit ships no libcudart shim (unlike MetaX/DCU),
  # so musa/ holds a native port of the CUDA runtime sources onto the musa* API.
  # musa_runtime.h is plain C, so host g++ compiles it -- no mcc, no CUDA
  # language, and libmusart.so.5 is the only runtime dependency.
  target_include_directories(${LIBRARY_NAME} PUBLIC
      ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR} ${MUSA_HOME}/include)
  target_link_directories(${LIBRARY_NAME} PRIVATE ${MUSA_HOME}/lib)
  target_link_libraries(${LIBRARY_NAME} PRIVATE musart)
elseif(_flagos_is_bpu)
  # D-Robotics RDK BPU. The UCP allocator (libhbucp) provides device memory and
  # libbpu the core/task API; both ship in the board image under /usr/hobot/lib
  # with headers at /usr/include/hobot, so there is no SDK root to configure.
  find_library(HBUCP_LIB hbucp PATHS ${HOBOT_LIB_DIR} /usr/hobot/lib)
  find_library(LIBBPU_LIB bpu PATHS ${HOBOT_LIB_DIR} /usr/hobot/lib)
  find_path(HOBOT_UCP_INCLUDE_DIR hb_ucp_sys.h
      PATHS ${HOBOT_INCLUDE_DIR} /usr/include/hobot)

  if(NOT HBUCP_LIB OR NOT LIBBPU_LIB OR NOT HOBOT_UCP_INCLUDE_DIR)
    message(FATAL_ERROR
        "FLAGOS_ACCELERATOR=bpu selected, but the Horizon runtime was not found. "
        "Expected libhbucp/libbpu under /usr/hobot/lib and hb_ucp_sys.h under "
        "/usr/include/hobot (set HOBOT_LIB_DIR / HOBOT_INCLUDE_DIR to override). "
        "These ship in the RDK BPU board image.")
  endif()

  target_include_directories(${LIBRARY_NAME} PUBLIC
      ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR}
      ${HOBOT_UCP_INCLUDE_DIR} ${HOBOT_UCP_INCLUDE_DIR}/dnn)
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${HBUCP_LIB} ${LIBBPU_LIB})
elseif(_flagos_is_kunlunxin)
  # Kunlunxin XPU. Native, like musa: the SDK ships no usable CUDA runtime for
  # this backend (its cuda_runtime.h is a CUDA-shaped facade and the c10::cuda::
  # C++ plumbing behind it is a hollow shell), so kunlunxin/ holds a native port
  # of the CUDA runtime sources onto the pure-C xpu_* API. <xpu/runtime.h> is
  # plain C -- host g++ compiles it, no CUDA language -- and libxpurt.so.2 is
  # the only runtime dependency. XPU_LIB_DIR defaults to ${XPU_ROOT}/so in the
  # top-level CMakeLists.
  target_include_directories(${LIBRARY_NAME} PUBLIC
      ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR} ${XPU_ROOT}/include)
  target_link_directories(${LIBRARY_NAME} PRIVATE ${XPU_LIB_DIR})
  target_link_libraries(${LIBRARY_NAME} PRIVATE xpurt)
elseif(_flagos_is_iluvatar)
  # Iluvatar corex: the SDK ships a *usable* CUDA runtime (cuda_runtime.h +
  # libcudart.so.10.2 at /usr/local/corex), which is what iluvatar/ is built
  # against -- but not torch's CUDA, which is what it deliberately avoids. The
  # platform owns its per-device streams (iluvatar/stream.cc) instead of reading
  # c10::cuda's, so libflagos.so carries no c10::cuda symbol and the wheel can
  # link the CPU torch. Link the corex shim rather than find_package, which
  # would want a CUDA toolkit the corex-only host does not provide.
  target_include_directories(${LIBRARY_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR})
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${CUDA_RUNTIME_LIB})
elseif(_flagos_is_cambricon)
  # Cambricon MLU: the runtime sources are the cambricon/ ones (cnrtMalloc,
  # cnrtQueue_t, cnrtNotifier_t) and there is no CUDA toolkit on the host, so
  # link the shim rather than find_package -- the same reason iluvatar takes this
  # arm. ${CUDA_RUNTIME_LIB} is cuda_runtime_compat, which carries cnrt's
  # include and library directories from the top-level accelerator arm.
  target_include_directories(${LIBRARY_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR})
  target_link_libraries(${LIBRARY_NAME} PRIVATE ${CUDA_RUNTIME_LIB})
elseif(_flagos_is_mps)
  # Apple Metal. There is no vendor SDK to find: Metal and Foundation ship with
  # the macOS SDK, and torch's own MPS support is already in the macOS torch
  # wheel. The only requirement is an Apple host, checked where the weak symbol
  # actually comes from (the top-level CMakeLists).
  find_library(METAL_FRAMEWORK Metal REQUIRED)
  find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
  target_include_directories(${LIBRARY_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR})
  target_link_libraries(${LIBRARY_NAME} PRIVATE
      ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
else()
  target_include_directories(${LIBRARY_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR})

  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(${LIBRARY_NAME} PRIVATE CUDA::cudart)
  if(FLAGOS_NATIVE_HOSTS AND
      (FLAGOS_PLATFORM_VENDOR STREQUAL "nvidia" OR FLAGOS_PLATFORM_VENDOR STREQUAL "thead"))
    target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_NATIVE_CUDA_CONTEXT=1)
    target_link_libraries(${LIBRARY_NAME} PRIVATE CUDA::cuda_driver)
    if(FLAGOS_PLATFORM_VENDOR STREQUAL "thead")
      target_compile_definitions(${LIBRARY_NAME} PRIVATE FLAGOS_ACCEL_PPU=1)
    endif()
  endif()
endif()

# libflagos.so needs no torch symbols at all (only the vendor runtime), so the
# inherited ${PYTORCH_INSTALL_DIR}/lib RUNPATH entry is pure build-machine
# leakage. Vendor driver dirs are preserved.
flagos_set_portable_rpath(${LIBRARY_NAME})

install(TARGETS ${LIBRARY_NAME}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(FILES ${CMAKE_SOURCE_DIR}/csrc/include/flagos.h
    DESTINATION include
)
