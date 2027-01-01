# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# CoreX headers map the CUDA spellings to ix* symbols. Check the installed
# headers and runtime together: a CUDA version number or symbol scan alone
# cannot verify this ABI. Never execute the probe or initialize a device.
function(flagos_check_iluvatar_graph sdk runtime result)
  include(CheckCXXSourceCompiles)
  include(CMakePushCheckState)
  cmake_push_check_state(RESET)
  set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
  set(CMAKE_REQUIRED_INCLUDES "${sdk}/include")
  set(CMAKE_REQUIRED_LIBRARIES "${runtime}")
  unset(_corex_graph_abi CACHE)
  check_cxx_source_compiles([=[
    #include <cuda_runtime_api.h>
    int main(int, char **argv) {
      auto stream = reinterpret_cast<cudaStream_t>(argv);
      if (stream == cudaStreamLegacy) return 1;
      cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
      unsigned long long id = 0;
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      cudaEvent_t event = nullptr;
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
      cudaStreamIsCapturing(stream, &status);
      cudaStreamGetCaptureInfo(stream, &status, &id);
      cudaThreadExchangeStreamCaptureMode(&mode);
      cudaStreamEndCapture(stream, &graph);
      cudaGraphInstantiateWithFlags(&exec, graph, 0);
      cudaGraphDestroy(graph);
      cudaGraphLaunch(exec, stream);
      cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
      cudaEventRecord(event, stream);
      cudaStreamWaitEvent(stream, event, 0);
      cudaEventSynchronize(event);
      cudaEventDestroy(event);
      cudaGraphExecDestroy(exec);
      return 0;
    }
  ]=] _corex_graph_abi)
  cmake_pop_check_state()
  set(${result} "${_corex_graph_abi}" PARENT_SCOPE)
endfunction()
