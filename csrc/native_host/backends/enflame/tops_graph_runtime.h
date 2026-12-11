// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tops/tops_runtime_api.h>

// These aliases are local to the shared graph implementation. TOPS uses a
// different graph instantiation signature and a null legacy stream handle.
#define cudaError_t topsError_t
#define cudaEvent_t topsEvent_t
#define cudaEventCreateWithFlags topsEventCreateWithFlags
#define cudaEventDestroy topsEventDestroy
#define cudaEventDisableTiming topsEventDisableTiming
#define cudaEventRecord topsEventRecord
#define cudaEventSynchronize topsEventSynchronize
#define cudaGetErrorString topsGetErrorString
#define cudaGraph_t topsGraph_t
#define cudaGraphDestroy topsGraphDestroy
#define cudaGraphExec_t topsGraphExec_t
#define cudaGraphExecDestroy topsGraphExecDestroy
#define cudaGraphLaunch topsGraphLaunch
#define cudaMalloc topsMalloc
#define cudaStream_t topsStream_t
#define cudaStreamBeginCapture topsStreamBeginCapture
#define cudaStreamCaptureMode topsStreamCaptureMode
#define cudaStreamCaptureModeRelaxed topsStreamCaptureModeRelaxed
#define cudaStreamCaptureModeThreadLocal topsStreamCaptureModeThreadLocal
#define cudaStreamCaptureStatus topsStreamCaptureStatus
#define cudaStreamCaptureStatusActive topsStreamCaptureStatusActive
#define cudaStreamCaptureStatusInvalidated topsStreamCaptureStatusInvalidated
#define cudaStreamCaptureStatusNone topsStreamCaptureStatusNone
#define cudaStreamEndCapture topsStreamEndCapture
#define cudaStreamGetCaptureInfo topsStreamGetCaptureInfo
#define cudaStreamIsCapturing topsStreamIsCapturing
#define cudaStreamLegacy nullptr
#define cudaStreamSynchronize topsStreamSynchronize
#define cudaStreamWaitEvent topsStreamWaitEvent
#define cudaSuccess topsSuccess
#define cudaThreadExchangeStreamCaptureMode topsThreadExchangeStreamCaptureMode

inline topsError_t cudaGraphInstantiateWithFlags(
    topsGraphExec_t* executable, topsGraph_t graph, unsigned long long flags) {
  return topsGraphInstantiate(executable, graph, nullptr, nullptr, flags);
}
