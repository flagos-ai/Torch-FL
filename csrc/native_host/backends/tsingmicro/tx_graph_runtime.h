// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <tx_runtime.h>

// Private to cuda_graph.cc: reuse the Native Host lifetime and completion
// protocol, but bind only Kuiper symbols. TX graph handles are opaque pointers.
using cudaError_t = txError_t;
using cudaEvent_t = txEvent_t;
using cudaGraph_t = txGraph_t;
using cudaGraphExec_t = txGraphExec_t;
using cudaStream_t = txStream_t;
using cudaStreamCaptureStatus = txStreamCaptureStatus;
constexpr auto cudaSuccess = TX_SUCCESS;
constexpr auto cudaStreamLegacy = nullptr;
constexpr auto cudaStreamCaptureModeThreadLocal = txStreamCaptureModeThreadLocal;
constexpr auto cudaStreamCaptureStatusNone = txStreamCaptureStatusNone;
constexpr auto cudaStreamCaptureStatusActive = txStreamCaptureStatusActive;
constexpr auto cudaStreamCaptureStatusInvalidated = txStreamCaptureStatusInvalidated;

constexpr auto cudaGetErrorString = txGetErrorString;
constexpr auto cudaStreamBeginCapture = txStreamBeginCapture;
constexpr auto cudaStreamEndCapture = txStreamEndCapture;
constexpr auto cudaStreamIsCapturing = txStreamIsCapturing;
constexpr auto cudaStreamSynchronize = txStreamSynchronize;
constexpr auto cudaGraphLaunch = txGraphLaunch;
constexpr auto cudaGraphExecDestroy = txGraphExecDestroy;
constexpr auto cudaEventSynchronize = txEventSynchronize;
constexpr auto cudaEventDestroy = txEventDestroy;
constexpr auto cudaEventRecord = txEventRecord;

inline txError_t cudaGraphDestroy(txGraph_t graph) {
  return txGraphDestroy(graph);
}

inline txError_t cudaStreamGetCaptureInfo(
    txStream_t stream, txStreamCaptureStatus* status, unsigned long long* id) {
  txGraph_t graph = nullptr;
  const txGraphNode_t* dependencies = nullptr;
  uint32_t count = 0;
  return txStreamGetCaptureInfo(stream, status, id, &graph, &dependencies, &count);
}
