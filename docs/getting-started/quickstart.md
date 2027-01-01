# Quick Start Guide

This guide shows platform-independent usage patterns for `torch_fl`. After installing for your platform, these examples work the same way across all supported accelerators.

## Basic Usage

```python
import torch
import torch_fl

x = torch.randn(4, 4, device="flagos:0")
y = torch.relu(x @ x)
print(y.cpu())
```

This creates tensors on the first `flagos` device, performs a matrix multiplication and ReLU activation, and moves the result back to CPU for printing.

## Moving Tensors Between Devices

Move tensors to the accelerator with `.to()`:

```python
import torch
import torch_fl

x = torch.randn(4, 4)  # CPU tensor
x_flagos = x.to("flagos")  # Move to flagos device 0
x_flagos_1 = x.to("flagos:1")  # Move to flagos device 1
```

Move tensors back to CPU:

```python
y = torch.randn(4, 4, device="flagos")
y_cpu = y.cpu()  # Move back to CPU
```

On NVIDIA Native Host, `copy_(..., non_blocking=True)` can enqueue a
transfer between a pinned CPU buffer and a FlagOS tensor on the current
FlagOS stream. Use matching shapes and dtypes and a dense memory layout.
Wait for the transfer before reading or modifying the host buffer. Submit
pinned host transfers outside CUDA Graph capture.

## Selecting a Device

Use `torch.flagos.device()` to set the current device context:

```python
import torch
import torch_fl

with torch.flagos.device(0):
    x = torch.randn(4, 4, device="flagos")  # Created on device 0

with torch.flagos.device(1):
    y = torch.randn(4, 4, device="flagos")  # Created on device 1
```

## Synchronization

Wait for all operations on the current device to complete:

```python
import torch
import torch_fl

x = torch.randn(1000, 1000, device="flagos")
y = x @ x  # Asynchronous operation
torch.flagos.synchronize()  # Wait for completion
```

## ACLGraph on Ascend

Use a non-default FlagOS stream to record a deterministic forward, then replay
the captured operations on that stream. Keep inputs at the same addresses and
use stream waits when passing inputs or outputs across streams.

```python
stream = torch.flagos.Stream()
inputs = torch.ones(1024, device="flagos:0")
stream.wait_stream(torch.flagos.current_stream())
graph = torch.flagos.ACLGraph()
result = graph.capture(lambda: (inputs + 1) * 2, stream=stream)
graph.replay()
graph.reset()
```

Reset waits for replay completion and releases capture-time intermediates. Run
warmups on the capture stream before capture. Captured operations must stay on
that device and stream. Blocking host transfers and generator-state operations
are unavailable during capture.

## CUDA Graphs on Native Host

On Hygon and other builds with native stream ownership,
`torch.flagos.default_stream(device)` returns a borrowed handle to the device's
default stream. Calling it inside a side-stream context leaves the current
stream unchanged. The handle supports `Tensor.record_stream`.

With CPU-only PyTorch, Hygon and MetaX expose `torch.flagos.CUDAGraph`
on ordinary and Native Host wheels. NVIDIA, T-Head and Moore Threads require
Native Host. Moore Threads uses MUSA Graphs.
Hygon records a HIPGraph through DTK and MetaX uses MACA. Run any lazy initialization before capture and keep
the graph's input tensors alive at their original addresses. Capture runs on
the current non-default FlagOS stream. Replay enqueues work on the current
stream of the capture device.

```python
import torch
import torch_fl

device = torch.device("flagos:0")
side = torch.Stream(device=device)
graph = torch.flagos.CUDAGraph()

with side:
    x = torch.arange(8, dtype=torch.float32).to(device)
    x.clone()  # Warm up operator and runtime resources.
    side.synchronize()
    y = graph.capture(x.clone)
    graph.replay()

graph.reset()  # Wait for replay and release the private graph allocations.
print(y.cpu())
```

CUDA graph capture is for deterministic GPU operations. Order cross-stream
inputs and outputs explicitly, and read the captured outputs after replay.
Serialize host calls to each graph. Captured allocations use a private pool
that is retained through executable teardown. Warm every Native Host
pointwise specialization before capturing it.

On Iluvatar the build checks the CoreX graph API by compiling and linking
against the chosen SDK, without opening a device. A missing ABI leaves graph
capture unavailable. Capture contiguous device-to-device copies on a
non-default stream; blocking transfers to or from the host are not supported
during capture. Order input changes before replay, even when replay itself
switches streams.

On Hygon and MetaX, Torch-FL also supplies the CUDA graph context
manager when PyTorch only provides placeholder bindings. The default
capture mode is global. Each graph owns its pool and uses a side stream.

```python
import torch
import torch_fl

x = torch.ones((16, 16), device="flagos:0")
x @ x  # Warm up before recording.
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    y = x @ x
x.fill_(2)
g.replay()
g.reset()
torch.testing.assert_close(y.cpu(), torch.full((16, 16), 64.0))
```

Keep host reads such as `.item()`, `.cpu()` and `torch.equal` outside
capture. A replay cannot update a Python scalar. Data-dependent output
sizes such as those from `nonzero` also require synchronization. The
context supports `global` and `thread_local` modes and rejects shared pools.

### C++ CUDA Graphs

NVIDIA and T-Head Native Host wheels include `torch_fl/include/flagos_cuda_graph.h`.
Include `<flagos_cuda_graph.h>` and link to `torch_fl/lib/libtorch_fl.so`.
After initializing Torch-FL and selecting a non-default FlagOS stream,
construct `c10::flagos::NativeCudaGraph`, submit the work on that stream,
and call `end_capture()` on the capture thread. `replay()` enqueues the graph
on the current stream of the capture device. `reset()` waits for replay
before releasing the executable and its private allocation pool.

## Device Queries

Check device availability and count:

```python
import torch
import torch_fl

# Check if any flagos devices are available
if torch.flagos.is_available():
    print(f"Found {torch.flagos.device_count()} device(s)")
    print(f"Current device: {torch.flagos.current_device()}")
else:
    print("No flagos devices available")
```

Query device properties:

```python
import torch
import torch_fl

if torch.flagos.is_available():
    props = torch.flagos.get_device_properties(0)
    print(f"Device name: {props.name}")
    print(f"Total memory: {props.total_memory / 1024**3:.2f} GB")
```

## Operator Routing

Operations on `flagos` tensors are routed to different kernel implementations depending on platform and configuration:

- **Portable compiler kernels**: FlagGems Triton kernels that work across platforms (when enabled)
- **Native vendor kernels**: Platform-specific optimized implementations (e.g., ACLNN for Ascend, mudnn for MUSA)
- **CPU fallback**: Operations without a device kernel fall back to CPU (documented per-platform; not all platforms use this)

The routing is transparent to your code. No changes are needed when switching between platforms or kernel sources.

## Next Steps

- Explore the [Compatibility Matrix](../reference/compatibility.md) to understand which features are validated for your platform
- Review platform-specific notes in your [installation guide](installation.md)
- Learn about distributed training in the [Distributed Guide](../architecture/distributed-flagcx.md)
- Profile your workload with the [Profiler Guide](../architecture/profiler.md)
