---
name: runtime-bringup
description: >
  Implement or audit the Torch-FL device runtime, allocator, stream ownership
  and transfer contract for a new accelerator. Use before generating operators.
---

# Device runtime bringup (torch_fl new accelerator)

## What this achieves and what it deliberately does not

This skill brings a chip from "torch_fl has never heard of it" to "torch_fl can
allocate a tensor on it, copy H2D/D2H, and synchronize streams and events" —
**with zero operators registered**. That intermediate state is real, testable,
and the correct place to stop.

Start with [accelerator intake](../accelerator-bringup/SKILL.md). Keep the
PyTorch minor version fixed. Test the runtime without optional kernels when
the build supports this. Then repeat the checks with the vendor wheel.

## Derive the contract from the selected revision

Read `csrc/include/flagos.h` and
`csrc/runtime/allocator/device_memory_interface.h`. Compare declarations by
name and signature with the runtime exports and allocator overrides. At the
Biren bring-up there were 31 functions returning `Error_t`, two returning
`Stream_t` and ten pure allocator methods. A count alone misses swapped or
missing symbols. Document unsupported optional calls explicitly.

## Choose a runtime reference

Pick the closest existing vendor and read all three of its files end to end
before writing anything. The choice matters more than it looks:

| If the SDK … | Read | Because |
|---|---|---|
| provides the runtime ABI used by an existing backend | check the platform's `runtime_dir` and its link requirements | Hygon reuses the NVIDIA runtime with an ABI shim |
| is CUDA-shaped but renamed (`xxxMalloc`, `xxxStream_t`) | `accelerator/mthreads/*.cc` | a mechanical 1:1 port of the CUDA sources onto a renamed C API |
| is a different model entirely (two-stage, context objects) | `accelerator/ascend/*.cc` + `accelerator/enflame/*.cc` | shows how to keep a shared default stream and drain it before host-visible memcpy |
| has no stream concept | `accelerator/bpu/*.cc` | the degenerate case: streams emulated, `Event*` mostly no-ops |

For SUPA, see `accelerator/biren/` for an independent runtime with a
CUDA-shaped API, its own compiler and a vendor BLAS implementation.

## Map the runtime functions

`device.cc` (5): `GetDeviceCount`, `GetDevice`, `SetDevice`,
`DeviceGetStreamPriorityRange`, `DeviceSynchronize`

`memory.cc` implements allocation, host pinning, `Memcpy`, `MemcpyAsync`,
`MemcpyPeer`, pointer attributes and synchronous and asynchronous memset.
`Borrow` lets BPU adopt caller-owned memory. Return `ErrorNotSupported`
where the SDK cannot provide that contract.

`stream.cc` implements stream creation, priority, querying, destruction,
synchronization and waits, event creation, recording, queries, elapsed time,
synchronization and destruction. Wire `GetDefaultStreamForDevice`,
`GetCurrentStreamForDevice` and `SetCurrentStreamForDevice` into the guard.
Test thread-local selection, device restoration and error handling.

### Error mapping

Map `Success`, `ErrorUnknown`, `ErrorNotReady`, `ErrorInvalidDevice`,
`ErrorMemoryAllocation` and `ErrorNotSupported`. Pay particular attention
to two statuses.

- **`ErrorNotReady`** — `StreamQuery` and `EventQuery` MUST return this (not an
  error) for "still running". The caching allocator's block-reuse path treats
  `ErrorNotReady` as "not safe to reuse yet" and anything else as a hard failure,
  so collapsing it either deadlocks or corrupts.
- **`ErrorMemoryAllocation`** — OOM must be distinguishable, or torch's
  retry-after-`empty_cache` path never triggers and users get a crash where they
  should get a shrunk workspace.

### `PointerGetAttributes` is not optional

It fills `MemoryType` (`Unmanaged`/`Host`/`Device`) plus device index. `copy_`
uses it to decide whether a pointer needs a device copy or a plain `memcpy`. If
the SDK has no equivalent query, track allocations in a side table in `memory.cc`
rather than returning a fixed `MemoryTypeDevice` — a wrong answer here shows up
much later as a wrong-results bug in `.cpu()`, not as a runtime error.

### The async-dispatch memcpy hazard

If operators on this chip dispatch asynchronously on a shared default stream,
`Memcpy` (the synchronous one) must **drain that stream first**, or `.cpu()`
races the kernel that produces the data. Ascend hit this and solved it in
`accelerator/ascend/acl_stream.h` + a drain at the top of `memory.cc`. Read that
before writing `Memcpy`; the failure is nondeterministic and looks like a kernel
bug.

## Implement the allocator backend

Create `csrc/runtime/allocator/backends/<vendor>_memory.h` implementing
`DeviceMemoryInterface`: `device_malloc`, `device_free`, `get_device_index`,
`set_device`, `get_memory_info`, `event_create`, `event_destroy`, `event_record`,
`event_query`, `memcpy`.

These mostly forward to the C functions from step 2. Two decisions are real:

**`get_memory_info(free, total)`** — if the SDK cannot report free bytes, do not
invent a number. Report total and a conservative free; `torch.<device>.mem_get_info`
and OOM-retry logic read this.

**`provides_caching()`** — the escape hatch. Return `true` only if the platform
ships a mature caching allocator that does **not** claim the PrivateUse1
allocator slot torch_fl registers. Getting this wrong is a known trap:

- DCU returns `true` and delegates through the device-generic registry (c10::hip
  underneath, no c10::cuda symbols) — see `backends/hygon_memory.h`.
- MUSA deliberately returns `false` even though a `MUSACachingAllocator` exists,
  because it claims the same PrivateUse1 slot flagos registers — see the comment
  at `caching_device_allocator.cc`.

**Default to `false`** for a new chip. The built-in block pool works, and you can
delegate later once the vendor allocator's slot behaviour is understood.

## Wire the build

1. Declare the platform in `cmake/flagos_platforms.json`. Check runtime_dir,
   project languages, use_macro, kernel defaults, pins and registration groups.
   Follow `cmake/FlagosPlatforms.cmake` and the consuming CMake targets before
   adding a platform branch. Gate headers, libraries and device compilation
   by the selected runtime and enabled kernel sets.
2. Resolve SDK paths and wheel metadata in `setup.py`. Configure the runtime
   target in `csrc/runtime/accelerator/CMakeLists.txt`. Verify configuration
   fails clearly for missing required SDK components. A runtime-only build
   should not require the operator library or device compiler.
3. Select the allocator backend in `caching_device_allocator.cc`. Check the
   default CUDA includes, guard, hooks, Python bindings and pinned-memory
   detection. Verify that a different platform builds without this SDK.

## Test the installed runtime

Follow the [wheel checks](../accelerator-bringup/SKILL.md) before installation.
Compare exports of the built runtime with the header, then exercise behavior
from outside the source tree.
Run this smoke test before relying on numerical kernels.

```python
import torch, torch_fl
assert torch.flagos.device_count() > 0
x = torch.empty(4, 4, device="flagos")          # Malloc
h = torch.arange(16, dtype=torch.float32).reshape(4, 4)
d = h.to("flagos")                              # Memcpy H2D
assert torch.equal(d.cpu(), h)                  # Memcpy D2H
s = torch.flagos.Stream(); e = torch.flagos.Event(enable_timing=True)
with torch.flagos.stream(s):
    y = torch.empty(1 << 20, device="flagos")
e.record(s); s.synchronize(); e.synchronize()
assert e.query()
del x, d, y
torch.flagos.empty_cache()                      # block pool churn
print(torch.flagos.memory_allocated(), torch.flagos.max_memory_allocated())
```

Reuse the device, transfer, allocator and stream suites under
`tests/integration/common/`. Cover invalid devices, empty and broadcast
copies, dtype changes, noncontiguous layouts, pinned memory and two-way
peer copies where hardware permits. Leave multi-device behavior unverified
on single-card machines.

Record a consumer stream, queue subsequent work, release storage, then
force allocator churn. Check the data in both release orders and verify
reuse after completion. Copy a known pattern for exact comparison so
matrix rounding cannot mask a lifetime failure. Exercise pool wraparound
for borrowed queues. For owned queues, test destruction before storage
release and final use. Restore the original stream on exit.

Hand off the SDK evidence and the first failing case to
[accelerator bring-up](../accelerator-bringup/SKILL.md).
