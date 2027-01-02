---
name: cuda-compat-vendor
description: >
  Determine which Torch-FL runtime, compiler and operator paths a vendor
  with a CUDA-compatible SDK can reuse. Use for ABI and build selection.
---

# Qualify a CUDA-compatible vendor

Start with [accelerator intake](../accelerator-bringup/SKILL.md). Record the
device, driver, SDK, Python ABI, PyTorch build and published compiler wheels.
Keep three compatibility decisions separate.

## Runtime

Check headers **and** linked symbols for allocation, pointer attributes,
asynchronous copies, streams and events. Compile a small test against the
actual SDK on the target. Check visibility and stream ordering on a device.
A successful compile with renamed APIs alone gives no CUDA ABI guarantee.

Inspect `cmake/flagos_platforms.json` for `runtime_dir`, build language, SDK
variant, kernel defaults, registration and packaged libraries. Hygon and
T-Head reuse the NVIDIA runtime sources. MetaX has a separate runtime.
Biren uses its own SUPA runtime. Follow [runtime tests](../runtime-bringup/SKILL.md)
before claiming compatibility.

## Compiler and kernels

Check the selected vendor in the published FlagTree and FlagGems wheels
pinned by the project. Test an isolated operation on PrivateUse1 storage
and the current stream. If this stack is missing, use a verified vendor
library through [native codegen](../native-op-backend/SKILL.md) or leave the
operation at `none`. Do not install a second torch or preload a vendor
operator library to borrow CUDA kernels. The boxing route has been removed.

## Packaging and acceptance

Respect `vendor_torch_libraries` and the platform's dependency contract.
Only bundle libraries required by that platform. Where vendor torch
provides libraries, record its verified version for release preflight.
Check a clean wheel import without unrelated SDK paths. Exercise both an
enabled kernel and a missing route. Confirm dispatch, completed output,
dtype, device, numerical comparison and gradients as applicable.

Use [shared operator integration](../cuda-op-integration/SKILL.md) and
[pre-PR checks](../pre-pr-checks/SKILL.md) for the remaining gates.
