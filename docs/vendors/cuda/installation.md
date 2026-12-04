# NVIDIA CUDA Installation Guide

## Overview

The NVIDIA wheel uses FlagGems and the CUDA runtime. Operators outside the configured routes reach CPU fallback.

CI builds and tests the ordinary FlagGems-primary wheel on A100 runners.

## CI environment preparation

The lane uses the digest-pinned NVIDIA CI image in `.github/configs/nvidia.yml`.
For native-host integration builds, the setup hook checks for `cusolverDn.h`
and installs the cuSOLVER development package at the image's runtime version
if the header is missing.
It uses the [shared CI preparation](../../development/ci-controls.md#runtime-environment-preparation)
for fresh isolated venvs, compatible Python-package reuse, missing-package
installation, download-cache recovery and final environment reports.
`.github/requirements-nvidia.txt` retains CUDA's existing build-frontend
restrictions; other small components follow the common version ranges.
Python 3.12, CPU Torch 2.10, FlagTree and FlagGems pins, image-provided
CUDA libraries, native FlagGems selection and hardware test groups are retained.
No runtime-image migration or source-built Torch is introduced. FlagCX
installation and collective validation remain deferred.

## Prerequisites

- NVIDIA GPU with compute capability 7.0 or later (tested on RTX 2080 Ti, A100)
- NVIDIA driver 470.0 or later (tested with 550.163.01)
- CUDA 12.x toolkit (headers and `nvcc` required for build; runtime dependencies are bundled)
- Python 3.8 or later
- PyTorch 2.10.0 (CPU wheel; installed automatically from the build script)
- `cmake >= 3.18`, `ninja`, `patchelf` (for build)

## Installation

### From Source (Standard Build, FlagGems-primary)

Clone the repository and build with the CUDA accelerator:

```bash
git clone https://github.com/flagos-ai/PyTorch-Plugin-FL.git
cd PyTorch-Plugin-FL

# Install CPU PyTorch (if not already present)
pip install torch==2.10.0+cpu --index-url https://download.pytorch.org/whl/cpu

# Default build: FlagGems-primary, no boxing kernels, no vendor libtorch
FLAGOS_ACCELERATOR=cuda \
  pip install --no-build-isolation -vvv -e .
```

This build:
- Compiles FlagGems Python-dispatch integration by default (routing comes from `backends_nvidia.conf`)
- Compiles the CUDA device runtime (`csrc/runtime/accelerator/nvidia/`), which needs the CUDA toolkit but not a vendor torch package
- Compiles **no** CUDA boxing kernels and does **not** bundle `libtorch_cuda.so`; operations the conf does not route to FlagGems reach `cpu_fallback`
- Depends on no `nvidia-*-cu12` runtime wheels

### Migrating from a boxing wheel

Use the ordinary NVIDIA wheel and its shipped `backends_nvidia.conf`. Remove
`FLAGOS_BUILD_BOXING` and replace any `boxing` or `cuda` route values in custom
configs and per-operator overrides. The `cuda` accelerator identifier is still
accepted by `FLAGOS_ACCELERATOR`.

### With FlagGems C++ Dispatch (Optional)

To enable the C++ fast path for FlagGems Triton kernels:

```bash
FLAGOS_ACCELERATOR=cuda \
  FLAGOS_BUILD_FLAGGEMS_CPP=1 \
  FLAGGEMS_DIR=<path-to-FlagGems>/lib/cmake/FlagGems \
  pip install --no-build-isolation -vvv -e .
```

`FLAGGEMS_DIR` must point to the FlagGems CMake config directory containing `FlagGemsConfig.cmake` and `liboperators.so`. See [FlagGems integration](../flaggems/) for build details.

### Environment Variables

The following environment variables control runtime behavior:

- `CUDA_VISIBLE_DEVICES`: Control which GPUs are visible to the process

Whether the `flaggems_cpp`-marked tests are collected is not a variable: the
wheel records its kernel sets in `torch_fl/_build_config.py`, and the
integration conftest collects those tests exactly when `flaggems_cpp` is in that
record — see [Testing](../../development/testing.md).

### FlashAttention 3 inference

The NVIDIA Native Host wheel builds against CPU PyTorch. Native hosts run
published FlagGems kernels and use cuBLAS and cuBLASLt for matrix products,
including eligible FP32 and BF16 linear layers with vector bias, and cuSOLVER
for linear solves. The NVIDIA
cuDNN frontend package enables BF16 convolutions and fused attention for
supported dense inputs with multiple query positions. Builds with the cuDNN C++
frontend and runtime libraries can also run fused attention for single-query
decoding. Use the same CUDA runtime major version throughout the process.
`CUDNN_FRONTEND_INCLUDE_DIR`, `CUDNN_INCLUDE_DIR`, and `CUDNN_LIBRARY_DIR`
can point the build to those SDK components.

Builds that find `CUTLASS_INCLUDE_DIR` and cuRAND headers enable the CUDA reference's
memory-efficient attention algorithm for aligned wide BF16 heads. The kernel
is instantiated at build time from the published CUTLASS headers and the CPU
PyTorch wheel's attention template.

The generated NVIDIA configuration selects `scaled_dot_product_attention = nvidia`.
The fused SDK routes handle eligible BF16 inference. Other inputs use the SDPA
composite on the original FlagOS tensors. `FLAGOS_OP_scaled_dot_product_attention=flaggems`
selects the FlagGems SDPA implementation for its supported inputs. `FLAGOS_LOG=dispatch`
reports the selected SDPA implementation.

The Native Host build without vendor PyTorch kernels serves single-rank
collectives on local device buffers. Multi-rank FlagOS groups in this build
require FlagCX.

For eager training, the NVIDIA Native Host wheel routes tensor-source scatter
and gather through Thrust and CUB on the current FlagOS stream. Indexed max
uses tiled CUDA reduction for eligible FP32 tensors with an inner stride and
CUB for the other supported layouts. Deterministic FP32 training uses CUDA
kernels that follow PyTorch's reduction order on eligible LayerNorm, softmax,
sum, mean, L2 norm, and embedding backward inputs. The published FlagGems
kernels remain available through Native Host. These routes work with CPU
PyTorch and `FLAGOS_DISABLE_CPU_FALLBACK=1`.

An optional Hopper build compiles the published NVIDIA FlashAttention 3 v1.0.3
forward kernels and their CUTLASS headers. The generated host calls those
kernels with FlagOS tensor storage, its allocator and its current stream. The
wheel uses CPU PyTorch and links the CUDA runtime. The supported scope is
read-only FP16 and BF16 forward inference, including dense and packed
variable-length attention.

```bash
git clone --depth 1 --branch v1.0.3 --recurse-submodules \
  https://github.com/alihassanijr/flash_attn_3_nv.git
FLAGOS_ACCELERATOR=nvidia FLAGOS_BUILD_NATIVE_HOST=1 \
  FLAGOS_NVIDIA_FA3_SOURCE="$PWD/flash_attn_3_nv" \
  python -m build --wheel --no-isolation
```

The wheel supplies the `flash_attn_3_nv` Python forward API when Torch-FL
initializes under CPU PyTorch. Import PyTorch and Torch-FL before using that API
with tensors on `flagos`. On a stock CUDA PyTorch installation, the original
NVIDIA provider remains the CUDA reference.

With the bundled provider enabled, Torch-FL exposes the SDK runtime version as
`torch.version.cuda` for applications that use it as a capability probe. The
CPU PyTorch build still reports false for `torch._C._has_cuda`.

Generate a reference on Hopper in the CUDA PyTorch environment.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python tests/manual/test_nvidia_flash_attention_3.py /tmp/fa3-cuda.pt
```

Run the comparisons in the CPU PyTorch environment with the Torch-FL wheel.

```bash
FLAGOS_DISABLE_CPU_FALLBACK=1 FLAGOS_FA3_CUDA_REFERENCE=/tmp/fa3-cuda.pt \
  python -m pytest -q tests/manual/test_nvidia_flash_attention_3.py
```

## Verification

### Basic Device Check

```bash
python -c "
import torch_fl
import torch

print(f'PyTorch version: {torch.__version__}')
print(f'flagos devices: {torch.flagos.device_count()}')
print(f'flagos available: {torch.flagos.is_available()}')

# Basic computation
x = torch.randn(4, 4, device='flagos:0')
y = (x @ x).sum()
print(f'Sample result: {y.cpu().item():.4f}')
"
```

Expected output shows `flagos devices: N` (where N matches your GPU count) and a floating-point result.

### Operator Validation

Run the main operator test suite against the platform's routed operator path:

```bash
pytest tests/integration/ops/ \
  -m "main_ops and not flaggems_python and not flaggems_cpp" \
  -v --tb=short
```

### FlagGems Validation

Test the FlagGems runtime path (FlagGems-first routing comes from
`torch_fl/configs/backends_nvidia.conf`; no opt-in variable needed):

```bash
pytest tests/integration/ops/ \
  -m "flaggems and main_ops" \
  -v --tb=short
```

First run is slow — Triton compiles and autotunes every kernel. Subsequent runs reuse the cache.

### Factory Operations

Verify factory operations respect device placement:

```bash
pytest tests/integration/test_factory_ops.py -v --tb=short
```

### Distributed (Multi-GPU)

The CUDA wheel's base installation and functional CI do not require FlagCX.
Operators, compilation, single-device models, and multi-device placement tests
do not establish collective-communication support. The installed-wheel
preflight remains mandatory for the base requirements.

For FlagCX communication, explicitly select the CUDA wheel's `cuda-comm` extra
using the configured FlagOS NVIDIA package index. Its exact version follows
`FLAGCX_VERSION_cuda` in `.github/version-pins.env`; it requires a separately
verified matching toolkit and driver. Other vendors retain their existing
dependency declarations.

Functional CUDA CI defers FlagCX installation and collective validation.
Install the extra in a separately prepared CUDA 13.3 environment and run the
collective and distributed workloads to verify communication.

Verify collective communication and DDP gradient sync:

```bash
# Requires 2+ GPUs and FlagCX installed (optional; falls back to NCCL)
python tests/manual/test_flagos_dist_live.py --world-size 2
```

See [Distributed (FlagCX)](../../architecture/distributed-flagcx.md) for FlagCX installation and heterogeneous communication.

### Profiler

Verify profiler parity with torch.cuda:

```bash
pytest tests/integration/test_profiler_parity.py -v -m main_ops --tb=short
```

See [Profiler Architecture](../../architecture/profiler.md) for details on CUPTI integration and device event emission.

### Model Inference and Training

Run Qwen3-0.6B inference and training (requires model weights):

```bash
# Inference
pytest tests/integration/test_qwen3_infer.py \
  --model <model-path> -v --tb=short

# Training
pytest tests/integration/test_qwen3_train.py \
  --model <model-path> -v --tb=short
```

### torch.compile (Experimental)

The CUDA backend registers flagos as a first-class inductor GPU device. Basic verification:

```bash
python -c "
import torch
import torch_fl

@torch.compile
def f(x):
    return torch.nn.functional.gelu(x) + x

x = torch.randn(256, 256, device='flagos:0')
y = f(x)
print(f'Compiled result shape: {y.shape}')
"
```

See [torch.compile Integration](../../architecture/torch-compile-integration.md) for implementation details. This path is not exercised in CI.

## Troubleshooting

### Import Error: `Cannot initialize CUDA without ATen_cuda library`

**Cause:** `libtorch_cuda.so` was not preloaded before `import torch`, so PyTorch's CUDAHooks cached the stub implementation.

**Fix:** Ensure `import torch_fl` occurs before any torch import in your script. The torch_fl import hook preloads the bundled CUDA assets.

### Runtime Error: `CUDA error: invalid device ordinal`

**Cause:** `device="flagos:N"` index exceeds available GPU count, or `CUDA_VISIBLE_DEVICES` restricts visibility.

**Fix:** Check `torch.flagos.device_count()` and ensure the device index is in range.

### Symbol Version Mismatch

**Cause:** PyTorch CPU wheel version does not match the bundled `libtorch_cuda.so` version.

**Fix:** The build script pins torch 2.10.0+cpu and bundles matching CUDA assets. If you manually installed a different torch version, rebuild torch_fl or reinstall `torch==2.10.0+cpu`.

### FlagGems Import Error

**Cause:** `flag_gems` package not installed, or `FLAGGEMS_DIR` pointed to an incompatible build.

**Fix:** Install FlagGems from PyPI (`pip install flag_gems`) or build from source matching your CUDA version. See [FlagGems Integration](../flaggems/).

### nvidia-smi Shows GPUs, but `torch.flagos.device_count()` Returns 0

**Cause:** CUDA runtime initialization failed, often due to driver/runtime version skew.

**Fix:** Check `nvidia-smi` output for driver version and ensure CUDA runtime dependencies match. Reinstall `nvidia-*-cu12` packages if needed.

## Further Reading

- [External libtorch_cuda.so: Measured Validation](external-libtorch-cuda.md) — Deep dive into the CPU torch + external CUDA dispatcher architecture
- [torch.compile Integration](../../architecture/torch-compile-integration.md) — Inductor GPU device registration and compilation workflow
- [Distributed (FlagCX)](../../architecture/distributed-flagcx.md) — Multi-GPU collectives, DDP, and heterogeneous communication
- [Profiler Architecture](../../architecture/profiler.md) — CUPTI integration and device event emission
- [Environment Variables](../../reference/environment-variables.md) — Complete runtime configuration reference
- [Testing Guide](../../development/testing.md) — Running the full test suite and CI-equivalent validation
