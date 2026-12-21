# NVIDIA CUDA Installation Guide

## Overview

The NVIDIA wheel uses FlagGems and the CUDA runtime. Operators outside the configured routes reach CPU fallback.

**Status:** Stable. CI builds and validates the **default** wheel — FlagGems-primary, no boxing kernels, no bundled `libtorch_cuda.so` — running the FlagGems operator suite, factory ops, profiler parity, and Qwen3-0.6B inference/training on 8-GPU A100 runners. The boxing build is not on the CUDA lane.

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

### FlashAttention for PyTorch SDPA and explicit FA3 calls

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

#### PyTorch 2.10 SDPA

On Hopper, set `FLAGOS_NVIDIA_FA2_PYTORCH_SOURCE` to a PyTorch v2.10.0
source checkout when building Native Host. Initialize its
`third_party/flash-attention` and `third_party/cutlass` submodules.
The build checks the PyTorch host source and FlashAttention kernel digests.
It uses CPU PyTorch and the CUDA SDK. The kernels run on the current FlagOS
stream. The optional FA2 and FA3 builds can be enabled together.

```bash
export FLAGOS_NVIDIA_FA2_PYTORCH_SOURCE=/path/to/pytorch
export CPATH="/usr/local/cuda/include${CPATH:+:$CPATH}"
FLAGOS_ACCELERATOR=nvidia FLAGOS_BUILD_NATIVE_HOST=1 FLAGOS_BUILD_VENDOR=0 \
  python -m build --wheel --no-isolation
```

The NVIDIA SDPA route accepts dense BF16 inputs with head width 64 or 128,
unit last stride, matching batch and head counts, zero dropout, no mask
and no GQA expansion. Causal calls require equal query and key lengths.
Other cases retain existing dispatch. Use `FLAGOS_LOG=dispatch` to check
for `scaled_dot_product_attention -> nvidia (FA2)`. Match the PyTorch
deterministic algorithms setting when comparing backward results.

Run the first command in the CUDA PyTorch environment on H100 and the
second in the CPU PyTorch environment on the same GPU. The reference
contains digests of the outputs and gradients, plus 100 AdamW updates.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python tests/manual/test_nvidia_flash_sdpa.py --reference sdpa.json
FLAGOS_DISABLE_CPU_FALLBACK=1 python tests/manual/test_nvidia_flash_sdpa.py --check sdpa.json
```

#### Explicit FlashAttention 3

An optional Hopper build compiles the published NVIDIA FlashAttention 3 v1.0.3
kernels and their CUTLASS headers. The generated host calls those kernels with
FlagOS tensor storage, its allocator and its current stream. The wheel uses CPU
PyTorch and links the CUDA runtime. Supported training and inference cover
deterministic dense and packed variable-length attention for FP16 and BF16 with
equal Q/K/V width and head dimensions 64, 96, 128, 192, and 256.

Set `FLASH_ATTENTION_DETERMINISTIC=1` before importing the bundled provider
to force deterministic FA3 backward. By default the caller controls this
setting. For a matched comparison, pass `deterministic=True` to the CUDA
reference too. The upstream v1.0.3 interface ignores this environment
variable. For applications that omit the argument, generate an isolated
copy of the reference package from the installed CUDA wheel as follows.

```bash
export REF_ROOT="$(mktemp -d)"
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python - <<'PY'
import os
import shutil
from importlib.util import find_spec
from pathlib import Path
from scripts.codegen.codegen_nvidia_fa3 import deterministic_interface

source = Path(find_spec("flash_attn_3_nv").origin).parent
target = Path(os.environ["REF_ROOT"]) / source.name
interface = deterministic_interface(source)
shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
(target / "flash_attn_interface.py").write_text(interface)
PY
```

Add `$REF_ROOT` to the front of `PYTHONPATH` only for the CUDA reference
process. Set the same environment variable for both runs. This controls
FA3 backward only. Verify end-to-end reproducibility separately.

For eager workloads, `FLAGOS_ALIAS_CUDA_FACTORIES=1` limits CUDA alias
handling to PyTorch's device constructors, public `*_like` factories,
tensor `new_*` factories and `Tensor.to`. This avoids a Python mode on every
operation. It changes the identity of these functions and misses previously
captured references and other APIs accepting a CUDA device. Keep the
default mode for applications that rely on those calls or graph tracing.

For the frozen video encoder, set `FLAGOS_NVIDIA_CUDNN_CONV3D=1` at build
time with `CUDNN_INCLUDE_DIR` and `CUDNN_LIBRARY_DIR` pointing to the cuDNN
headers and libraries. This enables BF16 2D and 3D convolution under
`no_grad` for ungrouped, non-transposed inputs. Set `CUTLASS_PATH` to the
CUTLASS source root to enable the existing wide-head attention kernel.
At runtime `FLAGOS_NVIDIA_NATIVE_RUNTIME=1` with CUDA aliases redirects CUDA
autocast and generators to PrivateUse1. It also enables device-aware checkpoint
staging and reuses the active CUDA driver for Triton compilation.

The Native Host build imports the extension during packaging.
When the cuDNN directory is not in the default linker search path, keep it
discoverable before the build and at runtime. With `CUDNN_LIBRARY_DIR` set, run
`export LD_LIBRARY_PATH="${CUDNN_LIBRARY_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"`.

Use the pinned v1.0.3 source checkout.

```bash
git clone --depth 1 --branch v1.0.3 --recurse-submodules \
  https://github.com/alihassanijr/flash_attn_3_nv.git
FLAGOS_ACCELERATOR=nvidia FLAGOS_BUILD_NATIVE_HOST=1 \
  FLAGOS_NVIDIA_FA3_SOURCE="$PWD/flash_attn_3_nv" \
  python -m build --wheel --no-isolation
```

The wheel registers `torch.ops.torch_fl_fa3` for explicit FA3 calls independently
of SDPA dispatch. It exposes the `flash_attn_3_nv`
Python API when Torch-FL initializes under CPU PyTorch. Import PyTorch
and Torch-FL before using that API with tensors on `flagos`. On a stock CUDA
PyTorch installation, the original NVIDIA provider remains the CUDA reference.

With the bundled provider enabled, Torch-FL exposes the SDK runtime version as
`torch.version.cuda` for applications that use it as a capability probe. The
CPU PyTorch build still reports false for `torch._C._has_cuda`.

Regenerate the test reference on Hopper in the CUDA PyTorch environment.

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

The CUDA setup hook only provisions FlagCX when
`TORCH_FL_CUDA_FLAGCX_WHEEL=1` is explicitly set in a prepared CUDA 13.3
environment. It does not copy an image's FlagCX package into functional CI.
Installing the extra or enabling provisioning alone is not communication
acceptance: run the collective and distributed workloads separately.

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
