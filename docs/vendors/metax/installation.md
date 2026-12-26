# MetaX Installation Guide

## Overview

The ordinary MetaX wheel uses FlagGems on the MACA runtime. The optional native-host wheel uses the same `backends_metax.conf` name with measured routes staged at build time.

## Build and install the ordinary wheel

Use a clean checkout and Python 3.12 environment on a Linux x86-64 host with
the [MACA SDK](https://developer.metax-tech.com/softnova), a compatible driver,
a C++ compiler and the SDK environment initialized. The example uses the C550
CI layout with MACA 3.8.1.3. Check that `/dev/mxcd` is available on the test host.

### Prepare dependencies

Run these commands from the repository root on the builder and the target.
Use CPU PyTorch with its original `torch/lib` directory. If an old image linked
that directory to a vendor installation, create a fresh virtual environment
and reinstall CPU PyTorch there. Keep the SDK and Python ABI consistent.

```bash
python3.12 -m venv /tmp/torch-fl-metax
source /tmp/torch-fl-metax/bin/activate
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python -m pip install torch==2.10.0+cpu --index-url https://download.pytorch.org/whl/cpu
source .github/version-pins.env
python -m pip install --extra-index-url "$FLAGTREE_INDEX_URL_DEFAULT" \
  "flagtree===$FLAGTREE_VERSION_metax" "flag_gems==$FLAGGEMS_VERSION_DEFAULT" \
  "flagcx==$FLAGCX_VERSION_metax"
```

### Build and check the wheel

`setup.py` rejects `FLAGOS_VENDOR_TORCH_LIB`. The ordinary wheel does not
bundle a forked libtorch. Skip the legacy bundle and repackaging scripts.
The legacy bundler's `TORCH_FL_VENDOR_TORCH_VERSION` option supplies missing
version metadata for old images and is unnecessary for this build.

```bash
unset FLAGOS_VENDOR_TORCH_LIB
export FLAGOS_ACCELERATOR=metax MACA_PATH=/opt/maca MACA_HOME=/opt/maca
export FLAGOS_BUILD_VENDOR=OFF FLAGOS_BUILD_FLAGGEMS=1 FLAGOS_BUILD_FLAGGEMS_CPP=0
export CPATH="/opt/maca/tools/cu-bridge/include:/opt/maca/include:/opt/maca/include/mcr${CPATH:+:$CPATH}"
export LIBRARY_PATH="/opt/maca/lib:/opt/maca/tools/cu-bridge/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
python -m pip install setuptools wheel cmake ninja patchelf pyyaml packaging
python -m pip wheel . --no-build-isolation --no-deps -w dist
python scripts/tools/torch-fl-preflight --wheel dist/torch_fl-*.whl --check-build-env
```

### Install and configure the target

Transfer the verified wheel to an otherwise empty `dist/` on the target.
Use the environment prepared above and run smoke tests outside the checkout
to avoid importing the source tree.

```bash
python -m pip install --no-deps dist/torch_fl-*.whl
export LD_LIBRARY_PATH="/opt/maca/lib:/opt/maca/tools/cu-bridge/lib:/opt/mxdriver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="/opt/maca/lib/libmcruntime.so${LD_PRELOAD:+:$LD_PRELOAD}"
(cd /tmp && python -c "import torch_fl, torch; print(torch.rand(64, device='flagos').cpu().shape)")
```

Import `torch_fl` before `torch`. Preloading the MACA runtime exposes
`mcModuleLaunchKernel` to Triton launchers that otherwise fail at load time.
Set it before starting Python, including when invoking pytest.

## Verification

### Basic Device Check

```bash
python -c "
import torch_fl  # Import first
import torch

print(f'PyTorch version: {torch.__version__}')
print(f'torch.cuda devices (MetaX): {torch.cuda.device_count()}')
print(f'flagos devices: {torch.flagos.device_count()}')
print(f'flagos available: {torch.flagos.is_available()}')

# Basic computation
x = torch.randn(4, 4, device='flagos:0')
y = (x + x).sum()
print(f'Sample result: {y.cpu().item():.4f}')
"
```

Expected output shows `torch.cuda devices: N` and `flagos devices: N` (MetaX cards present as `torch.cuda` devices), and a floating-point result.

### Operator Validation

Run representative operator tests:

```bash
pytest \
  tests/integration/ops/test_abs_dispatch.py \
  tests/integration/ops/test_add_dispatch.py \
  tests/integration/ops/test_bmm_dispatch.py \
  tests/integration/ops/test_mm_dispatch.py \
  tests/integration/ops/test_softmax_dispatch.py \
  -m "not flaggems and not flaggems_python and not flaggems_cpp" \
  -v --tb=short
```

### Factory and Autograd

```bash
pytest tests/integration/test_factory_ops.py -v --tb=short
```

### Automatic Mixed Precision

Use the PyTorch AMP API with the `flagos` device name:

```python
import torch_fl  # Import first on MetaX.
import torch

model = torch.nn.Linear(8, 4).to("flagos")
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
scaler = torch.amp.GradScaler("flagos")
x = torch.randn(2, 8, device="flagos")
target = torch.randn(2, 4, device="flagos")

with torch.autocast("flagos", dtype=torch.float16):
    output = model(x)
    loss = torch.nn.functional.mse_loss(output, target)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

Run the ordinary wheel's AMP contract on the C550 with CPU fallback disabled.

```bash
FLAGOS_DISABLE_CPU_FALLBACK=1 python -m pytest tests/integration/test_amp_contract.py -m amp -v --tb=short
```

The MACA 3.8.1.3 run covers FP16 and BF16 autocast, convolution, the FP32
and promotion policies, GradScaler growth and overflow, and an optimizer
step. The ordinary wheel uses the FlagGems device copy kernel for BF16
casts and the published 2D convolution kernel for low-precision inputs.
The BCE adapter launches the FlagGems reduction and elementwise kernels
on PrivateUse1 tensors.

### Low-Precision Matrix Operations

The MetaX runtime provides software emulation for scalar FP8 and packed FP4 matrix
inputs. The supported dtypes are `float8_e4m3fn`, `float8_e5m2`,
`float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e8m0fnu`, and
`float4_e2m1fn_x2`. The shared device-side path decodes inputs to BF16 and uses
ordinary device GEMM for `mm`, `bmm`, and `addmm`, including `dtype` and `out`
variants and in-place `addmm_`. Without an explicit output dtype, results are BF16;
an explicit output dtype is preserved.

This support does not include block-scaled metadata formats such as MXFP4, NVFP4,
or block FP4, and `_scaled_mm`/`_scaled_grouped_mm` remain fail-closed because no
software kernel is provided for their scale metadata contract. Validate the path on
a C550 target with:

```bash
pytest tests/integration/ops/test_soft_lowp_gate_dispatch.py -m soft_lowp -v -s --tb=short
```

On the C550/MACA 3.8.0 environment used for this checkout, the complete marked suite
passed (`37 passed`), including all five FP8 formats, packed FP4, `mm`/`bmm`/`addmm`,
`dtype`/`out` variants, non-square packed layouts, in-place `addmm_`, and the fail-closed
scaled-mm check. Re-run the command above after changing the build or vendor runtime;
The recorded 37 passes came from the former boxing wheel.

The suite is measured with the tests' own 4x4 and `(2, 4, 4)` operands. A decoded BF16
pair is still handed to the route the conf names rather than computed in place, so an
operand that route cannot compile is reported instead of answered: FlagGems' MetaX `bmm`
requires `K >= 16`, and a `(2, 4, 4)` `bmm` reaches it whenever `bmm` is not routed to the
FlagGems C++ kernels (a wheel without `liboperators.so`, or `FLAGOS_BUILD_FLAGGEMS_CPP=0`).
The C++ kernel has the same minimum tile, so those operand sizes keep that limit either
way; they are outside what this path was measured on.

### torch.compile and FlagTree

The MetaX backend uses `torch.compile(backend="flagos")` with either the MetaX
Triton distribution or a MetaX-enabled [FlagTree](https://github.com/flagos-ai/FlagTree)
build. FlagTree installs the module named `triton`; `FLAGOS_USE_FLAGTREE=1`
asserts that this replacement is active rather than switching it at runtime.

Use the published FlagTree wheel installed above as the only provider of
`triton`. From a checkout with an in-place build, run the compile tests with

```bash
FLAGOS_USE_FLAGTREE=1 python -m pytest tests/integration/test_compile.py -v --tb=short
```

## FlagGems on MetaX

The ordinary wheel uses the FlagGems routes in `backends_metax.conf`.
An operator with no device route reaches `cpu_fallback`. The opt-in AOT wheel
stages its measured routes under the same config filename.

The `scaled_dot_product_attention` wrapper checks which inputs the FlagGems
kernel supports. Other inputs use the ATen composite on flagos tensors, and
the constituent operators follow their own routes.

FlagGems is a runtime dependency for the operators routed to it. A missing
FlagGems callable raises at dispatch.

Use the published FlagGems and FlagTree pair from the same checkout's
`.github/version-pins.env`. Import `torch_fl` before probing FlagGems so the
MetaX device is registered when Triton selects a driver.

### FlagGems Verification

Run SiLU and the scalar reduction with one shared FP32 input. Compare both
results with CPU PyTorch.

```bash
FLAGOS_LOG=dispatch python - <<'PY'
import torch_fl
import torch
from torch.nn.functional import silu

device = torch.device("flagos:0")
host = torch.arange(-512, 512, dtype=torch.float32, device="cpu") / 128
expected = silu(host)
actual = silu(host.to(device))
total = actual.sum()

assert actual.device == total.device == device
torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-6)
torch.testing.assert_close(total.cpu(), expected.sum(), rtol=1e-6, atol=1e-5)
print(f"SiLU sum matches the CPU reference ({total.item():.4f})")
PY
```

The CPU result for the chosen input provides the reference. Fresh random inputs
produce different sums. The dispatch log for `silu` shows the backend selected
by the config (`[flagos dispatch] silu -> flagos_python` on the ordinary MetaX
wheel).

Install the pinned FlagTree and FlagGems wheels before using the MetaX operator routes.

## Distributed (Experimental)

Multi-GPU distributed training routes through the NCCL-shaped `mccl` fallback. The routing exists architecturally (see `_VENDOR_PROFILES["metax"]` in `torch_fl/comm/process_group.py`), but collective-level validation is not covered in CI. Manual verification on MetaX hardware is required.

## Model Inference and Training (Manual)

MetaX carries FSDP2 and Qwen3 training parity work in repository history, but these tests are not part of the CI manifest. Model-level validation remains a manual exercise on MetaX hardware.

## fp32 Matmul Precision (TF32)

The ordinary MetaX wheel checks PyTorch's TF32 setting on each FP32
`mm`, `bmm` and `addmm` call. Matrix products composed from these operations,
including two-dimensional `matmul`, inherit the same policy. With TF32 disabled,
the published FlagGems kernels use FP32 dot products. With TF32 enabled and
mcBLAS linked, the bridge requests `MCBLAS_COMPUTE_32F_FAST_TF32` on the
current stream. The SDK chooses the kernel for each shape. This policy does
not cover Native Host builds or separate output overloads.

The CI image exports `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`. Compare both startup
settings in fresh processes using the same inputs.

```bash
for mode in 0 1; do
  TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=$mode python - <<'PYTHON'
import torch_fl
import torch

torch.manual_seed(0)
a, b = torch.randn(64, 128), torch.randn(128, 32)
got = torch.mm(a.to("flagos:0"), b.to("flagos:0")).cpu().double()
ref = torch.mm(a.double(), b.double())
print(torch.backends.cuda.matmul.allow_tf32, ((got - ref).norm() / ref.norm()).item())
PYTHON
done
```

With MACA 3.8.1.3 on a C550 the relative errors were 2.11e-7 for FP32
and 2.84e-4 for TF32. Both results have FP32 storage.

### Turning it off

Set the variable to `0` (or leave it unset) **before the process starts** — `0` is
the explicit-off spelling, and it is what cancels an inherited `1`. Unset and `0`
are numerically identical; a non-numeric value such as `false` or an empty string
raises a `UserWarning` and is treated as off.

```bash
TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 python your_script.py
```

For a process that cannot change its environment, the setting is reachable
in-process, and the legacy accessor is the one to use:

```python
torch.backends.cuda.matmul.allow_tf32 = False   # clean: no warning, both accessors stay readable
```

`torch.backends.cuda.matmul.fp32_precision = "ieee"` also takes effect, but it
moves the object to the new API alone, and reading `allow_tf32` afterwards then
raises `RuntimeError: ... mix of the legacy and new APIs to set the TF32 status
for cublas matmul`. Setting `allow_tf32` repairs that state, so it is the setter
to reach for if either API has already been touched.

`torch_fl`'s own CI pins `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0` in
`.github/configs/metax.yml` (`integration_environment`), so the MetaX
integration job measures fp32 rather than TF32.
`tests/integration/test_dtype_coverage.py` holds the resulting precision to 1e-5
relative, which fails if that pin is dropped. MetaX is the platform those two
cases were measured on. Ascend is the one backend that cannot meet the bound and
does not claim to — its cube takes HF32 by request, the switch the
`MM_RTOL`/`MM_ATOL` comment in `tests/integration/test_ops.py` and issue #409 are
about — so they are xfailed there. No other platform was measured; what the
cases rest on for them is their own code, not a routing table: the FlagGems
`mm`/`bmm` pass `allow_tf32=False` to `tl.dot` explicitly, and MUSA's `mudnn`
handle is refreshed from `at::globalContext().allowTF32CuBLAS()` on every call.

## Troubleshooting

### Triton launcher cannot resolve `mcModuleLaunchKernel`

Check that `/opt/maca/lib/libmcruntime.so` exists in the target environment
and repeat the runtime exports above before launching a fresh process.

### Runtime Error: `device count mismatch`

**Cause:** `torch.cuda.device_count()` and `torch.flagos.device_count()` differ, indicating the MACA runtime or driver is not correctly initialized.

**Fix:** Verify `/opt/maca` is present and accessible. Check `LD_LIBRARY_PATH` does not override MACA runtime paths.

### `import torch_fl` fails with configuration errors or missing libraries

Check the SDK library paths, the CPU PyTorch installation and the accelerator
recorded by wheel preflight. Rebuild from a clean checkout if they disagree.

### FlagGems: `ModuleNotFoundError: No module named 'flag_gems'`

The FlagGems Python dispatcher resolves the selected callable from the installed
`flag_gems` package. Install the package and the MetaX Triton provider described
in [FlagGems on MetaX](#flaggems-on-metax).

## Further Reading

- [Environment Variables](../../reference/environment-variables.md) — Complete runtime configuration reference
- [Testing Guide](../../development/testing.md) — Running local validation equivalent to CI
- [Distributed (FlagCX)](../../architecture/distributed-flagcx.md) — Multi-GPU communication architecture (NCCL-shaped fallback for MetaX)
