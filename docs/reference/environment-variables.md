# Environment Variables

torch_fl's environment surface has one namespace of its own — `FLAGOS_*` — and
reads a second set belonging to other projects. This document covers both, and
is the reference the code is checked against: every owned name in the tables
below is declared in `torch_fl/_env.py`'s `VARIABLES` registry, and
`tests/unit/test_env_registry.py` fails if the two ever disagree.

Names owned by someone else (torch, FlagGems, FlagCX, tilelang, the vendor SDKs)
are listed in [Interoperability variables](#interoperability-variables). They are
never renamed here — renaming one would be renaming it in the other project.

Nothing in this document is required to run a wheel. A wheel routes, compiles and
runs with an empty environment; the variables here select a different build, an
override for measurement, or a diagnostic.

## How a value is read

Every owned variable is read through `torch_fl/_env.py`, so the rules are stated
once instead of being re-invented per call site.

**Booleans.** `1`, `true`, `on` and `yes` are **on**; `0`, `false`, `off` and `no`
are **off**; anything else is not a boolean at all — torch_fl prints one
`[flagos]` line to stderr and uses the variable's default rather than treating
the value as truthy. Matching is case-insensitive.

| Value | Meaning |
|-------|---------|
| `1`, `true`, `on`, `yes` (any case) | on |
| `0`, `false`, `off`, `no` (any case) | off |
| unset, or empty (see below) | the default in the table below |
| anything else (`FLAGOS_ALIAS_CUDA=2`) | warns once, then the default |

**Empty means unset.** `FLAGOS_LOG=${EXTRA_LOG}` with `EXTRA_LOG` unset is the
same as not exporting `FLAGOS_LOG` at all, so shell idioms do not accidentally
override a default. An empty value is the default, not "off": a switch that
defaults on, such as `FLAGOS_ALIAS_CUDA`, stays on when set to `""`.

**Enums.** A switch naming a mode rather than a boolean (`FLAGOS_FORCE_BACKEND`)
reports the alternatives and uses the default when given a value outside them.

**Unknown names.** `import torch_fl` scans `os.environ` once and warns about any
`FLAGOS_*` name that is neither declared below nor part of the dynamic
`FLAGOS_OP_<op>` family — a misspelled `FLAGOS_LOG_DISPACH` would otherwise be
read by nobody and simply do nothing. Retired names are exempt: they are inert by
design, so a stale export stays silent.

## Owned variables

### Build selection

Which kernel sets are compiled into the wheel. They are inputs to `setup.py` and
the CMake build only; nothing at run time reads them. Which chip they apply to is
`FLAGOS_ACCELERATOR`'s job alone — there are no per-chip switches.

The wheel records what it was built with in `torch_fl/_build_config.py`
(`ACCELERATOR` and `KERNELS`), and that record is what every run-time reader
consults, so a stale export cannot make a wheel describe itself wrongly.

| Variable | Scope | Default | Purpose |
|----------|-------|---------|---------|
| `FLAGOS_ACCELERATOR` | Build | `cuda` | Hardware platform the wheel is built for: `cuda`, `ppu`, `metax`, `ascend`, `tsingmicro`, `dcu`, `gcu`, `musa`, or `bpu`. Read by `setup.py` alone — the wheel records it in `_build_config.py`, and that record, not a re-export, is what every run-time reader consults |
| `FLAGOS_BUILD_VENDOR` | Build | `ON`, `OFF` on `metax` | Compile the accelerator vendor's native kernels (a no-op where the vendor ships none: `cuda`, `dcu`, `ppu`, `bpu`). TsingMicro builds its host-draw RNG kernels here and pins the switch `ON`: `register.cc` claims those symbols unconditionally. MetaX defaults `OFF` because its native path is retired — that platform's accelerated ops are its FlagGems routes, with the rest on `cpu_fallback` |
| `FLAGOS_BUILD_FLAGGEMS` | Build | `ON`, `OFF` on `bpu` | Compile the FlagGems Python kernel wrappers (calls into Python, no C++ linking). Set `OFF` for a runtime-only build with no FlagGems routes (`bpu`) |
| `FLAGOS_BUILD_NATIVE_HOST` | Build | `OFF` | Generate and compile FlagGems host source into a supported CPU-Torch wheel. Requires published FlagGems and compiler wheels, Cython and the platform SDK at build time. FlagGems C++ and TileOPs must be disabled. The wheel records this choice as `NATIVE_HOSTS` |
| `FLAGOS_BUILD_NATIVE_HOST_STRICT_ROUTES` | Build | `ON` for Native Host builds | Reject numerical CPU fallback at import. Set `0` to keep the default platform fallback for uncovered operations while using the packaged hosts on accelerated routes. `FLAGOS_DISABLE_CPU_FALLBACK=1` still enforces a strict run. |
| `FLAGOS_NVIDIA_FA3_SOURCE` | Build | Unset | Source checkout of the published NVIDIA FlashAttention 3 v1.0.3 provider and its CUTLASS submodule for a Hopper Native Host wheel |
| `FLAGOS_NATIVE_HOST_DEVICE_BUNDLE` | Build | Unset | A directory of precompiled device binaries and launch metadata to stage into the Native Host wheel |
| `FLAGOS_BUILD_BOXING` | Build | `OFF` | Retired. Enabling this setting raises a build error. Use the platform's ordinary wheel |
| `FLAGOS_BUILD_FLAGGEMS_CPP` | Build | `ON` on `cuda`, off elsewhere | Compile the FlagGems C++ wrapper, which links `liboperators.so`. Defaults `OFF` outside `cuda` because that library has to be built for the vendor's own toolkit and pointed at with `FLAGGEMS_DIR`; a build with one may turn this `ON` explicitly (MetaX's MACA build is the case). Pinned `OFF` for `dcu`, `musa` and `bpu`, where no such library exists at all; `tsingmicro` defaults `OFF` for the same reason and does not pin it |
| `FLAGOS_BUILD_TILEOPS` | Build | `ON` on `cuda`, `OFF` elsewhere | Compile the TileOps kernel wrappers |
| `FLAGOS_BUILD_JOBS` | Build | System CPU count | Parallel jobs for the CMake build. `MAX_JOBS` and `CMAKE_BUILD_PARALLEL_LEVEL` are honoured as lower-priority fallbacks |
| `FLAGOS_WHEEL_LOCAL` | Build | The platform's `wheel_local` from `cmake/flagos_platforms.json` | Local version label for the wheel — the SDK it was built against, spelled as the vendor's own wheels spell it (`2.10.0+cuda13.3`, `2.10.0+dtk2604`, `2.10.0+musa5.2.0`). It names the build variant, not the publishing target: each platform publishes to exactly one lane, so the lane is implied and is not in the filename. A vendor with more than one SDK would otherwise produce two incompatible wheels under one name. Overriding it is for a dev build that must pin something else; the release artifacts take the table's value, so the name is a property of the platform rather than of the build script |
| `FLAGOS_WHEEL_PRERELEASE` | Build | Unset | PEP 440 pre-release suffix for the wheel version (`rc1`, `a1`, `b1`), for cutting a release candidate. The release workflow sets it from the tag, so `v2.10.0rc1` produces `torch_fl-2.10.0rc1+cuda13.3`; PEP 440 sorts that below `2.10.0`, so `pip install torch_fl==2.10.0` does not pick the candidate up. Anything that is not a pre-release suffix is refused rather than guessed at |
| `FLAGOS_SKIP_CUDA_ASSETS` | Build | `0` (off) | Do not bundle an external `libtorch_cuda.so` into the wheel, for in-tree builds. The build-time counterpart of `FLAGOS_DISABLE_CUDA_ASSETS` |
| `FLAGOS_CUDA_ASSETS_DIR` | Build | `.libtorch_cuda_assets` | Directory the external `libtorch_cuda.so` is copied from when bundling. A missing directory downgrades to a warning: the wheel then needs a runtime-supplied `libtorch_cuda.so` |
| `FLAGOS_PPU_MKL_DIR` | Build | `/usr/local/lib` | Directory the PPU libtorch bundling script takes MKL from |
| `FLAGOS_DCU_VENDOR_CORE` | Build & Runtime | `0` (off) | Use DTK's forked core libraries instead of the official PyTorch core. Must match at build and import time. See [DCU without DTK's core libraries](../vendors/dcu/vendor-free-core-libs.md) |

`setup.py` forces a per-accelerator value for the six `FLAGOS_BUILD_*` switches
in the rows above. An explicit environment value that contradicts a forced one is
rejected with an error naming both, rather than letting whichever `-D` CMake saw
last win.

### Operator routing

Which backend implementation (vendor native, FlagGems C++, FlagGems
Python, TileOps) each operator dispatches to. Routing is stated per op in a
single generated `backends_<platform>.conf`, so a wheel's default routing follows
from what was compiled in; the variables below override or widen that table.

| Variable | Scope | Default | Purpose |
|----------|-------|---------|---------|
| `FLAGOS_BACKEND_CONFIG` | Runtime | No default | Absolute path to a `backends_*.conf` file; overrides the conf torch_fl selects from the build record. For testing and debugging only — the wheel's own selection is not written here, and is reported by `torch_fl.backend_config_path()` |
| `FLAGOS_OP_<name>` | Runtime | No default | Per-operator backend override (e.g. `FLAGOS_OP_add__Tensor=cuda`); replace `.` with `__` in op names |
| `FLAGOS_FORCE_BACKEND` | Runtime | No default (off) | Repin every op onto one backend family for A/B measurement: `flaggems`, `vendor`, or `tileops`. An op the target does not implement is reported on stderr and left on its configured backend; an op it does implement but this wheel did not compile raises rather than falling back. The `tileops` mode repins the ops the conf annotates `# tileops` and additionally needs the `tileops` package, a provider target for the actual device and a `FLAGOS_BUILD_TILEOPS=ON` build |
| `FLAGOS_NATIVE_HOST_REQUIRE_DEVICE_ARTIFACTS` | Runtime | `OFF` | Require packaged Native Host device kernels. A missing specialization fails before any runtime device code generation |
| `FLAGOS_DISABLE_FLAGGEMS_PY` | Runtime | `0` (off) | Leave the FlagGems Python layer unregistered (C++ stub-only mode) |
| `FLAGOS_STARTUP_PROFILE` | Runtime | `full` | `full` activates framework compatibility hooks during import; `minimal` leaves those hooks for explicit activation. FlagTree, FlagGems, and FlagCX remain required in both profiles |

`FLAGOS_FORCE_BACKEND` is a single enum rather than the three switches it
replaced (`ALL_USE_FLAGGEMS`, `ALL_USE_VENDOR`, `FLAGOS_USE_TILEOPS`), so "two at
once" is unrepresentable instead of having to be detected and rejected at run
time. An unset value means "leave the conf's routing alone" — the default.

`FLAGOS_BACKEND_CONFIG` is the one documented escape hatch for testing. It holds
only what you export: the wheel never writes its own choice there, so reading the
variable answers "did the user override the conf?", and
`torch_fl.backend_config_path()` answers "which conf is in use?" in the order the
routing table reads them (override, then the build record's default).

### Runtime diagnostics

Logging and tracing. None of these changes routing.

| Variable | Scope | Default | Purpose |
|----------|-------|---------|---------|
| `FLAGOS_LOG` | Runtime | No default (all off) | Comma-separated stderr diagnostics: `dispatch` (backend chosen per operator), `fallback` (each `cpu_fallback` dispatch), `op_cache` (Ascend operator-cache hit/miss statistics). An entry naming none of the three is reported once per process rather than silently ignored |
| `FLAGOS_ROUTE_STATS` | Runtime | `0` (off) | Count host returns and errors in the shared dispatcher and boxed CPU fallback. Set before import. Read with `torch.ops.flagos.route_stats()` or take and clear the process-wide snapshot with `torch.ops.flagos.route_stats(True)`. |
| `FLAGOS_TRACE` | Runtime | `0` (off) | Verbose logging in the device profiler shim compiled into this build. One switch covers every accelerator: exactly one device tracer is compiled per build, so the name is never ambiguous |
| `FLAGOS_TRACER_LIBRARY` | Runtime | Auto-discovered | Override the tracer library the profiler shim `dlopen`s, when the default path does not match the installed driver |

Counters group completed calls by operator overload, requested backend, effective
backend, final selection reason and outcome, separated by `|`. A blocked call
has no effective backend (`none`). The boxed catch-all reports `unregistered`
without consulting the configuration. Counts include nested calls across threads
and devices. They exclude pointer lookups, kernels that bypass the dispatcher,
and asynchronous device errors after a host return. To collect evidence for
[scripts/tools/route_support.py](../../scripts/tools/route_support.py), isolate
one case and device per snapshot, synchronize and check the result separately.

### Vendor runtime libraries

Where the platform's vendor operator library finds its own dependencies.

| Variable | Scope | Default | Purpose |
|----------|-------|---------|---------|
| `FLAGOS_KUNLUNXIN_XDNN_LIB_DIR` | Runtime | No default | Colon-separated directories holding the component libraries `libxdnn_pytorch.so` names in `DT_NEEDED` (`libxpu_blas.so`, `libxpu_dnn.so`, `libxpu_flash_attention.so`). Use component libraries from a standalone XDNN SDK. Set it and put the same directories on `LD_LIBRARY_PATH` before starting the interpreter — the loader resolves `DT_NEEDED` before any of the wheel's code runs, so the variable alone cannot rescue a first import that fails with `libxpu_blas.so: cannot open shared object file`. The wheel loads the XPU SDK's CUDA-compat runtime (`libxpucuda.so`, `libcudart.so.12`, `libxpurt.so.2`) before these components, because `libxpu_blas.so` resolves `cudaGetDriverEntryPoint` out of the global scope rather than through its own `DT_NEEDED` |

### Distributed

How `torch.distributed` picks a backend for the flagos device. The `"flagos"`
backend is registered at import; these switches cover the two cases where a
caller does *not* ask for it by name. See
[distributed over FlagCX](../architecture/distributed-flagcx.md).

| Variable | Scope | Default | Purpose |
|----------|-------|---------|---------|
| `FLAGOS_DIST_REDIRECT_GLOO` | Runtime | `1` (on) | Answer a plain `init_process_group(backend="gloo")` or `new_group` request with the flagos backend when the process accelerator is the flagos device. `torch.distributed` routes any device type it does not recognise to gloo, and a `ProcessGroupGloo` rejects flagos tensors with `unsupported device type flagos` ([#263](https://github.com/flagos-ai/Torch-FL/issues/263)). Set `0` to keep the requested backend |
| `FLAGOS_DIST_REDIRECT_NCCL` | Runtime | `0` (off) | Serve plain NCCL requests through the FlagOS process group on an active FlagOS device. Explicit CUDA device requests keep native NCCL |
| `FLAGOS_DIST_STAGED_GLOO` | Runtime | `1` (on) | Allow the host-staged gloo inner backend: the last fallback tier of the `"flagos"` backend when no vendor communicator is available. It needs no vendor library at all but copies every flagos operand device->host->device per collective. Set `0` to fail loudly instead of staging. One warning is emitted the first time a group is built on this tier |

### Vendor compatibility

Import-time shims that adapt a vendor's torch or driver to the flagos device.
None is needed on a stock CUDA box; each platform guide states which apply.

| Variable | Scope | Default | Purpose |
|----------|-------|---------|---------|
| `FLAGOS_ALIAS_CUDA` | Runtime | `1` (on) | Alias the `cuda` device string to `flagos` for drop-in compatibility. Set `0` to opt out |
| `FLAGOS_ALIAS_CUDA_TRANSFERS` | Runtime | `0` (off) | Redirect `Tensor.cuda()` and `Module.cuda()` to FlagOS on stacks with native CUDA allocation. Requires `FLAGOS_ALIAS_CUDA=1`. Explicit `to("cuda")`, CUDA factories, and `torch.cuda` APIs retain their native behavior. |
| `FLAGOS_DISABLE_CUDA_SHIM` | Runtime | `0` (off) | Skip registering the `torch.cuda` compatibility shim for generic GPU operations |
| `FLAGOS_METAX_CUDART_SHIM` | Runtime | `0` (off) | Preload the libcudart version-tag shim before `import torch`. Required for MetaX with generic PyTorch wheels |
| `FLAGOS_METAX_COMPAT` | Runtime | `0` (off) | Patch FlagGems `torch.cuda` device queries for MetaX compatibility |
| `FLAGOS_DCU_HIP_VERSION` | Runtime | No default | Override HIP version detection for the DCU runtime |
| `FLAGOS_DCU_SKIP_RUNTIME_CHECK` | Runtime | `0` (off) | Skip the DCU post-import checks (torch/DTK version alignment and CUDA-key kernel presence), for deliberately testing a non-matching wheel pair |
| `FLAGOS_DCU_SDPA_FLASH` | Runtime | `1` (on) | Allow the DTK CUTLASS adapter and Hygon FlagGems FP32 flash forward. Set `0` to disable both. The FP32 path accepts square MHA with head width 64 or 128, default scale, no external mask, no dropout and no gradient recording. |
| `FLAGOS_DISABLE_APEX_COMPAT` | Runtime | `0` (off) | Disable the optional Apex multi-tensor compatibility layer; see the Apex note below |
| `FLAGOS_DISABLE_QWENIMAGE_ROPE` | Runtime | `0` (off) | Leave `diffusers`' Qwen-Image rotary-embedding table alone. `torch_fl` registers the `flagos` device there at import on GCU and on Ascend, which is what keeps the rotation off the complex exponential `diffusers` would otherwise fall back to; set `1` to measure that difference. This is a capability switch, not a route switch: it changes which rotation `diffusers` calls, not which backend serves any operator — see the Qwen-Image note below |
| `FLAGOS_DIST_FORCE_NCCL` | Test | `0` (off) | In the manual MetaX distributed tests, skip FlagCX and use NCCL |
| `FLAGOS_DCU_SKIP_LEGACY_SMOKE` | Test | `0` (off) | In `.github/scripts/set_env_hygon.sh`, skip the legacy-mode smoke path (`FLAGOS_DCU_VENDOR_CORE=1`) after the decoupled gates have run |

**Apex compatibility.** On CUDA-ABI vendors, torch_fl patches Apex's
common `MultiTensorApply` entry point when Apex is imported. The patch converts
flagos tensors to zero-copy CUDA views for direct `amp_C` calls and converts CUDA
results back to flagos views. It is optional and does not apply to native
non-CUDA backends. Set `FLAGOS_DISABLE_APEX_COMPAT=1` to disable it.

**Qwen-Image rotation on a flagos device.** `diffusers` keys the Qwen-Image
rotary embedding on device type, in two places that have to agree:
`ROPE_PER_DEVICE` picks the rotation at the attention call site, and each rope
module's `_get_device_freqs` produces the operand it is handed — a complex
exponential for a device with a complex dtype, rotation angles for one without. A
`flagos` tensor is in neither table entry, so it takes the `cuda` fallback and
multiplies by the complex exponential. `torch_fl` therefore registers the `flagos`
device in both halves at import: angles for the operand, and a rotation that
writes the same values as `diffusers`' `apply_rotary_emb_qwen_neuron` without the
stride-0 `repeat_interleave` broadcast it uses. The GCU and Ascend branches each
install their own copy — `torch_fl/accelerator/enflame/_gcu_compat.py` and
`torch_fl/accelerator/ascend/_ascend_compat.py` — on GCU because the topsaten
stack serves the complex exponential slowly enough for it to dominate a
transformer forward, and on Ascend because the complex operands cannot be built
at all (`RuntimeError: Unsupported dtype for ACL: ComplexFloat`).
`FLAGOS_DISABLE_QWENIMAGE_ROPE=1` leaves the table as `diffusers` ships it, which
is the off leg of the measurement in
`tests/manual/qwen_image_2512/README.md`. The patch is confined to `diffusers`;
no operator route in `backends_enflame.conf` or `backends_ascend.conf` changes, and
the tokens it removes (`repeat_interleave.self_int`, and the complex multiply)
are not routed anywhere else by this switch.

### Framework compatibility

Import-time shims that adapt another *framework's* assumption about the device,
rather than a vendor's runtime. Unlike the section above, these apply on every
accelerator — including a stock CUDA box, where the device is still `flagos`.

| Variable | Scope | Default | Purpose |
|----------|-------|---------|---------|
| `FLAGOS_DISABLE_FLEX_ATTENTION_COMPAT` | Runtime | `0` (off) | Leave `torch.nn.attention.flex_attention`'s hard-coded `{cuda, cpu, xpu, hpu}` device gate alone, so a flagos tensor is refused at the entry point as it is upstream. Set `1` to measure a platform against that gate unchanged; see the Flex Attention note below |

**Flex Attention.** `torch.nn.attention.flex_attention` validates its inputs
against a hard-coded `{cuda, cpu, xpu, hpu}` device set before anything else
runs, so a `flagos` tensor is refused with `ValueError: FlexAttention is only
supported on CUDA, CPU or HPU devices` at every entry point. (`create_block_mask`
has no gate of its own and therefore works while `flex_attention` does not.) The
set is a placeholder in upstream's own words — `_validate_device`'s docstring
carries the TODO — and the test it performs is a device *name* membership test,
so `torch_fl` relaxes that one check for the `flagos` device and delegates every
other device to the function it replaced.

This is a capability gate, not a route: which backend serves the attention is
still decided by `backends_*.conf`, and a platform that cannot serve an operator
still fails — at that operator, naming it. Both implementations behind the gate
are already available to the device, the eager one from `torch 2.5` on and the
fused Inductor template through the `flagos` compile backend. Measured on an H100
with the CUDA-boxing build at `B=2, H=4, S=256, D=64`: eager matches the CPU
reference to `9.5e-07` (fp32) and the fused kernel to `5.2e-03`, which is the
`tf32` the fused template runs at. Set `FLAGOS_DISABLE_FLEX_ATTENTION_COMPAT=1`
to measure a platform against upstream's gate unchanged.

Two upstream assumptions this shim deliberately leaves in place, because neither
is a device-name test and neither has been measured off NVIDIA: `transformers`
calls `create_block_mask` with `_compile=True`, which compiles the mask
construction and — on GCU — takes the process down with SIGSEGV rather than
raising, which is why the HF runner still skips these tests; and a shape or dtype
the fused template cannot express fails inside the template, on the template's
own terms.

### Assets and libraries

How the external libtorch/CUDA runtime is found at build time and loaded at
import time.

| Variable | Scope | Default | Purpose |
|----------|-------|---------|---------|
| `FLAGOS_DISABLE_CUDA_ASSETS` | Runtime | `0` (off) | Skip preloading the bundled `libtorch_cuda.so` and CUDA libraries, for builds that use system libtorch |
| `FLAGOS_VENDOR_TORCH_LIB` | Build & Runtime | Auto-discovered | Path to the vendor torch's `lib` directory, used when no bundled `lib_metax`/`lib_hygon`/`lib_thead` is present. Only the active accelerator's build reads it |
| `FLAGOS_USE_CACHING_ALLOCATOR` | Runtime | `1` (on) | Caching device allocator. Set `0` to hand every allocation straight to the vendor runtime |
| `FLAGOS_DISABLE_CPU_FALLBACK` | Runtime | `0` (off) | Raise when a FlagOS operator would compute on the CPU. Explicit CPU tensor operations and device transfers are allowed. |

### Compiler and feature backends

`torch.compile` integration and the specialized compilation paths.

| Variable | Scope | Default | Purpose |
|----------|-------|---------|---------|
| `FLAGOS_USE_FLAGTREE` | Runtime | `0` (off) | Assert that a FlagTree build is the active Triton. Required on Ascend when the compiler is FlagTree: the check fails loudly if the installed Triton is not FlagTree |
| `FLAGOS_COMPILE_FALLBACK_EAGER` | Runtime | `0` (off) | Fall back to eager mode when `torch.compile` encounters unsupported operations |
| `FLAGOS_TILEOPS_PROVIDER` | Runtime | `tileops` | Python package TileOPs loads as the provider |
| `FLAGOS_TILEOPS_DEBUG` | Runtime | `0` (off) | Emit a warning when a TileOPs route declines after dispatch selected it; useful when correlating fallback with provider device checks |
| `FLAGOS_TILEOPS_USE_L2` | Runtime | `0` (off) | Use the TileOps L2-cache tier |
| `FLAGOS_TILEOPS_CACHE_MAX` | Runtime | `512` | TileOps instance-cache capacity. Past the cap, results are rebuilt per call: slower but bounded |
| `FLAGOS_TILEOPS_DISABLE_ALL_CACHE` | Runtime | `0` (off) | Neutralize every TileLang cache. Correct but slow; must be set before `tileops` is imported. Sets `TILELANG_DISABLE_CACHE=1` |
| `FLAGOS_TILEOPS_FULL` | Test | `0` (off) | In the TileOps codegen tests, run the full manifest workload shape instead of the small one |

### Code generation

Inputs to `scripts/codegen/`. Never read by a built wheel.

| Variable | Scope | Default | Purpose |
|----------|-------|---------|---------|
| `FLAGOS_EXEC_CACHE` | Build (codegen) | `1` (on) | Cache Ascend operator-codegen execution results; `0` forces regeneration |
| `FLAGOS_CODEGEN_ALL` | Build (codegen) | `0` (off) | Generate routes for the full leaf-CUDA operator set rather than the supported subset |

### BPU compiler

The BPU path compiles through hbdk4 on an x86 host, so its variables describe
that host and its cache. See the
[BPU integration guide](../vendors/bpu/integration.md).

| Variable | Scope | Default | Purpose |
|----------|-------|---------|---------|
| `FLAGOS_BPU_MARCH` | Runtime | `nash-p` | BPU micro-architecture. `nash-p` is the BPU, `nash-e` the S100 and `nash-m` the S100P |
| `FLAGOS_BPU_CACHE` | Runtime | `~/.cache/torch_fl_bpu` | Directory holding the BPU compiler cache |
| `FLAGOS_BPU_QUANTIZE` | Runtime | `1` (on) | Quantize BPU kernels. Without it hbdk4 keeps conv in float and lowers it to the CPU, so the BPU never runs the heavy work |
| `FLAGOS_BPU_ACT_SCALE` | Runtime | `0.05` | Fallback activation scale for tensors with no calibration entry |
| `FLAGOS_BPU_MLIR_LIBS` | Runtime | Unset | Directory of the BPU MLIR plugin libraries (`libhbtl.so`), preloaded by the x86 compile driver |
| `FLAGOS_BPU_X86_PYTHON` | Runtime | Unset | An x86_64 CPython with hbdk4 installed, run under an emulator: hbdk4 ships x86_64-only wheels |
| `FLAGOS_BPU_X86_EMULATOR` | Runtime | Unset | BPU x86_64 emulator binary. Useful because the distro `box64` is usually too old for hbdk4, or the user has one that is not in `PATH` |
| `FLAGOS_BPU_X86_STUBS` | Runtime | `<x86 python prefix>/../stubs` | Directory of import-only stand-ins for numba and torch, which hbdk4's ONNX entry point imports unconditionally |

### S600 compiled prefill

| Variable | Scope | Default | Purpose |
|----------|-------|---------|---------|
| `FLAGOS_S600_PREFILL_EXEC` | Runtime | `0` (off) | Set to `1` before compilation to opt into the static Qwen3-0.6B prefill executor. Only the validated cache-free 16-token graph is eligible. A changed graph, parameter or buffer runs through FX instead. |

### S600 A3 decode

The A3 decode pipeline (`FLAGOS_S600_A3=1`, Qwen3-0.6B on the S600 BPU) is
described in full in the [S600 A3 decode guide](../vendors/bpu/s600_a3_decode.md):
model package layout, weight export, data flow and limitations. The variables
below are its production and override surface; the debug-only knobs
(`FLAGOS_S600_A3_NLAYERS`, `_LOAD`, `_FIX`, `_A2FIX`, `_SMOKE*`, `_RO`,
`_CACHE_A2IN`, `_A1A2`, `_MEMPROBE`, `_DEBUG_DIR`) are listed in that guide
under "Debug-only variables" and are never needed for a normal run.

| Variable | Scope | Default | Purpose |
|----------|-------|---------|---------|
| `FLAGOS_S600_A3` | Runtime | `0` (off) | Enable the S600 A3 decode pipeline (P'/A1/host QK4/A2/T1/T2/T3) for Qwen3-0.6B. Off by default; when off the legacy FD path is untouched |
| `FLAGOS_S600_A3_MODELS` | Runtime | `~/.cache/torch_fl/s600ops/models/qwen3-0.6b-a3-0.3.0` | A3 model package root: `a3qkv8s_k/` `a1q4b/` `a2qk4a/` `a3_t1/` `a3_t2/` `a3_t3/` `qktab.bin` `a3_sK.bin` `a3_sV.bin` |
| `FLAGOS_S600_A3_WEIGHTS` | Runtime | `~/.cache/torch_fl/s600ops/weights/qwen3-0.6b-a3-0.3.0` | A3 weights root with `w2/` (q/k/v/o/gate/up/down bcat+scale), `qkv/` (A3 QKV slices) and `norm/`; exported by the weights script, not shipped |
| `FLAGOS_S600_A3_ASYNC` | Runtime | `1` (on) | Use the s600ops async stream/event pipeline (3-4 waits per layer). Set `0` to fall back to the synchronous path |
| `FLAGOS_S600_A3_FREE_F16` | Runtime | `1` (A3 on), `0` (A3 off) | Drop the Python-side f16 q/k/v/o/gate/up/down weights and the f16 KV cache before loading the A3 arenas (saves memory; needed for the 28-layer package). Off for the legacy path |
| `FLAGOS_S600_A3_CACHE` | Runtime | `1` (on) | Allocate task-internal A3 scratch buffers BPU-cacheable. Set `0` to allocate everything non-cacheable |
| `FLAGOS_S600_A3_STATS` | Runtime | `0` (off) | Print one `FD_A3_DECODE` phase-breakdown line per decoded token |
| `FLAGOS_S600_A3_P_DIR` | Runtime | `Unset` | Override the P' model directory (default `<MODELS>/a3qkv8s_k`) |
| `FLAGOS_S600_A3_A1_DIR` | Runtime | `Unset` | Override the A1 model directory (default `<MODELS>/a1q4b`) |
| `FLAGOS_S600_A3_A2_DIR` | Runtime | `Unset` | Override the A2 model directory (default `<MODELS>/a2qk4a`) |
| `FLAGOS_S600_A3_T1_DIR` | Runtime | `Unset` | Override the T1 model directory (default `<MODELS>/a3_t1`) |
| `FLAGOS_S600_A3_T2_DIR` | Runtime | `Unset` | Override the T2 model directory (default `<MODELS>/a3_t2`) |
| `FLAGOS_S600_A3_T3_DIR` | Runtime | `Unset` | Override the T3 model directory (default `<MODELS>/a3_t3`) |
| `FLAGOS_S600_A3_QKTAB` | Runtime | `Unset` | Override the rope/qknorm table file (default `<MODELS>/qktab.bin`) |
| `FLAGOS_S600_A3_SK` | Runtime | `Unset` | Override the K scale table (default `<MODELS>/a3_sK.bin`) |
| `FLAGOS_S600_A3_SV` | Runtime | `Unset` | Override the V scale table (default `<MODELS>/a3_sV.bin`) |
| `FLAGOS_S600_A3_W2_DIR` | Runtime | `Unset` | Override the W2 weights directory (default `<WEIGHTS>/w2`) |
| `FLAGOS_S600_A3_QKV_WEIGHTS` | Runtime | `Unset` | Override the A3 QKV weights directory (default `<WEIGHTS>/qkv`) |
| `FLAGOS_S600_A3_NORM_WEIGHTS` | Runtime | `Unset` | Override the norm weights directory (default `<WEIGHTS>/norm`) |

## Interoperability variables

Names torch_fl reads or writes but does not own. Each is a contract with another
package; renaming one here would break it there, so they keep the vendor's or the
project's own spelling.

| Variable | Owner | Direction | Purpose |
|----------|-------|-----------|---------|
| `AMDGCN_USE_BUFFER_OPS` | FlagTree | Set if unset | On Hygon with HIP 6.3.26113 and FlagTree 0.8.0+hcu3.6, default to `0` to avoid an incompatible buffer intrinsic in DTK 2604 clang. |
| `GEMS_VENDOR` | FlagGems | Set if unset | FlagGems' own vendor selector (`nvidia`, `metax`, `hygon`, `ascend`, `mthreads`, `enflame`, …). torch_fl fills it from the detected hardware or the build record so FlagGems does not have to guess. An explicit value torch_fl cannot configure raises `RuntimeError` at `import torch_fl` instead of being silently passed on |
| `TORCH_DEVICE_BACKEND_AUTOLOAD` | PyTorch | Set if unset | torch's device-backend entry-point autoload. torch_fl sets it to `0` on MUSA builds so vendor plugins (e.g. `torch_musa`) do not claim `PrivateUse1` during `import torch` |
| `TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER` | PyTorch | Set if unset | Inductor's choice between its static Triton launcher and Triton's own. torch_fl sets it to `0` on a build without `torch._C._StaticCudaLauncher` (the CPU torch wheel this build pairs with an external `libtorch_cuda.so`), because a `torch.compile` that does not name the `flagos` backend otherwise dies before generating a kernel - see the static-launcher note below |
| `FLAGCX_TORCH_BACKEND` | FlagCX | Set if unset | FlagCX's torch plugin selector; torch_fl sets `flagos` |
| `TILELANG_DISABLE_CACHE` | tilelang | Set if unset | tilelang's kernel cache. `FLAGOS_TILEOPS_DISABLE_ALL_CACHE=1` sets it to `1` |
| `TRITON_ENABLE_TASKQUEUE` | FlagTree / torch_npu | Set if unset | The FlagTree Ascend Triton launch queue, on by default upstream. torch_fl turns it off so an unsupported async launch fails with a clear message instead of a silent override |
| `COMPILE_ARCH` | Enflame tops | Set if unset | The Enflame compiler's target architecture, derived from the installed GCU |
| `HB_DNN_USER_DEFINED_L2M_SIZES` | Horizon hbdk | Set if unset | The BPU runtime's L2 memspace sizing, set before first inference |
| `FLAGGEMS_DIR` | FlagGems | Read | FlagGems CMake config directory (`FlagGemsConfig.cmake`); auto-detected from the installed `flag_gems` when unset |
| `FLAGGEMS_SOURCE_DIR` | FlagGems | Read | Absolute path to the FlagGems source directory (Python Triton kernels); required when the FlagGems C++ runtime is active, and must match the revision `liboperators.so` was built against |
| `TORCHINDUCTOR_COMPILE_THREADS` | PyTorch | Set if unset | Inductor's compile-thread pool size, and the long form of `config.compile_threads`. torch_fl sets it to `1` on the vendor compilers that must not compile in a forked worker (GCU, PPU, and MThreads FlagTree on MUSA), because a `torch.compile` that does not name the `flagos` backend otherwise spawns `compile_worker` subprocesses that never import torch_fl - see the compile-threads note below. An explicit export still wins |
| `CUDA_HOME` | NVIDIA / conda | Read | CUDA toolkit root for `FLAGOS_ACCELERATOR=cuda` and `ppu`. Defaults to system CUDA, else `$CONDA_PREFIX/targets/x86_64-linux` |
| `CONDA_PREFIX` | conda | Read | Conda environment prefix, the CUDA discovery fallback |
| `ASCEND_HOME` | Huawei CANN | Read | CANN toolkit path for Ascend NPU builds (`/usr/local/Ascend/ascend-toolkit/latest`) |
| `MUSA_HOME` | Moore Threads | Read | MUSA toolkit path (`/usr/local/musa`) |
| `MACA_PATH` (`MACA_HOME` fallback) | MetaX | Read | MetaX SDK path (`/opt/maca`) |
| `TOPS_HOME` | Enflame | Read | TopsRider SDK path for GCU builds (`/opt/tops`) |
| `ROCM_PATH` | Hygon DTK | Read | DTK path for DCU builds (`/opt/dtk`) |
| `PPU_SDK` | PPU | Read | PPU SDK path (`/usr/local/PPU_SDK`); its CUDA toolkit is `$PPU_SDK/CUDA_SDK` |
| `TOPSATEN_LIB` | Enflame | Read | Enflame topsaten library override; otherwise discovered under `$TOPS_HOME` |
| `MUDNN_LIB` | Moore Threads | Read | MUSA kernel-library override; otherwise discovered under `$MUSA_HOME/lib` |
| `TRITON_GCU_PATH` | Enflame Triton | Read | Vendor Triton/compiler root for GCU (`/opt/triton_gcu`) |
| `TSM_PROFILER_EN` | Kuiper hpgr | Read by hpgr | Enables `tx*` runtime API interception. Without it rocprofiler sees no launches and the TsingMicro profiler tool receives no kernel dispatches |
| `ROCP_TOOL_LIBRARIES` | rocprofiler-sdk | Read by rocprofiler | Names the tool library rocprofiler loads. On TsingMicro this is `torch_fl/lib/libtorch_fl_profiler.so`; the tracer `dlopen`s the same library by name |

Each SDK name is the vendor's own — the one the vendor's `set_env` script writes.
There are no `FLAGOS_`/`METAX_`-style aliases; one name per vendor. Only the
active `FLAGOS_ACCELERATOR`'s entries apply, and CMake falls back to a built-in
default when the environment sets none.

The "set if unset" rows are filled by `_env.set_foreign()` and never override an
explicit export — including an empty one, which is how a user says "not this
vendor". torch_fl writes to the environment rather than passing a value down
because the consumer is another library that reads `os.environ` itself, and two
of these have to be in place before that library is imported.

`GEMS_VENDOR` is validated at import. A value outside the set torch_fl and its
comm layer can route (`torch_fl/_vendor.py:KNOWN_VENDORS`) raises `RuntimeError`
naming the valid values, and a vendor-detection failure with `GEMS_VENDOR` unset
also raises instead of silently selecting `ascend`. Set it explicitly to select
a vendor on a host where detection cannot succeed.

**Static Triton launcher.** `torch._inductor` launches Triton kernels through
`torch._C._StaticCudaLauncher` when the class exists, and the CPU torch wheel
this build pairs with an external `libtorch_cuda.so` does not compile it. The
`flagos` compile backend has scoped `use_static_cuda_launcher = False` into its
own compiles from the start, but a `torch.compile` that does *not* name the
`flagos` backend — a bare `torch.compile(fn)`, or `transformers`'
`CompiledFlexAttention` — reached Inductor's default and died with
`InductorError: ImportError: cannot import name '_StaticCudaLauncher'` before
generating a kernel. `torch_fl` therefore reads the capability once at import and
exports `TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0` when the class is absent,
which covers both the other entry points and Inductor's compile workers.
`torch._inductor.config` evaluates its default once, at its own import, so the
pin writes the export *and* — when that import has already happened — the
attribute, rather than relying on either alone. It is not a preference: a build
without the class has nothing to opt into, and an explicit export still wins, so
`TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=1` remains available for a build that has
the class and wants to be told so.

**Compile threads.** The `flagos` compile backend scopes
`compile_threads = 1` into its own compiles, but `backend="inductor"` — which is
what `transformers`' `CompiledFlexAttention` uses — reaches Inductor's default and
spawns `python -m torch._inductor.compile_worker` subprocesses instead. A worker
imports `torch` and `triton` but never `torch_fl`, so a vendor driver that needs
torch_fl's process state is not present there: on MThreads FlagTree the compile
dies in `triton_helpers.set_driver_to_gpu()` with "Could not find an active GPU
backend". torch_fl therefore reads the vendor backend once at import and, on GCU,
PPU, and MThreads FlagTree on MUSA, sets `TORCHINDUCTOR_COMPILE_THREADS=1` and
`config.compile_threads = 1`, the same export-plus-attribute pair the
static-launcher pin writes. It steps aside when the variable is already exported,
so a user can opt back into parallel compilation on a fixed toolchain, and it
leaves CUDA-like builds to upstream's parallel default.

## Worker count

`MAX_JOBS` and `CMAKE_BUILD_PARALLEL_LEVEL` are neither owned nor read by
torch_fl at run time; they are the conventional CMake/PyTorch build-parallelism
variables, honored only as the fallbacks behind `FLAGOS_BUILD_JOBS`.

## Retired names

These were read by earlier revisions and are not read by any code path now. An
exported value is inert — there is no alias, no deprecation window, and no
warning, since the name is listed as retired rather than unknown.

| Retired | Replaced by |
|---------|-------------|
| `ACCELERATOR` | `FLAGOS_ACCELERATOR`, and `_build_config.py` at run time |
| `VENDOR_KERNEL`, `FLAGGEMS_KERNEL`, `BOXING_KERNEL`, `FLAGGEMS_CPP`, `TILEOPS_KERNEL` | the `FLAGOS_BUILD_*` switches |
| `ALL_USE_FLAGGEMS`, `ALL_USE_VENDOR`, `FLAGOS_USE_TILEOPS` | `FLAGOS_FORCE_BACKEND` |
| `FLAGOS_LOG_DISPATCH`, `FLAGOS_LOG_FALLBACK`, `FLAGOS_CACHE_STATS` | `FLAGOS_LOG` |
| `FLAGOS_CUPTI_SHIM_DEBUG`, `FLAGOS_MUPTI_DEBUG`, `FLAGOS_MSPTI_DEBUG`, `FLAGOS_TOPSPTI_DEBUG`, `FLAGOS_ROCTRACER_DEBUG`, `FLAGOS_KINETO_SHIM_DEBUG` | `FLAGOS_TRACE` |
| `FLAGOS_CUPTI_LIBRARY`, `FLAGOS_MUPTI_LIBRARY`, `FLAGOS_TOPSPTI_LIBRARY` | `FLAGOS_TRACER_LIBRARY` |
| `FLAGOS_MACA_TORCH_LIB`, `FLAGOS_DCU_TORCH_LIB`, `FLAGOS_PPU_TORCH_LIB` | `FLAGOS_VENDOR_TORCH_LIB` |
| `FLAGOS_USE_FLAGGEMS`, `FLAGOS_USE_FLAGGEMS_CPP` | nothing — a conf is no longer selected by a variable, and whether the FlagGems C++ runtime exists is a property of the build record |
| `FLAGOS_USE_VENDOR_OPS` | nothing |

Dated measurement logs elsewhere in this repository quote these names because
they record the command that was actually run at the time; they are history, not
instructions.

## Platform-specific variables

Detailed setup and runtime variables for each accelerator backend are documented
in platform guides:

- [CUDA (NVIDIA)](../vendors/cuda/installation.md)
- [PPU (T-Head)](../vendors/ppu/installation.md)
- [MetaX](../vendors/metax/installation.md)
- [Ascend (Huawei)](../vendors/ascend/installation.md)
- [DCU (Hygon)](../vendors/dcu/installation.md)
- [GCU (Enflame)](../vendors/gcu/installation.md)
- [MUSA (Moore Threads)](../vendors/musa/installation.md)
- [BPU (Horizon Robotics)](../vendors/bpu/integration.md)

TsingMicro is supported as a build target (`FLAGOS_ACCELERATOR=tsingmicro`,
CUDA-compatible) but has no vendor guide yet; its SDK paths follow the CUDA
toolchain and are selected the same way the CUDA row above describes.

Platform guides document SDK paths, driver requirements, version compatibility,
and any additional environment setup (e.g. `LD_PRELOAD`, `LD_LIBRARY_PATH`).
