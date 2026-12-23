# torch-fl

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10.x-orange.svg)](https://pytorch.org/)
[![CI](https://github.com/flagos-ai/Torch-FL/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/flagos-ai/Torch-FL/actions/workflows/ci.yml?query=branch%3Amain)

**One PyTorch device type across 13 accelerator platforms.**

[Install](docs/getting-started/installation.md) · [Quick Start](#quick-start) · [Hardware Support](#hardware-support) · [Native Hosts](#experimental-native-flaggems-hosts) · [Docs](docs/) · [简体中文](README_zh.md)

## What is the FlagOS Device?

The **FlagOS device** (`flagos`) is a unified device abstraction provided by FlagOS, an open-source AI system software stack designed for diverse hardware architectures.

With torch-fl, developers can use `device="flagos"` in standard PyTorch APIs across supported accelerators. FlagOS handles the underlying hardware differences, so the same PyTorch code runs without vendor-specific changes wherever the workload is supported.

Supported platforms include NVIDIA, Huawei Ascend, MetaX, Hygon, T-Head PPU, Kunlunxin, Enflame, Moore Threads, TsingMicro, Iluvatar, Cambricon, Apple Silicon, and D-Robotics BPU. Support varies by platform. See [Hardware Support](#hardware-support) and the [Compatibility Matrix](docs/reference/compatibility.md).

![One PyTorch device type across 13 platforms](docs/assets/flagos-device.svg)

In eager mode, torch-fl [selects a route for each operator](docs/architecture/), so one model can use both FlagGems and vendor kernels. D-Robotics BPU supports [graph compilation only](docs/vendors/bpu/installation.md).

## Quick Start

[Install torch-fl](docs/getting-started/installation.md) with the PyTorch 2.10.x build for your platform. On an eager-capable device, run a matrix multiplication followed by ReLU and check the output.

```python
import torch
import torch_fl

x = torch.tensor([[1., -2.], [3., 4.]], device="flagos:0")
y = torch.relu(x @ x)
print(y.cpu().tolist())  # [[0.0, 0.0], [15.0, 10.0]]
```

See the [device selection and synchronization examples](docs/getting-started/quickstart.md). For graph-only D-Robotics BPU, follow the [BPU guide](docs/vendors/bpu/installation.md).

## Recent additions

| Task | Platform | How to get started |
|---|---|---|
| Capture and replay deterministic inference | Huawei Ascend | Record a forward pass on a dedicated stream with [ACLGraph](docs/getting-started/quickstart.md#aclgraph-on-ascend). |
| Replay a fixed sequence of GPU operations | NVIDIA and T-Head PPU Native Host builds | Use [CUDAGraph](docs/getting-started/quickstart.md#cuda-graphs-on-native-host) with CPU-only PyTorch. |
| Reuse projection weights and apply positional embeddings | Huawei Ascend | Try [packed BF16 projections](docs/vendors/ascend/installation.md#packed-bf16-projection) and [rotary position embeddings](docs/vendors/ascend/installation.md#rotary-position-embedding). |

## Capabilities

torch-fl provides project-level support for:

- PyTorch eager tensor operations and device management
- Autograd and model training
- `torch.compile` integration
- Distributed collectives and DDP through `ProcessGroupFlagOS`
- `torch.profiler` integration
- FlagGems/Triton operator integration
- [FP8 software scaled GEMM](docs/reference/dtype-support.md#software-low-precision-gemm) using Triton TLE and FlagTree
- Explicit CPU fallback for uncovered operations where PyTorch semantics permit

Capability availability and validation status vary by platform. A feature existing in the torch-fl codebase does not imply that every platform implements or validates it. See the [Compatibility Matrix](docs/reference/compatibility.md) for per-platform detail.

## Hardware Support

| Platform | Execution path | Validated capabilities | Status | Guide |
|---|---|---|---|---|
| NVIDIA CUDA | FlagGems with optional native precision | Eager, autograd, distributed (FlagCX/NCCL), profiler (CUPTI), FlagGems (Python + C++) | **Stable** | [CUDA](docs/vendors/cuda/installation.md) |
| MetaX | FlagGems with experimental native-host precision | Eager, autograd | **Stable** | [MetaX](docs/vendors/metax/installation.md) |
| Ascend | Native ACLNN backend, FlagGems via FlagTree (Triton 3.5) | Eager, autograd, RNG suite | **Beta** | [Ascend](docs/vendors/ascend/installation.md) |
| T-Head PPU | FlagGems on the PPU SDK runtime | Eager, autograd | **Experimental** | [PPU](docs/vendors/ppu/installation.md) |
| Hygon DCU | FlagGems with optional HCU native precision | Eager, autograd, FP16/BF16 AMP, profiler | **Beta** | [DCU](docs/vendors/dcu/installation.md) |
| Kunlunxin (Kunlun P800) | Native XPU backend over the vendor xdnn operator library | Eager, autograd | **Experimental** | [Kunlunxin](docs/vendors/kunlunxin/installation.md) |
| Enflame GCU | Native topsaten backend, CPU fallback for unrouted ops and unsupported dtypes | Eager | **Experimental** | [GCU](docs/vendors/gcu/installation.md) |
| Moore Threads MUSA | FlagGems-first Triton kernels, native mudnn fallback, CPU fallback for unrouted ops | Eager, FP16/BF16 AMP | **Experimental** | [MUSA](docs/vendors/musa/installation.md) |
| D-Robotics BPU | No eager kernels; `torch.compile` graph path via hbdk4 | Graph compilation only | **Runtime only** | [BPU](docs/vendors/bpu/installation.md) |
| TsingMicro | FlagGems-primary over the Kuiper TX runtime; no vendor-native operator library | Eager (FlagGems routes), RNG (host-draw kernels), Qwen-Image-2.1 rotary embedding | **Experimental** | [TsingMicro](docs/vendors/tsingmicro/installation.md) |
| Iluvatar BI-V150 | FlagGems with native CoreX kernels | Eager | **Experimental** | [Iluvatar](docs/vendors/iluvatar/installation.md) |
| Cambricon MLU | FlagGems with native CNNL kernels | Validation results pending | **Experimental** | — |
| Apple Silicon (MPS) | Metal / MPSGraph | Selected eager operators | **Experimental** | [MPS](docs/vendors/mps/installation.md) |

**Status definitions:**

- **Stable**: Critical paths are continuously tested and the supported version combination is documented.
- **Beta**: The primary path is validated, but coverage, packaging, or release procedures are not yet stable.
- **Experimental**: Validation exists for a specific setup, model, or hardware environment; interfaces or build procedures may change.
- **Runtime only**: Device runtime support exists, but the platform is not a general eager operator backend.

Detailed capability breakdowns (eager execution, training, compile, distributed, profiler, FlagGems) and on-hardware validation evidence are in the [Compatibility Matrix](docs/reference/compatibility.md).

## Design Philosophy

torch-fl is built on five principles:

1. **PyTorch-native interface** — Standard PyTorch APIs work unchanged; users target the `flagos` device rather than vendor-specific extensions.

2. **One logical device** — A single device name (`flagos`) abstracts vendor differences. Platform-specific routing happens transparently at the operator level.

3. **Layered operator backends** — Each operation may dispatch to a different implementation. Routing decisions are per-operator, not per-device or per-model.

4. **Reuse before reimplementation** — Established kernels and compiler stacks are integrated where their dispatch and ABI boundaries permit, rather than rewriting functionality that already exists.

5. **Explicit capability boundaries** — Unsupported operations and CPU fallback paths are documented rather than presented as complete native coverage. Status levels distinguish validated support from experimental integrations.

### Execution Paths

torch-fl implements two accelerated operator execution strategies:

- **Cross-chip portable kernels**: FlagGems kernels written in Triton and compiled through FlagTree or other compatible compiler backends, enabling kernel reuse across diverse accelerator architectures without hardware-specific rewrites.

- **Native vendor kernels**: Direct calls into vendor runtime and operator libraries (ACLNN, mudnn, topsaten). The plugin generates bindings to each vendor's C/C++ API.

A platform may combine execution paths. These are implementation strategies, not user-selectable product tiers.

## Compatibility

| Component | Supported range | Notes |
|---|---|---|
| Python | 3.8 or later | Platform SDKs and available wheels may impose a narrower range. |
| PyTorch | 2.10.x (`>=2.10,<2.11`) | Generated ATen bindings are tied to this minor line. |
| FlagGems | Platform dependent | Installed from PyPI or a vendor-compatible build only where the platform route uses it. |
| Triton/compiler | Platform dependent | Use the compiler distribution required by the selected accelerator. |

### ATen Minor-Line Pinning

torch-fl generates native bindings to PyTorch's internal ATen operator registry. These bindings are sensitive to C++ ABI and operator schema changes, so the project pins to a PyTorch minor line. The current pinned line is **2.10.x**.

Using a different PyTorch minor version (e.g., 2.11.x) will result in build or runtime failures. Patch versions within the same minor line (e.g., 2.10.0 to 2.10.1) are compatible.

Vendor SDK versions, CUDA toolkit versions, and other platform-specific requirements are documented in each platform's installation guide.

## Experimental native FlagGems hosts

[NVIDIA](#nvidia) · [T-Head PPU](#t-head-ppu) · [Hygon](#hygon) · [MetaX](#metax) · [Huawei Ascend](#huawei-ascend) · [Enflame](#enflame) · [Apple Silicon](#apple-silicon)

Native-host builds write `native_host/_generated/typed/coverage.json`, accounting
for every FlagGems registry row, excluded signatures and lowering outcomes.
Its counts describe build coverage, not operator correctness or performance.
The [generalization project](https://github.com/orgs/flagos-ai/projects/14)
tracks broader eager and accelerator support. Domestic accelerator acceptance
compares against the manufacturer's native PyTorch on the same card and workload:
at least 80% of its throughput, or at most 1.25 times its latency for fixed work.
The shared host launcher uses a versioned backend contract. NVIDIA, T-Head, Hygon, MetaX,
Ascend and Enflame adapters are available; other vendors require
separate validation.

New native-host wheels fingerprint their adapter, published compiler driver and native ABI before
activation. See the [backend launch contract](docs/design/flaggems-build-time-hosts.md#backend-launch-contract)
for its boundary and wheel preflight command.

Call `torch_fl.native_host.require_native_enqueues()` before inference to
reject Python-argument submissions through the Native Host launcher for the
life of the process. The error names the blocked kernel. The function
`torch_fl.native_host.enqueue_origins()` reports prior submissions by origin.

### NVIDIA

Build a Native Host wheel for CPU-only PyTorch and compare eager inference with graph capture on H100.

<details>
<summary>NVIDIA build and validation details</summary>

To compile source-derived hosts into an NVIDIA CPU-Torch wheel, build with the
published, pinned FlagGems/FlagTree wheels already installed:

```bash
FLAGOS_ACCELERATOR=nvidia FLAGOS_BUILD_NATIVE_HOST=1 \
FLAGOS_BUILD_FLAGGEMS=1 FLAGOS_BUILD_FLAGGEMS_CPP=0 \
FLAGOS_BUILD_TILEOPS=0 python setup.py bdist_wheel
```

For a local NVIDIA Native Host build targeting specific CUDA architectures,
set `FLAGOS_NVIDIA_CUDA_ARCHITECTURES` to a CMake architecture list such as
`90-real` or `80-real;90-real`. Direct CMake builds can pass
`-DFLAGOS_NVIDIA_CUDA_ARCHITECTURES=90-real`, which takes precedence over the
environment variable. By default, the target adds Ampere and Hopper device
binaries to the toolchain's architecture list.

Use [CUDA Graphs on Native Host](docs/getting-started/quickstart.md#cuda-graphs-on-native-host)
to capture and replay deterministic inference with CPU-only PyTorch.

This opt-in build uses Cython 3.2.4 and a CUDA toolkit. The wheel installs the
generated hosts and the common launcher. By default they activate on import.
For training jobs that also start CPU-only workers, set
`FLAGOS_NVIDIA_LAZY_INIT=1` before importing PyTorch. The NVIDIA SDK build
keeps device registration active and defers host and compiler setup until
first accelerator use. See the [startup lifecycle](docs/architecture/startup-lifecycle.md).

Eager inference uses the generated operator hosts under `torch.no_grad()`.
Generated ATen entries bind directly to matching typed hosts at activation.
Subsequent calls avoid generic argument packing and host-name lookup.
Tensor and fixed Tensor-tuple results, scalar/optional/list inputs and existing
out/in-place adapters are supported. Other signatures retain the original
FlagGems path and are reported as compiler gaps, not vendor coverage.
Existing NVIDIA device-copy plumbing also uses a generated source bridge, so
supported casts can reach the same typed hosts without generic argument packing.
Supported scalar rebindings preserve Python bool/int/float types across branches,
including Optional defaults; unsafe constructs retain the original host path.
Guarded exception helpers keep supported prefixes native and run only the reached
original tail; existing metadata regions retain their native remainder.
The acceptance target is synchronized complete-model latency at most 30 ms
against the roughly 24 ms vendor workload, with the model remaining eager.
Logit acceptance separately requires elementwise `atol=rtol=1e-3` against the
accelerator manufacturer's native Torch at the same precision. The unchanged
#839 BF16 cohort fails this gate; the optional precision cohort below passes it.
Current BF16 portability validation also supports the fixed `bf16-v2` policy:
every prefill and decode position must preserve the vendor's exact top-1 token
and satisfy independent raw-logit error limits. Select it with
`--logits-policy bf16-v2` in both processes. The recorded NVIDIA elementwise
results below are unchanged.
Use the strict-eager benchmark's
`--check-logits --reference <vendor-reference.pt>` to enforce it; see the
[paired validation procedure](docs/design/flaggems-build-time-hosts.md#vendor-logit-acceptance).

#### Precision and validation

An optional native-host build adds measured vendor precision exceptions. Set
`FLAGOS_VENDOR_TORCH_LIB` to the `torch/lib` directory from the published vendor
Torch wheel when running the build command above. The build validates the exact
cohort, bundles its numerical libraries and generates typed eager entries from
ATen schemas. The policy currently covers FP32 power, mean, reciprocal square
root and softmax, plus BF16 matrix products on NVIDIA; other routes remain
FlagGems. No model-code change, Dynamo capture or tensor boxing is involved.
The generated conf states the dtype conditions explicitly, such as
`mm = flaggems; BFloat16:nvidia`; registering a vendor entry cannot override
a plain FlagGems route or an explicit FlagGems environment override.
This cohort also selects an unchanged published FlagGems pointwise host for
measured `mul.Tensor` dtypes through the same build-time compiler.
On H100, two independent installed-wheel Qwen3-0.6B BF16 runs pass all prefill
positions and 512 decode steps with maximum logit error 0. Synchronized
prefill/decode medians are **29.15/27.34 ms** and **29.24/27.28 ms**, versus
**25.09/23.40 ms** for paired vendor Torch. These are complete forward timings
with identical teacher-forced inputs; loading, tuning and sampling are excluded
on both sides. See the [recorded acceptance evidence in issue #840](https://github.com/flagos-ai/Torch-FL/issues/840).
See the [precision policy](docs/design/flaggems-build-time-hosts.md#native-vendor-precision-exceptions)
for cohort requirements, audit evidence and limitations.

#### Graph-mode comparison

An optional graph-mode comparison uses Dynamo to capture the model and
TorchScript to execute its ATen graph:

```python
model = torch_fl.native_host.compile(model.eval().to("flagos"))
with torch.no_grad():
    output = model(inputs)
```

This backend runs the graph through ATen and FlagGems with numerical fusers
disabled. It generates no Inductor or replacement Triton kernels. Runtime
operator misses compile only original FlagGems device kernels, including its
pointwise generator's kernels; they do not compile host C/C++ libraries.
Kernel provenance is checked and CPU fallback is rejected. Its measured
approximately 26 ms latency depends on model graph capture and does not satisfy
the eager acceptance requirement. Eager and graph-mode results are reported
separately.
See the
[build-time host design and validation](docs/design/flaggems-build-time-hosts.md)
for the current H100 evidence, compatibility requirements and performance tradeoffs.

#### Earlier capture-based experiment

The earlier capture-based experiment remains available on ordinary wheels:

The NVIDIA CPU-Torch build can generate native host programs from the installed
FlagGems implementations. The model remains ordinary eager Python:

```python
from torch_fl import host_compiler

host_compiler.enable("/path/to/host-program-cache")
with torch.no_grad():
    output = model(inputs)
```

This experimental path requires PyTorch 2.10.0, the NVIDIA toolkit and a C++
compiler. It is currently validated on H100 inference. Initial compilation is
expensive: a separate process captures metadata, compiles the original Triton
kernels and validates outputs before admission. Warm calls use native guards,
allocation and launches; guard misses keep the original FlagGems route. Use
`mode="load"` to prohibit further compilation, or `host_compiler.disable()` to
disable native lookup. Programs are bounded and remain resident until process
exit. Use a fresh cache after changing dependencies or the host compiler.

See the [native host design](docs/design/flaggems-native-host-programs.md)
and `benchmarks/host_compiler/qwen_eager.py` for full-model validation and its
limitations. The feature does not enable boxing or replace uncovered operations
with Inductor-generated kernels.

</details>

### T-Head PPU

With a T-Head Native Host wheel and CPU-only PyTorch, use
[`torch.flagos.CUDAGraph`](docs/getting-started/quickstart.md#cuda-graphs-on-native-host)
to replay deterministic operations. Warm up on a non-default stream and keep
input tensors at the same addresses across replays.

### Hygon

Check DTK stream handling, numerical agreement and the remaining latency regressions.

<details>
<summary>Hygon build and validation details</summary>

Hygon's non-boxing adapter passes its installed-wheel
operator and stream checks. Its generated out adapters complete the recorded
Qwen3 device routes. Measured BF16 matrix and FP32 normalization/softmax precision
entries call published DTK implementations on PrivateUse1 storage. On BW1101,
the full Qwen3-0.6B BF16 eager model matches every prefill position and 512 decode
steps with maximum logit error zero. The original qualification passed all eight
latency pairs. Fresh PR qualification after rebasing has two failing short-sequence
pairs, with worst prefill/decode ratios **1.264x/1.260x**, so the repeated 1.25x
performance gate remains open. Both records are retained. Non-boxing HCU builds reject
PrivateUse1-to-CUDA tensor metadata conversions. The benchmark uses
`torch_fl.native_host.execution_scope(0)` to bind the current DTK stream during
ordinary eager execution. See paired correctness and performance evidence in the
[Hygon validation report](docs/design/hygon-native-host-validation.md).

</details>

### MetaX

Configure MACA and inspect the optional precision results on C550.

<details>
<summary>MetaX build and validation details</summary>

For the MetaX pilot, use the same native-host build switches with
`FLAGOS_ACCELERATOR=metax` and `MACA_PATH` pointing at the installed MACA SDK.
Set `FLAGOS_BUILD_VENDOR=1` to include the measured BF16 matrix precision slots;
MetaX native-host CI uses this selection.
The adapter submits the original published MetaX FlagGems kernels directly through
MACA, with boxing disabled. MetaX CI builds a separate opt-in wheel and retains
its generated coverage, preflight and launch-conformance evidence. Both wheels
pack `configs/backends_metax.conf`. The native-host build derives its routes and
additional registrations from the ordinary platform table and measured policy.
Native routes align the published hosts' device identity and
use the existing contracted-axis padding for small-K bmm, including out variants.
For FP32 outer products, original published pointwise kernels preserve the
caller's TF32 rounding policy; the resolved adaptation is recorded in the wheel
manifest. The installed-wheel cohort covers these routes, TF32 contexts,
strided outputs and strict fallback rejection.
Native MetaX device copies and casts use the existing published FlagGems copy
source. Strict hosts reject uncovered device-copy, gather and explicit numerical
host escapes before transferring their operands to CPU.
The generated native config selects `BFloat16:metax` for measured mm/bmm
exceptions, which call the installed MACA BLAS directly on FlagOS storage without
vendor Torch or boxing. Other dtypes retain their base routes, and an explicit
FlagGems override removes these clauses. The build manifest and audit record
the policy and hashes of the numerical SDK libraries. Measured contiguous FP32
last-axis means normalize GPU layout and original-kernel launch metadata to
preserve the vendor's reduction order; the kernel source remains unchanged.
For the measured `2.10.0+metax3.8.1.0` vendor Torch cohort, an explicit
`FLAGOS_VENDOR_TORCH_LIB=/path/to/vendor/torch/lib` also builds the BF16 SiLU
precision exception and measured FP32 softmax/mean exceptions. It also selects
the unchanged published multiply source validated in this MetaX cohort. The
bundle contains only published `libc10_cuda.so` and `libtorch_cuda.so` under the
native-host artifacts. CPU host glue compiles the
two hash-verified published MACA environment headers with their original flag
semantics and calls the original GPU implementations on FlagOS storage. The generated
`BFloat16:metax` SiLU and `Float:metax` softmax/mean clauses apply only when their
typed entries are installed.
Build and runtime verify the numerical assets, schema ABI and official CPU core;
no vendor CPU Torch library is bundled or loaded. The compatibility manifest
records the vendor Torch version and this numerical-library bundle.
The optional cohort's additional installed-wheel tests run with
`python -m pytest tests/manual/test_native_metax_vendor_precision.py -v`.
They require the exact published vendor cohort above; the ordinary MetaX CI
artifact runs its separate 86-case native-host suite without this optional bundle.
On an idle C550 with MACA 3.8.1.3, complete Qwen3-0.6B BF16 eager execution
(60 prefill tokens plus 512 identical teacher-forced decode inputs) has zero
logit error and all 572 top-1 positions aligned. Strict CPU-fallback rejection
is enabled. The native traversal median is 14.067 s against 11.772 s for vendor
Torch, or 83.68% of vendor throughput, over three measured traversals. Separate
GPU attribution accounts for every launch; model capture and legacy host-plan
counters are zero. See the [measured cohort](docs/design/flaggems-build-time-hosts.md#metax-native-host-precision-cohort)
and [issue #832](https://github.com/flagos-ai/Torch-FL/issues/832) for scope.
These results apply to this exact optional cohort. NVIDIA's existing precision
policy is unchanged.

</details>

### Huawei Ascend

Run FlagGems kernels through CANN. Full-model accuracy and performance validation remain open.

<details>
<summary>Huawei Ascend build and validation details</summary>

The Ascend pilot uses the same native-host switches with
`FLAGOS_ACCELERATOR=ascend` and `ASCEND_HOME` pointing at the installed CANN SDK.
It builds the original published FlagTree module-loader utility and submits
original FlagGems kernels through the Ascend runtime, without loading the real
`torch_npu` extension or using boxing. Ascend CI builds a separate opt-in wheel
after testing the ordinary wheel and retains coverage and conformance artifacts.
Full-model accuracy and the 80% vendor-performance gate remain open in
[issue #833](https://github.com/flagos-ai/Torch-FL/issues/833); build coverage is
not evidence of those results. NVIDIA's existing precision policy is unchanged.
The paired benchmark accepts `--device npu:0` for the separate original
`torch-npu` environment and `--device flagos:0` for the installed native-host
wheel. Both use the same BF16 checkpoint, inputs and math settings; HF32 matmul
is rejected by this acceptance harness.

</details>

### Enflame

Review the TOPS build and the Qwen3 performance measurements.

<details>
<summary>Enflame build and validation details</summary>

Enflame builds use `FLAGOS_ACCELERATOR=enflame FLAGOS_BUILD_NATIVE_HOST=1`
with CPU Torch and the pinned published FlagGems/FlagTree wheels. The adapter
packages the TOPS module loader at build time and preserves Enflame's pointwise
kernel ABI through compiled host control. See the
[FlagGems-first Enflame validation](docs/vendors/gcu/flaggems-native-host-validation.md)
for the tested cohort and explicit experiment config. Nine model operators use
FlagGems directly, with FP32 square composed through its multiply. The complete
Qwen3-0.6B comparison on November 18 reached 82.6%/80.7% of vendor
prefill/decode performance with bitwise-identical logits. Post-rebase validation
preserves exact logits but has not stably reproduced the 80% performance gate;
the linked record includes all current measurements.

</details>

### Apple Silicon

On Apple, `torch.compile(model, backend="flagos")` uses Inductor's Metal
codegen and submits to the current FlagOS stream. `torch_fl.native_host.compile`
uses the Apple wheel's compiled operator hosts for inference. See the
[Metal integration](docs/architecture/torch-compile-integration.md#apple-metal).

## Documentation

### Getting Started

- [Installation](docs/getting-started/installation.md) — Platform selection and source builds
- [Quick Start](docs/getting-started/quickstart.md) — Basic usage patterns

### Reference

- [Compatibility Matrix](docs/reference/compatibility.md) — Per-platform capability validation and status
- [Operator Support](docs/reference/operator-support.md) — Per-platform routed-operator support counts
- [Environment Variables](docs/reference/environment-variables.md) — Build and runtime configuration

### Architecture

- [Startup Lifecycle](docs/architecture/startup-lifecycle.md) — Mandatory bootstrap and explicit framework integration activation
- [Distributed Collectives](docs/architecture/distributed-flagcx.md) — ProcessGroupFlagOS, FlagCX, and vendor fallbacks
- [Profiler Integration](docs/architecture/profiler.md) — torch.profiler parity and CUPTI integration
- [torch.compile Integration](docs/architecture/torch-compile-integration.md) — Inductor GPU device registration

### Platform Guides

- [CUDA (NVIDIA)](docs/vendors/cuda/installation.md)
- [MetaX](docs/vendors/metax/installation.md)
- [Ascend (Huawei)](docs/vendors/ascend/installation.md)
- [PPU](docs/vendors/ppu/installation.md)
- [Hygon DCU](docs/vendors/dcu/installation.md)
- [Kunlunxin (Kunlun P800)](docs/vendors/kunlunxin/installation.md)
- [Enflame GCU](docs/vendors/gcu/installation.md)
- [Moore Threads MUSA](docs/vendors/musa/installation.md)
- [D-Robotics BPU](docs/vendors/bpu/installation.md)
- [TsingMicro](docs/vendors/tsingmicro/installation.md)
- [Iluvatar BI-V150](docs/vendors/iluvatar/installation.md)
- [Apple Silicon (MPS)](docs/vendors/mps/installation.md)

### Development

- [Releasing](docs/development/releasing.md) — What a release tag builds and where each wheel is published
- [Testing](docs/development/testing.md) — Test organization, marks, and how to run each suite
- [Integration Harness](docs/development/integration-harness-design.md) — How the per-platform integration manifests are structured

## Contributing

Contributions are welcome in these areas:

- **Operators**: Add missing operators or optimize existing implementations for specific backends.
- **Runtime and platform integration**: Port torch-fl to new accelerators or improve existing backend support.
- **Compiler integration**: Extend torch.compile support, improve Triton codegen, or add new compilation backends.
- **Distributed and profiler work**: Enhance collective communication backends or profiling integration.
- **Tests**: Add operator correctness tests, model integration tests, or performance benchmarks.
- **Documentation**: Improve setup guides, troubleshooting docs, or vendor-specific integration notes.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development workflow, code generation procedures, testing requirements, and PR guidelines.

**All GitHub-facing text must be written in English** — PR titles, PR descriptions, commit messages, issue text, and code review comments. This repository's code, comments, and history are in English, and PRs are reviewed by contributors who do not read other languages.

## Acknowledgements

torch-fl builds on several upstream projects:

- **PyTorch** — The PrivateUse1 extension mechanism and ATen operator surface
- **FlagGems** — Triton-based portable operator kernels
- **Triton** (via FlagTree and vendor distributions) — GPU kernel compilation infrastructure
- **FlagCX** — Heterogeneous collective communication library
- **Vendor runtime and operator libraries** — ACLNN (Ascend), mudnn (MUSA), topsaten (GCU), cu-bridge (MetaX), DTK (DCU), and others

These acknowledgements do not imply endorsement by the named projects or vendors.

## License

torch-fl is licensed under the [Apache License 2.0](LICENSE).
