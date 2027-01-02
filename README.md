# torch-fl

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10.x-orange.svg)](https://pytorch.org/)
[![CI](https://github.com/flagos-ai/Torch-FL/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/flagos-ai/Torch-FL/actions/workflows/ci.yml?query=branch%3Amain)

**One PyTorch device type across 14 accelerator platforms.**

[Install](docs/getting-started/installation.md) · [Quick Start](#quick-start) · [Hardware Support](#hardware-support) · [Native Hosts](#experimental-native-flaggems-hosts) · [Docs](docs/) · [简体中文](README_zh.md)

## What is the FlagOS Device?

The **FlagOS device** (`flagos`) is a unified device abstraction provided by FlagOS, an open-source AI system software stack designed for diverse hardware architectures.

With torch-fl, developers can use `device="flagos"` in standard PyTorch APIs across supported accelerators. FlagOS handles the underlying hardware differences, so the same PyTorch code runs without vendor-specific changes wherever the workload is supported.

Supported platforms include NVIDIA, Huawei Ascend, MetaX, Hygon, T-Head PPU, Kunlunxin, Enflame, Moore Threads, TsingMicro, Iluvatar, Cambricon, Apple Silicon, D-Robotics BPU, and Biren. Support varies by platform. See [Hardware Support](#hardware-support) and the [Compatibility Matrix](docs/reference/compatibility.md).

![One PyTorch device type across multiple platforms](https://raw.githubusercontent.com/flagos-ai/Torch-FL/main/docs/assets/flagos-device.svg)

In eager mode, torch-fl [selects a route for each operator](docs/architecture/), so one model can use both FlagGems and vendor kernels.

## Quick Start

[Install torch-fl](docs/getting-started/installation.md) with the PyTorch 2.10.x build for your platform. On an eager-capable device, run a matrix multiplication followed by ReLU and check the output.

```python
import torch
import torch_fl

x = torch.tensor([[1., -2.], [3., 4.]], device="flagos:0")
y = torch.relu(x @ x)
print(y.cpu().tolist())  # [[0.0, 0.0], [15.0, 10.0]]
```

See the [device selection and synchronization examples](docs/getting-started/quickstart.md).

## Recent additions

| Task | Platform | How to get started |
|---|---|---|
| Capture and replay deterministic inference | Huawei Ascend | Record a forward pass on a dedicated stream with [ACLGraph](docs/getting-started/quickstart.md#aclgraph-on-ascend). |
| Capture and replay GPU operations | Hygon and MetaX wheels, NVIDIA, T-Head PPU and Moore Threads Native Host builds | Use [`torch.flagos.CUDAGraph`](docs/getting-started/quickstart.md#cuda-graphs-on-native-host) with CPU-only PyTorch. Hygon records a HIPGraph through DTK. |
| Reuse projection weights and apply positional embeddings | Huawei Ascend | Try [packed BF16 projections](docs/vendors/ascend/installation.md#packed-bf16-projection) and [rotary position embeddings](docs/vendors/ascend/installation.md#rotary-position-embedding). |

## Capabilities

- **Training** — Run eager models with autograd and use [ProcessGroupFlagOS](docs/architecture/distributed-flagcx.md) for collectives and distributed data parallel training.
- **Compilation and inference** — Compile models with [`torch.compile`](docs/architecture/torch-compile-integration.md) or keep eager execution with [Native Host](#experimental-native-flaggems-hosts).
- **Low precision** — Run [FP8 software scaled GEMM](docs/reference/dtype-support.md#software-low-precision-gemm) with Triton TLE and FlagTree.
- **Profiling** — Inspect [`torch.profiler` traces](docs/architecture/profiler.md) alongside [configured operator routes](docs/reference/operator-support.md) when investigating CPU fallback.

See the [Compatibility Matrix](docs/reference/compatibility.md) for support and validation results by platform.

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
| D-Robotics BPU | Single-op `.hbm` files via `FLAGOS_BPU_OPLIB`, with CPU fallback for unmatched operations | `torch.compile` via hbdk4, prebuilt HBM inference | **Limited** | [BPU](docs/vendors/bpu/installation.md) |
| TsingMicro | FlagGems-primary over the Kuiper TX runtime; no vendor-native operator library | Eager (FlagGems routes), RNG (host-draw kernels), Qwen-Image-2.1 rotary embedding | **Experimental** | [TsingMicro](docs/vendors/tsingmicro/installation.md) |
| Iluvatar BI-V150 | FlagGems with native CoreX kernels | Eager | **Experimental** | [Iluvatar](docs/vendors/iluvatar/installation.md) |
| Cambricon MLU | FlagGems with native CNNL kernels | Validation results pending | **Experimental** | — |
| Apple Silicon (MPS) | Metal / MPSGraph | Selected eager operators | **Experimental** | [MPS](docs/vendors/mps/installation.md) |
| Biren | SUPA, suBLAS and suDNN Eager | Fifteen functional routes for Half, Float and BFloat16, including forward and backward for `sigmoid`, `tanh` and `silu` | **Experimental** | [Biren](docs/vendors/biren/installation.md) |

**Status definitions:**

- **Stable**: Critical paths are continuously tested and the supported version combination is documented.
- **Beta**: The primary path is validated, but coverage, packaging, or release procedures are not yet stable.
- **Experimental**: Validation exists for a specific setup, model, or hardware environment; interfaces or build procedures may change.
- **Limited** — Only selected execution modes or operators are supported. See the platform guide for details.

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

Native Host compiles the launch code for supported FlagGems kernels when you build the wheel. This reduces Python overhead during eager inference without requiring graph capture. See the [build and validation guide](docs/getting-started/native-host.md).

[NVIDIA](docs/getting-started/native-host.md#nvidia) · [T-Head PPU](docs/getting-started/native-host.md#t-head-ppu) · [Hygon](docs/getting-started/native-host.md#hygon) · [MetaX](docs/getting-started/native-host.md#metax) · [Huawei Ascend](docs/getting-started/native-host.md#huawei-ascend) · [Enflame](docs/getting-started/native-host.md#enflame) · [Apple Silicon](docs/getting-started/native-host.md#apple-silicon)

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
- [Biren](docs/vendors/biren/installation.md)

### Development

- [Releasing](docs/development/releasing.md) — What a release tag builds and where each wheel is published
- [Testing](docs/development/testing.md) — Test organization, marks, and how to run each suite
- [Integration Harness](docs/development/integration-harness-design.md) — How the per-platform integration manifests are structured

## Contributing

See [Automated AI review](docs/development/ai-reviewer.md) for the Octopus
review process, maintainer commands and manual merge requirements.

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
