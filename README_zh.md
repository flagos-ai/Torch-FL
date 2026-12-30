<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

# torch-fl

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10.x-orange.svg)](https://pytorch.org/)
[![CI](https://github.com/flagos-ai/Torch-FL/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/flagos-ai/Torch-FL/actions/workflows/ci.yml?query=branch%3Amain)

**用同一个 PyTorch 设备类型，在 13 个加速器平台上开发。**

[安装](docs/getting-started/installation.md) · [快速开始](#快速开始) · [硬件支持](#硬件支持) · [原生 Host](#实验性-flaggems-原生-host) · [文档](docs/) · [English](README.md)

## 什么是 FlagOS 设备？

FlagOS 是面向多种硬件架构的开源 AI 系统软件栈。**FlagOS 设备（`flagos`）** 是它为 PyTorch 提供的统一设备抽象。

通过 torch-fl，开发者可以在标准 PyTorch API 中统一使用 `device="flagos"`。FlagOS 负责处理底层硬件差异。只要目标平台支持相应的工作负载，同一份 PyTorch 代码就能直接运行，无需针对不同厂商修改。

已适配的平台包括 NVIDIA、华为昇腾、沐曦、海光、平头哥 PPU、昆仑芯、燧原、摩尔线程、清微智能、天数智芯、寒武纪、Apple Silicon 和地平线 BPU。各平台支持程度不同，详见[硬件支持](#硬件支持)和[兼容性矩阵](docs/reference/compatibility.md)。

![PyTorch 通过 flagos 统一访问 13 个平台](docs/assets/flagos-device.svg)

在 Eager 模式下，torch-fl [逐个算子选择执行路径](docs/architecture/)。同一个模型可以同时使用 FlagGems 和厂商内核。

## 快速开始

按[安装指南](docs/getting-started/installation.md)为目标平台安装 torch-fl 和匹配的 PyTorch 2.10.x。在支持 Eager 的设备上，运行一次矩阵乘法和 ReLU，核对输出。

```python
import torch
import torch_fl

x = torch.tensor([[1., -2.], [3., 4.]], device="flagos:0")
y = torch.relu(x @ x)
print(y.cpu().tolist())  # [[0.0, 0.0], [15.0, 10.0]]
```

查看[设备查询、切换与同步示例](docs/getting-started/quickstart.md)。

## 近期新增能力

| 任务 | 适用平台 | 使用方法 |
|---|---|---|
| 捕获并重放确定性推理 | 华为昇腾 | [ACLGraph](docs/getting-started/quickstart.md#aclgraph-on-ascend) 在指定流上捕获前向计算 |
| 捕获并重放 GPU 操作 | NVIDIA、平头哥 PPU、海光 DCU 的 Native Host 构建 | 在 CPU 版 PyTorch 中使用 [`torch.flagos.CUDAGraph`](docs/getting-started/quickstart.md#cuda-graphs-on-native-host)。海光通过 DTK 记录 HIPGraph。 |
| 复用推理权重和处理位置信息 | 华为昇腾 | [BF16 权重预打包](docs/vendors/ascend/installation.md#packed-bf16-projection)与[旋转位置编码](docs/vendors/ascend/installation.md#rotary-position-embedding) |

## 能力

- **训练** — 在支持 Autograd 的设备上运行 Eager 模型，通过 [ProcessGroupFlagOS](docs/architecture/distributed-flagcx.md) 使用集合通信和 DDP。
- **编译与推理** — 用 [`torch.compile`](docs/architecture/torch-compile-integration.md) 编译模型，或在 Eager 模式下使用 [Native Host](#实验性-flaggems-原生-host)。
- **低精度计算** — 通过 Triton TLE 和 FlagTree 运行 [FP8 软件缩放矩阵乘法](docs/reference/dtype-support.md#software-low-precision-gemm)。
- **性能分析** — 使用 [`torch.profiler`](docs/architecture/profiler.md) 查看执行轨迹，结合[算子路由配置](docs/reference/operator-support.md)排查 CPU 回退。

各平台的支持范围和验证结果见[兼容性矩阵](docs/reference/compatibility.md)。

## 硬件支持

| 平台 | 执行路径 | 已验证能力 | 状态 | 指南 |
|---|---|---|---|---|
| NVIDIA CUDA | FlagGems，可选原生精度路径 | Eager、autograd、分布式（FlagCX/NCCL）、profiler（CUPTI）、FlagGems（Python + C++） | **稳定** | [CUDA](docs/vendors/cuda/installation.md) |
| MetaX | FlagGems，可选实验性原生 Host 精度路径 | Eager、autograd | **稳定** | [MetaX](docs/vendors/metax/installation.md) |
| Ascend | 原生 ACLNN 后端，通过 FlagTree（Triton 3.5）使用 FlagGems | Eager、autograd、RNG 套件 | **Beta** | [Ascend](docs/vendors/ascend/installation.md) |
| 平头哥 PPU | 基于 PPU SDK 运行时的 FlagGems | Eager、autograd | **实验性** | [PPU](docs/vendors/ppu/installation.md) |
| 海光 DCU | FlagGems，支持可选的 HCU 原生精度路径 | Eager、autograd、FP16/BF16 AMP、profiler | **Beta** | [DCU](docs/vendors/dcu/installation.md) |
| 昆仑芯 Kunlunxin（P800） | 基于厂商 xdnn 算子库的原生 XPU 后端 | Eager、autograd | **实验性** | [Kunlunxin](docs/vendors/kunlunxin/installation.md) |
| 燧原 GCU | 原生 topsaten 后端，未路由及 int64 算子使用 CPU 回退 | Eager | **实验性** | [GCU](docs/vendors/gcu/installation.md) |
| 摩尔线程 MUSA | FlagGems 优先的 Triton 内核，原生 mudnn 回退，未路由算子使用 CPU 回退 | Eager、FP16/BF16 AMP | **实验性** | [MUSA](docs/vendors/musa/installation.md) |
| 地平线 BPU | 通过 `FLAGOS_BPU_OPLIB` 加载单算子 `.hbm`，未匹配时回退到 CPU | `torch.compile` 图编译、预编译 HBM 推理 | **有限支持** | [BPU](docs/vendors/bpu/installation.md) |
| 清微智能 | 基于 Kuiper TX 运行时的 FlagGems-primary；无厂商原生算子库 | Eager（FlagGems 路由）、RNG（主机抽样内核）、Qwen-Image-2.1 旋转位置编码 | **实验性** | [TsingMicro](docs/vendors/tsingmicro/installation.md) |
| 天数智芯 BI-V150 | FlagGems 优先，辅以 CoreX 原生内核 | Eager | **实验性** | [Iluvatar](docs/vendors/iluvatar/installation.md) |
| 寒武纪 MLU | FlagGems 优先，辅以 CNNL 原生内核 | 暂无公开验证结果 | **实验性** | — |
| Apple Silicon (MPS) | Metal / MPSGraph | 部分 Eager 算子 | **实验性** | [MPS](docs/vendors/mps/installation.md) |

**状态定义：**

- **稳定**：关键路径持续接受测试，并已记录受支持的版本组合。
- **Beta**：主要路径已经验证，但覆盖范围、打包或发布流程尚未稳定。
- **实验性**：已在特定配置、模型或硬件环境中完成验证；接口或构建流程仍可能变化。
- **有限支持**：仅支持特定的执行方式或算子，详见平台指南。

Eager 执行、训练、编译、分布式、profiler、FlagGems 等能力的详细拆分以及真实硬件验证结果，请参阅[兼容性矩阵](docs/reference/compatibility.md)。

## 设计理念

torch-fl 遵循五项原则：

1. **PyTorch 原生接口** — 标准 PyTorch API 无需修改；用户面向 `flagos` 设备编程，而不是使用厂商专用扩展。

2. **统一逻辑设备** — 单一设备名称（`flagos`）抽象厂商差异，平台相关路由在算子层透明完成。

3. **分层算子后端** — 每个操作可以分发到不同实现。路由决策以算子为粒度，而不是以设备或模型为粒度。

4. **优先复用而非重写** — 在 dispatch 和 ABI 边界允许的情况下集成成熟内核与编译器栈，避免重复实现已有能力。

5. **明确能力边界** — 对不支持的操作和 CPU 回退路径进行明确说明，不将其描述为完整原生覆盖；通过状态等级区分已验证支持与实验性集成。

### 执行路径

torch-fl 主要支持三类算子执行策略：

- **跨芯片可移植内核**：FlagGems 内核使用 Triton 编写，经 FlagTree 或其他兼容的编译器后端编译，可在多种加速器架构上复用，无需针对不同硬件重写。

- **厂商原生内核**：直接调用厂商运行时和算子库（ACLNN、mudnn、topsaten），由插件生成对应厂商 C/C++ API 的绑定代码。

- **CPU 回退**：由 CPU 执行当前配置中没有加速路由的算子。

同一平台可以按算子组合多种执行路径。

## 兼容性

| 组件 | 支持范围 | 说明 |
|---|---|---|
| Python | 3.8 或更高版本 | 平台 SDK 和可用 wheel 可能要求更窄的版本范围。 |
| PyTorch | 2.10.x（`>=2.10,<2.11`） | 生成的 ATen 绑定与该次版本线绑定。 |
| FlagGems | 取决于平台 | 仅在平台路由使用 FlagGems 时，从 PyPI 或厂商兼容构建安装。 |
| Triton/编译器 | 取决于平台 | 使用所选加速器要求的编译器发行版。 |

### ATen 次版本绑定

torch-fl 根据 PyTorch 内部 ATen 算子注册表生成原生绑定。这些绑定对 C++ ABI 和算子 schema 变化敏感，因此项目固定使用一个 PyTorch 次版本线。当前固定版本线为 **2.10.x**。

使用其他 PyTorch 次版本（例如 2.11.x）会导致构建或运行时失败。同一次版本线内的补丁版本（例如 2.10.0 到 2.10.1）兼容。

厂商 SDK、CUDA toolkit 及其他平台特定版本要求记录在各平台安装指南中。

## 实验性 FlagGems 原生 Host

Native Host 在构建 wheel 时编译启动 FlagGems 内核所需的主机端代码，减少 Eager 推理时的 Python 调用开销。模型仍可按原来的方式运行，无需捕获计算图。详见[构建与验证指南](docs/getting-started/native-host.md)。

[NVIDIA](docs/getting-started/native-host.md#nvidia) · [平头哥](docs/getting-started/native-host.md#t-head-ppu) · [海光](docs/getting-started/native-host.md#hygon) · [沐曦](docs/getting-started/native-host.md#metax) · [华为昇腾](docs/getting-started/native-host.md#huawei-ascend) · [燧原](docs/getting-started/native-host.md#enflame) · [Apple Silicon](docs/getting-started/native-host.md#apple-silicon)

## 文档

### 入门

- [安装](docs/getting-started/installation.md) — 平台选择和源码构建
- [快速开始](docs/getting-started/quickstart.md) — 基本使用方式

### 参考

- [兼容性矩阵](docs/reference/compatibility.md) — 各平台能力验证与状态
- [环境变量](docs/reference/environment-variables.md) — 构建和运行时配置

### 架构

- [分布式集合通信](docs/architecture/distributed-flagcx.md) — ProcessGroupFlagOS、FlagCX 和厂商回退
- [Profiler 集成](docs/architecture/profiler.md) — torch.profiler 对齐与 CUPTI 集成
- [torch.compile 集成](docs/architecture/torch-compile-integration.md) — Inductor GPU 设备注册

### 平台指南

- [CUDA（NVIDIA）](docs/vendors/cuda/installation.md)
- [MetaX](docs/vendors/metax/installation.md)
- [Ascend（华为）](docs/vendors/ascend/installation.md)
- [PPU](docs/vendors/ppu/installation.md)
- [海光 DCU](docs/vendors/dcu/installation.md)
- [昆仑芯 Kunlunxin（P800）](docs/vendors/kunlunxin/installation.md)
- [燧原 GCU](docs/vendors/gcu/installation.md)
- [摩尔线程 MUSA](docs/vendors/musa/installation.md)
- [地平线 BPU](docs/vendors/bpu/installation.md)
- [清微智能](docs/vendors/tsingmicro/installation.md)
- [天数智芯 BI-V150](docs/vendors/iluvatar/installation.md)
- [Apple Silicon (MPS)](docs/vendors/mps/installation.md)

## 参与贡献

欢迎参与以下方向的贡献：

- **算子**：补充缺失算子，或针对特定后端优化现有实现。
- **运行时和平台集成**：将 torch-fl 移植到新加速器，或改进现有后端支持。
- **编译器集成**：扩展 torch.compile 支持、改进 Triton 代码生成或增加编译后端。
- **分布式与 profiler**：增强集合通信后端或 profiling 集成。
- **测试**：增加算子正确性测试、模型集成测试或性能基准。
- **文档**：改进安装指南、故障排查文档或厂商集成说明。

开发流程、代码生成、测试要求和 PR 规范详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

**所有 GitHub 对外文本必须使用英文**，包括 PR 标题、PR 描述、commit message、issue 内容和 code review 评论。本仓库的代码、注释和历史记录均使用英文，PR 也由不阅读其他语言的贡献者审阅。

## 致谢

torch-fl 基于多个上游项目构建：

- **PyTorch** — PrivateUse1 扩展机制和 ATen 算子接口
- **FlagGems** — 基于 Triton 的可移植算子内核
- **Triton**（通过 FlagTree 和厂商发行版）— GPU 内核编译基础设施
- **FlagCX** — 异构集合通信库
- **厂商运行时和算子库** — ACLNN（Ascend）、mudnn（MUSA）、topsaten（GCU）、cu-bridge（MetaX）、DTK（DCU）等

以上致谢不代表所列项目或厂商对 torch-fl 的认可或背书。

## 许可证

torch-fl 使用 [Apache License 2.0](LICENSE) 许可证。
