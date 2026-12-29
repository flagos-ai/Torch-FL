# Experimental FlagGems Native Host guide

Native Host compiles the host-side code that launches supported FlagGems kernels
when the wheel is built. Your model can keep running in PyTorch eager mode.
Graph capture is optional and has separate hardware requirements.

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
activation. See the [backend launch contract](../design/flaggems-build-time-hosts.md#backend-launch-contract)
for its boundary and wheel preflight command.

Call `torch_fl.native_host.require_native_enqueues()` before inference to
reject Python-argument submissions through the Native Host launcher for the
life of the process. The error names the blocked kernel. The function
`torch_fl.native_host.enqueue_origins()` reports prior submissions by origin.

## NVIDIA

Build a Native Host wheel for CPU-only PyTorch and compare eager inference with graph capture on H100.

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

Use [CUDA Graphs on Native Host](quickstart.md#cuda-graphs-on-native-host)
to capture and replay deterministic inference with CPU-only PyTorch.

This opt-in build uses Cython 3.2.4 and a CUDA toolkit. The generated hosts and
the common launcher are installed with the wheel and activated on import.
Eager inference uses the generated operator hosts under `torch.no_grad()`.
Generated ATen entries bind directly to matching typed hosts at import time;
warm admitted calls avoid generic argument packing and host-name lookup.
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
[paired validation procedure](../design/flaggems-build-time-hosts.md#vendor-logit-acceptance).

### Precision and validation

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
See the [precision policy](../design/flaggems-build-time-hosts.md#native-vendor-precision-exceptions)
for cohort requirements, audit evidence and limitations.

### Graph-mode comparison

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
[build-time host design and validation](../design/flaggems-build-time-hosts.md)
for the current H100 evidence, compatibility requirements and performance tradeoffs.

### Earlier capture-based experiment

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

See the [native host design](../design/flaggems-native-host-programs.md)
and `benchmarks/host_compiler/qwen_eager.py` for full-model validation and its
limitations. The feature does not enable boxing or replace uncovered operations
with Inductor-generated kernels.

## T-Head PPU

With a T-Head Native Host wheel and CPU-only PyTorch, use
[`torch.flagos.CUDAGraph`](quickstart.md#cuda-graphs-on-native-host)
to replay deterministic operations. Warm up on a non-default stream and keep
input tensors at the same addresses across replays.

## Hygon

On a Hygon Native Host wheel, [`torch.flagos.CUDAGraph`](quickstart.md#cuda-graphs-on-native-host) records a HIPGraph through DTK.

Check DTK stream handling, numerical agreement and the remaining latency regressions.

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
[Hygon validation report](../design/hygon-native-host-validation.md).

## MetaX

MetaX records deterministic operations on MACA streams through the shared
[graph API](quickstart.md#cuda-graphs-on-native-host). Keep replay inputs at
stable addresses and warm up the kernels before capture.

Configure MACA and inspect the optional precision results on C550.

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
counters are zero. See the [measured cohort](../design/flaggems-build-time-hosts.md#metax-native-host-precision-cohort)
and [issue #832](https://github.com/flagos-ai/Torch-FL/issues/832) for scope.
These results apply to this exact optional cohort. NVIDIA's existing precision
policy is unchanged.

## Huawei Ascend

Run FlagGems kernels through CANN. Full-model accuracy and performance validation remain open.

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

## Enflame

Review the TOPS build and the Qwen3 performance measurements.

Enflame builds use `FLAGOS_ACCELERATOR=enflame FLAGOS_BUILD_NATIVE_HOST=1`
with CPU Torch and the pinned published FlagGems/FlagTree wheels. The adapter
packages the TOPS module loader at build time and preserves Enflame's pointwise
kernel ABI through compiled host control. See the
[FlagGems-first Enflame validation](../vendors/gcu/flaggems-native-host-validation.md)
for the tested cohort and explicit experiment config. Nine model operators use
FlagGems directly, with FP32 square composed through its multiply. The complete
Qwen3-0.6B comparison on November 18 reached 82.6%/80.7% of vendor
prefill/decode performance with bitwise-identical logits. Post-rebase validation
preserves exact logits but has not stably reproduced the 80% performance gate;
the linked record includes all current measurements.

## Apple Silicon

On Apple, `torch.compile(model, backend="flagos")` uses Inductor's Metal
codegen and submits to the current FlagOS stream. `torch_fl.native_host.compile`
uses the Apple wheel's compiled operator hosts for inference. See the
[Metal integration](../architecture/torch-compile-integration.md#apple-metal).
