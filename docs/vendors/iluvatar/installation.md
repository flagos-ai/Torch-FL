# Iluvatar BI-V150 CI bring-up

The lane uses the shared integration workflow and
[platform config](../../../.github/configs/iluvatar.yml), with runner label
`ts-v150-cicd-pytorch`. Each job builds and installs the revision under test,
then runs tests against the installed wheel outside the source checkout.

## CPU torch and independent CoreX runtime

Upstream [PR #593](https://github.com/flagos-ai/Torch-FL/pull/593) introduced
`csrc/runtime/accelerator/iluvatar/`, its stream registry, allocator and Python
compatibility layer. It calls the CoreX C ABI without linking vendor
`libtorch_cuda.so` or `libc10_cuda.so`. Build headers, CMake files, core libraries
and the C++ ABI come from the active official CPU torch installation. The
compatibility manifest records C++ ABI true, `bundle_libdir=lib`, and
`vendor_torch_libraries=false` for this image.

`torch==2.10.0+cpu` remains both the Python frontend and the actual runtime
core. Its files are not overwritten and `torch.version.cuda` remains `None`.
The Python shim provides the CUDA-shaped device APIs used by FlagGems/Triton;
it does not turn CPU torch into a CUDA build. Iluvatar remains FlagGems-primary
with native vendor kernels, boxing disabled, and no FlagGems C++ or TileOps.
This CI adaptation changes no operator routes or expected numeric results.

The hook provisions CPU Torch, FlagTree `0.7.1a1+iluvatar3.6`, and FlagGems
`5.4.0` in the isolated `/opt/torch-fl-iluvatar-venv`. It clears inherited
PYTHONPATH and vendor Torch metadata for that job, and runs `pip check`.
The checkout
[verification script](../../../.github/scripts/verify_iluvatar.py) checks the
isolated CPU environment and installed runtime used by CI.

## Host device access

The runtime targets BI-V150 with host driver 5.0.1. The privileged runc
container can access the compute devices and `/dev/itrctl` used by `cuInit`.
The image supplies `libcuda.so.1`, `libixml.so` and `ixsmi` under
`/usr/local/corex`. Triton uses `ixsmi` for clock queries.

## CI image and runtime acceptance

CI follows the `2.3.0` tag of the official COREX 5.0.1 runtime.

```text
harbor.baai.ac.cn/flagos-runtime/flagos-runtime-iluvatar-corex5.0.1:2.3.0
```

The [official release notes](https://flagos-ai.github.io/release-info/zh-cn/runtime/iluvatar-corex5.0.1/) describe the SDK,
compiler and driver layout.

The previous vendor-core lane reached the runner, built a wheel and passed
startup and multi-device groups. Its last completed run
[#1567](https://github.com/flagos-ai/Torch-FL/actions/runs/39248604889) stopped at
the portable group with **3 failed, 233 passed, 1 xfailed**. Those failures are
tracked in [issue #570](https://github.com/flagos-ai/Torch-FL/issues/570): two
float64 matmul cases and one incorrect keepdim mean reduction. These are
historical vendor-core results, not validation of the new CPU-core lane.

The adapted CPU-core lane was exercised in
[run #1584](https://github.com/flagos-ai/Torch-FL/actions/runs/39284684295/job/118168010926)
at revision `a92e8ead5df3148cee084cecbe750a98adda7ebe`. Build, wheel installation,
the CPU-core runtime audit, startup and multi-device checks passed. The portable
group still reported **3 failed, 233 passed, 1 xfailed**, reproducing the same
three cases tracked in #570 after upstream #593.

The runtime audit imports CPU torch before torch_fl, confirms official mapped
core-library paths and no CUDA libtorch linkage, checks the real BI-V150 target
(corex, arch 71, warp 64), and runs Triton addition plus flagos arithmetic. It
runs after the shared environment check and before the remaining test groups.
There are 16 selected groups including this audit; no tests are deselected to
hide #570. Groups after the failing portable group were not reached.

Full hardware acceptance remains pending successful execution of all selected
groups and verification of #570's reproductions. The existing groups cover
environment, startup, multi-device, portable contracts, vendor/FlagGems ops,
RNG, factory, AMP, math-bits, profiler contract/parity, compile, runtime and
FlagGems conformance. AMP follows the capability table's existing guard. Qwen3
inference/training still need a model mount; the DCU communication bridge,
MUSA-specific checks and DCU per-file unit sweep keep their existing scopes.

Use `platform:iluvatar` to select this lane for a PR against main; shared checks
still run. Hardware dispatch for fork PRs follows the trusted-maintainer controls
in [CI controls](../../development/ci-controls.md). A mergeable PR or a successful
image pull alone is not evidence of green hardware CI.

## AOT stream chain

The shared hardware pipeline builds an AOT wheel with
`FLAGOS_BUILD_NATIVE_HOST=1`, the pinned FlagTree driver, and the CoreX SDK
selected by `COREX_PATH`. The launcher uses the published 64-lane warp geometry
and software tensor descriptor layout.

The pipeline runs wheel preflight and installs the artifact in a separate
import directory. The common `test_compiled_stream_chain` then checks eager,
Inductor, and native host submissions on the same non-default stream.
