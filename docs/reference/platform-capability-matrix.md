# Platform capability matrix

The fourteen `FLAGOS_ACCELERATOR` values, what each is, and what it actually
supports. The tree layout made this "obvious" to maintainers but hid the
asymmetries — PPU is Python-only, TsingMicro's Python compat is a Qwen-Image-2.1
rope shim only, `soft_lowp` is aten-only, and CI covers ten of the fourteen — so
this page is the authoritative answer.

The directory inventory at the end is machine-checked by
`tests/unit/test_platform_capability_matrix.py`; update it with the directories
when a platform gains or loses one.

## Matrix

| lane (`FLAGOS_ACCELERATOR` id) | Kind | runtime dir | aten backend | Python compat | conf routes | CI |
|---|---|---|---|---|---|---|
| `nvidia` | FlagGems-primary on CUDA | `nvidia` | FlagGems, optional native precision | `nvidia` | 2035 | yes |
| `thead` | FlagGems-primary on the PPU runtime | `nvidia` | FlagGems | `thead` | 2045 | yes |
| `metax` | FlagGems-primary on MACA | `metax` | FlagGems, optional AOT native hosts | `metax` | 2045 | yes |
| `hygon` | FlagGems and DTK rocFFT | `nvidia` (+ DTK-core shim) | `hygon` (rocFFT), FlagGems, optional AOT native hosts | `hygon` | 2045 | yes |
| `kunlunxin` | vendor-native (xdnn op library) | `kunlunxin` | `kunlunxin` | `kunlunxin` (FlagGems shim only) | 2045 | yes |
| `ascend` | vendor-native (ACLNN) | `ascend` | `ascend` | `ascend` | 2045 | yes |
| `enflame` | vendor-native (topsaten) | `enflame` | `enflame` | `enflame` | 2045 | yes |
| `mthreads` | vendor-native (mudnn) | `mthreads` | `mthreads` | `mthreads` (stream/event only) | 2045 | yes |
| `tsingmicro` | FlagGems-primary on the Kuiper TX runtime | `tsingmicro` | `tsingmicro` (RNG kernels only; ops otherwise FlagGems) | `tsingmicro` (Qwen-Image-2.1 rope shim only) | 81 | no |
| `drobotics` | vendor-native (compiled single-op .hbm artifacts) + graph compile | `bpu` | `bpu` (native S600 VPU kernels; needs `S600OPS_LIB`/`S600OPS_ROOT`) | `bpu` | 2045 | no |
| `iluvatar` | FlagGems-primary + native vendor kernels | `iluvatar` | `iluvatar` (FlagGems register + ixdnn/ixblas native kernels) | — (no dir) | 2045 | yes |
| `apple` | vendor-native (Metal / MPSGraph) | `apple` | `apple` (MPSGraph-first: 37 native routes) | `apple` (stream/event only) | 2045 | yes |
| `cambricon` | vendor-native (cnrt runtime; FlagGems-primary, CNNL kernels pending) | `cambricon` | `cambricon` (FlagGems register only; CNNL kernels pending) | `cambricon` | 2045 | no |
| `biren` | vendor-native (SUPA, suBLAS and suDNN Eager) | `biren` | `biren` (twelve generated functional routes for Half, Float and BFloat16) | — (no dir) | 2045 | no |

Column notes:

- **Kind** is the operator path the build selects (see
  `cmake/flagos_platforms.json` for the per-platform kernel-switch defaults).
  The ordinary CUDA, T-Head, MetaX and Hygon wheels use the FlagGems routes in
  their shipped configuration. Operators with no device route reach
  `cpu_fallback`.
- **runtime dir** is the `csrc/runtime/accelerator/<dir>` whose sources the
  device runtime is built from. `dcu` reuses `cuda` (DTK's CUDA compatibility
toolkit) and adds `dcu/` for its DTK-core ABI shim; `ppu` reuses `cuda` too.
  `kunlunxin` has its own `kunlunxin/` dir, built on the XPU SDK's native
  `libxpurt` runtime rather than the CUDA-shaped surface. `iluvatar` has its
  own `iluvatar/` dir too, and for the same reason: the wheel links the CPU
  torch, so the stream half cannot come from `c10::cuda` the way the shared
  `cuda` sources take it. `iluvatar/` builds the CUDA sources against corex's
  runtime and keeps its own per-device stream registry.
- **aten backend** is the `csrc/aten/backends/<dir>` vendor kernel tree, when one
  exists. `flagos/` (the Python op caller) and `soft_lowp/` (the software
  low-precision matmul path shared by DCU/MetaX) are shared, not per-platform.
  `iluvatar` has a directory holding two registration `.inc` files — the
  generated `iluvatar_flaggems_register.inc` (the FlagGems Python/Triton routes,
  the platform default) and the native `iluvatar_register.inc` backed by
  `generated/iluvatar_kernels.cc` — whose kernels call corex's CUDA-named C ABI
  (`cudnn.h` → ixdnn, `cublas_v2.h` → ixblas) directly on the flagos
  `data_ptr()`, with no device retag and no CUDA dispatch key. The two sets are
  disjoint: FlagGems stays primary (an op in the FlagGems ceiling routes
  `flaggems`, and its native kernel is reachable only through an explicit
  `FLAGOS_FORCE_BACKEND=vendor` / `FLAGOS_OP_<name>=iluvatar` override — the
  runtime dtype escape has no `USE_ILUVATAR` arm), and the native kernels serve
  the ops FlagGems does not cover.
- **conf routes** is the number of `op = backend` entries in
  `torch_fl/configs/backends_<platform>.conf`. The generated vendor set has
  2045 entries, including five additional Ascend aliases that remain `none` on
  other vendors. NVIDIA retains its 2034-entry base set and TsingMicro its
  81-entry selection. These totals include `none`; they do not measure native
  operator coverage.
- **CI** is whether `.github/configs/<platform>.yml` and a platform pipeline job
  exist.

## Shared kernel sets

The platform table (`cmake/flagos_platforms.json`) defines the default
`vendor`, `flaggems`, `flaggems_cpp`, and `tileops` kernel sets. The
wheel's `_build_config.py` and `compatibility.json` record the sets CMake
actually selected after checking the SDK.

## Known gaps

- **CUDA** routes operators through FlagGems according to
  `backends_nvidia.conf`. An opt-in native precision module can serve the dtype
  exceptions declared there. Unrouted operators use `cpu_fallback`.
- **BPU** has no aten backend and an empty conf: its unit of execution is a whole
  compiled graph, so eager ops reach `cpu_fallback` and acceleration comes from
  the `torch.compile(backend="bpu")` path.
- **MPS** (Apple Silicon) has the device runtime floor — allocate, copy,
  synchronize and real Metal streams/events work — plus the MPSGraph operator
  layer: 37 routes reach the PrivateUse1 `mps` slot — `abs`, `neg`,
  the elementwise `add`/`sub`/`mul`/`div` tensor and scalar forms (with aten's
  `alpha` and the float-only dtype gate `div.Tensor` needs to keep PyTorch's
  promotion), `reciprocal`, `silu` and `silu_backward`, `sigmoid`, `exp`, `log`,
  `rsqrt`, `sqrt`, `tanh`, `erf`, the `pow.Tensor_Scalar` form, the
  `sum`/`mean`/`_softmax` reductions, `native_layer_norm`, `native_batch_norm`,
  `convolution_overrideable`, `embedding`, `index_select`, `gather`, `take`,
  `cat`, `where.self`, `masked_fill.Scalar`, `masked_fill.Tensor`, `mm` and
  `bmm` — and everything else reaches
  `cpu_fallback`. The operator layer is MPSGraph-first
  with a hand-written MSL fallback (see
  `docs/superpowers/specs/2026-10-14-apple-mps-native-backend-design.md`). It is
  native and operates on PrivateUse1 tensors. It has a
  `torch_fl/accelerator/apple/` directory holding only `mps_stream.py` (the
  stream/event wrappers `torch.flagos.Stream` dispatches to), so the Python
  compat column reads "stream/event only". Its CI job runs on the free
  GitHub-hosted Apple Silicon `macos-15` runner
  ([`.github/configs/apple.yml`](../../.github/configs/apple.yml)) rather than a
  vendor image, with no container so the Metal device is visible. The lane runs
  the native operator suite (`pytest tests/integration/ops -m mps`) and the MPS
  runtime contract, including fresh-process boundaries. MPS backward through
  explicit `import torch_fl` is limited
  by [PyTorch issue #161129](https://github.com/pytorch/pytorch/issues/161129):
  autograd can choose a different stream from the MPS device.
- **TsingMicro** has a sparse hand-written conf (81 routes) and no CI job; its
  `torch_fl/accelerator/tsingmicro/` directory holds only the Qwen-Image-2.1
  rotation shim, not a device compat layer.
- **MUSA** has no Python compat module and no compile-only CI job. It does have a
  `torch_fl/accelerator/mthreads/` directory, but it holds only `musa_stream.py` (the
  stream/event wrappers `torch.flagos.Stream` dispatches to) — not a
  `_musa_compat.py`, so the "Python compat" column below reads "stream/event only"
  rather than naming a module.
- **PPU** profiles through the CUPTI tracer but emits no `gpu_memset` activity, which is the
  capability `tests/integration/profiler_support.py` declares for it: a measured 512x512
  matmul trace carries the `kernel`, `gpu_memcpy` and `privateuse1_runtime` categories and no
  `gpu_memset`. That keeps the CUDA-baseline parity group off in `.github/configs/thead.yml` —
  two of its tests need the memset category and one needs a `::`-qualified kernel name, which
  the vendor's `gemm_ktype0_*`/`sum_kernel_*` kernel set does not produce. It also ships no
  `lib/flagos_platform` marker (it uses the `lib_thead/` bundle).
- **Kunlunxin** (Kunlun P800 XPU) is a native vendor backend: its
  `backends_kunlunxin.conf` routes ops to the `kunlunxin` key (the vendor xdnn
  op library), FlagGems or `none`. Its
  `torch_fl/accelerator/kunlunxin/` module is FlagGems glue only — a device-name
  realignment and a `torch.cuda` shim, no operator kernels. Its FlagGems routes are
  the 256 ops two P800 screens left standing (of a 618-op ceiling), listed in
  `KUNLUNXIN_FLAGGEMS_MEASURED`; the platform stays out of
  `FLAGGEMS_PYTHON_PLATFORMS`, because joining that set claims the whole cohort.
  `kunlunxin_flaggems_register.inc` is generated from that same value, so the conf
  and the `m.impl()` line move together. The measurement is the gate, and it is
  what kept 22 silently-wrong and 9 device-poisoning operators off the conf, and
  what rejected three more that a single-profile screen had passed.
- **Iluvatar** (BI-V150 / Tianshu, corex 4.5.0) is FlagGems-primary with a
  native vendor slot. Operators covered by the vendor slot run through
  `csrc/aten/backends/iluvatar/`, whose kernels call corex's CUDA-named C ABI
  (ixdnn/ixblas) directly. Everything FlagGems covers still routes to the
  FlagGems Python/Triton path through FlagTree's iluvatar backend, and the rest
  falls back to `none` (`cpu_fallback`). A BI-V150 overload survey (2026-10-15,
  603-op cohort: the conf's own FlagGems routes) measured **STRICT 380 /
  BASIC_ONLY 66 / FAILED 21 / UNTESTED 136**; the 37 defect ops the previous
  639-op run measured failing are off the FlagGems route (to the native slot or
  to `cpu_fallback`), so the conf routes **603** `flaggems`, not the shared 640
  ceiling (`cat` measured separately in that earlier run, STRICT; in-band here).
  Most of the 37 are the
  `device_name="cuda"` vs `flagos` mismatch the DCU `patch_flaggems_device_name()`
  realignment addresses; adding iluvatar to `_ALIGNED_VENDORS` and re-measuring is
  the follow-up that would return them. It has no CI job and no runner lane — it
  builds locally only — and its wheel carries the local version segment
  `corex4.5.0`. The native kernel cohort is **not yet hardware-revalidated**: the
  ixdnn/ixblas path has a proven end-to-end conv2d result (bit-for-bit vs CPU on
  BI-V150) but the full cohort has not been re-measured.
- **Biren** (SUPA) provides twelve generated functional routes. The operations
  `neg`, `mm`, `bmm` and `addmm` use FP32 suBLAS, while
  `add.Tensor`, `mul.Tensor`, `_softmax`, `gelu` and `native_layer_norm` use
  generated SUPA kernels. Half and BFloat16 inputs and outputs for these nine
  are converted to and from FP32 on the device. Float uses FP32 directly.
  These kernels compute in FP32 and imply nothing about hardware limits, and
  the routes run on the current SUPA stream. The new `sigmoid`, `tanh` and
  `silu` routes use suDNN Eager. Half inputs and BFloat16 SiLU use FP32 on
  the device. Sigmoid and tanh accept BFloat16 directly. Only functional
  out-of-place overloads have generated routes. Direct `out=` forms, in-place variants,
  backward kernels and ReLU (`relu`) are not accelerated, and
  `native_batch_norm` is not a generated route either. Other dtypes and
  unregistered operations can fall back to the CPU. In `addmm`, alpha scales
  the product and beta scales the broadcast bias in FP32 before the output
  conversion. The extension is experimental, and all other routes are `none`.
- **CI covers 10 of 14**: TsingMicro, BPU, Cambricon and Biren have no
  `.github/configs/` entry. Cambricon's platform is complete and builds, but no
  runner carries its hardware yet, so the lane is retired and `pypi_lane` is
  empty — a release job reads its runner label and image from that config file,
  so publishing waits on the runner rather than the code. Iluvatar has a lane of
  its own. MPS gained one with its operator lane, the first
  platform whose hardware job runs on a GitHub-hosted macOS runner rather than a
  vendor image: its config leaves `ci_image` empty and the two consuming
  workflows omit the `container:` key for that value, because a macOS runner
  cannot start a container and the accelerator is the runner's own Metal GPU.
- **Cambricon** (MLU590, neuware 4.6.7) is a native backend over libcnrt, run on
  a stock `torch 2.10.0+cpu` wheel: the vendor plugin torch_mlu is deliberately
  not installed, and the `torch.mlu` / `torch.backends.mlu` / `torch_mlu` surface
  FlagGems and Triton's mlu driver read is synthesized at import time by
  `torch_fl/accelerator/cambricon/_cambricon_compat.py`. Its Triton backend comes
  from the lane's `triton` wheel, not from a `flagtree` package -- there is no
  cambricon flagtree build. The conf routes the full shared FlagGems ceiling
  (**640** `flaggems`) and **1402** `none`, because no CNNL operator kernels exist
  yet: `csrc/aten/backends/cambricon/` holds only the generated FlagGems register,
  and `FLAGOS_CAMBRICON_KERNEL` is deliberately undefined until they land. No
  MLU overload survey has been run, so those 640 routes are "unmeasured", not
  "known good". `torch.compile` has no profile entry, and strided copy and dtype
  cast take the CPU round-trip arms the other native backends use before their
  copy kernels land. There is no profiler tracer (the ladder's `else()` arm
  selects the unavailable one) and no FlagCX pin: the lane publishes FlagCX only
  for neuware 4.4.3 and 4.7.2 while this platform's wheel segment is
  `neuware4.6.7`, and one SDK spelling per platform is the rule.

## Directory inventory

Authoritative membership of the three per-platform trees. Machine-checked
against `os.listdir` by `tests/unit/test_platform_capability_matrix.py`.

- `csrc/runtime/accelerator/`: apple, ascend, biren, bpu, cambricon, enflame, hygon, iluvatar, kunlunxin, metax, mthreads, nvidia, tsingmicro
- `csrc/aten/backends/`: apple, ascend, biren, bpu, cambricon, enflame, flagos, hygon, iluvatar, kunlunxin, metax, mthreads, soft_lowp, tsingmicro
- `torch_fl/accelerator/`: apple, ascend, bpu, cambricon, enflame, hygon, iluvatar, kunlunxin, metax, mthreads, nvidia, thead, tsingmicro
