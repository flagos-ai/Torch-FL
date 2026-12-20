# Torch-FL startup lifecycle

`import torch_fl` claims PyTorch's PrivateUse1 device. This process-wide action
must happen after selecting and preloading the vendor libtorch, but before loading
`torch_fl._C`. On vendors with a private libtorch overlay, import `torch_fl`
before `torch`; reversing that order is unsupported and fails with a diagnostic.

PyTorch also discovers Torch-FL's `torch.backends` entry point at the end of a
bare `import torch`. This path supports fresh processes such as Inductor compile
workers **only when the installed torch core and CUDA assets are already safe to
load before Torch-FL runs**. It cannot retroactively replace a vendor libtorch
core or undo a CUDA hook initialized earlier in PyTorch's import. The supported
startup choices are:

| Environment | Startup | Result |
|---|---|---|
| Any supported build | `import torch_fl` before `import torch` | Torch-FL selects/preloads the runtime, then registers `flagos`. |
| CUDA build with a compatible preloaded runtime | Bare `import torch`, autoload enabled | PyTorch loads Torch-FL's entry point and registers `flagos`, including in a fresh compile worker. |
| Any build with `TORCH_DEVICE_BACKEND_AUTOLOAD=0` | `import torch_fl` explicitly | PyTorch skips **all** backend entry points; explicit Torch-FL import remains available. |
| Vendor core overlay without prior preload | Bare `import torch` | Unsupported: PyTorch has already mapped the wrong core by the time the entry point runs. |

MUSA sets `TORCH_DEVICE_BACKEND_AUTOLOAD=0` before its own PyTorch import so
`torch_musa` cannot claim the one PrivateUse1 slot first. CI also disables
autoload on other images when their vendor plugins or preload requirements make
torch-first import unsafe. This switch is global to all `torch.backends` plugins;
it is not a setting that makes FlagTree, FlagGems or FlagCX optional. If another
plugin has already claimed PrivateUse1, explicit Torch-FL import raises a
diagnostic naming the owner and suggesting `import torch_fl` first or disabling
autoload before starting Python. PyTorch itself wraps entry-point failures in
`Failed to load the backend extension` and suggests the same opt-out.

The import pipeline has five ordered phases:

| Phase | Work | Can be deferred? |
|---|---|---|
| `_phase_conf` | Choose the routing file and startup profile | No; precedes PyTorch import |
| `_phase_preload` | Select vendor libtorch and preload CUDA assets | No; precedes PyTorch import |
| `_phase_claim` | Import PyTorch, load the native extension, claim PrivateUse1 | No |
| `_phase_vendor_compat` | Install vendor shims and FlagGems codegen preparation | No |
| `_phase_ecosystem` | Register operator routes, the CUDA alias and the FlagOS distributed backend | NVIDIA SDK builds can defer host and compiler activation |

The build writes the platform ID and vendor name into `torch_fl/_build_config.py`
as `PLATFORM` and `ACCELERATOR`. The same record carries the compiled kernel
sets and native-host flags. Startup and the compiler read it through
`torch_fl/_platform.py`. Wheels ship a copy of `cmake/flagos_platforms.json` for
name resolution. Older wheel records can resolve their platform from the
accelerator, platform marker, or legacy PPU bundle.

The phases call `torch_fl/accelerator/_loader.py` to preload the vendor
libraries before importing PyTorch and expose the launcher symbols before
loading the native extension. `torch_fl/compat/` owns CUDA device aliases,
the DDP and DataParallel adapters, and the FlagGems and Triton hooks. Each
phase invokes those hooks when the required device and driver state is ready.
`torch.flagos.init()` runs the device-time hooks after the native device
initializes. The Ascend native host shares `compat.flaggems.runtime.configure_vendor`
with the import pipeline to prepare the vendor before installing the launcher.

FlagTree, FlagGems and FlagCX are required parts of a supported Torch-FL
environment. The startup profile does not make them optional, and the minimal
profile still performs FlagGems and distributed setup. It only controls the
framework compatibility hooks described below. A vendor-specific FlagTree wheel
provides the `triton` import package, and a vendor-specific FlagCX wheel is
required for the intended distributed path; see the
[wheel preflight](../reference/compatibility.md) and
[FlagCX architecture](distributed-flagcx.md) for environment compatibility.
FlagCX itself is loaded when a process group is created, after the `flagos`
distributed backend has been registered during import.

By default (`FLAGOS_STARTUP_PROFILE=full`), import activates the same framework
hooks as before: Apex, DDP, DataParallel, `torch.compile`, flex attention and the
BPU compile backend on BPU builds. Each hook reports an independent diagnostic
if it fails; unrelated hooks continue to activate.
`FLAGOS_STARTUP_PROFILE=minimal` skips
those hooks, so a caller can opt in after the mandatory bootstrap:

```python
import torch_fl

torch_fl.activate_optional_integrations("ddp", "compile")
print(torch_fl.optional_integration_status())
```

`activate_optional_integrations` accepts `apex`, `ddp`, `parallel_comm`,
`dataparallel`, `data_parallel`, `compile`, `flex_attention`, and `bpu`. With no
names it activates all of them. Dependencies between hooks are resolved first:
DataParallel needs `parallel_comm`, and flex attention needs `compile`. A second
activation does not patch PyTorch twice. An explicitly requested hook raises if
it fails; `strict=False` reports the failure on stderr and continues. A failed hook is not retried in
the same process because a third-party installation might have partially
modified global PyTorch state. Status values are `inactive`, `active`, or a
`failed: ...` reason. An optional package that is not installed remains
`inactive` and can be activated after installation.

Set the startup profile before importing `torch_fl`. Changing the environment
after import does not undo process-wide patches or replay the bootstrap.

### Lazy initialization for NVIDIA Native Host

Set `FLAGOS_NVIDIA_LAZY_INIT=1` before importing PyTorch to avoid initializing
the GPU driver and FlagGems in CPU-only workers. This option applies to the
NVIDIA SDK Native Host build on CPU PyTorch with the default `full` profile.
It leaves PyTorch backend autoload enabled. The `minimal` profile and other
vendors keep their existing initialization order.

```python
import os

os.environ["FLAGOS_NVIDIA_LAZY_INIT"] = "1"
import torch

x = torch.empty(4, device="flagos:0")
```

Import still claims the device and registers aliases, dispatch, the distributed
backend and the launcher. Counting devices and probing `torch.cuda.is_available()`
through the CUDA alias can contact the driver without activating the compiler
integration. A device properties query, an allocation or an explicit
`torch_fl.native_host.audit()` activates the compiler and precompiled hosts.
Direct ATen factories use the same initializer.
The first caller pays the setup cost, so warm up before timing device work.
Strict routing stays in effect throughout initialization. An activation failure
is remembered for the lifetime of the interpreter. Restart it to retry.
