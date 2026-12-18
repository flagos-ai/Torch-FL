# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PyTorch device aliases for FlagOS runtime stacks."""

import torch

from torch_fl import _env, _platform


def _keep_device_identity_checks_working(real_device, shim):
    """Repair the two torch registries that compare against ``torch.device``.

    Rebinding ``torch.device`` to a Python class (above) is invisible to almost
    everything -- ``isinstance`` still works, and every consumer that only
    *calls* it gets a genuine device back. Two places compare the attribute by
    identity instead, and both silently change behaviour:

    ``torch.fx.graph.add_global`` carves out ``obj != torch.device`` so that a
    device constant is emitted as the bare name ``device(type='cpu')`` and
    resolved through the ``device`` custom builtin. With the attribute swapped,
    the real device class no longer equals it, so the branch falls through to
    the qualified-name HACK path meant for custom ops -- the name is never added
    to the module's globals, and the generated forward dies with
    ``NameError: name 'device' is not defined`` the moment it runs. It is
    ``torch.arange(..., device=x.device)`` that emits such a constant, which is
    how every HF model builds its position ids, so this took out essentially
    every transformer under ``torch.compile``.

    ``torch._dynamo.utils.common_constant_types`` holds the types Dynamo may
    wrap as a ``ConstantVariable``, and it is tested with ``type(obj) in ...``.
    Reading ``tensor.device`` while tracing then asserts with "Cannot construct
    ``ConstantVariable`` for value of type ``torch.device``".

    Both registries are keyed on objects rather than rebuilt per call, so they
    can be corrected in place once, here. Re-running this is harmless.
    """
    from torch.fx.graph import _register_custom_builtin

    # Point the builtin at the shim: `add_global` skips the qualified-name path
    # for anything not defined under `torch`, so the shim reaches the normal
    # branch and the name lands in the generated module's globals. Calling it
    # still yields a real device, which is all the generated code needs.
    _register_custom_builtin("device", "from torch import device", shim)

    # Dynamo compares `type(obj)`, and a constructed device is always the real
    # C type whatever `torch.device` currently names -- so it is the real class
    # that has to be in the set.
    from torch._dynamo.utils import common_constant_types

    common_constant_types.add(real_device)


# Whether install_alias has taken over torch.cuda, i.e. whether every
# "cuda" this process reports is the flagos device wearing a CUDA name. Read by
# torch_fl.compat.triton.stand_down_foreign_drivers. Stays False on a build
# with real CUDA, where cuda means cuda.
_active = False


# Device strings that have to mean the flagos device on this build, keyed by the
# accelerator the build record holds -- the vendor, which is also what the
# lookup below passes. "cuda" is on every row: it is the name the ecosystem
# hardcodes.
# The second entry on a row is the vendor's *own* torch device name, which the
# vendor's Triton/FlagGems integration hands to torch.device but which is not
# registered here -- torch_fl claims PrivateUse1 as "flagos" and never imports
# the vendor package (torch_musa / torch_txda) that would register it.
#
#   mthreads   torch_musa's device, and FlagGems' own device.name.
#   tsingmicro FlagTree's TsingMicro Triton driver resolves its active device as
#              torch.device("txda", ...) (triton/backends/tsingmicro/driver.py),
#              and FlagGems' tsingmicro VendorDescriptor names the device "txda"
#              too. That call happens at *import* of flag_gems, from Triton's
#              hint manager, so leaving "txda" out does not merely mistype a
#              tensor: `import flag_gems` raises and every flaggems-routed op
#              on TsingMicro is unreachable.
#   cambricon  Triton's mlu driver builds its autotune scratch as
#              torch.empty(..., device='mlu') and reports the device interface
#              as torch.device("mlu", torch.mlu.current_device())
#              (triton/backends/mlu/driver.py). torch_mlu would have registered
#              the name; this build does not install torch_mlu, so the alias is
#              what keeps the benchmark step of every autotuned FlagGems kernel
#              from dying with "Expected one of cpu, cuda, ... device type at
#              start of device string: mlu". Deliberately NOT "cuda": MLU has no
#              CUDA runtime, and a flagos tensor here is cnrt memory, so
#              reinterpreting a device string as CUDA would be wrong rather than
#              merely unhelpful.
_VENDOR_DEVICE_ALIASES = {
    "mthreads": ("cuda", "musa"),
    "tsingmicro": ("cuda", "txda"),
    "cambricon": ("mlu",),
}

# The CUDA probe as it stands when the alias decision is made: torch's own
# answer, or the constant-True probe a CUDA-ABI vendor compat layer installed
# (`patch_torch_cuda_for_flagos` and the MetaX/DCU equivalents), and before
# `install_alias` itself replaces the attribute. `has_real_cuda`
# answers from this captured probe.
_cuda_probe = None
_tensor_cuda_alias = None
_native_cuda_tensor_transfers = None


def has_real_cuda() -> bool:
    """Whether a genuine CUDA runtime is reachable through ``torch.cuda``.

    This may come from native PyTorch or a vendor driver shim on CPU PyTorch.
    CUDA Tensor operations additionally require an ATen CUDA allocator.
    After the probe is captured, `install_alias` may write
    ``lambda: flagos.device_count() > 0`` and `_patch_native_cuda_probe` writes
    ``torch.flagos.is_available``, both of which answer True on any build with a
    flagos device, whether or not a CUDA runtime exists.

    Reading the alias's own probe instead answers yes on exactly the builds the
    alias exists for. Measured on MUSA with the redirect in place and this guard
    reading it: nothing past the guard ran, ``torch.cuda.current_device()``,
    ``synchronize``, ``device_count`` and ``get_device_properties`` all stayed
    torch's, and dynamo's ``cuda_extra_check`` -- which calls
    ``torch.cuda.current_device()`` -- landed in ``torch.cuda._lazy_init`` and
    raised ``AssertionError: Torch not compiled with CUDA enabled``, so
    ``torch.compile(model, fullgraph=True)`` could not compile at all.

    The answer is captured while it still means that, not read live: by the time
    anything else asks, torch_fl may own the attribute.
    """
    return bool(_cuda_probe())


def _install_tensor_cuda_alias(flagos_type: str) -> None:
    global _tensor_cuda_alias

    def _tensor_cuda(
        self, device=None, non_blocking=False, *, memory_format=torch.preserve_format
    ):
        if device is None:
            index = None
        elif isinstance(device, int):
            index = device
        else:
            requested = torch.device(device)
            if requested.type not in ("cuda", flagos_type):
                raise RuntimeError(f"Expected a CUDA device, but got: {requested}")
            index = requested.index
        # An omitted index follows the current FlagOS device.
        target = torch.device(flagos_type, index)
        return self.to(target, non_blocking=non_blocking, memory_format=memory_format)

    _tensor_cuda_alias = _tensor_cuda
    torch.Tensor.cuda = _tensor_cuda


def tensor_transfers_are_aliased() -> bool:
    """Return whether the installed Tensor.cuda method targets FlagOS."""
    return torch.Tensor.cuda is _tensor_cuda_alias


def _cuda_allocator_registered() -> bool:
    return torch._C._dispatch_has_kernel_for_dispatch_key(
        "aten::empty.memory_format", "CUDA"
    )


def has_native_cuda_tensor_transfers() -> bool:
    """Report the native transfer capability seen when installing CUDA aliases.

    A device-only SDK library can register an allocator after this check. On
    CPU PyTorch that registration does not initialize the ATen CUDA hooks.
    """
    if _native_cuda_tensor_transfers is None:
        return has_real_cuda() and _cuda_allocator_registered()
    return _native_cuda_tensor_transfers


def install_alias(flagos) -> None:
    """Make ``device="cuda"`` mean the flagos device when there is no real CUDA.

    Most of the PyTorch ecosystem hardcodes ``"cuda"``: ``model.cuda()``,
    ``device_map="cuda"``, ``torch.device("cuda")`` in example scripts, and
    ``torch.cuda.is_available()`` as the "do I have an accelerator" test. On a
    vendor backend built without CUDA (Ascend), every one of those raises
    ``AssertionError: Torch not compiled with CUDA enabled`` -- so code that runs
    unmodified elsewhere has to be edited to say ``"flagos"``.

    This rewrites ``cuda`` device *arguments* to the flagos device, so that
    hardcoded-``cuda`` code lands on the accelerator that is actually present.

    Preserve native CUDA Tensor methods by default when an ATen CUDA allocator
    is registered. With ``FLAGOS_ALIAS_CUDA_TRANSFERS=1``, alias
    ``Tensor.cuda()`` and transfers that use it, such as ``Module.cuda()``.
    The NVIDIA driver shim on CPU PyTorch can expose CUDA probes and streams
    without a CUDA allocator, so it needs this transfer alias by default.

    Opt out with ``FLAGOS_ALIAS_CUDA=0`` -- worth doing if you need
    ``device="cuda"`` to keep failing loudly rather than silently redirecting.
    """
    # This runs after the vendor CUDA facade is ready and before the alias
    # or the compile integration replaces the live probe.
    global _cuda_probe, _native_cuda_tensor_transfers
    _cuda_probe = torch.cuda.is_available
    _native_cuda_tensor_transfers = None
    if not _env.flag("FLAGOS_ALIAS_CUDA", True):
        return

    _flagos_type = torch._C._get_privateuse1_backend_name()
    _native_cuda_tensor_transfers = False
    # The Native Host driver probe reports hardware, not an ATen CUDA allocator.
    if has_real_cuda() and not (
        _platform.build_info().uses_nvidia_sdk and not torch._C._has_cuda
    ):
        _native_cuda_tensor_transfers = _cuda_allocator_registered()
        if (
            _env.flag("FLAGOS_ALIAS_CUDA_TRANSFERS", False)
            or not _native_cuda_tensor_transfers
        ):
            _install_tensor_cuda_alias(_flagos_type)
        return

    # From here on, every "cuda" this process sees is this alias. Anything that
    # treats torch.cuda as a hardware probe has to be told, because it can no
    # longer distinguish the accelerator from a CUDA device that does not exist;
    # see torch_fl.compat.triton.stand_down_foreign_drivers.
    global _active
    _active = True

    from torch.overrides import TorchFunctionMode

    _orig_device = torch.device

    def _remap(dev):
        """Vendor accelerator aliases -> flagos; everything else untouched."""
        if isinstance(dev, str):
            aliases = _VENDOR_DEVICE_ALIASES.get(
                _platform.build_info().vendor, ("cuda",)
            )
            for alias in aliases:
                if dev == alias:
                    return _flagos_type
                if dev.startswith(f"{alias}:"):
                    return f"{_flagos_type}:{dev[len(alias) + 1 :]}"
            return dev
        if isinstance(dev, _orig_device) and dev.type == "cuda":
            # `dev.index` is passed through even when it is None, which is the
            # whole point: an index-less target means "the current device", and
            # torch resolves that through the privateuse1 device guard, honouring
            # `set_device`. Forcing 0 here instead sent every rank of a
            # multi-rank job to flagos:0 -- and only through the `torch.device`
            # object, because the str branch above already leaves the index to
            # torch. `nn.Module.to("cuda")` reaches this branch, since
            # `_parse_to` turns its argument into a device object first.
            return _orig_device(_flagos_type, dev.index)
        return dev

    # A TorchFunctionMode, not a wrapper around torch.device.
    #
    # Wrapping torch.device is not enough and was tried first: factory functions
    # parse their `device=` argument in C++ (THPDevice / the argument parser), so
    # `torch.randn(4, device="cuda")` never reaches a Python torch.device call and
    # still dies in torch.cuda._lazy_init. A torch-function mode sits above the
    # C++ parser and sees the keyword before it is resolved, which catches every
    # factory uniformly -- randn, zeros, empty, tensor, arange, and `.to()`.
    #
    # Pushed permanently onto the mode stack at import. That is unusual but
    # intended: the alias has to hold for the whole process, not a `with` block.
    # `__torch_function__` runs on every op, so the body is kept to a dict lookup
    # and a `str.startswith` on the miss path.
    class _CudaAliasMode(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            dev = kwargs.get("device")
            if dev is not None:
                remapped = _remap(dev)
                if remapped is not dev:
                    kwargs = {**kwargs, "device": remapped}
            # Positional device, as in `Tensor.to("cuda")`.
            elif args and func is torch.Tensor.to:
                remapped = _remap(args[1]) if len(args) > 1 else None
                if remapped is not None and len(args) > 1 and remapped is not args[1]:
                    args = (args[0], remapped) + args[2:]
            return func(*args, **kwargs)

    if _platform.build_info().uses_nvidia_sdk and _env.flag(
        "FLAGOS_ALIAS_CUDA_FACTORIES"
    ):
        from functools import wraps

        from torch.utils._device import _device_constructors

        def wrap_device(fn, positional=False):
            @wraps(fn)
            def call(*args, **kwargs):
                if "device" in kwargs:
                    kwargs["device"] = _remap(kwargs["device"])
                elif positional and len(args) > 1:
                    dev = _remap(args[1])
                    if dev is not args[1]:
                        args = (args[0], dev, *args[2:])
                return fn(*args, **kwargs)

            return call

        # Populate PyTorch's identity-based set before wrapping the public
        # factories. Default-device contexts still see the original functions.
        constructors = _device_constructors()
        for module in (torch, torch.fft, torch.nested):
            for name, fn in list(vars(module).items()):
                if (
                    not name.startswith("_")
                    and callable(fn)
                    and (fn in constructors or name.endswith("_like"))
                ):
                    setattr(module, name, wrap_device(fn))
        for name in (
            "new_empty",
            "new_empty_strided",
            "new_ones",
            "new_zeros",
            "new_full",
            "new_tensor",
        ):
            setattr(torch.Tensor, name, wrap_device(getattr(torch.Tensor, name)))
        torch.Tensor.to = wrap_device(torch.Tensor.to, positional=True)
    else:
        torch._C._push_on_torch_function_stack(_CudaAliasMode())

    # torch.device("cuda") itself, for code that builds the device object first
    # and only later passes it to a factory (transformers' device_map does this).
    # torch.device is a C type and cannot be subclassed, so wrap the constructor;
    # isinstance(x, torch.device) must keep working, hence __instancecheck__.
    class _DeviceMeta(type):
        def __instancecheck__(cls, obj):
            return isinstance(obj, _orig_device)

    class device(metaclass=_DeviceMeta):  # noqa: N801  (mirrors torch.device)
        def __new__(cls, *args, **kwargs):
            if args:
                args = (_remap(args[0]),) + args[1:]
            elif "device" in kwargs:
                kwargs = {**kwargs, "device": _remap(kwargs["device"])}
            return _orig_device(*args, **kwargs)

    # Pickle resolves a class by its qualified module name. Local classes
    # are unreachable by that name, so this class is published as torch.device.
    # That costs more than hand-pickling a device: Inductor pickles the graph
    # module to build its FX graph cache key, and a device constant in the graph
    # brings this class along, so every compile hits BypassFxGraphCache ("Failed
    # to pickle cache key") and recompiles from scratch. Naming it ``torch.device``
    # -- which is exactly what the next line makes it -- makes that lookup find
    # this same object, so the reference round-trips.
    device.__module__ = "torch"
    device.__qualname__ = "device"
    device.__name__ = "device"

    torch.device = device
    _keep_device_identity_checks_working(_orig_device, device)

    _install_tensor_cuda_alias(_flagos_type)
    if _platform.build_info().uses_nvidia_sdk:
        # Serialization resolves a CUDA location via this helper before constructing
        # a device. The CUDA helper rejects the already aliased device type.
        torch.cuda._utils._get_device_index = flagos._utils._get_device_index
        if _env.flag("FLAGOS_COMPAT_COSMOS"):
            # Cosmos uses explicit FP32 autocast for its timestep MLP. Keep
            # CUDA's dtype checks, then enter the PrivateUse1 dispatch key.
            from functools import wraps

            init_amp = torch.amp.autocast.__init__

            @wraps(init_amp)
            def init_alias_amp(self, device_type, *args, **kwargs):
                init_amp(self, device_type, *args, **kwargs)
                if device_type == "cuda":
                    self.device = _flagos_type

            torch.amp.autocast.__init__ = init_alias_amp

            # Generator parses its device in C++ outside TorchFunctionMode.
            # Return the actual generator so random operators consume its
            # Philox offset and CPU callers retain their usual state format.
            original_generator = torch.Generator

            class _GeneratorMeta(type):
                def __instancecheck__(cls, obj):
                    return isinstance(obj, original_generator)

            class Generator(metaclass=_GeneratorMeta):
                def __new__(cls, device="cpu"):
                    target = _remap(device)
                    if target is not device:
                        index = _orig_device(target).index
                        return torch.ops.torch_fl_rng.make(
                            flagos.current_device() if index is None else index
                        )
                    return original_generator(device=target)

            Generator.__module__ = "torch"
            Generator.__qualname__ = "Generator"
            torch.Generator = Generator

    # `torch.cuda.is_available()` is the ecosystem's "have I got an accelerator"
    # probe, and gating on it is what sends code down the CPU path. Report the
    # flagos device count so that probe finds the accelerator that is there.
    #
    # Left alone: is_bf16_supported, get_device_capability, and the rest of
    # torch.cuda -- the vendor shim already owns those, and overriding them here
    # would fight it.
    torch.cuda.is_available = lambda: flagos.device_count() > 0
    torch.cuda.device_count = flagos.device_count
    torch.cuda.current_device = flagos.current_device
    torch.cuda.set_device = flagos.set_device
    torch.cuda.synchronize = flagos.synchronize
    # Once is_available() says yes, dynamo's CudaInterface.get_device_properties
    # is called for every device while building compilation metrics, and the
    # stock one goes through torch.cuda._lazy_init -> "Torch not compiled with
    # CUDA enabled". Point it at the flagos properties instead.
    torch.cuda.get_device_properties = flagos.get_device_properties


def is_active() -> bool:
    """Return whether the compatibility layer aliases the CUDA device namespace."""
    return _active
