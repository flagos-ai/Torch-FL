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

"""Unit coverage for TileOPs runtime fallback argument reconstruction."""

import sys
import types

import pytest
import torch

from torch_fl.tileops import runtime

_real_configure_device = runtime.configure_device
_real_import_tileops = runtime.import_tileops


def test_keyword_only_reduction_fallback_preserves_schema():
    """Declined var routes must call ATen with keyword-only keepdim."""
    impl = runtime._reduce_impl(
        object,
        (torch.float16,),
        {"keepdim": True, "correction": True},
        "var.correction",
    )
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)

    got = impl(x, [-1], True, correction=1)
    want = torch.ops.aten.var.correction(x, [-1], correction=1, keepdim=True)

    torch.testing.assert_close(got, want)


def test_keyword_only_reduction_fallback_handles_full_reduction():
    """Unsupported full reductions must not pass keepdim positionally."""
    impl = runtime._reduce_impl(
        object,
        (torch.float16,),
        {"keepdim": True, "correction": True},
        "std.correction",
    )
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)

    got = impl(x, None, True, correction=1)
    want = torch.ops.aten.std.correction(x, correction=1, keepdim=True)

    torch.testing.assert_close(got, want)


def test_fallback_round_trips_nested_tensor_arguments_on_the_originating_device(
    monkeypatch,
):
    cpu_tensor = torch.tensor([0, 1, 2, 3])
    origin = types.SimpleNamespace(type="flagos", index=2)
    transfers = []
    real_to = torch.Tensor.to

    class FlagOSTensor(torch.Tensor):
        @property
        def device(self):
            return origin

        def cpu(self):
            transfers.append(("cpu", self.device.index))
            return self.as_subclass(torch.Tensor)

    def to(tensor, *args, **kwargs):
        if args and args[0] is origin:
            transfers.append(("flagos", origin.index))
            return tensor.as_subclass(FlagOSTensor)
        return real_to(tensor, *args, **kwargs)

    def aten_op(value, *, values):
        nested = values[0]["input"]
        assert value.device.type == nested.device.type == "cpu"
        return torch.stack((value, nested)), [nested + 1, "metadata"]

    monkeypatch.setattr(torch.Tensor, "to", to)
    monkeypatch.setattr(runtime, "_aten_op", lambda overload: aten_op)
    fallback = runtime._make_fallback("relu")
    first, second = (
        (cpu_tensor + offset).as_subclass(FlagOSTensor) for offset in (0, 1)
    )
    stacked, (shifted, metadata) = fallback(first, values=[{"input": second}])

    assert stacked.device is shifted.device is origin
    assert transfers == [("cpu", 2), ("cpu", 2), ("flagos", 2), ("flagos", 2)]
    torch.testing.assert_close(stacked.cpu(), torch.stack((cpu_tensor, cpu_tensor + 1)))
    torch.testing.assert_close(shifted.cpu(), cpu_tensor + 2)
    assert metadata == "metadata"


@pytest.fixture(autouse=True)
def _clear_provider_state(monkeypatch):
    monkeypatch.setattr(runtime, "import_tileops", lambda: object())
    monkeypatch.setattr(runtime, "_instances", {})
    monkeypatch.setattr(runtime, "_ADAPTERS", {})
    monkeypatch.setattr(runtime, "_CONFIGURED_TARGETS", set())
    monkeypatch.setattr(runtime, "_HAS_SELECT_TARGET", None)
    monkeypatch.setattr(runtime, "configure_device", lambda target: None)
    monkeypatch.setattr(runtime, "_tileops_platform", lambda: "cuda")
    yield


def _provider(monkeypatch, targets=(), detected=None):
    dispatch = types.ModuleType("tileops.backend.dispatch")
    dispatch.detect_target = lambda device: (detected or {}).get(device.type)
    registry = types.ModuleType("tileops.backend.registry")
    registry.known_targets = lambda: set(targets)
    registry.BUILDERS = {
        (name, target): object() for name in targets for target in targets
    }
    monkeypatch.setitem(
        __import__("sys").modules, "tileops", types.ModuleType("tileops")
    )
    backend = types.ModuleType("tileops.backend")
    backend.detect_target = dispatch.detect_target
    monkeypatch.setitem(__import__("sys").modules, "tileops.backend", backend)
    monkeypatch.setitem(__import__("sys").modules, "tileops.backend.dispatch", dispatch)
    monkeypatch.setitem(__import__("sys").modules, "tileops.backend.registry", registry)


def _device(kind, index=0):
    return types.SimpleNamespace(type=kind, index=index)


def test_maca_target_uses_cuda_abi_independent_of_name():
    adapter = runtime.get_device_adapter("tileops_maca")
    assert adapter[0] == "cuda"


def test_configure_cuda_abi_needs_no_vendor_stream_lookup(monkeypatch):
    """The native CUDA/MACA stream is usable without a TileLang override."""
    tilelang_adapter = types.ModuleType("tilelang.jit.adapter.base")

    class BaseKernelAdapter:
        get_current_stream_functor = object()

    tilelang_adapter.BaseKernelAdapter = BaseKernelAdapter
    monkeypatch.setattr(runtime, "configure_device", _real_configure_device)
    monkeypatch.setitem(sys.modules, "tilelang.jit.adapter.base", tilelang_adapter)

    before = BaseKernelAdapter.get_current_stream_functor
    runtime.configure_device("tileops_maca")

    assert BaseKernelAdapter.get_current_stream_functor is before


def test_tileops_targets_are_resolved_per_op(monkeypatch):
    dispatch = types.ModuleType("tileops.backend.dispatch")
    dispatch.detect_target = lambda device: "tileops_maca"
    registry = types.ModuleType("tileops.backend.registry")
    registry.known_targets = lambda: {"cuda", "tileops_maca"}
    registry.BUILDERS = {}
    backend = types.ModuleType("tileops.backend")
    backend.detect_target = dispatch.detect_target
    for name, module in (
        ("tileops", types.ModuleType("tileops")),
        ("tileops.backend", backend),
        ("tileops.backend.dispatch", dispatch),
        ("tileops.backend.registry", registry),
    ):
        monkeypatch.setitem(__import__("sys").modules, name, module)
    monkeypatch.setattr(
        runtime, "_detection_device", lambda device: _device("cuda", device.index)
    )
    assert runtime.resolve_target(_device("cuda")) == "tileops_maca"
    assert runtime._provider_target(None, _device("cuda"), "cuda") == "tileops_maca"


def test_constructor_probe_keeps_device_out_of_target_detection(monkeypatch):
    dispatch = types.ModuleType("tileops.backend.dispatch")
    dispatch.detect_target = lambda device: (
        "tileops_maca" if device.type == "cuda" else None
    )
    registry = types.ModuleType("tileops.backend.registry")
    registry.known_targets = lambda: {"cuda", "tileops_maca"}
    backend = types.ModuleType("tileops.backend")
    backend.detect_target = dispatch.detect_target
    for name, module in (
        ("tileops", types.ModuleType("tileops")),
        ("tileops.backend", backend),
        ("tileops.backend.dispatch", dispatch),
        ("tileops.backend.registry", registry),
    ):
        monkeypatch.setitem(__import__("sys").modules, name, module)
    assert runtime.resolve_target(_device("meta"), allow_unclaimed=True) == "cuda"


def test_musa_provider_without_target_api_does_not_claim_cuda(monkeypatch):
    monkeypatch.setattr(runtime, "_tileops_platform", lambda: "musa")
    backend = types.ModuleType("tileops.backend")
    backend.register_detector = object()
    backend.register_kernel_builder = object()
    registry = types.ModuleType("tileops.backend.registry")
    registry.known_targets = lambda: {"musa"}
    registry.BUILDERS = {("ReluFwdOp", "musa"): object()}
    monkeypatch.setattr(runtime, "_provider_backend", lambda: backend)
    monkeypatch.setattr(runtime, "_provider_registry", lambda: registry)
    runtime._HAS_SELECT_TARGET = False
    assert runtime.resolve_target(_device("cuda"), allow_unclaimed=True) is None
    assert runtime.resolve_target(_device("meta"), allow_unclaimed=True) == "musa"


def test_flagos_tensor_selects_a_registered_native_provider(monkeypatch):
    """Provider target tables bridge torch_fl's PrivateUse1 device names."""
    monkeypatch.setattr(runtime, "_tileops_platform", lambda: "musa")
    _provider(monkeypatch, {"musa"}, {"musa": "musa"})
    assert runtime.resolve_target(_device("flagos")) == "musa"
    runtime.register_device_adapter(
        "musa",
        "musa",
        lambda tensor: tensor,
        lambda tensor: tensor,
        lambda index: index,
        lambda index: 0,
    )
    assert runtime.is_tileops_available(_device("flagos"))


def test_explicit_ascend_target_does_not_require_the_upstream_detector(monkeypatch):
    monkeypatch.setattr(runtime, "_tileops_platform", lambda: "ascend")
    registry = types.ModuleType("tileops.backend.registry")
    registry.known_targets = lambda: {"ascend"}
    registry.BUILDERS = {("ReluFwdOp", "ascend"): object()}
    monkeypatch.setattr(runtime, "_provider_registry", lambda: registry)
    monkeypatch.setattr(runtime, "import_tileops", lambda: object())
    assert runtime._build_target("ascend") == "ascend"


def test_explicit_metax_target_accepts_current_registry(monkeypatch):
    monkeypatch.setattr(runtime, "_tileops_platform", lambda: "metax")
    registry = types.ModuleType("tileops.backend.registry")
    registry.known_targets = lambda: {"tileops_maca"}
    monkeypatch.setattr(runtime, "_provider_registry", lambda: registry)
    monkeypatch.setattr(runtime, "import_tileops", lambda: object())
    monkeypatch.setattr(
        runtime,
        "_provider_backend",
        lambda: pytest.fail("registered MetaX target must not require a detector"),
    )
    assert runtime._build_target("metax") == "tileops_maca"


def test_flagos_call_reuses_the_build_target_after_meta_construction_probe(
    monkeypatch,
):
    """A CUDA-ABI provider must bind its meta probe to the physical flagos call."""
    monkeypatch.setattr(runtime, "resolve_target", lambda device=None: None)
    monkeypatch.setattr(runtime, "_registered_targets", lambda: {"tileops_maca"})
    assert (
        runtime._provider_target(None, _device("flagos"), "tileops_maca")
        == "tileops_maca"
    )


def test_meta_construction_probe_uses_the_generated_build_target(monkeypatch):
    """The dispatch closure must not drop the target when construction is on meta."""
    runtime.register_device_adapter(
        "tileops_maca",
        "cuda",
        lambda tensor: tensor,
        lambda tensor: tensor,
    )
    monkeypatch.setattr(runtime, "resolve_target", lambda device=None: None)
    monkeypatch.setattr(
        runtime, "_build_target", lambda *args, **kwargs: "tileops_maca"
    )
    monkeypatch.setattr(runtime, "_registered_targets", lambda: {"tileops_maca"})
    monkeypatch.setattr(runtime, "_check_registered", lambda op_cls, target: None)

    calls = []

    class Op:
        def __init__(self, *, target=None):
            self.target = target

        def __call__(self, x):
            calls.append(self.target)
            return x

    impl = runtime._unary_impl(
        Op,
        (torch.float32,),
        {},
        "relu",
        runtime.provider_device_object("generic", 0),
    )
    x = torch.arange(8, dtype=torch.float32)
    torch.testing.assert_close(impl(x), x)
    assert calls == ["tileops_maca"]


def test_registry_discovery_runs_before_target_selection(monkeypatch):
    """Third-party entry points populate targets after import, not before it."""
    monkeypatch.setattr(runtime, "_tileops_platform", lambda: "metax")
    targets = set()
    registry = types.ModuleType("tileops.backend.registry")

    def ensure_loaded():
        targets.add("tileops_maca")

    registry.ensure_loaded = ensure_loaded
    registry.known_targets = lambda: set(targets)
    monkeypatch.setitem(sys.modules, "tileops.backend.registry", registry)
    monkeypatch.setattr(runtime, "import_tileops", lambda: object())
    assert runtime._registered_targets() == {"tileops_maca"}
    assert runtime._build_target("metax") == "tileops_maca"


def test_op_resolution_falls_back_to_compact_provider_layout(monkeypatch):
    class AllFwdOp:
        pass

    reduction = types.ModuleType("tileops.ops.reduction")
    reduction.AllFwdOp = AllFwdOp
    monkeypatch.setitem(sys.modules, "tileops.ops.reduction", reduction)
    assert (
        runtime._resolve_op_class("tileops.ops.reduction.all_op", "AllFwdOp")
        is AllFwdOp
    )


def test_op_resolution_keeps_generated_split_module(monkeypatch):
    class AllFwdOp:
        pass

    split = types.ModuleType("tileops.ops.reduction.all_op")
    split.AllFwdOp = AllFwdOp
    monkeypatch.setitem(sys.modules, "tileops.ops.reduction.all_op", split)
    assert (
        runtime._resolve_op_class("tileops.ops.reduction.all_op", "AllFwdOp")
        is AllFwdOp
    )


def test_provider_serving_target_supports_settled_target_name():
    op = types.SimpleNamespace(_settled_target="tileops_maca")
    assert runtime._provider_serving_target(op) == "tileops_maca"


def test_target_comes_from_provider_or_platform(monkeypatch):
    monkeypatch.setattr(runtime, "_tileops_platform", lambda: "musa")
    _provider(monkeypatch, {"musa", "cuda"}, {"musa": "musa"})
    runtime.register_device_adapter(
        "musa",
        "musa",
        lambda t: t,
        lambda t: t,
        lambda index: index,
        lambda index: 1000,
    )
    assert runtime.resolve_target(_device("musa")) == "musa"
    assert runtime.is_tileops_available(_device("musa"))


def test_unclaimed_hardware_declines_without_sm90_probe(monkeypatch):
    monkeypatch.setattr(runtime, "_tileops_platform", lambda: "musa")
    assert not runtime.is_tileops_available(types.SimpleNamespace(type="musa", index=0))
    monkeypatch.setattr(runtime, "_tileops_platform", lambda: "cuda")
    assert not runtime.is_tileops_available(types.SimpleNamespace(type="cuda", index=0))


def test_musa_current_stream_is_installed_by_adapter(monkeypatch):
    class BaseKernelAdapter:
        @staticmethod
        def get_current_stream_functor(device=None):
            return lambda: 0

    monkeypatch.setattr(
        runtime,
        "_make_stream_functor",
        lambda kind, stream, fallback: lambda device=None: lambda: 1000,
    )
    adapter = types.ModuleType("tilelang.jit.adapter.base")
    adapter.BaseKernelAdapter = BaseKernelAdapter
    monkeypatch.setattr(runtime, "configure_device", _real_configure_device)
    for name in ("tilelang", "tilelang.jit", "tilelang.jit.adapter"):
        monkeypatch.setitem(__import__("sys").modules, name, types.ModuleType(name))
    monkeypatch.setitem(__import__("sys").modules, "tilelang.jit.adapter.base", adapter)
    runtime.register_device_adapter(
        "musa",
        "musa",
        lambda t: t,
        lambda t: t,
        lambda index: index,
        lambda index: 1000,
    )
    runtime.configure_device("musa")
    assert BaseKernelAdapter.get_current_stream_functor(_device("musa", 2))() == 1000


def test_native_adapter_keeps_storage_and_provides_current_stream():
    runtime.register_device_adapter(
        "musa",
        "musa",
        lambda t: t,
        lambda t: t,
        get_device=lambda index: index,
        get_stream=lambda i: 1000 + i,
    )
    tensor = types.SimpleNamespace(device=_device("flagos", 2))
    assert runtime.prepare_tensor(tensor, "musa") is tensor
    assert runtime.restore_tensor(tensor, "musa") is tensor


def test_cache_separates_provider_targets():
    created = []

    class FakeOp:
        def __init__(self, n, dtype, target=None):
            self.target = target
            created.append(self)

    one = runtime.open_provider_op(FakeOp, "musa", 4, torch.float16)
    two = runtime.open_provider_op(FakeOp, "metax", 4, torch.float16)
    again = runtime.open_provider_op(FakeOp, "musa", 4, torch.float16)
    assert one.target == "musa"
    assert two.target == "metax"
    assert again is not one
    assert [op.target for op in created] == ["musa", "metax", "musa"]


def test_legacy_provider_uses_vendor_kernel_map():
    class LegacyOp:
        def __init__(self):
            self.kernel_map = {"relu": "cuda-kernel"}

        @property
        def default_kernel_map(self):
            return {"relu": "cuda-kernel"}

        @staticmethod
        def _maca_kernel_map():
            return {"relu": "maca-kernel"}

    op = runtime.open_provider_op(LegacyOp, "metax")
    assert op.kernel_map == {"relu": "maca-kernel"}


def test_entry_detects_shape_commitment_on_the_op_class():
    """``inspect.signature(instance)`` only exposes ``__call__``, not the ctor."""

    class LegacyOp:
        def __init__(self, N_total, dtype):
            self.N_total = N_total
            self.dtype = dtype

    entry = runtime._Entry(LegacyOp(8, torch.float16), "cuda")

    assert entry.shape_committed is True


def test_shape_committed_entry_prepares_inputs_and_restores_results(monkeypatch):
    """Legacy providers also need the CUDA-ABI boundary on both sides."""

    class LegacyOp:
        def __init__(self, N_total, dtype):
            self.N_total = N_total
            self.dtype = dtype

        def __call__(self, x):
            assert x == "provider-input"
            return "provider-output"

    prepared = types.SimpleNamespace()
    monkeypatch.setattr(
        runtime,
        "prepare_tensor",
        lambda tensor, target: (
            setattr(prepared, "seen", (tensor, target)) or "provider-input"
        ),
    )
    restored = object()
    monkeypatch.setattr(
        runtime,
        "restore_tensor",
        lambda tensor, target: (
            restored
            if (tensor, target) == ("provider-output", "tileops_maca")
            else pytest.fail("provider output did not cross the adapter boundary")
        ),
    )
    entry = runtime._Entry(LegacyOp(8, torch.float16), "tileops_maca")

    result = entry.invoke(object())

    assert prepared.seen[1] == "tileops_maca"
    assert result is restored


def test_failed_provider_construction_falls_back():
    class FakeOp:
        def __init__(self, n, dtype):
            raise ValueError("provider cannot build this kernel")

    impl = runtime._unary_impl(FakeOp, (torch.float32,), {}, "relu")
    x = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    torch.testing.assert_close(impl(x), torch.relu(x))


def test_new_unary_constructor_omits_committed_size(monkeypatch):
    """Current providers infer dtype and size from the first forward call."""
    calls = []

    class NewUnaryOp:
        def __init__(self, *, inplace=False, target=None):
            calls.append((inplace, target))
            assert target == "cuda"
            assert inplace is False

        def __call__(self, x):
            return torch.relu(x)

    runtime.register_device_adapter(
        "cuda",
        "cuda",
        lambda tensor: tensor,
        lambda tensor: tensor,
    )
    monkeypatch.setattr(runtime, "resolve_target", lambda device=None: "cuda")
    monkeypatch.setattr(runtime, "_check_registered", lambda op_cls, target: None)
    monkeypatch.setattr(runtime, "_make_fallback", lambda *a, **k: torch.relu)
    runtime._HAS_SELECT_TARGET = True
    impl = runtime._unary_impl(
        NewUnaryOp,
        (torch.float32,),
        {"inplace": False},
        "relu",
        device=runtime.provider_device_object("generic", 0),
    )
    x = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    torch.testing.assert_close(impl(x), torch.relu(x))
    assert calls == [(False, "cuda")]


def test_new_binary_constructor_omits_shapes_and_dtype(monkeypatch):
    calls = []

    class NewBinaryOp:
        def __init__(self, *, alpha=1, target=None):
            calls.append((alpha, target))
            assert target == "cuda"

        def __call__(self, a, b):
            return a + b

    runtime.register_device_adapter(
        "cuda",
        "cuda",
        lambda tensor: tensor,
        lambda tensor: tensor,
    )
    monkeypatch.setattr(runtime, "resolve_target", lambda device=None: "cuda")
    monkeypatch.setattr(runtime, "_check_registered", lambda op_cls, target: None)
    runtime._HAS_SELECT_TARGET = True
    impl = runtime._binary_impl(
        NewBinaryOp,
        (torch.float32,),
        {"alpha": True},
        "add.Tensor",
        device=runtime.provider_device_object("generic", 0),
    )
    a = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    # The dispatcher consumes ``alpha`` while selecting the constructor
    # specialization; the fallback shim reconstructs the aten kwarg.
    torch.testing.assert_close(
        impl(a, a, alpha=2), runtime._aten_op("add.Tensor")(a, a, alpha=2)
    )
    assert calls == [(2, "cuda")]


def test_new_reduce_constructor_omits_dtype(monkeypatch):
    calls = []

    class NewReduceOp:
        def __init__(self, dim, keepdim=False, *, target=None):
            assert target == "cuda"
            calls.append((dim, keepdim, target))

        def __call__(self, x):
            return x.sum(dim=self.dim, keepdim=self.keepdim)

        @property
        def dim(self):
            return calls[-1][0]

        @property
        def keepdim(self):
            return calls[-1][1]

    runtime.register_device_adapter(
        "cuda",
        "cuda",
        lambda tensor: tensor,
        lambda tensor: tensor,
    )
    monkeypatch.setattr(runtime, "resolve_target", lambda device=None: "cuda")
    _provider(monkeypatch, {"cuda"}, {"cuda": "cuda"})
    monkeypatch.setattr(runtime, "_check_registered", lambda op_cls, target: None)
    runtime._HAS_SELECT_TARGET = True
    impl = runtime._reduce_impl(
        NewReduceOp,
        (torch.float32,),
        {"keepdim": True},
        "sum.dim_IntList",
        device=runtime.provider_device_object("generic", 0),
    )
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    torch.testing.assert_close(impl(x, [-1], False), x.sum(dim=-1, keepdim=False))
    assert calls == [(-1, False, "cuda")]


class _TwoInputOp:
    def __init__(self):
        self.target = None


def test_provider_probe_commits_target_and_reuses_the_cached_instance(monkeypatch):
    active = []
    monkeypatch.setattr(runtime._provider_target, "active", None, raising=False)
    monkeypatch.setattr(runtime, "prepare_tensor", lambda tensor, target: tensor)
    monkeypatch.setattr(runtime, "restore_tensor", lambda tensor, target: tensor)

    class Provider:
        def __call__(self, tensor):
            active.append((runtime._provider_target.active, tensor.numel()))
            return tensor + 1

    original = Provider()
    entry = runtime._Entry(original, "tileops_cuda")
    entry.probe_args = (torch.empty(0, device="meta"),)
    shape_key = (entry.target, Provider, (4,))
    runtime._instances[shape_key] = entry
    actual = torch.arange(4)

    runtime.verify_provider(entry, (actual,))
    output = entry.op(actual)

    assert active == [("tileops_cuda", 0), ("tileops_cuda", 4)]
    assert runtime._provider_target.active is None
    assert runtime._instances == {(entry.target, Provider, None): entry}
    torch.testing.assert_close(output, actual + 1)


def test_failed_provider_probe_restores_the_original_and_preserves_the_error(
    monkeypatch,
):
    class Provider:
        def __call__(self, tensor):
            raise ValueError("provider rejected this workload")

    monkeypatch.setattr(runtime._provider_target, "active", None, raising=False)
    original = Provider()
    entry = runtime._Entry(original, "tileops_cuda")
    entry.probe_args = (torch.empty(0, device="meta"),)

    with pytest.raises(RuntimeError) as error:
        runtime.verify_provider(entry, (torch.arange(4),))

    assert isinstance(error.value.__cause__, ValueError)
    assert entry.refusal is error.value.__cause__
    assert entry.op is original
    assert not entry.probed
    assert runtime._provider_target.active is None


def test_provider_that_serves_another_target_is_rejected(monkeypatch):
    class Provider:
        target = "tileops_cuda"
        serving_target = "tileops_other"

        def __call__(self, tensor):
            return tensor

    monkeypatch.setattr(runtime, "prepare_tensor", lambda tensor, target: tensor)
    entry = runtime._Entry(Provider(), "tileops_cuda")
    with pytest.raises(RuntimeError, match="tileops_other.*tileops_cuda"):
        runtime.verify_provider(entry, (torch.arange(4),))


@pytest.mark.parametrize(
    "kernel_result", ["exact", "different", "wrong_shape", "error"]
)
def test_kernel_shortcut_requires_an_exact_provider_result(monkeypatch, kernel_result):
    monkeypatch.setattr(runtime, "_use_l2", lambda: False)
    runtime.register_device_adapter("test_cuda", "cuda", lambda x: x, lambda x: x)
    calls = []

    class Provider:
        serving_target = "test_cuda"

        def __call__(self, x):
            calls.append("provider")
            return x.square()

        def kernel(self, x):
            calls.append("kernel")
            if kernel_result == "error":
                raise ValueError("kernel needs a different layout")
            if kernel_result == "wrong_shape":
                return x.square().flatten()
            if kernel_result == "different":
                return x.square() + 1
            return x.square()

    entry = runtime._Entry(Provider(), "test_cuda")
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    torch.testing.assert_close(entry.invoke(x), x.square())
    torch.testing.assert_close(entry.invoke(x + 1), (x + 1).square())
    assert calls == [
        "provider",
        "kernel",
        "kernel" if kernel_result == "exact" else "provider",
    ]


def test_softmax_provider_preserves_axis_and_falls_back_for_another_dtype(monkeypatch):
    _provider(monkeypatch, {"test_cuda"})
    runtime.register_device_adapter("test_cuda", "cuda", lambda x: x, lambda x: x)
    monkeypatch.setattr(runtime, "resolve_target", lambda device=None: "test_cuda")
    registry = sys.modules["tileops.backend.registry"]
    calls = []

    class Softmax:
        serving_target = target = "test_cuda"

        def __init__(self, dim):
            self.dim = dim

        def __call__(self, x):
            assert x.is_contiguous()
            calls.append((self.dim, x.dtype))
            return torch.softmax(x, self.dim)

    registry.BUILDERS[("Softmax", "test_cuda")] = object()
    impl = runtime._softmax_impl(Softmax, (torch.float32,), {}, "_softmax")
    x = torch.arange(12.0).reshape(3, 4).t()
    torch.testing.assert_close(impl(x, 0, False), torch.softmax(x, 0))
    fallback_input = x.double()
    torch.testing.assert_close(
        impl(fallback_input, 1, False), torch.softmax(fallback_input, 1)
    )
    assert calls == [(0, torch.float32)]


@pytest.mark.parametrize(
    ("targets", "expected"), [({"cuda"}, "cuda"), ({"musa"}, None), (set(), None)]
)
def test_cuda_build_uses_registry_when_the_provider_has_no_detector(
    monkeypatch, targets, expected
):
    _provider(monkeypatch, targets)
    del sys.modules["tileops.backend"].detect_target
    monkeypatch.setitem(sys.modules, "tileops.backend.dispatch", None)

    assert runtime._build_target() == expected


def test_cuda_target_selection_ignores_a_declining_provider_detector(
    monkeypatch,
):
    _provider(monkeypatch, {"cuda", "alpha", "beta"})
    registry = sys.modules["tileops.backend.registry"]
    calls = []

    def unavailable(device):
        calls.append(("alpha", device.index))
        raise RuntimeError("optional provider cannot inspect this device")

    def supported(device):
        calls.append(("beta", device.index))
        return device.index == 2

    registry.DETECTORS = {"alpha": unavailable, "beta": supported}
    runtime.register_device_adapter("alpha", "cuda", lambda x: x, lambda x: x)
    runtime.register_device_adapter("beta", "cuda", lambda x: x, lambda x: x)

    assert runtime.resolve_target(types.SimpleNamespace(type="cuda", index=2)) == "beta"
    assert runtime.resolve_target(types.SimpleNamespace(type="cuda", index=1)) == "cuda"
    assert calls == [("alpha", 2), ("beta", 2), ("alpha", 1), ("beta", 1)]


def test_cuda_stream_functor_uses_the_requested_device_and_skips_meta():
    requested = []
    delegated = []

    def get_stream(index):
        requested.append(index)
        return 100 + index

    def fallback(device):
        delegated.append(device)
        return lambda: 200

    select = runtime._make_stream_functor("cuda", get_stream, fallback)
    assert select(torch.device("meta"))() == 0
    assert select(types.SimpleNamespace(type="cuda", index=None))() == 100
    assert select(types.SimpleNamespace(type="cuda", index=2))() == 102
    cpu = torch.device("cpu")
    assert select(cpu)() == 200
    assert requested == [0, 2]
    assert delegated == [cpu]


@pytest.mark.parametrize(
    "recipe, overload, dtype, extra_args",
    [
        (runtime.UNARY, "log", torch.float32, ()),
        (runtime.BINARY, "bitwise_and.Tensor", torch.int32, ()),
        (runtime.UNARY, "logical_not", torch.bool, ()),
        (runtime.SOFTMAX, "_softmax", torch.float32, (-1, False)),
        (runtime.REDUCE, "sum.dim_IntList", torch.float32, ([-1], False)),
        (runtime.REDUCE, "var.correction", torch.float32, ([-1],)),
        (runtime.REDUCE, "argmax", torch.float32, (-1, False)),
    ],
)
def test_sample_workload_matches_the_overload_schema(
    recipe, overload, dtype, extra_args
):
    args = runtime.sample_inputs(recipe, (2, 3), dtype, "cpu", overload)
    tensors = args[:2] if recipe == runtime.BINARY else args[:1]
    for tensor in tensors:
        assert tensor.shape == (2, 3)
        assert tensor.dtype == dtype
        assert tensor.device.type == "cpu"
        if overload == "log":
            assert torch.all(tensor > 0)
    assert args[len(tensors) :] == extra_args


def test_warmup_counts_only_successfully_built_workloads(monkeypatch):
    from torch_fl.tileops.generated import routes

    names = [
        "success",
        "failure",
        "after_failure",
        "no_impl",
        "no_shape",
        "wrong_dtype",
        "unselected",
    ]
    monkeypatch.setattr(
        routes,
        "ROUTES",
        [
            (
                name,
                runtime.UNARY,
                "test",
                name,
                ["float32"] if name == "wrong_dtype" else ["float16"],
                {},
            )
            for name in names
        ],
    )
    monkeypatch.setattr(
        routes, "WORKLOADS", {name: (2, 3) for name in names if name != "no_shape"}
    )
    monkeypatch.setattr(runtime, "is_tileops_available", lambda: False)
    assert runtime.warmup() == 0
    monkeypatch.setattr(runtime, "is_tileops_available", lambda: True)
    sample_inputs = runtime.sample_inputs
    monkeypatch.setattr(
        runtime,
        "sample_inputs",
        lambda recipe, shape, dtype, overload: sample_inputs(
            recipe, shape, dtype, "cpu", overload
        ),
    )
    attempted = []

    def build(recipe, module, cls_name, dtype_names, extra, overload):
        if overload == "no_impl":
            return None

        def invoke(tensor):
            assert tensor.shape == (2, 3)
            assert tensor.dtype == torch.float16
            attempted.append(overload)
            if overload == "failure":
                raise RuntimeError("kernel compilation failed")

        return invoke

    monkeypatch.setattr(runtime, "build_impl", build)

    assert runtime.warmup(names[:-1]) == 2
    assert attempted == ["success", "failure", "after_failure"]


def test_provider_load_patches_only_the_old_frontend_cache(monkeypatch):
    provider = types.ModuleType("test_tileops_provider")
    frontend = types.ModuleType("tilelang.cache")
    frontend.load_frontend_cached = lambda: "stale"
    frontend.store_frontend_cache = lambda: "stored"
    frontend.load_kernel = lambda: "kernel cache"
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    monkeypatch.setitem(sys.modules, frontend.__name__, frontend)
    monkeypatch.setitem(sys.modules, "tilelang.jit", None)
    monkeypatch.setenv("FLAGOS_TILEOPS_PROVIDER", provider.__name__)
    monkeypatch.delenv("FLAGOS_TILEOPS_DISABLE_ALL_CACHE", raising=False)
    monkeypatch.delenv("TILELANG_DISABLE_CACHE", raising=False)
    monkeypatch.setattr(runtime, "_provider", None)
    monkeypatch.setattr(runtime, "_provider_failure", None)

    assert _real_import_tileops() is provider
    assert frontend.load_frontend_cached() is None
    assert frontend.store_frontend_cache() is None
    assert frontend.load_kernel() == "kernel cache"

    monkeypatch.delitem(sys.modules, provider.__name__)
    assert _real_import_tileops() is provider


def test_provider_import_failure_is_retained_without_retry(monkeypatch):
    name = "test_missing_tileops_provider"
    monkeypatch.setenv("FLAGOS_TILEOPS_PROVIDER", name)
    monkeypatch.setenv("FLAGOS_TILEOPS_DISABLE_ALL_CACHE", "1")
    monkeypatch.delenv("TILELANG_DISABLE_CACHE", raising=False)
    monkeypatch.setattr(runtime, "_provider", None)
    monkeypatch.setattr(runtime, "_provider_failure", None)
    with pytest.raises(ModuleNotFoundError, match=name) as failed:
        _real_import_tileops()
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    with pytest.raises(ImportError) as repeated:
        _real_import_tileops()
    assert repeated.value is failed.value


def test_generated_route_resolves_a_provider_and_retains_aten_fallback(monkeypatch):
    module = types.ModuleType("tileops_test_relu")

    class ReluFwdOp:
        def __init__(self, *, target=None):
            self.target = target

    module.ReluFwdOp = ReluFwdOp
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(runtime, "_build_target", lambda platform=None: "cuda")
    build = runtime._BUILDERS[runtime.UNARY]
    seen = []

    def builder(op_cls, dtypes, extra, overload, device):
        seen.append((op_cls, dtypes, extra, overload, device.type))
        return build(op_cls, dtypes, extra, overload, device)

    monkeypatch.setitem(runtime._BUILDERS, runtime.UNARY, builder)
    candidate = runtime.resolve_impl(
        "relu", runtime.UNARY, module.__name__, "ReluFwdOp", ["float32"], {}
    )
    assert candidate.target_bound
    assert seen == [(ReluFwdOp, (torch.float32,), {}, "relu", "meta")]

    missing = runtime.resolve_impl(
        "relu", runtime.UNARY, module.__name__, "Unknown", ["float32"], {}
    )
    tensor = torch.tensor([-3.0, 4.0])
    torch.testing.assert_close(missing(tensor), tensor.relu())
    assert len(seen) == 1


def test_legacy_tileops_enable_reports_available_generated_routes(monkeypatch):
    from torch_fl.tileops.generated.routes import ROUTES

    monkeypatch.setattr(runtime, "is_tileops_available", lambda: False)
    assert runtime.registered_ops() == {}
    assert runtime.enable_tileops_for_flagos() == 0

    monkeypatch.setattr(runtime, "is_tileops_available", lambda: True)
    with pytest.warns(DeprecationWarning, match="no longer filters"):
        assert runtime.enable_tileops_for_flagos(include=["relu"]) == len(ROUTES)
    assert runtime.registered_ops() == {row[0]: row[3] for row in ROUTES}


@pytest.fixture
def generated_shims(monkeypatch):
    from torch_fl.tileops.generated import shims

    resolved = []

    def resolver(*route):
        expected = route[0]
        resolved.append(route)

        def operation(*args, **kwargs):
            return expected, args, kwargs

        return operation

    monkeypatch.setattr(shims, "_CACHE", {})
    monkeypatch.setattr(shims, "_PROVIDER", runtime._provider)
    monkeypatch.setattr(shims, "resolve_impl", resolver)
    return shims, resolved


def test_generated_shims_preserve_overload_and_optional_argument_contract(
    generated_shims,
):
    import inspect

    shims, resolved = generated_shims
    optional = {"alpha": 3, "dtype": torch.float64, "correction": 2}
    for overload, name in shims.SHIM_NAMES.items():
        shim = getattr(shims, name)
        signature = inspect.signature(shim)
        inputs = tuple(
            object()
            for parameter in signature.parameters.values()
            if parameter.default is inspect.Parameter.empty
        )
        kwargs = {
            name: optional[name]
            for name in signature.parameters.keys() & optional.keys()
        }
        assert shim(*inputs) == (overload, inputs, {})
        assert shim(*inputs, **kwargs) == (overload, inputs, kwargs)

    assert len(resolved) == len(shims.SHIM_NAMES)
    assert {row[0]: row for row in resolved} == {row[0]: row for row in shims.ROUTES}


def test_generated_shim_discards_cached_routes_when_provider_changes(
    generated_shims, monkeypatch
):
    shims, resolved = generated_shims
    assert shims._shim_relu(1) == ("relu", (1,), {})
    assert shims._shim_relu(2) == ("relu", (2,), {})
    assert len(resolved) == 1
    monkeypatch.setattr(runtime, "_provider", object())
    assert shims._shim_relu(3) == ("relu", (3,), {})
    assert len(resolved) == 2
    assert resolved[0] == resolved[1]
