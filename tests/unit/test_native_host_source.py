# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
import hashlib
import importlib.util
import json
import operator
import os
from pathlib import Path
import subprocess
import sys
import threading
import types
from contextlib import nullcontext
from enum import Enum

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "torch_fl/native_host/build.py"
SPEC = importlib.util.spec_from_file_location("native_host_build", SOURCE)
build = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build)


@pytest.mark.parametrize("compact", [False, True])
def test_generated_hosts_omit_debug_data_only_in_compact_ci(monkeypatch, compact):
    monkeypatch.setitem(
        sys.modules,
        "Cython.Build",
        types.SimpleNamespace(cythonize=lambda hosts, **_: hosts),
    )
    monkeypatch.setitem(
        sys.modules,
        "Cython.Compiler",
        types.SimpleNamespace(Options=types.SimpleNamespace()),
    )
    monkeypatch.delenv("CYTHON_CACHE_DIR", raising=False)
    monkeypatch.setenv("_TORCH_FL_CI_STRIP_CYTHON_DEBUG", "1" if compact else "0")
    extension = types.SimpleNamespace(extra_compile_args=["-Wextra"])
    (compiled,) = build.translate_python_hosts([extension], 1)
    expected = ["-Wextra", "-g0"] if compact else ["-Wextra"]
    assert compiled.extra_compile_args == expected


@pytest.fixture
def native_kernel_runtime(monkeypatch):
    launcher = types.SimpleNamespace(KernelCache=lambda *_: None)
    core = types.SimpleNamespace(_get_device=lambda: 0, _get_device_count=lambda: 1)
    monkeypatch.setitem(
        sys.modules, "fg_aot", types.SimpleNamespace(_launcher=launcher)
    )
    monkeypatch.setitem(sys.modules, "torch_fl", types.SimpleNamespace(_C=core))
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setitem(
        sys.modules,
        "triton.runtime",
        types.SimpleNamespace(
            Autotuner=type("Autotuner", (), {}), Heuristics=type("Heuristics", (), {})
        ),
    )
    spec = importlib.util.spec_from_file_location(
        "native_runtime_test", SOURCE.with_name("runtime.py")
    )
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    return runtime


@pytest.mark.parametrize("positional", [True, False])
def test_dynamic_dtype_reuses_native_constexpr_key(
    native_kernel_runtime, monkeypatch, positional
):
    runtime = native_kernel_runtime
    language = types.ModuleType("triton.language")
    language.dtype = type("dtype", (), {"name": "fp32"})
    language.float32 = language.dtype()
    monkeypatch.setitem(sys.modules, "triton", types.SimpleNamespace(language=language))
    tag = "__flagos_triton_dtype__:float32"
    result = object()
    launches = []
    compiled = []

    def launch(args, kwargs, grid, device):
        key = args[0] if positional else kwargs["ACC"]
        if key is language.float32:
            return None
        assert key == tag
        if not compiled:
            return b"compile"
        launches.append(key)
        return result

    def compile_only(ACC, *, grid, warmup):
        assert ACC is language.float32 and warmup
        compiled.append(ACC)
        return types.SimpleNamespace(run=None, function=None, packed_metadata=None)

    cache = types.SimpleNamespace(
        missing_key=lambda *_: b"compile", prepare=lambda *_: None, run=launch
    )
    runtime._launcher.KernelCache = lambda *_: cache
    param = types.SimpleNamespace(name="ACC", has_default=False, is_constexpr=True)
    jit = types.SimpleNamespace(arg_names=("ACC",), run=compile_only, params=(param,))
    entry = types.SimpleNamespace(
        arg_names=jit.arg_names, jit_function=jit, fn=jit, lock=nullcontext()
    )
    kernel = runtime.KernelEntry(entry, entry, compile_before_enqueue=True)
    for value in (language.float32, tag, language.float32):
        if positional:
            assert kernel.run(value, grid=(1,)) is result
        else:
            assert kernel.run(ACC=value, grid=(1,)) is result
    assert compiled == [language.float32]
    assert launches == [tag] * 3
    other = language.dtype()
    assert runtime._triton_dtype_key(other) is other


@pytest.mark.parametrize("grid_kind", ["tuple", "callable"])
@pytest.mark.parametrize("entry_method", ["prepare", "run"])
def test_native_warmup_passes_serializable_grid_metadata(
    native_kernel_runtime, grid_kind, entry_method
):
    runtime = native_kernel_runtime
    expected = (3, 1, 1)
    launches = []
    prepared = False
    result = object()

    def prepare(*_):
        nonlocal prepared
        prepared = True

    def launch(*_):
        if not prepared:
            return b"compile"
        launches.append(result)
        return result

    cache = types.SimpleNamespace(
        missing_key=lambda *_: b"compile", prepare=prepare, run=launch
    )
    runtime._launcher.KernelCache = lambda *_: cache
    calls = []

    def compile_only(**options):
        assert options == {"grid": expected, "warmup": True}
        calls.append(json.dumps(options, default=vars))
        return types.SimpleNamespace(run=None, function=None, packed_metadata=None)

    jit = types.SimpleNamespace(
        arg_names=("GRID",),
        run=compile_only,
        params=(
            types.SimpleNamespace(
                name="GRID", default=expected, has_default=True, is_constexpr=True
            ),
        ),
    )
    entry = types.SimpleNamespace(
        arg_names=jit.arg_names, jit_function=jit, fn=jit, lock=nullcontext()
    )
    kernel = runtime.KernelEntry(entry, entry, compile_before_enqueue=True)
    grid = operator.itemgetter("GRID") if grid_kind == "callable" else expected
    if entry_method == "run":
        assert kernel.run(grid=grid) is result
        assert launches == [result]
    else:
        assert kernel.prepare_native(grid=grid)
        assert not launches
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        ("single", 64),
        ("cached", 128),
        ("cache_miss", None),
        ("config_hook", None),
        ("tuner_hook", None),
        ("other_vendor", None),
    ],
)
def test_nvidia_plain_autotuner_reuses_only_known_configs(
    monkeypatch, native_kernel_runtime, scenario, expected
):
    runtime = native_kernel_runtime
    vendor = "metax" if scenario == "other_vendor" else "nvidia"
    runtime._launcher.backend_contract = lambda: {"vendor": vendor}
    libentry = types.SimpleNamespace(
        LibTuner=type("LibTuner", (), {}),
        LibTunerRunMode=Enum("LibTunerRunMode", "NORMAL"),
    )
    monkeypatch.setitem(sys.modules, "flag_gems.flagtune.inference", None)
    monkeypatch.setitem(
        sys.modules, "flag_gems.runtime", types.SimpleNamespace(TuningMode=None)
    )
    monkeypatch.setitem(sys.modules, "flag_gems.utils.libentry", libentry)

    tuner = sys.modules["triton.runtime"].Autotuner()
    tuner.arg_names = ("input", "N", "BLOCK_SIZE")
    tuner.keys = ["N"]
    first = types.SimpleNamespace(tile=64, pre_hook=None)
    second = types.SimpleNamespace(
        tile=128, pre_hook=(lambda _: None) if scenario == "config_hook" else None
    )
    tuner.configs = [first] if scenario == "single" else [first, second]
    tuner.cache = {
        (113, "torch.float32"): first,
        (113, "torch.bfloat16"): second,
    }
    tuner.user_defined_pre_hook = scenario == "tuner_hook"
    width = 127 if scenario == "cache_miss" else 113
    tensor = types.SimpleNamespace(dtype="torch.bfloat16")
    entry = types.SimpleNamespace(
        arg_names=tuner.arg_names, jit_function=types.SimpleNamespace(params=())
    )
    kernel = runtime.KernelEntry(entry, entry)

    config = kernel.autotuner_config(tuner, (tensor,), {"N": width, "grid": (1,)})
    assert getattr(config, "tile", None) == expected


def test_nvidia_layer_norm_selects_only_published_pruned_rows(
    monkeypatch, native_kernel_runtime
):
    from native_host_test_utils import import_native_host

    backend = import_native_host("backends.nvidia")
    runtime = native_kernel_runtime
    runtime._launcher.backend_contract = lambda: {"vendor": "nvidia"}
    libentry = types.SimpleNamespace(
        LibTuner=type("LibTuner", (), {}),
        LibTunerRunMode=Enum("LibTunerRunMode", "NORMAL PROFILE"),
    )
    monkeypatch.setitem(sys.modules, "flag_gems.utils.libentry", libentry)
    monkeypatch.setitem(
        sys.modules, "flag_gems.runtime", types.SimpleNamespace(TuningMode=None)
    )
    tuner = sys.modules["triton.runtime"].Autotuner()
    tuner.arg_names = ("M", "N")
    tuner.keys = ["M", "N"]
    tuner.cache = {}
    small, large, excluded = tuner.configs = [
        types.SimpleNamespace(pre_hook=None, kwargs={"TILE_M": t}, num_warps=w)
        for t, w in ((8, 2), (16, 4), (4, 4))
    ]

    def prune(configs, named, **kwargs):
        assert named == {"M": 4}
        return configs[:1] if kwargs["N"] == 16 else configs[:2]

    entry = types.SimpleNamespace(
        arg_names=tuner.arg_names, jit_function=types.SimpleNamespace(params=())
    )
    kernel = runtime.KernelEntry(entry, entry, eager_config=backend._layer_norm_config)
    tuner.early_config_prune = prune

    def select(n):
        return kernel.autotuner_config(tuner, (4,), {"N": n})

    assert select(16) is None
    monkeypatch.setattr(backend, "_published_layer_norm_pruner", lambda f: f is prune)
    assert select(16) is small
    assert select(2048) is large
    small.pre_hook = lambda _: None
    assert select(16) is None
    tuner.cache[(4, 2048)] = small
    assert select(2048) is None
    small.pre_hook = None
    assert select(2048) is small
    tuner.cache.clear()
    tuner._run_mode = libentry.LibTunerRunMode.PROFILE
    assert select(2048) is None
    tuner._run_mode = libentry.LibTunerRunMode.NORMAL
    tuner.user_defined_post_hook = True
    assert select(2048) is None
    tuner.user_defined_post_hook = False
    tuner.configs = [excluded]
    kernel.eager_config = lambda *_: large
    assert select(2048) is None


@pytest.mark.parametrize("op", ["mm", "bmm"])
def test_ascend_matrix_config_respects_published_pruning(
    native_kernel_runtime, monkeypatch, op
):
    from native_host_test_utils import import_native_host

    backend = import_native_host("backends.ascend")
    runtime = native_kernel_runtime
    runtime._launcher.backend_contract = lambda: {"vendor": "ascend"}
    mode = Enum("TuningMode", "DEFAULT COST_MODEL")
    libentry = types.SimpleNamespace(
        LibTuner=type("LibTuner", (), {}),
        LibTunerRunMode=Enum("LibTunerRunMode", "NORMAL PROFILE"),
    )
    monkeypatch.setitem(sys.modules, "flag_gems.utils.libentry", libentry)
    monkeypatch.setitem(
        sys.modules, "flag_gems.runtime", types.SimpleNamespace(TuningMode=mode)
    )
    tuner = (
        libentry.LibTuner() if op == "mm" else sys.modules["triton.runtime"].Autotuner()
    )
    tuner._flagtune_mode = mode.DEFAULT
    tuner.arg_names = ("M", "N")
    digest, tile = backend._MATRIX_CONFIGS[op]
    select = backend.Backend.eager_kernel_configs[(op + "_kernel", digest)]
    row = dict(tile, num_warps=4, num_stages=2, num_ctas=1)
    match = types.SimpleNamespace(pre_hook=None, all_kwargs=row.copy)
    other = types.SimpleNamespace(
        pre_hook=None, all_kwargs=lambda: dict(row, num_warps=8)
    )
    tuner.configs = [other, match]
    entry = types.SimpleNamespace(
        arg_names=tuner.arg_names, jit_function=types.SimpleNamespace(params=())
    )
    kernel = runtime.KernelEntry(
        entry, entry, permit_single_config=True, eager_config=select
    )

    def prune(configs, named, **kwargs):
        assert named == {"M": 17}
        return configs if kwargs["N"] == 33 else configs[:1]

    tuner.early_config_prune = prune
    assert kernel.autotuner_config(tuner, (17,), {"N": 33}) is None
    monkeypatch.setattr(
        backend, "_published_matrix_pruner", lambda name, fn: name == op and fn is prune
    )
    assert kernel.autotuner_config(tuner, (17,), {"N": 33}) is match
    assert kernel.autotuner_config(tuner, (17,), {"N": 256}) is None
    match.pre_hook = lambda _: None
    assert kernel.autotuner_config(tuner, (17,), {"N": 33}) is None
    match.pre_hook = None
    tuner._run_mode = libentry.LibTunerRunMode.PROFILE
    assert kernel.autotuner_config(tuner, (17,), {"N": 33}) is None


def test_hygon_mul_pruner_requires_the_published_definition(source_module, monkeypatch):
    from native_host_test_utils import import_native_host

    backend = import_native_host("backends.hygon")
    module = source_module("def _prune_mul_configs(configs): return configs\n")
    prune = module._prune_mul_configs
    assert not backend._published_mul_pruner(prune)
    digest = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    monkeypatch.setattr(backend, "_MUL_SOURCE", digest)
    backend._published_mul_pruner.cache_clear()
    assert backend._published_mul_pruner(prune)
    other = compile("def _prune_mul_configs(configs): return []", "<other>", "exec")
    exec(other, vars(module))
    assert not backend._published_mul_pruner(module._prune_mul_configs)
    backend._published_mul_pruner.cache_clear()


@pytest.mark.parametrize("name", ["mul_scalar_kernel", "mul_broadcast_2d_kernel"])
def test_hygon_mul_respects_shape_pruning_and_hooks(
    native_kernel_runtime, monkeypatch, name
):
    from native_host_test_utils import import_native_host

    backend = import_native_host("backends.hygon")
    runtime = native_kernel_runtime
    runtime._launcher.backend_contract = lambda: {"vendor": "hygon"}
    mode = Enum("TuningMode", "DEFAULT COST_MODEL")
    libentry = types.SimpleNamespace(
        LibTuner=type("LibTuner", (), {}),
        LibTunerRunMode=Enum("LibTunerRunMode", "NORMAL PROFILE"),
    )
    monkeypatch.setitem(sys.modules, "flag_gems.utils.libentry", libentry)
    monkeypatch.setitem(
        sys.modules, "flag_gems.runtime", types.SimpleNamespace(TuningMode=mode)
    )
    tuner = libentry.LibTuner()
    tuner._flagtune_mode = mode.DEFAULT
    tuner.arg_names = ("n_elements",)
    small = types.SimpleNamespace(
        pre_hook=None, kwargs={"BLOCK_SIZE": 128}, num_warps=1, num_stages=1
    )
    large = types.SimpleNamespace(
        pre_hook=None, kwargs={"BLOCK_SIZE": 1024}, num_warps=4, num_stages=3
    )
    tuner.configs = [small, large]
    select = backend.Backend.eager_kernel_configs[(name, backend._MUL_SOURCE)]
    entry = types.SimpleNamespace(
        arg_names=tuner.arg_names, jit_function=types.SimpleNamespace(params=())
    )
    kernel = runtime.KernelEntry(
        entry, entry, permit_single_config=True, eager_config=select
    )

    def prune(configs, named, **options):
        if options["dtype"] == "bfloat16":
            return configs
        return configs[:1] if named["n_elements"] < 2048 else []

    tuner.early_config_prune = prune
    fp32 = {"dtype": "float32"}
    assert kernel.autotuner_config(tuner, (17,), fp32) is None
    monkeypatch.setattr(backend, "_published_mul_pruner", lambda fn: fn is prune)
    assert kernel.autotuner_config(tuner, (17,), fp32) is small
    assert kernel.autotuner_config(tuner, (2048,), fp32) is None
    assert kernel.autotuner_config(tuner, (17,), {"dtype": "bfloat16"}) is large
    expanded = types.SimpleNamespace(
        pre_hook=None, kwargs={"BLOCK_SIZE": 256}, num_warps=2, num_stages=1
    )

    def runtime_candidates(bound, op, options):
        assert op == "mul"
        assert bound.nargs["n_elements"] in (17, 2048)
        candidates = bound.early_config_prune([expanded], bound.nargs, **options)
        if not candidates:
            raise RuntimeError("No legal configs")
        return candidates

    monkeypatch.setitem(
        sys.modules,
        "flag_gems.flagtune.inference",
        types.SimpleNamespace(
            cost_model=types.SimpleNamespace(runtime_candidates=runtime_candidates)
        ),
    )
    tuner._flagtune_op_name = "mul"
    tuner.nargs = None
    tuner._flagtune_mode = mode.COST_MODEL
    assert kernel.autotuner_config(tuner, (17,), fp32) is expanded
    assert kernel.autotuner_config(tuner, (2048,), fp32) is None
    assert tuner.nargs is None
    expanded.pre_hook = lambda _: None
    assert kernel.autotuner_config(tuner, (17,), fp32) is None
    expanded.pre_hook = None
    tuner.early_config_prune = lambda *args, **kwargs: [expanded]
    assert kernel.autotuner_config(tuner, (17,), fp32) is None
    tuner.early_config_prune = prune
    tuner._flagtune_mode = mode.DEFAULT
    small.pre_hook = lambda _: None
    assert kernel.autotuner_config(tuner, (17,), fp32) is None
    small.pre_hook = None
    tuner._run_mode = libentry.LibTunerRunMode.PROFILE
    assert kernel.autotuner_config(tuner, (17,), fp32) is None


def test_nvidia_extrema_bind_only_known_cuda_validation_globals(tmp_path, monkeypatch):
    from native_host_test_utils import import_native_host

    backend = import_native_host("backends.nvidia")
    path = tmp_path / "extrema.py"
    path.write_bytes(b"device = 'cuda'\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    modules = {}
    for name in ("maximum", "minimum"):
        modules[name] = types.SimpleNamespace(device="cuda", __file__=str(path))
        monkeypatch.setitem(sys.modules, "flag_gems.ops." + name, modules[name])
    monkeypatch.setitem(backend._EXTREMA_SOURCES, "minimum", digest)
    backend.Backend().initialize_runtime()
    assert modules["minimum"].device == "flagos"
    assert modules["maximum"].device == "cuda"
    modules["minimum"].device = "cpu"
    backend.Backend().initialize_runtime()
    assert modules["minimum"].device == "cpu"


@pytest.mark.parametrize(
    "vendor, name",
    [
        ("thead", "any_kernel_dim"),
        ("thead", "mm_kernel_general"),
        ("thead", "bmm_kernel"),
        ("thead", "log_softmax_backward_kernel"),
        ("iluvatar", "log_softmax_backward_kernel"),
        ("hygon", "mul_generic_nd_kernel"),
        ("hygon", "layer_norm_persistent_kernel"),
        ("hygon", "layer_norm_persistent_kernel_multiline"),
        ("hygon", "mean_dim_kernel"),
        ("hygon", "log_softmax_backward_kernel"),
    ],
)
def test_native_config_requires_a_matching_published_candidate(
    native_kernel_runtime, monkeypatch, vendor, name
):
    from native_host_test_utils import import_native_host

    backend = import_native_host("backend").get_backend(vendor)
    [(digest, policy)] = [
        (digest, config)
        for (kernel_name, digest), config in backend.eager_kernel_configs.items()
        if kernel_name == name
    ]
    assert len(bytes.fromhex(digest)) == 32
    mode = Enum("TuningMode", "DEFAULT COST_MODEL")
    libentry = types.SimpleNamespace(
        LibTuner=type("LibTuner", (), {}),
        LibTunerRunMode=Enum("LibTunerRunMode", "NORMAL"),
    )
    monkeypatch.setitem(sys.modules, "flag_gems.utils.libentry", libentry)
    monkeypatch.setitem(
        sys.modules, "flag_gems.runtime", types.SimpleNamespace(TuningMode=mode)
    )
    tuner = libentry.LibTuner()
    tuner._flagtune_mode = mode.DEFAULT
    match = types.SimpleNamespace(pre_hook=None, all_kwargs=lambda: policy.copy())
    other = types.SimpleNamespace(
        pre_hook=None,
        all_kwargs=lambda: dict(policy, num_warps=policy["num_warps"] * 2),
    )
    tuner.configs = [other, match]
    entry = types.SimpleNamespace(
        arg_names=(), jit_function=types.SimpleNamespace(params=())
    )
    kernel = native_kernel_runtime.KernelEntry(
        entry, entry, permit_single_config=True, eager_config=policy
    )

    assert kernel.autotuner_config(tuner, (), {}) is match
    match.pre_hook = lambda _: None
    assert kernel.autotuner_config(tuner, (), {}) is None
    tuner.configs = [other]
    assert kernel.autotuner_config(tuner, (), {}) is None
    match.pre_hook = None
    tuner.configs = [other, match]
    kernel.permit_single_config = False
    assert kernel.autotuner_config(tuner, (), {}) is None


@pytest.mark.parametrize("count", [0, 1, 2])
def test_flagtune_inference_candidates(native_kernel_runtime, monkeypatch, count):
    mode = Enum("TuningMode", "DEFAULT COST_MODEL")
    libentry = types.SimpleNamespace(
        LibTuner=type("LibTuner", (sys.modules["triton.runtime"].Autotuner,), {}),
        LibTunerRunMode=Enum("LibTunerRunMode", "NORMAL"),
    )
    monkeypatch.setitem(sys.modules, "flag_gems.utils.libentry", libentry)
    monkeypatch.setitem(
        sys.modules, "flag_gems.runtime", types.SimpleNamespace(TuningMode=mode)
    )
    tuner = libentry.LibTuner()
    tuner.arg_names = ("x", "N")
    tuner.configs = []
    tuner.cache = {}
    tuner.get_key = lambda named: named["N"]
    tuner._flagtune_op_name = "mm"
    tuner._flagtune_mode = mode.DEFAULT
    args, options = (object(),), {"N": 32, "grid": (1,), "warmup": False}
    configs = [
        types.SimpleNamespace(
            pre_hook=None, kwargs={"BLOCK": 32}, all_kwargs=lambda: {"BLOCK": 32}
        )
        for _ in range(count)
    ]
    lock = threading.Lock()
    calls = []

    def apply(device, values, kwargs):
        assert (device, values, kwargs) == (0, args, options)
        # The published LibEntry takes this same non-reentrant lock.
        assert lock.acquire(blocking=False), "recursive FlagTune entry lock"
        try:
            calls.append("tune")
            tuner._flagtune_mode = mode.COST_MODEL
        finally:
            lock.release()

    def candidates(wrapper, op, kwargs):
        assert (wrapper, op, kwargs) == (tuner, "mm", options)
        if not configs:
            raise RuntimeError("empty candidate domain")
        return configs

    model = types.SimpleNamespace(runtime_candidates=candidates)
    monkeypatch.setitem(
        sys.modules,
        "flag_gems.flagtune.inference",
        types.SimpleNamespace(cost_model=model),
    )

    def compile_only(*values, **kwargs):
        assert lock.locked() and kwargs["warmup"] and kwargs["BLOCK"] == 32
        calls.append("compile")
        return types.SimpleNamespace(run=None, function=None, packed_metadata=None)

    tuner.fn = types.SimpleNamespace(params=(), run=compile_only)
    entry = types.SimpleNamespace(
        arg_names=tuner.arg_names,
        jit_function=tuner.fn,
        fn=tuner,
        lock=lock,
        _has_flagtune_tuner=True,
        _apply_flagtune=apply,
    )
    kernel = native_kernel_runtime.KernelEntry(
        entry, entry, permit_single_config=True, compile_before_enqueue=True
    )
    kernel.native_cache = types.SimpleNamespace(
        missing_key=lambda *_: b"cold", prepare=lambda *_: calls.append("cache")
    )
    assert kernel.prepare_native(*args, **options) is (count == 1)
    assert calls == (["tune", "compile", "cache"] if count == 1 else ["tune"])
    calls.clear()
    kernel.native_cache.missing_key = lambda *_: None
    assert kernel.prepare_native(*args, **options)
    assert calls == []


@pytest.mark.parametrize("accelerator", ["metax", "cuda", "ascend"])
def test_builder_selects_vendor_core_before_importing_torch(tmp_path, accelerator):
    """Exercise the real CLI entry point without loading accelerator libraries."""
    package = tmp_path / "torch_fl"
    backend = package / "native_host"
    backend.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "import sys\n"
        "if 'torch' in sys.modules:\n"
        "    raise RuntimeError('vendor core must be selected before torch')\n"
    )
    (package / "_build_config.py").write_text(
        f"ACCELERATOR = {accelerator!r}\nKERNELS = ('flaggems',)\n"
    )
    (backend / "__init__.py").write_text("")
    (backend / "backend.py").write_text(
        "from pathlib import Path\n"
        "WHEEL_PACKAGE = 'torch_fl.native_host._generated'\n"
        "def build_extensions(*args):\n"
        "    raise AssertionError('startup fixture must not compile')\n"
        "stage_native_sources = build_extensions\n"
        "def build_record(*args, **kwargs):\n"
        "    raise AssertionError('startup fixture must not compile')\n"
        "def get_backend(accelerator):\n"
        "    (Path(__file__).parents[2] / 'selected-backend').write_text(accelerator)\n"
        "    raise SystemExit(0)\n"
    )
    (tmp_path / "torch.py").write_text(
        "import sys\n"
        "if 'torch_fl' not in sys.modules:\n"
        "    raise RuntimeError('torch loaded before the vendor bootstrap')\n"
    )
    (tmp_path / "triton.py").write_text("")
    result = subprocess.run(
        [
            sys.executable,
            str(SOURCE),
            "--output",
            str(tmp_path / "out"),
            "--launcher-only",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "selected-backend").read_text() == accelerator


@pytest.mark.parametrize("accelerator", ["cuda", "ascend", "metax"])
def test_builder_initializes_only_platforms_that_require_early_setup(
    tmp_path, accelerator
):
    package = tmp_path / "torch_fl"
    backend = package / "native_host"
    backend.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "from pathlib import Path\n"
        "from types import SimpleNamespace\n"
        "def initialize():\n"
        "    (Path(__file__).parent / 'initialized').touch()\n"
        "flagos = SimpleNamespace(init=initialize)\n"
    )
    (package / "_build_config.py").write_text(
        f"ACCELERATOR = {accelerator!r}\nKERNELS = ('flaggems',)\n"
    )
    (package / "_cann_version.py").write_text(
        (SOURCE.parents[1] / "_cann_version.py").read_text()
    )
    (backend / "__init__.py").write_text("")
    (backend / "vendor_cohort.py").write_text(
        (SOURCE.parent / "vendor_cohort.py").read_text()
    )
    (backend / "backend.py").write_text(
        "from types import SimpleNamespace\n"
        "WHEEL_PACKAGE = 'torch_fl.native_host._generated'\n"
        "def get_backend(accelerator):\n"
        "    import torch_fl\n"
        "    config = SimpleNamespace(vendor='nvidia' if accelerator == 'cuda' else accelerator)\n"
        "    result = SimpleNamespace(config=config, initialize_runtime=lambda: None)\n"
        "    if accelerator == 'ascend':\n"
        "        result.initialize_runtime = torch_fl.flagos.init\n"
        "    return result\n"
        "def build_record(*args, **kwargs):\n"
        f"    return dict(vendor={accelerator!r})\n"
        "def build_extensions(*args):\n"
        "    return []\n"
        "stage_native_sources = build_extensions\n"
    )
    (tmp_path / "torch.py").write_text(
        "from types import SimpleNamespace\n"
        "library = SimpleNamespace(custom_op=None)\n"
        "__version__ = '2.10.0+cpu'\n"
        "version = SimpleNamespace(git_version='test-revision')\n"
        "def compiled_with_cxx11_abi(): return True\n"
    )
    (tmp_path / "triton.py").write_text("__version__ = '3.5.0'\n")
    (tmp_path / "flag_gems.py").write_text(
        "from pathlib import Path\n"
        "assert (Path(__file__).parent / 'torch_fl/initialized').exists() "
        f"== {accelerator == 'ascend'}, "
        "'platform initialization changed outside its backend hook'\n"
        "raise SystemExit(0)\n"
    )
    result = subprocess.run(
        [sys.executable, str(SOURCE), "--output", str(tmp_path / "out")],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(tmp_path),
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (package / "initialized").exists() == (accelerator == "ascend")


@pytest.fixture
def source_module(tmp_path, monkeypatch):
    def load(source, name="sample_host"):
        path = tmp_path / "sample_host.py"
        path.write_text(source)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    package = types.ModuleType("fg_aot")
    package.runtime = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "fg_aot", package)
    return load


def test_hygon_scalar_tensor_is_staged_under_its_public_alias(
    source_module, monkeypatch
):
    from native_host_test_utils import import_native_host

    module = source_module("""
def run(value):
    return value
scalar_tensor = run
""")
    gems = types.SimpleNamespace(
        scalar_tensor=module.scalar_tensor,
        _FULL_CONFIG=[("scalar_tensor", module.scalar_tensor)],
    )
    names = build._full_build_ops(gems, "hygon")
    assert "scalar_tensor" in names and "run" not in names
    source, record = build.source_module(module, "fg_aot")
    compiled = types.ModuleType("compiled_scalar")
    exec(source, vars(compiled))
    assert "run" in record["functions"]
    loader = import_native_host("load")
    monkeypatch.setitem(
        sys.modules,
        "flag_gems.runtime",
        types.SimpleNamespace(torch_device_fn=object()),
    )
    monkeypatch.setitem(
        sys.modules, "triton", types.SimpleNamespace(KernelInterface=type)
    )
    hosts = loader.Hosts.__new__(loader.Hosts)
    hosts.objects = {}
    hosts.closures = {}
    hosts.modules = {module.__name__: compiled}
    hosts.original_ops = {"scalar_tensor": gems.scalar_tensor}
    assert hosts.op("scalar_tensor") is compiled.run
    assert hosts.op("scalar_tensor")(5) == 5


def test_hygon_inplace_mul_resolves_the_untuned_kernel():
    tree = ast.parse("""
def _launch_scalar(kernel, alias):
    if alias:
        kernel = kernel.fn.fn
    return kernel
def _launch_2d_broadcast(kernel, alias):
    if alias:
        kernel = kernel.fn.fn
    return kernel
""")
    build._bind_hygon_mul({node.name: node for node in tree.body})
    inner = object()
    native = object()
    wrapper = types.SimpleNamespace(fn=types.SimpleNamespace(fn=inner))
    mapping = {inner: native}
    namespace = {"_runtime": types.SimpleNamespace(_resolve=mapping.__getitem__)}
    exec(compile(ast.fix_missing_locations(tree), "<mul>", "exec"), namespace)
    for node in tree.body:
        assert namespace[node.name](wrapper, False) is wrapper
        assert namespace[node.name](wrapper, True) is native


def test_transpose_plan_reuses_the_complete_published_launch():
    tree = ast.parse("""
def copy(src, dst, transpose):
    plan_key = lookup(src, dst)
    if plan_key in plans:
        return replay(plan_key)
    if transpose:
        grid = (3, 4)
        inner = (5, 6)
        def build():
            compiled = kernel.warmup(src, dst, *inner, grid=grid, TILE=32, is_sdnn=True)
            return compiled, grid, inner
        replay(plan_key, build, src, dst)
        return True
    return False
""")
    build._bind_transpose_copy(tree.body[0])
    calls = []
    namespace = {
        "kernel": {(3, 4): lambda *a, **kw: calls.append((a, kw))},
    }
    exec(compile(ast.fix_missing_locations(tree), "<copy>", "exec"), namespace)
    assert not namespace["copy"](0, 1, False)
    for src in (1, 2):
        assert namespace["copy"](src, 3, True)
    assert calls == [((src, 3, 5, 6), {"TILE": 32, "is_sdnn": True}) for src in (1, 2)]


@pytest.mark.parametrize("enabled", [False, True])
def test_tensorview_host_binds_device_kernel(source_module, enabled):
    original = source_module(f"""
HAS_TENSORVIEW = {enabled}
if HAS_TENSORVIEW:
    kernel = object()
    def helper():
        return kernel()

def invoke():
    return helper() if HAS_TENSORVIEW else None
""")
    source, _ = build.source_module(original, "fg_aot")
    generated = {}
    exec(source, generated)
    assert ("helper" in generated) == enabled
    generated["_bind"](
        lambda value: (lambda: 42) if enabled and value is original.kernel else value
    )
    assert generated["invoke"]() == (42 if enabled else None)


def test_metadata_hook_scan_skips_assigned_lambda(source_module):
    path = SOURCE.parent / "compiler" / "hooks.py"
    spec = importlib.util.spec_from_file_location("metadata_hooks", path)
    hooks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hooks)
    original = source_module("""
_NOOP_HOOK = lambda *args, **kwargs: None

def update(values):
    values["x"].block_shape = [16]
""")
    with pytest.raises(NotImplementedError):
        hooks.compile_hook(original._NOOP_HOOK, "MetadataHook0")
    code, writes = hooks.compile_hook(original.update, "MetadataHook0")
    assert writes == ["x"]
    assert 'Descriptor(values.at("x"))' in code


def test_cached_tile_heuristic_is_compiled(source_module):
    original = source_module(
        """
import functools
@functools.lru_cache(maxsize=1024)
def heuristics_for_tile_size(max_tile_size, *sizes):
    return min(max_tile_size, *sizes)
""",
        "flag_gems.utils.shape_utils",
    )
    source, record = build.source_module(original, "fg_aot")
    assert "heuristics_for_tile_size" in record["functions"]
    generated = {}
    exec(source, generated)
    heuristic = generated["heuristics_for_tile_size"]
    assert heuristic(128, 64) == heuristic(128, 64) == 64
    assert heuristic.cache_info().hits == 1


def test_metax_cached_mm_selector_uses_bound_kernels(source_module, monkeypatch):
    original = source_module(
        """
from functools import lru_cache
class Kernel:
    pass
_simt_row_kernel = Kernel()
mm_kernel = Kernel()
@lru_cache(maxsize=4096)
def _dispatch_mm(rows):
    return (_simt_row_kernel if rows == 1 else mm_kernel), 1, False
""",
        "_metax.ops.mm",
    )
    source, record = build.source_module(original, "fg_aot")
    assert "_dispatch_mm" in record["functions"]
    generated = {}
    exec(source, generated)
    spec = importlib.util.spec_from_file_location(
        "host_loader", SOURCE.with_name("load.py")
    )
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    hosts = loader.Hosts.__new__(loader.Hosts)
    row, gemm, partial = object(), object(), object()
    hosts.objects = {id(original._simt_row_kernel): row, id(original.mm_kernel): gemm}
    generated["_bind"](lambda value: hosts.objects.get(id(value), value))
    select = generated["_dispatch_mm"]
    assert select(1)[0] is row
    assert select(8)[0] is gemm
    assert select(1)[0] is row
    assert select.cache_info().hits == 1
    monkeypatch.setitem(
        sys.modules, "triton", types.SimpleNamespace(KernelInterface=original.Kernel)
    )
    monkeypatch.setitem(
        sys.modules, "flag_gems.runtime", types.SimpleNamespace(torch_device_fn=None)
    )
    hosts.objects[id(partial)] = gemm
    assert hosts.resolve({original._simt_row_kernel: partial})[row] is gemm


def test_native_host_cython_argument_and_tuple_choices(source_module):
    original = source_module("""
def _empty(size_t):
    blocks = (256, 512, 1024) if size_t else (1024,)
    return blocks

def _prepare_c_launch(double):
    tile = (64, 32) if double else 32
    return tile

def _launch(src, dst, signed, s_re, s_im):
    return signed, s_re, s_im
""")
    source, _ = build.source_module(original, "fg_aot")
    generated = {}
    exec(source, generated)
    assert "def _empty(size_t)" not in source
    assert "def _prepare_c_launch(double)" not in source
    assert "def _launch(src, dst, _signed, s_re, s_im)" in source
    for enabled in (False, True):
        args = (None, None, enabled, 1.0, -1.0)
        assert generated["_launch"](*args) == original._launch(*args)
        assert generated["_empty"](enabled) == original._empty(enabled)
        assert generated["_prepare_c_launch"](enabled) == original._prepare_c_launch(
            enabled
        )


def test_unequal_tuple_choices_in_generator(source_module):
    original = source_module("""
def choose(M, is_fp32):
    return next((m for m in ((128, 64, 32, 16, 8, 4) if not is_fp32 else (32, 16, 64, 8, 4)) if M % m == 0), None)
""")
    source, _ = build.source_module(original, "fg_aot")
    generated = {}
    exec(source, generated)
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.IfExp):
            assert not (
                isinstance(node.body, ast.Tuple)
                and isinstance(node.orelse, ast.Tuple)
                and len(node.body.elts) != len(node.orelse.elts)
            )
    for size in (128, 64, 12, 7):
        for fp32 in (False, True):
            assert generated["choose"](size, fp32) == original.choose(size, fp32)


def test_dynamic_slice_unpack_preserves_arity(source_module):
    original = source_module("""
def host(values, dim):
    minimum, maximum = values[2 * dim:2 * dim + 2]
    return minimum, maximum
""")
    source, _ = build.source_module(original, "fg_aot")
    assignment = next(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple)
    )
    assert not isinstance(assignment.value, ast.Subscript)
    generated = {}
    exec(source, generated)
    assert generated["host"]([0, 1, 2, 3], 1) == (2, 3)
    with pytest.raises(ValueError):
        generated["host"]([0, 1, 2], 1)


def test_source_manifest_records_published_line_endings(source_module):
    original = source_module("def host(value):\r\n    return value + 1\r\n")
    _, record = build.source_module(original, "fg_aot")
    published = Path(original.__file__).read_bytes()
    assert b"\r\n" in published
    assert record["sha256"] == hashlib.sha256(published).hexdigest()


def test_scatter_providers_stage_distinct_rank_modules(tmp_path, monkeypatch):
    def stage(provider, stem_family):
        def generate(inputs, wrapper, kernel, _buffer):
            rank = inputs[1].ndim
            assert kernel == f"_{stem_family}_jit_rank_{rank}"
            source = f"def {wrapper}(): return {provider!r}, {rank}\n"
            return types.SimpleNamespace(getvalue=lambda: source)

        for rank in range(1, 9):
            name = f"fg_test._flaggems_{stem_family}_rank_{rank}"
            monkeypatch.setitem(sys.modules, name, None)
        return build.stage_rank_modules(
            types.SimpleNamespace(IndentedBuffer=object, generate_code=generate),
            "fg_test",
            tmp_path,
            "scatter",
            stem_family=stem_family,
        )

    generic, shared = stage("generic", "scatter")
    vendor, hygon = stage("hygon", "hygon_scatter")
    assert shared.keys() == hygon.keys() == {str(rank) for rank in range(1, 9)}
    assert generic.keys().isdisjoint(vendor)
    for rank in ("1", "8"):
        assert generic[shared[rank]]._scatter_wrapper() == ("generic", int(rank))
        assert vendor[hygon[rank]]._scatter_wrapper() == ("hygon", int(rank))


def test_collect_modules_keeps_device_metadata_as_a_source_less_import(
    source_module, monkeypatch
):
    name = "flag_gems.runtime.backend._cambricon.utils"
    metadata = types.ModuleType(name)
    metadata.TOTAL_CORE_NUM = 48
    monkeypatch.setitem(sys.modules, name, metadata)
    flag_gems = types.ModuleType("flag_gems")
    flag_gems.runtime = types.SimpleNamespace(
        device=types.SimpleNamespace(vendor_name="cambricon")
    )
    monkeypatch.setitem(sys.modules, "flag_gems", flag_gems)
    for module in ("flag_gems.utils.pointwise_dynamic", "triton"):
        monkeypatch.setitem(sys.modules, module, types.ModuleType(module))
    provider = source_module(f"""
def host():
    from {name} import TOTAL_CORE_NUM
    return TOTAL_CORE_NUM
""")
    modules = build.collect_modules([provider.host])
    assert modules == {provider.__name__: provider}
    compiled, _ = build.source_module(provider, "fg_aot", modules)
    assert f"from {name} import TOTAL_CORE_NUM" in compiled


def test_source_generation_keeps_unexecuted_branches_and_loops(source_module):
    original = source_module("""
calls = []
def host(size, strides):
    calls.append(size)
    if size == 0:
        return []
    if size < 0:
        raise ValueError('negative size')
    result = []
    for index in range(size):
        if index % 2:
            result.append(index * strides[0])
        else:
            result.append(index + strides[1])
    return result
""")
    source, record = build.source_module(original, "fg_aot")
    assert original.calls == []
    generated = {}
    exec(source, generated)
    generated["_bind"](lambda value: value)
    assert generated["host"](0, (2, 3)) == []
    assert generated["host"](5, (2, 3)) == [3, 2, 5, 6, 7]
    with pytest.raises(ValueError, match="negative size"):
        generated["host"](-1, (2, 3))
    assert len(record["sha256"]) == 64


def test_closure_source_preserves_wrapper_and_free_variables(source_module):
    original = source_module("""
import functools
def target(value):
    return value * 3
def decorate(function):
    cache = {}
    @functools.wraps(function)
    def wrapper(value):
        if value not in cache:
            cache[value] = function(value) + 7
        return cache[value]
    return wrapper
wrapped = decorate(target)
""")
    source = build.closure_source(original.wrapped, "sample_host", "wrapped")
    assert build.function_identity(original.wrapped) != build.function_identity(
        original.target
    )
    generated = {}
    exec(source, generated)
    generated["_bind"](lambda value: value)
    closure = generated["make"](
        {
            name: cell.cell_contents
            for name, cell in zip(
                original.wrapped.__code__.co_freevars, original.wrapped.__closure__
            )
        }
    )
    assert closure(5) == 22
    assert closure(8) == 31


def test_device_query_closure_identity_survives_a_change_of_provider(source_module):
    compat = SOURCE.parents[1] / "accelerator/nvidia/_cuda_compat.py"
    text = compat.read_text()
    adapter = next(
        node
        for node in ast.parse(text).body
        if isinstance(node, ast.FunctionDef) and node.name == "_accept_plugin_device"
    )
    original = source_module(
        ast.get_source_segment(text, adapter)
        + """

import functools

def _plugin_device_index(device):
    return 2 if device == "flagos" else None

def build_query(device):
    return ("build", device)

def runtime_query(device):
    return ("runtime", device)

get_device_properties = _accept_plugin_device(build_query)
"""
    )
    before = original.get_device_properties
    source = build.closure_source(before, original.__name__, "get_device_properties")
    after = original._accept_plugin_device(original.runtime_query)
    original.get_device_properties = after

    assert before.__wrapped__ is original.build_query
    assert after.__wrapped__ is original.runtime_query
    assert build.function_identity(before) == build.function_identity(after)
    generated = {}
    exec(source, generated)
    generated["_bind"](lambda value: value)
    closure = generated["make"]({"fn": after.__wrapped__})
    assert closure("flagos") == ("runtime", 2)
    assert closure(3) == ("runtime", 3)


def test_source_generation_keeps_provider_behind_a_compatibility_wrapper(source_module):
    provider = source_module("def host(value):\n    return value * 3\n")
    original = provider.host

    def wrapper(value):
        return original(value) + 7

    wrapper.__wrapped__ = original
    provider.host = wrapper
    source, record = build.source_module(provider, "fg_aot")
    generated = {}
    exec(source, generated)

    assert generated["host"](5) == 15
    assert provider.host(5) == 22
    assert record["functions"] == ["host"]


def test_identical_source_does_not_touch_build_artifact(tmp_path):
    path = tmp_path / "host.pyx"
    build.write_changed(path, "def f(): return 1\n")
    before = path.stat().st_mtime_ns
    build.write_changed(path, "def f(): return 1\n")
    assert path.stat().st_mtime_ns == before
    build.write_changed(path, "def f(): return 2\n")
    assert path.read_text() == "def f(): return 2\n"


def test_lambda_closure_retains_free_variables_and_defaults(source_module):
    original = source_module("""
def make(scale):
    return lambda value, offset=7: value * scale + offset
wrapped = make(3)
""")
    original.wrapped.__name__ = "wrapped"
    source = build.closure_source(original.wrapped, "sample_host", "wrapped")
    generated = {}
    exec(source, generated)
    generated["_bind"](lambda value: value)
    closure = generated["make"]({"scale": 3})
    assert closure(5) == 22
    assert closure(8, offset=2) == 26


def test_shadowed_device_definition_keeps_the_original_jit_alias(source_module):
    original = source_module("""
decorations = []
def device(function):
    decorations.append(function)
    return object()
@device
def copy_(value):
    return value
device_copy = copy_
def copy_(value):
    return device_copy
""")
    source, _ = build.source_module(original, "fg_aot")
    assert "@device" not in source
    assert source.count("def copy_(") == 1
    generated = {}
    exec(source, generated)
    generated["_bind"](lambda value: value)
    assert generated["copy_"](None) is original.device_copy
    assert len(original.decorations) == 1


@pytest.mark.parametrize(
    "vendor,major,hygon_provider,one_dim,fixed,tiles",
    [
        ("hygon", 9, False, False, 0, (2, 4, 16)),
        ("hygon", 9, True, False, 0, (2, 4, 16)),
        ("hygon", 9, True, True, 64, (64,)),
        ("nvidia", 8, False, False, 0, (2, 4, 16)),
        ("nvidia", 9, False, False, 64, (1, 1, 64)),
        ("nvidia", 9, False, True, 1024, (1024,)),
    ],
)
def test_pointwise_fill_tiles_match_kernel_rank(
    native_kernel_runtime, vendor, major, hygon_provider, one_dim, fixed, tiles
):
    runtime = native_kernel_runtime
    runtime._launcher.backend_contract = lambda: {"vendor": vendor}
    runtime.torch.device = types.SimpleNamespace
    runtime._C._exchangeDevice = lambda index: None
    runtime._C._set_device = lambda index: None
    runtime._pointwise_helpers = (
        lambda budget, *shape: (2, 4, 16),
        lambda size: 4,
        None,
        None,
        lambda schema: False,
        major,
    )

    def schedule(*args, fill_tile):
        assert fill_tile == fixed
        return lambda args, kwargs: None

    runtime._launcher.PointwiseSchedule = schedule
    owner = types.SimpleNamespace(
        _scalar_fn=types.SimpleNamespace(__name__="fill_scalar_func"),
        _native_pointwise_hygon=hygon_provider,
        fx=types.SimpleNamespace(
            num_output_tensors=lambda: 1, is_tensor=lambda i: i == 0
        ),
        config=types.SimpleNamespace(
            prefer_block_pointer=False,
            prefer_1d_tile=one_dim,
            max_tile_size=1024,
            max_grid_size=(65535,),
        ),
    )
    tensor = types.SimpleNamespace(
        shape=(3, 5, 66),
        numel=lambda: 990,
        stride=lambda: (660, 132, 2),
        device=types.SimpleNamespace(index=0),
    )
    launch = {}
    kernel = types.SimpleNamespace(run=lambda *args, **kwargs: launch.update(kwargs))
    overload = runtime.PointwiseOverload(owner, 3, kernel)
    assert overload(tensor, 0, out0=tensor) is tensor
    keys = ["tile_size"] if one_dim else [f"tile_size{i}" for i in range(3)]
    assert {k: v for k, v in launch.items() if k.startswith("tile_size")} == dict(
        zip(keys, tiles)
    )


@pytest.mark.parametrize(
    "rank, has_flags, boolean_output, expected",
    [
        (2, True, False, {"in0_broadcast": True, "in1_broadcast": False}),
        (2, True, True, {"in0_broadcast": False, "in1_broadcast": False}),
        (2, False, False, {}),
        (0, True, False, {}),
    ],
)
def test_kunlunxin_pointwise_python_broadcast_arguments(
    native_kernel_runtime, rank, has_flags, boolean_output, expected
):
    runtime = native_kernel_runtime
    runtime.torch.bool = object()
    runtime.torch.device = types.SimpleNamespace
    runtime._C._exchangeDevice = lambda index: None
    runtime._C._set_device = lambda index: None
    # Tensor subclasses can decline the native schedule.
    runtime._launcher.PointwiseSchedule = lambda *args, **kw: lambda args, kw: None
    runtime._pointwise_helpers = (
        lambda budget, *shape: shape,
        lambda size: 1,
        None,
        None,
        lambda schema: False,
        0,
    )
    owner = types.SimpleNamespace(
        _native_pointwise_kunlunxin=True,
        fx=types.SimpleNamespace(
            num_output_tensors=lambda: 1, is_tensor=lambda i: i != 1
        ),
        config=types.SimpleNamespace(
            prefer_block_pointer=False,
            prefer_1d_tile=False,
            max_tile_size=1024,
            max_grid_size=(65535,),
        ),
    )

    def tensor(strides):
        return types.SimpleNamespace(
            shape=(2, 3)[:rank],
            numel=lambda: 6 if rank else 1,
            stride=lambda: strides[:rank],
            device=types.SimpleNamespace(index=0),
            dtype=runtime.torch.bool if boolean_output else object(),
        )

    launch = {}
    kernel = types.SimpleNamespace(
        arg_names=("in0_broadcast", "in1_broadcast") if has_flags else (),
        run=lambda *args, **kwargs: launch.update(kwargs),
    )
    out = tensor((3, 1))
    overload = runtime.PointwiseOverload(owner, rank, kernel)
    assert overload(tensor((0, 0)), 2, tensor((0, 1)), out0=out) is out
    assert {k: v for k, v in launch.items() if k.endswith("_broadcast")} == expected


def test_vendor_pointwise_cache_accepts_the_published_config_without_balance_grid():
    from types import SimpleNamespace

    path = SOURCE.with_name("runtime.py")
    tree = ast.parse(path.read_text())
    function = next(
        node
        for node in tree.body
        if getattr(node, "name", None) == "pointwise_instantiate"
    )
    calls = []

    def adapter(owner, rank, kernel):
        calls.append((rank, kernel))
        return object()

    namespace = {
        "EnflamePointwiseOverload": adapter,
        "PointwiseOverload": adapter,
        "_kernel_factory": lambda owner, rank: rank,
    }
    exec(compile(ast.Module([function], []), str(path), "exec"), namespace)
    owner = SimpleNamespace(
        config=SimpleNamespace(prefer_block_pointer=True),
        overloads={},
        _native_pointwise_module="published.vendor.pointwise",
    )
    first = namespace["pointwise_instantiate"](owner, 1)
    assert namespace["pointwise_instantiate"](owner, 1) is first
    assert namespace["pointwise_instantiate"](owner, 3) is not first
    assert calls == [(1, 1), (3, 3)]


def test_dataclass_constructor_preserves_enum_default_and_factory(source_module):
    original = source_module("""
from dataclasses import dataclass, field
from enum import Enum
class Mode(Enum):
    DEFAULT = 1
@dataclass(frozen=True)
class Descriptor:
    shape: tuple
    mode: Mode = Mode.DEFAULT
    values: list = field(default_factory=list)
    def __post_init__(self):
        if len(self.shape) == 0:
            raise ValueError('empty shape')
""")
    source, _ = build.source_module(original, "fg_aot")
    generated = {}
    exec(source, generated)
    a, b = generated["Descriptor"]((3, 5)), generated["Descriptor"]((7,))
    assert isinstance(a, original.Descriptor)
    assert a.mode is original.Mode.DEFAULT
    a.values.append(9)
    assert b.values == []
    with pytest.raises(ValueError, match="empty shape"):
        generated["Descriptor"](())


def test_function_local_import_uses_prebuilt_binding(source_module):
    original = source_module("""
def host(value):
    from math import ceil
    return ceil(value)
""")
    source, _ = build.source_module(original, "fg_aot", {"math"})
    runtime = sys.modules["fg_aot"].runtime
    calls = []

    def binding(module, name):
        calls.append((module, name))
        return lambda value: 42

    runtime.import_attribute = binding
    generated = {}
    exec(source, generated)
    assert generated["host"](1.5) == 42
    assert calls == [("math", "ceil")]


def test_metadata_exception_region_keeps_conversion_and_error(source_module):
    original = source_module("""
def host(dim):
    try:
        dim = list(dim)
    except TypeError:
        raise TypeError(f'invalid dimensions: {type(dim)}')
    return dim
""")
    source, record = build.source_module(original, "fg_aot")
    generated = {}
    exec(source, generated)
    (region,) = record["regions"]
    helper = generated[region["name"]]
    assert region["inputs"] == region["outputs"] == ["dim"]
    dimensions = [1, 2]
    assert helper(dimensions) == dimensions
    assert helper(dimensions) is not dimensions
    with pytest.raises(TypeError, match="invalid dimensions"):
        helper(None)


@pytest.mark.parametrize(
    "expression,values,expected,effects",
    [
        ("any(check(x) for x in values)", [1, 0], True, [1]),
        ("all(check(x) for x in values)", [0, 1], False, [0]),
        ("next(x for x in values if check(x))", [0, 2, 3], 2, [0, 2]),
        ("sum(check(x) for x in values)", [0, 2, 3], 2, [0, 2, 3]),
        ("max(check(x) for x in values)", [0, 2, 3], True, [0, 2, 3]),
    ],
)
def test_iterator_regions_preserve_lazy_effect_order(
    source_module, expression, values, expected, effects
):
    original = source_module(
        "effects = []\n"
        "def check(value):\n    effects.append(value)\n    return bool(value)\n"
        f"def host(values):\n    return {expression}\n"
    )
    source, record = build.source_module(original, "fg_aot")
    generated = {}
    exec(source, generated)
    generated["_bind"](lambda value: value)
    (region,) = [r for r in record["regions"] if r.get("kind") == "expression"]
    assert region["inputs"] == ["values"]
    assert generated[region["name"]](values) == expected
    assert original.effects == effects


@pytest.mark.parametrize(
    "consumer,error", [("next", StopIteration), ("max", ValueError)]
)
def test_iterator_regions_preserve_empty_errors(source_module, consumer, error):
    original = source_module(
        f"def host(values):\n    return {consumer}(x for x in values)\n"
    )
    source, record = build.source_module(original, "fg_aot")
    generated = {}
    exec(source, generated)
    (region,) = record["regions"]
    with pytest.raises(error):
        generated[region["name"]]([])


def test_iterator_scope_keeps_outer_iterable_and_nested_captures(source_module):
    original = source_module("""
def host(values, offset):
    return sum(values + inner + offset for values in values for inner in [values])
""")
    source, record = build.source_module(original, "fg_aot")
    generated = {}
    exec(source, generated)
    (region,) = record["regions"]
    assert region["inputs"] == ["offset", "values"]
    assert generated[region["name"]](3, [1, 2]) == original.host([1, 2], 3) == 12


def test_object_loop_keeps_live_inputs_and_original_exception(source_module):
    original = source_module("""
class Buffer:
    def __init__(self, value):
        if value < 0:
            raise ValueError('negative buffer')
        self.value = value
def host(values, output):
    for value in values:
        buffer = Buffer(value)
        output.append(buffer.value)
    return output
""")
    source, record = build.source_module(original, "fg_aot")
    generated = {}
    exec(source, generated)
    generated["_bind"](lambda value: value)
    (region,) = [r for r in record["regions"] if r.get("kind") == "object_loop"]
    assert region["inputs"] == ["output", "values"]
    output = []
    assert generated[region["name"]](output, [2, 3]) is None
    assert output == [2, 3]
    with pytest.raises(ValueError, match="negative buffer"):
        generated[region["name"]](output, [4, -1, 5])
    assert output == [2, 3, 4]


@pytest.mark.parametrize(
    "body",
    [
        "for value in values:\n    result = value\nreturn result",
        "for value in values:\n    output[0] = value\nreturn output",
        "for value in values:\n    if value:\n        break\nreturn output",
        "for value in values:\n    return value\nreturn output",
        "for value in values:\n    output.append(locals())\nreturn output",
    ],
)
def test_object_loop_refuses_escaping_bindings_or_control(source_module, body):
    source = "def host(values, output):\n" + "\n".join(
        "    " + s for s in body.splitlines()
    )
    original = source_module(source)
    _, record = build.source_module(original, "fg_aot")
    assert not [r for r in record["regions"] if r.get("kind") == "object_loop"]


def test_typed_iterator_regions_lower_without_root_fallback(source_module, tmp_path):
    torch = pytest.importorskip("torch")
    original = source_module("""
import itertools
effects = []
class MetadataView:
    def __init__(self, value):
        self.rank = value.ndim
def host(values, dim):
    shapes = [list(value.shape) for value in values]
    rank = max(value.ndim for value in values)
    mismatch = any(value.ndim != rank for value in values)
    uniform = all(value.ndim == rank for value in values)
    ref = next(value for value in values if value.ndim == rank)
    smallest = min(value.shape[0] for value in values if value.ndim == rank)
    total = sum(shape[dim] for shape in shapes)
    offsets = list(itertools.accumulate([shape[dim] for shape in shapes], initial=0))
    for value in values:
        view = MetadataView(value)
        effects.append(view.rank)
    return rank, mismatch, ref, total, offsets, uniform, smallest
""")
    original.MetadataView.__module__ = "flag_gems.metadata_fixture"
    source, record = build.source_module(original, "fg_aot")
    compiled = {}
    exec(source, compiled)
    spec = importlib.util.spec_from_file_location(
        "test_iterator_compiler",
        SOURCE.parent / "compiler/__init__.py",
        submodule_search_locations=[str(SOURCE.parent / "compiler")],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    frontend = __import__(spec.name + ".frontend", fromlist=["Frontend"])
    hosts = types.SimpleNamespace(
        originals={original.__name__: original},
        manifest={"modules": {original.__name__: record}},
        modules={original.__name__: types.SimpleNamespace(**compiled)},
        resolve=lambda fn: fn,
    )
    helpers = []

    def register(function, prefix):
        helpers.append(function)
        return len(helpers) - 1

    compiler = frontend.Frontend(
        hosts, types.SimpleNamespace(register_foreign=register)
    )
    generated = compiler.source(
        original.host,
        "def f(values: List[torch.Tensor], dim: int) -> Tuple[int, bool, torch.Tensor, int, List[int], bool, int]: pass",
    )
    assert not compiler.fallback_functions, compiler.fallback_reasons
    assert len(helpers) == 7
    schema = torch.library.Library("flagos_source_native", "FRAGMENT")
    schema.define(
        "foreign_value(int slot, Any[] args, Dict(str, Any) kwargs) -> Any",
        alias_analysis="CONSERVATIVE",
    )
    executed = []

    def invoke(slot, args, kwargs):
        executed.append(slot)
        return helpers[slot](*args, **kwargs)

    schema.impl(
        "foreign_value",
        invoke,
        "CompositeExplicitAutograd",
    )
    path = tmp_path / "iterator_host.py"
    path.write_text(generated)
    spec = importlib.util.spec_from_file_location("test_iterator_host", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    scripted = torch.jit.script(module.Host())
    for values in (
        [torch.empty(2, 3), torch.empty(4, 3)],
        [torch.empty(2, 1, 3)],
        [torch.empty(2, 3), torch.empty(0, 3), torch.empty(4)],
    ):
        original.effects.clear()
        executed.clear()
        actual = scripted(values, 0)
        # Only the opaque class loop needs Cython; scalar generator reductions
        # and cumulative offsets execute directly in the generated typed host.
        assert executed == [6]
        assert original.effects == [value.ndim for value in values]
        expected = original.host(values, 0)
        assert actual[:2] == expected[:2]
        assert actual[2] is expected[2]
        assert actual[3:] == expected[3:]
    with pytest.raises(Exception, match="empty"):
        scripted([], 0)


def test_local_callback_region_retains_each_calls_capture(source_module):
    original = source_module("""
callbacks = []
def install(callback):
    callbacks.append(callback)
def host(value):
    if value is not None:
        def callback(scale, value=value):
            return value * scale
        install(callback)
    return value
""")
    source, record = build.source_module(original, "fg_aot")
    generated = {}
    exec(source, generated)
    generated["_bind"](lambda value: value)
    (region,) = [r for r in record["regions"] if r.get("kind") == "closure"]
    assert region["inputs"] == ["value"]
    helper = generated[region["name"]]
    helper(3)
    helper(7)
    assert [callback(5) for callback in original.callbacks] == [15, 35]


def test_local_callback_region_refuses_nonlocal_mutation(source_module):
    original = source_module("""
def install(callback):
    callback()
def host(value):
    def callback():
        nonlocal value
        value += 1
    install(callback)
    return value
""")
    _, record = build.source_module(original, "fg_aot")
    assert not [r for r in record["regions"] if r.get("kind") == "closure"]


def test_shared_host_class_keeps_dynamic_control_flow(source_module):
    original = source_module(
        """
class Schedule:
    def __init__(self, size):
        self.size = size
    @property
    def work(self):
        return self.size * 3
    def run(self):
        result = 0
        for i in range(self.work):
            result += i
        return result
def host(size):
    return Schedule(size).run()
""",
        "flag_gems.testing_source",
    )
    source, record = build.source_module(original, "fg_aot")
    generated = {}
    exec(source, generated)
    assert "Schedule" in record["functions"]
    assert generated["host"](0) == 0
    assert generated["host"](5) == sum(range(15))


@pytest.mark.parametrize("wheel_origin", [False, True])
def test_vendor_alias_class_binds_original_kernel_from_its_wheel(
    source_module, tmp_path, wheel_origin
):
    original = source_module(
        """
from functools import partial
from operator import mul
kernel = partial(mul, 3)
class Helper:
    @staticmethod
    def forward(size):
        return kernel(size)
def host(size):
    return Helper.forward(size)
""",
        "_vendor.ops.example",
    )
    if wheel_origin:
        path = tmp_path / "flag_gems/runtime/backend/_vendor/ops/example.py"
        path.parent.mkdir(parents=True)
        path.write_text(Path(original.__file__).read_text())
        original.__file__ = str(path)
    source, record = build.source_module(original, "fg_aot")
    generated = {}
    exec(source, generated)
    calls = []

    def resolved_kernel(size):
        calls.append(size)
        return original.kernel(size)

    generated["_bind"](
        lambda value: resolved_kernel if value is original.kernel else value
    )
    assert generated["host"](0) == 0
    assert generated["host"](7) == 21
    assert ("Helper" in record["functions"]) == wheel_origin
    assert calls == ([0, 7] if wheel_origin else [])


@pytest.mark.parametrize("family", ["index", "nonzero", "gather"])
def test_metax_generated_indexing_hosts_bind_the_expected_rank_keys(tmp_path, family):
    import io

    seen = {}

    def generate(inputs, wrapper, kernel, buffer):
        if family == "index":
            value, indices = inputs
            key = f"inp_rank_{value.ndim}_indices_len_{len(indices)}_index_rank_{indices[0].ndim}"
        elif family == "nonzero":
            key = str(inputs[4])
        else:
            key = str(inputs[0].ndim)
        assert key not in seen
        seen[key] = kernel
        buffer.write(f"def {wrapper}():\n    return {kernel!r}\n")
        return buffer

    provider = types.SimpleNamespace(generate_code=generate, IndentedBuffer=io.StringIO)
    args = provider, f"test_metax_staged_{family}", tmp_path
    if family == "index":
        modules, ranks = build.stage_index_modules(*args)
        expected = {
            f"inp_rank_{n}_indices_len_{count}_index_rank_{rank}"
            for n in range(1, 6)
            for count in range(1, n + 1)
            for rank in (1, 2)
        }
    elif family == "nonzero":
        modules, ranks = build.stage_nonzero_modules(*args)
        expected = {str(n) for n in range(1, 6)}
    else:
        modules, ranks = build.stage_rank_modules(*args, family)
        expected = {str(n) for n in range(1, 9)}
    try:
        assert ranks.keys() == expected
        for key, name in ranks.items():
            assert getattr(modules[name], f"_{family}_wrapper")() == seen[key]
    finally:
        for name in modules:
            sys.modules.pop(name, None)


def test_typed_host_checks_optional_tensor_lists():
    torch = pytest.importorskip("torch")
    # Load only the type emitter, without importing the hardware FlagGems package.
    path = SOURCE.parent / "compiler/bundle.py"
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "argument_check"
    ]
    namespace = {}
    exec(compile(tree, str(path), "exec"), namespace)
    check = namespace["argument_check"]
    for arg, expected in (
        ("Tensor?[]", "isOptionalTensorList"),
        ("Tensor[]", "isTensorList"),
        ("int[]", "isIntList"),
    ):
        schema = torch._C.parse_schema(f"test({arg} indices) -> Tensor")
        assert check(schema.arguments[0].type, "a0") == f"a0.{expected}()"
    with pytest.raises(KeyError):
        check(
            torch._C.parse_schema("test(int?[] indices) -> Tensor").arguments[0].type,
            "a0",
        )


@pytest.mark.parametrize(
    "vendor,provider_name,dependency_name",
    [
        ("hygon", "_hygon.ops.bmm.bmm", "_hygon.ops.bmm.regular"),
        (
            "hygon",
            "flag_gems.runtime.backend._hygon.ops.bmm.bmm",
            "flag_gems.runtime.backend._hygon.ops.bmm.regular",
        ),
        ("thead", "_thead.ops.cat", "flag_gems.ops.cat"),
        ("thead", "flag_gems.runtime.backend._thead.ops.cat", "flag_gems.ops.cat"),
    ],
)
def test_native_host_binds_imported_kernel_modules(
    vendor, provider_name, dependency_name, tmp_path, monkeypatch
):
    spec = importlib.util.spec_from_file_location(
        "host_loader", SOURCE.with_name("load.py")
    )
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    runtime = types.SimpleNamespace(
        device=types.SimpleNamespace(vendor_name=vendor), torch_device_fn=object()
    )
    gems = types.ModuleType("flag_gems")
    gems.runtime = runtime
    monkeypatch.setitem(sys.modules, "flag_gems", gems)
    monkeypatch.setitem(sys.modules, "flag_gems.runtime", runtime)
    for name in ("flag_gems.utils.pointwise_dynamic", "triton"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))

    def module(name, source):
        path = tmp_path / f"{name}.py"
        path.write_text(source)
        result = types.ModuleType(name)
        result.__file__ = str(path)
        monkeypatch.setitem(sys.modules, name, result)
        exec(compile(source, str(path), "exec"), vars(result))
        return result

    regular = module(
        dependency_name,
        "REGULAR_KERNELS = {0: 'original'}\ndef launch_regular(): return REGULAR_KERNELS[0]\n",
    )
    provider = module(provider_name, "def host(): return regular.launch_regular()\n")
    provider.regular = regular
    provider.unrelated = types.ModuleType("unrelated.regular")
    modules = build.collect_modules([provider.host])
    assert set(modules) == {provider.__name__, regular.__name__}
    compiled = types.ModuleType("compiled_regular")
    monkeypatch.setitem(sys.modules, "fg_aot", types.SimpleNamespace(runtime=runtime))
    source, record = build.source_module(regular, "fg_aot", modules)
    exec(source, vars(compiled))
    compiled._bind(
        lambda value: {0: "bound"} if value is regular.REGULAR_KERNELS else value
    )
    hosts = loader.Hosts.__new__(loader.Hosts)
    hosts.objects = {}
    hosts.modules = {regular.__name__: compiled}
    hosts.manifest = {
        "backend": {"vendor": vendor},
        "modules": {regular.__name__: record},
    }
    resolved = hosts.resolve(regular)
    assert resolved.launch_regular() == "bound"
    assert hosts.resolve(regular) is resolved
    assert regular.launch_regular() == "original"
