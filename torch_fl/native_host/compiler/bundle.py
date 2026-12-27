# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Compile the installed FlagGems registry into shape-independent host programs."""

import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import sysconfig
from types import SimpleNamespace

import torch
import flag_gems
from .frontend import Frontend
from .ir import emit, HEADER
from .hooks import compile_hook
from .coverage import discover_variants, write_coverage
from .entries import emit_entries, HEADER as TYPED_HEADER


class Recorder:
    def __init__(self, hosts):
        self.hosts = hosts
        self.records = {"kernel": [], "pointwise": [], "foreign": [], "global": []}
        self.references = {}
        for module_name, module in sorted(hosts.originals.items()):
            for name, value in vars(module).items():
                path = [name]
                for _ in range(5):
                    self.references.setdefault(
                        id(value), {"module": module_name, "path": path[:]}
                    )
                    if not hasattr(value, "arg_names") or not hasattr(value, "fn"):
                        break
                    value = value.fn
                    path.append("fn")
        for module_name, module in sorted(hosts.modules.items()):
            for name, value in vars(hosts.originals[module_name]).items():
                if (
                    isinstance(value, type)
                    and value.__module__ == module_name
                    and hasattr(module, name)
                ):
                    resolved = getattr(module, name)
                    for attribute in vars(value):
                        if attribute.startswith("__") or not hasattr(
                            resolved, attribute
                        ):
                            continue
                        member = getattr(resolved, attribute)
                        self.references.setdefault(
                            id(member),
                            {"generated": module_name, "path": [name, attribute]},
                        )
            for record in hosts.manifest["modules"][module_name].get("regions", []):
                value = getattr(module, record["name"])
                self.references[id(value)] = {
                    "generated": module_name,
                    "path": [record["name"]],
                }

    def symbol(self, value):
        if (
            inspect.isfunction(value)
            and value.__module__ == "torch"
            and getattr(torch, value.__name__, None) is value
        ):
            return {"builtin_module": "torch", "path": [value.__name__]}
        if inspect.ismethod(value) and hasattr(value.__self__, "_schema"):
            schema = value.__self__._schema
            return {
                "operator": schema.name,
                "overload": schema.overload_name or "default",
                "method": value.__name__,
            }
        if id(value) in self.references:
            return self.references[id(value)]
        for original, resolved in self.hosts.objects.items():
            if resolved is value and original in self.references:
                return self.references[original]
        raise NotImplementedError("unbound source symbol " + repr(value))

    def add(self, kind, record):
        index = len(self.records[kind])
        self.records[kind].append(record)
        return index

    def register_script_kernel(self, entry):
        return self.add("kernel", {"symbol": self.symbol(entry.original)})

    def register_pointwise(self, owner):
        return self.add("pointwise", {"symbol": self.symbol(owner)})

    def register_foreign_projection(self, function, attribute):
        return self.add(
            "foreign",
            {"symbol": self.symbol(function), "prefix": [], "attribute": attribute},
        )

    def register_foreign(self, function, prefix):
        return self.add(
            "foreign",
            {
                "symbol": self.symbol(function),
                "prefix": [self.symbol(v) for v in prefix],
            },
        )

    def register_global(self, module, name, kind):
        return self.add(
            "global", {"symbol": {"module": module, "path": [name]}, "type": kind}
        )


def cpp_type(t):
    kind = t.kind()
    if kind == "OptionalType":
        return "std::optional<" + cpp_type(t.getElementType()) + ">"
    if kind == "ListType":
        return "std::vector<" + cpp_type(t.getElementType()) + ">"
    return {
        "TensorType": "at::Tensor",
        "IntType": "int64_t",
        "FloatType": "double",
        "BoolType": "bool",
        "StringType": "std::string",
        "DeviceObjType": "c10::Device",
    }[kind]


def argument_check(t, value):
    if t.kind() == "OptionalType":
        return (
            "("
            + value
            + ".isNone() || "
            + argument_check(t.getElementType(), value)
            + ")"
        )
    if t.kind() == "ListType":
        element = t.getElementType()
        if (
            element.kind() == "OptionalType"
            and element.getElementType().kind() == "TensorType"
        ):
            return value + ".isOptionalTensorList()"
        return (
            value
            + "."
            + {"TensorType": "isTensorList", "IntType": "isIntList"}[element.kind()]
            + "()"
        )
    return (
        value
        + "."
        + {
            "TensorType": "isTensor",
            "IntType": "isInt",
            "FloatType": "isDouble",
            "BoolType": "isBool",
            "StringType": "isString",
            "DeviceObjType": "isDevice",
        }[t.kind()]
        + "()"
    )


NATIVE_HEADER = r"""
#include "source_host.h"
using SourceKwarg=at::native::flagos::PyKwarg;
inline bool HookTruth(const c10::IValue& value) {
 if(value.isBool())return value.toBool();if(value.isInt())return value.toInt()!=0;
 if(value.isDouble())return value.toDouble()!=0;if(value.isNone())return false;
 if(value.isString())return !value.toStringRef().empty();
 TORCH_CHECK(false,"unsupported native metadata-hook condition");
}
inline c10::IValue SourceValue(c10::IValue value) {
 if(value.isTensor()) {
  const auto& tensor=value.toTensor();
  if(!tensor.defined())return c10::IValue();
  if(tensor.device().is_cpu() && tensor.unsafeGetTensorImpl()->is_wrapped_number())return c10::IValue(tensor.item());
 }
 return value;
}
"""


def _write_host_shards(build_temp, prologue, declarations, epilogue, jobs):
    """Keep the bindings in one translation unit and compile the hosts beside it."""
    host_dir = build_temp / "host_shards"
    host_dir.mkdir(exist_ok=True)
    binding = host_dir / "bindings.cpp"
    binding.write_text(
        prologue
        + "\n".join(signature for signature, _ in declarations)
        + "\n"
        + epilogue
    )
    sources = [binding]
    for index in range(jobs):
        path = host_dir / f"hosts_{index}.cpp"
        path.write_text(
            HEADER + "\n".join(code for _, code in declarations[index::jobs])
        )
        sources.append(path)
    return sources


def _shard_build_jobs(jobs):
    gib = 1024**3
    physical = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    limits = [physical] if physical > 0 else []
    for path in (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ):
        try:
            limit = int(Path(path).read_text())
        except (OSError, ValueError):
            continue
        if limit > 0:
            limits.append(limit)
    if not limits:
        return jobs
    # Reserve memory for Python and the linker while the compiler workers run.
    return min(jobs, max(1, (min(limits) - 6 * gib) // (3 * gib)))


def build(directory, hosts, names, *, source_root, build_temp, emit_only=False, jobs=1):
    from setuptools import Extension, Distribution
    from torch_fl import _build_config

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source_root = Path(source_root)
    build_temp = Path(build_temp)
    build_temp.mkdir(parents=True, exist_ok=True)
    registry = list(flag_gems._FULL_CONFIG)
    if _build_config.ACCELERATOR == "nvidia":
        # ATen passes the same functional arguments when the native out
        # adapters call the published, bounds-masked NLL providers.
        for operator, name in (
            ("nll_loss_forward", "nll_loss_nd_forward"),
            ("nll_loss_backward", "nll_loss_nd_backward"),
        ):
            if name in hosts.original_ops:
                registry.append((operator, hosts.original_ops[name]))
    variants, entries = discover_variants(
        registry,
        hosts.original_ops,
        names,
        torch._C._jit_get_schemas_for_operator,
    )
    selections = hosts.manifest.get("source_variants", {}).get("entries", [])
    tensor_ranks = {}
    index_copy = hosts.original_ops.get("index_copy_")
    if (
        _build_config.ACCELERATOR == "metax"
        and "4" in hosts.index_copy_ranks
        and index_copy is not None
        and index_copy.__module__ == "flag_gems.ops.index_copy_"
    ):
        # The pinned generator exposes a separate host and kernel per rank.
        # This specialization is admitted only for the rank compiled in the frontend.
        tensor_ranks["index_copy_"] = {"inp": 4, "src": 4}
    selected_names = {row["id"] for row in selections}
    selected_dtypes = {row["id"]: row["dtypes"] for row in selections}
    if selected_names & hosts.original_ops.keys():
        raise ValueError("published source identifier shadows an existing host")
    for row in selections:
        function = hosts.source_variant_functions[row["id"]]
        alternatives, _ = discover_variants(
            [(row["op"].removeprefix("aten::"), SimpleNamespace(__name__=row["id"]))],
            {row["id"]: function},
            {row["id"]},
            torch._C._jit_get_schemas_for_operator,
        )
        variants.extend(alternatives)
    catalog = json.loads(torch.ops.flagos.native_source_typed_catalog())
    compiler = hosts.manifest["backend"]["compiler_distribution"]
    cohort = {
        "vendor": _build_config.ACCELERATOR,
        "torch": hosts.manifest["torch"],
        "triton": hosts.manifest["triton"],
        "compiler_distribution": compiler,
        "flag_gems": importlib.metadata.version("flag_gems"),
        "host_manifest_sha256": hashlib.sha256(
            json.dumps(hosts.manifest, sort_keys=True).encode()
        ).hexdigest(),
        "selected_hosts": sorted(names),
    }
    if compiler["name"] == "flagtree":
        cohort["flagtree"] = compiler["version"]
    write_coverage(directory, entries, [], [], cohort=cohort)
    recorder = Recorder(hosts)
    library = torch.library.Library("flagos_script_host", "DEF")
    library.define(
        "launch(int slot, Any[] args, Dict(str, Any) kwargs, int grid_id, int[] captures) -> ()",
        alias_analysis="CONSERVATIVE",
    )
    library.define("deterministic() -> bool", alias_analysis="CONSERVATIVE")
    library.define("dtype_is_floating_point(ScalarType dtype) -> bool")
    library.define("dtype_is_complex(ScalarType dtype) -> bool")
    for kind in ("bool", "int", "float", "str"):
        library.define(f"global_{kind}(int slot) -> {kind}")
    library.define("data_ptr(Tensor tensor) -> int")
    library.define("scalar_truth(Scalar value) -> bool")
    library.define("assign_full_slice(Tensor(a!) target, Scalar value) -> ()")
    library.define(
        "descriptor(Tensor base, int[] shape, int[] strides, int[] block_shape, str padding) -> Any",
        alias_analysis="CONSERVATIVE",
    )
    declarations = []
    successful = []
    failed = []
    sample = None
    native_groups = {}
    hook_records = []
    hook_declarations = []
    seen_hooks = set()
    metadata_sources = {}
    for original in hosts.originals.values():
        for function in vars(original).values():
            if (
                not inspect.isfunction(function)
                or id(function) in seen_hooks
                or function.__module__ not in hosts.originals
            ):
                continue
            seen_hooks.add(id(function))
            name = "MetadataHook" + str(len(hook_records))
            try:
                code, writes = compile_hook(function, name)
            except (NotImplementedError, OSError, TypeError, SyntaxError):
                continue
            hook_declarations.append(code)
            hook_records.append(
                {
                    "symbol": recorder.symbol(function),
                    "name": name,
                    "writes": writes,
                    "sha256": hashlib.sha256(
                        inspect.getsource(function).encode()
                    ).hexdigest(),
                }
            )
    for index, (name, function, signature, public) in enumerate(variants):
        namespace = "Host" + str(index)
        checkpoints = {kind: len(records) for kind, records in recorder.records.items()}
        try:
            frontend = Frontend(hosts, recorder)
            source = frontend.source(
                function, signature, input_dtypes=selected_dtypes.get(name, ())
            )
            if function in frontend.fallback_functions:
                raise NotImplementedError(
                    "root host requires compiled object semantics: "
                    + frontend.fallback_reasons.get(function, "unsupported source")
                )
            path = build_temp / (namespace + ".py")
            path.write_text(source)
            spec = importlib.util.spec_from_file_location("bundle_" + namespace, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            scripted = torch.jit.script(module.Host())
            graph = scripted.forward.graph.copy()
            torch._C._jit_pass_inline(graph)
            torch._C._jit_pass_peephole(graph)
            torch._C._jit_pass_cse(graph)
            torch._C._jit_pass_dce(graph)
            grids = [
                torch.jit.script(getattr(module, "grid_" + str(i)))
                for i in range(len(frontend.grids))
            ]
            code = "\n".join(
                emit(f.graph, function_name="Grid" + str(i), binding=False)
                for i, f in enumerate(grids)
            )
            forward = emit(
                graph, binding=False, grid_slots=frontend.kernel_slots, slot_tables=True
            )
            code += "\n" + forward
            graph_args = list(scripted.forward.schema.arguments)[1:]
            graph_values = list(graph.inputs())[1:]
            types = {
                a.name: cpp_type(v.type()) for a, v in zip(graph_args, graph_values)
            }
            jit_types = {a.name: v.type() for a, v in zip(graph_args, graph_values)}
            for dependency in frontend.constants.dependencies:
                dependency_module = frontend.constants.modules[dependency]
                dependency_path = inspect.getsourcefile(dependency_module)
                if dependency_path:
                    metadata_sources[dependency] = hashlib.sha256(
                        Path(dependency_path).read_bytes()
                    ).hexdigest()
            forward_signature, suffix = forward.split("\n", 1)[0].rsplit(" {", 1)
            if suffix:
                raise ValueError("invalid generated forward signature")
            declarations.append(
                (
                    f"namespace {namespace} {{ {forward_signature}; }}",
                    f"namespace {namespace} {{\n{code}\n}}",
                )
            )
            successful.append(
                {"name": name, "signature": signature, "namespace": namespace}
            )
            native_groups.setdefault(name, []).append(
                (
                    namespace,
                    public,
                    graph_args,
                    types,
                    jit_types,
                    list(graph.outputs())[0].type(),
                )
            )
            if sample is None:
                sample = emit(graph, grid_slots=frontend.kernel_slots)
            print("COMPILED", name, signature, flush=True)
        except Exception as error:
            for kind, length in checkpoints.items():
                del recorder.records[kind][length:]
            failed.append({"name": name, "signature": signature, "error": str(error)})
            print("FALLBACK", name, str(error).splitlines()[-1][:180], flush=True)
    primary_successful = [
        row for row in successful if row["name"] not in selected_names
    ]
    primary_failed = [row for row in failed if row["name"] not in selected_names]
    selection_results = {
        "compiled": [row for row in successful if row["name"] in selected_names],
        "fallback": [row for row in failed if row["name"] in selected_names],
    }
    coverage = write_coverage(
        directory,
        entries,
        primary_successful,
        primary_failed,
        cohort=cohort,
        complete=True,
    )
    if not successful:
        raise RuntimeError("no native roots compiled")
    native_code = []
    callback_bindings = []
    for number, (name, group) in enumerate(native_groups.items()):
        if name in selected_names:
            continue
        group = [entry for entry in group if entry[-1].kind() == "TensorType"]
        if not group:
            continue
        callback = "NativeEntry" + str(number)
        public = group[0][1]
        names = [p["name"] for p in public]
        positional = sum(not p["keyword"] for p in public)
        lines = [
            "bool "
            + callback
            + "(c10::ArrayRef<c10::IValue> args,c10::ArrayRef<SourceKwarg> kwargs,at::Tensor& output) {",
            f"if(args.size()>{positional})return false;",
        ]
        for i, p in enumerate(public):
            value = p["default"]
            initial = (
                "c10::IValue()"
                if value is None
                else "c10::IValue("
                + (
                    "true"
                    if value is True
                    else "false"
                    if value is False
                    else "int64_t(" + str(value) + ")"
                    if type(value) is int
                    else json.dumps(value)
                )
                + ")"
            )
            lines.append(
                f"c10::IValue a{i}={initial};bool present{i}={str(p['has_default']).lower()};"
            )
            if not p["keyword"]:
                lines.append(
                    f"if(args.size()>{i}){{a{i}=SourceValue(args[{i}]);present{i}=true;}}"
                )
        lines.append("for(const auto& kw:kwargs) {")
        for i, p in enumerate(public):
            condition = (
                ("if" if i == 0 else "else if")
                + "(std::string_view(kw.name)=="
                + json.dumps(p["name"])
                + ") {"
            )
            lines.append(condition)
            if not p["keyword"]:
                lines.append(f"if(args.size()>{i})return false;")
            if "torch.dtype" in p["type"]:
                lines.append(
                    "if(!kw.is_none && !kw.value.isNone() && !kw.is_dtype)return false;"
                )
            lines.append(
                f"a{i}=kw.is_none?c10::IValue():SourceValue(kw.value);present{i}=true;}}"
            )
        lines.append("else return false; }")
        lines.append(
            "if(!("
            + " && ".join("present" + str(i) for i in range(len(public)))
            + "))return false;"
        )
        for namespace, _, graph_args, types, jit_types, _ in group:
            checks = [
                argument_check(jit_types[p["name"]], "a" + str(i))
                for i, p in enumerate(public)
            ]
            for parameter, rank in tensor_ranks.get(name, {}).items():
                tensor = f"a{names.index(parameter)}.toTensor()"
                checks.append(f"{tensor}.defined() && {tensor}.dim()=={rank}")
            values = {
                p["name"]: "a"
                + str(i)
                + ".to<"
                + types[p["name"]].replace("std::vector<", "c10::List<")
                + ">()"
                for i, p in enumerate(public)
            }
            lines.append(
                "if("
                + " && ".join(checks)
                + ") { output="
                + namespace
                + "::Forward("
                + ", ".join(values[a.name] for a in graph_args)
                + ");return true;}"
            )
        lines.append("return false; }")
        native_code.append("\n".join(lines))
        callback_bindings.append(
            "callbacks["
            + json.dumps(name)
            + "]=py::int_(reinterpret_cast<uintptr_t>(&"
            + callback
            + "));"
        )
    typed_code, typed_entries, typed_rejected = emit_entries(
        catalog, native_groups, selections, tensor_ranks=tensor_ranks
    )
    native_code.extend(typed_code)
    init = sample[sample.index("PYBIND11_MODULE(") :].replace(
        "source_host_ir,", "_source_hosts,"
    )
    init = init.replace(
        'module.def("forward", &Forward, py::call_guard<py::gil_scoped_release>());', ""
    )
    if selections:
        init = init[:-2] + '\nmodule.def("source_variant_hits", [] { py::dict result;\n'
        init += "\n".join(
            f"result[{json.dumps(row['id'])}]=SourceVariantHits_{row['id']}.load();"
            for row in selections
        )
        init += "\nreturn result; });\n}\n"
    init = init.replace(
        '  module.def("bind_api",',
        '  module.def("bind_slots", [](std::vector<int64_t> k,std::vector<int64_t> p,std::vector<int64_t> f) { kernel_slots=std::move(k);pointwise_slots=std::move(p);foreign_slots=std::move(f); });\n  module.def("bind_api",',
    )
    init = (
        init[:-2]
        + "\npy::dict metadata_hooks;\n"
        + "\n".join(
            "metadata_hooks["
            + json.dumps(h["name"])
            + "]=py::int_(reinterpret_cast<uintptr_t>(&"
            + h["name"]
            + "));"
            for h in hook_records
        )
        + '\nmodule.attr("metadata_hooks")=metadata_hooks;\n}\n'
    )
    init = (
        init[:-2]
        + "\npy::dict callbacks;\n"
        + "\n".join(callback_bindings)
        + '\nmodule.attr("callbacks")=callbacks;\n}\n'
    )
    init = (
        init[:-2]
        + "\npy::dict typed_callbacks;\n"
        + "\n".join(
            "typed_callbacks["
            + json.dumps(entry["op"])
            + "]=py::int_(reinterpret_cast<uintptr_t>(&"
            + entry["symbol"]
            + "));"
            for entry in typed_entries
        )
        + '\nmodule.attr("typed_callbacks")=typed_callbacks;\n}\n'
    )
    path = build_temp / "source_hosts.cpp"
    prologue = "\n".join([HEADER, NATIVE_HEADER, TYPED_HEADER, *hook_declarations, ""])
    epilogue = "\n".join([*native_code, init])
    path.write_text(
        prologue + "\n".join(code for _, code in declarations) + "\n" + epilogue
    )
    if emit_only:
        return {
            "compiled": primary_successful,
            "fallback": primary_failed,
            "source_variant_compilation": selection_results,
            "source": str(path),
            "coverage": coverage["summary"],
            "typed_entries": typed_entries,
            "typed_rejected": typed_rejected,
        }
    torch_dir = Path(torch.__file__).parent
    native_dir = source_root / "csrc/native_host"
    shard_count = min(jobs, len(declarations))
    shards = (
        _build_config.ACCELERATOR == "hygon"
        and shard_count > 1
        and shutil.which("ninja") is not None
    )
    sources = (
        _write_host_shards(build_temp, prologue, declarations, epilogue, shard_count)
        if shards
        else [path]
    )
    includes = [
        str(torch_dir / "include"),
        str(torch_dir / "include/torch/csrc/api/include"),
        str(source_root / "csrc/aten/backends/flagos"),
        str(native_dir),
    ]
    fast_alloc = _build_config.ACCELERATOR in {"hygon", "thead"}
    cxx_flags = [
        "-O3",
        "-std=c++17",
        "-fvisibility=hidden",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
    ]
    if shards:
        # Use the same Ninja driver as the vendor precision extension. The
        # setuptools compiler passes CC wrapper tokens as input files here.
        from torch.utils.cpp_extension import load

        objects = build_temp / "objects"
        objects.mkdir(exist_ok=True)
        previous_jobs = os.environ.get("MAX_JOBS")
        os.environ["MAX_JOBS"] = str(_shard_build_jobs(shard_count))
        try:
            module = load(
                "_source_hosts",
                [str(source) for source in sources],
                extra_include_paths=includes,
                extra_cflags=[
                    *shlex.split(sysconfig.get_config_var("CFLAGS") or ""),
                    *cxx_flags,
                    "-DFLAGOS_NATIVE_HOST_FAST_ALLOC=1",
                ],
                build_directory=str(objects),
                with_cuda=False,
                verbose=True,
            )
        finally:
            if previous_jobs is None:
                os.environ.pop("MAX_JOBS", None)
            else:
                os.environ["MAX_JOBS"] = previous_jobs
        expected = (
            directory / ("_source_hosts" + sysconfig.get_config_var("EXT_SUFFIX"))
        ).resolve()
        shutil.copy2(module.__file__, expected)
    else:
        extension = Extension(
            "_source_hosts",
            [str(path)],
            include_dirs=includes,
            depends=[
                str(native_dir / name) for name in ("host_runtime.h", "host_abi.h")
            ],
            library_dirs=[str(torch_dir / "lib")],
            libraries=["torch_python", "torch_cpu", "c10"],
            define_macros=[("FLAGOS_NATIVE_HOST_FAST_ALLOC", "1")]
            if fast_alloc
            else [],
            language="c++",
            extra_compile_args=cxx_flags,
        )
        distribution = Distribution(
            {"name": "source-host-bundle-probe", "ext_modules": [extension]}
        )
        command = distribution.get_command_obj("build_ext")
        command.build_lib = str(directory)
        command.build_temp = str(build_temp / "objects")
        command.ensure_finalized()
        command.run()
        expected = Path(command.get_ext_fullpath(extension.name)).resolve()
    for old in directory.glob("*.so"):
        if old.resolve() != expected:
            old.unlink()
    coverage = write_coverage(
        directory,
        entries,
        primary_successful,
        primary_failed,
        cohort=cohort,
        complete=True,
        artifact_built=True,
    )
    manifest = {
        "source_abi": 2,
        "typed_entry_abi": 1,
        "typed_entries": typed_entries,
        "typed_rejected": typed_rejected,
        "source_variants": selections,
        "source_variant_compilation": selection_results,
        "global_abi": 1,
        "foreign_abi": 1,
        "metadata_sources": metadata_sources,
        "pointwise_launch_abi": 1,
        "pointwise_at_abi": 1,
        "hook_abi": 2,
        "native_hooks": hook_records,
        "records": recorder.records,
        "compiled": primary_successful,
        "fallback": primary_failed,
        "coverage": coverage["summary"],
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "abi": 2,
    }
    artifacts = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in directory.glob("*.so")
    }
    manifest["artifacts"] = artifacts
    (directory / "__init__.py").write_text("")
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
