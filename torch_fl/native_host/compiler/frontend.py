# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Transform installed host source without executing tensor examples."""

import ast
import builtins
import copy
import inspect
import itertools
import textwrap
import typing
import collections.abc
from collections import Counter
import hashlib
from pathlib import Path
import sys
import types

from .constants import Evaluator, NotConstant
from .bindings import preserve_scalar_bindings


def lower_recursive_scan(function, definition):
    if (
        function.__module__ != "flag_gems.ops.cumsum"
        or function.__name__ != "scan_then_fan"
        or hashlib.sha256(
            Path(inspect.getsourcefile(function)).read_bytes()
        ).hexdigest()
        != "ef7f010fdc53b3eacef469326bffd030c961887e5fa0ec1c71f861a62793a502"
    ):
        return
    # TorchScript cannot lower recursive host calls. Keep the published
    # launch statements and unwind the original scan stages in reverse order.
    recursive_tail = definition.body[-1]
    follow = ast.parse(
        """
if part_num < 2:
    break
stages.append((out, partial_sum, B, part_num, BLOCK_SIZE))
inp = partial_sum
out = partial_sum
B = part_num
"""
    )
    loops = ast.parse(
        """
stages: List[Tuple[torch.Tensor, torch.Tensor, int, int, int]] = []
while True:
    pass
while len(stages) > 0:
    out, partial_sum, B, part_num, BLOCK_SIZE = stages.pop()
    grid = (A, part_num, C)
"""
    )
    loops.body[1].body = definition.body[:-1] + follow.body
    loops.body[2].body += recursive_tail.body[1:]
    definition.body = loops.body


def lower_tsingmicro_slice_grids(function, definition):
    if (
        function.__module__ != "_tsingmicro.ops.slice_backward"
        or function.__name__ != "slice_backward"
    ):
        return
    payload = Path(inspect.getsourcefile(function)).read_bytes()
    if hashlib.sha256(payload).hexdigest() != (
        "19d11798f69926ce594b8320d6f0ef315385bc50cbb6646c930db1a46d7361d7"
    ):
        return

    # The published grid helpers return tuples of integer metadata directly
    # into the launch subscript. Preserve their expressions in the launch IR.
    names = {"_launch_grid", "_launch_outer_grid", "_launch_strided_grid"}
    helpers = {
        node.name: node
        for node in ast.parse(payload).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    }
    for node in ast.walk(definition):
        if not isinstance(node, ast.Subscript):
            continue
        grid = node.slice
        if (
            not isinstance(grid, ast.Call)
            or not isinstance(grid.func, ast.Name)
            or grid.func.id not in helpers
        ):
            continue
        helper = helpers[grid.func.id]
        arguments = dict(
            zip((arg.arg for arg in helper.args.args), grid.args, strict=True)
        )
        (result,) = helper.body

        class Bind(ast.NodeTransformer):
            def visit_Name(self, value):
                return arguments.get(value.id, value)

        node.slice = Bind().visit(copy.deepcopy(result.value))


def lower_sum_metadata(function, definition):
    if (
        function.__module__ != "flag_gems.ops.sum"
        or function.__name__ != "sum_dim_comm"
        or hashlib.sha256(
            Path(inspect.getsourcefile(function)).read_bytes()
        ).hexdigest()
        != "5259b9f60445ef4a99e85387bc1e4c7a2264681170c695c6fc9b94378fa6348b"
    ):
        return
    # The two whole-tensor branches return early in the published host. For
    # the ATen out overload they must also resize and populate its output.
    for node in definition.body:
        if isinstance(node, ast.If) and ast.unparse(node.test) in (
            "dim is None",
            "dim == [] or dim == ()",
        ):
            node.body = ast.parse(
                """
result: torch.Tensor = torch.sum(inp, dtype=dtype)
if keepdim:
    result = result.reshape([1] * inp.ndim)
if out is not None:
    out.resize_(result.shape)
    out.copy_(result)
    return out
return result
"""
            ).body
    # The published host only tests membership in dim_set. A list gives the
    # same answer and fits TorchScript's integer metadata types.
    for node in ast.walk(definition):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "dim_set"
        ):
            node.value = node.value.args[0]
        # Keep the normalized dimension list and the single-axis specialization
        # in distinct TorchScript variables.
        if isinstance(node, ast.If) and ast.unparse(node.test) == "len(dim) == 1":
            assign = node.body[0]
            assign.targets[0].id = "_sum_axis"
            for statement in node.body[1:]:
                for value in ast.walk(statement):
                    if isinstance(value, ast.Name) and value.id == "dim":
                        value.id = "_sum_axis"
        if isinstance(node, ast.If) and ast.unparse(node.test) == "_out_provided":
            node.test = ast.parse("out is not None", mode="eval").body


def lower_mean_dimension_input(function, definition):
    if (
        function.__module__ != "flag_gems.ops.mean"
        or function.__name__ != "mean_dim_comm"
        or hashlib.sha256(
            Path(inspect.getsourcefile(function)).read_bytes()
        ).hexdigest()
        != "c968ad14d3ba76ed87c29e5e9346a0e392cdaeaeb01c0774cfd7c5c489394d1c"
    ):
        return
    # ATen already passes its optional integer list through the typed entry.
    for index, node in reversed(list(enumerate(definition.body))):
        if not isinstance(node, ast.If):
            continue
        test = ast.unparse(node.test)
        if test == "isinstance(dim, int)":
            definition.body.pop(index)
        elif test == "dim == [] or dim == ()":
            node.test = ast.parse("dim is None or len(dim) == 0", mode="eval").body
            node.body = ast.parse(
                """
result: torch.Tensor = torch.mean(inp, dtype=dtype)
if keepdim:
    result = result.reshape([1] * inp.ndim)
if out is not None:
    out.resize_(result.shape)
    out.copy_(result)
    return out
return result
"""
            ).body


_ASCEND_MEAN_SHA256 = "dd9cb7ee58dfdc72365527ddd487e39afc1434b96b59f7125e380b30639cad5d"


def lower_ascend_mean_metadata(function, definition):
    if function.__name__ not in {"mean", "mean_dim"} or function.__module__ not in {
        "_ascend.ops.mean",
        "flag_gems.runtime.backend._ascend.ops.mean",
    }:
        return
    payload = Path(inspect.getsourcefile(function)).read_bytes()
    if hashlib.sha256(payload).hexdigest() != _ASCEND_MEAN_SHA256:
        return

    # Both the dimensional host and its whole-tensor helper test this tuple.
    # TorchScript needs the dtype names in the emitted module.
    integer_types = next(
        node.value
        for node in ast.parse(payload).body
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "_INTEGER_MEAN_DTYPES"
    )
    for node in ast.walk(definition):
        if (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and isinstance(node.ops[0], ast.In)
            and ast.unparse(node.comparators[0]) == "_INTEGER_MEAN_DTYPES"
        ):
            node.comparators[0] = ast.List(integer_types.elts, ast.Load())
    if function.__name__ != "mean_dim":
        return

    # ATen supplies an optional integer list. Keep the published dtype handling,
    # empty reductions and kernel launch. Only lower the shape calculations.
    checks = {
        ast.unparse(node.test): i
        for i, node in enumerate(definition.body)
        if isinstance(node, ast.If)
    }
    start = checks["dim is None or dim == [] or dim == ()"]
    end = checks["N == 0"]
    definition.body[start].test = ast.parse(
        "dim is None or len(dim) == 0", mode="eval"
    ).body
    definition.body[start + 1 : end] = ast.parse("""
ndim = max(x.ndim, 1)
for axis in dim:
    if not -ndim <= axis < ndim:
        raise IndexError(f"mean: dimension out of range for tensor of rank {x.ndim}")
dims = [axis % ndim for axis in dim]
seen: List[int] = []
for axis in dims:
    if axis in seen:
        raise RuntimeError("mean: a dimension appears multiple times")
    seen.append(axis)
if x.ndim == 0:
    return mean(x, dtype=dtype)
N = 1
M = 1
shape: List[int] = []
for i in range(x.ndim):
    if i in dims:
        N *= x.shape[i]
        if keepdim:
            shape.append(1)
    else:
        M *= x.shape[i]
        shape.append(x.shape[i])
""").body


def tiled_mean_source(function):
    if not getattr(function, "_torch_fl_tiled_row_mean", False):
        return function, None
    original = function.__wrapped__
    if (
        original.__module__ != "flag_gems.ops.mean"
        or hashlib.sha256(
            Path(inspect.getsourcefile(original)).read_bytes()
        ).hexdigest()
        != "c968ad14d3ba76ed87c29e5e9346a0e392cdaeaeb01c0774cfd7c5c489394d1c"
    ):
        return function, None
    from torch_fl.compat.flaggems.ops import _MEAN_TILED_MAX_N

    # Use the original module's kernel bindings so the existing DCU row-mean
    # optimization can go through the typed launcher.
    definition = ast.parse(inspect.getsource(original)).body[0]
    definition.body[:0] = ast.parse(f"""
if inp.numel() == 0:
    output_dtype = inp.dtype if dtype is None else dtype
    empty = torch.empty([0], dtype=output_dtype, device=inp.device)
    if not (empty.is_floating_point() or empty.is_complex()):
        raise RuntimeError("mean(): input or output dtype must be floating point or complex")
    axes: List[int] = []
    if dim is None or len(dim) == 0:
        axes = list(range(inp.ndim))
    else:
        for axis in dim:
            if not -inp.ndim <= axis < inp.ndim:
                raise IndexError("mean(): dimension out of range")
            normalized = axis % inp.ndim
            if normalized in axes:
                raise RuntimeError("mean(): dimension appears multiple times")
            axes.append(normalized)
    shape: List[int] = []
    for i in range(inp.ndim):
        if i not in axes:
            shape.append(inp.size(i))
        elif keepdim:
            shape.append(1)
    return torch.full(shape, float("nan"), dtype=output_dtype, device=inp.device)
if dtype is None and dim is not None and len(dim) == 1 and inp.ndim > 0:
    last = inp.ndim - 1
    n = inp.size(last)
    if (dim[0] == -1 or dim[0] == last) and n <= {_MEAN_TILED_MAX_N} and inp.is_contiguous() and inp.is_floating_point():
        m = inp.numel() // n
        output = torch.empty([m, 1], dtype=inp.dtype, device=inp.device)
        grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]),)
        with torch_device_fn.device(inp.device):
            mean_dim_kernel[grid](inp, output, m, n)
        row_shape = inp.shape[:-1] + [1]
        result = output.view(row_shape)
        return result if keepdim else result.squeeze(-1)
""").body
    return original, definition


def ascend_concat_source(function, selection):
    """Move the reviewed Ascend cat admission check to its typed entry."""
    if not selection or selection["id"] != "published_concat":
        return None
    module = "flag_gems.runtime.backend._ascend.ops.cat"
    if (
        selection["op"] != "aten::cat"
        or selection["module"] != module
        or function.__module__ not in {module, "_ascend.ops.cat"}
        or selection["function"] != "cat"
        or function.__name__ != "cat"
        or not selection.get("same_tensor_metadata")
        or selection.get("min_tensors", 1) < 2
        or not selection.get("unit_stride_axis")
        or hashlib.sha256(
            Path(inspect.getsourcefile(function)).read_bytes()
        ).hexdigest()
        != selection["sha256"]
    ):
        raise ValueError("unexpected published Ascend cat source or admission policy")

    # A new wheel digest alone must not authorize stripping a different guard.
    # The unselected host keeps its original graph and autograd fallback.
    definition = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    guard = ast.parse("""
grad_enabled = torch.is_grad_enabled()
if any(
    (grad_enabled and t.requires_grad)
    or _is_graph_tensor(t)
    or t.ndim == 0
    or not t.is_contiguous()
    or t.numel() > 2**31 - 1
    or t.dtype != A[0].dtype
    for t in A
):
    from flag_gems.ops.cat import cat as common_cat
    return common_cat(A, dim)
""")
    prefix = ast.Module(body=definition.body[:2], type_ignores=[])
    if ast.dump(prefix) != ast.dump(guard):
        raise ValueError("unexpected published Ascend cat guard")
    del definition.body[:2]
    return definition


def ascend_embedding_source(function):
    if (
        function.__name__ != "embedding"
        or function.__module__
        not in {
            "_ascend.ops.embedding",
            "flag_gems.runtime.backend._ascend.ops.embedding",
        }
        or hashlib.sha256(
            Path(inspect.getsourcefile(function)).read_bytes()
        ).hexdigest()
        != "3fffc43ee952df143cb303bd0f8cc8bf818fabcc29d2a18ec4fb2316c39d44c6"
    ):
        return None
    # The ATen embedding entry already sits below PyTorch's autograd wrapper.
    # Lower the published forward without writing its Python autograd context.
    forward = function.__globals__["Embedding"].forward
    definition = ast.parse(textwrap.dedent(inspect.getsource(forward))).body[0]
    definition.body = [
        statement
        for statement in definition.body
        if not isinstance(statement, ast.Assign)
        or not all(
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "ctx"
            for target in statement.targets
        )
    ]
    return definition


def optional_annotation(kind):
    while kind.startswith("Optional["):
        kind = kind[9:-1]
    # TorchScript rejects an optional whose only member is None.
    return "None" if kind in {"None", "NoneType"} else f"Optional[{kind}]"


def type_text(value):
    if value is type(None):
        return "None"
    origin = typing.get_origin(value)
    arguments = typing.get_args(value)
    if origin in (list, tuple, collections.abc.Sequence):
        if origin is tuple and arguments and arguments[-1] is not Ellipsis:
            return "Tuple[" + ", ".join(type_text(a) for a in arguments) + "]"
        return "List[" + type_text(arguments[0]) + "]"
    if origin is typing.Union:
        parts = [type_text(a) for a in arguments if a is not type(None)]
        if type(None) in arguments:
            return optional_annotation(parts[0])
        if len(set(parts)) == 1:
            return parts[0]
        return "Union[" + ", ".join(parts) + "]"
    if value.__module__ == "builtins":
        return value.__name__
    if value.__module__ == "torch":
        return "torch." + value.__name__
    raise NotImplementedError(str(value))


def returns_on_all_paths(statements):
    if not statements:
        return False
    last = statements[-1]
    return (
        isinstance(last, (ast.Return, ast.Raise))
        or isinstance(last, ast.If)
        and returns_on_all_paths(last.body)
        and returns_on_all_paths(last.orelse)
    )


def annotated_list(type_name, values):
    return ast.Call(
        ast.parse("torch.jit.annotate").body[0].value,
        [
            ast.parse("List[" + type_name + "]").body[0].value,
            ast.List(values, ast.Load()),
        ],
        [],
    )


def annotated_dict(values):
    return ast.Call(
        ast.parse("torch.jit.annotate").body[0].value,
        [
            ast.parse("Dict[str, Any]").body[0].value,
            ast.Dict([ast.Constant(k) for k, v in values], [v for k, v in values]),
        ],
        [],
    )


class Frontend:
    def __init__(self, hosts, launcher):
        self.hosts = hosts
        self.launcher = launcher
        self.functions = {}
        self.names = {}
        self.busy = set()
        self.grids = []
        self.kernel_slots = []
        self.containers = {}
        self.tagged = {}
        self.counter = 0
        self.descriptor_constructors = {}
        self.fallback_functions = set()
        self.fallback_reasons = {}
        self.optional_comparisons = {}
        metadata_modules = {
            name: module
            for name, module in tuple(sys.modules.items())
            if isinstance(module, types.ModuleType)
            and name.split(".", 1)[0] in ("torch", "triton", "flag_gems")
        }
        metadata_modules.update(hosts.originals)
        self.constants = Evaluator(metadata_modules)
        self.module_literals = {}
        self.module_initializers = {}
        self.guarded_function = None
        self.guarded_input_dtypes = frozenset()

    def literal_global(self, function, name):
        module_name = function.__module__
        if module_name not in self.module_literals:
            module = self.hosts.originals.get(module_name)
            if module is None:
                raise NotImplementedError("untracked global provider")
            tree = ast.parse(inspect.getsource(module))
            values = {}
            initialized = set()
            for statement in tree.body:
                if isinstance(statement, ast.ImportFrom) and not statement.level:
                    # A device property such as Ascend's CORE_NUM is imported
                    # at module initialization. Read the bound name at runtime
                    # instead of baking the build machine's value into the host.
                    initialized.update(
                        alias.asname or alias.name
                        for alias in statement.names
                        if alias.name != "*"
                    )
                    continue
                if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                    target, expression = statement.targets[0], statement.value
                elif isinstance(statement, ast.AnnAssign):
                    target, expression = statement.target, statement.value
                else:
                    continue
                if isinstance(target, ast.Name):
                    initialized.add(target.id)
                    try:
                        value = ast.literal_eval(expression)
                    except (ValueError, TypeError):
                        continue
                    if value is None or type(value) in (bool, int, float, str):
                        values[target.id] = value

            def module_scope(node):
                yield node
                if not isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    for child in ast.iter_child_nodes(node):
                        yield from module_scope(child)

            writes = Counter(
                node.id
                for node in module_scope(tree)
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
            )
            # Import bindings are ast.alias nodes, not Name(Store) nodes.
            writes.update(
                node.asname or node.name.split(".")[0]
                for node in module_scope(tree)
                if isinstance(node, ast.alias)
            )
            mutable = {
                name
                for node in ast.walk(tree)
                if isinstance(node, ast.Global)
                for name in node.names
            }
            self.module_literals[module_name] = {
                key: value
                for key, value in values.items()
                if writes[key] == 1 and key not in mutable
            }
            self.module_initializers[module_name] = {
                key for key in initialized if writes[key] == 1 and key not in mutable
            }
        values = self.module_literals[module_name]
        current = function.__globals__[name]
        if name in values and current == values[name]:
            return ast.Constant(values[name])
        if name in self.module_initializers[module_name] and type(current) in (
            bool,
            int,
            float,
            str,
        ):
            kind = type(current).__name__
            slot = self.launcher.register_global(module_name, name, kind)
            expression = ast.Call(
                ast.parse("torch.ops.flagos_script_host.global_" + kind).body[0].value,
                [ast.Constant(slot)],
                [],
            )
            expression._type = kind
            return expression
        raise NotImplementedError(
            "runtime global requires compiled object semantics: " + name
        )

    def transform(
        self,
        function,
        argument_types=None,
        signature=None,
        return_hint=None,
        argument_containers=None,
        definition=None,
    ):
        key = (
            function,
            self.guarded_input_dtypes if function is self.guarded_function else (),
            tuple(sorted((argument_types or {}).items())),
            return_hint,
            repr(argument_containers),
            ast.dump(definition, include_attributes=False) if definition else None,
        )
        if key in self.names and self.names[key] in self.functions:
            return self.names[key]
        name = "host_" + str(self.counter)
        self.counter += 1
        self.names[key] = name
        node = (
            copy.deepcopy(definition)
            if definition is not None
            else ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
        )
        if definition is None:
            lower_recursive_scan(function, node)
            lower_sum_metadata(function, node)
            lower_mean_dimension_input(function, node)
            lower_ascend_mean_metadata(function, node)
            lower_tsingmicro_slice_grids(function, node)
        node.name = name
        node.decorator_list = []
        if signature:
            header = ast.parse(signature).body[0]
            node.args = header.args
            node.returns = header.returns
        for a in node.args.args + node.args.kwonlyargs:
            if argument_types and argument_types.get(a.arg):
                a.annotation = ast.parse(argument_types[a.arg]).body[0].value
        if return_hint:
            node.returns = ast.parse(return_hint).body[0].value
        transformer = Transform(self, function, node)
        transformer.containers.update(argument_containers or {})
        if node.returns is None:
            inferred = {
                transformer.annotation(n.value)
                for n in ast.walk(node)
                if isinstance(n, ast.Return)
            }
            if len(inferred) == 1 and "torch.Tensor" in inferred:
                node.returns = ast.parse("torch.Tensor").body[0].value
                transformer.return_type = "torch.Tensor"
        original = copy.deepcopy(node)
        try:
            node = preserve_scalar_bindings(node, function.__globals__)
            if node is not transformer.root:
                transformer = Transform(self, function, node)
                transformer.containers.update(argument_containers or {})
            node = transformer.visit(node)
        except NotImplementedError as error:
            if definition is not None:
                raise
            self.fallback_functions.add(function)
            self.fallback_reasons[function] = str(error)
            returns = [n.value for n in ast.walk(original) if isinstance(n, ast.Return)]
            result = return_hint or (
                ast.unparse(original.returns) if original.returns else None
            )
            if (
                not result
                and original.body
                and isinstance(original.body[-1], ast.Return)
            ):
                result = transformer.annotation(original.body[-1].value)
            if not result:
                if (
                    original.args.args
                    or original.args.kwonlyargs
                    or not returns
                    or not all(
                        isinstance(v, (ast.Compare, ast.BoolOp))
                        or isinstance(v, ast.Constant)
                        and type(v.value) is bool
                        for v in returns
                    )
                ):
                    raise
                result = "bool"
            # TorchScript stores dtypes as integers. The untyped object bridge
            # cannot reconstruct an optional dtype from an ordinary integer.
            if any(
                v in ("torch.dtype", "Optional[torch.dtype]")
                for v in (argument_types or {}).values()
            ):
                raise
            slot = self.launcher.register_foreign(self.hosts.resolve(function), ())
            node = original
            call = ast.Call(
                ast.parse("torch.ops.flagos_source_native.foreign_value").body[0].value,
                [
                    ast.Constant(slot),
                    annotated_list(
                        "Any", [ast.Name(a.arg, ast.Load()) for a in node.args.args]
                    ),
                    annotated_dict(
                        [
                            (a.arg, ast.Name(a.arg, ast.Load()))
                            for a in node.args.kwonlyargs
                        ]
                    ),
                ],
                [],
            )
            node.body = [
                ast.Assign([ast.Name("_foreign", ast.Store())], call),
                ast.Assert(
                    ast.Call(
                        ast.parse("torch.jit.isinstance").body[0].value,
                        [
                            ast.Name("_foreign", ast.Load()),
                            ast.parse(result).body[0].value,
                        ],
                        [],
                    )
                ),
                ast.Return(ast.Name("_foreign", ast.Load())),
            ]
            node.returns = ast.parse(result).body[0].value
        returns = [n for n in ast.walk(node) if isinstance(n, ast.Return)]
        tagged = {}
        if returns and all(
            isinstance(r.value, ast.Tuple)
            and len(r.value.elts) == 2
            and isinstance(r.value.elts[0], ast.Constant)
            and type(r.value.elts[0].value) is str
            for r in returns
        ):
            tagged = {
                r.value.elts[0].value: transformer.annotation(r.value.elts[1])
                for r in returns
            }
            if all(tagged.values()) and len(set(tagged.values())) > 1:
                for r in returns:
                    r.value.elts[1] = ast.Call(
                        ast.parse("torch.jit.annotate").body[0].value,
                        [ast.Name("Any", ast.Load()), r.value.elts[1]],
                        [],
                    )
                node.returns = ast.parse("Tuple[str, Any]").body[0].value
                self.tagged[name] = tuple(sorted(tagged.items()))
        if (
            len(returns) == 1
            and isinstance(returns[0].value, ast.Tuple)
            and len(returns[0].value.elts) >= 2
        ):
            values = returns[0].value.elts
            if isinstance(values[0], ast.Name) and isinstance(values[1], ast.Name):
                inherited = transformer.tagged_values.get(values[1].id)
                if inherited and inherited[0] == values[0].id:
                    self.tagged[name] = inherited[1]
        if node.returns is None:
            annotations = {
                transformer.annotation(n.value)
                for n in ast.walk(node)
                if isinstance(n, ast.Return)
            }
            if None not in annotations and annotations:
                nullable = "None" in annotations
                concrete = {a for a in annotations if a != "None"}
                for item in list(concrete):
                    if item.startswith("Optional["):
                        concrete.remove(item)
                        concrete.add(item[9:-1])
                        nullable = True
                result = (
                    next(iter(concrete))
                    if len(concrete) == 1
                    else "None"
                    if not concrete
                    else None
                )
                if result and nullable and result != "None":
                    result = optional_annotation(result)
                if result is None:
                    result = "Any"
                if result != "None" and not returns_on_all_paths(node.body):
                    result = optional_annotation(result)
                    node.body.append(ast.Return(ast.Constant(None)))
                node.returns = ast.parse(result).body[0].value
        if node.args.kwonlyargs:
            required = [
                (a, d)
                for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults)
                if d is None
            ]
            optional = [
                (a, d)
                for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults)
                if d is not None
            ]
            optional_count = len(node.args.defaults)
            fixed = (
                node.args.args[:-optional_count] if optional_count else node.args.args
            )
            trailing = node.args.args[-optional_count:] if optional_count else []
            node.args.args = (
                fixed + [a for a, d in required] + trailing + [a for a, d in optional]
            )
            node.args.defaults.extend(d for a, d in optional)
            node.args.kwonlyargs = []
            node.args.kw_defaults = []
        self.functions[name] = ast.fix_missing_locations(node)
        containers = [
            transformer.container(n.value)
            for n in ast.walk(node)
            if isinstance(n, ast.Return)
        ]
        if containers and all(c == containers[0] for c in containers):
            self.containers[name] = containers[0]
        return name

    def descriptor_constructor(self, owner):
        if owner in self.descriptor_constructors:
            return self.descriptor_constructors[owner]
        name = "descriptor_ctor_" + str(self.counter)
        self.counter += 1
        self.descriptor_constructors[owner] = name
        signature = (
            "def "
            + name
            + '(base: torch.Tensor, shape: List[int], strides: List[int], block_shape: List[int], padding: str="zero") -> Any: pass'
        )
        node = ast.parse(signature).body[0]
        original = ast.parse(
            textwrap.dedent(inspect.getsource(owner.__post_init__))
        ).body[0]
        fields = ("base", "shape", "strides", "block_shape", "padding")
        slot = self.launcher.register_foreign(self.hosts.resolve(owner), ())
        factory = ast.Call(
            ast.parse("torch.ops.flagos_source_native.foreign_value").body[0].value,
            [
                ast.Constant(slot),
                annotated_list("Any", [ast.Name(n, ast.Load()) for n in fields]),
                annotated_dict([]),
            ],
            [],
        )

        class Flatten(ast.NodeTransformer):
            def visit_Attribute(inner, value):
                if (
                    isinstance(value.value, ast.Name)
                    and value.value.id == "self"
                    and value.attr in fields
                ):
                    return ast.Name(value.attr, value.ctx)
                return inner.generic_visit(value)

            def visit_Assert(inner, value):
                return ast.If(
                    ast.UnaryOp(ast.Not(), inner.visit(value.test)),
                    [ast.Return(copy.deepcopy(factory))],
                    [],
                )

        node.body = [Flatten().visit(n) for n in original.body]
        node.body.append(
            ast.Return(
                ast.Call(
                    ast.parse("torch.ops.flagos_script_host.descriptor").body[0].value,
                    [ast.Name(n, ast.Load()) for n in fields],
                    [],
                )
            )
        )
        transformer = Transform(self, owner.__post_init__, node)
        try:
            node = transformer.visit(node)
        except NotImplementedError:
            node.body = [ast.Return(factory)]
        self.functions[name] = ast.fix_missing_locations(node)
        return name

    def source(self, function, signature, *, input_dtypes=(), published_source=None):
        if published_source is not None:
            input_dtypes = published_source["dtypes"]
        definition = ascend_concat_source(function, published_source)
        if definition is None:
            function, definition = tiled_mean_source(function)
        if definition is None:
            definition = ascend_embedding_source(function)
        # Only schema entries with the corresponding runtime dtype guard may
        # call this specialization. Ordinary source hosts keep every branch.
        self.guarded_function = function
        self.guarded_input_dtypes = frozenset(input_dtypes)
        name = self.transform(function, signature=signature, definition=definition)
        node = self.functions[name]
        text = "import torch\nimport math\nfrom typing import Any, List, Dict, Tuple, Optional\n\n"
        text += "def _reduce_mul(values: List[int], initial: int) -> int:\n    for value in values:\n        initial *= value\n    return initial\n\n"
        text += "def _bit_length(value: int) -> int:\n    value = abs(value)\n    result = 0\n    while value != 0:\n        value = value >> 1\n        result += 1\n    return result\n\n"
        text += "def _next_power_of_2(value: int) -> int:\n    result = 1\n    while result < value:\n        result = result * 2\n    return result\n\n"
        text += "\n\n".join(self.grids) + "\n\n"
        text += "\n\n".join(ast.unparse(n) for n in self.functions.values())
        arguments = [a.arg for a in node.args.args]
        parameters = ast.unparse(node.args)
        text += (
            "\n\nclass Host(torch.nn.Module):\n    def forward(_host_instance, "
            + parameters
            + ") -> "
            + ast.unparse(node.returns)
            + ":\n        return "
            + name
            + "("
            + ", ".join(arguments)
            + ")\n"
        )
        return text


class Transform(ast.NodeTransformer):
    def __init__(self, frontend, function, node):
        self.frontend = frontend
        self.function = function
        self.root = node
        self.local_functions = {}
        self.globals = function.__globals__
        self.inputs = {a.arg for a in node.args.args + node.args.kwonlyargs}
        self.tensor_inputs = {
            a.arg
            for a in node.args.args
            if a.annotation and ast.unparse(a.annotation) == "torch.Tensor"
        }
        self.locals = set(self.inputs)
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                self.locals.add(n.id)
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n is not node:
                self.locals.add(n.name)
        self.overloads = {}
        self.types = {
            a.arg: ast.unparse(a.annotation)
            for a in node.args.args + node.args.kwonlyargs
            if a.annotation
        }
        defaults = (
            dict(
                zip(
                    [a.arg for a in node.args.args[-len(node.args.defaults) :]],
                    node.args.defaults,
                )
            )
            if node.args.defaults
            else {}
        )
        defaults.update(
            (a.arg, d)
            for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults)
            if d is not None
        )
        for a in node.args.args + node.args.kwonlyargs:
            default = defaults.get(a.arg)
            if (
                a.annotation is None
                and isinstance(default, ast.Constant)
                and type(default.value) in (bool, int, float, str)
            ):
                a.annotation = ast.Name(type(default.value).__name__, ast.Load())
            if a.annotation:
                kind = ast.unparse(a.annotation)
                if kind.startswith("Optional[") or (
                    isinstance(default, ast.Constant) and default.value is None
                ):
                    kind = optional_annotation(kind)
                    a.annotation = ast.parse(kind, mode="eval").body
                self.types[a.arg] = kind

        self.grids = {}
        self.return_type = ast.unparse(node.returns) if node.returns else None
        self.containers = {}
        self.objects = {}
        self.grid_names = {
            n.func.slice.id
            for n in ast.walk(node)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Subscript)
            and isinstance(n.func.slice, ast.Name)
        }
        self.assignments = Counter(
            n.id
            for n in ast.walk(node)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        )
        self.literal_values = {}
        self.triton_dtypes = {}
        self.defined = set(self.inputs)
        self.tagged_values = {}
        for a in node.args.args + node.args.kwonlyargs:
            default = defaults.get(a.arg)
            if (
                a.annotation is not None
                or not isinstance(default, ast.Constant)
                or default.value is not None
            ):
                continue
            candidates = set()
            for n in ast.walk(node):
                if isinstance(n, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == a.arg for t in n.targets
                ):
                    candidates.add(self.annotation(n.value))
                if isinstance(n, ast.BinOp):
                    if isinstance(n.left, ast.Name) and n.left.id == a.arg:
                        candidates.add(self.annotation(n.right))
                    if isinstance(n.right, ast.Name) and n.right.id == a.arg:
                        candidates.add(self.annotation(n.left))
            candidates.discard(None)
            candidates.discard("None")
            if len(candidates) == 1:
                kind = optional_annotation(next(iter(candidates)))
                a.annotation = ast.parse(kind).body[0].value
                self.types[a.arg] = kind
        self.usage_hints = dict(self.types)
        for _ in range(4):

            def known(n):
                if isinstance(n, ast.Name):
                    return self.usage_hints.get(n.id)
                return self.annotation(n)

            for n in ast.walk(node):
                if isinstance(n, ast.Call) and ast.unparse(n.func) == "triton.cdiv":
                    for a in n.args:
                        if isinstance(a, ast.Name):
                            self.usage_hints.setdefault(a.id, "int")
                if isinstance(n, ast.BinOp):
                    for target, other in ((n.left, n.right), (n.right, n.left)):
                        if isinstance(target, ast.Name) and known(other) in (
                            "int",
                            "float",
                        ):
                            self.usage_hints.setdefault(target.id, known(other))
                if isinstance(n, ast.Assign) and len(n.targets) == 1:
                    target = n.targets[0]
                    if isinstance(target, ast.Name) and known(n.value):
                        self.usage_hints.setdefault(target.id, known(n.value))
                    if isinstance(target, ast.Tuple) and isinstance(n.value, ast.Name):
                        members = [known(v) for v in target.elts]
                        if all(members):
                            self.usage_hints[n.value.id] = (
                                "Tuple[" + ", ".join(members) + "]"
                            )
        nullable = {
            n.left.id
            for n in ast.walk(node)
            if isinstance(n, ast.Compare)
            and isinstance(n.left, ast.Name)
            and any(
                isinstance(c, ast.Constant) and c.value is None for c in n.comparators
            )
        }
        for name in nullable:
            if name in self.usage_hints:
                self.usage_hints[name] = optional_annotation(self.usage_hints[name])

    def assert_type(self, name, kind):
        return ast.Assert(
            ast.Call(
                ast.parse("torch.jit.isinstance").body[0].value,
                [ast.Name(name, ast.Load()), ast.parse(kind).body[0].value],
                [],
            )
        )

    def visit_statements(self, items):
        result = []

        def append(value):
            if isinstance(value, list):
                for child in value:
                    append(child)
            elif value is not None:
                result.append(value)

        index = 0
        while index < len(items):
            if isinstance(items[index], ast.Try) and self.return_type in {
                "bool",
                "int",
                "float",
                "str",
                "torch.Tensor",
            }:
                tail = ast.Module(body=items[index:], type_ignores=[])
                digest = hashlib.sha256(
                    (
                        self.function.__name__
                        + "\n"
                        + ast.dump(tail, include_attributes=False)
                    ).encode()
                ).hexdigest()[:16]
                helper_name = "_host_continuation_" + digest
                record = next(
                    (
                        r
                        for r in self.frontend.hosts.manifest["modules"]
                        .get(self.function.__module__, {})
                        .get("regions", [])
                        if r["name"] == helper_name and r.get("kind") == "continuation"
                    ),
                    None,
                )
                # Dtype/layout objects and unknown values cannot cross the
                # untyped bridge through their TorchScript integer encoding.
                allowed = {
                    "bool",
                    "int",
                    "float",
                    "str",
                    "torch.Tensor",
                    "torch.device",
                }
                if record and all(
                    self.types.get(n) in allowed for n in record["inputs"]
                ):
                    helper = getattr(
                        self.frontend.hosts.modules[self.function.__module__],
                        helper_name,
                    )
                    slot = self.frontend.launcher.register_foreign(helper, ())
                    temporary = "_continuation_" + digest
                    call = ast.Call(
                        ast.parse("torch.ops.flagos_source_native.foreign_value")
                        .body[0]
                        .value,
                        [
                            ast.Constant(slot),
                            annotated_list(
                                "Any",
                                [ast.Name(n, ast.Load()) for n in record["inputs"]],
                            ),
                            annotated_dict([]),
                        ],
                        [],
                    )
                    result.extend(
                        [
                            ast.Assign([ast.Name(temporary, ast.Store())], call),
                            self.assert_type(temporary, self.return_type),
                            ast.Return(ast.Name(temporary, ast.Load())),
                        ]
                    )
                    return result
            if (
                index + 1 < len(items)
                and isinstance(items[index], ast.FunctionDef)
                and isinstance(items[index + 1], ast.Expr)
            ):
                block = ast.Module(body=items[index : index + 2], type_ignores=[])
                digest = hashlib.sha256(
                    (
                        self.function.__name__
                        + "\n"
                        + ast.dump(block, include_attributes=False)
                    ).encode()
                ).hexdigest()[:16]
                helper_name = "_host_closure_" + digest
                record = next(
                    (
                        r
                        for r in self.frontend.hosts.manifest["modules"]
                        .get(self.function.__module__, {})
                        .get("regions", [])
                        if r["name"] == helper_name
                    ),
                    None,
                )
                if record:
                    helper = getattr(
                        self.frontend.hosts.modules[self.function.__module__],
                        helper_name,
                    )
                    slot = self.frontend.launcher.register_foreign(helper, ())
                    call = ast.Call(
                        ast.parse("torch.ops.flagos_source_native.foreign_value")
                        .body[0]
                        .value,
                        [
                            ast.Constant(slot),
                            annotated_list(
                                "Any",
                                [ast.Name(n, ast.Load()) for n in record["inputs"]],
                            ),
                            annotated_dict([]),
                        ],
                        [],
                    )
                    result.append(ast.Expr(call))
                    index += 2
                    continue
            append(self.visit(items[index]))
            index += 1
        return result

    def container(self, node):
        if hasattr(node, "_container"):
            return node._container
        if isinstance(node, ast.Name):
            return self.containers.get(node.id)
        if isinstance(node, ast.Tuple):
            return tuple(self.container(n) for n in node.elts)
        if isinstance(node, ast.ListComp):
            return ("list", self.container(node.elt))
        if isinstance(node, ast.Subscript):
            owner = self.container(node.value)
            if isinstance(owner, tuple) and len(owner) == 2 and owner[0] == "list":
                return owner[1]
        if isinstance(node, ast.Call):
            label = ast.unparse(node.func)
            if label in self.frontend.containers:
                return self.frontend.containers[label]
            if label in ("tuple", "torch.Size"):
                return "tuple"
            if (
                isinstance(node.func, ast.Attribute)
                and self.annotation(node.func.value) == "torch.Tensor"
                and node.func.attr in ("size", "stride")
                and not node.args
            ):
                return "tuple"
        if (
            isinstance(node, ast.Attribute)
            and self.annotation(node.value) == "torch.Tensor"
            and node.attr == "shape"
        ):
            return "tuple"
        if isinstance(node, ast.IfExp):
            first, second = self.container(node.body), self.container(node.orelse)
            if first == second:
                return first
            if first == "tuple" and isinstance(node.orelse, ast.List):
                return first
        return None

    def triton_dtype_name(self, node):
        if isinstance(node, ast.Name):
            return self.triton_dtypes.get(node.id)
        if not isinstance(node, ast.Attribute):
            return None
        language = sys.modules.get("triton.language")
        if language is None or not isinstance(node.value, ast.Name):
            return None
        if node.value.id in self.locals or self.resolve(node.value) is not language:
            return None
        if isinstance(getattr(language, node.attr, None), language.dtype):
            return node.attr
        return None

    def kernel_value(self, node, *, constexpr=False):
        if constexpr:
            name = self.triton_dtype_name(node)
            if name is not None:
                # The launch key carries the dtype as native metadata. A
                # specialization miss recovers the original Triton object.
                return ast.Constant("__flagos_triton_dtype__:" + name)
        value = self.visit(node)
        if self.container(value) == "tuple":
            return ast.Call(
                ast.parse("torch.ops.flagos_source_native.tuple_value").body[0].value,
                [value],
                [],
            )
        return value

    def annotation(self, node):
        if node is None:
            return "None"
        if hasattr(node, "_type"):
            return node._type
        if isinstance(node, ast.Name):
            return self.types.get(
                node.id, getattr(self, "usage_hints", {}).get(node.id)
            )
        if isinstance(node, ast.Constant):
            return {
                int: "int",
                float: "float",
                bool: "bool",
                str: "str",
                type(None): "None",
            }.get(type(node.value))
        if isinstance(node, ast.Attribute):
            try:
                if type(self.resolve(node)).__name__ == "dtype":
                    return "torch.dtype"
            except (AttributeError, ValueError):
                pass
            owner = self.annotation(node.value)
            if owner == "torch.Tensor":
                return {
                    "shape": "List[int]",
                    "ndim": "int",
                    "device": "torch.device",
                    "dtype": "torch.dtype",
                }.get(node.attr)
        if isinstance(node, ast.Subscript):
            owner = self.annotation(node.value)
            if owner and owner.startswith("List["):
                return owner if isinstance(node.slice, ast.Slice) else owner[5:-1]
            if owner == "torch.Tensor":
                return owner
        if isinstance(node, ast.BinOp):
            left, right = self.annotation(node.left), self.annotation(node.right)
            if left == right:
                return left
        if isinstance(node, ast.IfExp):
            left, right = self.annotation(node.body), self.annotation(node.orelse)
            if left == right:
                return left
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            original_types = self.types.copy()
            try:
                for generator in node.generators:
                    owner = self.annotation(generator.iter)
                    if (
                        isinstance(generator.target, ast.Name)
                        and owner
                        and owner.startswith("List[")
                    ):
                        self.types[generator.target.id] = owner[5:-1]
                element = self.annotation(node.elt)
            finally:
                self.types = original_types
            if element:
                return "List[" + element + "]"
        if isinstance(node, ast.Compare):
            return "bool"
        if isinstance(node, ast.BoolOp):
            annotations = {self.annotation(n) for n in node.values}
            return annotations.pop() if len(annotations) == 1 else None
        if isinstance(node, (ast.Tuple, ast.List)):
            annotations = [self.annotation(n) for n in node.elts]
            if annotations and all(annotations):
                if isinstance(node, ast.Tuple):
                    return "Tuple[" + ", ".join(annotations) + "]"
                if len(set(annotations)) == 1:
                    return "List[" + annotations[0] + "]"
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name == "torch.ops.flagos_source_native.factory_device":
                return "torch.device"
            if (
                name == "_real_output"
                and self.function.__module__ == "flag_gems.ops.mul"
            ):
                return "torch.Tensor"
            if (
                node.args
                and isinstance(node.args[0], ast.GeneratorExp)
                and isinstance(node.func, ast.Name)
                and name not in self.locals
                and self.resolve(node.func) is getattr(builtins, name, None)
            ):
                if name in ("any", "all"):
                    return "bool"
                owner = self.annotation(node.args[0])
                if owner and name in ("min", "max", "sum", "next"):
                    element = owner[5:-1]
                    if len(node.args) == 1 or self.annotation(node.args[1]) == element:
                        return element
                    return None
            if name == "itertools.accumulate" and node.args:
                return self.annotation(node.args[0])
            if name in ("tuple", "list", "torch.Size"):
                return self.annotation(node.args[0])
            if (
                isinstance(node.func, ast.Attribute)
                and self.annotation(node.func.value) == "torch.Tensor"
            ):
                if node.func.attr in (
                    "is_complex",
                    "is_contiguous",
                    "is_conj",
                    "is_neg",
                    "is_floating_point",
                ):
                    return "bool"
                if node.func.attr in ("numel", "dim", "storage_offset", "element_size"):
                    return "int"
                if node.func.attr == "item" and not (node.args or node.keywords):
                    return "number"
                if node.func.attr in ("size", "stride"):
                    return "int" if node.args else "List[int]"
                if node.func.attr in (
                    "contiguous",
                    "to",
                    "expand",
                    "new_empty",
                    "view",
                    "reshape",
                    "permute",
                    "squeeze",
                ):
                    return "torch.Tensor"
            if name in ("torch.empty", "torch.empty_like", "torch.tensor"):
                return "torch.Tensor"
            if name in ("torch.result_type", "torch.promote_types"):
                return "torch.dtype"
            if name in (
                "torch.ops.flagos_source_native.broadcast_shapes",
                "torch.broadcast_shapes",
            ):
                return "List[int]"
            if name in (
                "torch.view_as_real",
                "torch.view_as_complex",
                "torch.real",
                "torch.imag",
                "torch.complex",
            ):
                return "torch.Tensor"
            if name in (
                "_bit_length",
                "_reduce_mul",
                "_next_power_of_2",
                "int",
                "len",
                "sum",
                "math.ceil",
                "triton.cdiv",
            ):
                return "int"
            if name in ("min", "max"):
                if len(node.args) == 1:
                    owner = self.annotation(node.args[0])
                    return owner[5:-1] if owner and owner.startswith("List[") else None
                kinds = {self.annotation(a) for a in node.args}
                return next(iter(kinds)) if len(kinds) == 1 else None
            if name in ("float", "math.sqrt"):
                return "float"
            if name == "torch.jit.annotate":
                return ast.unparse(node.args[0])
            if name == "torch.device":
                return "torch.device"
            if isinstance(node.func, ast.Name) and node.func.id in self.globals:
                value = self.globals[node.func.id]
                if inspect.isfunction(value):
                    result = inspect.signature(value).return_annotation
                    if result is not inspect.Signature.empty:
                        try:
                            return type_text(result)
                        except (AttributeError, NotImplementedError):
                            pass
            if name in self.frontend.functions:
                function = self.frontend.functions[name]
                if function.returns:
                    return ast.unparse(function.returns)
        return None

    def visit_For(self, node):
        if isinstance(node.target, ast.Name):
            owner = self.annotation(node.iter)
            if owner and owner.startswith("List["):
                self.types[node.target.id] = owner[5:-1]
        if (
            isinstance(node.iter, ast.Call)
            and ast.unparse(node.iter.func) == "zip"
            and "zip" not in self.locals
            and self.resolve(node.iter.func) is zip
            and isinstance(node.target, ast.Tuple)
        ):
            for target, value in zip(node.target.elts, node.iter.args):
                owner = self.annotation(value)
                if isinstance(target, ast.Name) and owner and owner.startswith("List["):
                    self.types[target.id] = owner[5:-1]
        # Opaque wheel-owned metadata classes remain in a precompiled source
        # region. Their original pointwise launches use the native runtime.
        if any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and isinstance(self.globals.get(n.func.id), type)
            and self.globals[n.func.id].__module__.startswith("flag_gems.")
            and self.tensor_buffer(n) is None
            for n in ast.walk(node)
        ):
            call = self.source_region(node, "object_loop", "None")
            if call is not None:
                return ast.Expr(call)
        if isinstance(node.target, ast.Name) and isinstance(node.iter, ast.Tuple):
            kinds = [self.annotation(n) for n in node.iter.elts]
            if all(kinds) and len(set(kinds)) > 1:
                if any(
                    isinstance(n, (ast.Break, ast.Continue)) for n in ast.walk(node)
                ):
                    raise NotImplementedError("heterogeneous loop control")
                result = []
                names = []
                for index, value in enumerate(node.iter.elts):
                    name = (
                        "_tuple_iteration_" + str(len(self.defined)) + "_" + str(index)
                    )
                    names.append(name)
                    result.extend(
                        self.visit_statements(
                            [ast.Assign([ast.Name(name, ast.Store())], value)]
                        )
                    )
                    self.locals.add(name)

                class Rename(ast.NodeTransformer):
                    def visit_Name(inner, value):
                        return (
                            ast.copy_location(ast.Name(inner.new, value.ctx), value)
                            if value.id == node.target.id
                            else value
                        )

                for name in names:
                    rename = Rename()
                    rename.new = name
                    result.extend(
                        self.visit_statements(
                            [rename.visit(copy.deepcopy(n)) for n in node.body]
                        )
                    )
                result.extend(self.visit_statements(node.orelse))
                return result
        if isinstance(node.target, ast.Name) and isinstance(
            node.iter, (ast.Tuple, ast.List)
        ):
            annotations = {self.annotation(n) for n in node.iter.elts}
            if len(annotations) == 1 and None not in annotations:
                self.types[node.target.id] = annotations.pop()
        if (
            isinstance(node.iter, ast.Call)
            and ast.unparse(node.iter.func) == "enumerate"
        ):
            owner = self.annotation(node.iter.args[0])
            if (
                owner
                and owner.startswith("List[")
                and isinstance(node.target, ast.Tuple)
            ):
                self.types[node.target.elts[0].id] = "int"
                self.types[node.target.elts[1].id] = owner[5:-1]
        return self.generic_visit(node)

    def visit_ListComp(self, node):
        filtered = self.metadata_comprehension(node)
        if filtered is not None:
            return filtered
        for generator in node.generators:
            owner = self.annotation(generator.iter)
            if (
                owner
                and owner.startswith("List[")
                and isinstance(generator.target, ast.Name)
            ):
                self.types[generator.target.id] = owner[5:-1]
        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        if node is not self.root:
            if node not in self.root.body:
                raise NotImplementedError("conditional local helper definition")
            if node.decorator_list or node.args.vararg or node.args.kwarg:
                raise NotImplementedError("decorated or variadic local helper")
            if any(
                isinstance(n, (ast.Global, ast.Nonlocal, ast.FunctionDef))
                for statement in node.body
                for n in ast.walk(statement)
            ):
                raise NotImplementedError("local helper with nested scope")
            bound = {
                argument.arg
                for argument in ast.walk(node.args)
                if isinstance(argument, ast.arg)
            }
            bound.update(
                n.id
                for n in ast.walk(node)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
            )
            reads = {
                n.id
                for statement in node.body
                for n in ast.walk(statement)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            }
            if node.name in reads or (reads - bound) & self.locals:
                raise NotImplementedError("recursive or captured local helper")
            defaults = node.args.defaults + [
                d for d in node.args.kw_defaults if d is not None
            ]
            for default in defaults:
                try:
                    value = ast.literal_eval(default)
                except (ValueError, TypeError):
                    raise NotImplementedError(
                        "nonliteral local helper default"
                    ) from None
                if value is not None and type(value) not in (bool, int, float, str):
                    raise NotImplementedError("local helper container default")
            uses = {
                id(n)
                for n in ast.walk(self.root)
                if isinstance(n, ast.Name) and n.id == node.name
            }
            calls = {
                id(n.func)
                for n in ast.walk(self.root)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == node.name
            }
            if uses != calls:
                raise NotImplementedError("escaping local helper")
            self.local_functions[node.name] = copy.deepcopy(node)
            return None
        node.args = self.visit(node.args)
        node.body = self.visit_statements(node.body)
        for statement in ast.walk(node):
            if (
                isinstance(statement, ast.Assign)
                and isinstance(statement.value, ast.List)
                and not statement.value.elts
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
            ):
                name = statement.targets[0].id
                elements = [
                    self.annotation(call.args[0])
                    for call in ast.walk(node)
                    if isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and ast.unparse(call.func.value) == name
                    and call.func.attr == "append"
                ]
                for call in ast.walk(node):
                    if (
                        isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Attribute)
                        and ast.unparse(call.func.value) == name
                        and call.func.attr == "extend"
                        and isinstance(call.args[0], ast.List)
                    ):
                        elements.extend(self.annotation(e) for e in call.args[0].elts)
                elements = set(elements)
                elements.discard(None)
                if len(elements) > 1:
                    elements = {"Any"}
                if len(elements) == 1:
                    element = elements.pop()
                    self.types[name] = "List[" + element + "]"
                    statement.value = annotated_list(element, [])
                    if element == "Any":
                        for call in ast.walk(node):
                            if (
                                isinstance(call, ast.Call)
                                and isinstance(call.func, ast.Attribute)
                                and ast.unparse(call.func.value) == name
                                and call.func.attr == "extend"
                                and isinstance(call.args[0], ast.List)
                            ):
                                call.args[0] = annotated_list("Any", call.args[0].elts)
        return node

    def visit_Tuple(self, node):
        if any(isinstance(value, ast.Starred) for value in node.elts):
            elements = []
            kinds = set()
            for value in node.elts:
                if isinstance(value, ast.Starred):
                    kind = self.annotation(value.value)
                    if kind is None or not kind.startswith("List["):
                        raise NotImplementedError(
                            "starred tuple requires a typed sequence"
                        )
                    kinds.add(kind[5:-1])
                    elements.append((True, value.value))
                else:
                    kinds.add(self.annotation(value))
                    elements.append((False, value))
            if len(kinds) != 1 or None in kinds:
                raise NotImplementedError("heterogeneous starred tuple")
            kind = kinds.pop()
            result = annotated_list(kind, [])
            for starred, value in elements:
                part = self.visit(value)
                if not starred:
                    part = annotated_list(kind, [part])
                result = ast.BinOp(result, ast.Add(), part)
            result._container = "tuple"
            result._type = "List[" + kind + "]"
            return result
        if not node.elts and isinstance(node.ctx, ast.Load):
            result = annotated_list("int", [])
            result._container = "tuple"
            return result
        return self.generic_visit(node)

    def visit_Return(self, node):
        if isinstance(node.value, ast.Call):
            node.value._return_hint = self.return_type
        node = self.generic_visit(node)
        kind = self.annotation(node.value)
        if node.value is not None and kind:
            node.value._type = kind
        return node

    def matching_flaggems_device(self, detector):
        runtime = sys.modules.get("flag_gems.runtime")
        if detector is None or detector is not getattr(runtime, "device", None):
            return False
        vendor = (
            getattr(self.frontend.hosts, "manifest", {})
            .get("backend", {})
            .get("vendor")
        )
        name = getattr(detector, "name", None)
        return isinstance(name, str) and (
            name == "flagos"
            or vendor is not None
            and getattr(detector, "vendor_name", None) == vendor
        )

    def is_flagos_device_name(self, node):
        if not isinstance(node, ast.Attribute) or node.attr != "name":
            return False
        module = self.function.__module__.removeprefix("flag_gems.runtime.backend.")
        expression = ast.unparse(node)
        if (
            self.function.__name__ == "arange_start"
            and (module, expression)
            in {
                ("flag_gems.ops.arange", "runtime.device.name"),
                ("_ascend.ops.arange", "runtime.device.name"),
                ("_metax.ops.arange", "device.name"),
            }
        ) or (
            (module, self.function.__name__)
            in {
                ("flag_gems.ops.ones", "ones"),
                ("flag_gems.ops.zeros", "zeros"),
                ("_ascend.ops.zeros", "zeros"),
            }
            and expression == "device_.name"
        ):
            # A typed native factory defaults to the registered PrivateUse1
            # device. The vendor's Python detector may retain another name.
            return True
        try:
            value = self.resolve(node.value)
        except (AttributeError, ValueError):
            return False
        # A provider can spell this device with its vendor alias. The bound
        # factory uses the real PrivateUse1 device of the matching native host.
        return self.matching_flaggems_device(value)

    def visit_Attribute(self, node):
        if self.is_flagos_device_name(node):
            return ast.copy_location(ast.Constant("flagos"), node)
        # TorchScript represents a dtype as a ScalarType integer, so Python
        # dtype predicates need explicit lowering even after an Optional guard.
        if node.attr in ("is_floating_point", "is_complex") and self.annotation(
            node.value
        ) in ("torch.dtype", "Optional[torch.dtype]"):
            return ast.Call(
                ast.parse(
                    f"torch.ops.flagos_script_host.dtype_{node.attr}", mode="eval"
                ).body,
                [self.visit(node.value)],
                [],
            )
        info = node.value
        if (
            node.attr in ("min", "max", "bits")
            and isinstance(info, ast.Call)
            and len(info.args) == 1
            and not info.keywords
            and not any(
                isinstance(value, ast.Name) and value.id in self.locals
                for value in ast.walk(info)
            )
        ):
            import torch

            try:
                if self.resolve(info.func) is torch.iinfo:
                    dtype = self.resolve(info.args[0])
                    if isinstance(dtype, torch.dtype):
                        extent = getattr(torch.iinfo(dtype), node.attr)
                        if -(1 << 63) <= extent < (1 << 63):
                            return ast.copy_location(ast.Constant(extent), node)
            except (AttributeError, TypeError, ValueError):
                pass
        if node.attr == "itemsize" and not any(
            isinstance(value, ast.Name) and value.id in self.locals
            for value in ast.walk(node.value)
        ):
            import torch

            try:
                dtype = self.resolve(node.value)
            except (AttributeError, ValueError):
                dtype = None
            if isinstance(dtype, torch.dtype):
                return ast.copy_location(ast.Constant(dtype.itemsize), node)
        if isinstance(node.value, ast.Name) and node.attr == "device":
            provider = self.resolve(node.value)
            if provider is not None and provider is sys.modules.get("flag_gems"):
                name = getattr(provider, "device", None)
                runtime = sys.modules.get("flag_gems.runtime")
                detector = getattr(runtime, "device", None)
                if name == "flagos" or (
                    self.matching_flaggems_device(detector) and name == detector.name
                ):
                    return ast.copy_location(ast.Constant("flagos"), node)
            elif (
                type(provider) is types.SimpleNamespace
                and self.function.__module__
                in (
                    "flag_gems.ops.embedding_dense_backward",
                    "_thead.ops.embedding_dense_backward",
                )
                and provider is self.globals.get("flag_gems")
                and getattr(provider, "device", None) == "flagos"
            ):
                return ast.copy_location(ast.Constant("flagos"), node)
        if isinstance(node.value, ast.Name) and node.value.id in self.objects:
            value = getattr(self.objects[node.value.id], node.attr, None)
            if type(value) in (str, int, float, bool):
                return ast.Constant(value)
        if (
            isinstance(node.value, ast.Attribute)
            and node.value.attr == "dtype"
            and self.annotation(node.value.value) == "torch.Tensor"
        ):
            if node.attr == "itemsize":
                return self.visit(
                    ast.Call(
                        ast.Attribute(node.value.value, "element_size", ast.Load()),
                        [],
                        [],
                    )
                )
            if node.attr == "is_floating_point":
                return self.visit(
                    ast.Call(
                        ast.Attribute(
                            node.value.value, "is_floating_point", ast.Load()
                        ),
                        [],
                        [],
                    )
                )
        hint = getattr(node, "_return_hint", None)
        if (
            hint
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
        ):
            function = self.resolve(node.value.func)
            if inspect.isfunction(function) and function.__module__.startswith(
                "flag_gems"
            ):
                slot = self.frontend.launcher.register_foreign_projection(
                    self.frontend.hosts.resolve(function), node.attr
                )
                name = "host_projection_" + str(slot)
                helper = ast.parse(
                    "def "
                    + name
                    + "(args: List[Any], kwargs: Dict[str, Any]) -> "
                    + hint
                    + ":\n    value = torch.ops.flagos_source_native.foreign_value("
                    + str(slot)
                    + ", args, kwargs)\n    assert torch.jit.isinstance(value, "
                    + hint
                    + ")\n    return value"
                ).body[0]
                self.frontend.functions[name] = helper
                return ast.Call(
                    ast.Name(name, ast.Load()),
                    [
                        annotated_list("Any", [self.visit(a) for a in node.value.args]),
                        annotated_dict(
                            [(k.arg, self.visit(k.value)) for k in node.value.keywords]
                        ),
                    ],
                    [],
                )
        return self.generic_visit(node)

    def visit_BinOp(self, node):
        left, right = self.annotation(node.left), self.annotation(node.right)
        if isinstance(node.left, ast.Call) and right in ("int", "float"):
            node.left._return_hint = right
        if isinstance(node.right, ast.Call) and left in ("int", "float"):
            node.right._return_hint = left
        return self.generic_visit(node)

    def visit_Compare(self, node):
        if (
            len(node.ops) == 1
            and isinstance(node.ops[0], (ast.Is, ast.IsNot))
            and isinstance(node.left, ast.Name)
            and node.left.id in self.objects
            and isinstance(node.comparators[0], ast.Constant)
            and node.comparators[0].value is None
        ):
            return ast.Constant(
                (self.objects[node.left.id] is None) == isinstance(node.ops[0], ast.Is)
            )
        if len(node.ops) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn)):
            left = self.visit(node.left)
            right = node.comparators[0]
            if isinstance(right, ast.Name) and right.id not in self.locals:
                members = self.globals.get(right.id)
                if (
                    type(members) in (set, frozenset)
                    and members
                    and all(type(member).__name__ == "dtype" for member in members)
                ):
                    # Membership only needs the publisher's dtype choices.
                    # Emit a deterministic list that the host compiler can lower.
                    right = ast.List(
                        [
                            ast.parse(name, mode="eval").body
                            for name in sorted(map(str, members))
                        ],
                        ast.Load(),
                    )
            right = self.visit(right)
            try:
                first, second = ast.literal_eval(left), ast.literal_eval(right)
            except (ValueError, TypeError):
                pass
            else:
                return ast.Constant(
                    first in second
                    if isinstance(node.ops[0], ast.In)
                    else first not in second
                )
            node.left = left
            node.comparators = [right]
        if (
            len(node.ops) == 1
            and isinstance(node.ops[0], (ast.Eq, ast.NotEq))
            and isinstance(node.left, ast.Name)
            and not getattr(node, "_optional_guarded", False)
        ):
            kind = self.annotation(node.left)
            other = node.comparators[0]
            if (
                kind
                and kind.startswith("Optional[List[")
                and isinstance(other, (ast.List, ast.Tuple))
                and not other.elts
            ):
                equal = isinstance(node.ops[0], ast.Eq)
                if isinstance(other, ast.Tuple):
                    return ast.Constant(not equal)
                node._optional_guarded = True
                test = ast.Compare(
                    copy.deepcopy(node.left),
                    [ast.IsNot() if equal else ast.Is()],
                    [ast.Constant(None)],
                )
                return ast.BoolOp(
                    ast.And() if equal else ast.Or(), [test, self.generic_visit(node)]
                )
        node = self.generic_visit(node)
        if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
            left, right = (
                self.annotation(node.left),
                self.annotation(node.comparators[0]),
            )
            atoms = {"bool", "int", "float", "str", "torch.dtype", "torch.device"}

            def element(kind):
                return kind[9:-1] if kind and kind.startswith("Optional[") else kind

            equal = isinstance(node.ops[0], ast.Eq)
            if (
                left == "None"
                and right
                and right.startswith("Optional[")
                and element(right) in atoms
                or right == "None"
                and left
                and left.startswith("Optional[")
                and element(left) in atoms
            ):
                node.ops = [ast.Is() if equal else ast.IsNot()]
                return node
            if (
                left
                and right
                and element(left) == element(right)
                and element(left) in atoms
                and (left.startswith("Optional[") or right.startswith("Optional["))
            ):
                key = (left, right, equal)
                name = self.frontend.optional_comparisons.get(key)
                if name is None:
                    name = "_host_optional_compare_" + str(
                        len(self.frontend.optional_comparisons)
                    )
                    self.frontend.optional_comparisons[key] = name
                    lines = [f"def {name}(left: {left}, right: {right}) -> bool:"]
                    if left.startswith("Optional["):
                        missing = (
                            ("right is None" if equal else "right is not None")
                            if right.startswith("Optional[")
                            else str(not equal)
                        )
                        lines.extend(
                            ["    if left is None:", "        return " + missing]
                        )
                    if right.startswith("Optional["):
                        lines.extend(
                            [
                                "    if right is None:",
                                "        return " + str(not equal),
                            ]
                        )
                    lines.append(
                        "    return left " + ("==" if equal else "!=") + " right"
                    )
                    self.frontend.functions[name] = ast.parse("\n".join(lines)).body[0]
                # A helper evaluates both operands once, in their original order,
                # including effectful operands when the optional value is None.
                return ast.Call(
                    ast.Name(name, ast.Load()), [node.left, node.comparators[0]], []
                )
        return node

    def visit_AugAssign(self, node):
        if isinstance(node.target, ast.Name) and self.annotation(node.target) == "int":
            self.literal_values.pop(node.target.id, None)
            return self.visit(
                ast.Assign(
                    [node.target],
                    ast.BinOp(
                        ast.Name(node.target.id, ast.Load()), node.op, node.value
                    ),
                )
            )
        return self.generic_visit(node)

    def visit_GeneratorExp(self, node):
        raise NotImplementedError("generator expression")

    def visit_ImportFrom(self, node):
        if node.level or node.module not in self.frontend.hosts.originals:
            raise NotImplementedError("local import " + node.module)
        module = self.frontend.hosts.originals[node.module]
        for entry in node.names:
            if entry.name == "*":
                raise NotImplementedError("wildcard local import")
            self.objects[entry.asname or entry.name] = getattr(module, entry.name)
        return None

    def visit_With(self, node):
        # The native launch boundary installs a current-device guard.
        if all(
            ast.unparse(i.context_expr.func) == "torch_device_fn.device"
            for i in node.items
        ):
            return self.visit_statements(node.body)
        raise NotImplementedError("context manager " + ast.unparse(node))

    def resolve(self, node):
        if isinstance(node, ast.Name):
            return self.objects.get(
                node.id, self.globals.get(node.id, getattr(builtins, node.id, None))
            )
        if isinstance(node, ast.Attribute):
            return getattr(self.resolve(node.value), node.attr)
        raise ValueError(ast.unparse(node))

    def visit_arg(self, node):
        if node.annotation and ast.unparse(node.annotation) == "torch.Size":
            node.annotation = ast.parse("List[int]").body[0].value
        elif (
            isinstance(node.annotation, ast.Name) and node.annotation.id in self.globals
        ):
            node.annotation = (
                ast.parse(type_text(self.globals[node.annotation.id])).body[0].value
            )
        return node

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and node.id in self.literal_values:
            return ast.Constant(self.literal_values[node.id])
        if node.id not in self.locals and node.id in self.globals:
            value = self.globals[node.id]
            if (
                node.id == "_DEVICE_NAME"
                and self.function.__module__ == "flag_gems.ops.mul"
            ):
                detector = self.globals.get("runtime_device")
                if self.matching_flaggems_device(detector) and value == detector.name:
                    return ast.copy_location(ast.Constant("flagos"), node)
            if value is None or isinstance(value, (int, float, bool, str)):
                return self.frontend.literal_global(self.function, node.id)
            if type(value).__name__ == "dtype":
                return ast.parse(str(value)).body[0].value
            if (
                (
                    self.function.__module__ == "torch._prims_common"
                    and type(value) is tuple
                    or node.id == "_ordered_datatypes"
                    and type(value) is list
                )
                and value
                and all(type(dtype).__name__ == "dtype" for dtype in value)
            ):
                return ast.List(
                    [ast.parse(str(dtype), mode="eval").body for dtype in value],
                    ast.Load(),
                )
        return node

    def visit_Expr(self, node):
        if (
            isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "logger.debug"
        ):
            return None
        return self.generic_visit(node)

    def visit_Try(self, node):
        if (
            len(node.handlers) == 1
            and len(node.handlers[0].body) == 1
            and isinstance(node.handlers[0].body[0], ast.Raise)
        ):
            handler = node.handlers[0]
            raised = handler.body[0].exc
            if (
                handler.name
                and isinstance(raised, ast.Call)
                and ast.unparse(raised.func) == ast.unparse(handler.type)
                and len(raised.args) == 1
                and ast.unparse(raised.args[0]) == "str(" + handler.name + ")"
            ):
                return self.visit_statements(node.body)
        digest = hashlib.sha256(
            (
                self.function.__name__ + "\n" + ast.dump(node, include_attributes=False)
            ).encode()
        ).hexdigest()[:16]
        region_name = "_host_region_" + digest
        record = next(
            (
                r
                for r in self.frontend.hosts.manifest["modules"]
                .get(self.function.__module__, {})
                .get("regions", [])
                if r["name"] == region_name
            ),
            None,
        )
        if record and len(record["outputs"]) == 1:
            output = record["outputs"][0]
            assignment = next(
                (
                    statement
                    for statement in node.body
                    if isinstance(statement, ast.Assign)
                    and any(
                        isinstance(t, ast.Name) and t.id == output
                        for t in statement.targets
                    )
                ),
                None,
            )
            kind = self.annotation(assignment.value) if assignment else None
            if (
                assignment
                and isinstance(assignment.value, ast.Call)
                and ast.unparse(assignment.value.func) == "list"
                and kind
                and kind.startswith("Optional[List[")
            ):
                kind = kind[9:-1]
            if kind and kind.startswith("List["):
                helper = getattr(
                    self.frontend.hosts.modules[self.function.__module__], region_name
                )
                slot = self.frontend.launcher.register_foreign(helper, ())
                temporary = "_region_" + digest
                values = annotated_list(
                    "Any", [ast.Name(name, ast.Load()) for name in record["inputs"]]
                )
                call = ast.Call(
                    ast.parse("torch.ops.flagos_source_native.foreign_value")
                    .body[0]
                    .value,
                    [ast.Constant(slot), values, annotated_dict([])],
                    [],
                )
                original_input_kind = (
                    self.annotation(assignment.value.args[0])
                    if isinstance(assignment.value, ast.Call) and assignment.value.args
                    else None
                )
                self.types[output] = kind
                self.defined.add(output)
                foreign = [
                    ast.Assign([ast.Name(temporary, ast.Store())], call),
                    ast.Assert(
                        ast.Call(
                            ast.parse("torch.jit.isinstance").body[0].value,
                            [
                                ast.Name(temporary, ast.Load()),
                                ast.parse(kind).body[0].value,
                            ],
                            [],
                        )
                    ),
                    ast.Assign(
                        [ast.Name(output, ast.Store())], ast.Name(temporary, ast.Load())
                    ),
                ]
                expression = assignment.value
                if (
                    len(record["outputs"]) == 1
                    and isinstance(expression, ast.Call)
                    and ast.unparse(expression.func) == "list"
                    and len(expression.args) == 1
                    and isinstance(expression.args[0], ast.Name)
                ):
                    source = expression.args[0]
                    source_type = original_input_kind
                    # The original helper remains responsible for exceptional coercions.
                    if source_type == kind:
                        return [
                            ast.Assign(
                                [ast.Name(output, ast.Store())],
                                ast.Call(ast.Name("list", ast.Load()), [source], []),
                            )
                        ]
                    if source_type == "Optional[" + kind + "]":
                        return [
                            ast.If(
                                ast.Compare(
                                    copy.deepcopy(source),
                                    [ast.Is()],
                                    [ast.Constant(None)],
                                ),
                                foreign,
                                [
                                    ast.Assign(
                                        [ast.Name(output, ast.Store())],
                                        ast.Call(
                                            ast.Name("list", ast.Load()), [source], []
                                        ),
                                    )
                                ],
                            )
                        ]
                return foreign
        # Catch-and-rethrow with the same exception type/message changes no data flow.
        if (
            len(node.handlers) == 1
            and len(node.handlers[0].body) == 1
            and isinstance(node.handlers[0].body[0], ast.Raise)
        ):
            handler = node.handlers[0]
            raised = handler.body[0].exc
            if (
                handler.name
                and isinstance(raised, ast.Call)
                and ast.unparse(raised.func) == ast.unparse(handler.type)
                and len(raised.args) == 1
                and ast.unparse(raised.args[0]) == "str(" + handler.name + ")"
            ):
                return self.visit_statements(node.body)
        raise NotImplementedError(
            "exception handler in "
            + self.function.__module__
            + "."
            + self.function.__qualname__
        )

    def visit_If(self, node):
        if (
            self.function.__module__.removeprefix("flag_gems.runtime.backend.")
            == "_mthreads.ops.bmm"
            and self.function.__name__ == "bmm"
            and ast.unparse(node.test) == "is_sqmma_compatible(a, b, N, K) and M >= 128"
        ):
            # The published SQMMA branch returns FP16 for BF16 input. Its
            # output feeds BF16 BMM backward operands on hardware without
            # mixed-precision dot support. Use the published BF16 FMA branch.
            node.test = ast.parse(
                "a_dtype != torch.bfloat16 and ("
                "is_sqmma_compatible(a, b, N, K) and M >= 128)",
                mode="eval",
            ).body
        if isinstance(node.test, ast.Call):
            node.test._return_hint = "bool"
            node.test._as_predicate = True
        test = self.visit(node.test)
        if isinstance(test, ast.Constant) and isinstance(test.value, bool):
            return self.visit_statements(node.body if test.value else node.orelse)
        node.test = test
        narrowed = None
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.left, ast.Name)
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value is None
        ):
            name = test.left.id
            annotation = self.types.get(name, "")
            if annotation.startswith("Optional[") and isinstance(
                test.ops[0], (ast.Is, ast.IsNot)
            ):
                narrowed = (name, annotation[9:-1], isinstance(test.ops[0], ast.Is))
        before = {
            key: dict(getattr(self, key))
            for key in (
                "grids",
                "types",
                "containers",
                "literal_values",
                "tagged_values",
            )
        }
        defined = set(self.defined)
        bool_name = (
            test.id
            if isinstance(test, ast.Name) and self.types.get(test.id) == "bool"
            else None
        )
        narrowed_tags = []
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)
            and isinstance(test.left, ast.Name)
            and isinstance(test.comparators[0], ast.Constant)
        ):
            tag = test.comparators[0].value
            for payload, (mode, variants) in self.tagged_values.items():
                choices = dict(variants)
                if mode == test.left.id and tag in choices:
                    narrowed_tags.append((payload, mode, choices, tag))

        def statements(items):
            return self.visit_statements(items)

        if narrowed and not narrowed[2]:
            self.types[narrowed[0]] = narrowed[1]
        if bool_name:
            self.literal_values[bool_name] = True
        body_assertions = []
        for payload, mode, choices, tag in narrowed_tags:
            self.types[payload] = choices[tag]
            body_assertions.append(self.assert_type(payload, choices[tag]))
        node.body = statements(node.body)
        node.body = body_assertions + node.body
        first = {key: dict(getattr(self, key)) for key in before}
        first_defined = set(self.defined)
        for key, value in before.items():
            setattr(self, key, dict(value))
        self.defined = set(defined)
        if narrowed and narrowed[2]:
            self.types[narrowed[0]] = narrowed[1]
        if bool_name:
            self.literal_values[bool_name] = False
        else_assertions = []
        for payload, mode, choices, tag in narrowed_tags:
            remaining = {k: v for k, v in choices.items() if k != tag}
            self.tagged_values[payload] = (mode, tuple(sorted(remaining.items())))
            if len(set(remaining.values())) == 1:
                kind = next(iter(remaining.values()))
                self.types[payload] = kind
                else_assertions.append(self.assert_type(payload, kind))
        node.orelse = statements(node.orelse)
        node.orelse = else_assertions + node.orelse
        second = {key: dict(getattr(self, key)) for key in before}
        second_defined = set(self.defined)
        body_ends = bool(node.body) and isinstance(
            node.body[-1], (ast.Return, ast.Raise)
        )
        else_ends = bool(node.orelse) and isinstance(
            node.orelse[-1], (ast.Return, ast.Raise)
        )
        for key in before:
            if body_ends and not else_ends:
                merged = second[key]
            elif else_ends and not body_ends:
                merged = first[key]
            else:
                merged = {}
                for name, value in first[key].items():
                    other = second[key].get(name)
                    same = (
                        ast.dump(value) == ast.dump(other)
                        if isinstance(value, ast.AST) and isinstance(other, ast.AST)
                        else value == other
                    )
                    if same:
                        merged[name] = value
                    elif key == "types" and value and other:
                        if value == "Optional[" + other + "]":
                            merged[name] = value
                        elif other == "Optional[" + value + "]":
                            merged[name] = other
            setattr(self, key, merged)
        self.defined = (
            second_defined
            if body_ends and not else_ends
            else first_defined
            if else_ends and not body_ends
            else first_defined & second_defined
        )
        if (
            narrowed
            and narrowed[2]
            and node.body
            and isinstance(node.body[-1], (ast.Return, ast.Raise))
        ):
            self.types[narrowed[0]] = narrowed[1]
        # Constant folding can remove every statement of a runtime branch.
        if not node.body:
            node.body = [ast.Pass()]
        if (
            narrowed
            and narrowed[1] == "torch.device"
            and self.types.get(narrowed[0]) == "torch.device"
        ):
            # Both paths now bind a concrete device. Make that refinement
            # visible when the original schema parameter was Optional[Device].
            known_device = ast.Compare(
                ast.Name(narrowed[0], ast.Load()), [ast.IsNot()], [ast.Constant(None)]
            )
            return [node, ast.Assert(known_device)]
        return node

    def visit_BoolOp(self, node):
        previous = self.types
        self.types = dict(previous)
        try:
            return self.visit_boolean_values(node)
        finally:
            self.types = previous

    def visit_boolean_values(self, node):
        values = []
        for original in node.values:
            value = self.visit(original)
            if isinstance(value, ast.Constant) and type(value.value) is bool:
                stops = (
                    (not value.value) if isinstance(node.op, ast.And) else value.value
                )
                if stops:
                    if all(
                        isinstance(v, ast.Constant)
                        or isinstance(v, ast.Name)
                        and v.id in self.defined
                        for v in values
                    ):
                        return value
                    values.append(value)
                    break
                if not values:
                    continue
                if all(self.annotation(v) == "bool" for v in values):
                    continue
            values.append(value)
            if (
                isinstance(value, ast.Compare)
                and len(value.ops) == 1
                and isinstance(value.left, ast.Name)
                and isinstance(value.comparators[0], ast.Constant)
                and value.comparators[0].value is None
            ):
                kind = self.types.get(value.left.id, "")
                if kind.startswith("Optional[") and (
                    isinstance(node.op, ast.Or)
                    and isinstance(value.ops[0], ast.Is)
                    or isinstance(node.op, ast.And)
                    and isinstance(value.ops[0], ast.IsNot)
                ):
                    self.types[value.left.id] = kind[9:-1]
        if not values:
            return ast.Constant(isinstance(node.op, ast.And))
        if len(values) == 1:
            return values[0]
        node.values = values
        if all(
            isinstance(n, ast.Constant) and type(n.value) is bool for n in node.values
        ):
            return ast.Constant(
                all(n.value for n in node.values)
                if isinstance(node.op, ast.And)
                else any(n.value for n in node.values)
            )
        if len(node.values) == 2:
            a, b = node.values
            kind = self.annotation(a)
            if kind and kind.startswith("List["):
                if isinstance(b, ast.Tuple):
                    b = ast.List(b.elts, ast.Load())
                if not isinstance(a, ast.Name):
                    raise NotImplementedError(
                        "repeated evaluation in boolean value expression"
                    )
                return (
                    ast.IfExp(copy.deepcopy(a), a, b)
                    if isinstance(node.op, ast.Or)
                    else ast.IfExp(copy.deepcopy(a), b, a)
                )
        return node

    def visit_UnaryOp(self, node):
        if isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Call):
            node.operand._return_hint = "bool"
            node.operand._as_predicate = True
        node = self.generic_visit(node)
        if isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Constant):
            return ast.Constant(not node.operand.value)
        return node

    def visit_IfExp(self, node):
        if isinstance(node.test, ast.Call):
            node.test._as_predicate = True
        return self.generic_visit(node)

    def visit_Assign(self, node):
        value = node.value
        if len(node.targets) == 1:
            target = node.targets[0]
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Name)
                and isinstance(target.slice, ast.Tuple)
                and not target.slice.elts
                and self.annotation(target.value) == "torch.Tensor"
                and self.annotation(value) in {"number", "bool", "int", "float"}
            ):
                # TorchScript treats an empty tuple as an advanced index.
                # Keep the Python whole-tensor assignment and its scalar type.
                assign = ast.parse(
                    "torch.ops.flagos_script_host.assign_full_slice", mode="eval"
                ).body
                return ast.copy_location(
                    ast.Expr(
                        ast.Call(
                            assign, [self.visit(target.value), self.visit(value)], []
                        )
                    ),
                    node,
                )
        if (
            len(node.targets) == 1
            and self.annotation(node.targets[0])
            in (
                "torch.device",
                "Optional[torch.device]",
            )
            and self.is_flagos_device_name(value)
        ):
            # Python torch factories accept the device name as a string.
            # A typed host must keep the local bound to a Device.
            value = node.value = ast.copy_location(
                ast.parse(
                    "torch.ops.flagos_source_native.factory_device()", mode="eval"
                ).body,
                value,
            )
        if (
            node in self.root.body
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id not in self.inputs
            and self.assignments[node.targets[0].id] == 1
            and isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "getattr"
            and "getattr" not in self.locals
            and self.globals.get("getattr", builtins.getattr) is builtins.getattr
        ):
            try:
                reference = self.frontend.constants.expression(
                    value, self.objects, self.globals
                )
            except (NotConstant, AttributeError, TypeError):
                pass
            else:
                if (
                    isinstance(reference, types.ModuleType)
                    or type(reference) is type
                    or inspect.isfunction(reference)
                ):
                    self.objects[node.targets[0].id] = reference
                    return None
        if (
            isinstance(node.targets[0], ast.Name)
            and isinstance(value, ast.Call)
            and ast.unparse(value.func) == "type"
            and len(value.args) == 1
            and self.annotation(value.args[0]) == "torch.Tensor"
        ):
            self.objects[node.targets[0].id] = self.globals.get(
                "torch", __import__("torch")
            ).Tensor
            return None
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(value, ast.Call)
        ):
            value._return_hint = self.usage_hints.get(node.targets[0].id)
        if (
            isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in self.grid_names
        ):
            self.grids[node.targets[0].id] = value
            return None
        if (
            node in self.root.body
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id not in self.inputs
            and self.assignments[node.targets[0].id] == 1
        ):
            dtype = self.triton_dtype_name(value)
            if dtype is not None:
                self.triton_dtypes[node.targets[0].id] = dtype
                return None
        if isinstance(value, ast.Attribute) and isinstance(node.targets[0], ast.Name):
            try:
                constant = self.resolve(value)
            except (AttributeError, ValueError):
                constant = None
            if (
                constant is not None
                and hasattr(constant, "run")
                and hasattr(constant, "arg_names")
            ):
                self.objects[node.targets[0].id] = constant
                return None
        if isinstance(value, ast.Lambda):
            self.grids[node.targets[0].id] = value
            return None
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "instantiate"
        ):
            owner = self.resolve(value.func.value)
            slot = self.frontend.launcher.register_pointwise(
                self.frontend.hosts.resolve(owner)
            )
            target = node.targets[0].id
            self.overloads[target] = (
                slot,
                target + "_rank",
                owner.fx.num_output_tensors(),
            )
            return ast.Assign(
                [ast.Name(target + "_rank", ast.Store())], self.visit(value.args[0])
            )
        node = self.generic_visit(node)
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Tuple)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
        ):
            variants = self.frontend.tagged.get(node.value.func.id)
            targets = node.targets[0].elts
            if (
                variants
                and len(targets) >= 2
                and all(isinstance(n, ast.Name) for n in targets[:2])
            ):
                self.tagged_values[targets[1].id] = (targets[0].id, variants)
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.defined.add(target.id)
                self.literal_values.pop(target.id, None)
                if self.assignments[target.id] == 1 and isinstance(
                    node.value, ast.Constant
                ):
                    self.literal_values[target.id] = node.value.value
        annotation = self.annotation(node.value)
        container = self.container(node.value)
        if len(node.targets) == 1:
            if isinstance(node.targets[0], ast.Name) and container is not None:
                self.containers[node.targets[0].id] = container
            elif isinstance(node.targets[0], ast.Tuple) and isinstance(
                container, tuple
            ):
                for target, kind in zip(node.targets[0].elts, container):
                    if isinstance(target, ast.Name):
                        self.containers[target.id] = kind
        if annotation and len(node.targets) == 1:
            if isinstance(node.targets[0], ast.Name):
                self.types[node.targets[0].id] = annotation
            elif (
                isinstance(node.targets[0], (ast.Tuple, ast.List))
                and annotation == "List[int]"
            ):
                for element in node.targets[0].elts:
                    if isinstance(element, ast.Name):
                        self.types[element.id] = "int"
            elif isinstance(
                node.targets[0], (ast.Tuple, ast.List)
            ) and annotation.startswith("Tuple["):
                members = ast.parse(annotation).body[0].value.slice.elts
                for element, member in zip(node.targets[0].elts, members):
                    if isinstance(element, ast.Name):
                        self.types[element.id] = ast.unparse(member)
        return node

    def tensor_buffer(self, node):
        """Represent tensor-backed, non-reinterpreting buffers as native views."""
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            return None
        owner = self.globals.get(node.func.id)
        if not (
            isinstance(owner, type)
            and owner.__module__ == "flag_gems.utils.tensor_wrapper"
            and owner.__name__ == "StridedBuffer"
        ):
            return None
        parameters = ("base", "shape", "strides", "dtype", "offset")
        if len(node.args) > len(parameters):
            return None
        values = dict(zip(parameters, node.args))
        for key in node.keywords:
            if key.arg not in parameters or key.arg in values:
                return None
            values[key.arg] = key.value
        base = values.get("base")
        if not isinstance(base, ast.Name) or self.annotation(base) != "torch.Tensor":
            return None
        dtype = values.get("dtype", ast.Constant(None))
        if not isinstance(dtype, ast.Constant) or dtype.value is not None:
            return None
        shape = values.get("shape", ast.Constant(None))
        strides = values.get("strides", ast.Constant(None))
        if isinstance(shape, ast.Constant) and shape.value is None:
            shape = ast.Attribute(copy.deepcopy(base), "shape", ast.Load())
        if isinstance(strides, ast.Constant) and strides.value is None:
            strides = ast.Call(
                ast.Attribute(copy.deepcopy(base), "stride", ast.Load()), [], []
            )
        # Tensor strides are nonnegative. A buffer with computed/negative strides
        # keeps its original object semantics instead of becoming an invalid view.
        if not (
            isinstance(strides, ast.Call)
            and isinstance(strides.func, ast.Attribute)
            and strides.func.attr == "stride"
            and self.annotation(strides.func.value) == "torch.Tensor"
            and not strides.args
            and not strides.keywords
            and self.annotation(shape) == "List[int]"
        ):
            return None
        offset = values.get("offset", ast.Constant(0))
        if self.annotation(offset) != "int":
            return None
        absolute = ast.BinOp(
            ast.Call(
                ast.Attribute(copy.deepcopy(base), "storage_offset", ast.Load()), [], []
            ),
            ast.Add(),
            offset,
        )
        return ast.Call(
            ast.parse("torch.as_strided").body[0].value,
            [base, shape, strides, absolute],
            [],
        )

    def metadata_generator(self, node, record, result, fallback):
        """Lower pure metadata consumers without materializing their generators."""
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id not in self.locals
            and node.func.id in {"min", "max", "sum", "any", "all", "next"}
            and self.resolve(node.func) is getattr(builtins, node.func.id)
            and len(node.args) == 1
            and not node.keywords
            and isinstance(node.args[0], ast.GeneratorExp)
            and len(node.args[0].generators) == 1
        ):
            return None
        expression = node.args[0]
        generator = expression.generators[0]
        if not (
            isinstance(generator.target, ast.Name)
            and isinstance(generator.iter, ast.Name)
            and not generator.is_async
        ):
            return None
        # Calls, nested scopes, tensor arithmetic and mutable/global reads retain
        # their original lazy source helper. These metadata reads are effect-free.
        allowed = (
            ast.Name,
            ast.Constant,
            ast.Attribute,
            ast.Subscript,
            ast.Compare,
            ast.BoolOp,
            ast.UnaryOp,
            ast.BinOp,
            ast.Load,
            ast.expr_context,
            ast.cmpop,
            ast.boolop,
            ast.unaryop,
            ast.operator,
        )
        names = set(record["inputs"]) | {generator.target.id}
        for value in [expression.elt, *generator.ifs]:
            if any(
                not isinstance(n, allowed)
                or isinstance(n, ast.Name)
                and n.id not in names
                or isinstance(n, ast.Attribute)
                and n.attr not in {"ndim", "shape"}
                for n in ast.walk(value)
            ):
                return None
        consumer = node.func.id
        iterable = self.annotation(generator.iter)
        if not iterable or not iterable.startswith("List["):
            return None
        local_types = {**self.types, generator.target.id: iterable[5:-1]}
        for root in [expression.elt, *generator.ifs]:
            parents = {
                child: parent
                for parent in ast.walk(root)
                for child in ast.iter_child_nodes(parent)
            }
            for value in ast.walk(root):
                if (
                    isinstance(value, ast.Attribute)
                    and value.attr == "shape"
                    and not isinstance(parents.get(value), ast.Subscript)
                ):
                    return None
                if (
                    isinstance(value, ast.Name)
                    and local_types.get(value.id) == "torch.Tensor"
                ):
                    parent = parents.get(value)
                    if not isinstance(parent, ast.Attribute) and not (
                        consumer == "next"
                        and value is root
                        and value.id == generator.target.id
                    ):
                        return None
        if names & {"_generator_sum", "_generator_best", "_generator_found"}:
            return None
        element = self.annotation(expression)
        element = element[5:-1] if element and element.startswith("List[") else None
        if element not in {"int", "bool"} and not (
            consumer == "next"
            and isinstance(expression.elt, ast.Name)
            and expression.elt.id == generator.target.id
            and element == "torch.Tensor"
        ):
            return None
        name = "metadata_generator_" + str(len(self.frontend.functions))
        item = "_generator_item"
        while item in names:
            item += "_"

        class Rename(ast.NodeTransformer):
            def visit_Name(inner, value):
                return (
                    ast.Name(item, value.ctx)
                    if value.id == generator.target.id
                    else value
                )

        rename = Rename()
        value = rename.visit(copy.deepcopy(expression.elt))
        body = []
        prefix = []
        tail = []
        if consumer in {"any", "all"}:
            condition = value if consumer == "any" else ast.UnaryOp(ast.Not(), value)
            body = [
                ast.If(condition, [ast.Return(ast.Constant(consumer == "any"))], [])
            ]
            tail = [ast.Return(ast.Constant(consumer == "all"))]
        elif consumer == "next":
            body = [ast.Return(value)]
            tail = [ast.Return(copy.deepcopy(fallback))]
        elif consumer == "sum":
            if element != "int":
                return None
            prefix = ast.parse("_generator_sum = 0").body
            body = [
                ast.AugAssign(ast.Name("_generator_sum", ast.Store()), ast.Add(), value)
            ]
            tail = [ast.Return(ast.Name("_generator_sum", ast.Load()))]
        else:
            if element != "int":
                return None
            prefix = ast.parse("_generator_found = False\n_generator_best = 0").body
            comparison = ast.Compare(
                value,
                [ast.Gt() if consumer == "max" else ast.Lt()],
                [ast.Name("_generator_best", ast.Load())],
            )
            body = [
                ast.If(
                    ast.BoolOp(
                        ast.Or(),
                        [
                            ast.UnaryOp(
                                ast.Not(), ast.Name("_generator_found", ast.Load())
                            ),
                            comparison,
                        ],
                    ),
                    [
                        ast.Assign(
                            [ast.Name("_generator_best", ast.Store())],
                            copy.deepcopy(value),
                        ),
                        ast.Assign(
                            [ast.Name("_generator_found", ast.Store())],
                            ast.Constant(True),
                        ),
                    ],
                    [],
                )
            ]
            tail = [
                ast.If(
                    ast.Name("_generator_found", ast.Load()),
                    [ast.Return(ast.Name("_generator_best", ast.Load()))],
                    [],
                ),
                ast.Return(copy.deepcopy(fallback)),
            ]
        for condition in reversed(generator.ifs):
            body = [ast.If(rename.visit(copy.deepcopy(condition)), body, [])]
        helper = ast.parse(
            "def "
            + name
            + "("
            + ", ".join(n + ": " + self.types[n] for n in record["inputs"])
            + ") -> "
            + result
            + ": pass"
        ).body[0]
        helper.body = (
            prefix
            + [
                ast.For(
                    ast.Name(item, ast.Store()), copy.deepcopy(generator.iter), body, []
                )
            ]
            + tail
        )
        self.frontend.functions[name] = ast.fix_missing_locations(helper)
        return ast.Call(
            ast.Name(name, ast.Load()),
            [ast.Name(n, ast.Load()) for n in record["inputs"]],
            [],
        )

    def metadata_accumulate(self, node):
        if not (
            isinstance(node.func, ast.Name)
            and node.func.id == "list"
            and node.func.id not in self.locals
            and self.resolve(node.func) is list
            and len(node.args) == 1
            and not node.keywords
            and isinstance(node.args[0], ast.Call)
        ):
            return None
        call = node.args[0]
        try:
            constructor = self.resolve(call.func)
        except (AttributeError, ValueError):
            return None
        if not (
            constructor is itertools.accumulate
            and len(call.args) == 1
            and len(call.keywords) == 1
            and call.keywords[0].arg == "initial"
            and self.annotation(call.args[0]) == "List[int]"
            and self.annotation(call.keywords[0].value) == "int"
        ):
            return None
        name = "metadata_accumulate_" + str(len(self.frontend.functions))
        self.frontend.functions[name] = ast.parse(
            "def " + name + "(values: List[int], initial: int) -> List[int]:\n"
            "    output = [initial]\n    running = initial\n"
            "    for value in values:\n        running = running + value\n        output.append(running)\n"
            "    return output"
        ).body[0]
        return ast.Call(
            ast.Name(name, ast.Load()),
            [self.visit(call.args[0]), self.visit(call.keywords[0].value)],
            [],
        )

    def metadata_sort(self, node):
        """Preserve stable sorting by an integer metadata key."""
        if not (
            isinstance(node.func, ast.Name)
            and node.func.id == "sorted"
            and node.func.id not in self.locals
            and self.resolve(node.func) is sorted
            and len(node.args) == 1
            and len({key.arg for key in node.keywords}) == len(node.keywords)
            and all(key.arg in {"key", "reverse"} for key in node.keywords)
        ):
            return None
        options = {key.arg: key.value for key in node.keywords}
        key = options.get("key")
        reverse = options.get("reverse", ast.Constant(False))
        values_type = self.annotation(node.args[0])
        if self.annotation(reverse) != "bool":
            return None
        if key is None and values_type == "List[int]":
            capture, capture_type, key_expression = None, None, "value"
        elif (
            isinstance(key, ast.Lambda)
            and len(key.args.args) == 1
            and not key.args.posonlyargs
            and not key.args.kwonlyargs
            and not key.args.defaults
            and key.args.vararg is None
            and key.args.kwarg is None
        ):
            parameter = key.args.args[0].arg
            body = key.body
            if (
                isinstance(body, ast.Subscript)
                and values_type == "List[int]"
                and isinstance(body.value, ast.Name)
                and body.value.id != parameter
                and self.annotation(body.value) == "List[int]"
                and isinstance(body.slice, ast.Name)
                and body.slice.id == parameter
            ):
                capture, capture_type = body.value, "List[int]"
                key_expression = "metadata[value]"
            elif (
                isinstance(body, ast.BinOp)
                and isinstance(body.op, ast.Mod)
                and isinstance(body.left, ast.Name)
                and body.left.id == parameter
                and isinstance(body.right, ast.Attribute)
                and body.right.attr == "ndim"
                and isinstance(body.right.value, ast.Name)
                and body.right.value.id != parameter
                and self.annotation(body.right.value) == "torch.Tensor"
            ):
                capture, capture_type = body.right, "int"
                key_expression = "value % metadata"
            else:
                return None
        else:
            return None
        name = "metadata_sort_" + str(len(self.frontend.functions))
        capture_parameter = f"metadata: {capture_type}, " if capture is not None else ""
        # Compute keys before sorting, as Python does. Strict comparisons retain
        # input order for equal keys in both ascending and descending order.
        self.frontend.functions[name] = ast.parse(
            "def "
            + name
            + f"(values: List[int], {capture_parameter}reverse: bool) -> List[int]:\n"
            "    output = list(values)\n"
            f"    keys = [{key_expression} for value in values]\n"
            "    for index in range(1, len(output)):\n"
            "        value = output[index]\n        key = keys[index]\n"
            "        position = index\n"
            "        while position > 0:\n"
            "            previous = keys[position - 1]\n"
            "            move = key > previous if reverse else key < previous\n"
            "            if not move:\n                break\n"
            "            output[position] = output[position - 1]\n"
            "            keys[position] = previous\n            position -= 1\n"
            "        output[position] = value\n        keys[position] = key\n"
            "    return output"
        ).body[0]
        args = [self.visit(node.args[0])]
        if capture is not None:
            args.append(self.visit(capture))
        args.append(self.visit(reverse))
        return ast.Call(ast.Name(name, ast.Load()), args, [])

    def metadata_comprehension(self, node):
        if len(node.generators) != 1:
            return None
        generator = node.generators[0]
        if not generator.ifs or generator.is_async:
            return None
        iterable = generator.iter
        is_range = (
            isinstance(iterable, ast.Call)
            and isinstance(iterable.func, ast.Name)
            and iterable.func.id == "range"
            and "range" not in self.locals
            and self.resolve(iterable.func) is range
            and 1 <= len(iterable.args) <= 3
            and not iterable.keywords
            and all(self.annotation(arg) == "int" for arg in iterable.args)
        )
        is_enumerate = (
            isinstance(iterable, ast.Call)
            and isinstance(iterable.func, ast.Name)
            and iterable.func.id == "enumerate"
            and "enumerate" not in self.locals
            and self.resolve(iterable.func) is enumerate
            and len(iterable.args) == 1
            and not iterable.keywords
            and self.annotation(iterable.args[0]) == "List[int]"
        )
        target = generator.target
        if (
            is_enumerate
            and isinstance(target, ast.Tuple)
            and len(target.elts) == 2
            and all(isinstance(item, ast.Name) for item in target.elts)
        ):
            names = {item.id for item in target.elts}
            if len(names) != 2:
                return None
        elif isinstance(target, ast.Name) and (
            is_range
            or isinstance(iterable, ast.Name)
            and self.annotation(iterable) == "List[int]"
        ):
            names = {target.id}
        else:
            return None
        if any(isinstance(n, ast.Name) and n.id in names for n in ast.walk(iterable)):
            return None
        allowed = (
            ast.Name,
            ast.Constant,
            ast.Subscript,
            ast.Compare,
            ast.BoolOp,
            ast.UnaryOp,
            ast.BinOp,
            ast.Load,
            ast.cmpop,
            ast.boolop,
            ast.unaryop,
            ast.operator,
        )
        expressions = [node.elt, *generator.ifs]
        if any(
            not isinstance(n, allowed) for value in expressions for n in ast.walk(value)
        ):
            return None
        inputs = sorted(
            {
                n.id
                for value in [iterable, *expressions]
                for n in ast.walk(value)
                if isinstance(n, ast.Name)
                and isinstance(n.ctx, ast.Load)
                and n.id not in names
                and not ((is_range or is_enumerate) and n is iterable.func)
            }
        )
        if any(self.types.get(n) not in {"int", "bool", "List[int]"} for n in inputs):
            return None
        original_types = self.types.copy()
        self.types.update({name: "int" for name in names})
        try:
            if self.annotation(node.elt) != "int":
                return None
        finally:
            self.types = original_types
        name = "metadata_filter_" + str(len(self.frontend.functions))
        output = "_filtered_output"
        while output in inputs or output in names:
            output += "_"
        helper = ast.parse(
            "def "
            + name
            + "("
            + ", ".join(n + ": " + self.types[n] for n in inputs)
            + ") -> List[int]:\n    "
            + output
            + " = torch.jit.annotate(List[int], [])"
        ).body[0]
        body = [
            ast.Expr(
                ast.Call(
                    ast.Attribute(ast.Name(output, ast.Load()), "append", ast.Load()),
                    [copy.deepcopy(node.elt)],
                    [],
                )
            )
        ]
        for condition in reversed(generator.ifs):
            body = [ast.If(copy.deepcopy(condition), body, [])]
        helper.body += [
            ast.For(copy.deepcopy(generator.target), copy.deepcopy(iterable), body, []),
            ast.Return(ast.Name(output, ast.Load())),
        ]
        self.frontend.functions[name] = ast.fix_missing_locations(helper)
        call = ast.Call(
            ast.Name(name, ast.Load()), [ast.Name(n, ast.Load()) for n in inputs], []
        )
        call._type = "List[int]"
        return call

    def source_region(self, node, kind, result):
        digest = hashlib.sha256(
            (
                self.function.__name__ + "\n" + ast.dump(node, include_attributes=False)
            ).encode()
        ).hexdigest()[:16]
        region_name = "_host_" + kind + "_" + digest
        record = next(
            (
                r
                for r in getattr(self.frontend.hosts, "manifest", {})
                .get("modules", {})
                .get(self.function.__module__, {})
                .get("regions", [])
                if r["name"] == region_name and r.get("kind") == kind
            ),
            None,
        )
        if record is None or result is None:
            return None
        allowed = {"bool", "int", "float", "str", "torch.Tensor", "torch.device"}

        def transferable(kind):
            return kind in allowed or bool(
                kind and kind.startswith("List[") and transferable(kind[5:-1])
            )

        if not all(transferable(self.types.get(n)) for n in record["inputs"]):
            return None
        helper = getattr(
            self.frontend.hosts.modules[self.function.__module__], region_name
        )
        slot = self.frontend.launcher.register_foreign(helper, ())
        name = "host_region_" + str(slot)
        code = (
            "def " + name + "(args: List[Any]) -> " + result + ":\n"
            "    value = torch.ops.flagos_source_native.foreign_value("
            + str(slot)
            + ", args, torch.jit.annotate(Dict[str, Any], {}))\n"
        )
        code += (
            "    return None"
            if result == "None"
            else "    assert torch.jit.isinstance(value, "
            + result
            + ")\n    return value"
        )
        self.frontend.functions[name] = ast.parse(code).body[0]
        call = ast.Call(
            ast.Name(name, ast.Load()),
            [
                annotated_list(
                    "Any",
                    [self.visit(ast.Name(n, ast.Load())) for n in record["inputs"]],
                )
            ],
            [],
        )
        if kind == "expression":
            native = self.metadata_generator(node, record, result, call)
            if native is not None:
                return native
        return call

    def inline_variadic_metadata_predicate(self, function, call):
        """Unroll a read-only any/all predicate over known positional names."""
        source = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
        if (
            source.decorator_list
            or not source.args.vararg
            or source.args.args
            or source.args.posonlyargs
            or source.args.kwarg
            or source.args.kwonlyargs
            or call.keywords
            or any(
                not isinstance(value, (ast.Name, ast.Constant)) for value in call.args
            )
            or len(source.body) != 1
            or not isinstance(source.body[0], ast.Return)
        ):
            return None
        reduction = source.body[0].value
        if (
            not isinstance(reduction, ast.Call)
            or not isinstance(reduction.func, ast.Name)
            or reduction.func.id not in ("any", "all")
            or reduction.keywords
            or len(reduction.args) != 1
            or not isinstance(reduction.args[0], ast.GeneratorExp)
        ):
            return None
        expression = reduction.args[0]
        if (
            function.__globals__.get(
                reduction.func.id, getattr(builtins, reduction.func.id)
            )
            is not getattr(builtins, reduction.func.id)
            or function.__globals__.get("isinstance", isinstance) is not isinstance
        ):
            return None
        if len(expression.generators) != 1:
            return None
        generator = expression.generators[0]
        if (
            generator.ifs
            or generator.is_async
            or not isinstance(generator.target, ast.Name)
            or not isinstance(generator.iter, ast.Name)
            or generator.iter.id != source.args.vararg.arg
        ):
            return None
        target = generator.target.id
        parents = {
            child: parent
            for parent in ast.walk(expression.elt)
            for child in ast.iter_child_nodes(parent)
        }
        for item in ast.walk(expression.elt):
            if isinstance(item, ast.Call) and (
                not isinstance(item.func, ast.Name) or item.func.id != "isinstance"
            ):
                return None
            if isinstance(item, ast.Name):
                if item.id == target:
                    parent = parents.get(item)
                    if not (
                        isinstance(parent, ast.Attribute)
                        and parent.attr in ("dtype", "ndim")
                        or isinstance(parent, ast.Call)
                        and isinstance(parent.func, ast.Name)
                        and parent.func.id == "isinstance"
                    ):
                        return None
                elif function.__globals__.get(
                    item.id, getattr(builtins, item.id, None)
                ) is not self.globals.get(item.id, getattr(builtins, item.id, None)):
                    return None
        values = []
        for argument in call.args:

            class Bind(ast.NodeTransformer):
                def visit_Name(inner, value):
                    return copy.deepcopy(argument) if value.id == target else value

            values.append(Bind().visit(copy.deepcopy(expression.elt)))
        if not values:
            return ast.Constant(reduction.func.id == "all")
        return (
            values[0]
            if len(values) == 1
            else ast.BoolOp(
                ast.Or() if reduction.func.id == "any" else ast.And(), values
            )
        )

    def visit_Call(self, node):
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "_index_copy_func"
            and self.function.__module__ == "flag_gems.ops.index_copy_"
            and self.function.__name__ == "index_copy_"
            and getattr(self.frontend.hosts, "manifest", {})
            .get("backend", {})
            .get("vendor")
            == "metax"
        ):
            # Both compiled entries require rank four before calling this host.
            hosts = self.frontend.hosts
            module = hosts.index_copy_ranks.get("4")
            if module is not None:
                wrapper = hosts.originals[module]._index_copy_wrapper
                types = {
                    name: "torch.Tensor" if index < 3 else "int"
                    for index, name in enumerate(inspect.signature(wrapper).parameters)
                }
                target = self.frontend.transform(
                    wrapper, types, return_hint="torch.Tensor"
                )
                return ast.Call(
                    ast.Name(target, ast.Load()),
                    [self.visit(arg) for arg in node.args],
                    [],
                )
        ordered = self.metadata_sort(node)
        if ordered is not None:
            return ordered
        accumulated = self.metadata_accumulate(node)
        if accumulated is not None:
            return accumulated
        buffer = self.tensor_buffer(node)
        if buffer is not None:
            result = self.visit(buffer)
            result._type = "torch.Tensor"
            return result
        if (
            isinstance(node.func, ast.Call)
            and isinstance(node.func.func, ast.Attribute)
            and node.func.func.attr == "instantiate"
        ):
            owner = self.resolve(node.func.func.value)
            if type(owner).__name__ == "PointwiseDynamicFunction":
                output_names = {
                    "out" + str(i) for i in range(owner.fx.num_output_tensors())
                }
                if (
                    len(node.func.args) != 1
                    or node.func.keywords
                    or {key.arg for key in node.keywords} != output_names
                ):
                    raise NotImplementedError("unsupported inline pointwise arguments")
                slot = self.frontend.launcher.register_pointwise(
                    self.frontend.hosts.resolve(owner)
                )
                outputs = {key.arg: key.value for key in node.keywords}
                return ast.Call(
                    ast.parse("torch.ops.flagos_source_native.pointwise_launch")
                    .body[0]
                    .value,
                    [
                        ast.Constant(slot),
                        self.visit(node.func.args[0]),
                        annotated_list("Any", [self.visit(a) for a in node.args]),
                        annotated_list(
                            "torch.Tensor",
                            [
                                self.visit(outputs["out" + str(i)])
                                for i in range(owner.fx.num_output_tensors())
                            ],
                        ),
                    ],
                    [],
                )
        label = ast.unparse(node.func)
        if getattr(node, "_as_predicate", False) and self.annotation(node) == "number":
            return ast.copy_location(
                ast.Call(
                    ast.parse(
                        "torch.ops.flagos_script_host.scalar_truth", mode="eval"
                    ).body,
                    [self.generic_visit(node)],
                    [],
                ),
                node,
            )
        if (
            label in {"builtins.min", "builtins.max"}
            and not node.keywords
            and self.resolve(node.func.value) is builtins
        ):
            arguments = [self.visit(arg) for arg in node.args]
            if len(arguments) > 2:
                arguments = [ast.List(arguments, ast.Load())]
            # Resolve the qualified builtin before lowering. The source module
            # itself can export an operator named max or min.
            return ast.Call(ast.Name(node.func.attr, ast.Load()), arguments, [])
        if (
            label in {"get_sm_count", "get_device_capability", "get_l2_cache_size"}
            and not node.args
            and not node.keywords
        ):
            import torch

            device_info = sys.modules.get("flag_gems.utils.device_info")
            original = getattr(device_info, label, None)
            queries = (
                ("compute_capability_major", "compute_capability_minor")
                if label == "get_device_capability"
                else (label,)
            )
            if (
                original is not None
                and self.resolve(node.func) is original
                and all(hasattr(torch.ops.flagos_source_native, q) for q in queries)
            ):
                calls = []
                for name in queries:
                    call = ast.parse(
                        f"torch.ops.flagos_source_native.{name}()", mode="eval"
                    ).body
                    call._type = "int"
                    calls.append(call)
                expression = (
                    calls[0] if len(calls) == 1 else ast.Tuple(calls, ast.Load())
                )
                return ast.copy_location(expression, node)
        if (
            label == "mask.item"
            and not node.args
            and not node.keywords
            and self.function.__module__.removeprefix("flag_gems.runtime.backend.")
            == "_ascend.ops.masked_fill"
        ):
            return ast.copy_location(
                ast.parse("mask.is_nonzero()", mode="eval").body, node
            )
        if len(node.args) == 1 and not node.keywords:
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "view"
                and self.annotation(node.func.value) == "torch.Tensor"
                and self.annotation(node.args[0]) == "torch.dtype"
            ):
                # TorchScript otherwise interprets the dtype enum as a shape.
                call = ast.Call(
                    ast.parse(
                        "torch.ops.flagos_source_native.view_dtype", mode="eval"
                    ).body,
                    [self.visit(node.func.value), self.visit(node.args[0])],
                    [],
                )
                call._type = "torch.Tensor"
                return ast.copy_location(call, node)
            if label == "torch.is_tensor":
                kind = self.annotation(node.args[0])
                if kind in {"torch.Tensor", "bool", "int", "float", "str", "None"}:
                    return ast.Constant(kind == "torch.Tensor")
            if label == "torch.device":
                if self.is_flagos_device_name(node.args[0]):
                    return ast.copy_location(
                        ast.parse(
                            "torch.ops.flagos_source_native.factory_device()",
                            mode="eval",
                        ).body,
                        node,
                    )
                if self.annotation(node.args[0]) == "torch.device":
                    return self.visit(node.args[0])
        if (
            label == "torch.empty"
            and self.function.__module__ == "flag_gems.ops.mul"
            and self.function.__name__ == "_real_output"
            and len(node.args) == 1
            and self.types.get("a_t") == "torch.Tensor"
            and any(
                keyword.arg == "device" and ast.unparse(keyword.value) == "a_t.device"
                for keyword in node.keywords
            )
        ):
            # This allocator already receives a typed Device. Use its ATen
            # entry even when the compatibility wrapper is installed later.
            node.func = ast.parse("torch.ops.aten.empty", mode="eval").body
            return self.generic_visit(node)
        if label == "torch.empty" and node.args:
            factory = self.resolve(node.func)
            if (
                getattr(factory, "__module__", None)
                == "torch_fl.compat.flaggems.device"
                and getattr(factory, "__qualname__", "")
                == "_install_musa_flaggems_compat.<locals>._musa_empty"
            ):
                for keyword in node.keywords:
                    if keyword.arg != "device":
                        continue
                    kind = self.annotation(keyword.value)
                    if kind == "str" and isinstance(
                        keyword.value, (ast.Name, ast.Constant)
                    ):
                        # Match the shim's prefix translation for the published
                        # batched matrix provider's literal vendor device.
                        value = ast.unparse(keyword.value)
                        keyword.value = ast.parse(
                            f'torch.device("flagos" + {value}[4:] '
                            f'if {value} == "musa" or {value}.startswith("musa:") '
                            f"else {value})",
                            mode="eval",
                        ).body
                        kind = "torch.device"
                    if kind in {"torch.device", "Optional[torch.device]"}:
                        if len(node.args) > 1:
                            if any(self.annotation(arg) != "int" for arg in node.args):
                                break
                            node.args = [ast.List(node.args, ast.Load())]
                        node.func = ast.parse("torch.ops.aten.empty", mode="eval").body
                        return self.generic_visit(node)
        call = self.source_region(node, "expression", self.annotation(node))
        if call is not None:
            return call
        if (
            self.function is self.frontend.guarded_function
            and self.frontend.guarded_input_dtypes
            and self.frontend.guarded_input_dtypes <= {"Bool", "Float", "BFloat16"}
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "is_complex"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in self.tensor_inputs
            and not self.assignments[node.func.value.id]
            and not node.args
            and not node.keywords
        ):
            return ast.Constant(False)
        if isinstance(node.func, ast.Name) and node.func.id in self.local_functions:
            definition = self.local_functions[node.func.id]
            parameters = [argument.arg for argument in definition.args.args]
            kinds = {
                p: self.annotation(value) for p, value in zip(parameters, node.args)
            }
            kinds.update({k.arg: self.annotation(k.value) for k in node.keywords})
            if any(kind is None for kind in kinds.values()):
                raise NotImplementedError("untyped local helper argument")
            name = self.frontend.transform(
                self.function,
                kinds,
                definition=definition,
            )
            return ast.Call(
                ast.Name(name, ast.Load()),
                [],
                [
                    ast.keyword(p, self.visit(value))
                    for p, value in zip(parameters, node.args)
                ]
                + [ast.keyword(k.arg, self.visit(k.value)) for k in node.keywords],
            )
        try:
            function = self.resolve(node.func)
            if (
                self.function.__module__ == "flag_gems.ops.cumsum"
                and label == "get_num_sms"
                and len(node.args) == 1
                and not node.keywords
                and getattr(function, "__module__", None) == self.function.__module__
            ):
                # The published cache reads device properties for long scans.
                # Bind that metadata lookup separately from the kernel slots.
                slot = self.frontend.launcher.register_foreign(
                    self.frontend.hosts.resolve(function), ()
                )
                name = f"host_scan_processors_{slot}"
                self.frontend.functions[name] = ast.parse(
                    f"""
def {name}(device: Optional[int]) -> int:
    value = torch.ops.flagos_source_native.foreign_value(
        {slot}, torch.jit.annotate(List[Any], [device]),
        torch.jit.annotate(Dict[str, Any], {{}})
    )
    assert torch.jit.isinstance(value, int)
    return value
"""
                ).body[0]
                return ast.Call(
                    ast.Name(name, ast.Load()), [self.visit(node.args[0])], []
                )
            if (
                inspect.isfunction(function)
                and function.__module__ in self.frontend.hosts.originals
            ):
                values = [ast.literal_eval(v) for v in node.args]
                options = {
                    k.arg: ast.literal_eval(k.value)
                    for k in node.keywords
                    if k.arg is not None
                }
                if len(options) == len(node.keywords):
                    result = self.frontend.constants.call(function, values, options)
                    if result is None or type(result) in (bool, int, float, str):
                        return ast.Constant(result)
        except (Exception,):
            pass
        if (
            label in ("getattr", "hasattr")
            and label not in self.locals
            and (
                self.globals.get(label, getattr(builtins, label))
                is getattr(builtins, label)
            )
        ):
            try:
                value = self.frontend.constants.expression(
                    node, self.objects, self.globals
                )
            except (NotConstant, AttributeError, TypeError):
                raise NotImplementedError("dynamic metadata attribute query") from None
            if value is None or type(value) in (bool, int, float, str):
                return ast.Constant(value)
            raise NotImplementedError("escaping metadata API reference")
        if label == "torch.are_deterministic_algorithms_enabled":
            return ast.Call(
                ast.parse("torch.ops.flagos_script_host.deterministic").body[0].value,
                [],
                [],
            )
        if label == "torch.get_default_dtype" and not (node.args or node.keywords):
            return ast.parse(
                "torch.ops.flagos_source_native.default_dtype()", mode="eval"
            ).body
        if (
            label == "math.prod"
            and len(node.args) == 1
            and not node.keywords
            and self.annotation(node.args[0]) == "List[int]"
        ):
            return ast.Call(
                ast.parse(
                    "torch.ops.flagos_source_native.shape_product", mode="eval"
                ).body,
                [self.visit(node.args[0])],
                [],
            )

        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "data_ptr"
            and self.annotation(node.func.value) == "torch.Tensor"
        ):
            return ast.Call(
                ast.parse("torch.ops.flagos_script_host.data_ptr").body[0].value,
                [self.visit(node.func.value)],
                [],
            )
        if isinstance(node.func, ast.Attribute) and node.func.attr == "bit_length":
            return ast.Call(
                ast.Name("_bit_length", ast.Load()), [self.visit(node.func.value)], []
            )
        if label in ("min", "max"):
            concrete = {self.annotation(a) for a in node.args} - {None}
            if len(concrete) == 1:
                for a in node.args:
                    if isinstance(a, (ast.Call, ast.Attribute)):
                        a._return_hint = next(iter(concrete))
        if label == "triton.next_power_of_2":
            return ast.Call(
                ast.Name("_next_power_of_2", ast.Load()),
                [self.visit(a) for a in node.args],
                [],
            )
        if (
            label == "torch.tensor"
            and len(node.args) == 1
            and self.annotation(node.args[0]) == "number"
            and all(kw.arg in {"dtype", "device"} for kw in node.keywords)
            and any(
                kw.arg == "dtype" and self.annotation(kw.value) == "torch.dtype"
                for kw in node.keywords
            )
        ):
            # The scripted tensor(float) factory narrows a runtime Scalar.
            node.func = ast.parse("torch.scalar_tensor", mode="eval").body
        if (
            label == "torch.tensor"
            and node.args
            and isinstance(node.args[0], ast.List)
            and not node.args[0].elts
        ):
            node.args[0] = annotated_list("float", [])
        if label == "sorted" and node.keywords:
            raise NotImplementedError("sorted with key")
        if label == "triton.cdiv":
            return self.visit(GridCapture([]).visit(node))
        if label in ("functools.reduce", "reduce"):
            reducer = node.args[0]
            multiply = ast.unparse(reducer) == "operator.mul"
            if (
                isinstance(reducer, ast.Lambda)
                and len(reducer.args.args) == 2
                and isinstance(reducer.body, ast.BinOp)
                and isinstance(reducer.body.op, ast.Mult)
            ):
                multiply = (
                    isinstance(reducer.body.left, ast.Name)
                    and isinstance(reducer.body.right, ast.Name)
                    and [reducer.body.left.id, reducer.body.right.id]
                    == [a.arg for a in reducer.args.args]
                )
            if multiply:
                return ast.Call(
                    ast.Name("_reduce_mul", ast.Load()),
                    [self.visit(n) for n in node.args[1:]],
                    [],
                )
        if label == "str" and self.annotation(node.args[0]) == "torch.dtype":
            return ast.Call(
                ast.parse("torch.ops.flagos_source_native.dtype_str").body[0].value,
                [self.visit(node.args[0])],
                [],
            )
        if isinstance(node.func, ast.Subscript):
            original_kernel = self.resolve(node.func.value)
            if original_kernel is None:
                raise NotImplementedError(
                    "dynamic kernel " + ast.unparse(node.func.value)
                )
            kernel = self.frontend.hosts.resolve(original_kernel)
            slot = self.frontend.launcher.register_script_kernel(kernel)
            grid = self.grids.get(ast.unparse(node.func.slice), node.func.slice)
            params = getattr(kernel, "params", ())
            constexpr = {p.name for p in params if p.is_constexpr}
            args = annotated_list(
                "Any",
                [
                    self.kernel_value(
                        a, constexpr=i < len(params) and params[i].is_constexpr
                    )
                    for i, a in enumerate(node.args)
                ],
            )
            kwargs = annotated_dict(
                [
                    (k.arg, self.kernel_value(k.value, constexpr=k.arg in constexpr))
                    for k in node.keywords
                ]
            )
            if isinstance(grid, ast.Tuple):
                return ast.Call(
                    ast.parse("torch.ops.flagos_source_native.launch").body[0].value,
                    [
                        ast.Constant(slot),
                        args,
                        kwargs,
                        ast.List([self.visit(a) for a in grid.elts], ast.Load()),
                    ],
                    [],
                )
            if not isinstance(grid, ast.Lambda):
                raise NotImplementedError("grid " + ast.unparse(grid))
            index = len(self.frontend.grids)
            captures = sorted(
                {n.id for n in ast.walk(grid.body) if isinstance(n, ast.Name)}
                - {a.arg for a in grid.args.args}
                - {"triton", "min", "max", "int", "len"}
            )
            body = GridCapture(captures, grid.args.args[0].arg).visit(
                copy.deepcopy(grid.body)
            )
            if isinstance(body, ast.Tuple):
                body = ast.List(body.elts, ast.Load())
            self.frontend.grids.append(
                "def grid_"
                + str(index)
                + "(meta: Dict[str, int], captures: List[int]) -> List[int]:\n    return "
                + ast.unparse(ast.fix_missing_locations(body))
            )
            native_id = len(self.frontend.kernel_slots)
            self.frontend.kernel_slots.append(slot)
            return ast.Call(
                ast.parse("torch.ops.flagos_script_host.launch").body[0].value,
                [
                    ast.Constant(native_id),
                    args,
                    kwargs,
                    ast.Constant(index),
                    ast.List(
                        [self.visit(ast.Name(n, ast.Load())) for n in captures],
                        ast.Load(),
                    ),
                ],
                [],
            )
        if isinstance(node.func, ast.Attribute) and node.func.attr == "from_tensor":
            try:
                owner = self.resolve(node.func.value)
            except (ValueError, AttributeError):
                owner = None
            if (
                isinstance(owner, type)
                and owner.__module__ == "triton.tools.tensor_descriptor"
                and owner.__name__ == "TensorDescriptor"
            ):
                function = getattr(owner, "from_tensor")
                parameters = list(inspect.signature(function).parameters)
                kinds = {p: self.annotation(v) for p, v in zip(parameters, node.args)}
                kinds.update({k.arg: self.annotation(k.value) for k in node.keywords})
                target = self.frontend.transform(
                    function, {k: v for k, v in kinds.items() if v}, return_hint="Any"
                )
                return ast.Call(
                    ast.Name(target, ast.Load()),
                    [],
                    [
                        ast.keyword(p, self.visit(v))
                        for p, v in zip(parameters, node.args)
                    ]
                    + [ast.keyword(k.arg, self.visit(k.value)) for k in node.keywords],
                )
        try:
            constructor = self.resolve(node.func)
        except (ValueError, AttributeError):
            constructor = None
        if (
            isinstance(constructor, type)
            and constructor.__module__ == "triton.tools.tensor_descriptor"
            and constructor.__name__ == "TensorDescriptor"
        ):
            name = self.frontend.descriptor_constructor(constructor)
            return ast.Call(
                ast.Name(name, ast.Load()),
                [self.visit(v) for v in node.args],
                [ast.keyword(k.arg, self.visit(k.value)) for k in node.keywords],
            )
        if label == "isinstance":
            annotation = self.annotation(node.args[0])
            if annotation and (
                annotation.startswith("List[")
                or annotation.startswith("Optional[List[")
            ):
                alternatives = (
                    node.args[1].elts
                    if isinstance(node.args[1], ast.Tuple)
                    else [node.args[1]]
                )
                targets = [self.resolve(t) for t in alternatives]
                if all(
                    t in (int, float, bool, str, tuple)
                    or getattr(t, "__name__", None) == "Tensor"
                    for t in targets
                ):
                    return ast.Constant(False)
            if annotation in ("torch.Tensor", "int", "float", "bool", "str"):
                declared = self.resolve(ast.parse(annotation).body[0].value)
                alternatives = (
                    node.args[1].elts
                    if isinstance(node.args[1], ast.Tuple)
                    else [node.args[1]]
                )
                return ast.Constant(
                    any(issubclass(declared, self.resolve(t)) for t in alternatives)
                )
        if label in ("tuple", "torch.Size"):
            value = self.visit(node.args[0])
            value._container = "tuple"
            return value
        if label == "torch._C._is_alias_of":
            node.func = (
                ast.parse("torch.ops.flagos_source_native.is_alias").body[0].value
            )
            return self.generic_visit(node)
        if label == "torch.broadcast_shapes":
            return ast.Call(
                ast.parse("torch.ops.flagos_source_native.broadcast_shapes")
                .body[0]
                .value,
                [annotated_list("List[int]", [self.visit(a) for a in node.args])],
                [],
            )
        if isinstance(node.func, ast.Name) and node.func.id in self.overloads:
            slot, rank, count = self.overloads[node.func.id]
            kwargs = {k.arg: k.value for k in node.keywords}
            return ast.Call(
                ast.parse("torch.ops.flagos_source_native.pointwise_launch")
                .body[0]
                .value,
                [
                    ast.Constant(slot),
                    ast.Name(rank, ast.Load()),
                    annotated_list("Any", [self.visit(a) for a in node.args]),
                    annotated_list(
                        "torch.Tensor",
                        [self.visit(kwargs["out" + str(i)]) for i in range(count)],
                    ),
                ],
                [],
            )
        if isinstance(node.func, ast.Attribute) and node.func.attr == "redispatch":
            function = self.resolve(node.func)
            prefix = []
            remaining = []
            for item in node.args:
                if (
                    not remaining
                    and isinstance(item, ast.Name)
                    and item.id not in self.locals
                ):
                    prefix.append(self.resolve(item))
                else:
                    remaining.append(self.visit(item))
            slot = self.frontend.launcher.register_foreign(function, tuple(prefix))
            return ast.Call(
                ast.parse("torch.ops.flagos_source_native.foreign_tensor")
                .body[0]
                .value,
                [
                    ast.Constant(slot),
                    annotated_list("Any", remaining),
                    annotated_dict(
                        [(k.arg, self.visit(k.value)) for k in node.keywords]
                    ),
                ],
                [],
            )
        if isinstance(node.func, ast.Name) and node.func.id in self.globals:
            function = self.globals[node.func.id]
            if type(function).__name__ == "PointwiseDynamicFunction":
                resolved = self.frontend.hosts.resolve(function)
                if not hasattr(function, "_call_real_impl") and not hasattr(
                    resolved, "_native_pointwise_module"
                ):
                    raise NotImplementedError(
                        "vendor pointwise schedule retains compiled object semantics"
                    )
                slot = self.frontend.launcher.register_pointwise(resolved)
                call = ast.Call(
                    ast.parse("torch.ops.flagos_source_native.pointwise_apply")
                    .body[0]
                    .value,
                    [
                        ast.Constant(slot),
                        annotated_list("Any", [self.visit(a) for a in node.args]),
                        annotated_dict(
                            [(k.arg, self.visit(k.value)) for k in node.keywords]
                        ),
                    ],
                    [],
                )
                if function.fx.num_output_tensors() != 1:
                    raise NotImplementedError("multiple pointwise outputs")
                result = ast.Subscript(call, ast.Constant(0), ast.Load())
                result._type = "torch.Tensor"
                return result
            if (
                inspect.isfunction(function)
                and function.__module__ in self.frontend.hosts.originals
            ):
                if any(
                    parameter.kind == inspect.Parameter.VAR_POSITIONAL
                    for parameter in inspect.signature(function).parameters.values()
                ):
                    predicate = self.inline_variadic_metadata_predicate(function, node)
                    if predicate is None:
                        raise NotImplementedError(
                            "variadic helper requires compiled object semantics"
                        )
                    return self.visit(predicate)
                parameters = list(inspect.signature(function).parameters)
                types = {p: self.annotation(a) for p, a in zip(parameters, node.args)}
                types.update({k.arg: self.annotation(k.value) for k in node.keywords})
                containers = {
                    p: self.container(a) for p, a in zip(parameters, node.args)
                }
                containers.update(
                    {k.arg: self.container(k.value) for k in node.keywords}
                )
                node.func = ast.Name(
                    self.frontend.transform(
                        function,
                        {k: v for k, v in types.items() if v},
                        return_hint=getattr(node, "_return_hint", None),
                        argument_containers=containers,
                    ),
                    ast.Load(),
                )
                node.keywords = [
                    ast.keyword(p, a) for p, a in zip(parameters, node.args)
                ] + node.keywords
                node.args = []
        return self.generic_visit(node)


class GridCapture(ast.NodeTransformer):
    def __init__(self, names, meta="meta"):
        self.names = names
        self.meta = meta

    def visit_Name(self, node):
        if node.id == self.meta:
            return ast.Name("meta", ast.Load())
        if node.id in self.names:
            return ast.Subscript(
                ast.Name("captures", ast.Load()),
                ast.Constant(self.names.index(node.id)),
                ast.Load(),
            )
        return node

    def visit_Call(self, node):
        if ast.unparse(node.func) == "triton.cdiv":
            a, b = map(self.visit, node.args)
            return ast.BinOp(
                ast.BinOp(ast.BinOp(a, ast.Add(), b), ast.Sub(), ast.Constant(1)),
                ast.FloorDiv(),
                copy.deepcopy(b),
            )
        return self.generic_visit(node)
