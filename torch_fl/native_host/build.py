# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Build-time source compilation experiment; never imported by the runtime."""

import argparse
import ast
import copy
import dataclasses
from enum import Enum
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import symtable
import sys
import types
import textwrap


def module_name(name):
    return "m_" + hashlib.sha256(name.encode()).hexdigest()[:16]


def function_identity(function):
    code = function.__code__
    return f"{function.__module__}:{function.__qualname__}:{Path(code.co_filename).name}:{code.co_firstlineno}"


def write_changed(path, text):
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def metadata_regions(definition):
    """Export straight-line exception regions without changing their semantics."""
    regions = []
    if not isinstance(definition, ast.FunctionDef):
        return regions

    def scope_nodes(node):
        yield node
        for child in ast.iter_child_nodes(node):
            if isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
            ):
                yield child
            else:
                yield from scope_nodes(child)

    nodes = list(scope_nodes(definition))
    locals_ = {
        node.id
        for node in nodes
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    locals_.update(
        argument.arg
        for argument in ast.walk(definition.args)
        if isinstance(argument, ast.arg)
    )
    locals_.update(
        node.name for node in nodes if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    )
    for region in nodes:
        if not isinstance(region, ast.Try) or region.orelse or region.finalbody:
            continue
        if not all(isinstance(statement, ast.Assign) for statement in region.body):
            continue
        if any(
            isinstance(
                node,
                (
                    ast.ListComp,
                    ast.SetComp,
                    ast.DictComp,
                    ast.GeneratorExp,
                    ast.Lambda,
                    ast.NamedExpr,
                ),
            )
            for node in ast.walk(region)
        ):
            continue
        if not all(
            len(handler.body) == 1 and isinstance(handler.body[0], ast.Raise)
            for handler in region.handlers
        ):
            continue
        written = set()
        inputs = set()
        for statement in region.body:
            inputs.update(
                node.id
                for node in ast.walk(statement.value)
                if isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and node.id in locals_
                and node.id not in written
            )
            written.update(
                node.id
                for target in statement.targets
                for node in ast.walk(target)
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
            )
        if not written:
            continue
        handler_reads = {
            node.id
            for handler in region.handlers
            for node in ast.walk(handler)
            if isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in locals_
        }
        if not handler_reads.issubset(inputs):
            continue
        digest = hashlib.sha256(
            (
                definition.name + "\n" + ast.dump(region, include_attributes=False)
            ).encode()
        ).hexdigest()[:16]
        name = "_host_region_" + digest
        inputs, outputs = sorted(inputs), sorted(written)
        function = ast.parse(f"def {name}({', '.join(inputs)}): pass").body[0]
        result = [ast.Name(output, ast.Load()) for output in outputs]
        function.body = [
            copy.deepcopy(region),
            ast.Return(
                result[0] if len(result) == 1 else ast.Tuple(result, ast.Load())
            ),
        ]
        regions.append((function, {"name": name, "inputs": inputs, "outputs": outputs}))
    return regions


def expression_regions(definition):
    """Compile iterator consumers intact, including lazy filters and exceptions."""
    if not isinstance(definition, ast.FunctionDef):
        return []
    locals_ = {
        node.id
        for node in ast.walk(definition)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    } | {a.arg for a in ast.walk(definition.args) if isinstance(a, ast.arg)}
    regions = []
    for node in ast.walk(definition):
        if not isinstance(node, ast.Call):
            continue
        generator = any(isinstance(a, ast.GeneratorExp) for a in node.args)
        materialized = (
            ast.unparse(node.func) == "list"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Call)
            and ast.unparse(node.args[0].func) == "itertools.accumulate"
        )
        if not (generator or materialized) or any(
            isinstance(n, (ast.Lambda, ast.NamedExpr, ast.Await, ast.Yield))
            or isinstance(n, ast.comprehension)
            and n.is_async
            for n in ast.walk(node)
        ):
            continue
        # Python's symbol table respects comprehension scopes, including the
        # first iterable being evaluated outside the generator's local scope.
        table = symtable.symtable(
            "def _expression():\n    return " + ast.unparse(node), "<host>", "exec"
        ).get_children()[0]

        def referenced(scope):
            result = {
                s.get_name()
                for s in scope.get_symbols()
                if s.is_referenced() and s.is_global()
            }
            for child in scope.get_children():
                result.update(referenced(child))
            return result

        inputs = sorted(referenced(table) & locals_)
        digest = hashlib.sha256(
            (definition.name + "\n" + ast.dump(node, include_attributes=False)).encode()
        ).hexdigest()[:16]
        name = "_host_expression_" + digest
        helper = ast.parse(f"def {name}({', '.join(inputs)}): pass").body[0]
        helper.body = [ast.Return(copy.deepcopy(node))]
        regions.append(
            (
                helper,
                {"name": name, "inputs": inputs, "outputs": [], "kind": "expression"},
            )
        )
    return regions


def object_loop_regions(definition):
    """Export terminal straight-line loops whose local bindings do not escape."""
    if not isinstance(definition, ast.FunctionDef):
        return []
    locals_ = {
        n.id
        for n in ast.walk(definition)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    } | {a.arg for a in ast.walk(definition.args) if isinstance(a, ast.arg)}
    regions = []
    for index, node in enumerate(definition.body):
        if (
            not isinstance(node, ast.For)
            or node.orelse
            or not all(isinstance(s, (ast.Assign, ast.Expr)) for s in node.body)
        ):
            continue
        if any(
            isinstance(n, (ast.NamedExpr, ast.Lambda, ast.Yield, ast.Await))
            or isinstance(n, ast.Call)
            and ast.unparse(n.func) in {"locals", "globals", "vars", "eval", "exec"}
            for n in ast.walk(node)
        ):
            continue
        written = {n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)}
        inputs = {
            n.id for n in ast.walk(node.iter) if isinstance(n, ast.Name)
        } & locals_
        for statement in node.body:
            value = statement.value
            inputs.update(
                n.id
                for n in ast.walk(value)
                if isinstance(n, ast.Name)
                and isinstance(n.ctx, ast.Load)
                and n.id in locals_
                and n.id not in written
            )
            if isinstance(statement, ast.Assign):
                if not all(isinstance(t, ast.Name) for t in statement.targets):
                    break
                written.update(t.id for t in statement.targets)
        else:
            later = {
                n.id
                for statement in definition.body[index + 1 :]
                for n in ast.walk(statement)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            }
            if written & later:
                continue
            inputs = sorted(inputs)
            digest = hashlib.sha256(
                (
                    definition.name + "\n" + ast.dump(node, include_attributes=False)
                ).encode()
            ).hexdigest()[:16]
            name = "_host_object_loop_" + digest
            helper = ast.parse(f"def {name}({', '.join(inputs)}): pass").body[0]
            helper.body = [copy.deepcopy(node)]
            regions.append(
                (
                    helper,
                    {
                        "name": name,
                        "inputs": inputs,
                        "outputs": [],
                        "kind": "object_loop",
                    },
                )
            )
    return regions


def continuation_regions(definition):
    """Keep guarded prefixes native while an exception-bearing tail stays Python."""
    if not isinstance(definition, ast.FunctionDef):
        return []
    nodes = list(ast.walk(definition))
    scoped = (
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.Lambda,
        ast.Global,
        ast.Nonlocal,
        ast.ListComp,
        ast.SetComp,
        ast.DictComp,
        ast.GeneratorExp,
        ast.NamedExpr,
        ast.Delete,
        ast.Match,
        ast.Yield,
        ast.YieldFrom,
        ast.Await,
    )
    if any(isinstance(n, scoped) for n in nodes) or any(
        isinstance(n, ast.FunctionDef) and n is not definition for n in nodes
    ):
        return []
    if any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id in {"locals", "globals", "vars", "eval", "exec", "dir"}
        for n in nodes
    ):
        return []

    def written(items):
        result = set()
        for item in items:
            for node in ast.walk(item):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    result.add(node.id)
                elif isinstance(node, ast.alias):
                    result.add(node.asname or node.name.split(".")[0])
                elif isinstance(node, ast.ExceptHandler) and node.name:
                    result.add(node.name)
        return result

    arguments = {a.arg for a in ast.walk(definition.args) if isinstance(a, ast.arg)}
    # A small existing region can keep the remainder native. Do not replace it
    # with a coarser continuation that moves all subsequent launches to Cython.
    metadata = {
        ast.dump(helper.body[0], include_attributes=False)
        for helper, _ in metadata_regions(definition)
    }
    known = set(arguments)
    prefix_writes = set()
    guarded = False
    regions = []
    for index, statement in enumerate(definition.body):
        if (
            isinstance(statement, ast.Try)
            and guarded
            and ast.dump(statement, include_attributes=False) not in metadata
        ):
            tail = ast.Module(body=definition.body[index:], type_ignores=[])
            reads = {
                n.id
                for n in ast.walk(tail)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            }
            # Passing a conditionally bound local eagerly could introduce an
            # UnboundLocalError on a path that never reads it in the original.
            if reads & (prefix_writes - known):
                return regions
            inputs = sorted(reads & known)
            digest = hashlib.sha256(
                (
                    definition.name + "\n" + ast.dump(tail, include_attributes=False)
                ).encode()
            ).hexdigest()[:16]
            name = "_host_continuation_" + digest
            helper = ast.parse(f"def {name}({', '.join(inputs)}): pass").body[0]
            helper.body = copy.deepcopy(tail.body)
            regions.append(
                (
                    helper,
                    {
                        "name": name,
                        "inputs": inputs,
                        "outputs": [],
                        "kind": "continuation",
                    },
                )
            )
        prefix_writes.update(written([statement]))
        if isinstance(statement, ast.Assign):
            known.update(written(statement.targets))
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            known.update(written([statement.target]))
        elif isinstance(statement, (ast.Import, ast.ImportFrom)):
            known.update(written([statement]))
        if isinstance(statement, ast.If) and any(
            isinstance(n, ast.Return) for n in ast.walk(statement)
        ):
            guarded = True
    return regions


def closure_regions(definition):
    """Export local callbacks handed directly to a consumer, with live captures."""
    if not isinstance(definition, ast.FunctionDef):
        return []

    def outer_nodes(node):
        yield node
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            yield from outer_nodes(child)

    outer = list(outer_nodes(definition))
    locals_ = {
        n.id for n in outer if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    locals_.update(a.arg for a in ast.walk(definition.args) if isinstance(a, ast.arg))
    regions = []
    for parent in outer:
        for _, statements in ast.iter_fields(parent):
            if not isinstance(statements, list):
                continue
            for first, second in zip(statements, statements[1:]):
                if not isinstance(first, ast.FunctionDef) or not isinstance(
                    second, ast.Expr
                ):
                    continue
                if not isinstance(second.value, ast.Call):
                    continue
                uses = [
                    n
                    for n in ast.walk(second)
                    if isinstance(n, ast.Name) and n.id == first.name
                ]
                outside_uses = [
                    n for n in outer if isinstance(n, ast.Name) and n.id == first.name
                ]
                if len(uses) != 1 or outside_uses != uses:
                    continue
                scoped = (
                    ast.Nonlocal,
                    ast.Global,
                    ast.Lambda,
                    ast.ListComp,
                    ast.SetComp,
                    ast.DictComp,
                    ast.GeneratorExp,
                    ast.ClassDef,
                )
                if any(isinstance(n, scoped) for n in ast.walk(first)) or any(
                    isinstance(n, ast.FunctionDef) and n is not first
                    for n in ast.walk(first)
                ):
                    continue
                bound = {first.name}
                bound.update(
                    a.arg for a in ast.walk(first.args) if isinstance(a, ast.arg)
                )
                bound.update(
                    n.id
                    for n in ast.walk(first)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                )
                block = ast.Module(body=[first, second], type_ignores=[])

                def reads(node):
                    return {
                        n.id
                        for n in ast.walk(node)
                        if isinstance(n, ast.Name)
                        and isinstance(n.ctx, ast.Load)
                        and n.id in locals_
                    }

                body_reads = set().union(*(reads(n) for n in first.body)) - bound
                evaluated_reads = reads(first.args) | reads(second)
                for decorator in first.decorator_list:
                    evaluated_reads.update(reads(decorator))
                inputs = sorted(body_reads | (evaluated_reads - {first.name}))
                digest = hashlib.sha256(
                    (
                        definition.name
                        + "\n"
                        + ast.dump(block, include_attributes=False)
                    ).encode()
                ).hexdigest()[:16]
                name = "_host_closure_" + digest
                helper = ast.parse(f"def {name}({', '.join(inputs)}): pass").body[0]
                helper.body = [copy.deepcopy(first), copy.deepcopy(second)]
                regions.append(
                    (
                        helper,
                        {
                            "name": name,
                            "inputs": inputs,
                            "outputs": [],
                            "kind": "closure",
                        },
                    )
                )
    return regions


class HostSource(ast.NodeTransformer):
    """Retain control flow, discarding annotations which imply Cython C types."""

    def __init__(self, modules=()):
        self.modules = modules

    def visit_IfExp(self, node):
        self.generic_visit(node)
        # Inline tuner choices also appear inside generator expressions.
        # Materialize Python tuples so Cython cannot infer incompatible C tuples.
        if (
            isinstance(node.body, ast.Tuple)
            and isinstance(node.orelse, ast.Tuple)
            and len(node.body.elts) != len(node.orelse.elts)
        ):
            for branch in ("body", "orelse"):
                items = ast.List(getattr(node, branch).elts, ast.Load())
                call = ast.Call(ast.Name("tuple", ast.Load()), [items], [])
                setattr(node, branch, call)
        return node

    def visit_Assign(self, node):
        value = node.value
        # Published tuners choose different tuple arities or a scalar.
        # Separate assignments avoid Cython's incompatible C tuple inference.
        if (
            isinstance(value, ast.IfExp)
            and (
                isinstance(value.body, ast.Tuple) or isinstance(value.orelse, ast.Tuple)
            )
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            return ast.If(
                value.test,
                [ast.Assign(node.targets, value.body)],
                [ast.Assign(copy.deepcopy(node.targets), value.orelse)],
            )
        # Cython 3.2.4 crashes in MarkParallelAssignments on the dynamic
        # statistics slice in FlagGems 5.5's sparse COO validator. Evaluate
        # the slice once before unpacking, preserving Python's arity checks.
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Tuple)
            and isinstance(node.value, ast.Subscript)
            and isinstance(node.value.slice, ast.Slice)
            and any(isinstance(n, ast.Name) for n in ast.walk(node.value.slice))
        ):
            node.value = ast.Call(ast.Name("tuple", ast.Load()), [node.value], [])
        return self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if node.level or node.module not in self.modules:
            return node
        assignments = []
        for name in node.names:
            if name.name == "*":
                raise ValueError("wildcard imports cannot bind a compiled host")
            assignments.extend(
                ast.parse(
                    f"{name.asname or name.name} = _runtime.import_attribute({node.module!r}, {name.name!r})"
                ).body
            )
        return assignments

    def visit_FunctionDef(self, node):
        # These private helpers take positional arguments whose names
        # Cython parses as C types in .pyx files.
        reserved = {
            "_prepare_c_launch": "double",
            "_empty": "size_t",
            "_dispatch": "const",
            "_launch": "signed",
        }.get(node.name)
        if reserved and any(arg.arg == reserved for arg in node.args.args):
            for item in ast.walk(node):
                if isinstance(item, ast.arg) and item.arg == reserved:
                    item.arg = "_" + reserved
                elif isinstance(item, ast.Name) and item.id == reserved:
                    item.id = "_" + reserved
        node.returns = None
        for argument in ast.walk(node.args):
            if isinstance(argument, ast.arg):
                argument.annotation = None
        return self.generic_visit(node)

    def visit_AnnAssign(self, node):
        if node.value is None:
            return None
        return ast.copy_location(ast.Assign([node.target], node.value), node)


def _bind_transpose_copy(host):
    """Submit the published transpose through the native specialization cache."""
    # The raw plan replays only the runtime arguments. KernelEntry needs the
    # complete signature, including the six constexpr arguments from warmup.
    ((branch, index, build),) = [
        (branch, index, stmt)
        for branch in host.body
        if isinstance(branch, ast.If)
        for index, stmt in enumerate(branch.body)
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "build"
    ]
    call = build.body[0].value
    (grid,) = [kw.value for kw in call.keywords if kw.arg == "grid"]
    call.func = ast.Subscript(call.func.value, grid, ast.Load())
    call.keywords = [kw for kw in call.keywords if kw.arg != "grid"]
    branch.body[index : index + 2] = [ast.Expr(call)]
    # Drop the matching lookup so an earlier plan cannot bypass KernelEntry.
    (lookup,) = [
        i
        for i, stmt in enumerate(host.body)
        if isinstance(stmt, ast.Assign)
        and getattr(stmt.targets[0], "id", None) == "plan_key"
    ]
    del host.body[lookup : lookup + 2]


def _bind_hygon_mul(visible):
    # On aliasing writes the published host deliberately skips its autotuner.
    # Resolve the inner heuristic wrapper too, preserving its explicit tile.
    for name in ("_launch_scalar", "_launch_2d_broadcast"):
        (assignment,) = [
            node
            for node in ast.walk(visible[name])
            if isinstance(node, ast.Assign)
            and ast.unparse(node.value) == "kernel.fn.fn"
        ]
        assignment.value = ast.Call(
            ast.Attribute(ast.Name("_runtime", ast.Load()), "_resolve", ast.Load()),
            [assignment.value],
            [],
        )


def source_module(module, package, modules=()):
    path = Path(inspect.getsourcefile(module))
    published = path.read_bytes()
    source = importlib.util.decode_source(published)
    digest = hashlib.sha256(published).hexdigest()
    tree = ast.parse(source)
    definitions = []
    # Ascend defines TensorView hosts under a feature guard. Compile the active
    # helpers so their JIT globals go through the same resolver as other hosts.
    if vars(module).get("HAS_TENSORVIEW"):
        tree.body = [
            child
            for node in tree.body
            for child in (
                node.body
                if isinstance(node, ast.If)
                and isinstance(node.test, ast.Name)
                and node.test.id == "HAS_TENSORVIEW"
                else [node]
            )
        ]
    # A device function can be saved under an alias and then replaced by a
    # same-named host function. Only the visible definition belongs to this
    # binding; aliases retain their original JIT objects through _original.
    visible = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    if (
        path.parts[-3:] == ("_kunlunxin", "utils", "tle_copy.py")
        and digest == "1ef1ecba084988e39189483dae74bcab268c8a7224652adae39e6d999fcaa45e"
    ):
        _bind_transpose_copy(visible["tle_copy"])
    if path.parts[-3:] == ("_hygon", "ops", "mul.py"):
        from torch_fl.native_host.backends.hygon import _MUL_SOURCE

        if digest == _MUL_SOURCE:
            _bind_hygon_mul(visible)
    if (
        module.__name__ == "flag_gems.ops.nllloss"
        and digest == "7c2fee61175ce8b257b9ade283f4a6d008132c1faf4d1cf955402da735b9cb0e"
    ):
        # The published backward plan caches compiled[grid] in _CODE. Calling
        # that Python launcher on a hit bypasses the native specialization
        # cache. Keep the original argument tuple and kernel call on every run.
        (scope,) = [
            node
            for node in ast.walk(visible["make_nll_plan"])
            if isinstance(node, ast.With)
        ]
        _, _, arguments, branch = scope.body[-4:]
        scope.body[-4:] = [arguments, ast.Expr(branch.body[0].value)]
    if (
        path.parts[-3:] == ("_mthreads", "ops", "bmm.py")
        and digest == "e68e99d9a16cb534dab59d399da0609168e47b39196963e52431adacd7c2794f"
    ):
        # This published SQMMA host chooses an FP16 output for BF16 operands.
        # Select its original FMA branch, which allocates the result in BF16.
        visible["is_sqmma_compatible"].body[:0] = ast.parse(
            "if a.dtype == torch.bfloat16:\n    return False"
        ).body
    classes = {"PointwiseDynamicFunction", "FunctionSchema", "StridedBuffer"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and visible[node.name] is not node:
            continue
        value = vars(module).get(getattr(node, "name", ""))
        function = value.fn if type(value).__name__ == "ConstexprFunction" else value
        # Compile cached selectors against the bound globals. MetaX compares
        # the returned kernel by identity when choosing the launch grid.
        if type(value).__name__ == "_lru_cache_wrapper" and (
            module.__name__.removeprefix("flag_gems.runtime.backend."),
            node.name,
        ) in {
            ("flag_gems.utils.shape_utils", "heuristics_for_tile_size"),
            ("_metax.ops.mm", "_dispatch_mm"),
        }:
            function = value.__wrapped__
        if isinstance(node, ast.FunctionDef) and isinstance(
            function, types.FunctionType
        ):
            if function.__module__ != module.__name__:
                # A compatibility wrapper can replace the published module
                # attribute while retaining the original as a closure input.
                function = inspect.unwrap(function)
                if getattr(function, "__name__", None) != node.name:
                    continue
            if isinstance(function, types.FunctionType) and (
                function.__module__ == module.__name__
            ):
                if type(value).__name__ == "ConstexprFunction":
                    node.decorator_list = []
                definitions.append(node)
        elif isinstance(node, ast.ClassDef) and (
            node.name in classes
            or (isinstance(value, type) and dataclasses.is_dataclass(value))
            or (
                isinstance(value, type)
                and value.__module__ == module.__name__
                and (
                    module.__name__.startswith(("flag_gems", "hopper"))
                    or "flag_gems" in path.resolve().parts
                )
                and not issubclass(value, (Enum, tuple))
            )
        ):
            for index, method in enumerate(node.body):
                if not isinstance(method, ast.FunctionDef):
                    continue
                member = inspect.getattr_static(value, method.name, None)
                if type(member).__name__ in {
                    "JITFunction",
                    "LibEntry",
                    "Heuristics",
                    "Autotuner",
                }:
                    node.body[index] = ast.parse(
                        f"{method.name} = _original.{node.name}.__dict__[{method.name!r}]"
                    ).body[0]
            if dataclasses.is_dataclass(value):
                fields = [field for field in dataclasses.fields(value) if field.init]
                parameters = []
                assignments = []
                for field in fields:
                    reference = (
                        f"_original.{node.name}.__dataclass_fields__[{field.name!r}]"
                    )
                    if field.default_factory is not dataclasses.MISSING:
                        default = "=_dataclass_missing"
                        assigned = f"{reference}.default_factory() if {field.name} is _dataclass_missing else {field.name}"
                    else:
                        default = (
                            ""
                            if field.default is dataclasses.MISSING
                            else f"={reference}.default"
                        )
                        assigned = field.name
                    parameters.append(field.name + default)
                    if value.__dataclass_params__.frozen:
                        assignments.append(
                            f"    object.__setattr__(self, {field.name!r}, {assigned})"
                        )
                    else:
                        assignments.append(f"    self.{field.name} = {assigned}")
                lines = [f"def __init__(self, {', '.join(parameters)}):"]
                lines.extend(assignments or ["    pass"])
                if hasattr(value, "__post_init__"):
                    lines.append("    self.__post_init__()")
                node.body.insert(0, ast.parse("\n".join(lines)).body[0])
                node.bases = [
                    ast.Attribute(
                        ast.Name("_original", ast.Load()), node.name, ast.Load()
                    )
                ]
                node.decorator_list = []
            definitions.append(node)
    regions = [
        region
        for definition in definitions
        for region in (
            metadata_regions(definition)
            + closure_regions(definition)
            + continuation_regions(definition)
            + expression_regions(definition)
            + object_loop_regions(definition)
        )
    ]
    definitions.extend(function for function, _ in regions)
    definitions = [HostSource(modules).visit(node) for node in definitions]
    for definition in definitions:
        if (
            isinstance(definition, ast.ClassDef)
            and definition.name == "PointwiseDynamicFunction"
        ):
            entry = (
                "_call_real_impl"
                if any(
                    getattr(method, "name", None) == "_call_real_impl"
                    for method in definition.body
                )
                else "__call__"
            )
            for method in definition.body:
                if isinstance(method, ast.FunctionDef) and method.name == entry:
                    method.body[:0] = ast.parse("""
_native_result = _runtime.pointwise_prepare(self, args, kwargs, execute=True)
if _native_result is not None:
    return _native_result
""").body
                elif (
                    isinstance(method, ast.FunctionDef) and method.name == "instantiate"
                ):
                    method.body = ast.parse(
                        "return _runtime.pointwise_instantiate(self, ndim)"
                    ).body
    names = {node.name for node in definitions}
    used = {
        node.id
        for definition in definitions
        for node in ast.walk(definition)
        if isinstance(node, ast.Name)
    }
    globals_used = sorted(used.intersection(vars(module)) - names)
    header = [
        "# Generated from the installed wheel; do not edit.",
        "# Source license: Apache-2.0 (FlagGems) or the original module license.",
        "from importlib import import_module as _import_module",
        f"from {package} import runtime as _runtime",
        "_dataclass_missing = object()",
        f"_original = _import_module({module.__name__!r})",
    ]
    if module.__name__.endswith("_mthreads.ops.multiply_"):
        # The scalar branch accepts None, int and float in one local.
        header.insert(0, "# cython: infer_types=False")
    header.extend(f"{name} = _original.__dict__[{name!r}]" for name in globals_used)
    # Binding is performed after every module has loaded, so import cycles do
    # not return a mixture of Python and compiled host functions.
    body = ast.unparse(ast.fix_missing_locations(ast.Module(definitions, [])))
    binder = ["def _bind(resolve):"]
    if globals_used:
        binder.append("    global " + ", ".join(globals_used))
        binder.extend(
            f"    {name} = resolve(_original.__dict__[{name!r}])"
            for name in globals_used
        )
    else:
        binder.append("    pass")
    return "\n".join(header) + "\n\n" + body + "\n\n" + "\n".join(binder) + "\n", {
        "module": module.__name__,
        "source": str(path),
        "sha256": digest,
        "functions": sorted(names),
        "globals": globals_used,
        "regions": [record for _, record in regions],
    }


def collect_modules(functions):
    modules = {}
    pending = [importlib.import_module(fn.__module__) for fn in functions]
    pending.append(importlib.import_module("flag_gems.utils.pointwise_dynamic"))
    pending.append(importlib.import_module("triton"))
    prefixes = (
        "flag_gems.utils",
        "flag_gems.ops",
        "hopper.ops",
        "torch._prims_common",
        "triton.tools.tensor_descriptor",
        "triton._utils",
    )
    import flag_gems

    prefixes += (
        "flag_gems.runtime.backend._" + flag_gems.runtime.device.vendor_name + ".",
    )
    if flag_gems.runtime.device.vendor_name == "kunlunxin":
        # The published registrar loads this backend from a short import root.
        prefixes += ("_kunlunxin.",)
    if flag_gems.runtime.device.vendor_name == "hygon":
        prefixes += ("_hygon.ops.bmm.", "_hygon.ops.scatter")
    prefixes += tuple(
        {
            fn.__module__.split(".")[0] + ".utils"
            for fn in functions
            if not fn.__module__.startswith("flag_gems")
            and "flag_gems" in Path(inspect.getsourcefile(fn)).parts
        }
    )
    while pending:
        module = pending.pop()
        # Device compatibility shims can provide constants in source-less
        # modules. They remain available to the compiled hosts as imports.
        if module.__name__ in modules or not getattr(module, "__file__", None):
            continue
        modules[module.__name__] = module
        for value in vars(module).values():
            # Hygon BMM and T-Head cat call through module aliases.
            if isinstance(value, types.ModuleType) and (
                value.__name__.removeprefix("flag_gems.runtime.backend.")
                in {"_hygon.ops.bmm.regular", "_hygon.ops.bmm.ring"}
                or (
                    flag_gems.runtime.device.vendor_name == "thead"
                    and value.__name__ == "flag_gems.ops.cat"
                )
            ):
                pending.append(value)
                continue
            if type(value).__name__ == "PointwiseDynamicFunction":
                value = type(value)
            if isinstance(value, types.FunctionType):
                value = inspect.unwrap(value)
            owner = getattr(value, "__module__", "")
            if isinstance(value, (types.FunctionType, type)) and owner.startswith(
                prefixes
            ):
                pending.append(importlib.import_module(owner))
        trees = [ast.parse(Path(inspect.getsourcefile(module)).read_text())]
        if all(
            hasattr(module, name)
            for name in (
                "ModuleGenerator",
                "IndentedBuffer",
                "PointwiseDynamicFunction",
            )
        ):
            imports = module.IndentedBuffer()
            if isinstance(
                inspect.getattr_static(module.ModuleGenerator, "generate_imports"),
                staticmethod,
            ):
                module.ModuleGenerator.generate_imports(imports)
                trees.append(ast.parse(imports.getvalue()))
        for node in (node for tree in trees for node in ast.walk(tree)):
            if (
                isinstance(node, ast.ImportFrom)
                and not node.level
                and node.module
                and node.module.startswith(prefixes)
            ):
                pending.append(importlib.import_module(node.module))
    return modules


def load_generated_rank_module(namespace, path, source):
    write_changed(path, source)
    name = f"{namespace}.{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def stage_index_modules(provider, namespace, package):
    """Compile the published MetaX index generator for supported rank tuples."""
    modules, ranks = {}, {}
    for input_rank in range(1, 6):
        for indices_len in range(1, input_rank + 1):
            for index_rank in range(1, 3):
                key = (
                    f"inp_rank_{input_rank}_indices_len_{indices_len}"
                    f"_index_rank_{index_rank}"
                )
                stem = f"_flaggems_index_{key}"
                sample = types.SimpleNamespace(shape=(1,) * input_rank, ndim=input_rank)
                index = types.SimpleNamespace(shape=(1,) * index_rank, ndim=index_rank)
                source = provider.generate_code(
                    (sample, [index] * indices_len),
                    "_index_wrapper",
                    f"_index_jit_{key}",
                    provider.IndentedBuffer(),
                ).getvalue()
                path = package / f"{stem}.py"
                module = load_generated_rank_module(namespace, path, source)
                modules[module.__name__] = module
                ranks[key] = module.__name__
    return modules, ranks


def stage_nonzero_modules(provider, namespace, package):
    """Stage the published MetaX nonzero generator for supported input ranks."""
    modules, ranks = {}, {}
    for rank in range(1, 6):
        stem = f"_flaggems_nonzero_rank_{rank}"
        source = provider.generate_code(
            (None, None, None, 1, rank, (1,) * rank),
            "_nonzero_wrapper",
            f"_nonzero_jit_rank_{rank}",
            provider.IndentedBuffer(),
        ).getvalue()
        path = package / f"{stem}.py"
        module = load_generated_rank_module(namespace, path, source)
        modules[module.__name__] = module
        ranks[str(rank)] = module.__name__
    return modules, ranks


def _index_put_source(provider, sample):
    # IndexPutFunction specializes on the number and broadcast rank of the
    # indices as well as the input rank. Keep each input rank in one module.
    owner = provider.IndexPutFunction()
    sources = {}
    for count in range(1, sample.ndim + 1):
        for index_rank in range(1, 9):
            indices = [types.SimpleNamespace(ndim=index_rank)] * count
            inputs = (sample, indices, None)
            key = owner.arg_key(*inputs)
            if not key.isidentifier() or key in sources:
                raise ValueError(f"invalid index_put specialization: {key}")
            sources[key] = provider.generate_code(
                inputs,
                f"_index_put_wrapper_{key}",
                f"_index_put_jit_{key}",
                provider.IndentedBuffer(),
            ).getvalue()
    return "\n".join(sources.values())


def stage_rank_modules(provider, namespace, package, family, *, stem_family=None):
    """Stage the published rank-specialized generators before host compilation."""
    modules, ranks = {}, {}
    stem_family = stem_family or family
    sample_index = {
        "pad": 0,
        "index_copy": 2,
        "index_add": 2,
        "scatter": 1,
        "gather": 0,
    }
    for rank in range(1, 9):
        stem = f"_flaggems_{stem_family}_rank_{rank}"
        path = package / f"{stem}.py"
        sample = types.SimpleNamespace(shape=(1,) * rank, ndim=rank)
        if family == "index_put":
            source = _index_put_source(provider, sample)
        else:
            inputs = (None,) * sample_index[family] + (sample,)
            wrappers = (f"_{family}_wrapper",)
            if family == "pad":
                wrappers += ("_pad_wrapper_out",)
            source = provider.generate_code(
                inputs,
                *wrappers,
                f"_{stem_family}_jit_rank_{rank}",
                provider.IndentedBuffer(),
            ).getvalue()
        module = load_generated_rank_module(namespace, path, source)
        modules[module.__name__] = module
        ranks[str(rank)] = module.__name__
    return modules, ranks


def closure_source(function, provider, attribute):
    tree = ast.parse(textwrap.dedent(inspect.getsource(function.__code__)))
    node = tree.body[0]
    if function.__code__.co_name == "<lambda>":
        candidates = [
            value for value in ast.walk(tree) if isinstance(value, ast.Lambda)
        ]
        if len(candidates) != 1:
            raise ValueError(
                "cannot identify a unique lambda closure: " + str(function)
            )
        value = candidates[0]
        node = ast.FunctionDef(
            name="_host_lambda",
            args=value.args,
            body=[ast.Return(value.body)],
            decorator_list=[],
        )
    node = HostSource().visit(node)
    freevars = function.__code__.co_freevars
    used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    globals_used = sorted(used.intersection(function.__globals__) - set(freevars))
    header = [
        "from importlib import import_module",
        f"_function = import_module({provider!r}).__dict__[{attribute!r}]",
    ]
    header.extend(f"{name} = _function.__globals__[{name!r}]" for name in globals_used)
    factory = ["def make(bindings):"]
    factory.extend(f"    {name} = bindings[{name!r}]" for name in freevars)
    factory.append(
        textwrap.indent(ast.unparse(ast.fix_missing_locations(node)), "    ")
    )
    factory.append(f"    return {node.name}")
    binder = ["def _bind(resolve):"]
    if globals_used:
        binder.append("    global " + ", ".join(globals_used))
        binder.extend(
            f"    {name} = resolve(_function.__globals__[{name!r}])"
            for name in globals_used
        )
    else:
        binder.append("    pass")
    return "\n".join(header + factory + binder) + "\n"


def _full_build_ops(flag_gems, vendor):
    names = {
        function.__name__
        for _, function, *_ in flag_gems._FULL_CONFIG
        if isinstance(function, types.FunctionType)
        and hasattr(flag_gems, function.__name__)
    }
    if vendor == "hygon":
        # Include exports absent from the registry and the scalar_tensor
        # alias, whose registered function is named run in the HCU wheel.
        names.update(
            {"batch_norm", "poisson", "scalar_tensor", "scaled_dot_product_attention"}
        )
    return sorted(names)


def stage_python_hosts(
    source_root, source_dir, package, namespace, manifest, seed_functions=None
):
    """Emit the FlagGems host extensions and their Python provider inventory."""
    from contextlib import nullcontext

    import torch
    from setuptools import Extension
    from torch_fl import _build_config

    vendor = _build_config.ACCELERATOR
    from torch_fl._cann_version import ascend_registrations

    with ascend_registrations(torch) if vendor == "ascend" else nullcontext():
        import flag_gems

    from torch_fl.native_host import source_variants
    from torch_fl.native_host.vendor_cohort import source_policy_for_build

    if vendor == "kunlunxin":
        from flag_gems.runtime.backend import SpecOpRegistrar

        # Build-time device discovery can leave the public attributes
        # pointing at generic providers. Stage the vendor's own selection.
        SpecOpRegistrar(registry=vars(flag_gems), vendor="kunlunxin").apply()
    root = Path(__file__).resolve().parent
    full_build = seed_functions is None
    if full_build:
        seed_functions = _full_build_ops(flag_gems, vendor)
    if vendor == "nvidia":
        # The rank-three loss providers back generated ATen out adapters.
        # FlagGems exports them without including them in _FULL_CONFIG.
        seed_functions = sorted(
            set(seed_functions) | {"nll_loss_nd_forward", "nll_loss_nd_backward"}
        )
    # The Hygon and Cambricon in-place kernels derive destination offsets
    # from physical source strides. Hygon also uses aminmax.out for bounds.
    # Compile the wheel's stride-aware common hosts for these paths (#895).
    providers = {}
    if vendor in ("kunlunxin", "metax") and "erfinv_" in seed_functions:
        # Match the generic provider selected by the eager wrapper (#1141).
        providers["erfinv_"] = importlib.import_module("flag_gems.ops.erfinv_").erfinv_
    # Kunlunxin also needs the common rank-specialized path for gapped views.
    if vendor in ("hygon", "cambricon", "kunlunxin"):
        common = importlib.import_module("flag_gems.ops.index_add")
        providers["index_add_"] = common.index_add_
        if vendor in ("hygon", "kunlunxin"):
            providers["index_add"] = common.index_add
    functions = [
        providers.get(name) or getattr(flag_gems, name) for name in seed_functions
    ]
    registry_functions = [
        function
        for _, function, *_ in flag_gems._FULL_CONFIG
        if isinstance(function, types.FunctionType)
    ]
    policy = source_policy_for_build(_build_config, source_root)
    bytecode = source_variants.build_bytecode(policy, package)
    alternatives = source_variants.load(policy, package=package, bytecode=bytecode)
    if policy is not None:
        manifest["source_variants"] = policy
    if bytecode:
        manifest["source_variant_bytecode"] = bytecode
    if vendor == "ascend":
        from torch_fl.native_host.load import COMPAT_REDUCTIONS_SOURCE

        # CPU cache producers can record the wheel-owned kernels without
        # starting the indexed-reduction runtime on the build host.
        reductions_path = source_root / "torch_fl" / COMPAT_REDUCTIONS_SOURCE
        manifest["compat_reductions_sha256"] = hashlib.sha256(
            reductions_path.read_bytes()
        ).hexdigest()
        compatibility_functions = []
    else:
        from torch_fl.compat.flaggems import reductions

        compatibility_names = [
            name
            for name in reductions.__all__
            if full_build or vendor == "thead" or name in seed_functions
        ]
        compatibility_functions = [
            getattr(reductions, name) for name in compatibility_names
        ]
        if compatibility_functions:
            manifest["compatibility_ops"] = {reductions.__name__: compatibility_names}
        if full_build and vendor in {"hygon", "metax", "mthreads", "nvidia", "thead"}:
            from torch_fl.compat.flaggems import exponential

            manifest.setdefault("compatibility_ops", {})[exponential.__name__] = [
                "exp_double"
            ]
            compatibility_functions.append(exponential.exp_double)
        if full_build and vendor == "hygon":
            from flag_gems.runtime.backend._hygon.ops._flash_attention_forward import (
                run as flash_forward,
            )

            from torch_fl.compat.flaggems import hygon_addmm, hygon_rng

            # The FP32 SDPA adapter calls this module directly. It is not a
            # package-level FlagGems operator in the registration table.
            compatibility_functions.append(flash_forward)

            for provider, entries in (
                (hygon_rng, hygon_rng.__all__),
                (hygon_addmm, ("addmm_vector",)),
            ):
                manifest.setdefault("compatibility_ops", {})[provider.__name__] = list(
                    entries
                )
                compatibility_functions.extend(getattr(provider, n) for n in entries)
        software_scaled_mm = getattr(torch.ops.flagos, "_has_software_scaled_mm", None)
        if full_build and software_scaled_mm is not None and software_scaled_mm():
            from torch_fl.quantization import _scaled_mm_kernel

            manifest.setdefault("compatibility_ops", {})[_scaled_mm_kernel.__name__] = [
                "launch_scaled_mm"
            ]
            compatibility_functions.append(_scaled_mm_kernel.launch_scaled_mm)
    ranked_providers = (
        ("pad", "flag_gems.ops.pad", "padding_ranks"),
        ("index_copy", "flag_gems.ops.index_copy_", "index_copy_ranks"),
    )
    if vendor == "metax":
        ranked_providers += (("gather", "flag_gems.ops.gather", "gather_ranks"),)
    if vendor in (
        "cambricon",
        "hygon",
        "iluvatar",
        "kunlunxin",
        "metax",
        "nvidia",
        "thead",
    ):
        ranked_providers += (
            ("index_add", "flag_gems.ops.index_add", "index_add_ranks"),
        )
    if vendor == "nvidia":
        ranked_providers += (
            ("index_put", "flag_gems.ops.index_put", "index_put_ranks"),
        )
    if vendor == "thead":
        ranked_providers += (("gather", "flag_gems.ops.gather", "gather_ranks"),)
    if vendor in ("hygon", "nvidia", "thead"):
        # FlagGems 5.5 implements scatter_add via scatter with reduce="add".
        ranked_providers += (("scatter", "flag_gems.ops.scatter", "scatter_ranks"),)
    modules = collect_modules(
        functions
        + registry_functions
        + list(alternatives.values())
        + compatibility_functions
    )
    for family, name, key in ranked_providers:
        if name in modules:
            # FlagGems 5.5 uses shared indexing kernels without a rank generator.
            if family == "index_put" and not hasattr(modules[name], "IndexPutFunction"):
                continue
            generated, manifest[key] = stage_rank_modules(
                modules[name], namespace, package, family
            )
            modules.update(generated)
    if vendor == "hygon":
        # The vendor imports constants from the generic scatter module but
        # publishes its own ScatterFunction and device kernel generator.
        for name in (
            "_hygon.ops.scatter",
            "flag_gems.runtime.backend._hygon.ops.scatter",
        ):
            if name in modules:
                generated, manifest["hygon_scatter_ranks"] = stage_rank_modules(
                    modules[name],
                    namespace,
                    package,
                    "scatter",
                    stem_family="hygon_scatter",
                )
                modules.update(generated)
                break
    if vendor == "metax" and "index" in seed_functions:
        provider_name = flag_gems.index.__module__
        if provider_name in modules:
            generated, manifest["index_ranks"] = stage_index_modules(
                modules[provider_name], namespace, package
            )
            manifest["index_provider"] = provider_name
            modules.update(generated)
    if vendor == "metax" and "nonzero" in seed_functions:
        provider_name = flag_gems.nonzero.__module__
        if provider_name in modules:
            generated, manifest["nonzero_ranks"] = stage_nonzero_modules(
                modules[provider_name], namespace, package
            )
            manifest["nonzero_provider"] = provider_name
            modules.update(generated)
    cython_extensions = []
    runtime = source_dir / "runtime.pyx"
    write_changed(
        runtime,
        (root / "runtime.py")
        .read_text()
        .replace("from fg_aot import _launcher", f"from {namespace} import _launcher"),
    )
    cython_extensions.append(Extension(namespace + ".runtime", [str(runtime)]))
    for name, module in sorted(modules.items()):
        code, record = source_module(module, namespace, modules)
        generated = source_dir / (module_name(name) + ".pyx")
        write_changed(generated, code)
        manifest["modules"][name] = record
        cython_extensions.append(
            Extension(namespace + "." + generated.stem, [str(generated)])
        )
        for attribute, value in vars(module).items():
            if not isinstance(value, types.FunctionType) or not value.__closure__:
                continue
            identity = function_identity(value)
            if identity in manifest["closures"]:
                continue
            closure_name = module_name(identity)
            closure = source_dir / (closure_name + ".pyx")
            write_changed(closure, closure_source(value, name, attribute))
            manifest["closures"][identity] = {
                "module": closure_name,
                "provider": name,
                "attribute": attribute,
            }
            cython_extensions.append(
                Extension(namespace + "." + closure_name, [str(closure)])
            )
    # torch-fl adapters can export closures under a public FlagGems name;
    # their private __name__ is not an attribute of their defining module.
    for public_name, function in zip(seed_functions, functions):
        if not isinstance(function, types.FunctionType) or not function.__closure__:
            continue
        identity = function_identity(function)
        if identity in manifest["closures"]:
            continue
        closure_name = module_name(identity)
        closure = source_dir / (closure_name + ".pyx")
        write_changed(closure, closure_source(function, "flag_gems", public_name))
        manifest["closures"][identity] = {
            "module": closure_name,
            "provider": "flag_gems",
            "attribute": public_name,
        }
        cython_extensions.append(
            Extension(namespace + "." + closure_name, [str(closure)])
        )
    manifest["ops"] = {
        name: [fn.__module__, fn.__name__]
        for name, fn in zip(seed_functions, functions)
    }
    # Publish every registered host already covered by this source closure.
    # Selecting seed operators must not leave helper/factory siblings in Python.
    for _, function, *_ in flag_gems._FULL_CONFIG:
        if not isinstance(function, types.FunctionType):
            continue
        name = function.__name__
        resolved = providers.get(name) or getattr(flag_gems, name, function)
        record = manifest["modules"].get(resolved.__module__)
        if record and resolved.__name__ in record["functions"]:
            manifest["ops"][name] = [resolved.__module__, resolved.__name__]
    return cython_extensions


def translate_python_hosts(cython_extensions, jobs):
    """Translate staged sources with the same cache keys in each build directory."""
    from Cython.Build import cythonize
    from Cython.Compiler import Options

    # Version-gated FlagGems branches may name APIs absent from this Torch
    # wheel. Preserve Python's NameError only if that branch is executed.
    Options.error_on_unknown_names = False
    cython_cache = bool(os.environ.get("CYTHON_CACHE_DIR"))
    if cython_cache:
        # Cython fingerprints source paths. The layout relative to the
        # staging directory is stable across fresh CI build directories.
        for extension in cython_extensions:
            extension.sources = [os.path.relpath(path) for path in extension.sources]
    extensions = cythonize(
        cython_extensions,
        compiler_directives={"language_level": 3, "annotation_typing": False},
        nthreads=jobs,
        cache=cython_cache,
    )
    if os.environ.get("_TORCH_FL_CI_STRIP_CYTHON_DEBUG") == "1":
        # Setuptools adds -g by default. Keep generated Cython objects small
        # enough to restore on the accelerator runner before a cold build.
        for extension in extensions:
            extension.extra_compile_args.append("-g0")
    return extensions


def build_host_extensions(extensions, output, build_temp, jobs):
    from setuptools import Distribution

    distribution = Distribution(
        {"name": "torch-fl-host-probe", "ext_modules": extensions}
    )
    command = distribution.get_command_obj("build_ext")
    command.build_lib = str(output)
    command.build_temp = str(build_temp / "objects")
    command.parallel = jobs
    command.ensure_finalized()

    if headers := os.environ.get("_TORCH_FL_NATIVE_HOST_CPYTHON_HEADERS"):
        from setuptools._distutils.sysconfig import get_python_inc

        # The CPU producer and the wheel builder use different Python prefixes.
        # Name the identical header tree relative to the compilation directory.
        staged = build_temp / "python-headers"
        shutil.copytree(headers, staged, dirs_exist_ok=True)
        python_includes = {
            Path(get_python_inc()).resolve(),
            Path(get_python_inc(plat_specific=True)).resolve(),
        }
        venv_include = Path(sys.exec_prefix, "include").resolve()
        includes = []
        for directory in command.include_dirs:
            path = Path(directory).resolve()
            if path in python_includes:
                directory = os.path.relpath(staged)
            elif path == venv_include and (
                not path.is_dir() or not any(path.iterdir())
            ):
                continue
            if directory not in includes:
                includes.append(directory)
        command.include_dirs = includes

    command.run()
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source-root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument(
        "--functions", nargs="+", help="Restrict seed functions for development probes"
    )
    parser.add_argument("--package", default="fg_aot")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--build-temp", type=Path)
    parser.add_argument("--emit-only", action="store_true")
    parser.add_argument("--launcher-only", action="store_true")
    args = parser.parse_args()
    # The vendor core must be selected before Torch loads its native libraries.
    import torch_fl  # noqa: F401
    import torch
    import triton

    output = args.output.resolve()
    source_root = args.source_root.resolve()
    native_dir = source_root / "csrc/native_host"
    namespace = args.package
    package = output.joinpath(*namespace.split("."))
    build_temp = args.build_temp.resolve() if args.build_temp else output / "build"
    source_dir = build_temp / "sources"
    source_dir.mkdir(parents=True, exist_ok=True)
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text("")
    from torch_fl import _build_config
    from torch_fl.native_host.backend import (
        WHEEL_PACKAGE,
        build_extensions,
        build_record,
        get_backend,
        stage_native_sources,
    )

    backend = get_backend(_build_config.ACCELERATOR)
    triton_root = Path(triton.__file__).parent
    backend_record = build_record(backend, triton_root, native_dir=native_dir)
    extensions = build_extensions(
        backend, namespace, native_dir, torch, backend_record, triton_root, source_dir
    )
    manifest = {
        "package": namespace,
        "torch": torch.__version__,
        "torch_git_version": torch.version.git_version,
        "torch_cxx11_abi": torch.compiled_with_cxx11_abi(),
        "triton": triton.__version__,
        "backend": backend_record,
        "modules": {},
        "closures": {},
    }
    from torch_fl.native_host.vendor_cohort import load_build_policy

    policy = load_build_policy(source_root)
    vendor = backend.config.vendor
    adaptation = policy.NATIVE_BMM_ADAPTATIONS.get(vendor)
    if adaptation is not None:
        manifest["matmul_adaptation"] = adaptation
    copy_adaptation = policy.NATIVE_COPY_ADAPTATIONS.get(vendor)
    if copy_adaptation is not None:
        manifest["copy_adaptation"] = copy_adaptation
    sdk_policy = policy.NATIVE_SDK_PRECISION.get(vendor)
    if sdk_policy is not None and "vendor" in _build_config.KERNELS:
        from torch_fl.native_host.vendor_cohort import digest

        for dependency in ("flag_gems", "flagtree"):
            if importlib.metadata.version(dependency) != sdk_policy[dependency]:
                raise RuntimeError(
                    f"unmeasured {vendor} SDK precision dependency cohort"
                )
        catalog = json.loads(
            getattr(torch.ops.flagos, f"native_{vendor}_sdk_catalog")()
        )
        if catalog["policy"] != sdk_policy:
            raise RuntimeError(
                "rebuild the core after changing the SDK precision policy"
            )
        libraries = dict(getattr(torch.ops.flagos, f"native_{vendor}_sdk_libraries")())
        manifest["sdk_precision"] = {
            **catalog,
            "flag_gems": importlib.metadata.version("flag_gems"),
            "flagtree": importlib.metadata.version("flagtree"),
            "numerical_libraries": {
                name: {"path": str(Path(path).resolve()), "sha256": digest(path)}
                for name, path in libraries.items()
            },
        }
    if not args.launcher_only:
        backend.initialize_runtime()
        python_hosts = stage_python_hosts(
            source_root, source_dir, package, namespace, manifest, args.functions
        )
        extensions.extend(translate_python_hosts(python_hosts, args.jobs))
    (package / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    license_dir = package / "licenses"
    license_dir.mkdir(exist_ok=True)
    for provider in ("torch", "flag_gems", backend.config.compiler_distribution):
        distribution = importlib.metadata.distribution(provider)
        for source in distribution.files or ():
            if source.name.lower().startswith(
                ("license", "licence", "notice", "copying")
            ) and any(part.endswith(".dist-info") for part in source.parts):
                (license_dir / (provider + "-" + source.name)).write_bytes(
                    Path(distribution.locate_file(source)).read_bytes()
                )
    if args.emit_only:
        print(
            json.dumps(
                {
                    "host_modules": len(extensions),
                    "ops": len(manifest.get("ops", {})),
                    "compiled": False,
                }
            )
        )
        return
    command = build_host_extensions(extensions, output, build_temp, args.jobs)
    if namespace != WHEEL_PACKAGE:
        stage_native_sources(backend, native_dir, package / "csrc")
    elif output != source_root:
        stage_native_sources(backend, native_dir, package.parent / "csrc")
    expected = {
        Path(command.get_ext_fullpath(extension.name)).resolve()
        for extension in extensions
    }
    for old in package.glob("*.so"):
        if old.resolve() not in expected:
            old.unlink()
    if not args.launcher_only:
        from torch_fl.native_host.compiler.bundle import build as build_typed
        from torch_fl.native_host.load import Hosts, install_launcher

        # This process is the wheel builder. Its final C++ compilation is still
        # build-time work; installed wheels always enable the compilation guard.
        backend.prepare_runtime()
        install_launcher(namespace, enforce_native_compilation=False)
        hosts = Hosts(package)
        hosts.activate()
        typed = build_typed(
            package / "typed",
            hosts,
            set(manifest["ops"]),
            source_root=source_root,
            build_temp=build_temp / "typed",
            jobs=args.jobs,
        )
        manifest["typed_hosts"] = {
            "compiled": len(typed["compiled"]),
            "fallback": len(typed["fallback"]),
            "coverage": typed["coverage"],
        }
        (package / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    from torch_fl import _env
    from torch_fl.native_host import device_artifacts

    device_bundle = _env.value(device_artifacts.BUILD_BUNDLE)
    record_data = getattr(backend, "record_device_artifact_data", None)
    backend_data = record_data(triton_root) if device_bundle and record_data else None
    device_artifacts.stage(device_bundle, package, backend_data=backend_data)
    print(json.dumps({"output": str(output), "host_modules": len(extensions)}))


if __name__ == "__main__":
    main()
