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

"""Serialize callable Triton globals in Inductor's custom kernel source."""

import re
import sys
from functools import wraps
from types import FunctionType, ModuleType


_CALLABLE_CONSTEXPR = re.compile(
    r"^(?P<binding>\w+(?:: [^\n]+)? = )"
    r"tl\.constexpr\((?P<value><function [^\n]+ at 0x[0-9a-f]+>)\)$",
    re.MULTILINE,
)


def _imported_constexpr(function: FunctionType, constexpr: type) -> str:
    module = function.__module__
    names = function.__qualname__.split(".")
    binding = sys.modules.get(module)
    if module != "__main__" and all(name.isidentifier() for name in names):
        for name in names:
            binding = getattr(binding, name, None)
        reference = (
            f"__import__({module!r}, fromlist=({names[0]!r},)).{function.__qualname__}"
        )
        if binding is function:
            return f"tl.constexpr({reference})"
        if isinstance(binding, constexpr) and binding.value is function:
            return reference
    raise TypeError(
        f"Triton constexpr function {function.__qualname__!r} needs an "
        "importable module binding for Inductor"
    )


def _fix_callable_constexprs(kernel, source: str) -> str:
    if not _CALLABLE_CONSTEXPR.search(source):
        return source

    import triton
    from triton.language import constexpr

    kernel_types = (triton.JITFunction,)
    if hasattr(triton, "constexpr_function"):
        kernel_types += (triton.runtime.jit.ConstexprFunction,)

    # Match the emitted repr to the original object, including globals used by
    # JIT callees. The generated file can import that object in a fresh worker.
    functions = {}
    visited = set()
    pending = [kernel]
    while pending:
        current = pending.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        fn = current.fn
        for name in fn.__code__.co_names:
            symbol = fn.__globals__.get(name)
            if isinstance(symbol, kernel_types):
                pending.append(symbol)
            elif isinstance(symbol, constexpr) and isinstance(
                symbol.value, FunctionType
            ):
                functions[repr(symbol.value)] = symbol.value

    def replace(match: re.Match) -> str:
        function = functions.get(match["value"])
        if function is None:
            return match[0]
        return match["binding"] + _imported_constexpr(function, constexpr)

    return _CALLABLE_CONSTEXPR.sub(replace, source)


def _restore_flaggems_extension(kernel, source: str) -> str:
    # Inductor serializes JIT callees and constexprs but drops module globals.
    # Keep the kernel definition first: the caller prepends @triton.jit.
    if "ext." not in source:
        return source
    ext = kernel.fn.__globals__.get("ext")
    module = "flag_gems.utils.triton_lang_extension"
    binding = "from flag_gems.utils import triton_lang_extension as ext"
    if isinstance(ext, ModuleType) and ext.__name__ == module and binding not in source:
        return f"{source}\n{binding}\n"
    return source


def patch_triton_constexpr_codegen() -> None:
    from torch._inductor.codegen import wrapper

    original = getattr(
        wrapper, "user_defined_triton_kernel_transitive_closure_source_code", None
    )
    if original is None or getattr(original, "_flagos_patched", False):
        return

    @wraps(original)
    def serialize(kernel, *args, **kwargs):
        # Inductor uses this source for both code generation and its FX cache
        # key. Replace the invalid function repr before either consumes it.
        source = original(kernel, *args, **kwargs)
        source = _fix_callable_constexprs(kernel, source)
        return _restore_flaggems_extension(kernel, source)

    serialize._flagos_patched = True
    wrapper.user_defined_triton_kernel_transitive_closure_source_code = serialize
