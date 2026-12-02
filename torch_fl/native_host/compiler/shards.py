# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Build the typed host extension in bounded, independent translation units."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

from setuptools.command.build_ext import build_ext


class Callback(NamedTuple):
    signature: str
    source: str
    variants: tuple[str, ...]


def write_sources(directory, header, hooks, counters, graphs, callbacks, binding):
    # Keep every callback in the same unit as the graphs it can call. This
    # preserves the compiler's visibility into those functions for inlining.
    connected = {name: {name} for name in graphs}
    for callback in callbacks:
        group = set().union(*(connected[name] for name in callback.variants))
        for name in group:
            connected[name] = group

    groups = defaultdict(list)
    for name, graph in graphs.items():
        groups[min(connected[name])].append(graph)
    for callback in callbacks:
        groups[min(connected[callback.variants[0]])].append(callback.source)

    parts = [[] for _ in range(min(5, len(groups)))]
    sizes = [0] * len(parts)
    # Generate similar-sized units so multiple workers can finish together.
    components = ["\n".join(group) for group in groups.values()]
    for component in sorted(components, key=len, reverse=True):
        index = min(range(len(parts)), key=sizes.__getitem__)
        parts[index].append(component)
        sizes[index] += len(component)

    sources = []
    references = [f"extern std::atomic<int64_t> {name};" for name in counters]
    for index, part in enumerate(parts):
        path = directory / f"source_hosts_{index}.cpp"
        path.write_text(
            "#define FLAGOS_NATIVE_HOST_DECLARE_RUNTIME_STATE 1\n"
            + header
            + "\n".join(references + part)
        )
        sources.append(path)

    path = directory / "source_hosts.cpp"
    definitions = [f"std::atomic<int64_t> {name}{{0}};" for name in counters]
    prototypes = [callback.signature + ";" for callback in callbacks]
    path.write_text(header + "\n".join([*hooks, *definitions, *prototypes, binding]))
    sources.append(path)
    return sources


class ShardedBuildExt(build_ext):
    source_workers = 1

    def build_extension(self, extension):
        # setuptools parallelizes extensions. Split the compile of this single
        # extension while leaving its options and link step with setuptools.
        compile_sources = self.compiler.compile

        def compile_in_parallel(sources, *args, **kwargs):
            def compile_one(source):
                return compile_sources([source], *args, **kwargs)

            with ThreadPoolExecutor(max_workers=self.source_workers) as pool:
                return [
                    obj for objects in pool.map(compile_one, sources) for obj in objects
                ]

        self.compiler.compile = compile_in_parallel
        try:
            super().build_extension(extension)
        finally:
            self.compiler.compile = compile_sources
