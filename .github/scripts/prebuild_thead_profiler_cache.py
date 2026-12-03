# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Build the T-Head profiler kernels without reserving an accelerator."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import tarfile
from time import monotonic
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from precompile_thead_profiler import precompile_matmul
from thead_profiler_cache import (
    compiler_cohort,
    compiler_environment,
    restore_profiler_cache,
    save_profiler_cache,
)


REGISTRY = "https://harbor.baai.ac.cn"
REPOSITORY = "flagos-dev/pytorch-plugin-fl"
IMAGE = "c61fa9b82e2909b49d485688688d6c95779b0f0eb3e1cb8e9d76e3c49abadb9c"
LAYER = "97204739b6589f9d70ff54d5d5252eb355ecd8508dc931e63b35d42a228fa1ae"
TOOLS = {
    "usr/local/PPU_SDK/bin/ppu-llc": "2c10712b5937ea3a44d7b40d3285af5b211a8175e80d42b1c7c8186614c4bb8a",
    "usr/local/PPU_SDK/bin/llvm-irformatter": "710b0e0a8b970cc97bf6e2c3821bd8c001470716a01e6a0fd507b9a6b4cc152b",
}


def fetch_tools(state):
    start = monotonic()
    query = urlencode(
        {"service": "harbor-registry", "scope": f"repository:{REPOSITORY}:pull"}
    )
    with urlopen(f"{REGISTRY}/service/token?{query}", timeout=15) as response:
        token = json.load(response)["token"]

    def get(path):
        request = Request(
            f"{REGISTRY}/v2/{REPOSITORY}/{path}",
            headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"},
        )
        request.add_unredirected_header("Authorization", f"Bearer {token}")
        return urlopen(request, timeout=60)

    with get(f"manifests/sha256:{IMAGE}") as response:
        manifest = response.read()
    if hashlib.sha256(manifest).hexdigest() != IMAGE or not any(
        layer["digest"] == f"sha256:{LAYER}" for layer in json.loads(manifest)["layers"]
    ):
        raise ValueError("The pinned tool layer is absent from the T-Head CI image")
    destination = state / "sdk" / "bin"
    destination.mkdir(parents=True)
    remaining = dict(TOOLS)
    with get(f"blobs/sha256:{LAYER}") as response, tarfile.open(
        fileobj=response, mode="r|gz", bufsize=1024 * 1024
    ) as layer:
        for member in layer:
            name = member.name.removeprefix("./")
            if name not in remaining:
                continue
            if not member.isfile():
                raise ValueError(f"Expected a compiler file at {name}")
            path = destination / Path(name).name
            with layer.extractfile(member) as source, path.open("wb") as output:
                shutil.copyfileobj(source, output)
            with path.open("rb") as tool:
                if hashlib.file_digest(tool, "sha256").hexdigest() != remaining.pop(
                    name
                ):
                    raise ValueError(f"Unexpected PPU compiler bytes at {name}")
            path.chmod(0o700)
            if not remaining:
                break
    if remaining:
        raise ValueError(f"Missing compiler tools {sorted(remaining)}")
    print(f"Verified both stock-image compiler tools in {monotonic() - start:.3f}s.")


def build(state):
    runtime = state / "runtime"
    os.environ["TRITON_CACHE_DIR"] = str(runtime / "triton")
    os.environ["FLAGGEMS_CACHE_DIR"] = str(state / "flaggems")
    os.environ["XDG_CACHE_HOME"] = str(state / "xdg")
    os.environ.update(compiler_environment(state, os.environ))

    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import make_backend
    from triton.runtime import driver

    # This pinned cohort can target sm_80 without a device. The hardware
    # consumer independently reads its actual target before restoring.
    target = GPUTarget("cuda", 80, 32)

    class OfflineCompiler:
        def get_current_device(self):
            return 0

        def get_current_stream(self, device):
            if device != 0:
                raise ValueError("Expected the offline compilation device")
            return 0

        def get_current_target(self):
            return target

    driver.set_active(OfflineCompiler())
    cohort = compiler_cohort(
        Path("tests/integration"),
        make_backend(target).hash(),
        [target.backend, target.arch, target.warp_size],
        {
            name: importlib.metadata.version(name)
            for name in ("torch", "flagtree", "flag-gems")
        },
    )
    try:
        restored = restore_profiler_cache(
            state / "previous", runtime, cohort, include_tuning=False
        )
        print(f"Restored {restored} previously compiled T-Head profiler kernels.")
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Previous T-Head compiler snapshot unavailable ({error}).")
    hits = []
    triton.knobs.compilation.listener = lambda **event: hits.append(event["cache_hit"])
    ready, total = precompile_matmul(cohort["size"])
    print(f"T-Head profiler compiler: {sum(hits)} hits and {hits.count(False)} misses.")
    if not total or ready != total:
        raise RuntimeError(f"Only {ready}/{total} T-Head profiler variants compiled")
    if (
        save_profiler_cache(runtime, state / "portable", cohort, include_tuning=False)
        < total
    ):
        raise RuntimeError("The T-Head compiler snapshot is incomplete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("tools", "build"))
    parser.add_argument("state", type=Path)
    args = parser.parse_args()
    if args.phase == "tools":
        fetch_tools(args.state)
    else:
        build(args.state)


if __name__ == "__main__":
    main()
