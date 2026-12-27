# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fetch the verified CPU toolchain layers from the pinned Ascend CI image."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import IncompleteRead
import json
from pathlib import Path
import sys
from time import monotonic
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


REGISTRY = "harbor.baai.ac.cn"
REPOSITORY = "flagos-runtime/flagos-runtime-ascend-cann9.0.0-910c"
IMAGE = "sha256:74ca87f28f34670dbe08b54a52f8a60f6362f07b660587dab0fbac99fcbdfe59"
# Ubuntu 24.04 and the GCC / Python 3.11 development layer precede CANN.
LAYERS = (
    "sha256:9d294370662d7b00e52afa80381870891db8ea73a1c3de0aab6e3e3e05ed9167",
    "sha256:4ee2aea78451149a988a16a03251f4c9df0a03879e222bbfd3477c73d4ef2ee5",
)


def download_layer(get, directory, number, digest):
    started = monotonic()
    path = directory / f"layer-{number}.tar.gz"
    partial = path.with_suffix(".part")
    for attempt in range(2):
        checksum = hashlib.sha256()
        try:
            with get(f"blobs/{digest}") as source, partial.open("wb") as target:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    checksum.update(block)
                    target.write(block)
        except (ConnectionError, IncompleteRead, TimeoutError, URLError):
            if attempt:
                raise
        else:
            if digest == f"sha256:{checksum.hexdigest()}":
                partial.replace(path)
                print(
                    f"Verified Ascend image layer {number} in {monotonic() - started:.3f}s "
                    f"({path.stat().st_size:,} bytes).",
                    flush=True,
                )
                return
            if attempt:
                raise ValueError(
                    f"Ascend image layer {number} failed its SHA-256 check"
                )
        finally:
            partial.unlink(missing_ok=True)
        print(f"::warning::Retrying unverified Ascend image layer {number}", flush=True)


def download_layers(image, directory):
    if image != f"{REGISTRY}/{REPOSITORY}:2.3.0rc1@{IMAGE}":
        raise ValueError(
            "No ARM64 compiler layer pins match the current Ascend CI image"
        )
    query = urlencode(
        {"service": "harbor-registry", "scope": f"repository:{REPOSITORY}:pull"}
    )
    with urlopen(f"https://{REGISTRY}/service/token?{query}", timeout=15) as result:
        token = json.load(result)["token"]

    def get(path):
        request = Request(
            f"https://{REGISTRY}/v2/{REPOSITORY}/{path}",
            headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"},
        )
        request.add_unredirected_header("Authorization", f"Bearer {token}")
        return urlopen(request, timeout=45)

    with get(f"manifests/{IMAGE}") as result:
        manifest = result.read()
    if IMAGE != f"sha256:{hashlib.sha256(manifest).hexdigest()}":
        raise ValueError("The Ascend CI image manifest digest differs")
    layer_digests = [layer["digest"] for layer in json.loads(manifest)["layers"]]
    if tuple(layer_digests[: len(LAYERS)]) != LAYERS:
        raise ValueError("The Ascend CPU toolchain layers differ from their pins")

    def download(layer):
        number, digest = layer
        download_layer(get, directory, number, digest)

    with ThreadPoolExecutor(max_workers=len(LAYERS)) as pool:
        list(pool.map(download, enumerate(LAYERS, 1)))


if __name__ == "__main__":
    download_layers(sys.argv[1], Path(sys.argv[2]))
