# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fetch the verified CPU toolchain layers from the pinned Ascend CI image."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from time import monotonic
from urllib.parse import urlencode
from urllib.request import Request, urlopen


REGISTRY = "harbor.baai.ac.cn"
REPOSITORY = "flagos-dev/torch-fl"
IMAGE = "sha256:cae0a29a76ff926604981e8d00ed00f6e44edac8e0d449d8ab25328d5a3c3abb"
PINNED_IMAGE = f"{REGISTRY}/{REPOSITORY}@{IMAGE}"
LAYERS = (
    "sha256:967c17987c9901ad8198035350f5c74cef815f06cf0e6771e1f5116449221e55",
    "sha256:21c60188e9091074504a44c5d06a3071b8c6b17b3f6e134f5474855c7b8bf4b2",
    "sha256:01b5e0702745f7bdb41c68b2b2a50e7076bbb7e249dd763cd57baf27df41d8e3",
)


def download_layers(image, directory):
    if image != PINNED_IMAGE:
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
        started = monotonic()
        path = directory / f"layer-{number}.tar.gz"
        checksum = hashlib.sha256()
        with get(f"blobs/{digest}") as source, path.open("wb") as target:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                checksum.update(block)
                target.write(block)
        if digest != f"sha256:{checksum.hexdigest()}":
            raise ValueError(f"Ascend image layer {number} failed its SHA-256 check")
        print(
            f"Verified Ascend image layer {number} in {monotonic() - started:.3f}s "
            f"({path.stat().st_size:,} bytes).",
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=len(LAYERS)) as pool:
        list(pool.map(download, enumerate(LAYERS, 1)))


if __name__ == "__main__":
    if sys.argv[1] == "--check-image":
        raise SystemExit(0 if sys.argv[2] == PINNED_IMAGE else 1)
    download_layers(sys.argv[1], Path(sys.argv[2]))
