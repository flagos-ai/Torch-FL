# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fetch the pinned CPU layers of the stock Iluvatar CI image."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.parse import urlencode
from urllib.request import Request, urlopen

REGISTRY = "https://harbor.baai.ac.cn"
REPOSITORY = "flagos-dev/pytorch-plugin-fl"
IMAGE = "sha256:bc1b3c0beb22b301ec501896ea1c77903879526fb7303358669321d609458023"
LAYERS = {
    0: "sha256:e87500e698966458d9dfc34df84602985c9821f39666619792fe6282aa6df5d4",
    1: "sha256:cd2519626c036a386bf108bbfdaf73dbee6b8b71cb609642f8abd6ce3c7b1d13",
    4: "sha256:bae5bc3d5c860891bb7ae82c8a97b4ec371c01859232beabbd9aa6270c30c8a8",
    21: "sha256:972784926d71573cb357598be7789ce52f2d181cab3861c6f8a56a6f2290ea56",
}


def main(directory, image):
    if image != f"{REGISTRY.removeprefix('https://')}/{REPOSITORY}@{IMAGE}":
        raise ValueError(f"Iluvatar CPU layers have not been verified for {image}")
    query = urlencode(
        {"service": "harbor-registry", "scope": f"repository:{REPOSITORY}:pull"}
    )
    with urlopen(f"{REGISTRY}/service/token?{query}", timeout=15) as result:
        token = json.load(result)["token"]

    def get(path):
        request = Request(
            f"{REGISTRY}/v2/{REPOSITORY}/{path}",
            headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"},
        )
        request.add_unredirected_header("Authorization", f"Bearer {token}")
        return urlopen(request, timeout=60)

    with get(f"manifests/{IMAGE}") as result:
        manifest = result.read()
    if IMAGE != f"sha256:{sha256(manifest).hexdigest()}":
        raise ValueError("Iluvatar CI image manifest failed its digest check")
    layers = json.loads(manifest)["layers"]
    if {index: layers[index]["digest"] for index in LAYERS} != LAYERS:
        raise ValueError("Iluvatar CI image no longer contains the pinned CPU layers")

    def download(pair):
        number, digest = pair
        checksum = sha256()
        path = directory / f"layer-{number:02d}.tar.gz"
        with get(f"blobs/{digest}") as stream, path.open("wb") as target:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
                target.write(chunk)
        if digest != f"sha256:{checksum.hexdigest()}":
            raise ValueError(f"Iluvatar CI layer {number} failed its digest check")
        print(
            f"Verified stock image layer {number} ({path.stat().st_size} bytes).",
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=len(LAYERS)) as pool:
        list(pool.map(download, LAYERS.items()))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
