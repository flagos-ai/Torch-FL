# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Build the process-local H100 benchmark overlays with CPU PyTorch and CUDA SDK."""

import argparse
import hashlib
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
OVERLAYS = HERE / "cuda_overlays"
PYTORCH_COMMIT = "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0"
LAYER_NORM_SHA256 = "6bc37b0cbeb94b534668c6c34b91067acf085ec7e4276a2776dec9351466e066"
REDUCE_SHA256 = "afbb011813b69bb93da52517288c6ab73bab42edc1c57a6e92b049bf3fab291f"


def adapt_source(source: Path, digest: str, patch_file: str, output: Path) -> None:
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{source} does not match PyTorch {PYTORCH_COMMIT}")
    subprocess.run(
        [
            "patch",
            "--batch",
            "--fuzz=0",
            "--output",
            str(output),
            str(source),
            str(OVERLAYS / patch_file),
        ],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--layer-norm-source",
        type=Path,
        required=True,
        help=f"PyTorch layer_norm_kernel.cu from commit {PYTORCH_COMMIT}",
    )
    parser.add_argument(
        "--flagos-lib-dir",
        type=Path,
        help="Directory containing libflagos.so (defaults to the installed wheel)",
    )
    parser.add_argument(
        "--nvcc", default="nvcc", help="CUDA SDK compiler (13.1 tested)"
    )
    args = parser.parse_args()

    nvcc = shutil.which(args.nvcc)
    if nvcc is None:
        parser.error(f"CUDA SDK compiler not found: {args.nvcc}")

    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    import torch

    if torch.__version__ != "2.10.0+cpu":
        parser.error(f"PyTorch 2.10.0+cpu is required, found {torch.__version__}")

    flagos_lib = args.flagos_lib_dir
    if flagos_lib is None:
        try:
            distribution = importlib.metadata.distribution("torch_fl")
        except importlib.metadata.PackageNotFoundError:
            parser.error(
                "Install the Torch-FL Native Host wheel or set --flagos-lib-dir"
            )
        flagos_lib = Path(distribution.locate_file("torch_fl/lib"))
    if not (flagos_lib / "libflagos.so").is_file():
        parser.error(f"libflagos.so is missing from {flagos_lib}")

    torch_dir = Path(torch.__file__).resolve().parent
    torch_include = torch_dir / "include"
    repo_include = HERE.parents[1] / "csrc" / "include"
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    flags = [
        "-std=c++17",
        "-O3",
        "--shared",
        "-arch=sm_90",
        "--threads=2",
        "--expt-relaxed-constexpr",
        "--extended-lambda",
        "-Xcompiler=-fPIC",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
        f"-I{torch_include}",
        f"-I{repo_include}",
    ]
    libraries = [
        f"-L{torch_dir / 'lib'}",
        "-ltorch_cpu",
        "-lc10",
        f"-L{flagos_lib}",
        "-lflagos",
    ]

    with tempfile.TemporaryDirectory(prefix="build-", dir=output_dir) as temporary:
        build = Path(temporary)
        layer_norm = build / "experiment_layer_norm.cu"
        adapt_source(
            args.layer_norm_source, LAYER_NORM_SHA256, "layer_norm.patch", layer_norm
        )
        adapt_source(
            torch_include / "ATen/native/cuda/Reduce.cuh",
            REDUCE_SHA256,
            "reduce.patch",
            build / "FlagOSReduce.cuh",
        )
        sources = (
            (layer_norm, ["-DAT_PER_OPERATOR_HEADERS"]),
            (OVERLAYS / "experiment_gemm_fixed.cpp", ["-lcublas", "-lcublasLt"]),
            (OVERLAYS / "experiment_persistent_softmax.cu", []),
            (OVERLAYS / "experiment_gelu.cu", []),
            (OVERLAYS / "experiment_adamw_step.cu", []),
            (OVERLAYS / "reductions_cuda.cu", [f"-I{build}"]),
            (OVERLAYS / "embedding_backward_cuda.cu", []),
            (OVERLAYS / "scatter_cuda.cu", []),
            (OVERLAYS / "divide_cuda.cu", []),
            (OVERLAYS / "gather_cuda.cu", []),
            (HERE / "sparse_training_cuda.cu", []),
        )
        for source, extra_flags in sources:
            destination = build / f"lib{source.stem}.so"
            print(f"Building {destination.name}", flush=True)
            subprocess.run(
                [
                    nvcc,
                    *flags,
                    str(source),
                    *libraries,
                    *extra_flags,
                    "-o",
                    str(destination),
                ],
                check=True,
            )
        for source, _ in sources:
            library_name = f"lib{source.stem}.so"
            (build / library_name).replace(output_dir / library_name)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
