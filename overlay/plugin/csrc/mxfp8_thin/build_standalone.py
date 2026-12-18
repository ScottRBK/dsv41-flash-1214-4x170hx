# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build the sm_80 skinny-M MXFP8 extension vllm_sm80._mxfp8_thin_C without rebuilding vLLM.

Requires CUDA-enabled PyTorch, a matching CUDA toolkit, a C++20 compiler and Ninja.
No visible GPU is needed (runs strictly with CUDA_VISIBLE_DEVICES="").
"""

import argparse
from importlib.machinery import EXTENSION_SUFFIXES
import os
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CSRC = HERE.parent
ROOT = CSRC.parent
NAME = "_mxfp8_thin_C"


def build(out: Path, build_dir: Path, verbose: bool, ptxas_v: bool) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get(
        "PATH", ""
    )
    import torch
    from torch.utils import cpp_extension

    if torch.version.cuda is None or cpp_extension.CUDA_HOME is None:
        raise RuntimeError("A CUDA-enabled PyTorch and matching CUDA toolkit are required")
    build_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    maps = [
        f"-ffile-prefix-map={ROOT}=vllm",
        f"-ffile-prefix-map={build_dir}=build",
        f"-ffile-prefix-map={Path.home()}=source",
        f"-ffile-prefix-map={Path(torch.__file__).resolve().parent}=torch",
    ]
    defines = ["-DNDEBUG", "-DUSE_CUDA"]
    cuda_flags = [
        "-O3", "-std=c++20", *defines,
        "--expt-relaxed-constexpr", "--expt-extended-lambda",
        "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__",
        *[f"-Xcompiler={flag}" for flag in maps],
    ]
    if ptxas_v:
        cuda_flags.append("-Xptxas=-v")

    cpp_extension.load(
        name=NAME,
        sources=[str(HERE / "mxfp8_thin.cu"), str(HERE / "module.cpp")],
        extra_include_paths=[str(CSRC)],
        extra_cuda_cflags=cuda_flags,
        extra_cflags=["-O3", "-std=gnu++20", *defines, *maps],
        build_directory=str(build_dir),
        is_python_module=False,
        verbose=verbose,
    )
    source = build_dir / f"{NAME}.so"
    destination = out / f"{NAME}.abi3.so"
    with tempfile.NamedTemporaryFile(dir=out, prefix=NAME, suffix=".tmp", delete=False) as f:
        temporary = Path(f.name)
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    for suffix in EXTENSION_SUFFIXES:
        obsolete = out / (NAME + suffix)
        if obsolete != destination:
            obsolete.unlink(missing_ok=True)
    print(f"{destination} ({destination.stat().st_size} bytes)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True,
                        help="output directory for _mxfp8_thin_C.abi3.so")
    parser.add_argument("--build-dir", type=Path,
                        help="persistent build directory (default: temporary)")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--ptxas-v", action="store_true",
                        help="pass -Xptxas=-v to nvcc to print register/spill/smem stats")
    args = parser.parse_args()
    if args.build_dir is None:
        with tempfile.TemporaryDirectory(prefix="mxfp8_thin_") as directory:
            build(args.out.resolve(), Path(directory), args.verbose, args.ptxas_v)
    else:
        build(args.out.resolve(), args.build_dir.resolve(), args.verbose, args.ptxas_v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
