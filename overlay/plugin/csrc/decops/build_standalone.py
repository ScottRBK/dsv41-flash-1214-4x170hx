#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build vllm_sm80/_decops_C.so strictly CPU-only (CUDA_VISIBLE_DEVICES="")."""

import argparse
import os
import shutil
import sys
import tempfile
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSRC = HERE.parent
ROOT = CSRC.parent
NAME = "_decops_C"


def build(out: Path, build_dir: Path, verbose: bool, ptxas_v: bool) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")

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

    sources = [
        str(HERE / "router_fused.cu"),
        str(HERE / "wo_a_grouped.cu"),
        str(HERE / "mhc_prenorm.cu"),
        str(HERE / "mhc_finish.cu"),
        str(HERE / "mhc_glu_decode.cu"),
        str(HERE / "head_thin_gemm.cu"),
        str(HERE / "module.cpp"),
    ]
    cpp_extension.load(
        name=NAME,
        sources=sources,
        extra_include_paths=[str(CSRC), str(HERE)],
        extra_cuda_cflags=cuda_flags,
        extra_cflags=["-O3", "-std=gnu++20", *defines, *maps],
        build_directory=str(build_dir),
        verbose=verbose,
        is_python_module=True,
    )

    built = None
    for suf in EXTENSION_SUFFIXES:
        cand = build_dir / f"{NAME}{suf}"
        if cand.exists():
            built = cand
            break
    if built is None:
        raise RuntimeError(f"Built extension {NAME} not found in {build_dir}")
    dst = out / built.name
    shutil.copy2(built, dst)
    print(f"Built: {dst} ({dst.stat().st_size:,} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "vllm_sm80")
    ap.add_argument("--build-dir", type=Path, default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--ptxas-v", action="store_true")
    args = ap.parse_args()
    if args.build_dir is not None:
        build(args.out, args.build_dir, args.verbose, args.ptxas_v)
    else:
        with tempfile.TemporaryDirectory(prefix="decops_build_") as tmp:
            build(args.out, Path(tmp), args.verbose, args.ptxas_v)


if __name__ == "__main__":
    main()
