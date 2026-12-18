# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load and validate the prebuilt vllm_sm80._mxfp8_thin_C CUDA extension."""

from __future__ import annotations

import importlib

import torch

_OPS = None
_FAKES_REGISTERED = False
_ABI_VERSION = 1

_REQUIRED_SCHEMAS = (
    "_mxfp8_thin_C::mxfp8_thin_gemm",
    "_mxfp8_thin_C::mxfp8_prefill_gemm",
    "_mxfp8_thin_C::ensure_workspace",
)


def _runtime_build_info() -> dict:
    cuda = torch.version.cuda
    major, minor = (int(v) for v in cuda.split(".")[:2]) if cuda else (0, 0)
    return {
        "abi_version": _ABI_VERSION,
        "torch_version": torch.__version__.split("+")[0],
        "cuda_version": major * 1000 + minor * 10,
        "cxx11_abi": int(torch._C._GLIBCXX_USE_CXX11_ABI),
    }


def _validate_extension(module) -> None:
    built = module.build_info()
    for key, expected in _runtime_build_info().items():
        actual = built.get(key)
        if key == "cuda_version" and isinstance(actual, int):
            actual, expected = actual // 1000, expected // 1000
        if actual != expected:
            raise ValueError(
                f"{key} mismatch: extension {built.get(key)!r}, runtime {expected!r}"
            )
    for qualified in _REQUIRED_SCHEMAS:
        torch._C._dispatch_find_schema_or_throw(qualified, "")
    if not torch._C._dispatch_has_kernel_for_dispatch_key(
        "_mxfp8_thin_C::mxfp8_thin_gemm", "CUDA"
    ):
        raise ValueError("missing CUDA implementation: _mxfp8_thin_C::mxfp8_thin_gemm")


def _mxfp8_thin_gemm_fake(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    b_bias: torch.Tensor | None,
    size_n: int,
    size_k: int,
    mode: int = 0,
) -> torch.Tensor:
    return a.new_empty((a.shape[0], size_n))


def _mxfp8_prefill_gemm_fake(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    b_bias: torch.Tensor | None,
    size_n: int,
    size_k: int,
) -> torch.Tensor:
    return a.new_empty((a.shape[0], size_n))


def require_extension():
    """Return validated torch.ops._mxfp8_thin_C or raise RuntimeError."""
    global _OPS, _FAKES_REGISTERED
    if _OPS is not None:
        return _OPS
    try:
        module = importlib.import_module("vllm_sm80._mxfp8_thin_C")
        _validate_extension(module)
    except (
        ImportError,
        OSError,
        AttributeError,
        RuntimeError,
        ValueError,
        TypeError,
    ) as exc:
        raise RuntimeError(
            "VLLM_SM80_MXFP8_THIN requires the compiled vllm_sm80._mxfp8_thin_C "
            "extension. Build it CPU-only with "
            "csrc/mxfp8_thin/build_standalone.py --out vllm_sm80. "
            f"Detail: {exc}"
        ) from exc
    if not _FAKES_REGISTERED:
        torch.library.register_fake("_mxfp8_thin_C::mxfp8_thin_gemm")(
            _mxfp8_thin_gemm_fake
        )
        torch.library.register_fake("_mxfp8_thin_C::mxfp8_prefill_gemm")(
            _mxfp8_prefill_gemm_fake
        )
        _FAKES_REGISTERED = True
    _OPS = torch.ops._mxfp8_thin_C
    return _OPS


def mxfp8_thin_gemm(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    b_bias: torch.Tensor | None,
    size_n: int,
    size_k: int,
    mode: int = 0,
) -> torch.Tensor:
    ops = require_extension()
    return ops.mxfp8_thin_gemm(a, b_q_weight, b_scales, b_bias, size_n, size_k, mode)


def mxfp8_prefill_gemm(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    b_bias: torch.Tensor | None,
    size_n: int,
    size_k: int,
) -> torch.Tensor:
    ops = require_extension()
    return ops.mxfp8_prefill_gemm(a, b_q_weight, b_scales, b_bias, size_n, size_k)


def ensure_workspace(
    device_index: int,
    max_m: int = 24,
    max_n: int = 9216,
    max_split_k: int = 8,
) -> None:
    ops = require_extension()
    ops.ensure_workspace(device_index, max_m, max_n, max_split_k)
