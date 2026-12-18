# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM hook routing skinny-M (M <= 24) Marlin MXFP8 dense linears to _mxfp8_thin_C.

Gated by VLLM_SM80_MXFP8_THIN=1. Reads Marlin-repacked weights and scales
directly (ZERO extra VRAM) and falls back seamlessly to upstream
apply_mxfp8_marlin_linear for M > VLLM_SM80_MXFP8_THIN_MAX_M (default 24)
or any non-BF16/unsupported tensor.

Registered through direct_register_custom_op("sm80_mxfp8_linear") so
torch.compile / Dynamo traces a single symbolic-shape-safe graph node without
SymInt specialization or graph breaks across decode (CUDA graphs) and prefill.
"""

from __future__ import annotations

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.torch_utils import direct_register_custom_op

from .extension import ensure_workspace, require_extension

logger = init_logger(__name__)

_OP_REGISTERED = False
_HOOKED = False


def _sm80_mxfp8_linear_impl(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    size_n: int,
    size_k: int,
) -> torch.Tensor:
    reshaped_x = input.reshape(-1, input.shape[-1])
    m = reshaped_x.size(0)
    max_m = min(24, int(envs.VLLM_SM80_MXFP8_THIN_MAX_M))
    common_ok = (
        reshaped_x.dtype == torch.bfloat16
        and weight.dtype == torch.int32
        and weight_scale.dtype == torch.float8_e8m0fnu
        and weight.is_cuda
        and (bias is None or bias.dtype == torch.bfloat16)
    )

    if common_ok and m <= 48:
        from . import dense_r5

        r5_out = dense_r5.try_apply(
            reshaped_x, weight, weight_scale, bias, size_n, size_k
        )
        if r5_out is not None:
            return r5_out.reshape(input.shape[:-1] + (size_n,))

    if (
        envs.VLLM_SM80_MXFP8_THIN
        and common_ok
        and m <= max_m
        and size_k % 32 == 0
        and not (m > 8 and size_k * size_n >= 32_000_000)
    ):
        mode = int(envs.VLLM_SM80_MXFP8_THIN_MODE)
        out = torch.ops._mxfp8_thin_C.mxfp8_thin_gemm(
            reshaped_x,
            weight,
            weight_scale,
            bias,
            size_n,
            size_k,
            mode,
        )
        return out.reshape(input.shape[:-1] + (size_n,))

    if (
        envs.VLLM_SM80_MXFP8_PREFILL
        and common_ok
        and m >= int(envs.VLLM_SM80_MXFP8_PREFILL_MIN_M)
        and size_k % 64 == 0
        and (weight.size(1) // 4) % 128 == 0
        and not (size_k >= 5120 and size_n >= 1792)
    ):
        out = torch.ops._mxfp8_thin_C.mxfp8_prefill_gemm(
            reshaped_x,
            weight,
            weight_scale,
            bias,
            size_n,
            size_k,
        )
        return out.reshape(input.shape[:-1] + (size_n,))

    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
        apply_mxfp8_marlin_linear,
    )

    return apply_mxfp8_marlin_linear(
        input=input,
        weight=weight,
        weight_scale=weight_scale,
        workspace=None,
        size_n=size_n,
        size_k=size_k,
        bias=bias,
    )


def _sm80_mxfp8_linear_fake(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    size_n: int,
    size_k: int,
) -> torch.Tensor:
    return input.new_empty(input.shape[:-1] + (size_n,))


def _ensure_custom_op() -> None:
    global _OP_REGISTERED
    if _OP_REGISTERED:
        return
    if not hasattr(torch.ops.vllm, "sm80_mxfp8_linear"):
        direct_register_custom_op(
            "sm80_mxfp8_linear",
            _sm80_mxfp8_linear_impl,
            fake_impl=_sm80_mxfp8_linear_fake,
        )
    _OP_REGISTERED = True


def _patched_apply_weights(
    self,
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.ops.vllm.sm80_mxfp8_linear(
        x,
        layer.weight,
        layer.weight_scale,
        bias,
        layer.output_size_per_partition,
        layer.input_size_per_partition,
    )


def install() -> bool:
    """Install the MarlinMxfp8LinearKernel.apply_weights hook if enabled.

    Idempotent. Validates the compiled extension immediately so missing/mismatched
    binaries fail fast at startup.
    """
    global _HOOKED
    if not (envs.VLLM_SM80_MXFP8_THIN or envs.VLLM_SM80_MXFP8_PREFILL):
        return False
    if _HOOKED:
        return True

    require_extension()
    _ensure_custom_op()

    from vllm.model_executor.kernels.linear.mxfp8.marlin import (
        MarlinMxfp8LinearKernel,
    )

    if not hasattr(MarlinMxfp8LinearKernel, "_orig_apply_weights"):
        MarlinMxfp8LinearKernel._orig_apply_weights = (
            MarlinMxfp8LinearKernel.apply_weights
        )
    MarlinMxfp8LinearKernel.apply_weights = _patched_apply_weights
    _HOOKED = True
    logger.info_once(
        "sm_80 skinny-M MXFP8 dense kernel enabled "
        "(VLLM_SM80_MXFP8_THIN=1, max_m=%d, mode=%d; zero extra VRAM).",
        min(24, int(envs.VLLM_SM80_MXFP8_THIN_MAX_M)),
        int(envs.VLLM_SM80_MXFP8_THIN_MODE),
        scope="global",
    )
    return True


def uninstall() -> None:
    """Restore upstream MarlinMxfp8LinearKernel.apply_weights (for A/B tests)."""
    global _HOOKED
    from vllm.model_executor.kernels.linear.mxfp8.marlin import (
        MarlinMxfp8LinearKernel,
    )

    orig = getattr(MarlinMxfp8LinearKernel, "_orig_apply_weights", None)
    if orig is not None:
        MarlinMxfp8LinearKernel.apply_weights = orig
    _HOOKED = False


def warmup_from_worker(worker) -> bool:
    """Pre-allocate persistent split-K scratch before CUDA graph capture."""
    if not envs.VLLM_SM80_MXFP8_THIN:
        return False
    require_extension()
    device = getattr(worker, "device", None)
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    ensure_workspace(dev_idx, max_m=24, max_n=9216, max_split_k=8)
    logger.info(
        "Warmed up sm_80 skinny-M MXFP8 split-K workspace on cuda:%d.",
        dev_idx,
    )
    return True
