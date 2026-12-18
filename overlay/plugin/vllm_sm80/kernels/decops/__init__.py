# SPDX-License-Identifier: Apache-2.0
"""Python interface and CUDA-graph-safe workspaces for sm_80 decops kernels.

Exposes the four optimized DeepSeek-V4.1-Flash decode & prefill micro-kernels
implemented in ``vllm_sm80._decops_C``:
  1. Single-launch fused MoE Gate + Top-K Route (``fused_gate_route``) &
     warp-register prefill Top-K Route (``fast_route``).
  2. Split-K decode + high-occupancy prefill grouped MXFP8 ``wo_a`` GEMM
     (``wo_a_grouped_fast``).
  3. BF16x3 Tensor Core mHC post+prenorm Kernel A with reduced-KS prefill
     (``mhc_post_prenorm_fast``, ``mhc_prenorm_hb_for``).
  4. Skinny-M BF16 -> FP32/BF16 Thin GEMM for ``lm_head`` & ``markov_w2``
     (``bf16_thin_gemm_fast``).
"""

from __future__ import annotations

import functools
from typing import Any

import torch

_EXT: Any = None
_ROUTER_WS: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_WOA_WS: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_SM80_CACHE: dict[int, bool] = {}

_ROUTER_MAX_M = 64
_ROUTER_MAX_E = 384
_ROUTER_MAX_SPLIT_K = 10
_ROUTER_LOCK_SLOTS = 64

_WOA_MAX_M = 16
_WOA_MAX_N = 4096
_WOA_SPLIT_K = 8
_WOA_LOCK_SLOTS = 256


def _load_ext():
    global _EXT
    if _EXT is None:
        from vllm_sm80 import _decops_C

        _EXT = _decops_C
    return _EXT


@functools.cache
def ext_available() -> bool:
    try:
        _load_ext()
        return True
    except Exception:
        return False


def _dev_idx(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _is_sm80(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = _dev_idx(device)
    if idx not in _SM80_CACHE:
        _SM80_CACHE[idx] = torch.cuda.get_device_capability(idx) == (8, 0)
    return _SM80_CACHE[idx]


def _router_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = _dev_idx(device)
    ws = _ROUTER_WS.get(idx)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "decops router workspace must be allocated before CUDA graph capture "
                "(call decops.ensure_workspaces(device))"
            )
        part = torch.empty(
            _ROUTER_MAX_SPLIT_K * _ROUTER_MAX_M * _ROUTER_MAX_E,
            dtype=torch.float64,
            device=device,
        )
        logits_f64 = torch.empty(
            _ROUTER_MAX_M * _ROUTER_MAX_E,
            dtype=torch.float64,
            device=device,
        )
        locks = torch.zeros(_ROUTER_LOCK_SLOTS, dtype=torch.int32, device=device)
        ws = (part, logits_f64, locks)
        _ROUTER_WS[idx] = ws
    return ws


def _woa_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    idx = _dev_idx(device)
    ws = _WOA_WS.get(idx)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "decops wo_a workspace must be allocated before CUDA graph capture "
                "(call decops.ensure_workspaces(device))"
            )
        part = torch.empty(
            _WOA_SPLIT_K * _WOA_MAX_M * _WOA_MAX_N,
            dtype=torch.float32,
            device=device,
        )
        locks = torch.zeros(_WOA_LOCK_SLOTS, dtype=torch.int32, device=device)
        ws = (part, locks)
        _WOA_WS[idx] = ws
    return ws


def ensure_workspaces(device: torch.device | str | int | None = None) -> None:
    """Pre-allocate per-device scratch & zeroed lock counters before graph capture."""
    if device is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(device, int):
        dev = torch.device("cuda", device)
    else:
        dev = torch.device(device)
    _router_workspace(dev)
    _woa_workspace(dev)


# ---------------------------------------------------------------------------
# 1. Single-launch Fused MoE Gate + Top-K Route (M <= 64) & Fast Route
# ---------------------------------------------------------------------------


def can_fused_gate_route(
    x: torch.Tensor,
    weight_bf16: torch.Tensor,
    top_k: int,
) -> bool:
    if not ext_available():
        return False
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() == 2
        and 0 < x.shape[0] <= _ROUTER_MAX_M
        and x.stride(1) == 1
        and (x.stride(0) % 8 == 0)
        and (x.data_ptr() % 16 == 0)
        and _is_sm80(x.device)
    ):
        return False
    E, K = weight_bf16.shape
    if not (
        weight_bf16.is_cuda
        and weight_bf16.dtype == torch.bfloat16
        and weight_bf16.is_contiguous()
        and (weight_bf16.data_ptr() % 16 == 0)
        and K == x.shape[1]
    ):
        return False
    if (E == 384 and top_k == 6) or (E == 128 and top_k == 3):
        return (K % 128 == 0) and (K >= 1024)
    return False


def fused_gate_route(
    x: torch.Tensor,
    weight_bf16: torch.Tensor,
    bias: torch.Tensor,
    bias_vl: torch.Tensor | None,
    input_ids: torch.Tensor | None,
    top_k: int,
    sentinel_lo: int,
    sentinel_hi: int,
    scale: float,
    eps: float = 1e-20,
    row_live: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    M = x.shape[0]
    out_w = torch.empty(M, top_k, dtype=torch.float32, device=x.device)
    out_ids = torch.empty(M, top_k, dtype=torch.int32, device=x.device)
    if M == 0:
        return out_w, out_ids
    bias_f32 = bias if (bias.dtype == torch.float32 and bias.is_contiguous()) else bias.float().contiguous()
    if bias_vl is not None and input_ids is not None and sentinel_lo > 0:
        bvl_f32 = (
            bias_vl
            if (bias_vl.dtype == torch.float32 and bias_vl.is_contiguous())
            else bias_vl.float().contiguous()
        )
        toks = input_ids if input_ids.is_contiguous() else input_ids.contiguous()
    else:
        bvl_f32 = None
        toks = None
        sentinel_lo = 0
        sentinel_hi = 0
    part, logits_f64, locks = _router_workspace(x.device)
    _load_ext().fused_gate_route(
        x, weight_bf16, bias_f32, bvl_f32, toks, row_live,
        part, logits_f64, locks, out_w, out_ids,
        int(top_k), int(sentinel_lo), int(sentinel_hi), float(scale), float(eps),
    )
    return out_w, out_ids


def can_fast_route(logits: torch.Tensor, bias: torch.Tensor, top_k: int) -> bool:
    if not ext_available():
        return False
    return (
        logits.is_cuda
        and logits.dtype == torch.float32
        and logits.dim() == 2
        and logits.stride(1) == 1
        and logits.shape[1] <= 512
        and top_k in (3, 6)
        and bias.is_cuda
        and _is_sm80(logits.device)
    )


def fast_route(
    logits: torch.Tensor,
    bias: torch.Tensor,
    bias_vl: torch.Tensor | None,
    input_ids: torch.Tensor | None,
    top_k: int,
    sentinel_lo: int,
    sentinel_hi: int,
    scale: float,
    eps: float = 1e-20,
    row_live: torch.Tensor | None = None,
    fp64_weights: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    M = logits.shape[0]
    out_w = torch.empty(M, top_k, dtype=torch.float32, device=logits.device)
    out_ids = torch.empty(M, top_k, dtype=torch.int32, device=logits.device)
    if M == 0:
        return out_w, out_ids
    bias_f32 = bias if (bias.dtype == torch.float32 and bias.is_contiguous()) else bias.float().contiguous()
    if bias_vl is not None and input_ids is not None and sentinel_lo > 0:
        bvl_f32 = (
            bias_vl
            if (bias_vl.dtype == torch.float32 and bias_vl.is_contiguous())
            else bias_vl.float().contiguous()
        )
        toks = input_ids if input_ids.is_contiguous() else input_ids.contiguous()
    else:
        bvl_f32 = None
        toks = None
        sentinel_lo = 0
        sentinel_hi = 0
    _load_ext().fast_route(
        logits, bias_f32, bvl_f32, toks, row_live,
        out_w, out_ids,
        int(top_k), int(sentinel_lo), int(sentinel_hi), float(scale), float(eps),
        bool(fp64_weights),
    )
    return out_w, out_ids


# ---------------------------------------------------------------------------
# 2. Grouped MXFP8 wo_a GEMM (Decode Split-K + High-Occupancy Prefill)
# ---------------------------------------------------------------------------


def can_wo_a_cuda(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> bool:
    if not ext_available():
        return False
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() == 3
        and x.stride(2) == 1
        and (x.stride(0) % 8 == 0)
        and (x.stride(1) % 8 == 0)
        and (x.data_ptr() % 16 == 0)
        and _is_sm80(x.device)
    ):
        return False
    _, G, D = x.shape
    N_total = weight.shape[0]
    if G < 1 or N_total % G != 0 or N_total > _WOA_MAX_N:
        return False
    R = N_total // G
    return (
        weight.is_cuda
        and weight.dtype == torch.uint8
        and weight.is_contiguous()
        and (weight.data_ptr() % 16 == 0)
        and scale.is_cuda
        and scale.dtype == torch.uint8
        and scale.is_contiguous()
        and R % 128 == 0
        and D % 256 == 0
    )


def wo_a_grouped_fast(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    M = x.shape[0]
    N_total = weight.shape[0]
    out = torch.empty(M, N_total, dtype=x.dtype, device=x.device)
    if M == 0:
        return out
    part, locks = _woa_workspace(x.device)
    _load_ext().wo_a_grouped(x, weight, scale, out, part, locks)
    return out


# ---------------------------------------------------------------------------
# 3. mHC Post + Prenorm Kernel A (BF16x3 TC, FP32 acc, reduced-KS prefill)
# ---------------------------------------------------------------------------


def can_mhc_prenorm_fast(res: torch.Tensor, fn: torch.Tensor) -> bool:
    if not ext_available():
        return False
    if not (
        res.is_cuda
        and res.dtype == torch.bfloat16
        and res.dim() == 3
        and res.shape[1] == 4
        and res.is_contiguous()
        and (res.data_ptr() % 16 == 0)
        and _is_sm80(res.device)
    ):
        return False
    H = res.shape[2]
    return (
        fn.is_cuda
        and fn.dtype == torch.float32
        and fn.is_contiguous()
        and (fn.data_ptr() % 16 == 0)
        and fn.shape == (24, 4 * H)
        and H % 32 == 0
    )


def mhc_prenorm_hb_for(M: int, hidden: int) -> int:
    return int(_load_ext().mhc_prenorm_hb_for(int(M), int(hidden)))


def mhc_post_prenorm_fast(
    x: torch.Tensor,
    res: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    fn: torch.Tensor,
    rc: torch.Tensor,
    mix: torch.Tensor,
    sqr: torch.Tensor,
    *,
    has_post: bool = True,
    bf16_x3: bool = True,
) -> None:
    _load_ext().mhc_post_prenorm(
        x, res, post, comb, fn, rc, mix, sqr, bool(has_post), bool(bf16_x3)
    )


# ---------------------------------------------------------------------------
# 4. Skinny-M BF16 -> FP32/BF16 Head Thin GEMM (lm_head & markov_w2)
# ---------------------------------------------------------------------------


def can_bf16_thin_gemm(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if not ext_available():
        return False
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() == 2
        and 0 < x.shape[0] <= 32
        and x.stride(1) == 1
        and (x.stride(0) % 8 == 0)
        and (x.data_ptr() % 16 == 0)
        and weight.is_cuda
        and weight.dtype == torch.bfloat16
        and weight.dim() == 2
        and weight.is_contiguous()
        and (weight.data_ptr() % 16 == 0)
        and weight.shape[1] == x.shape[1]
        and (weight.shape[1] % 128 == 0)
        and weight.shape[0] >= 4096
        and _is_sm80(x.device)
    ):
        return False
    # markov_w2_slice (K <= 1024): strictly faster than cuBLAS across all M=1..32 (1.14-1.24x).
    # lm_head (K > 1024): strictly faster at M <= 2 (1.10x) and M >= 12 (1.06x);
    # M = 3..11 stays on cuBLAS where both sit at the 1420 GB/s HBM2e floor.
    M, K = x.shape
    return (K <= 1024) or (M <= 2) or (M >= 12)


def bf16_thin_gemm_fast(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    out = torch.empty(x.shape[0], weight.shape[0], dtype=out_dtype, device=x.device)
    if x.shape[0] == 0:
        return out
    _load_ext().bf16_thin_gemm(x, weight, out)
    return out


# ---------------------------------------------------------------------------
# 5. Native CUDA mHC Delayed Finish v2 FP32 (PART 0/1/2, Decode + Prefill)
# ---------------------------------------------------------------------------


def can_mhc_finish_v2_fp32(
    mix: torch.Tensor,
    sqr: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rc: torch.Tensor,
    pre_in: torch.Tensor,
    nw: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    next_pre: torch.Tensor,
    layer_input: torch.Tensor,
    *,
    has_pre_in: bool = True,
    has_norm: bool = True,
    part: int = 0,
) -> bool:
    if not ext_available():
        return False
    ext = _load_ext()
    if not hasattr(ext, "mhc_finish_v2_fp32"):
        return False
    if part not in (0, 1, 2):
        return False
    if not (
        rc.is_cuda
        and rc.dtype == torch.bfloat16
        and rc.dim() == 3
        and rc.shape[1] == 4
        and (rc.shape[2] % 8 == 0)
        and rc.stride(2) == 1
        and (rc.stride(1) % 8 == 0)
        and (rc.stride(0) % 8 == 0)
        and (rc.data_ptr() % 16 == 0)
        and _is_sm80(rc.device)
    ):
        return False
    if not (
        mix.is_cuda
        and mix.dtype == torch.float32
        and mix.dim() == 3
        and mix.shape[2] == 24
        and mix.stride(2) == 1
        and (mix.stride(1) % 4 == 0)
        and (mix.stride(0) % 4 == 0)
        and (mix.data_ptr() % 16 == 0)
        and sqr.is_cuda
        and sqr.dtype == torch.float32
        and sqr.dim() == 2
        and hc_scale.is_cuda
        and hc_scale.dtype == torch.float32
        and hc_scale.is_contiguous()
        and hc_base.is_cuda
        and hc_base.dtype == torch.float32
        and hc_base.is_contiguous()
    ):
        return False
    if part in (0, 1):
        comb_ok = (
            comb.is_cuda
            and comb.dtype == torch.float32
            and (
                (comb.dim() == 2 and comb.stride(1) == 1)
                or (comb.dim() == 3 and comb.stride(1) == 4 and comb.stride(2) == 1)
            )
            and (comb.stride(0) % 4 == 0)
            and (comb.data_ptr() % 16 == 0)
        )
        post_ok = (
            post.is_cuda
            and post.dtype == torch.float32
            and (post.dim() in (2, 3))
            and post.stride(1) == 1
        )
        pre_ok = (
            next_pre.is_cuda
            and next_pre.dtype == torch.float32
            and next_pre.dim() == 2
            and next_pre.stride(1) == 1
        )
        if not (comb_ok and post_ok and pre_ok):
            return False
    if part in (0, 2):
        li_ok = (
            layer_input.is_cuda
            and layer_input.dtype == torch.bfloat16
            and layer_input.dim() == 2
            and layer_input.stride(1) == 1
            and (layer_input.stride(0) % 8 == 0)
            and (layer_input.data_ptr() % 16 == 0)
        )
        if not li_ok:
            return False
        if has_pre_in:
            if not (
                pre_in.is_cuda
                and pre_in.dtype == torch.float32
                and pre_in.dim() == 2
                and pre_in.stride(1) == 1
                and (pre_in.stride(0) % 4 == 0)
                and (pre_in.data_ptr() % 16 == 0)
            ):
                return False
        if has_norm:
            if not (
                nw.is_cuda
                and nw.dtype == torch.bfloat16
                and nw.is_contiguous()
                and (nw.data_ptr() % 16 == 0)
            ):
                return False
    return True


def mhc_finish_v2_fp32(
    mix: torch.Tensor,
    sqr: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rc: torch.Tensor,
    pre_in: torch.Tensor,
    nw: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    next_pre: torch.Tensor,
    layer_input: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    hc_post_mult_value: float,
    norm_eps: float,
    sinkhorn_repeat: int,
    has_pre_in: bool,
    has_norm: bool,
    part: int = 0,
) -> None:
    _load_ext().mhc_finish_v2_fp32(
        mix, sqr, hc_scale, hc_base, rc, pre_in, nw,
        post, comb, next_pre, layer_input,
        float(rms_eps), float(hc_eps), float(hc_post_mult_value), float(norm_eps),
        int(sinkhorn_repeat), bool(has_pre_in), bool(has_norm), int(part),
    )


# ---------------------------------------------------------------------------
# 6. Native CUDA SIMT mHC Post + Prenorm Decode (M <= 64, HB=32)
# ---------------------------------------------------------------------------


def can_mhc_glu_post_prenorm(
    x: torch.Tensor,
    res: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    fn: torch.Tensor,
    rc: torch.Tensor,
    mix: torch.Tensor,
    sqr: torch.Tensor,
    *,
    has_post: bool = True,
) -> bool:
    if not ext_available():
        return False
    ext = _load_ext()
    if not hasattr(ext, "mhc_glu_post_prenorm"):
        return False
    if not (
        res.is_cuda
        and res.dtype == torch.bfloat16
        and res.dim() == 3
        and 0 < res.shape[0] <= 64
        and res.shape[1] == 4
        and (res.shape[2] % 32 == 0)
        and res.is_contiguous()
        and (res.data_ptr() % 16 == 0)
        and _is_sm80(res.device)
    ):
        return False
    M, _, H = res.shape
    ks = H // 32
    if not (
        fn.is_cuda
        and fn.dtype == torch.float32
        and fn.is_contiguous()
        and (fn.data_ptr() % 16 == 0)
        and fn.shape == (24, 4 * H)
        and rc.is_cuda
        and rc.dtype == torch.bfloat16
        and rc.is_contiguous()
        and (rc.data_ptr() % 16 == 0)
        and rc.shape == (M, 4, H)
        and mix.is_cuda
        and mix.dtype == torch.float32
        and mix.is_contiguous()
        and mix.shape == (ks, M, 24)
        and sqr.is_cuda
        and sqr.dtype == torch.float32
        and sqr.is_contiguous()
        and sqr.shape == (ks, M)
    ):
        return False
    if has_post:
        if not (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and (x.data_ptr() % 16 == 0)
            and x.shape == (M, H)
            and post.is_cuda
            and post.dtype == torch.float32
            and post.is_contiguous()
            and (post.data_ptr() % 16 == 0)
            and post.numel() >= M * 4
            and comb.is_cuda
            and comb.dtype == torch.float32
            and comb.is_contiguous()
            and (comb.data_ptr() % 16 == 0)
            and comb.numel() >= M * 16
        ):
            return False
    return True


def mhc_glu_post_prenorm(
    x: torch.Tensor,
    res: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    fn: torch.Tensor,
    rc: torch.Tensor,
    mix: torch.Tensor,
    sqr: torch.Tensor,
    *,
    has_post: bool = True,
    round_mix: bool = False,
    fp64_acc: bool = False,
) -> None:
    _load_ext().mhc_glu_post_prenorm(
        x, res, post, comb, fn, rc, mix, sqr,
        bool(has_post), bool(round_mix), bool(fp64_acc),
    )
