# SPDX-License-Identifier: Apache-2.0
"""74-SM CMP 170HX hybrid dispatcher for _dsv41_dense_mxfp8_r5.so (ksplit_nobarrier / splitk_wide).

Reads Marlin-repacked weights & E8M0 scales directly (ZERO extra VRAM) with
per-stream isolated scratch buffers (100% CUDA-graph & multi-stream safe) and
cached E8M0 scale range validation (1 <= scale_byte <= 134).
Gated by VLLM_SM80_MXFP8_R5 (default "0"; set "1" to enable).
"""
from __future__ import annotations

import os
import weakref
from pathlib import Path
from typing import NamedTuple

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_SO_PATH = Path(__file__).with_name("_dsv41_dense_mxfp8_r5.so")
_OPS = None
_LOAD_FAILED = False
_LOGGED_READY = False

# Pre-allocated per-device pool of N_SLOTS (sentinel, splitk) buffers (~5.1 MiB/slot)
# so even streams first seen during CUDA graph capture get a dedicated, initialized slot
# without allocating during capture.
_N_SLOTS = 8
_POOL_BY_DEV: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
_STREAM_SLOT: dict[tuple[int, int], int] = {}
_SCALE_OK_CACHE: dict[tuple[int, int], bool] = {}


class Launch(NamedTuple):
    op: str
    config: int
    slices: int = 1


# Verified bit-exact (cos=1.000000 vs Marlin) launch configs from _dsv41_dense_mxfp8_r5.so,
# gated by min_m so mxfp8_thin V5.3 keeps the few M<=8 shapes where it is faster on 74 SMs.
TIERS_74SM: dict[tuple[int, int], tuple[int, tuple[tuple[int, Launch], ...]]] = {
    (5120, 1792): (  # qkv_a: r5 wins at M=1..48 (1.05x-3.28x)
        1,
        (
            (8, Launch("ksplit_nobarrier", 0, 4)),
            (16, Launch("ksplit_nobarrier", 14, 4)),
            (24, Launch("ksplit_nobarrier", 39, 3)),
            (32, Launch("ksplit_nobarrier", 49, 3)),
            (48, Launch("splitk_wide", 82, 8)),
        ),
    ),
    (1280, 8192): (  # wq_b: thin wins M<=8; r5 wins M=9..48 (1.10x-4.84x)
        9,
        (
            (16, Launch("ksplit_nobarrier", 17, 1)),
            (24, Launch("ksplit_nobarrier", 32, 1)),
            (32, Launch("ksplit_nobarrier", 42, 1)),
            (48, Launch("splitk", 61, 3)),
        ),
    ),
    (2048, 5120): (  # wo_b: r5 ties/wins M=1..48 (1.00x-3.72x)
        1,
        (
            (8, Launch("ksplit_nobarrier", 5, 1)),
            (16, Launch("ksplit_nobarrier", 13, 1)),
            (24, Launch("ksplit_nobarrier", 33, 1)),
            (32, Launch("ksplit_nobarrier", 43, 1)),
            (48, Launch("splitk", 60, 5)),
        ),
    ),
    (5120, 1152): (  # shared_w13: thin wins M<=4; r5 wins M=5..48 (1.06x-5.47x)
        5,
        (
            (8, Launch("ksplit_nobarrier", 7, 2)),
            (16, Launch("ksplit_nobarrier", 24, 5)),
            (24, Launch("ksplit_nobarrier", 37, 5)),
            (32, Launch("ksplit_nobarrier", 47, 5)),
            (48, Launch("splitk_wide", 82, 10)),
        ),
    ),
    (576, 5120): (  # shared_w2: r5 wins M=1..48 (1.00x-7.67x)
        1,
        (
            (8, Launch("ksplit_nobarrier", 1, 1)),
            (16, Launch("ksplit_nobarrier", 17, 1)),
            (24, Launch("ksplit_nobarrier", 32, 1)),
            (32, Launch("ksplit_nobarrier", 42, 1)),
            (48, Launch("splitk_wide", 84, 1)),
        ),
    ),
    (6144, 6400): (  # engram_wkv: thin wins M<=8; r5 wins M=9..32 (1.86x-2.13x)
        9,
        (
            (16, Launch("ksplit_nobarrier", 13, 1)),
            (24, Launch("ksplit_nobarrier", 33, 1)),
            (32, Launch("ksplit_nobarrier", 43, 1)),
        ),
    ),
}

_SENTINEL_ELEMENTS = max(
    n * (launch.slices - 1) * (((limit + 7) // 8) * 8)
    for (_, n), (_, tiers) in TIERS_74SM.items()
    for limit, launch in tiers
    if launch.op == "ksplit_nobarrier" and launch.slices > 1
)
_SPLITK_ELEMENTS = max(
    n * launch.slices * limit
    for (_, n), (_, tiers) in TIERS_74SM.items()
    for limit, launch in tiers
    if launch.op != "ksplit_nobarrier" and launch.slices > 1
)


def enabled() -> bool:
    return os.environ.get("VLLM_SM80_MXFP8_R5", "0").strip().lower() in ("1", "true", "yes", "on")


def _get_ops():
    global _OPS, _LOAD_FAILED, _LOGGED_READY
    if _OPS is not None:
        return _OPS
    if _LOAD_FAILED or not _SO_PATH.is_file():
        _LOAD_FAILED = True
        return None
    try:
        torch.ops.load_library(str(_SO_PATH))
        _OPS = torch.ops._dsv41_dense_mxfp8
        if not _LOGGED_READY:
            _LOGGED_READY = True
            logger.info(
                "SM80 dense_mxfp8_r5 active (%s, %d slots x %.2f MiB)",
                _SO_PATH.name,
                _N_SLOTS,
                (_SENTINEL_ELEMENTS + _SPLITK_ELEMENTS) * 4 / 2**20,
            )
        return _OPS
    except Exception as exc:
        logger.warning("Failed to load %s: %s", _SO_PATH, exc)
        _LOAD_FAILED = True
        return None


def select_launch(m: int, k: int, n: int) -> Launch | None:
    entry = TIERS_74SM.get((k, n))
    if entry is None:
        return None
    min_m, tiers = entry
    if m < min_m:
        return None
    for limit, launch in tiers:
        if m <= limit:
            return launch
    return None


def _ensure_pool(device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
    dev_idx = int(device.index) if device.index is not None else 0
    pool = _POOL_BY_DEV.get(dev_idx)
    if pool is not None:
        return pool
    if torch.cuda.is_current_stream_capturing():
        return None
    pool = [
        (
            torch.full((_SENTINEL_ELEMENTS,), -1, dtype=torch.int32, device=device).view(torch.float32),
            torch.empty((_SPLITK_ELEMENTS,), dtype=torch.float32, device=device),
        )
        for _ in range(_N_SLOTS)
    ]
    _POOL_BY_DEV[dev_idx] = pool
    return pool


def _stream_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor] | None:
    pool = _ensure_pool(device)
    if pool is None:
        return None
    dev_idx = int(device.index) if device.index is not None else 0
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    key = (dev_idx, stream_id)
    slot = _STREAM_SLOT.get(key)
    if slot is None:
        used = {s for (d, _), s in _STREAM_SLOT.items() if d == dev_idx}
        for cand in range(_N_SLOTS):
            if cand not in used:
                slot = cand
                break
        if slot is None:
            slot = (stream_id >> 4) % _N_SLOTS
        _STREAM_SLOT[key] = slot
    return pool[slot]


def _scale_ok(weight_scale: torch.Tensor) -> bool:
    key = (int(weight_scale.data_ptr()), id(weight_scale))
    ok = _SCALE_OK_CACHE.get(key)
    if ok is not None:
        return ok
    if torch.cuda.is_current_stream_capturing():
        return False
    sb = weight_scale.view(torch.uint8)
    ok = bool(((sb >= 1) & (sb <= 134)).all().item())
    _SCALE_OK_CACHE[key] = ok
    weakref.finalize(weight_scale, _SCALE_OK_CACHE.pop, key, None)
    return ok


def try_apply(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    size_n: int,
    size_k: int,
) -> torch.Tensor | None:
    if bias is not None or not enabled():
        return None
    m = x.size(0)
    launch = select_launch(m, size_k, size_n)
    if launch is None:
        return None
    if (
        not x.is_contiguous()
        or x.data_ptr() % 16 != 0
        or weight.data_ptr() % 16 != 0
        or weight_scale.data_ptr() % 16 != 0
        or not weight.is_contiguous()
        or not weight_scale.is_contiguous()
        or weight.shape != (size_k // 16, 4 * size_n)
        or weight_scale.shape != (size_k // 32, size_n)
    ):
        return None
    ops = _get_ops()
    if ops is None:
        return None
    if not _scale_ok(weight_scale):
        return None
    bufs = _stream_scratch(x.device)
    if bufs is None:
        return None
    sentinel, splitk = bufs
    out = torch.empty((m, size_n), dtype=x.dtype, device=x.device)
    scale_u8 = weight_scale.view(torch.uint8)
    kern = getattr(ops, launch.op)
    if launch.op == "ksplit_nobarrier":
        kern(x, weight, scale_u8, out, sentinel, launch.config)
    else:
        kern(x, weight, scale_u8, out, splitk, launch.config, launch.slices)
    return out
