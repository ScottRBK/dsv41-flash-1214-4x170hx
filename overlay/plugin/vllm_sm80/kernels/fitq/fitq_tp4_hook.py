# SPDX-License-Identifier: Apache-2.0
"""FITQ 1.0 SyAv (codebook=5) SM80 TP4 routed-expert hook for vllm_sm80.

Bridges Exl3MoEMethod / Exl3Experts to the zero-spill SM80 INT8-TC FITQ 1.0
SyAv kernels (`_a4nx_tp4_i640_C.so`, `_a4nx_tp4_i512_C.so`, optional `_i384_C.so`)
and the coalesced SM80 `H_8` butterfly pre-rotation kernel (`librot1024_h8.so`) for
exact `rot_in=1024` (`H_1024 = (I_8 x H_128) o (H_8 x I_128)`).

Environment variables (VLLM_FITQ_* survive serve_work.sh env filtering; A4NX_* kept as fallback):
  - VLLM_FITQ_LIB_DIR        : dir containing _a4nx_tp4_i{640,512}_C.so and librot1024_h8.so
                               (default: this package directory)
  - VLLM_FITQ_DISPATCH_TABLE : path to per-(I, M) decode dispatch table JSON
                               (default: <lib_dir>/dispatch_table.json if present)
  - VLLM_FITQ_ACT            : "i8" (default, FORMAT.md §9.2) or "i8b"
  - VLLM_FITQ_I{640,512}_VARIANT : override default decode variant
  - VLLM_FITQ_DECODE_MAX_ROWS    : max decode rows (default 64)
  - VLLM_FITQ_PREFILL_ROWS       : max prefill rows per chunk (default 2048)

Zero silent fallback: any shape, codebook, unit, rotation, alignment, or runtime
mismatch raises RuntimeError.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger("vllm_sm80.kernels.fitq")

HIDDEN = 5120
TOPK = 6
EXPERTS = 384

FITQ_MARKER_U32 = 0x46495451      # ASCII "FITQ"
FITQ_MARKER_I32 = 1179210833      # 0x46495451 as signed int32
LEGACY_A4NX_MARKER_U32 = 0x83DCD12D
CODEBOOK_FITQ = 5

SUPPORTED_WIDTHS = (640, 512, 384)
VALID_ACTS = ("i8", "i8b")
VALID_VARIANTS_BY_WIDTH: dict[int, tuple[str, ...]] = {
    640: ("t1c4", "t1c6", "t1d1c4", "t1d4c4", "base"),
    512: ("t2c4", "t2c6", "t1c4", "t1c6", "t1d1c4", "t1d4c4", "t2d1c4", "t2d4c4", "t4c4", "base"),
    384: ("t1c4", "t1c6", "t1d1c4", "t1d4c4", "t3c4", "base"),
}
DEFAULT_VARIANT_BY_WIDTH: dict[int, str] = {
    640: "t1c4",
    512: "t2c4",
    384: "t1c4",
}
RATE_KEYS_FITQ: dict[tuple[int, int, int], int] = {
    (40, 40, 40): 261,  # uniform t2p5 (2.5 bpw)
    (48, 48, 48): 262,  # uniform t3   (3.0 bpw)
    (40, 40, 48): 357,  # split t2p5dt3 (gate/up 2.5, down 3.0)
}
CANONICAL_UNIT_BY_BITS_X2: dict[int, float] = {
    5: 0.020539404824376106,  # t2p5
    6: 0.02089974470436573,   # t3
}

_OPS_BY_WIDTH: dict[int, Any] = {}
_MODE_BY_WIDTH: dict[int, tuple[str, str]] = {}
_ACTIVE_VARIANT_BY_WIDTH: dict[int, str] = {}
_ROT1024_OPS: Any = None
_DISPATCH_TABLE: dict[int, list[tuple[int, str]]] | None = None
_PREFILL_DISPATCH_TABLE: dict[int, list[tuple[int, str]]] | None = None
_WS_BY_DEV: dict[int, torch.Tensor] = {}
_ONES_BY_DEV: dict[int, torch.Tensor] = {}
_ROT_BUF_BY_DEV: dict[int, torch.Tensor] = {}
_BUILT: list[dict[str, Any]] = []


def _env(primary: str, fallback: str = "", default: str = "") -> str:
    val = os.environ.get(primary, "").strip()
    if val:
        return val
    if fallback:
        val = os.environ.get(fallback, "").strip()
        if val:
            return val
    return default


def lib_dir() -> Path:
    raw = _env("VLLM_FITQ_LIB_DIR", "A4NX_LIB_DIR")
    return Path(raw) if raw else Path(__file__).resolve().parent


def decode_max_rows() -> int:
    val = int(_env("VLLM_FITQ_DECODE_MAX_ROWS", "A4NX_DECODE_MAX_ROWS", "64"))
    if val <= 0:
        raise RuntimeError(f"FITQ TP4: decode_max_rows must be > 0, got {val}")
    return val


def prefill_max_rows() -> int:
    val = int(
        _env(
            "VLLM_FITQ_PREFILL_ROWS",
            "A4NX_PREFILL_ROWS",
            os.environ.get("VLLM_EXL3_TC_PREFILL_ROWS", "2048"),
        )
    )
    if val <= 0:
        raise RuntimeError(f"FITQ TP4: prefill_max_rows must be > 0, got {val}")
    return val


def resolve_mode(width: int) -> tuple[str, str]:
    if width not in SUPPORTED_WIDTHS:
        raise RuntimeError(f"FITQ TP4: unsupported width {width}; expected one of {SUPPORTED_WIDTHS}")
    act = _env("VLLM_FITQ_ACT", "A4NX_ACT", "i8").lower()
    if act not in VALID_ACTS:
        raise RuntimeError(f"FITQ TP4: act must be in {VALID_ACTS}, got {act!r}")
    variant = _env(
        f"VLLM_FITQ_I{width}_VARIANT",
        f"A4NX_I{width}_VARIANT",
        DEFAULT_VARIANT_BY_WIDTH[width],
    ).lower()
    allowed = VALID_VARIANTS_BY_WIDTH[width]
    if variant not in allowed:
        raise RuntimeError(f"FITQ TP4: variant {variant!r} invalid for I={width} (allowed: {allowed})")
    return act, variant


def _parse_section(section: dict[str, Any]) -> dict[int, list[tuple[int, str]]]:
    parsed: dict[int, list[tuple[int, str]]] = {}
    for wk, row_map in section.items():
        w = int(wk)
        if w not in VALID_VARIANTS_BY_WIDTH or not isinstance(row_map, dict):
            continue
        allowed = VALID_VARIANTS_BY_WIDTH[w]
        entries: list[tuple[int, str]] = []
        for mk, var in row_map.items():
            if not isinstance(var, str):
                continue
            if var not in allowed:
                raise RuntimeError(
                    f"FITQ TP4: dispatch table variant {var!r} invalid for I={w} (allowed: {allowed})"
                )
            entries.append((int(mk), var))
        if entries:
            entries.sort(key=lambda pair: pair[0])
            parsed[w] = entries
    return parsed


def _load_dispatch_table() -> dict[int, list[tuple[int, str]]]:
    global _DISPATCH_TABLE, _PREFILL_DISPATCH_TABLE
    if _DISPATCH_TABLE is not None:
        return _DISPATCH_TABLE
    raw = _env("VLLM_FITQ_DISPATCH_TABLE", "A4NX_DISPATCH_TABLE")
    if raw.lower() in ("0", "none", "off"):
        _DISPATCH_TABLE = {}
        _PREFILL_DISPATCH_TABLE = {}
        return _DISPATCH_TABLE
    p = Path(raw) if raw else (lib_dir() / "dispatch_table.json")
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        _DISPATCH_TABLE = _parse_section(data.get("decode", {}))
        _PREFILL_DISPATCH_TABLE = _parse_section(data.get("prefill", {}))
    elif raw:
        raise RuntimeError(f"FITQ TP4: dispatch table file not found: {p}")
    else:
        _DISPATCH_TABLE = {}
        _PREFILL_DISPATCH_TABLE = {}
    return _DISPATCH_TABLE


def _select_from_entries(entries: list[tuple[int, str]] | None, rows: int, default_variant: str) -> str:
    if not entries:
        return default_variant
    for m_key, var in entries:
        if rows <= m_key:
            return var
    return entries[-1][1]


def select_decode_variant(width: int, rows: int, default_variant: str) -> str:
    return _select_from_entries(_load_dispatch_table().get(width), rows, default_variant)


def select_prefill_variant(width: int, rows: int, default_variant: str) -> str:
    _load_dispatch_table()
    tbl = _PREFILL_DISPATCH_TABLE or {}
    return _select_from_entries(tbl.get(width), rows, default_variant)


def _apply_common_env(dec_max: int) -> None:
    for k, v in (
        ("VLLM_EXL3_MOE_DECODE_TC_MODE", "full"),
        ("VLLM_EXL3_MOE_DECODE_TC_MAX_ROWS", str(dec_max)),
        ("VLLM_EXL3_MOE_COMBINE_WIDE", "1"),
        ("VLLM_EXL3_ROUTE_CHECK", "0"),
    ):
        os.environ.setdefault(k, v)


def ops_for_width(width: int) -> Any:
    if width in _OPS_BY_WIDTH:
        return _OPS_BY_WIDTH[width]
    if width not in SUPPORTED_WIDTHS:
        raise RuntimeError(f"FITQ TP4: unsupported local intermediate width {width}")
    act, variant = resolve_mode(width)
    _apply_common_env(decode_max_rows())
    name = f"_a4nx_tp4_i{width}_C"
    so_path = lib_dir() / f"{name}.so"
    if not so_path.is_file():
        raise RuntimeError(f"FITQ TP4: missing kernel library {so_path}")
    torch.ops.load_library(str(so_path))
    ops = getattr(torch.ops, name)
    ops.set_modes(act, variant)
    _OPS_BY_WIDTH[width] = ops
    _MODE_BY_WIDTH[width] = (act, variant)
    _ACTIVE_VARIANT_BY_WIDTH[width] = variant
    logger.info("FITQ TP4 loaded %s (I=%d, act=%s, variant=%s)", so_path, width, act, variant)
    return ops


def rot1024_ops() -> Any:
    global _ROT1024_OPS
    if _ROT1024_OPS is not None:
        return _ROT1024_OPS
    raw = _env("VLLM_FITQ_ROT1024_LIB")
    so_path = Path(raw) if raw else (lib_dir() / "librot1024_h8.so")
    if not so_path.is_file():
        raise RuntimeError(f"FITQ TP4: missing rot_in=1024 kernel library {so_path}")
    torch.ops.load_library(str(so_path))
    _ROT1024_OPS = torch.ops._rot1024_h8_C
    logger.info("FITQ TP4 loaded %s", so_path)
    return _ROT1024_OPS


def _dev_key(device: torch.device) -> int:
    return int(device.index) if device.index is not None else 0


def _shared_workspace(device: torch.device, need: int) -> torch.Tensor:
    key = _dev_key(device)
    ws = _WS_BY_DEV.get(key)
    if ws is None:
        ws = torch.empty(need, dtype=torch.float32, device=device)
        _WS_BY_DEV[key] = ws
    elif ws.numel() < need:
        ws.set_(torch.empty(need, dtype=torch.float32, device=device))
    return ws


def _shared_ones_suh(device: torch.device) -> torch.Tensor:
    key = _dev_key(device)
    t = _ONES_BY_DEV.get(key)
    if t is None:
        t = torch.ones(HIDDEN, dtype=torch.float16, device=device).contiguous()
        _ONES_BY_DEV[key] = t
    return t


def _shared_rot_buf(device: torch.device, max_rows: int) -> torch.Tensor:
    key = _dev_key(device)
    buf = _ROT_BUF_BY_DEV.get(key)
    if buf is None:
        buf = torch.empty((max_rows, HIDDEN), dtype=torch.bfloat16, device=device)
        _ROT_BUF_BY_DEV[key] = buf
    elif buf.shape[0] < max_rows:
        buf.set_(torch.empty((max_rows, HIDDEN), dtype=torch.bfloat16, device=device))
    return buf


def _layer_id(prefix: str) -> int | str:
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", prefix + ".")
    return int(m.group(1)) if m else prefix


def build(
    *,
    prefix: str,
    layer,
    metadata: list[list[list[int]]],
    hidden_size: int,
    intermediate_size: int,
    local_experts: int,
    top_k: int,
    swiglu_limit: float,
    max_rows: int,
) -> dict[str, Any]:
    """Validate a loaded FITQ 1.0 SyAv MoE layer and construct its runtime dispatch state."""
    lid = _layer_id(prefix)
    if hidden_size != HIDDEN:
        raise RuntimeError(f"FITQ TP4 layer {lid}: hidden_size={hidden_size}, expected {HIDDEN}")
    if local_experts != EXPERTS:
        raise RuntimeError(
            f"FITQ TP4 layer {lid}: local_experts={local_experts}, kernels require {EXPERTS} (TP, not EP)"
        )
    if top_k != TOPK:
        raise RuntimeError(f"FITQ TP4 layer {lid}: top_k={top_k}, kernels require {TOPK}")
    if intermediate_size not in SUPPORTED_WIDTHS:
        raise RuntimeError(
            f"FITQ TP4 layer {lid}: intermediate_size={intermediate_size} not in {SUPPORTED_WIDTHS}"
        )
    if abs(float(swiglu_limit) - 10.0) > 1e-6:
        raise RuntimeError(
            f"FITQ TP4 layer {lid}: kernels clamp SwiGLU at 10.0, layer asked for {swiglu_limit!r}"
        )

    codebooks = {proj[3] for expert in metadata for proj in expert}
    if codebooks != {CODEBOOK_FITQ}:
        raise RuntimeError(
            f"FITQ TP4 layer {lid}: mixed/unsupported codebooks {sorted(codebooks)}; expected [{CODEBOOK_FITQ}]"
        )

    device = layer.exl3_experts[0][0].trellis.device
    words: dict[str, int] = {}
    rot_in_gu: int | None = None
    for e, expert in enumerate(layer.exl3_experts):
        for p, (name, k_exp, n_exp) in enumerate(
            (("gate", HIDDEN, intermediate_size), ("up", HIDDEN, intermediate_size), ("down", intermediate_size, HIDDEN))
        ):
            w = expert[p]
            t, suh, svh = w.trellis, w.suh, w.svh
            if t.dtype != torch.int16 or tuple(t.shape[:2]) != (k_exp // 16, n_exp // 16):
                raise RuntimeError(f"FITQ TP4 layer {lid} expert {e} {name}: trellis {t.dtype} {tuple(t.shape)}")
            if suh.dtype != torch.float16 or svh.dtype != torch.float16 or suh.numel() != k_exp or svh.numel() != n_exp:
                raise RuntimeError(
                    f"FITQ TP4 layer {lid} expert {e} {name}: suh {tuple(suh.shape)} svh {tuple(svh.shape)}"
                )
            if not (t.is_contiguous() and suh.is_contiguous() and svh.is_contiguous()):
                raise RuntimeError(f"FITQ TP4 layer {lid} expert {e} {name}: non-contiguous tensor")
            if device.type == "cuda" and (t.data_ptr() % 16 or suh.data_ptr() % 16 or svh.data_ptr() % 16):
                raise RuntimeError(f"FITQ TP4 layer {lid} expert {e} {name}: not 16-byte aligned")
            stride = int(t.shape[-1])
            prev = words.setdefault(name, stride)
            if stride != prev:
                raise RuntimeError(f"FITQ TP4 layer {lid} {name}: mixed trellis strides {prev} vs {stride}")

            mat = w.matrix
            bx = stride // 8
            canon_u = CANONICAL_UNIT_BY_BITS_X2.get(bx)
            mat_u = getattr(mat, "unit", None)
            if mat_u is not None and canon_u is not None and not math.isclose(mat_u, canon_u, rel_tol=1e-6, abs_tol=0.0):
                raise RuntimeError(
                    f"FITQ TP4 layer {lid} expert {e} {name}: non-canonical unit {mat_u!r} != {canon_u!r}"
                )
            r_in = int(getattr(mat, "rot_in", 128))
            r_out = int(getattr(mat, "rot_out", 128))
            if r_out != 128:
                raise RuntimeError(f"FITQ TP4 layer {lid} expert {e} {name}: unsupported rot_out={r_out}")
            if p < 2:
                if r_in not in (128, 1024):
                    raise RuntimeError(f"FITQ TP4 layer {lid} expert {e} {name}: unsupported gate/up rot_in={r_in}")
                if rot_in_gu is None:
                    rot_in_gu = r_in
                elif rot_in_gu != r_in:
                    raise RuntimeError(f"FITQ TP4 layer {lid}: mixed gate/up rot_in ({rot_in_gu} vs {r_in})")
            else:
                if r_in != 128:
                    raise RuntimeError(f"FITQ TP4 layer {lid} expert {e} down: unsupported rot_in={r_in}")

    assert rot_in_gu is not None
    rates = (words["gate"], words["up"], words["down"])
    if rates not in RATE_KEYS_FITQ:
        raise RuntimeError(f"FITQ TP4 layer {lid}: unsupported rates {rates}; supported {sorted(RATE_KEYS_FITQ)}")
    key = RATE_KEYS_FITQ[rates]

    ptrs = layer.exl3_ptrs.clone()
    rot1024_suh = None
    r_ops = None
    rot_buf = None
    dec_max = decode_max_rows()
    pre_max = max(prefill_max_rows(), min(max_rows, 2048))

    if rot_in_gu == 1024:
        ref_suh = layer.exl3_experts[0][0].suh
        if device.type == "cuda":
            for e, expert in enumerate(layer.exl3_experts):
                if not torch.equal(expert[0].suh, ref_suh) or not torch.equal(expert[1].suh, ref_suh):
                    raise RuntimeError(
                        f"FITQ TP4 layer {lid} expert {e}: rot_in=1024 requires shared gate/up sign_in across all experts"
                    )
        rot1024_suh = ref_suh.detach().clone().contiguous()
        ones = _shared_ones_suh(device)
        ptrs[:, 0, 1] = ones.data_ptr()
        ptrs[:, 1, 1] = ones.data_ptr()
        r_ops = rot1024_ops()
        rot_buf = _shared_rot_buf(device, max(dec_max, pre_max))

    ops = ops_for_width(intermediate_size)
    act, variant = _MODE_BY_WIDTH[intermediate_size]
    n_dec = int(ops.moe_workspace_size_decode_tc(dec_max, HIDDEN, intermediate_size, TOPK, EXPERTS))
    n_pre = int(ops.moe_workspace_size_prefill(pre_max, HIDDEN, intermediate_size, TOPK, EXPERTS))
    ws = _shared_workspace(device, max(n_dec, n_pre))

    st: dict[str, Any] = {
        "layer": lid,
        "prefix": prefix,
        "ops": ops,
        "inter": intermediate_size,
        "key": key,
        "act": act,
        "variant": variant,
        "active_variant": variant,
        "dispatch_table": _load_dispatch_table(),
        "ptrs": ptrs.to(device).contiguous(),
        "meta": layer.exl3_meta.to(device).contiguous(),
        "emap": layer.exl3_expert_map.to(device=device, dtype=torch.int32).contiguous(),
        "workspace": ws,
        "rot_in_gu": rot_in_gu,
        "rot1024_suh": rot1024_suh,
        "rot1024_ops": r_ops,
        "rot1024_buf": rot_buf,
        "decode_max": dec_max,
        "prefill_max": pre_max,
        "calls": {"decode": 0, "prefill": 0},
    }

    if device.type == "cuda":
        for rows in (8, dec_max + 1):
            g = torch.Generator(device=device).manual_seed(rows)
            x = (torch.randn(rows, HIDDEN, device=device, generator=g) * 0.1).to(torch.bfloat16)
            ids = torch.arange(rows * TOPK, device=device).reshape(rows, TOPK) % EXPERTS
            w_t = torch.full((rows, TOPK), 1.0 / TOPK, dtype=torch.float32, device=device)
            out = torch.empty_like(x)
            launch(st, x, ids, w_t, out)
            if not bool(torch.isfinite(out).all()):
                raise RuntimeError(f"FITQ TP4 layer {lid}: warm-up output not finite at rows={rows}")
        st["calls"] = {"decode": 0, "prefill": 0}

    _BUILT.append(
        {
            "layer": lid,
            "inter": intermediate_size,
            "key": key,
            "rot_in_gu": rot_in_gu,
            "act": act,
            "variant": variant,
        }
    )
    logger.info(
        "FITQ_TP4 layer=%s I=%d key=%d rot_in_gu=%d act=%s variant=%s decode<=%d prefill<=%d ws=%.1fMiB",
        lid,
        intermediate_size,
        key,
        rot_in_gu,
        act,
        variant,
        dec_max,
        pre_max,
        ws.numel() * 4 / 2**20,
    )
    return st


def _launch_chunk(
    st: dict[str, Any],
    x2d: torch.Tensor,
    ids: torch.Tensor,
    w: torch.Tensor,
    out: torch.Tensor,
) -> None:
    rows = int(x2d.shape[0])
    if st["rot_in_gu"] == 1024:
        x_in = st["rot1024_buf"][:rows]
        st["rot1024_ops"].rot1024_h8_out(x2d, st["rot1024_suh"], x_in)
    else:
        x_in = x2d

    ops = st["ops"]
    width = st["inter"]
    if rows <= st["decode_max"]:
        want = select_decode_variant(width, rows, st["variant"])
        if want != _ACTIVE_VARIANT_BY_WIDTH.get(width):
            ops.set_modes(st["act"], want)
            _ACTIVE_VARIANT_BY_WIDTH[width] = want
        fn = ops.moe_out_decode_tc
        st["calls"]["decode"] += 1
    else:
        want = select_prefill_variant(width, rows, st["variant"])
        if want != _ACTIVE_VARIANT_BY_WIDTH.get(width):
            ops.set_modes(st["act"], want)
            _ACTIVE_VARIANT_BY_WIDTH[width] = want
        fn = ops.moe_out_prefill
        st["calls"]["prefill"] += 1

    fn(x_in, ids, w, st["ptrs"], st["meta"], st["emap"], st["inter"], st["key"], out, st["workspace"])


def launch(
    st: dict[str, Any],
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    expert_map: torch.Tensor | None = None,
) -> None:
    """Graph-safe FITQ TP4 routed-expert execution writing directly into `output`."""
    rows = int(hidden_states.shape[0])
    if rows == 0:
        return
    if hidden_states.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
        raise RuntimeError(
            f"FITQ TP4: requires bfloat16 activations/output, got {hidden_states.dtype}/{output.dtype}"
        )
    if hidden_states.shape[-1] != HIDDEN:
        raise RuntimeError(f"FITQ TP4: hidden={hidden_states.shape[-1]}, expected {HIDDEN}")
    ids = topk_ids if topk_ids.dtype == torch.int64 else topk_ids.to(torch.int64)
    if ids.shape[-1] != TOPK:
        raise RuntimeError(f"FITQ TP4: top-{ids.shape[-1]} routing, kernels require top-{TOPK}")
    w = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()

    x2d = hidden_states.contiguous()
    ids = ids.contiguous()
    w = w.contiguous()
    out_cont = output.is_contiguous()
    out = output if out_cont else torch.empty_like(x2d)

    pmax = int(st["prefill_max"])
    if rows <= pmax:
        _launch_chunk(st, x2d, ids, w, out)
    else:
        for start in range(0, rows, pmax):
            end = min(start + pmax, rows)
            _launch_chunk(st, x2d[start:end], ids[start:end], w[start:end], out[start:end])

    if not out_cont:
        output.copy_(out)


def stats() -> dict[str, Any]:
    return {
        "layers": list(_BUILT),
        "modes": {str(w): list(m) for w, m in sorted(_MODE_BY_WIDTH.items())},
        "decode_max": decode_max_rows(),
        "prefill_max": prefill_max_rows(),
    }
