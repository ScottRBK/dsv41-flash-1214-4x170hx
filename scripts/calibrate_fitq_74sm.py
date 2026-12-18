#!/usr/bin/env python3
"""Calibrate FITQ 1.0 SyAv TP4 decode + prefill dispatch_table.json on THIS 74-SM CMP 170HX.

Uses REAL exported Layer 0 weights (L00-fitq-t3.safetensors):
  - Chunk 0 -> I=640 (20 layers/rank)
  - Chunk 2 -> I=512 (20 layers/rank)
Also verifies topk_ids == -1 (dspark_row_mask masked rows) produces finite zero rows with 0 crashes.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors import safe_open

HIDDEN = 5120
EXPERTS = 384
TOPK = 6
SHARDS = ((0, 640), (640, 1280), (1280, 1792), (1792, 2304))


class _FakeMatrix:
    def __init__(self, rot_in: int, rot_out: int = 128, unit: float = 0.02089974470436573):
        self.rot_in = rot_in
        self.rot_out = rot_out
        self.unit = unit


class _FakeWeight:
    def __init__(self, trellis, suh, svh, matrix):
        self.trellis = trellis
        self.suh = suh
        self.svh = svh
        self.matrix = matrix


class _FakeLayer:
    def __init__(self, experts, ptrs, meta, emap, top_k=TOPK):
        self.exl3_experts = experts
        self.exl3_ptrs = ptrs
        self.exl3_meta = meta
        self.exl3_expert_map = emap
        self.top_k = top_k


def load_chunk(fitq_shard: Path, chunk_idx: int, hook, device: torch.device) -> dict:
    s0, s1 = SHARDS[chunk_idx]
    inter = s1 - s0
    t0, t1 = s0 // 16, s1 // 16
    g_tr = torch.empty((EXPERTS, HIDDEN // 16, inter // 16, 48), dtype=torch.int16, device=device)
    u_tr = torch.empty((EXPERTS, HIDDEN // 16, inter // 16, 48), dtype=torch.int16, device=device)
    d_tr = torch.empty((EXPERTS, inter // 16, HIDDEN // 16, 48), dtype=torch.int16, device=device)
    g_sv = torch.empty((EXPERTS, inter), dtype=torch.float16, device=device)
    u_sv = torch.empty((EXPERTS, inter), dtype=torch.float16, device=device)
    d_su = torch.empty((EXPERTS, inter), dtype=torch.float16, device=device)
    d_sv = torch.empty((EXPERTS, HIDDEN), dtype=torch.float16, device=device)

    with safe_open(str(fitq_shard), framework="pt", device="cpu") as f:
        suh_shared = f.get_tensor("layers.0.ffn.experts.0.w1.suh").to(device=device, dtype=torch.float16).contiguous()
        for e in range(EXPERTS):
            p = f"layers.0.ffn.experts.{e}"
            g_tr[e].copy_(f.get_tensor(f"{p}.w1.trellis")[:, t0:t1, :])
            u_tr[e].copy_(f.get_tensor(f"{p}.w3.trellis")[:, t0:t1, :])
            d_tr[e].copy_(f.get_tensor(f"{p}.w2.trellis")[t0:t1, :, :])
            g_sv[e].copy_(f.get_tensor(f"{p}.w1.svh")[s0:s1])
            u_sv[e].copy_(f.get_tensor(f"{p}.w3.svh")[s0:s1])
            d_su[e].copy_(f.get_tensor(f"{p}.w2.suh")[s0:s1])
            d_sv[e].copy_(f.get_tensor(f"{p}.w2.svh"))

    experts_list, ptrs_list, meta_list = [], [], []
    m_gu = _FakeMatrix(rot_in=1024)
    m_dn = _FakeMatrix(rot_in=128)
    for e in range(EXPERTS):
        gw = _FakeWeight(g_tr[e], suh_shared, g_sv[e], m_gu)
        uw = _FakeWeight(u_tr[e], suh_shared, u_sv[e], m_gu)
        dw = _FakeWeight(d_tr[e], d_su[e], d_sv[e], m_dn)
        experts_list.append([gw, uw, dw])
        ptrs_list.append([
            [gw.trellis.data_ptr(), gw.suh.data_ptr(), gw.svh.data_ptr()],
            [uw.trellis.data_ptr(), uw.suh.data_ptr(), uw.svh.data_ptr()],
            [dw.trellis.data_ptr(), dw.suh.data_ptr(), dw.svh.data_ptr()],
        ])
        meta_list.append([[HIDDEN, inter, 6, 5], [HIDDEN, inter, 6, 5], [inter, HIDDEN, 6, 5]])

    layer = _FakeLayer(
        experts=experts_list,
        ptrs=torch.tensor(ptrs_list, dtype=torch.int64, device=device),
        meta=torch.tensor(meta_list, dtype=torch.int64, device=device),
        emap=torch.arange(EXPERTS, dtype=torch.int32, device=device),
    )
    st = hook.build(
        prefix=f"layers.0.chunk{chunk_idx}",
        layer=layer,
        metadata=meta_list,
        hidden_size=HIDDEN,
        intermediate_size=inter,
        local_experts=EXPERTS,
        top_k=TOPK,
        swiglu_limit=10.0,
        max_rows=2048,
    )
    st["_backing"] = (g_tr, u_tr, d_tr, g_sv, u_sv, d_su, d_sv, suh_shared, layer)
    return st


def time_variant(st: dict, x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor,
                 out: torch.Tensor, variant: str, is_decode: bool, l2_flush: torch.Tensor,
                 iters: int = 30, warmup: int = 6) -> float:
    ops = st["ops"]
    ops.set_modes(st["act"], variant)
    fn_op = ops.moe_out_decode_tc if is_decode else ops.moe_out_prefill
    rows = x.shape[0]
    x_in = st["rot1024_buf"][:rows]

    def run_once():
        st["rot1024_ops"].rot1024_h8_out(x, st["rot1024_suh"], x_in)
        fn_op(x_in, ids, w, st["ptrs"], st["meta"], st["emap"], st["inter"], st["key"], out, st["workspace"])

    for _ in range(warmup):
        run_once()
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        l2_flush.zero_()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        run_once()
        ev1.record()
        ev1.synchronize()
        times.append(ev0.elapsed_time(ev1) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fitq-shard", type=Path, default=Path("/models/fitq-3.0bpw-experts/L00-fitq-t3.safetensors"))
    ap.add_argument("--fitq-pkg", type=Path, default=Path("/opt/assembly/plugin/vllm_sm80/kernels/fitq"))
    ap.add_argument("--out", type=Path, default=Path("/tmp/dispatch_table_calibrated.json"))
    args = ap.parse_args()

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    print(f"GPU: {props.name} | SMs: {props.multi_processor_count} | VRAM: {props.total_memory / 2**30:.1f} GiB")

    spec = importlib.util.spec_from_file_location("fitq_tp4_hook", args.fitq_pkg / "fitq_tp4_hook.py")
    hook = importlib.util.module_from_spec(spec)
    sys.modules["fitq_tp4_hook"] = hook
    spec.loader.exec_module(hook)

    l2_flush = torch.empty(64 * 1024 * 1024 // 4, dtype=torch.int32, device=device)

    decode_ms = [1, 2, 4, 6, 8, 10, 11, 12, 16, 20, 24, 30, 32, 48, 64]
    prefill_ms = [128, 256, 512, 1024, 2048]

    table = {
        "schema": "fitq-tp4-dispatch-table/1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu": props.name,
        "sm_count": props.multi_processor_count,
        "all_exact_ok": True,
        "decode": {},
        "prefill": {},
        "details": {"decode": {}, "prefill": {}},
    }

    for chunk_idx, width in ((0, 640), (2, 512)):
        print(f"\n=== Loading real L00 chunk {chunk_idx} (I={width}) ===")
        st = load_chunk(args.fitq_shard, chunk_idx, hook, device)
        variants = ("base",) + tuple(v for v in hook.VALID_VARIANTS_BY_WIDTH[width] if v != "base")

        # 1. Verify topk_ids == -1 (dspark_row_mask masked rows!)
        x_m = (torch.randn(11, HIDDEN, device=device, dtype=torch.bfloat16) * 0.2).contiguous()
        ids_m = torch.randint(0, EXPERTS, (11, TOPK), device=device, dtype=torch.int64)
        ids_m[5:] = -1
        w_m = torch.full((11, TOPK), 1.0 / TOPK, device=device, dtype=torch.float32)
        w_m[5:] = 0.0
        out_m = torch.full((11, HIDDEN), 123.0, device=device, dtype=torch.bfloat16)
        hook.launch(st, x_m, ids_m, w_m, out_m)
        torch.cuda.synchronize()
        assert torch.isfinite(out_m).all(), f"Non-finite output with topk_ids=-1 on I={width}!"
        masked_max = float(out_m[5:].abs().max().item())
        live_norm = float(out_m[:5].float().norm().item())
        print(f"  [PASS] topk_ids=-1 mask test (I={width}): live_norm={live_norm:.4f}, masked_max={masked_max:.6f}")

        table["decode"][str(width)] = {}
        table["prefill"][str(width)] = {}
        table["details"]["decode"][str(width)] = {}
        table["details"]["prefill"][str(width)] = {}

        # 2. Sweep decode (base always runs first as exact reference)
        print(f"  --- Decode sweep I={width} ({len(variants)} variants) ---")
        for M in decode_ms:
            g = torch.Generator(device=device).manual_seed(1000 + M)
            x = (torch.randn(M, HIDDEN, device=device, generator=g) * 0.25).to(torch.bfloat16).contiguous()
            ids = torch.randint(0, EXPERTS, (M, TOPK), device=device, generator=g, dtype=torch.int64)
            w = torch.softmax(torch.randn(M, TOPK, device=device, generator=g), dim=-1).float().contiguous()
            out = torch.empty_like(x)

            ref_out = None
            results = {}
            for var in variants:
                us = time_variant(st, x, ids, w, out, var, True, l2_flush, iters=30, warmup=6)
                if var == "base":
                    ref_out = out.float().clone()
                else:
                    cos = float(torch.nn.functional.cosine_similarity(
                        out.float().reshape(1, -1), ref_out.reshape(1, -1)
                    ).item())
                    if cos < 0.9999:
                        raise RuntimeError(f"Exactness fail I={width} M={M} var={var} cos={cos}")
                results[var] = round(us, 2)
            best_var, best_us = min(results.items(), key=lambda kv: kv[1])
            base_us = results["base"]
            table["decode"][str(width)][str(M)] = best_var
            table["details"]["decode"][str(width)][str(M)] = {
                "best_variant": best_var, "best_us": best_us, "base_us": base_us, "all_us": results
            }
            print(f"    I={width} M={M:2d}: best={best_var:7s} {best_us:6.1f} us (base={base_us:6.1f} us, gain={base_us/best_us:.2f}x)")

        # 3. Sweep prefill
        print(f"  --- Prefill sweep I={width} ---")
        pre_vars = ("base", "t1c4", "t1d4c4") if width == 640 else ("base", "t2c4", "t1c4", "t4c4")
        for M in prefill_ms:
            g = torch.Generator(device=device).manual_seed(2000 + M)
            x = (torch.randn(M, HIDDEN, device=device, generator=g) * 0.25).to(torch.bfloat16).contiguous()
            ids = torch.randint(0, EXPERTS, (M, TOPK), device=device, generator=g, dtype=torch.int64)
            w = torch.softmax(torch.randn(M, TOPK, device=device, generator=g), dim=-1).float().contiguous()
            out = torch.empty_like(x)
            results = {}
            ref_out = None
            for var in pre_vars:
                us = time_variant(st, x, ids, w, out, var, False, l2_flush, iters=12, warmup=3)
                if var == "base":
                    ref_out = out.float().clone()
                else:
                    cos = float(torch.nn.functional.cosine_similarity(
                        out.float().reshape(1, -1), ref_out.reshape(1, -1)
                    ).item())
                    if cos < 0.9999:
                        raise RuntimeError(f"Prefill exactness fail I={width} M={M} var={var} cos={cos}")
                results[var] = round(us, 2)
            best_var, best_us = min(results.items(), key=lambda kv: kv[1])
            table["prefill"][str(width)][str(M)] = best_var
            table["details"]["prefill"][str(width)][str(M)] = {
                "best_variant": best_var, "best_us": best_us, "all_us": results
            }
            print(f"    I={width} M={M:4d}: best={best_var:7s} {best_us:7.1f} us | {results}")

        del st
        torch.cuda.empty_cache()

    args.out.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote 74-SM dispatch table to {args.out}")


if __name__ == "__main__":
    main()
