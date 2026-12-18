#!/usr/bin/env python3
"""Assemble a zero-copy symlinked hybrid checkpoint view replacing selected routed-expert
layers (`layers.<L>.ffn.experts.*`) with exported FITQ 1.0 (t3, 3.0 bpw) shards while keeping
official 1214 FP8/BF16 dense weights, SSD Engram tables, and EXL3 4.0 bpw DSpark drafter
100% untouched.

Example (all 40 layers FITQ):
  python3 scripts/build_fitq_hybrid_view.py \
    --base-hybrid ./models/DeepSeek-V4.1-Flash-1214-hybrid-exl3-fp8 \
    --fitq-dir ./models/fitq-3.0bpw-experts \
    --fitq-layers 0-39 \
    --out-dir ./models/DeepSeek-V4.1-Flash-1214-hybrid-fitq-3.0bpw-fp8 \
    --container-fitq-prefix /models/fitq-3.0bpw-experts
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct

ROUTED_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.")


def parse_layers(spec: str) -> list[int]:
    out: set[int] = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(tok))
    return sorted(out)


def read_st_keys(path: Path) -> list[str]:
    with path.open("rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hlen))
    return [k for k in hdr if k != "__metadata__"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-hybrid", type=Path, required=True)
    ap.add_argument("--fitq-dir", type=Path, required=True)
    ap.add_argument("--fitq-layers", required=True, help="e.g. 0 or 0-39")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--container-fitq-prefix",
        default="",
        help="Optional container mount prefix for FITQ shard symlinks (default: host absolute path)",
    )
    args = ap.parse_args()

    layers = set(parse_layers(args.fitq_layers))
    idx_path = args.base_hybrid / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    old_wm: dict[str, str] = idx["weight_map"]

    new_wm: dict[str, str] = {}
    removed = 0
    for k, fname in old_wm.items():
        m = ROUTED_RE.match(k)
        if m and int(m.group(1)) in layers:
            removed += 1
            continue
        new_wm[k] = fname

    fitq_files: dict[str, Path] = {}
    added = 0
    for L in sorted(layers):
        fname = f"L{L:02d}-fitq-t3.safetensors"
        src = args.fitq_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing exported FITQ shard: {src}")
        keys = read_st_keys(src)
        if len(keys) != 384 * 3 * 4:
            raise ValueError(f"{src}: expected 4608 tensors, got {len(keys)}")
        for k in keys:
            if k in new_wm:
                raise ValueError(f"Duplicate tensor {k}")
            new_wm[k] = fname
            added += 1
        fitq_files[fname] = src.resolve()

    needed_base_files = {v for v in new_wm.values() if v not in fitq_files}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Copy small config/tokenizer files and symlink only needed safetensors shards
    for entry in sorted(args.base_hybrid.iterdir()):
        dst = args.out_dir / entry.name
        if entry.name == "model.safetensors.index.json":
            continue
        if entry.name.endswith(".safetensors"):
            if entry.name not in needed_base_files:
                continue
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            target = os.readlink(entry) if entry.is_symlink() else str(entry.resolve())
            dst.symlink_to(target)
        elif entry.is_symlink():
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(os.readlink(entry))
        elif entry.is_file():
            shutil.copy2(entry, dst)

    for fname, host_path in sorted(fitq_files.items()):
        dst = args.out_dir / fname
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        link_target = (
            f"{args.container_fitq_prefix.rstrip('/')}/{fname}"
            if args.container_fitq_prefix
            else str(host_path)
        )
        dst.symlink_to(link_target)

    out_meta = dict(idx.get("metadata", {}))
    out_meta["fitq_layers"] = sorted(layers)
    out_meta["fitq_code"] = "t3"
    out_meta["fitq_bpw"] = 3.0
    (args.out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": out_meta, "weight_map": dict(sorted(new_wm.items()))}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Built hybrid view at {args.out_dir}: replaced {removed} tensors with {added} FITQ tensors "
        f"across {len(layers)} layer(s); kept {len(needed_base_files)} base shards."
    )


if __name__ == "__main__":
    main()
