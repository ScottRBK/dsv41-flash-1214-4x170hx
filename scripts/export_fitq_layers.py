#!/usr/bin/env python3
"""Resumable, multi-stream HTTP-Range FITQ 1.0 (t3, 3.0 bpw) Routed-Expert Layer Exporter.

Streams ONLY the exact byte ranges of requested routed expert layers
(`layers.<L>.ffn.experts.*` + their `signs` records) from a remote or local
FITQ 1.0 container (`model.fitq`), verifies every tensor payload SHA-256 against
`meta.tensor_sha256` (FORMAT.md §4.2.1), and converts each layer into a canonical
safetensors shard (`L<LL>-fitq-t3.safetensors`) compatible with both:
  - `_a4nx_tp4_i{640,512}_C.so` (Codebook=5, key=262) + `librot1024_h8.so`
  - `vllm_sm80` Exl3ModelLoader / Exl3MoEMethod (`a4nx` marker = 1179210833 = 0x46495451)

Per-expert tensor layout (exact numeric order e = 0..383):
  layers.<L>.ffn.experts.<e>.w1.{trellis I16 [320,144,48], suh F16 [5120], svh F16 [2304], a4nx I32 []}
  layers.<L>.ffn.experts.<e>.w3.{trellis I16 [320,144,48], suh F16 [5120], svh F16 [2304], a4nx I32 []}
  layers.<L>.ffn.experts.<e>.w2.{trellis I16 [144,320,48], suh F16 [2304], svh F16 [5120], a4nx I32 []}

Notes:
  - `trellis`: FITQ MSB-first uint32 streams `[N/16, K/16, 24]` transposed to `[K/16, N/16, 48]` int16.
  - `w1` = gate (`gate_up[:2304]`), `w3` = up (`gate_up[2304:]`), `w2` = down (`[5120, 2304]`).
  - `suh`: actual `sign_in` (+1/-1 fp16). For `gate_up` (`rot_in=1024`), all 384 experts share one
    vector (`L<L>.in.ffn.experts.gate_up`), also recorded in `rot1024-suh.safetensors`. At runtime,
    the `a4nx_tp4_hook` runs `librot1024_h8.so` with this `suh` once per layer and feeds `+1.0`
    suh pointers to `_a4nx_tp4_i{640,512}_C.so` so `H_128 o H_8 = H_1024`.
  - `svh`: `copysign(fp16(s_row), out_signs)` (pre-H128 reads `|svh|`, post-H128 reads `sign(svh)`).
  - `a4nx`: little-endian int32 scalar `1179210833` (`0x46495451` = `"FITQ"`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

DEFAULT_FITQ_REVISION = "b916952d26e625aa1e4d5b640fd4f80d0937148b"
DEFAULT_EXPECTED_WEIGHTS_SHA256 = "657632322153731ff2d7e6312c5cbdc55360de749898290822d81ef0b0504df7"
DEFAULT_URL = f"https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw/resolve/{DEFAULT_FITQ_REVISION}/model.fitq"
DEFAULT_OUT_DIR = "./models/fitq-3.0bpw-experts"

FITQ_MAGIC = b"FITQ"
FITQ_MARKER_I32 = 1179210833  # 0x46495451 ("FITQ")
FITQ_MARKER_BYTES = struct.pack("<i", FITQ_MARKER_I32)
T3_W_U32 = 24
T3_STRIDE_I16 = 48
T3_CENTRE = 32347.0 / 256.0  # 126.35546875
T3_UNIT = 0.02089974470436573
EXPERTS = 384
HIDDEN = 5120
INTER = 2304


def parse_layers(spec: str) -> list[int]:
    out: set[int] = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            lo, hi = int(a), int(b)
            if lo > hi:
                raise ValueError(f"invalid layer range {tok!r}")
            out.update(range(lo, hi + 1))
        else:
            out.add(int(tok))
    if not out:
        raise ValueError("empty --layers specification")
    return sorted(out)


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization when redirecting across hosts so HF tokens never leak."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            old_host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
            new_host = (urllib.parse.urlparse(new_req.full_url).hostname or "").lower()
            if old_host != new_host:
                new_req.remove_header("Authorization")
                new_req.remove_header("authorization")
        return new_req


def _is_hf_host(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host == "huggingface.co" or host.endswith(".huggingface.co")


class HttpRangePool:
    """Thread-local HTTP Range client using urllib with redirect resolution & retry."""

    def __init__(self, url: str, *, token: str | None = None, timeout: float = 90.0, max_retries: int = 8):
        self.orig_url = url
        self.token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        self.timeout = timeout
        self.max_retries = max_retries
        self._opener = urllib.request.build_opener(_SafeRedirectHandler())
        self._lock = threading.Lock()
        self._resolved_url: str | None = None
        self._resolved_at: float = 0.0
        self._file_size: int | None = None

    def _base_headers(self, url: str, start: int, length: int, *, include_auth: bool = True) -> dict[str, str]:
        h = {
            "Range": f"bytes={start}-{start + length - 1}",
            "Accept-Encoding": "identity",
            "User-Agent": "fitq-layer-exporter/1.0",
        }
        if include_auth and self.token and _is_hf_host(url):
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def _get_url(self) -> tuple[str, bool]:
        # Cache signed CDN redirect URL for up to 10 minutes to avoid repeated HF 302 hops.
        with self._lock:
            if self._resolved_url and (time.monotonic() - self._resolved_at) < 600.0:
                return self._resolved_url, False
        return self.orig_url, True

    def _invalidate_resolved(self) -> None:
        with self._lock:
            self._resolved_url = None
            self._resolved_at = 0.0

    def read_range(self, start: int, length: int) -> bytes:
        if length == 0:
            return b""
        buf = bytearray(length)
        filled = 0
        attempt = 0
        while filled < length:
            cur_start = start + filled
            cur_len = length - filled
            url, use_auth = self._get_url()
            req = urllib.request.Request(url, headers=self._base_headers(url, cur_start, cur_len, include_auth=use_auth))
            try:
                with self._opener.open(req, timeout=self.timeout) as resp:
                    status = getattr(resp, "status", 206)
                    if status != 206:
                        raise RuntimeError(
                            f"HTTP {status} for Range bytes={cur_start}-{cur_start + cur_len - 1}"
                        )
                    final_url = resp.geturl()
                    if final_url and final_url != self.orig_url:
                        with self._lock:
                            self._resolved_url = final_url
                            self._resolved_at = time.monotonic()
                    cr = resp.headers.get("Content-Range", "")
                    if "/" in cr:
                        tot = cr.rsplit("/", 1)[1].strip()
                        if tot.isdigit():
                            self._file_size = int(tot)
                    while filled < length:
                        chunk = resp.read(min(2 * 1024 * 1024, length - filled))
                        if not chunk:
                            break
                        buf[filled : filled + len(chunk)] = chunk
                        filled += len(chunk)
                    if filled < length:
                        raise http.client.IncompleteRead(bytes(buf[:filled]), length - filled)
            except (urllib.error.HTTPError,) as exc:
                if exc.code in (401, 403, 404, 410):
                    # Signed CDN link may have expired; re-resolve via orig_url.
                    self._invalidate_resolved()
                attempt += 1
                if attempt > self.max_retries:
                    raise RuntimeError(
                        f"HTTP Range failed after {self.max_retries} retries "
                        f"(offset={cur_start}, len={cur_len}): {exc}"
                    ) from exc
                time.sleep(min(1.5 ** attempt, 20.0))
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                attempt += 1
                if attempt > self.max_retries:
                    raise RuntimeError(
                        f"HTTP Range failed after {self.max_retries} retries "
                        f"(offset={cur_start}, len={cur_len}): {exc}"
                    ) from exc
                if attempt >= 3:
                    self._invalidate_resolved()
                time.sleep(min(1.5 ** attempt, 20.0))
        return bytes(buf)


def unpack_signs_f16(raw: bytes, n: int, *, name: str) -> np.ndarray:
    want = 4 * ((n + 31) // 32)
    if len(raw) != want:
        raise ValueError(f"{name}: expected {want} sign bytes, got {len(raw)}")
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
    if len(bits) > n and bool(bits[n:].any()):
        raise ValueError(f"{name}: non-zero trailing sign bits")
    return np.where(bits[:n] == 1, -1.0, 1.0).astype("<f2")


def pack_svh_f16(s_row_raw: bytes, out_signs_raw: bytes, n: int, *, name: str) -> np.ndarray:
    if len(s_row_raw) != 2 * n:
        raise ValueError(f"{name}: expected {2 * n} s_row bytes, got {len(s_row_raw)}")
    s_row = np.frombuffer(s_row_raw, dtype="<f2").copy()
    if not bool(np.all(np.isfinite(s_row))) or not bool(np.all(s_row > 0)):
        raise ValueError(
            f"{name}: s_row must be finite and strictly > 0 "
            f"(min={float(np.nanmin(s_row))}, max={float(np.nanmax(s_row))})"
        )
    out_signs = unpack_signs_f16(out_signs_raw, n, name=f"{name}.out_signs")
    svh = np.copysign(s_row, out_signs).astype("<f2")
    if not bool(np.all(np.isfinite(svh))):
        raise ValueError(f"{name}: non-finite svh after copysign")
    return svh


def merge_spans(spans: list[tuple[int, int]], max_gap: int = 256 * 1024) -> list[tuple[int, int]]:
    ordered = sorted(spans)
    if not ordered:
        return []
    merged = [list(ordered[0])]
    for a, b in ordered[1:]:
        if a <= merged[-1][1] + max_gap:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def save_safetensors_small(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> None:
    dtype_map = {np.dtype("<f2"): "F16", np.dtype("<f4"): "F32", np.dtype("<i2"): "I16", np.dtype("<i4"): "I32"}
    hdr: dict = {}
    if metadata:
        hdr["__metadata__"] = metadata
    cur = 0
    blobs: list[bytes] = []
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        dt = dtype_map[arr.dtype]
        raw = arr.tobytes()
        hdr[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [cur, cur + len(raw)]}
        blobs.append(raw)
        cur += len(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hb += b" " * (-len(hb) % 8)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)
    os.replace(tmp, path)


def update_rot1024_sidecar(out_dir: Path, layer: int, gu_suh: np.ndarray, weights_sha256: str) -> Path:
    """Write/update rot1024-suh.safetensors with layers.<L>.ffn.experts.rot1024_suh (F16 [5120])."""
    sidecar = out_dir / "rot1024-suh.safetensors"
    existing: dict[str, np.ndarray] = {}
    if sidecar.is_file():
        with sidecar.open("rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hlen))
            base = 8 + hlen
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                a, b = v["data_offsets"]
                f.seek(base + a)
                existing[k] = np.frombuffer(f.read(b - a), dtype="<f2").reshape(v["shape"]).copy()
    existing[f"layers.{layer}.ffn.experts.rot1024_suh"] = np.ascontiguousarray(gu_suh, dtype="<f2")
    save_safetensors_small(
        sidecar,
        existing,
        metadata={
            "format": "pt",
            "fitq_format": "1.0",
            "fitq_rot_in": "1024",
            "fitq_source_weights_sha256": weights_sha256,
        },
    )
    return sidecar


def verify_and_unpack_record(
    blob: bytes,
    base_off: int,
    rname: str,
    rec: dict,
    expected_sha: str | None,
) -> dict[str, bytes]:
    ordered = sorted(rec["parts"].items(), key=lambda kv: kv[0])
    h = hashlib.sha256() if expected_sha is not None else None
    out: dict[str, bytes] = {}
    for pname, (off, ln) in ordered:
        rel = off - base_off
        if rel < 0 or rel + ln > len(blob):
            raise RuntimeError(f"{rname}.{pname}: slice [{rel}:{rel+ln}] out of fetched blob len={len(blob)}")
        chunk = blob[rel : rel + ln]
        out[pname] = chunk
        if h is not None:
            h.update(chunk)
    if h is not None and h.hexdigest() != expected_sha:
        raise ValueError(f"SHA-256 mismatch for {rname}: got {h.hexdigest()} != expected {expected_sha}")
    return out


def export_layer(
    client: HttpRangePool,
    header: dict,
    payload_start: int,
    layer: int,
    out_dir: Path,
    *,
    workers: int = 16,
    verify_sha: bool = True,
    skip_existing: bool = True,
) -> Path:
    meta = header["meta"]
    tensors = header["tensors"]
    t_sha = meta.get("tensor_sha256") or {}

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"L{layer:02d}-fitq-t3.safetensors"
    receipt_path = out_dir / f"L{layer:02d}-fitq-t3.safetensors.json"
    part_path = out_dir / f"L{layer:02d}-fitq-t3.safetensors.part"
    prog_path = out_dir / f"L{layer:02d}-fitq-t3.progress.json"

    # 1. Validate all 384 expert records up front from header JSON.
    sign_names: set[str] = set()
    gu_sign_name: str | None = None
    for e in range(EXPERTS):
        gn = f"layers.{layer}.ffn.experts.{e}.gate_up"
        dn = f"layers.{layer}.ffn.experts.{e}.down"
        if gn not in tensors or dn not in tensors:
            raise ValueError(f"layer {layer} expert {e}: missing {gn} or {dn}")
        gr, dr = tensors[gn], tensors[dn]
        if gr["code"] != "t3" or dr["code"] != "t3":
            raise ValueError(f"layer {layer} expert {e}: non-t3 code ({gr['code']}, {dr['code']})")
        if gr["shape"] != [2 * INTER, HIDDEN] or dr["shape"] != [HIDDEN, INTER]:
            raise ValueError(f"layer {layer} expert {e}: unexpected shapes {gr['shape']}, {dr['shape']}")
        if gr["rot_in"] != 1024 or gr["rot_out"] != 128 or dr["rot_in"] != 128 or dr["rot_out"] != 128:
            raise ValueError(
                f"layer {layer} expert {e}: unexpected rot ({gr['rot_in']}/{gr['rot_out']}, {dr['rot_in']}/{dr['rot_out']})"
            )
        if gr["unit"] != T3_UNIT or dr["unit"] != T3_UNIT:
            raise ValueError(f"layer {layer} expert {e}: non-canonical unit ({gr['unit']}, {dr['unit']})")
        if gr["centre"] != T3_CENTRE or dr["centre"] != T3_CENTRE:
            raise ValueError(f"layer {layer} expert {e}: unexpected centre")
        if gu_sign_name is None:
            gu_sign_name = gr["sign_in"]
        elif gr["sign_in"] != gu_sign_name:
            raise ValueError(f"layer {layer} expert {e}: gate_up sign_in {gr['sign_in']} != shared {gu_sign_name}")
        sign_names.add(gr["sign_in"])
        sign_names.add(dr["sign_in"])
    assert gu_sign_name is not None

    # 2. Build exact safetensors header in numeric expert order 0..383.
    st_meta = {
        "format": "pt",
        "fitq_format": "1.0",
        "fitq_layer": str(layer),
        "fitq_code_gate": "t3",
        "fitq_code_up": "t3",
        "fitq_code_down": "t3",
        "fitq_unit_gate": repr(T3_UNIT),
        "fitq_unit_up": repr(T3_UNIT),
        "fitq_unit_down": repr(T3_UNIT),
        "fitq_rot_in_gu": "1024",
        "fitq_rot_in_down": "128",
        "fitq_rot_out": "128",
        "fitq_shared_gu_sign_in": gu_sign_name,
        "fitq_source_weights_sha256": str(meta.get("weights_sha256", "")),
        "fitq_source_signature": str(meta.get("signature", "")),
    }
    st_hdr: dict = {"__metadata__": st_meta}
    offsets: dict[str, tuple[int, int]] = {}
    cur = 0

    def add_t(name: str, dtype: str, shape: list[int], itemsize: int) -> None:
        nonlocal cur
        sz = (math.prod(shape) if shape else 1) * itemsize
        st_hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cur, cur + sz]}
        offsets[name] = (cur, sz)
        cur += sz

    for e in range(EXPERTS):
        base = f"layers.{layer}.ffn.experts.{e}"
        for role in ("w1", "w3"):
            add_t(f"{base}.{role}.trellis", "I16", [HIDDEN // 16, INTER // 16, T3_STRIDE_I16], 2)
            add_t(f"{base}.{role}.suh", "F16", [HIDDEN], 2)
            add_t(f"{base}.{role}.svh", "F16", [INTER], 2)
            add_t(f"{base}.{role}.a4nx", "I32", [], 4)
        add_t(f"{base}.w2.trellis", "I16", [INTER // 16, HIDDEN // 16, T3_STRIDE_I16], 2)
        add_t(f"{base}.w2.suh", "F16", [INTER], 2)
        add_t(f"{base}.w2.svh", "F16", [HIDDEN], 2)
        add_t(f"{base}.w2.a4nx", "I32", [], 4)

    hdr_bytes = json.dumps(st_hdr, separators=(",", ":")).encode("utf-8")
    hdr_bytes += b" " * (-len(hdr_bytes) % 8)
    data_start = 8 + len(hdr_bytes)
    total_file_size = data_start + cur

    if skip_existing and out_path.is_file() and receipt_path.is_file():
        try:
            rcpt = json.loads(receipt_path.read_text())
            if (
                out_path.stat().st_size == total_file_size
                and rcpt.get("bytes") == total_file_size
                and rcpt.get("verified_sha256") == verify_sha
                and rcpt.get("source_weights_sha256") == meta.get("weights_sha256")
            ):
                print(f"[L{layer:02d}] Already complete and verified: {out_path}", flush=True)
                return out_path
        except Exception:
            pass

    t0 = time.monotonic()

    # 3. Fetch all 385 sign records for this layer in minimal coalesced HTTP Range GETs.
    sign_spans = []
    for sname in sign_names:
        srec = tensors[sname]
        off, ln = srec["parts"]["bits"]
        sign_spans.append((off, off + ln))
    merged_sign_spans = merge_spans(sign_spans, max_gap=1024 * 1024)
    sign_blobs: list[tuple[int, int, bytes]] = []
    for a, b in merged_sign_spans:
        sign_blobs.append((a, b, client.read_range(payload_start + a, b - a)))

    signs_f16: dict[str, bytes] = {}
    gu_suh_arr: np.ndarray | None = None
    for sname in sorted(sign_names):
        srec = tensors[sname]
        off, ln = srec["parts"]["bits"]
        raw = None
        for a, b, blob in sign_blobs:
            if a <= off and off + ln <= b:
                raw = blob[off - a : off - a + ln]
                break
        assert raw is not None
        if verify_sha and sname in t_sha:
            got = hashlib.sha256(raw).hexdigest()
            if got != t_sha[sname]:
                raise ValueError(f"SHA-256 mismatch for sign record {sname}: {got} != {t_sha[sname]}")
        arr = unpack_signs_f16(raw, int(srec["n"]), name=sname)
        signs_f16[sname] = arr.tobytes()
        if sname == gu_sign_name:
            gu_suh_arr = arr
    assert gu_suh_arr is not None
    print(
        f"[L{layer:02d}] Fetched & verified {len(signs_f16)} sign records "
        f"({len(merged_sign_spans)} range GET(s)) in {time.monotonic() - t0:.2f}s",
        flush=True,
    )

    # 4. Prepare or resume the pre-allocated .part output file + completed-expert bitmap.
    done_experts: set[int] = set()
    if part_path.is_file() and prog_path.is_file() and part_path.stat().st_size == total_file_size:
        try:
            prog = json.loads(prog_path.read_text())
            if prog.get("layer") == layer and prog.get("total_file_size") == total_file_size:
                done_experts = set(int(x) for x in prog.get("done_experts", []))
                print(f"[L{layer:02d}] Resuming from .part with {len(done_experts)}/{EXPERTS} experts done", flush=True)
        except Exception:
            done_experts = set()

    if not done_experts:
        with part_path.open("wb") as f:
            f.write(struct.pack("<Q", len(hdr_bytes)))
            f.write(hdr_bytes)
            f.truncate(total_file_size)

    fd = os.open(str(part_path), os.O_RDWR)
    prog_lock = threading.Lock()
    bytes_dl = [0]
    svh_stats = {"min_abs": float("inf"), "max_abs": 0.0, "neg_frac_sum": 0.0, "count": 0}
    t_dl = time.monotonic()

    def pwrite_tensor(tname: str, data: bytes) -> None:
        off, sz = offsets[tname]
        if len(data) != sz:
            raise RuntimeError(f"{tname}: len={len(data)} != expected {sz}")
        pos = data_start + off
        written = 0
        while written < sz:
            n = os.pwrite(fd, data[written:], pos + written)
            if n <= 0:
                raise OSError(f"os.pwrite returned {n} for {tname}")
            written += n

    def process_expert(e: int) -> tuple[int, int, float, float]:
        gn = f"layers.{layer}.ffn.experts.{e}.gate_up"
        dn = f"layers.{layer}.ffn.experts.{e}.down"
        gr, dr = tensors[gn], tensors[dn]

        g_min = min(off for off, _ in gr["parts"].values())
        g_max = max(off + ln for off, ln in gr["parts"].values())
        d_min = min(off for off, _ in dr["parts"].values())
        d_max = max(off + ln for off, ln in dr["parts"].values())

        # Coalesce down + gate_up into 1 Range GET when contiguous/close (<= 1 MiB gap).
        spans = merge_spans([(d_min, d_max), (g_min, g_max)], max_gap=1024 * 1024)
        dl_bytes = 0
        if len(spans) == 1:
            a, b = spans[0]
            blob = client.read_range(payload_start + a, b - a)
            dl_bytes = b - a
            d_parts = verify_and_unpack_record(blob, a, dn, dr, t_sha.get(dn) if verify_sha else None)
            g_parts = verify_and_unpack_record(blob, a, gn, gr, t_sha.get(gn) if verify_sha else None)
        else:
            d_blob = client.read_range(payload_start + d_min, d_max - d_min)
            g_blob = client.read_range(payload_start + g_min, g_max - g_min)
            dl_bytes = (d_max - d_min) + (g_max - g_min)
            d_parts = verify_and_unpack_record(d_blob, d_min, dn, dr, t_sha.get(dn) if verify_sha else None)
            g_parts = verify_and_unpack_record(g_blob, g_min, gn, gr, t_sha.get(gn) if verify_sha else None)

        base = f"layers.{layer}.ffn.experts.{e}"
        gu_suh_b = signs_f16[gr["sign_in"]]
        dn_suh_b = signs_f16[dr["sign_in"]]

        # gate_up: [2*INTER/16, HIDDEN/16, 24] u32 -> split w1/w3 -> transpose [HIDDEN/16, INTER/16, 48] i16
        gu_streams = np.frombuffer(g_parts["streams"], dtype="<u4").reshape(
            (2 * INTER) // 16, HIDDEN // 16, T3_W_U32
        )
        gu_svh = pack_svh_f16(g_parts["s_row"], g_parts["out_signs"], 2 * INTER, name=gn)
        half_tiles = INTER // 16
        w1_t = np.ascontiguousarray(gu_streams[:half_tiles].transpose(1, 0, 2)).view("<i2")
        w3_t = np.ascontiguousarray(gu_streams[half_tiles:].transpose(1, 0, 2)).view("<i2")

        pwrite_tensor(f"{base}.w1.trellis", w1_t.tobytes())
        pwrite_tensor(f"{base}.w1.suh", gu_suh_b)
        pwrite_tensor(f"{base}.w1.svh", gu_svh[:INTER].tobytes())
        pwrite_tensor(f"{base}.w1.a4nx", FITQ_MARKER_BYTES)

        pwrite_tensor(f"{base}.w3.trellis", w3_t.tobytes())
        pwrite_tensor(f"{base}.w3.suh", gu_suh_b)
        pwrite_tensor(f"{base}.w3.svh", gu_svh[INTER:].tobytes())
        pwrite_tensor(f"{base}.w3.a4nx", FITQ_MARKER_BYTES)

        # down: [HIDDEN/16, INTER/16, 24] u32 -> transpose [INTER/16, HIDDEN/16, 48] i16
        dn_streams = np.frombuffer(d_parts["streams"], dtype="<u4").reshape(
            HIDDEN // 16, INTER // 16, T3_W_U32
        )
        dn_svh = pack_svh_f16(d_parts["s_row"], d_parts["out_signs"], HIDDEN, name=dn)
        w2_t = np.ascontiguousarray(dn_streams.transpose(1, 0, 2)).view("<i2")

        pwrite_tensor(f"{base}.w2.trellis", w2_t.tobytes())
        pwrite_tensor(f"{base}.w2.suh", dn_suh_b)
        pwrite_tensor(f"{base}.w2.svh", dn_svh.tobytes())
        pwrite_tensor(f"{base}.w2.a4nx", FITQ_MARKER_BYTES)

        min_a = min(float(np.abs(gu_svh).min()), float(np.abs(dn_svh).min()))
        max_a = max(float(np.abs(gu_svh).max()), float(np.abs(dn_svh).max()))
        return e, dl_bytes, min_a, max_a

    todo = [e for e in range(EXPERTS) if e not in done_experts]
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(process_expert, e) for e in todo]
            completed_now = 0
            for fut in as_completed(futs):
                e, nbytes, min_a, max_a = fut.result()
                with prog_lock:
                    done_experts.add(e)
                    completed_now += 1
                    bytes_dl[0] += nbytes
                    svh_stats["min_abs"] = min(svh_stats["min_abs"], min_a)
                    svh_stats["max_abs"] = max(svh_stats["max_abs"], max_a)
                    svh_stats["count"] += 1
                    if len(done_experts) % 32 == 0 or len(done_experts) == EXPERTS:
                        elapsed = max(time.monotonic() - t_dl, 1e-6)
                        mbps = bytes_dl[0] / elapsed / 1e6
                        print(
                            f"[L{layer:02d}] {len(done_experts):3d}/{EXPERTS} experts "
                            f"({bytes_dl[0]/1e9:.2f} GB @ {mbps:.1f} MB/s, elapsed {elapsed:.1f}s)",
                            flush=True,
                        )
                        prog_tmp = prog_path.with_suffix(".json.tmp")
                        prog_tmp.write_text(
                            json.dumps(
                                {
                                    "layer": layer,
                                    "total_file_size": total_file_size,
                                    "done_experts": sorted(done_experts),
                                }
                            )
                        )
                        os.replace(prog_tmp, prog_path)
        os.fsync(fd)
    finally:
        os.close(fd)

    if len(done_experts) != EXPERTS:
        raise RuntimeError(f"Layer {layer} incomplete: {len(done_experts)}/{EXPERTS}")

    # Atomic promote + update rot1024-suh.safetensors + write receipt.
    os.replace(part_path, out_path)
    prog_path.unlink(missing_ok=True)
    sidecar = update_rot1024_sidecar(out_dir, layer, gu_suh_arr, str(meta.get("weights_sha256", "")))

    total_sec = time.monotonic() - t0
    receipt = {
        "layer": layer,
        "format": "fitq-1.0",
        "code": "t3",
        "codebook": 5,
        "marker_suffix": "a4nx",
        "marker_i32": FITQ_MARKER_I32,
        "unit": T3_UNIT,
        "centre": T3_CENTRE,
        "rot_in_gu": 1024,
        "rot_in_down": 128,
        "rot_out": 128,
        "shared_gu_sign_in": gu_sign_name,
        "rot1024_sidecar": sidecar.name,
        "num_experts": EXPERTS,
        "num_tensors": len(offsets),
        "bytes": total_file_size,
        "verified_sha256": verify_sha,
        "svh_min_abs": svh_stats["min_abs"] if svh_stats["count"] else None,
        "svh_max_abs": svh_stats["max_abs"] if svh_stats["count"] else None,
        "export_seconds": round(total_sec, 2),
        "source_url": client.orig_url,
        "source_weights_sha256": meta.get("weights_sha256"),
        "source_signature": meta.get("signature"),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        f"[L{layer:02d}] DONE {out_path} ({total_file_size / 2**30:.3f} GiB, {len(offsets)} tensors, "
        f"|svh|=[{svh_stats['min_abs']:.5g}, {svh_stats['max_abs']:.5g}], {total_sec:.1f}s)",
        flush=True,
    )
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layers", required=True, help="Layer indices/ranges, e.g. 0 or 0-39 or 0-3,5")
    ap.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR))
    ap.add_argument(
        "--header",
        type=Path,
        default=None,
        help="Optional cached FITQ header JSON path (defaults to <out-dir>/fitq_header.json; fetched remotely if absent)",
    )
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument(
        "--expected-weights-sha256",
        default="",
        help="Optional expected meta.weights_sha256 to pin remote FITQ payload identity",
    )
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no-verify", action="store_true", help="Skip per-tensor SHA-256 verification")
    ap.add_argument("--no-skip-existing", action="store_true", help="Overwrite already-exported layers")
    args = ap.parse_args()

    layers = parse_layers(args.layers)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    header_path = args.header if args.header is not None else (args.out_dir / "fitq_header.json")

    client = HttpRangePool(args.url)
    pre = client.read_range(0, 16)
    magic, ver, remote_H = struct.unpack("<4sIQ", pre)
    if magic != FITQ_MAGIC or ver != 1:
        raise ValueError(f"Remote preamble mismatch: magic={magic!r}, ver={ver}")
    payload_start = 16 + remote_H

    if header_path.is_file() and header_path.stat().st_size == remote_H:
        print(f"Loading cached FITQ header {header_path} ({remote_H:,} bytes) ...", flush=True)
        header_bytes = header_path.read_bytes()
    else:
        print(f"Fetching remote FITQ 1.0 header ({remote_H:,} bytes) -> {header_path} ...", flush=True)
        header_bytes = client.read_range(16, remote_H)
        tmp_hdr = header_path.with_suffix(".json.tmp")
        tmp_hdr.write_bytes(header_bytes)
        os.replace(tmp_hdr, header_path)

    header = json.loads(header_bytes.decode("ascii"))
    if header.get("format") != "FITQ" or header.get("version") != 1:
        raise ValueError("Invalid FITQ header JSON")
    if args.expected_weights_sha256:
        got_sha = str(header.get("meta", {}).get("weights_sha256", ""))
        if got_sha != args.expected_weights_sha256:
            raise ValueError(
                f"Remote FITQ weights_sha256 mismatch: expected {args.expected_weights_sha256}, got {got_sha}"
            )

    print(
        f"Verified remote FITQ 1.0 preamble: H={remote_H:,}, payload_start={payload_start:,}, "
        f"workers={args.workers}, layers={layers}",
        flush=True,
    )

    for layer in layers:
        export_layer(
            client,
            header,
            payload_start,
            layer,
            args.out_dir,
            workers=args.workers,
            verify_sha=not args.no_verify,
            skip_existing=not args.no_skip_existing,
        )


if __name__ == "__main__":
    main()
