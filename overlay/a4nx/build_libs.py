#!/usr/bin/env python3
"""CPU-only builder and ptxas identity gate for the 5 A4NX libraries.

Runs inside dsv41:k4-tc-r2 with CUDA_VISIBLE_DEVICES='' (invoked by build.sh).
Pure-Python functions (parse_ptxas, check_ds41_ptxas_gate, build_specs, choose_jobs)
are importable without torch for Mac unit tests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import patch_a4nx

HERE = Path(__file__).resolve().parent
CONTROL_NAME = "_a4nx_ds41_C"
PORT_WIDTHS = (768, 640, 512, 384)
FLAG_MINUTES = 45.0


def mem_available_gib() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    except OSError:
        return None
    return None


def choose_jobs(mem_gib: float | None) -> int:
    if mem_gib is not None and mem_gib < 16.0:
        return 1
    return 2


def build_specs(vendor_csrc: Path, patched_csrc: Path) -> list[dict]:
    specs = [{
        "key": "control",
        "name": CONTROL_NAME,
        "width": 768,
        "csrc": vendor_csrc,
        "namespace": "exl3",
        "defines": ["-DNDEBUG", "-DUSE_CUDA"],
    }]
    for w in PORT_WIDTHS:
        lib = f"_a4nx_tp4_i{w}_C"
        ns = f"a4nx_i{w}"
        specs.append({
            "key": f"i{w}",
            "name": lib,
            "width": w,
            "csrc": patched_csrc,
            "namespace": ns,
            "defines": [
                "-DNDEBUG", "-DUSE_CUDA",
                f"-DA4NX_I={w}",
                f"-DA4NX_LIB_NAME={lib}",
                f"-Dexl3={ns}",
            ],
        })
    return specs


def parse_ptxas_log(text: str, demangle=None) -> list[dict]:
    """Parse nvcc -Xptxas=-v output into [{mangled, kernel, registers, spill_st, spill_ld}]."""
    raw, fn, spill = [], None, (0, 0)
    for line in text.splitlines():
        m = re.search(r"Compiling entry function '([^']+)' for 'sm_80'", line)
        if m:
            fn, spill = m.group(1), (0, 0)
            continue
        m = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m and fn:
            spill = (int(m.group(1)), int(m.group(2)))
            continue
        m = re.search(r"Used (\d+) registers", line)
        if m and fn:
            raw.append((fn, int(m.group(1)), spill))
            fn = None
    if not raw:
        return []
    mangled_list = [r[0] for r in raw]
    if demangle is not None:
        demangled = demangle(mangled_list)
    else:
        proc = subprocess.run(["c++filt"], input="\n".join(mangled_list), capture_output=True, text=True, check=False)
        demangled = proc.stdout.splitlines() if proc.returncode == 0 else mangled_list
    if len(demangled) != len(raw):
        demangled = mangled_list
    return [
        {"mangled": fn, "kernel": d, "registers": regs, "spill_st": sp[0], "spill_ld": sp[1]}
        for (fn, regs, sp), d in zip(raw, demangled)
    ]


def is_ds41_kernel(kernel: str) -> bool:
    return (
        "Family<5120, 768," in kernel
        or "Shape<5120, 768," in kernel
        or "Shape<768, 5120," in kernel
        or "i8_operand<5120," in kernel
        or "i8_operand<768," in kernel
    )


def is_stripped_family_kernel(kernel: str) -> bool:
    return (
        "Family<4096," in kernel
        or "Family<2560," in kernel
        or "Shape<4096," in kernel
        or "Shape<2048, 4096," in kernel
        or "Shape<2560," in kernel
        or "Shape<640, 2560," in kernel
        or "i8_operand<4096," in kernel
        or "i8_operand<2048," in kernel
    )


def check_ds41_ptxas_gate(control_rows: list[dict], port768_rows: list[dict]) -> dict:
    """Verify every Ds41* kernel in control has identical (registers, spill_st, spill_ld) in i768,
    and that i768 contains zero GLM/Qwen family kernels."""
    ctrl_ds41 = {r["kernel"]: (r["registers"], r["spill_st"], r["spill_ld"]) for r in control_rows if is_ds41_kernel(r["kernel"])}
    port_norm = {
        r["kernel"].replace("a4nx_i768::", "exl3::"): (r["registers"], r["spill_st"], r["spill_ld"])
        for r in port768_rows
    }
    missing = sorted(k for k in ctrl_ds41 if k not in port_norm)
    mismatched = []
    for k, want in sorted(ctrl_ds41.items()):
        got = port_norm.get(k)
        if got is not None and got != want:
            mismatched.append({"kernel": k, "control": list(want), "port768": list(got)})
    leaked = sorted(r["kernel"] for r in port768_rows if is_stripped_family_kernel(r["kernel"]))
    extra_port = sorted(k for k in port_norm if k not in ctrl_ds41)
    ok = bool(ctrl_ds41) and not missing and not mismatched and not leaked
    return {
        "ok": ok,
        "control_ds41_count": len(ctrl_ds41),
        "port768_total_count": len(port768_rows),
        "missing": missing,
        "mismatched": mismatched,
        "leaked_glm_qwen": leaked,
        "added_in_port768_count": len(extra_port),
    }


def write_ptxas_tsv(path: Path, rows: list[dict]) -> None:
    lines = ["registers\tspill_st\tspill_ld\tkernel"]
    for r in rows:
        lines.append(f"{r['registers']}\t{r['spill_st']}\t{r['spill_ld']}\t{r['kernel']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_one(spec: dict, out_dir: Path, build_root: Path, max_jobs: int) -> dict:
    name = spec["name"]
    csrc = Path(spec["csrc"])
    bdir = build_root / name
    bdir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"build-{name}.log"
    defines = spec["defines"]
    cuda_flags = [
        "-O3", "-std=c++20", *defines,
        "--expt-relaxed-constexpr", "--expt-extended-lambda", "-Xptxas=-v",
        "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__",
    ]
    sources = [str(csrc / "moe_prefill.cu"), str(csrc / "module_a4nx.cpp")]
    code = (
        f"from torch.utils import cpp_extension as c; "
        f"c.load(name={name!r}, sources={sources!r}, "
        f"extra_include_paths=[{str(csrc)!r}], extra_cuda_cflags={cuda_flags!r}, "
        f"extra_cflags=['-O3', '-std=gnu++20', *{defines!r}], build_directory={str(bdir)!r}, "
        f"is_python_module=False, verbose=True, with_cuda=True)"
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TORCH_CUDA_ARCH_LIST"] = "8.0"
    env["MAX_JOBS"] = str(max_jobs)
    t0 = time.monotonic()
    with open(log_path, "w", encoding="utf-8") as f:
        proc = subprocess.run([sys.executable, "-c", code], stdout=f, stderr=subprocess.STDOUT, env=env)
    elapsed = round(time.monotonic() - t0, 2)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    rows = parse_ptxas_log(text)
    ptxas_path = out_dir / f"ptxas-{name}.txt"
    write_ptxas_tsv(ptxas_path, rows)
    spills = [r for r in rows if r["spill_st"] or r["spill_ld"]]
    rec = {
        "key": spec["key"],
        "name": name,
        "width": spec["width"],
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "kernels": len(rows),
        "spills": len(spills),
        "max_registers": max((r["registers"] for r in rows), default=0),
        "log": log_path.name,
        "ptxas": ptxas_path.name,
        "sha256": None,
        "so": None,
        "flags": [],
    }
    if spills:
        rec["flags"].append(f"SPILL:{len(spills)}_kernels")
    if proc.returncode == 0:
        so_src = bdir / f"{name}.so"
        so_dst = out_dir / f"{name}.so"
        shutil.copy2(so_src, so_dst)
        rec["so"] = so_dst.name
        rec["sha256"] = hashlib.sha256(so_dst.read_bytes()).hexdigest()
    else:
        rec["error_tail"] = text[-2000:]
    return rec, rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build control + 4 TP4 A4NX libraries CPU-only")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--build-root", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=0, help="parallel libraries (0=auto by MemAvailable)")
    ap.add_argument(
        "--widths",
        default="",
        help="Optional comma-separated subset of TP4 widths to build (e.g. 640,512); empty builds all + control gate",
    )
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    args.build_root.mkdir(parents=True, exist_ok=True)
    patched_csrc = args.build_root / "patched-csrc"
    patch_hashes = patch_a4nx.apply_patch(HERE / "vendor" / "csrc", patched_csrc)

    mem_gib = mem_available_gib()
    workers = args.jobs if args.jobs > 0 else choose_jobs(mem_gib)
    all_specs = build_specs(HERE / "vendor" / "csrc", patched_csrc)
    if args.widths.strip():
        want_keys = {f"i{int(w.strip())}" for w in args.widths.split(",") if w.strip()}
        specs = [s for s in all_specs if s["key"] in want_keys]
        if not specs:
            raise SystemExit(f"No matching widths for --widths={args.widths!r}")
    else:
        specs = all_specs
    print(f"A4NX_BUILD start workers={workers} mem_avail_gib={mem_gib} libs={len(specs)}", flush=True)

    t_all = time.monotonic()
    flagged_45m = False
    records: dict[str, dict] = {}
    ptxas_by_key: dict[str, list[dict]] = {}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(build_one, spec, args.out, args.build_root, 1): spec for spec in specs}
        for fut in as_completed(futs):
            spec = futs[fut]
            rec, rows = fut.result()
            records[spec["key"]] = rec
            ptxas_by_key[spec["key"]] = rows
            elapsed_total = time.monotonic() - t_all
            if elapsed_total > FLAG_MINUTES * 60 and not flagged_45m:
                flagged_45m = True
                print(f"FLAG build elapsed {elapsed_total / 60:.1f} min > {FLAG_MINUTES:.0f} min; continuing", flush=True)
            print(
                f"A4NX_LIB {rec['name']} ok={rec['ok']} elapsed={rec['elapsed_s']}s "
                f"kernels={rec['kernels']} spills={rec['spills']} max_reg={rec['max_registers']} "
                f"sha256={(rec['sha256'] or '-')[:12]}",
                flush=True,
            )

    subset_mode = bool(args.widths.strip())
    if subset_mode:
        gate = {"ok": True, "skipped": True, "reason": f"subset build --widths={args.widths}"}
    else:
        gate = {"ok": False, "reason": "control or i768 failed to build"}
        if records.get("control", {}).get("ok") and records.get("i768", {}).get("ok"):
            gate = check_ds41_ptxas_gate(ptxas_by_key["control"], ptxas_by_key["i768"])
        print(f"A4NX_PTXAS_GATE ok={gate['ok']} ds41={gate.get('control_ds41_count')} "
              f"missing={len(gate.get('missing', []))} mismatched={len(gate.get('mismatched', []))} "
              f"leaked={len(gate.get('leaked_glm_qwen', []))}", flush=True)

    ordered = [records[s["key"]] for s in specs]
    sha_lines = [f"{r['sha256']}  {r['so']}" for r in ordered if r["sha256"] and r["so"]]
    (args.out / "sha256.txt").write_text("\n".join(sha_lines) + ("\n" if sha_lines else ""), encoding="utf-8")

    receipt = {
        "schema": "a4nx-rung1-build/1",
        "elapsed_total_s": round(time.monotonic() - t_all, 2),
        "mem_available_gib": None if mem_gib is None else round(mem_gib, 2),
        "workers": workers,
        "flagged_over_45m": flagged_45m,
        "patch_csrc_sha256": patch_hashes,
        "libraries": ordered,
        "ptxas_gate": gate,
        "ok": all(r["ok"] for r in ordered) and bool(gate["ok"]),
    }
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
