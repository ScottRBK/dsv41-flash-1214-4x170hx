# DeepSeek-V4.1-Flash-1214 on 4× NVIDIA CMP 170HX (Optimized `sm_80` Recipe)

High-throughput serving recipe for **DeepSeek-V4.1-Flash-1214** on four unlocked **64 GiB NVIDIA CMP 170HX** GPUs (`TP=4`, PCIe Gen2 x16 P2P) at the stock **180 W/card** power limit, with a **`1,076,354`-token pure-`bfloat16` KV cache** (`4.11×` concurrency at `262,144` context) and **no quality downgrade** (routed MoE upgraded from EXL3 `2.90 bpw` to FITQ `3.00 bpw`, or optionally kept on EXL3 `2.90 bpw`).

Built as a Docker overlay on top of the public [Morrowmake `dsv41-flash-cmp170hx-recipe`](https://github.com/Morrowmake/dsv41-flash-cmp170hx-recipe) / [`vllm-cmp170hx`](https://github.com/Morrowmake/vllm-cmp170hx) base image with zero `.so` binaries committed to git: all custom `sm_80` CUDA/C++ extensions (`_exl3_C`, `_mxfp8_thin_C`, `_decops_C`, AVX2 `_host_shm_cpu_reduce`, and fused `librot1024_h8`) compile from source during `./build.sh`, while the two Apache-2.0 FITQ 1.0 (`key=262`) TP4 kernels (`_a4nx_tp4_i{512,640}_C.so`) and optional MIT dense MXFP8 extension (`_dsv41_dense_mxfp8_r5.so`; disableable via `FETCH_DENSE_R5=0 ./build.sh`) are fetched at build time from pinned commit `be8244d8` with strict SHA-256 verification.

## Measured Performance (`4× CMP 170HX @ 180 W`, pure `bfloat16` KV)

Measured over LAN across all **120 cells** (`5k–200k` × `1–4×` × `prose, code, structured`, `max_tokens=512`, `thinking=false`, `seed=42`, verified idle, `120/120 OK`, `0` errors) using a 120-cell multi-context OpenAI streaming benchmark harness against the stock Morrowmake `1214` EXL3 `2.90 bpw` baseline on the exact same machine (AMD EPYC 7282, 128 GB RAM, SSD Engram):

### Cold Prefill & Mixed-Load Scaling (Median across `prose / code / structured`)

| Context | Conc | Cold TTFT (`Base → Opt`) | Cold Prefill Agg (`Base → Opt`) | Prefill Speedup | Cold Decode Agg (`Base → Opt`) |
|---:|---:|---:|---:|---:|---:|
| **5k** | 1× | `1.43s → 1.07s` | `3,489 → 4,640 tok/s` | `1.33×` | `149.4 → 209.6 tok/s` |
| **5k** | 4× | `7.26s → 2.63s` | `1,511 → 5,087 tok/s` | **`3.37×`** | `114.9 → 269.3 tok/s` |
| **20k** | 1× | `5.52s → 3.92s` | `3,646 → 5,100 tok/s` | `1.40×` | `128.3 → 230.0 tok/s` |
| **20k** | 4× | `31.02s → 10.03s` | `1,397 → 5,052 tok/s` | **`3.62×`** *(peak `3.69×`)* | `35.8 → 124.9 tok/s` (**`3.49×`**) |
| **50k** | 1× | `14.28s → 10.45s` | `3,512 → 4,763 tok/s` | `1.36×` | `148.6 → 183.3 tok/s` |
| **50k** | 4× | `80.11s → 26.65s` | `1,346 → 4,684 tok/s` | **`3.48×`** | `14.8 → 56.5 tok/s` (**`3.81×`**) |
| **120k** | 1× | `37.49s → 29.71s` | `3,191 → 4,050 tok/s` | `1.27×` | `126.0 → 180.2 tok/s` |
| **120k** | 4× | `166.50s → 77.13s` | `1,587 → 3,835 tok/s` | **`2.42×`** | `7.6 → 20.6 tok/s` (**`2.71×`**) |
| **200k** | 1× | `68.60s → 56.51s` | `2,894 → 3,543 tok/s` | `1.22×` | `122.8 → 159.1 tok/s` |
| **200k** | 4× | `274.02s → 148.87s` | `1,699 → 3,326 tok/s` | **`1.96×`** | `5.0 → 10.9 tok/s` (**`2.17×`**) |

- Peak cold prefill: **`5,222 tok/s`** (`5k 2× code`). Full 60-cell cold suite elapsed dropped **`115.4 min → 56.6 min` (`2.04×`)**.

### Warm `cached-prefix` Decode (`~99.5%` prefix hit, `T=1.0`, `60/60 OK`)

| Context | Warm TTFT `1× / 4×` (`Base → Opt`) | `4×` Agg Decode `prose / code / struct` (`Base → Opt`) | `4×` Speedup |
|---:|---:|---:|---:|
| **5k** | `0.49 / 1.66s → 0.28 / 0.70s` | `209.3 / 243.5 / 290.5 → 335.3 / 380.9 / 385.5` | `1.60 / 1.56 / 1.33×` |
| **20k** | `0.59 / 1.90s → 0.33 / 0.86s` | `206.2 / 261.9 / 236.2 → 323.7 / 404.9 / 363.5` | `1.57 / 1.55 / 1.54×` |
| **50k** | `0.77 / 2.31s → 0.43 / 0.98s` | `185.1 / 246.2 / 213.3 → 313.4 / 360.4 / 329.8` | `1.69 / 1.46 / 1.55×` |
| **120k** | `1.01 / 2.14s → 0.70 / 1.35s` | `191.4 / 212.7 / 186.6 → 278.9 / 323.5 / 299.5` | `1.46 / 1.52 / 1.61×` |
| **200k** | `1.54 / 3.54s → 1.12 / 2.01s` | `153.7 / 177.9 / 162.8 → 232.9 / 271.2 / 236.3` | `1.51 / 1.52 / 1.45×` |

- Warm geomean across all 60 cells: **`1.78×` faster TTFT**, **`1.53×` faster `4×` agg decode**.

### Controlled Decode & `WEIGHT_MODE=exl3` vs `WEIGHT_MODE=fitq`

| Workload (`1k` cached prefix, `180 W`) | Stock EXL3 `2.90` | This Recipe (`WEIGHT_MODE=exl3`) | This Recipe (`WEIGHT_MODE=fitq`, Default) |
|---|---:|---:|---:|
| Cold `5k` / `4×5k` prefill | `3,003` / `2,056` | `4,545` / `5,024` | **`4,594` / `5,049`** |
| Decode `1×` code (`T=0` / `T=1.0`) | `252.2` / `225.6` | `313.0` / `316.1` | **`377.1` / `350.4`** (`1.50× / 1.55×`) |
| Decode `1×` prose (`T=0` / `T=1.0`) | `141.7` / `124.6` | `171.0` / `150.4` | **`201.1` / `173.5`** (`1.42× / 1.39×`) |
| Decode `4×` code / prose (`T=0`) | `394.5` / `258.9` | `515.8` / `336.4` | **`627.1` / `402.0`** (`1.59× / 1.55×`) |
| Verbatim code edit (`SuffixHybrid`) | `~252` | `428.7` | **`507.4`** (**`2.01×`**) |

Peak thermals across sustained `120k–200k × 4×` load under the untouched `180 W`/card cap: `61 / 60 / 58 / 63 °C` core, `69 / 65 / 64 / 69 °C` memory, `0` ECC errors.

---

## Hardware & Software Requirements

- **GPUs:** 4× unlocked NVIDIA CMP 170HX (64 GiB HBM2e, 74 SMs, `sm_80`) with PCIe P2P enabled (`NODE` topology).
- **Host CPU/RAM:** x86_64 CPU with AVX2 (`16+` physical cores recommended for `cpu_reduce` pinning on cores `8..15`; see [Tuning](#tuning--hardware-notes) for smaller CPUs), `>= 128 GB` RAM (uses SSD Engram streaming with `20 GiB` row cache; hosts with `>= 256 GB` RAM can hold Engram in RAM).
- **Disk:** Fast NVMe SSD.
  - `WEIGHT_MODE=fitq` (default): ~865 GiB (`476 GiB` official `1214` FP8/Engram + `197 GiB` EXL3 `2.90 bpw` / `4.0 bpw` drafter + `191 GiB` FITQ `3.00 bpw` 40-layer routed experts).
  - `WEIGHT_MODE=exl3`: ~675 GiB (skips the `191 GiB` FITQ export).
- **Runtime:** Docker + NVIDIA Container Toolkit.

---

## Quick Start

```bash
git clone https://github.com/ScottRBK/dsv41-flash-1214-4x170hx.git
cd dsv41-flash-1214-4x170hx
cp .env.example .env
# Edit .env if you want HOST=0.0.0.0 (LAN), WEIGHT_MODE=exl3, or an existing MODELS_DIR

# 1. Build the image locally from source (CPU-only; compiles all sm_80 CUDA/C++ kernels)
./build.sh

# 2. Download checkpoints and build symlinked hybrid views (resumable, runs inside container)
./download.sh

# 3. Start the server on :8000 (container name: dsv41-flash)
./start.sh

# 4. Run smoke test (chat + tool calling)
./scripts/smoke.sh
```

Stop the container cleanly with `./stop.sh`.

### Reusing Existing Morrowmake `1214` Downloads
If you already downloaded `DeepSeek-V4.1-Flash-1214` and `DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw` via Morrowmake's recipe, point `MODELS_DIR` in `.env` at that `models/` directory:

```bash
MODELS_DIR=/path/to/dsv41-flash-cmp170hx-recipe/models ./download.sh
MODELS_DIR=/path/to/dsv41-flash-cmp170hx-recipe/models ./start.sh
```

`download.sh` skips already-downloaded files and only streams the 40 FITQ `3.00 bpw` layers (`~191 GiB`, pinned to revision `b916952d26e625aa1e4d5b640fd4f80d0937148b` with both container `weights_sha256` and per-tensor SHA-256 verification) and creates the symlinked FITQ hybrid view (or skips FITQ completely if `WEIGHT_MODE=exl3`).

---

## What's Inside

1. **74-SM Native FITQ `3.00 bpw` INT8 Tensor Core Routed MoE (`overlay/fitq/`, `overlay/plugin/vllm_sm80/kernels/fitq/`):**
   - Upgrades routed MoE experts from EXL3 `2.90 bpw` to `AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw` (`Codebook=5` `t3`, strictly higher bitrate and quality: `KL=0.0134`, `code KL=0.0037`, `98.79%` Top-1).
   - Moves MoE compute from ALU/FP16-bound EXL3 dequant (`7.46 ms/step`) onto Ampere's `2×`-throughput INT8 Tensor Cores (`4.33 ms/step` across all 40 layers).
   - Includes a zero-spill fused `rot1024_h8.cu` input Hadamard kernel (`librot1024_h8.so`), hardened per-width hook (`fitq_tp4_hook.py`), and a **74-SM CMP 170HX native `dispatch_table.json`** calibrated on real `L00` weights (replacing 108-SM A100 tuning; `scripts/calibrate_fitq_74sm.py` included).
2. **Pipelined Multi-Strip AVX2 CPU-Reduce `HostShm` (`vllm_sm80/distributed/host_shm_cpu_reduce.cpp`):**
   - Replaces GPU-side decode all-reduce (`16–1536 KiB`) with an 8-strip, 2-block pipelined AVX2 CPU reducer (`cpu_s8_p2`) pinned to EPYC cores `8..15` (`<0.06%` idle CPU, bit-exact across 248 test vectors).
   - `1.22–1.43×` faster than GPU `hostshm` across `20–1280 KiB` (~96% of PCIe Gen2 wire speed) and frees 72/74 SMs so overlapped side-stream ops (`_delayed_finish`) run `3.43×` faster.
3. **`True-Ring C=2` Double-Buffered CE All-Reduce + Cross-Layer Prefill Overlap:**
   - Lossless `2b+3b` compressed copy-engine ring (`>= 1.5 MiB`) overlapped across layers and causal attention slices (`VLLM_SM80_PREFILL_SLICE_ATTN=1`), paired with `--prefill-chunk-with-decodes 2048` to eliminate the `4×` concurrent cold-prefill collapse.
4. **74-SM Hybrid Dense MXFP8 (`dense_r5` + `mxfp8_thin` V5.3 + Shape-Gated `BM=128` Prefill):**
   - Combines Adrien Brault's MIT-licensed SM80 AOT `dense_r5` (`ksplit_nobarrier`/`splitk_wide`, fetched by SHA-256 during `docker build` with safe `weakref.finalize`-cached E8M0 scale guards) with our source-built 8-slot stream-isolated `mxfp8_thin` V5.3 and `BM=128` prefill GEMM (`1.06–1.68×` vs Marlin).
   - Pass `FETCH_DENSE_R5=0 ./build.sh` to build 100% offline/air-gapped from source using `mxfp8_thin` V5.3 alone.
5. **Fused `sm_80` Decode Operators (`csrc/decops/`) & `mhc_post` VRAM Fix (`sm80_mhc.py`):**
   - Custom CUDA `router_fused` v6 (FP64 DMMA, `0/1,116` routing ID mismatches), `wo_a_grouped` v3, CUDA `mhc_finish`, `prep_graph` capture (`VLLM_SM80_PREP_GRAPH_SWITCH`), `engram.wkv` decode replica, `markov_w2` 4× slice, `round_once` BF16 `hostshm`, and `SPLITKV_DECODE=1`.
   - Replaced `mhc_post`'s `[2048, 4, 4, 5120]` FP32 `640 MiB` broadcast with exact `torch.matmul` + in-place `addcmul_`, cutting peak activation VRAM by `563 MiB` and unlocking **`1,076,354` pure-`bfloat16` KV tokens** at `VLLM_SM80_GPU_MEM_UTIL=0.97`.
6. **Speculative Decoding (`dspark_suffix.py` + `dspark_depth_hint.py` + `dspark_depth_policy.json`):**
   - Acceptance-driven DSpark depth (`base=5` during stochastic `T=1.0` reasoning including `tool_choice="auto"` coding-agent turns, auto-promoting to `full=10` whenever a step accepts `>= 5` drafts on predictable code/edits; `K=5` across `2–8×` concurrency), plus `SuffixHybrid` (`min_n=8, min_avail=3`) for `2.01×` speed on code edits/refactors.

---

## Tuning & Hardware Notes

- **CPU core count (< 16 physical cores):** `config/prod.env` enables `VLLM_SM80_HOSTSHM_CPU_REDUCE=1` with `8` strips pinned starting at core `8` (designed for 16-core EPYC / Threadripper hosts so GPU worker threads stay on cores `0..7`; the C++ launcher automatically falls back to available cores on smaller CPUs). You can also tune `VLLM_SM80_HOSTSHM_CPU_STRIPS=4` + `VLLM_SM80_HOSTSHM_CPU_CORE_BASE=4`, or disable with `VLLM_SM80_HOSTSHM_CPU_REDUCE=0`.
- **Host RAM:** `VLLM_ENGRAM_ROW_CACHE_GIB` is left unset by default so `engram_placement.sh` auto-sizes the SSD row cache to your host's available memory (and keeps Engram in host RAM on `>= 256 GiB` machines). On `128 GB` hosts, setting `VLLM_ENGRAM_ROW_CACHE_GIB=20` in `.env` reproduces the benchmarked config cleanly (`MemAvailable` sits around `6–20 GiB` once loaded).
- **Hosts with a 5th GPU (e.g. display card):** `start.sh` passes `--gpus all`, and `p2p_check.sh` probes all visible GPUs before `serve.sh` selects `0,1,2,3`. Set `CUDA_VISIBLE_DEVICES=0,1,2,3` (the 4 CMP 170HX indices) in `.env` so an extra card cannot trip the P2P check.
- **Security:** `HOST=127.0.0.1` by default. Set `HOST=0.0.0.0` only on a trusted LAN (note: Docker port publishing bypasses `ufw` by default), or set `API_KEY=...` in `.env`.
- **Re-calibrating FITQ on different SM counts (e.g. A100 108 SMs):** Mount `scripts/` and your exported `L00` shard into the built image (with the server stopped):
  ```bash
  docker run --rm --gpus device=0 \
    -v "$PWD/scripts:/scripts:ro" \
    -v "$PWD/models/fitq-3.0bpw-experts:/models/fitq-3.0bpw-experts:ro" \
    -v "$PWD/overlay/plugin/vllm_sm80/kernels/fitq:/out" \
    --entrypoint /opt/venv/bin/python3 dsv41-flash-1214-4x170hx:latest \
    /scripts/calibrate_fitq_74sm.py --out /out/dispatch_table.json
  ```
- **Dry run:** `DRY=1 ./start.sh` prints the exact resolved environment (with `VLLM_API_KEY` redacted) and `vllm serve` command without touching GPUs.

---

## Credits & Licenses

Recipe scripts, configuration, and documentation are MIT-licensed ([`LICENSE`](LICENSE)); new and modified `vllm_sm80` plugin files under `overlay/plugin/` carrying Apache-2.0 headers retain the Apache-2.0 license. See [`NOTICE`](NOTICE) and [`licenses/`](licenses/) for full credits to **Morrowmake**, **Adrien Brault**, **Alex Brandes**, **Curtis White (CurtisAccelerate)**, **Turboderp (ExLlamaV3)**, **GNmac-lab**, **Matt Belli**, **LibertAIDAI**, **DeepSeek**, and the **vLLM** project.
