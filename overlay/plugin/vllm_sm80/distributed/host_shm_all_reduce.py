# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified 2026-12 for dsv41-flash-1214-4x170hx (from Morrowmake/vllm-cmp170hx e11b375ab9).
"""Host-staged all-reduce and all-gather for multiple GPUs on one node.

Why this exists
---------------
On PCIe-only parts whose driver refuses peer access -- or on AMD EPYC Rome
platforms where small P2P posted MMIO writes suffer higher fabric latency than
host-staged shared memory (the 4x NVIDIA CMP 170HX on EPYC 7282 is the case
this was built for) -- every all-reduce and all-gather of decode-sized messages
is latency- and PCIe-wire-bound.

This communicator uses **shared host memory**: one POSIX shm segment mmap'd by
all TP ranks, so they share the same physical pages, and
`cudaHostRegister(Mapped|Portable)` in each rank so every GPU has a device
pointer to them. Ranks synchronise on flags in that same host memory and the
kernels read peers' contributions zero-copy over PCIe. No peer access, no IPC
handles.

All-reduce algorithms (dispatched on dtype & message size only, so every rank
picks the same one):

  * raw one-shot (`oneshot`): publish N bytes, barrier, reduce all ranks'
    slots (4N host bytes per rank, 1 barrier).
  * raw two-shot (`twoshot`): reduce-scatter then all-gather (2.5N host bytes
    per rank, 2 barriers).
  * DMA-publish two-shot (`twoshot_dma`): D2H `cudaMemcpyAsync` publish at
    6.70 GB/s instead of 4.01 GB/s kernel stores.
  * 100%-uint4, 128B-aligned outlier-immune 12-bit lossless BF16 (`oneshot_z`,
    `twoshot_z`, `all_gather_z`): each 32-lane warp packs 30 uint4 packs
    (240 BF16 values = 480 B raw) into EXACTLY 24 uint4 quads = 384 B
    (3 x 128B PCIe cache lines = 80.0% wire) with 4 x 8-lane mean-centered
    base exponents `T_g = clamp(mean_nz + 4, 14, 254)` (covering 14 octaves
    `[T_g - 13 .. T_g]` + exact zero/subnormal code 0) plus **20 inline
    escape bytes** (`code = 15`, up to 8.3% arbitrary 1000x outliers, tiny
    1e-6 channels, Infs, or NaNs per block with ZERO overflow traffic!). Even
    on adversarial uniform-random uint16 blocks exceeding 20 escapes, the
    fallback transfers 16 coalesced uint4 quads (256 B = 2 x 128B lines) —
    ZERO 8-byte PCIe TLPs anywhere, 100% bit-exact for all 65,536 BF16 bit
    patterns.

All-gather (`host_all_gather`):

  * Uses its own completely isolated barrier flags (`Header::ag_arrive`),
    device generation counter (`ag_seq`), and host-shm data slots (`ag_slots`,
    `ag_dma`) so it NEVER races with concurrent `host_all_reduce` calls running
    on another CUDA stream (e.g., EarlyEngram `_prefetch_stream` beside decoder
    compute on `main_stream`).
  * Supports any dtype and any `dim` with direct `dim`-strided scatter (no
    extra `movedim` copy when `inner_bytes % 16 == 0`), CUDA-graph capturable
    for messages up to `AG_CHUNK_CAP` (1 MiB/rank), and chunked eager support
    up to `AG_MAX_BYTES` (32 MiB/rank).
"""

from __future__ import annotations

import atexit
import ctypes
import fcntl
import hashlib
import math
import mmap
import os
import subprocess
import threading
import time

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

SUPPORTED_WORLD_SIZES = (2, 4, 8)

# --------------------------------------------------------------------------
# Tunables, measured on 4x CMP 170HX.
# --------------------------------------------------------------------------
MAX_BLOCKS = 32            # must match MAX_BLOCKS in the CUDA source
MAX_AG_BLOCKS = 16         # must match MAX_AG_BLOCKS in the CUDA source
MAX_CPU_STRIPS = 16        # must match MAX_CPU_STRIPS in CUDA & C++ sources
MAX_RANKS = 8              # must match MAX_RANKS in the CUDA source
HEADER_BYTES = 256 * 1024  # must match HEADER_BYTES in the CUDA source
FLAG_STRIDE = 128          # bytes per flag line; must match `struct Flag`
N_BARRIERS = 2             # must match the first extent of `Header::arrive`
PAGE = 4096

DEFAULT_THREADS = 1024
DEFAULT_BLOCK_CAP = 1
DEFAULT_HOST_CAP = 512 * 1024   # above this, fall back to NCCL/CE ring
DEFAULT_SPIN_TIMEOUT_S = 5.0
SM_CLOCK_HZ = 2.0e9        # upper bound on the GA100 SM clock, for the spin timeout

# Uncompressed thresholds (kept unchanged for existing CPU threshold tests).
TWO_SHOT_MIN_BYTES = 64 * 1024
DMA_MIN_BYTES = 256 * 1024

# Tuned BF16 crossovers on 4x CMP 170HX (PCIe Gen2 x16 + EPYC 7282).
# Raw oneshot (<28 KiB), raw twoshot (28..96 KiB), z12_u4 twoshot (>=96 KiB).
RAW_TWO_SHOT_MIN_BYTES = 28 * 1024
COMPRESS_MIN_BYTES = 96 * 1024
COMPRESS_TWO_SHOT_MIN_BYTES = 96 * 1024

# All-gather tunables: 1 MiB/rank per chunk (single-launch & graph-capturable
# for all decode sizes; chunked eager up to 32 MiB/rank for prefill fallback).
AG_CHUNK_CAP = 1024 * 1024
AG_MAX_BYTES = 32 * 1024 * 1024
AG_COMPRESS_MIN_BYTES = 48 * 1024
AG_DMA_MIN_BYTES = 128 * 1024

# Pipelined AVX2 CPU-reduce defaults (gated behind VLLM_SM80_HOSTSHM_CPU_REDUCE=1).
DEFAULT_CPU_REDUCE_MIN_BYTES = 16 * 1024
DEFAULT_CPU_REDUCE_MAX_BYTES = 1536 * 1024  # 1.5 MiB
DEFAULT_CPU_STRIPS = 8
DEFAULT_CPU_CORE_BASE = 8
SUPPORTED_CPU_STRIPS = (1, 2, 4, 8, 16)

_SUPPORTED = (torch.bfloat16, torch.float32)

REGISTER_RETRY_DELAYS_S = (0.05, 0.2, 0.5)

# --------------------------------------------------------------------------
CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>

#define CUDA_CHECK(expr)                                                      \
  do {                                                                        \
    cudaError_t _e = (expr);                                                  \
    TORCH_CHECK(_e == cudaSuccess, "CUDA error: ", cudaGetErrorString(_e));   \
  } while (0)

namespace hostshm {

constexpr int MAX_BLOCKS = 32;
constexpr int MAX_AG_BLOCKS = 16;
constexpr int MAX_CPU_STRIPS = 16;
constexpr int MAX_RANKS = 8;
constexpr int64_t HEADER_BYTES = 256 * 1024;
constexpr int kMaxWarps = 32;
constexpr int kZBlockPacks = 30;  // 240 BF16 values = 480 B raw -> 384 B (24 uint4s, 3 x 128B lines)
constexpr int kZQuads = 24;       // 24 * 16 = 384 B
constexpr int kZMaxInlineEsc = 20;// 20 inline escape bytes per 240 values (8.3% arbitrary outliers!)
constexpr int kTightSpinPolls = 200;

struct alignas(128) Flag {
  uint32_t v;
  uint32_t pad[31];
};
static_assert(sizeof(Flag) == 128, "Flag must be 128B");

struct alignas(128) CpuReadyLine {
  uint32_t v;           // offset 0:  gen flag (st.release.sys / CPU acquire)
  uint32_t dtype_code;  // offset 4:  0 = BF16, 1 = FP32 (written by rank 0 before v)
  uint64_t lo_units;    // offset 8:  strip start in 16B units
  uint64_t hi_units;    // offset 16: strip end   in 16B units
  uint32_t pad[26];     // offset 24..127 -> total 128 B
};
static_assert(sizeof(CpuReadyLine) == 128, "CpuReadyLine must be 128B");

struct Header {
  // Keep `arrive` and `err` at exact original offsets!
  Flag arrive[2][2][MAX_BLOCKS][MAX_RANKS];                  // offset      0, 131072 B
  Flag err[MAX_RANKS];                                       // offset 131072,   1024 B
  // Isolated barriers for host_all_gather (never races with concurrent AR!).
  Flag ag_arrive[2][2][MAX_AG_BLOCKS][MAX_RANKS];            // offset 132096,  65536 B
  // Isolated flags + metadata for pipelined AVX2 CPU-reduce!
  CpuReadyLine cpu_gpu_ready[2][MAX_CPU_STRIPS][MAX_RANKS];  // offset 197632,  32768 B
  Flag cpu_done[2][MAX_CPU_STRIPS];                          // offset 230400,   4096 B
};
static_assert(offsetof(Header, arrive) == 0, "arrive offset");
static_assert(offsetof(Header, err) == 131072, "err offset");
static_assert(offsetof(Header, ag_arrive) == 132096, "ag_arrive offset");
static_assert(offsetof(Header, cpu_gpu_ready) == 197632, "cpu_gpu_ready offset");
static_assert(offsetof(Header, cpu_done) == 230400, "cpu_done offset");
static_assert(sizeof(Header) == 234496, "Header size");
static_assert(sizeof(Header) <= HEADER_BYTES, "header does not fit");

__device__ __forceinline__ uint8_t* gather_base(uint8_t* base, int p, int nr,
                                                int64_t slot_bytes) {
  return base + HEADER_BYTES +
         (static_cast<int64_t>(2) * nr + p) * slot_bytes;
}

__device__ __forceinline__ uint8_t* scatter_dma_base(uint8_t* base, int nr,
                                                     int64_t slot_bytes) {
  return base + HEADER_BYTES + (static_cast<int64_t>(2) * nr + 2) * slot_bytes;
}

template <typename T, int N>
struct __align__(sizeof(T) * N) Vec {
  T d[N];
};

union PackBF16 {
  uint4 u;
  __nv_bfloat16 h[8];
};

__device__ __forceinline__ float up(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float up(float x) { return x; }
__device__ __forceinline__ void down(float x, __nv_bfloat16* o) { *o = __float2bfloat16(x); }
__device__ __forceinline__ void down(float x, float* o) { *o = x; }

// Streaming cache-bypass host loads/stores for zero-copy sysmem.
__device__ __forceinline__ uint4 ld_host_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void st_host_u4(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void st_host_u64(uint64_t* p, uint64_t v) {
  asm volatile("st.global.cs.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void st_host_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

template <typename T, int N>
__device__ __forceinline__ Vec<T, N> ld_vec_host(const Vec<T, N>* p) {
  uint4 raw = ld_host_u4(p);
  Vec<T, N> out;
  *reinterpret_cast<uint4*>(&out) = raw;
  return out;
}

template <typename T, int N>
__device__ __forceinline__ void st_vec_host(Vec<T, N>* p, const Vec<T, N>& v) {
  st_host_u4(p, *reinterpret_cast<const uint4*>(&v));
}

__device__ __forceinline__ void st_flag_release(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%1], %0;" ::"r"(v), "l"(p) : "memory");
}

__device__ __forceinline__ uint32_t ld_flag_acquire(uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// Bounded block-scope barrier:
//   - Single thread 0 performs st.release.sys AFTER __syncthreads() (PTX 8.x
//     cumulativity orders all CTA threads' prior stores before thread 0's
//     system-scope release without a duplicate MEMBAR.SYS).
template <int NR>
__device__ __forceinline__ bool block_barrier(Flag* row, uint32_t gen, int rank,
                                              unsigned long long spin_cycles,
                                              int* aborted) {
  const int tid = threadIdx.x;
  if (tid == 0) *aborted = 0;
  __syncthreads();
  if (tid == 0) {
    st_flag_release(&row[rank].v, gen);
  }
  if (tid < NR && tid != rank) {
    uint32_t* f = &row[tid].v;
    const long long t0 = clock64();
    int polls = 0;
    while (ld_flag_acquire(f) != gen) {
      if ((unsigned long long)(clock64() - t0) > spin_cycles) {
        *aborted = 1;
        break;
      }
      // 2-phase adaptive spin: zero-latency tight spin for synchronized decode
      // arrivals (~40-60 us), then polite 64 ns backoff under genuine skew.
      if (polls < kTightSpinPolls) {
        ++polls;
      } else {
#if __CUDA_ARCH__ >= 700
        __nanosleep(64u);
#endif
      }
    }
  }
  __syncthreads();
  return *aborted != 0;
}

__device__ __forceinline__ void bail(Header* h, uint32_t* seq, int b, int rank,
                                     uint32_t gen) {
  if (threadIdx.x == 0) {
    h->err[rank].v = gen | 0x80000000u;
    seq[b] = gen;
  }
}

// ---------------------------------------------------------------------------
// 100%-uint4, 128B-aligned outlier-immune 12-bit lossless BF16 codec (`z12_esc`)
//
// Each 32-lane warp packs 30 uint4 packs (240 BF16 values = 480 B raw) into
// EXACTLY 24 uint4 quads = 384 B = 3 x 128B PCIe cache lines (80.0% wire).
// 4 x 8-lane sub-groups (64, 64, 64, 48 values) each choose a mean-centered
// base exponent T_g = clamp(mean_nz + 4, 14, 254):
//   code 0     : ex == 0 (exact +0.0, -0.0, and all BF16 subnormals!)
//   code 1..14 : ex = T_g + 1 - code (14 octaves [T_g - 13 .. T_g])
//   code 15    : ESCAPE -> exact 8-bit exponent byte stored in the 20-byte
//                inline escape tail sh[91..95] (zero overflow for up to 20
//                arbitrary 1000x outliers, 1e-6 channels, Infs, or NaNs!).
// If a warp exceeds 20 escapes (e.g. adversarial uniform random uint16), T0 is
// set to 255 and all 240 raw exponent bytes are written/read via 16 coalesced
// uint4s (256 B = 2 x 128B lines) to ovf_base — ZERO 8-byte PCIe TLPs ever!
//
// Per-warp 384 B shared-memory layout (96 uint32_t words, 16B aligned):
//   sh[0..29]  : sm0 for lanes 0..29 (low 4 sign+mant bytes)
//   sh[30..59] : sm1 for lanes 0..29 (high 4 sign+mant bytes)
//   sh[60..89] : c4  for lanes 0..29 (8 x 4-bit exponent codes)
//   sh[90]     : h0  (bytes 0..3 = T0..T3; T0 == 255 signals coalesced ovf)
//   sh[91..95] : 20 inline escape exponent bytes (zero-padded)
//
// Per-slot memory layout for `total_blocks` blocks:
//   pay_base = slot + 0                       : 384 B/blk = 24 uint4s (3 x 128B)
//   ovf_base = slot + total_blocks * 384      : 256 B/blk = 16 uint4s (2 x 128B)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t half_of(const uint4& v, int i) {
  const uint32_t w = (i >> 1) == 0 ? v.x : ((i >> 1) == 1 ? v.y : ((i >> 1) == 2 ? v.z : v.w));
  return (i & 1) ? (w >> 16) : (w & 0xFFFFu);
}

__host__ __device__ __forceinline__ int64_t z12u4_ovf_off(int64_t total_blocks) {
  return total_blocks * 384;
}

__device__ __forceinline__ void encode_and_store_z12u4(
    const uint4& v,
    uint8_t* __restrict__ slot_base,
    int64_t blk,
    int64_t ovf_off,
    int lane,
    uint32_t* __restrict__ sh) {  // 96 uint32_t = 384 B per warp (16B aligned)
  uint32_t e[8];
  uint32_t sm0 = 0u, sm1 = 0u;
  uint32_t sum_e = 0u, cnt_nz = 0u;
  if (lane < kZBlockPacks) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t h = half_of(v, i);
      const uint32_t ex = (h >> 7) & 0xFFu;
      e[i] = ex;
      const uint32_t sb = ((h >> 8) & 0x80u) | (h & 0x7Fu);
      if (i < 4) sm0 |= sb << (8 * i);
      else sm1 |= sb << (8 * (i - 4));
      if (ex != 0u && ex != 255u) {
        sum_e += ex;
        cnt_nz += 1u;
      }
    }
  }

  // 8-lane sub-group mean non-zero exponent (lanes 30..31 contribute 0/0).
  sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, 1);
  cnt_nz += __shfl_xor_sync(0xFFFFFFFFu, cnt_nz, 1);
  sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, 2);
  cnt_nz += __shfl_xor_sync(0xFFFFFFFFu, cnt_nz, 2);
  sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, 4);
  cnt_nz += __shfl_xor_sync(0xFFFFFFFFu, cnt_nz, 4);

  int T_i = (cnt_nz > 0u) ? (static_cast<int>((sum_e + (cnt_nz >> 1)) / cnt_nz) + 4) : 127;
  if (T_i < 14) T_i = 14;
  if (T_i > 254) T_i = 254;
  const uint32_t my_T = static_cast<uint32_t>(T_i);

  uint32_t c4 = 0u;
  uint8_t my_esc[8];
  int n_esc = 0;
  if (lane < kZBlockPacks) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t ex = e[i];
      uint32_t code;
      if (ex == 0u) {
        code = 0u;
      } else if (ex <= my_T && (my_T - ex) <= 13u) {
        code = my_T + 1u - ex;  // 1..14
      } else {
        code = 15u;
        my_esc[n_esc++] = static_cast<uint8_t>(ex);
      }
      c4 |= code << (4 * i);
    }
  }

  int esc_inc = n_esc;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int a = __shfl_up_sync(0xFFFFFFFFu, esc_inc, off);
    if (lane >= off) esc_inc += a;
  }
  const int esc_off = esc_inc - n_esc;
  const int tot_esc = __shfl_sync(0xFFFFFFFFu, esc_inc, 31);

  if (tot_esc <= kZMaxInlineEsc) {
    uint32_t h0 = 0u;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      h0 |= (__shfl_sync(0xFFFFFFFFu, my_T, g * 8) & 0xFFu) << (8 * g);
    }
    if (lane < kZBlockPacks) {
      sh[lane] = sm0;
      sh[30 + lane] = sm1;
      sh[60 + lane] = c4;
    }
    if (lane == 30) {
      sh[90] = h0;
    }
    if (lane >= 27) {  // lanes 27..31 -> sh[91..95]
      sh[64 + lane] = 0u;
    }
    __syncwarp();
    if (n_esc > 0) {
      uint8_t* const esc_dst = reinterpret_cast<uint8_t*>(sh + 91);
      for (int j = 0; j < n_esc; ++j) {
        esc_dst[esc_off + j] = my_esc[j];
      }
    }
    __syncwarp();
  } else {
    // Rare fallback (>20 escapes in 240 values): 100% coalesced 16 x uint4 (256 B) overflow.
    if (lane < kZBlockPacks) {
      const uint32_t r0 = e[0] | (e[1] << 8) | (e[2] << 16) | (e[3] << 24);
      const uint32_t r1 = e[4] | (e[5] << 8) | (e[6] << 16) | (e[7] << 24);
      sh[lane * 2] = r0;
      sh[lane * 2 + 1] = r1;
    } else {
      sh[lane * 2] = 0u;
      sh[lane * 2 + 1] = 0u;
    }
    __syncwarp();
    if (lane < 16) {
      uint4* const ovf_dst = reinterpret_cast<uint4*>(slot_base + ovf_off + blk * 256);
      st_host_u4(ovf_dst + lane, reinterpret_cast<const uint4*>(sh)[lane]);
    }
    __syncwarp();
    if (lane < kZBlockPacks) {
      sh[lane] = sm0;
      sh[30 + lane] = sm1;
      sh[60 + lane] = 0u;
    }
    if (lane >= 26) {  // lanes 26..31 -> sh[90..95]
      sh[64 + lane] = (lane == 26) ? 0xFFFFFFFFu : 0u;
    }
    __syncwarp();
  }

  // ONE coalesced 16B store per active lane: 24 x uint4 = 384 B = 3 exact 128B lines!
  if (lane < kZQuads) {
    uint4* const dst = reinterpret_cast<uint4*>(slot_base) + blk * kZQuads;
    st_host_u4(dst + lane, reinterpret_cast<const uint4*>(sh)[lane]);
  }
  __syncwarp();
}

template <int K>
__device__ __forceinline__ uint4 pick_u4(const uint4 (&v)[K], int idx) {
  if constexpr (K == 1) {
    return v[0];
  } else if constexpr (K == 3) {
    return idx == 0 ? v[0] : (idx == 1 ? v[1] : v[2]);
  } else {
    uint4 res = v[0];
#pragma unroll
    for (int k = 1; k < K; ++k) {
      if (idx == k) res = v[k];
    }
    return res;
  }
}

// Parallel multi-peer 100%-uint4 128B-aligned read + inline decode!
template <int K>
__device__ __forceinline__ void load_and_decode_z12u4_peers(
    const uint8_t* const (&slot_bases)[K],
    int64_t blk,
    int64_t ovf_off,
    uint4 (&out_v)[K],
    int lane,
    uint32_t* __restrict__ sh) {
  uint4 q[K];
#pragma unroll
  for (int p = 0; p < K; ++p) {
    if (lane < kZQuads) {
      const uint4* const src = reinterpret_cast<const uint4*>(slot_bases[p]) + blk * kZQuads;
      q[p] = ld_host_u4(src + lane);
    }
  }
  const int sub = lane >> 3;  // 4 x 8-lane sub-groups
#pragma unroll
  for (int p = 0; p < K; ++p) {
    if (lane < kZQuads) {
      reinterpret_cast<uint4*>(sh)[lane] = q[p];
    }
    __syncwarp();
    const uint32_t h0 = sh[90];
    const uint32_t sm0 = (lane < kZBlockPacks) ? sh[lane] : 0u;
    const uint32_t sm1 = (lane < kZBlockPacks) ? sh[30 + lane] : 0u;
    if ((h0 & 0xFFu) < 255u) {
      const uint32_t c4 = (lane < kZBlockPacks) ? sh[60 + lane] : 0u;
      const uint32_t my_T = (h0 >> (8 * sub)) & 0xFFu;
      int n_esc = 0;
      if (lane < kZBlockPacks) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (((c4 >> (4 * i)) & 0xFu) == 15u) ++n_esc;
        }
      }
      int esc_off = 0;
      if (__any_sync(0xFFFFFFFFu, n_esc != 0)) {
        int esc_inc = n_esc;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const int a = __shfl_up_sync(0xFFFFFFFFu, esc_inc, off);
          if (lane >= off) esc_inc += a;
        }
        esc_off = esc_inc - n_esc;
      }
      if (lane < kZBlockPacks) {
        const uint8_t* const esc_src = reinterpret_cast<const uint8_t*>(sh + 91);
        int ei = esc_off;
        uint32_t o4[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint32_t sb = (((i < 4) ? sm0 : sm1) >> (8 * (i & 3))) & 0xFFu;
          const uint32_t code = (c4 >> (4 * i)) & 0xFu;
          uint32_t ex;
          if (code == 0u) {
            ex = 0u;
          } else if (code == 15u) {
            ex = static_cast<uint32_t>(esc_src[ei++]);
          } else {
            ex = my_T + 1u - code;
          }
          const uint32_t h = ((sb & 0x80u) << 8) | (ex << 7) | (sb & 0x7Fu);
          o4[i >> 1] |= h << (16 * (i & 1));
        }
        out_v[p] = make_uint4(o4[0], o4[1], o4[2], o4[3]);
      } else {
        out_v[p] = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      // Coalesced 16 x uint4 (256 B) raw exponent reload.
      __syncwarp();
      if (lane < 16) {
        const uint4* const ovf_src =
            reinterpret_cast<const uint4*>(slot_bases[p] + ovf_off + blk * 256);
        reinterpret_cast<uint4*>(sh)[lane] = ld_host_u4(ovf_src + lane);
      }
      __syncwarp();
      if (lane < kZBlockPacks) {
        const uint32_t r0 = sh[lane * 2];
        const uint32_t r1 = sh[lane * 2 + 1];
        uint32_t o4[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint32_t sb = (((i < 4) ? sm0 : sm1) >> (8 * (i & 3))) & 0xFFu;
          const uint32_t ex = (((i < 4) ? r0 : r1) >> (8 * (i & 3))) & 0xFFu;
          const uint32_t h = ((sb & 0x80u) << 8) | (ex << 7) | (sb & 0x7Fu);
          o4[i >> 1] |= h << (16 * (i & 1));
        }
        out_v[p] = make_uint4(o4[0], o4[1], o4[2], o4[3]);
      } else {
        out_v[p] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncwarp();
  }
}

// ---------------------------------------------------------------------------
// Optimized raw all-reduce kernels (oneshot, twoshot, twoshot_dma)
// ---------------------------------------------------------------------------
template <typename T, int N, int NR>
__global__ void __launch_bounds__(1024)
oneshot(const Vec<T, N>* __restrict__ inp,
        Vec<T, N>* __restrict__ out,
        uint8_t* __restrict__ base,
        uint32_t* __restrict__ seq,
        int rank,
        int64_t nunits,
        int64_t slot_bytes,
        unsigned long long spin_cycles) {
  Header* h = reinterpret_cast<Header*>(base);
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq[b] + 1u;
  const int p = static_cast<int>(gen & 1u);

  uint8_t* const slots =
      base + HEADER_BYTES + static_cast<int64_t>(p) * NR * slot_bytes;
  Vec<T, N>* const mine =
      reinterpret_cast<Vec<T, N>*>(slots + static_cast<int64_t>(rank) * slot_bytes);
  const Vec<T, N>* src[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    src[r] = (r == rank)
                 ? inp
                 : reinterpret_cast<const Vec<T, N>*>(
                       slots + static_cast<int64_t>(r) * slot_bytes);
  }

  const int64_t per = (nunits + nb - 1) / nb;
  const int64_t lo = static_cast<int64_t>(b) * per;
  const int64_t hi = (lo + per) < nunits ? (lo + per) : nunits;

  for (int64_t i = lo + tid; i < hi; i += nt) st_vec_host(mine + i, inp[i]);
  __shared__ int aborted;

  if (block_barrier<NR>(h->arrive[0][p][b], gen, rank, spin_cycles, &aborted)) {
    bail(h, seq, b, rank, gen);
    return;
  }

  for (int64_t i = lo + tid; i < hi; i += nt) {
    Vec<T, N> vals[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      vals[r] = (r == rank) ? inp[i] : ld_vec_host(src[r] + i);
    }
    float acc[N];
#pragma unroll
    for (int k = 0; k < N; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
#pragma unroll
      for (int k = 0; k < N; ++k) acc[k] += up(vals[r].d[k]);
    }
    Vec<T, N> o;
#pragma unroll
    for (int k = 0; k < N; ++k) down(acc[k], &o.d[k]);
    out[i] = o;
  }

  if (tid == 0) seq[b] = gen;
}

template <typename T, int N, int NR>
__global__ void __launch_bounds__(1024)
twoshot(const Vec<T, N>* __restrict__ inp,
        Vec<T, N>* __restrict__ out,
        uint8_t* __restrict__ base,
        uint32_t* __restrict__ seq,
        int rank,
        int64_t nunits,
        int64_t slot_bytes,
        unsigned long long spin_cycles) {
  Header* h = reinterpret_cast<Header*>(base);
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq[b] + 1u;
  const int p = static_cast<int>(gen & 1u);

  uint8_t* const slots =
      base + HEADER_BYTES + static_cast<int64_t>(p) * NR * slot_bytes;
  Vec<T, N>* const mine =
      reinterpret_cast<Vec<T, N>*>(slots + static_cast<int64_t>(rank) * slot_bytes);
  Vec<T, N>* const gath = reinterpret_cast<Vec<T, N>*>(
      base + HEADER_BYTES + static_cast<int64_t>(2) * NR * slot_bytes +
      static_cast<int64_t>(p) * slot_bytes);
  const Vec<T, N>* src[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    src[r] = (r == rank)
                 ? inp
                 : reinterpret_cast<const Vec<T, N>*>(
                       slots + static_cast<int64_t>(r) * slot_bytes);
  }

  const int64_t per = (nunits + nb - 1) / nb;
  const int64_t lo = static_cast<int64_t>(b) * per;
  const int64_t hi = (lo + per) < nunits ? (lo + per) : nunits;
  const int64_t len = hi > lo ? hi - lo : 0;
  const int64_t m0 = lo + (len * static_cast<int64_t>(rank)) / NR;
  const int64_t m1 = lo + (len * static_cast<int64_t>(rank + 1)) / NR;

  __shared__ int aborted;

  for (int64_t i = lo + tid; i < m0; i += nt) st_vec_host(mine + i, inp[i]);
  for (int64_t i = m1 + tid; i < hi; i += nt) st_vec_host(mine + i, inp[i]);
  if (block_barrier<NR>(h->arrive[0][p][b], gen, rank, spin_cycles, &aborted)) {
    bail(h, seq, b, rank, gen);
    return;
  }

  for (int64_t i = m0 + tid; i < m1; i += nt) {
    Vec<T, N> vals[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      vals[r] = (r == rank) ? inp[i] : ld_vec_host(src[r] + i);
    }
    float acc[N];
#pragma unroll
    for (int k = 0; k < N; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
#pragma unroll
      for (int k = 0; k < N; ++k) acc[k] += up(vals[r].d[k]);
    }
    Vec<T, N> o;
#pragma unroll
    for (int k = 0; k < N; ++k) down(acc[k], &o.d[k]);
    st_vec_host(gath + i, o);
    out[i] = o;
  }
  if (block_barrier<NR>(h->arrive[1][p][b], gen, rank, spin_cycles, &aborted)) {
    bail(h, seq, b, rank, gen);
    return;
  }

  for (int64_t i = lo + tid; i < m0; i += nt) out[i] = ld_vec_host(gath + i);
  for (int64_t i = m1 + tid; i < hi; i += nt) out[i] = ld_vec_host(gath + i);

  if (tid == 0) seq[b] = gen;
}

template <typename T, int N, int NR>
__global__ void __launch_bounds__(1024, 1)
twoshot_dma(const Vec<T, N>* __restrict__ inp,
            Vec<T, N>* __restrict__ out,
            uint8_t* __restrict__ base,
            uint32_t* __restrict__ seq,
            int rank,
            int64_t nunits,
            int64_t slot_bytes,
            unsigned long long spin_cycles) {
  Header* h = reinterpret_cast<Header*>(base);
  const int tid = threadIdx.x;
  const int nt = blockDim.x;

  const uint32_t gen = seq[0] + 1u;
  const int p = static_cast<int>(gen & 1u);

  uint8_t* const slots = scatter_dma_base(base, NR, slot_bytes);
  Vec<T, N>* const gath =
      reinterpret_cast<Vec<T, N>*>(gather_base(base, p, NR, slot_bytes));
  const Vec<T, N>* src[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    src[r] = (r == rank)
                 ? inp
                 : reinterpret_cast<const Vec<T, N>*>(
                       slots + static_cast<int64_t>(r) * slot_bytes);
  }

  const int64_t m0 = (nunits * static_cast<int64_t>(rank)) / NR;
  const int64_t m1 = (nunits * static_cast<int64_t>(rank + 1)) / NR;

  __shared__ int aborted;

  if (block_barrier<NR>(h->arrive[0][p][0], gen, rank, spin_cycles, &aborted)) {
    bail(h, seq, 0, rank, gen);
    return;
  }

  for (int64_t i = m0 + tid; i < m1; i += nt) {
    Vec<T, N> vals[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      vals[r] = (r == rank) ? inp[i] : ld_vec_host(src[r] + i);
    }
    float acc[N];
#pragma unroll
    for (int k = 0; k < N; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
#pragma unroll
      for (int k = 0; k < N; ++k) acc[k] += up(vals[r].d[k]);
    }
    Vec<T, N> o;
#pragma unroll
    for (int k = 0; k < N; ++k) down(acc[k], &o.d[k]);
    st_vec_host(gath + i, o);
    out[i] = o;
  }
  if (block_barrier<NR>(h->arrive[1][p][0], gen, rank, spin_cycles, &aborted)) {
    bail(h, seq, 0, rank, gen);
    return;
  }

  for (int64_t i = tid; i < m0; i += nt) out[i] = ld_vec_host(gath + i);
  for (int64_t i = m1 + tid; i < nunits; i += nt) out[i] = ld_vec_host(gath + i);

  if (tid == 0) seq[0] = gen;
}

// ---------------------------------------------------------------------------
// 100%-uint4, 128B-aligned compressed BF16 all-reduce (oneshot_z, twoshot_z)
// ---------------------------------------------------------------------------
template <int NR>
__global__ void __launch_bounds__(1024)
oneshot_z(const uint4* __restrict__ inp,
          uint4* __restrict__ out,
          uint8_t* __restrict__ base,
          uint32_t* __restrict__ seq,
          int rank,
          int64_t nunits,
          int64_t slot_bytes,
          unsigned long long spin_cycles) {
  Header* h = reinterpret_cast<Header*>(base);
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warps = blockDim.x >> 5;
  extern __shared__ __align__(16) uint32_t sh_dyn[];
  uint32_t* const sh_w = sh_dyn + warp * 96;
  __shared__ int aborted;

  const uint32_t gen = seq[b] + 1u;
  const int p = static_cast<int>(gen & 1u);

  const int64_t total_blocks = (nunits + kZBlockPacks - 1) / kZBlockPacks;
  const int64_t ovf_off = z12u4_ovf_off(total_blocks);

  const int64_t per_b = (total_blocks + nb - 1) / nb;
  const int64_t blk_lo = static_cast<int64_t>(b) * per_b;
  const int64_t blk_hi = (blk_lo + per_b) < total_blocks ? (blk_lo + per_b) : total_blocks;

  uint8_t* const slots =
      base + HEADER_BYTES + static_cast<int64_t>(p) * NR * slot_bytes;
  uint8_t* const mine = slots + static_cast<int64_t>(rank) * slot_bytes;

  for (int64_t blk = blk_lo + warp; blk < blk_hi; blk += warps) {
    const int64_t idx = blk * kZBlockPacks + lane;
    const uint4 v = (lane < kZBlockPacks && idx < nunits) ? inp[idx] : make_uint4(0u, 0u, 0u, 0u);
    encode_and_store_z12u4(v, mine, blk, ovf_off, lane, sh_w);
  }

  if (block_barrier<NR>(h->arrive[0][p][b], gen, rank, spin_cycles, &aborted)) {
    bail(h, seq, b, rank, gen);
    return;
  }

  const uint8_t* peer_base[NR - 1];
  {
    int pi = 0;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      if (r != rank) {
        peer_base[pi++] = slots + static_cast<int64_t>(r) * slot_bytes;
      }
    }
  }

  for (int64_t blk = blk_lo + warp; blk < blk_hi; blk += warps) {
    const int64_t idx = blk * kZBlockPacks + lane;
    uint4 pvals[NR - 1];
    load_and_decode_z12u4_peers<NR - 1>(peer_base, blk, ovf_off, pvals, lane, sh_w);
    if (lane < kZBlockPacks && idx < nunits) {
      const uint4 own_v = inp[idx];
      float acc[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        PackBF16 pk;
        pk.u = (r == rank) ? own_v : pick_u4<NR - 1>(pvals, (r < rank) ? r : (r - 1));
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] += __bfloat162float(pk.h[e]);
      }
      PackBF16 red;
#pragma unroll
      for (int e = 0; e < 8; ++e) red.h[e] = __float2bfloat16(acc[e]);
      out[idx] = red.u;
    }
  }

  if (tid == 0) seq[b] = gen;
}

template <int NR>
__global__ void __launch_bounds__(1024)
twoshot_z(const uint4* __restrict__ inp,
          uint4* __restrict__ out,
          uint8_t* __restrict__ base,
          uint32_t* __restrict__ seq,
          int rank,
          int64_t nunits,
          int64_t slot_bytes,
          unsigned long long spin_cycles) {
  Header* h = reinterpret_cast<Header*>(base);
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warps = blockDim.x >> 5;
  extern __shared__ __align__(16) uint32_t sh_dyn[];
  uint32_t* const sh_w = sh_dyn + warp * 96;
  __shared__ int aborted;

  const uint32_t gen = seq[b] + 1u;
  const int p = static_cast<int>(gen & 1u);

  const int64_t max_part_len = (nunits + NR - 1) / NR;
  const int64_t max_cnb = (max_part_len + kZBlockPacks - 1) / kZBlockPacks;
  const int64_t total_blocks = static_cast<int64_t>(NR) * max_cnb;
  const int64_t ovf_off = z12u4_ovf_off(total_blocks);

  const int64_t per_b = (max_cnb + nb - 1) / nb;
  const int64_t k_lo = static_cast<int64_t>(b) * per_b;
  const int64_t k_hi = (k_lo + per_b) < max_cnb ? (k_lo + per_b) : max_cnb;
  const int64_t k_span = k_hi > k_lo ? (k_hi - k_lo) : 0;

  uint8_t* const slots =
      base + HEADER_BYTES + static_cast<int64_t>(p) * NR * slot_bytes;
  uint8_t* const mine = slots + static_cast<int64_t>(rank) * slot_bytes;
  uint8_t* const gath =
      base + HEADER_BYTES + static_cast<int64_t>(2) * NR * slot_bytes +
      static_cast<int64_t>(p) * slot_bytes;

  auto c0_of = [&](int c) -> int64_t { return (nunits * static_cast<int64_t>(c)) / NR; };
  auto c1_of = [&](int c) -> int64_t { return (nunits * static_cast<int64_t>(c + 1)) / NR; };

  // Phase 1: publish peers' sub-chunks within [k_lo, k_hi)
  const int64_t total_peer_tasks = static_cast<int64_t>(NR - 1) * k_span;
  for (int64_t t = warp; t < total_peer_tasks; t += warps) {
    const int peer_i = static_cast<int>(t / k_span);
    const int64_t k = k_lo + (t - static_cast<int64_t>(peer_i) * k_span);
    const int c = (rank + 1 + peer_i) & (NR - 1);
    const int64_t c0 = c0_of(c);
    const int64_t clen = c1_of(c) - c0;
    const int64_t cnb = (clen + kZBlockPacks - 1) / kZBlockPacks;
    if (k < cnb) {
      const int64_t local_idx = k * kZBlockPacks + lane;
      const uint4 v = (lane < kZBlockPacks && local_idx < clen)
                          ? inp[c0 + local_idx]
                          : make_uint4(0u, 0u, 0u, 0u);
      const int64_t blk = static_cast<int64_t>(c) * max_cnb + k;
      encode_and_store_z12u4(v, mine, blk, ovf_off, lane, sh_w);
    }
  }

  if (block_barrier<NR>(h->arrive[0][p][b], gen, rank, spin_cycles, &aborted)) {
    bail(h, seq, b, rank, gen);
    return;
  }

  // Phase 2: reduce our owned sub-chunk `rank` within [k_lo, k_hi)
  const uint8_t* peer_base[NR - 1];
  {
    int pi = 0;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      if (r != rank) {
        peer_base[pi++] = slots + static_cast<int64_t>(r) * slot_bytes;
      }
    }
  }
  const int64_t m0 = c0_of(rank);
  const int64_t mlen = c1_of(rank) - m0;
  const int64_t mnb = (mlen + kZBlockPacks - 1) / kZBlockPacks;
  const int64_t m_hi = k_hi < mnb ? k_hi : mnb;
  const int64_t own_blk_base = static_cast<int64_t>(rank) * max_cnb;

  for (int64_t k = k_lo + warp; k < m_hi; k += warps) {
    const int64_t local_idx = k * kZBlockPacks + lane;
    const bool valid = (lane < kZBlockPacks) && (local_idx < mlen);
    const int64_t blk = own_blk_base + k;
    uint4 pvals[NR - 1];
    load_and_decode_z12u4_peers<NR - 1>(peer_base, blk, ovf_off, pvals, lane, sh_w);
    uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
    if (valid) {
      const uint4 own_v = inp[m0 + local_idx];
      float acc[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        PackBF16 pk;
        pk.u = (r == rank) ? own_v : pick_u4<NR - 1>(pvals, (r < rank) ? r : (r - 1));
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] += __bfloat162float(pk.h[e]);
      }
      PackBF16 red;
#pragma unroll
      for (int e = 0; e < 8; ++e) red.h[e] = __float2bfloat16(acc[e]);
      out_v = red.u;
      out[m0 + local_idx] = out_v;
    }
    encode_and_store_z12u4(out_v, gath, blk, ovf_off, lane, sh_w);
  }

  if (block_barrier<NR>(h->arrive[1][p][b], gen, rank, spin_cycles, &aborted)) {
    bail(h, seq, b, rank, gen);
    return;
  }

  // Phase 3: gather peers' reduced sub-chunks within [k_lo, k_hi)
  const uint8_t* gath_arr[1] = {gath};
  for (int64_t t = warp; t < total_peer_tasks; t += warps) {
    const int peer_i = static_cast<int>(t / k_span);
    const int64_t k = k_lo + (t - static_cast<int64_t>(peer_i) * k_span);
    const int c = (rank + 1 + peer_i) & (NR - 1);
    const int64_t c0 = c0_of(c);
    const int64_t clen = c1_of(c) - c0;
    const int64_t cnb = (clen + kZBlockPacks - 1) / kZBlockPacks;
    if (k < cnb) {
      const int64_t local_idx = k * kZBlockPacks + lane;
      const int64_t blk = static_cast<int64_t>(c) * max_cnb + k;
      uint4 gv[1];
      load_and_decode_z12u4_peers<1>(gath_arr, blk, ovf_off, gv, lane, sh_w);
      if (lane < kZBlockPacks && local_idx < clen) out[c0 + local_idx] = gv[0];
    }
  }

  if (tid == 0) seq[b] = gen;
}

// ---------------------------------------------------------------------------
// Isolated host_all_gather kernels (Header::ag_arrive, ag_seq, ag_slots/ag_dma)
// ---------------------------------------------------------------------------
template <int NR>
__global__ void __launch_bounds__(1024)
all_gather_raw(const uint4* __restrict__ inp,
               uint4* __restrict__ out,
               uint8_t* __restrict__ base,
               int64_t ag_base_off,
               uint32_t* __restrict__ ag_seq,
               int rank,
               int64_t nunits,
               int64_t inner_packs,
               int64_t ag_slot_bytes,
               unsigned long long spin_cycles) {
  Header* h = reinterpret_cast<Header*>(base);
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  __shared__ int aborted;

  const uint32_t gen = ag_seq[b] + 1u;
  const int p = static_cast<int>(gen & 1u);

  uint8_t* const slots =
      base + ag_base_off + static_cast<int64_t>(p) * NR * ag_slot_bytes;
  uint4* const mine =
      reinterpret_cast<uint4*>(slots + static_cast<int64_t>(rank) * ag_slot_bytes);

  const int64_t per = (nunits + nb - 1) / nb;
  const int64_t lo = static_cast<int64_t>(b) * per;
  const int64_t hi = (lo + per) < nunits ? (lo + per) : nunits;

  for (int64_t i = lo + tid; i < hi; i += nt) st_host_u4(mine + i, inp[i]);

  if (block_barrier<NR>(h->ag_arrive[0][p][b], gen, rank, spin_cycles, &aborted)) {
    bail(h, ag_seq, b, rank, gen);
    return;
  }

  const uint4* src[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    src[r] = (r == rank)
                 ? inp
                 : reinterpret_cast<const uint4*>(
                       slots + static_cast<int64_t>(r) * ag_slot_bytes);
  }
  for (int64_t i = lo + tid; i < hi; i += nt) {
    const int64_t o = i / inner_packs;
    const int64_t j = i - o * inner_packs;
    uint4 vals[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      vals[r] = (r == rank) ? inp[i] : ld_host_u4(src[r] + i);
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      out[(o * NR + r) * inner_packs + j] = vals[r];
    }
  }

  if (tid == 0) ag_seq[b] = gen;
}

template <int NR>
__global__ void __launch_bounds__(1024, 1)
all_gather_dma(const uint4* __restrict__ inp,
               uint4* __restrict__ out,
               uint8_t* __restrict__ base,
               int64_t ag_base_off,
               uint32_t* __restrict__ ag_seq,
               int rank,
               int64_t nunits,
               int64_t inner_packs,
               int64_t ag_slot_bytes,
               unsigned long long spin_cycles) {
  Header* h = reinterpret_cast<Header*>(base);
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  __shared__ int aborted;

  const uint32_t gen = ag_seq[0] + 1u;
  const int p = static_cast<int>(gen & 1u);

  uint8_t* const dma_slots =
      base + ag_base_off + static_cast<int64_t>(2) * NR * ag_slot_bytes;

  if (block_barrier<NR>(h->ag_arrive[0][p][0], gen, rank, spin_cycles, &aborted)) {
    bail(h, ag_seq, 0, rank, gen);
    return;
  }

  const uint4* src[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    src[r] = (r == rank)
                 ? inp
                 : reinterpret_cast<const uint4*>(
                       dma_slots + static_cast<int64_t>(r) * ag_slot_bytes);
  }
  for (int64_t i = tid; i < nunits; i += nt) {
    const int64_t o = i / inner_packs;
    const int64_t j = i - o * inner_packs;
    uint4 vals[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      vals[r] = (r == rank) ? inp[i] : ld_host_u4(src[r] + i);
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      out[(o * NR + r) * inner_packs + j] = vals[r];
    }
  }

  if (block_barrier<NR>(h->ag_arrive[1][p][0], gen, rank, spin_cycles, &aborted)) {
    bail(h, ag_seq, 0, rank, gen);
    return;
  }

  if (tid == 0) ag_seq[0] = gen;
}

template <int NR>
__global__ void __launch_bounds__(1024)
all_gather_z(const uint4* __restrict__ inp,
             uint4* __restrict__ out,
             uint8_t* __restrict__ base,
             int64_t ag_base_off,
             uint32_t* __restrict__ ag_seq,
             int rank,
             int64_t nunits,
             int64_t inner_packs,
             int64_t ag_slot_bytes,
             unsigned long long spin_cycles) {
  Header* h = reinterpret_cast<Header*>(base);
  const int b = blockIdx.x;
  const int nb = gridDim.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warps = blockDim.x >> 5;
  extern __shared__ __align__(16) uint32_t sh_dyn[];
  uint32_t* const sh_w = sh_dyn + warp * 96;
  __shared__ int aborted;

  const uint32_t gen = ag_seq[b] + 1u;
  const int p = static_cast<int>(gen & 1u);

  const int64_t total_blocks = (nunits + kZBlockPacks - 1) / kZBlockPacks;
  const int64_t ovf_off = z12u4_ovf_off(total_blocks);

  const int64_t per_b = (total_blocks + nb - 1) / nb;
  const int64_t blk_lo = static_cast<int64_t>(b) * per_b;
  const int64_t blk_hi = (blk_lo + per_b) < total_blocks ? (blk_lo + per_b) : total_blocks;

  uint8_t* const slots =
      base + ag_base_off + static_cast<int64_t>(p) * NR * ag_slot_bytes;
  uint8_t* const mine = slots + static_cast<int64_t>(rank) * ag_slot_bytes;

  for (int64_t blk = blk_lo + warp; blk < blk_hi; blk += warps) {
    const int64_t idx = blk * kZBlockPacks + lane;
    const uint4 v = (lane < kZBlockPacks && idx < nunits) ? inp[idx] : make_uint4(0u, 0u, 0u, 0u);
    encode_and_store_z12u4(v, mine, blk, ovf_off, lane, sh_w);
  }

  if (block_barrier<NR>(h->ag_arrive[0][p][b], gen, rank, spin_cycles, &aborted)) {
    bail(h, ag_seq, b, rank, gen);
    return;
  }

  const uint8_t* peer_base[NR - 1];
  {
    int pi = 0;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      if (r != rank) {
        peer_base[pi++] = slots + static_cast<int64_t>(r) * ag_slot_bytes;
      }
    }
  }

  for (int64_t blk = blk_lo + warp; blk < blk_hi; blk += warps) {
    const int64_t idx = blk * kZBlockPacks + lane;
    uint4 pvals[NR - 1];
    load_and_decode_z12u4_peers<NR - 1>(peer_base, blk, ovf_off, pvals, lane, sh_w);
    if (lane < kZBlockPacks && idx < nunits) {
      const int64_t o = idx / inner_packs;
      const int64_t j = idx - o * inner_packs;
      const uint4 own_v = inp[idx];
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        const uint4 v = (r == rank) ? own_v : pick_u4<NR - 1>(pvals, (r < rank) ? r : (r - 1));
        out[(o * NR + r) * inner_packs + j] = v;
      }
    }
  }

  if (tid == 0) ag_seq[b] = gen;
}

// ---------------------------------------------------------------------------
// Pipelined multi-strip AVX2 CPU-reduce kernels (zero extra host calls on
// CUDA graph replay; isolated cpu_seq, cpu_gpu_ready, cpu_done, and buffers).
// ---------------------------------------------------------------------------
template <int NR>
__global__ void __launch_bounds__(1024)
cpu_reduce_direct(const uint4* __restrict__ inp,
                  uint4* __restrict__ out,
                  uint8_t* __restrict__ base,
                  int64_t cpu_base_off,
                  uint32_t* __restrict__ cpu_seq,
                  int rank,
                  int64_t nunits,
                  int64_t cpu_slot_bytes,
                  int n_strips,
                  uint32_t dtype_code,
                  unsigned long long spin_cycles) {
  Header* h = reinterpret_cast<Header*>(base);
  const int s = blockIdx.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  __shared__ int aborted;

  const uint32_t gen = cpu_seq[s] + 1u;
  const int p = static_cast<int>(gen & 1u);

  // Align per-strip stride to 8 uint4 units = 128 B (1 GPU / 2 CPU cache lines)
  // so adjacent strips never false-share in host memory.
  const int64_t raw_per = (nunits + n_strips - 1) / n_strips;
  const int64_t per = (raw_per + 7) & ~int64_t(7);
  const int64_t lo_raw = static_cast<int64_t>(s) * per;
  const int64_t lo = lo_raw < nunits ? lo_raw : nunits;
  const int64_t hi = (lo + per) < nunits ? (lo + per) : nunits;

  uint4* const in_mine = reinterpret_cast<uint4*>(
      base + cpu_base_off +
      (static_cast<int64_t>(p) * (NR + 1) + rank) * cpu_slot_bytes);
  const uint4* const out_cpu = reinterpret_cast<const uint4*>(
      base + cpu_base_off +
      (static_cast<int64_t>(p) * (NR + 1) + NR) * cpu_slot_bytes);

  // Phase 1 (TX): stream this strip's contribution to host pinned memory.
  for (int64_t i = lo + tid; i < hi; i += nt) {
    st_host_u4(in_mine + i, inp[i]);
  }
  if (tid == 0) aborted = 0;
  __syncthreads();

  if (tid == 0) {
    if (rank == 0) {
      st_host_u64(&h->cpu_gpu_ready[p][s][0].lo_units, static_cast<uint64_t>(lo));
      st_host_u64(&h->cpu_gpu_ready[p][s][0].hi_units, static_cast<uint64_t>(hi));
      st_host_u32(&h->cpu_gpu_ready[p][s][0].dtype_code, dtype_code);
    }
    st_flag_release(&h->cpu_gpu_ready[p][s][rank].v, gen);

    uint32_t* f = &h->cpu_done[p][s].v;
    const long long t0 = clock64();
    int polls = 0;
    while (ld_flag_acquire(f) != gen) {
      if ((unsigned long long)(clock64() - t0) > spin_cycles) {
        aborted = 1;
        break;
      }
      if (polls < kTightSpinPolls) {
        ++polls;
      } else {
#if __CUDA_ARCH__ >= 700
        __nanosleep(64u);
#endif
      }
    }
  }
  __syncthreads();

  if (aborted) {
    bail(h, cpu_seq, s, rank, gen);
    return;
  }

  // Phase 2 (RX): read CPU-reduced strip back to GPU HBM.
  for (int64_t i = lo + tid; i < hi; i += nt) {
    out[i] = ld_host_u4(out_cpu + i);
  }
  if (tid == 0) cpu_seq[s] = gen;
}

// Warp-specialized full-duplex pipelined CPU-reduce kernel:
// First half of CTA warps stream TX strip-by-strip (sync via bar.sync 1),
// second half of CTA warps pull RX strip-by-strip as soon as CPU finishes
// each strip (sync via bar.sync 2), overlapping PCIe TX & RX simultaneously!
template <int NR>
__global__ void __launch_bounds__(1024)
cpu_reduce_pipelined(const uint4* __restrict__ inp,
                     uint4* __restrict__ out,
                     uint8_t* __restrict__ base,
                     int64_t cpu_base_off,
                     uint32_t* __restrict__ cpu_seq,
                     int rank,
                     int64_t nunits,
                     int64_t cpu_slot_bytes,
                     int n_strips,
                     uint32_t dtype_code,
                     unsigned long long spin_cycles) {
  Header* h = reinterpret_cast<Header*>(base);
  const int b = blockIdx.x;
  const int B = gridDim.x;
  const int tid = threadIdx.x;
  const int half = blockDim.x >> 1;
  const bool is_tx = (tid < half);
  const int role_tid = is_tx ? tid : (tid - half);

  __shared__ uint32_t s_gen;
  __shared__ int s_aborted;
  if (tid == 0) {
    s_gen = cpu_seq[b] + 1u;
    s_aborted = 0;
  }
  __syncthreads();

  const uint32_t gen = s_gen;
  const int p = static_cast<int>(gen & 1u);

  const int64_t raw_per = (nunits + n_strips - 1) / n_strips;
  const int64_t per = (raw_per + 7) & ~int64_t(7);

  uint4* const in_mine = reinterpret_cast<uint4*>(
      base + cpu_base_off +
      (static_cast<int64_t>(p) * (NR + 1) + rank) * cpu_slot_bytes);
  const uint4* const out_cpu = reinterpret_cast<const uint4*>(
      base + cpu_base_off +
      (static_cast<int64_t>(p) * (NR + 1) + NR) * cpu_slot_bytes);

  if (is_tx) {
    for (int s = b; s < n_strips; s += B) {
      const int64_t lo_raw = static_cast<int64_t>(s) * per;
      const int64_t lo = lo_raw < nunits ? lo_raw : nunits;
      const int64_t hi = (lo + per) < nunits ? (lo + per) : nunits;
      for (int64_t i = lo + role_tid; i < hi; i += half) {
        st_host_u4(in_mine + i, inp[i]);
      }
      asm volatile("bar.sync 1, %0;" :: "r"(half) : "memory");
      if (role_tid == 0) {
        if (rank == 0) {
          st_host_u64(&h->cpu_gpu_ready[p][s][0].lo_units, static_cast<uint64_t>(lo));
          st_host_u64(&h->cpu_gpu_ready[p][s][0].hi_units, static_cast<uint64_t>(hi));
          st_host_u32(&h->cpu_gpu_ready[p][s][0].dtype_code, dtype_code);
        }
        st_flag_release(&h->cpu_gpu_ready[p][s][rank].v, gen);
      }
    }
  } else {
    for (int s = b; s < n_strips; s += B) {
      if (role_tid == 0) {
        uint32_t* f = &h->cpu_done[p][s].v;
        const long long t0 = clock64();
        int polls = 0;
        while (ld_flag_acquire(f) != gen) {
          if ((unsigned long long)(clock64() - t0) > spin_cycles) {
            s_aborted = 1;
            break;
          }
          if (polls < kTightSpinPolls) {
            ++polls;
          } else {
#if __CUDA_ARCH__ >= 700
            __nanosleep(64u);
#endif
          }
        }
      }
      asm volatile("bar.sync 2, %0;" :: "r"(half) : "memory");
      if (s_aborted) {
        break;
      }
      const int64_t lo_raw = static_cast<int64_t>(s) * per;
      const int64_t lo = lo_raw < nunits ? lo_raw : nunits;
      const int64_t hi = (lo + per) < nunits ? (lo + per) : nunits;
      for (int64_t i = lo + role_tid; i < hi; i += half) {
        out[i] = ld_host_u4(out_cpu + i);
      }
    }
  }

  __syncthreads();
  if (tid == 0) {
    if (s_aborted) {
      h->err[rank].v = gen | 0x80000000u;
    }
    for (int s = b; s < n_strips; s += B) {
      cpu_seq[s] = gen;
    }
  }
}

}  // namespace hostshm

// ---------------------------------------------------------------------------
int64_t host_register(int64_t ptr, int64_t nbytes) {
  void* p = reinterpret_cast<void*>(ptr);
  cudaError_t e = cudaHostRegister(p, static_cast<size_t>(nbytes),
                                   cudaHostRegisterMapped | cudaHostRegisterPortable);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    TORCH_CHECK(false, "cudaHostRegister: ", cudaGetErrorString(e),
                " (", static_cast<int>(e), ")");
  }
  void* dev = nullptr;
  e = cudaHostGetDevicePointer(&dev, p, 0);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    cudaHostUnregister(p);
    (void)cudaGetLastError();
    TORCH_CHECK(false, "cudaHostGetDevicePointer: ", cudaGetErrorString(e),
                " (", static_cast<int>(e), ")");
  }
  return reinterpret_cast<int64_t>(dev);
}

void host_unregister(int64_t ptr) {
  cudaHostUnregister(reinterpret_cast<void*>(ptr));
}

#define LAUNCH(KERNEL, T, N, NR)                                               \
  hostshm::KERNEL<T, N, NR><<<blocks, threads, 0, stream>>>(                   \
      reinterpret_cast<const hostshm::Vec<T, N>*>(inp.data_ptr()),             \
      reinterpret_cast<hostshm::Vec<T, N>*>(out.data_ptr()),                   \
      reinterpret_cast<uint8_t*>(dev_base),                                    \
      reinterpret_cast<uint32_t*>(seq.data_ptr()), static_cast<int>(rank),     \
      nunits, slot_bytes, static_cast<unsigned long long>(spin_cycles))

#define DISPATCH_NR(KERNEL, T, N)                                              \
  switch (world) {                                                             \
    case 2: LAUNCH(KERNEL, T, N, 2); break;                                    \
    case 4: LAUNCH(KERNEL, T, N, 4); break;                                    \
    case 8: LAUNCH(KERNEL, T, N, 8); break;                                    \
    default: TORCH_CHECK(false, "unsupported world size ", world);             \
  }

#define DISPATCH_T(KERNEL)                                                     \
  if (inp.scalar_type() == at::kBFloat16) {                                    \
    DISPATCH_NR(KERNEL, __nv_bfloat16, 8);                                     \
  } else if (inp.scalar_type() == at::kFloat) {                                \
    DISPATCH_NR(KERNEL, float, 4);                                             \
  } else {                                                                     \
    TORCH_CHECK(false, "unsupported dtype ", inp.dtype());                     \
  }

#define LAUNCH_Z(KERNEL, NR)                                                   \
  hostshm::KERNEL<NR><<<blocks, threads, z_smem, stream>>>(                    \
      reinterpret_cast<const uint4*>(inp.data_ptr()),                          \
      reinterpret_cast<uint4*>(out.data_ptr()),                                \
      reinterpret_cast<uint8_t*>(dev_base),                                    \
      reinterpret_cast<uint32_t*>(seq.data_ptr()), static_cast<int>(rank),     \
      nunits, slot_bytes, static_cast<unsigned long long>(spin_cycles))

#define DISPATCH_Z(KERNEL)                                                     \
  switch (world) {                                                             \
    case 2: LAUNCH_Z(KERNEL, 2); break;                                        \
    case 4: LAUNCH_Z(KERNEL, 4); break;                                        \
    case 8: LAUNCH_Z(KERNEL, 8); break;                                        \
    default: TORCH_CHECK(false, "unsupported world size ", world);             \
  }

#define LAUNCH_AG(KERNEL, NR, SMEM)                                            \
  hostshm::KERNEL<NR><<<ag_blocks, threads, SMEM, stream>>>(                   \
      reinterpret_cast<const uint4*>(inp.data_ptr()),                          \
      reinterpret_cast<uint4*>(out.data_ptr()),                                \
      reinterpret_cast<uint8_t*>(dev_base), ag_base_off,                       \
      reinterpret_cast<uint32_t*>(ag_seq.data_ptr()), static_cast<int>(rank),  \
      nunits, inner_packs, ag_slot_bytes,                                      \
      static_cast<unsigned long long>(spin_cycles))

#define DISPATCH_AG(KERNEL, SMEM)                                              \
  switch (world) {                                                             \
    case 2: LAUNCH_AG(KERNEL, 2, SMEM); break;                                 \
    case 4: LAUNCH_AG(KERNEL, 4, SMEM); break;                                 \
    case 8: LAUNCH_AG(KERNEL, 8, SMEM); break;                                 \
    default: TORCH_CHECK(false, "unsupported world size ", world);             \
  }

void all_reduce(at::Tensor inp, at::Tensor out, int64_t dev_base, int64_t host_base,
                at::Tensor seq,
                int64_t rank, int64_t world, int64_t slot_bytes, int64_t blocks,
                int64_t threads, int64_t spin_cycles, int64_t algo) {
  TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(inp.dtype() == out.dtype() && inp.numel() == out.numel(), "shape/dtype mismatch");
  TORCH_CHECK(seq.is_cuda() && seq.scalar_type() == at::kInt, "seq must be an int32 CUDA tensor");
  TORCH_CHECK(blocks >= 1 && blocks <= hostshm::MAX_BLOCKS, "bad block count ", blocks);
  TORCH_CHECK(threads >= 32 && threads <= 1024 && (threads % 32) == 0, "bad thread count");
  TORCH_CHECK(seq.numel() >= hostshm::MAX_BLOCKS, "seq too small");

  const int64_t nbytes = inp.numel() * inp.element_size();
  TORCH_CHECK(nbytes % 16 == 0, "host path needs a 16-byte multiple, got ", nbytes);
  TORCH_CHECK(nbytes <= slot_bytes, "message ", nbytes, " exceeds slot ", slot_bytes);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(inp.data_ptr()) % 16 == 0, "inp not 16B aligned");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "out not 16B aligned");

  const int64_t nunits = nbytes / 16;
  const size_t z_smem = static_cast<size_t>((threads / 32) * 96) * sizeof(uint32_t);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (algo == 4) {
    TORCH_CHECK(inp.scalar_type() == at::kBFloat16, "twoshot_z requires bfloat16");
    const int64_t max_part_len = (nunits + world - 1) / world;
    const int64_t max_cnb = (max_part_len + hostshm::kZBlockPacks - 1) / hostshm::kZBlockPacks;
    const int64_t tot_blk = world * max_cnb;
    TORCH_CHECK(hostshm::z12u4_ovf_off(tot_blk) + tot_blk * 256 <= slot_bytes,
                "twoshot_z slot too small");
    DISPATCH_Z(twoshot_z);
  } else if (algo == 3) {
    TORCH_CHECK(inp.scalar_type() == at::kBFloat16, "oneshot_z requires bfloat16");
    const int64_t tot_blk = (nunits + hostshm::kZBlockPacks - 1) / hostshm::kZBlockPacks;
    TORCH_CHECK(hostshm::z12u4_ovf_off(tot_blk) + tot_blk * 256 <= slot_bytes,
                "oneshot_z slot too small");
    DISPATCH_Z(oneshot_z);
  } else if (algo == 2) {
    TORCH_CHECK(blocks == 1, "dma publish needs a single block, got ", blocks);
    TORCH_CHECK(host_base != 0, "dma publish needs the host base pointer");
    const int64_t m0 = (nunits * rank) / world;
    const int64_t m1 = (nunits * (rank + 1)) / world;
    uint8_t* const dst = reinterpret_cast<uint8_t*>(host_base) +
                         hostshm::HEADER_BYTES +
                         (2 * world + 2 + rank) * slot_bytes;
    const uint8_t* const srcb = reinterpret_cast<const uint8_t*>(inp.data_ptr());
    if (m0 > 0)
      CUDA_CHECK(cudaMemcpyAsync(dst, srcb, static_cast<size_t>(m0 * 16),
                                 cudaMemcpyDeviceToHost, stream));
    if (m1 < nunits)
      CUDA_CHECK(cudaMemcpyAsync(dst + m1 * 16, srcb + m1 * 16,
                                 static_cast<size_t>((nunits - m1) * 16),
                                 cudaMemcpyDeviceToHost, stream));
    DISPATCH_T(twoshot_dma);
  } else if (algo == 1) {
    DISPATCH_T(twoshot);
  } else {
    DISPATCH_T(oneshot);
  }
  CUDA_CHECK(cudaGetLastError());
}

void all_gather(at::Tensor inp, at::Tensor out, int64_t dev_base, int64_t host_base,
                int64_t ag_base_off, at::Tensor ag_seq,
                int64_t rank, int64_t world, int64_t inner_bytes,
                int64_t ag_slot_bytes, int64_t ag_blocks, int64_t threads,
                int64_t spin_cycles, int64_t algo) {
  TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(ag_seq.is_cuda() && ag_seq.scalar_type() == at::kInt, "ag_seq must be int32 CUDA");
  TORCH_CHECK(ag_blocks >= 1 && ag_blocks <= hostshm::MAX_AG_BLOCKS, "bad ag_blocks");
  TORCH_CHECK(threads >= 32 && threads <= 1024 && (threads % 32) == 0, "bad thread count");

  const int64_t nbytes = inp.numel() * inp.element_size();
  const int64_t out_bytes = out.numel() * out.element_size();
  TORCH_CHECK(out_bytes == nbytes * world, "all_gather output byte size mismatch");
  TORCH_CHECK(nbytes > 0 && (nbytes % 16) == 0, "all_gather needs 16B multiple, got ", nbytes);
  TORCH_CHECK(inner_bytes > 0 && (inner_bytes % 16) == 0 && (nbytes % inner_bytes) == 0,
              "bad inner_bytes ", inner_bytes);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(inp.data_ptr()) % 16 == 0, "inp not 16B aligned");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "out not 16B aligned");

  const int64_t nunits = nbytes / 16;
  const int64_t inner_packs = inner_bytes / 16;
  const size_t z_smem = static_cast<size_t>((threads / 32) * 96) * sizeof(uint32_t);
  auto stream = at::cuda::getCurrentCUDAStream();

  if (algo == 2) {
    TORCH_CHECK(inp.scalar_type() == at::kBFloat16, "all_gather_z requires bfloat16");
    const int64_t tot_blk = (nunits + hostshm::kZBlockPacks - 1) / hostshm::kZBlockPacks;
    TORCH_CHECK(hostshm::z12u4_ovf_off(tot_blk) + tot_blk * 256 <= ag_slot_bytes,
                "all_gather_z chunk exceeds ag_slot_bytes");
    DISPATCH_AG(all_gather_z, z_smem);
  } else if (algo == 1) {
    TORCH_CHECK(ag_blocks == 1, "all_gather_dma requires ag_blocks == 1");
    TORCH_CHECK(nbytes <= ag_slot_bytes, "all_gather_dma chunk exceeds ag_slot_bytes");
    TORCH_CHECK(host_base != 0, "all_gather_dma needs host_base");
    uint8_t* const dst = reinterpret_cast<uint8_t*>(host_base) +
                         ag_base_off + (2 * world + rank) * ag_slot_bytes;
    CUDA_CHECK(cudaMemcpyAsync(dst, inp.data_ptr(), static_cast<size_t>(nbytes),
                               cudaMemcpyDeviceToHost, stream));
    DISPATCH_AG(all_gather_dma, 0);
  } else {
    TORCH_CHECK(nbytes <= ag_slot_bytes, "all_gather_raw chunk exceeds ag_slot_bytes");
    DISPATCH_AG(all_gather_raw, 0);
  }
  CUDA_CHECK(cudaGetLastError());
}

#define LAUNCH_CPU_RED(KERNEL, NR)                                             \
  hostshm::KERNEL<NR><<<pipe_blocks, threads, 0, stream>>>(                    \
      reinterpret_cast<const uint4*>(inp.data_ptr()),                          \
      reinterpret_cast<uint4*>(out.data_ptr()),                                \
      reinterpret_cast<uint8_t*>(dev_base), cpu_base_off,                      \
      reinterpret_cast<uint32_t*>(cpu_seq.data_ptr()), static_cast<int>(rank), \
      nunits, cpu_slot_bytes, static_cast<int>(n_strips), dtype_code,          \
      static_cast<unsigned long long>(spin_cycles))

#define DISPATCH_CPU_RED(KERNEL)                                               \
  switch (world) {                                                             \
    case 2: LAUNCH_CPU_RED(KERNEL, 2); break;                                  \
    case 4: LAUNCH_CPU_RED(KERNEL, 4); break;                                  \
    case 8: LAUNCH_CPU_RED(KERNEL, 8); break;                                  \
    default: TORCH_CHECK(false, "unsupported world size ", world);             \
  }

void cpu_reduce(at::Tensor inp, at::Tensor out, int64_t dev_base,
                int64_t cpu_base_off, at::Tensor cpu_seq,
                int64_t rank, int64_t world, int64_t cpu_slot_bytes,
                int64_t n_strips, int64_t pipe_blocks, int64_t threads,
                int64_t spin_cycles) {
  TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(inp.dtype() == out.dtype() && inp.numel() == out.numel(), "shape/dtype mismatch");
  TORCH_CHECK(cpu_seq.is_cuda() && cpu_seq.scalar_type() == at::kInt, "cpu_seq must be int32 CUDA");
  TORCH_CHECK(n_strips >= 1 && n_strips <= hostshm::MAX_CPU_STRIPS, "bad n_strips ", n_strips);
  TORCH_CHECK(pipe_blocks >= 1 && pipe_blocks <= n_strips, "bad pipe_blocks ", pipe_blocks);
  TORCH_CHECK(cpu_seq.numel() >= n_strips, "cpu_seq too small");

  uint32_t dtype_code = 0u;
  if (inp.scalar_type() == at::kBFloat16) {
    dtype_code = 0u;
  } else if (inp.scalar_type() == at::kFloat) {
    dtype_code = 1u;
  } else {
    TORCH_CHECK(false, "unsupported dtype ", inp.dtype());
  }

  const int64_t nbytes = inp.numel() * inp.element_size();
  TORCH_CHECK(nbytes > 0 && (nbytes % 16) == 0, "cpu_reduce needs 16B multiple, got ", nbytes);
  TORCH_CHECK(nbytes <= cpu_slot_bytes, "message ", nbytes, " exceeds cpu_slot ", cpu_slot_bytes);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(inp.data_ptr()) % 16 == 0, "inp not 16B aligned");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "out not 16B aligned");

  const int64_t nunits = nbytes / 16;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (pipe_blocks == n_strips) {
    TORCH_CHECK(threads >= 32 && threads <= 1024 && (threads % 32) == 0, "bad thread count");
    DISPATCH_CPU_RED(cpu_reduce_direct);
  } else {
    TORCH_CHECK(threads >= 64 && threads <= 1024 && (threads % 64) == 0,
                "pipelined cpu_reduce needs threads multiple of 64");
    DISPATCH_CPU_RED(cpu_reduce_pipelined);
  }
  CUDA_CHECK(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("host_register", &host_register, "cudaHostRegister + GetDevicePointer");
  m.def("host_unregister", &host_unregister, "cudaHostUnregister");
  m.def("all_reduce", &all_reduce,
        "host-staged one-shot / two-shot / dma / z12_u4 compressed BF16 all-reduce");
  m.def("all_gather", &all_gather,
        "host-staged isolated all-gather (raw / dma / z12_u4 compressed BF16)");
  m.def("cpu_reduce", &cpu_reduce,
        "host-staged pipelined multi-strip AVX2 CPU-reduce all-reduce");
}
"""

# --------------------------------------------------------------------------
_MODULE = None
_CPU_LIB = None
_CPU_LIB_LOCK = threading.Lock()
_ACTIVE_CPU_HANDLES: dict[int, ctypes.CDLL] = {}
_ACTIVE_CPU_LOCK = threading.Lock()
_ATEXIT_REGISTERED = False


def _shutdown_all_cpu_workers() -> None:
    with _ACTIVE_CPU_LOCK:
        items = list(_ACTIVE_CPU_HANDLES.items())
        _ACTIVE_CPU_HANDLES.clear()
    for handle, lib in items:
        try:
            lib.hostshm_cpu_worker_stop(ctypes.c_void_p(handle))
        except Exception:
            pass


def _configure_cpu_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.hostshm_cpu_worker_start.argtypes = [
        ctypes.c_void_p,   # shm_base
        ctypes.c_int64,    # cpu_base_off
        ctypes.c_int64,    # cpu_slot_bytes
        ctypes.c_int,      # world_size
        ctypes.c_int,      # n_strips
        ctypes.c_int,      # n_threads
        ctypes.c_int,      # core_base
        ctypes.c_int,      # hot_spin_us
        ctypes.c_int,      # light_sleep_us
        ctypes.c_int,      # deep_idle_us
        ctypes.c_int,      # deep_sleep_us
    ]
    lib.hostshm_cpu_worker_start.restype = ctypes.c_void_p
    lib.hostshm_cpu_worker_stop.argtypes = [ctypes.c_void_p]
    lib.hostshm_cpu_worker_stop.restype = None
    lib.hostshm_cpu_worker_completed_strips.argtypes = [ctypes.c_void_p]
    lib.hostshm_cpu_worker_completed_strips.restype = ctypes.c_uint64
    lib.hostshm_cpu_worker_pinned_core.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.hostshm_cpu_worker_pinned_core.restype = ctypes.c_int
    return lib


def _load_cpu_reduce_lib() -> ctypes.CDLL:
    global _CPU_LIB
    if _CPU_LIB is not None:
        return _CPU_LIB
    with _CPU_LIB_LOCK:
        if _CPU_LIB is not None:
            return _CPU_LIB
        here = os.path.dirname(os.path.abspath(__file__))
        cpp_path = os.path.join(here, "host_shm_cpu_reduce.cpp")
        prebuilt_so = os.path.join(here, "_host_shm_cpu_reduce.so")
        so_path: str | None = None
        if os.path.exists(prebuilt_so):
            if not os.path.exists(cpp_path) or (
                os.path.getmtime(prebuilt_so) >= os.path.getmtime(cpp_path)
            ):
                try:
                    _CPU_LIB = _configure_cpu_lib(ctypes.CDLL(prebuilt_so))
                    return _CPU_LIB
                except OSError as exc:
                    logger.warning(
                        "host-shm cpu_reduce: prebuilt %s failed to load (%s); "
                        "rebuilding in build dir.",
                        prebuilt_so,
                        exc,
                    )
        if not os.path.exists(cpp_path):
            raise FileNotFoundError(
                f"host-shm cpu_reduce C++ source missing: {cpp_path}"
            )
        with open(cpp_path, "rb") as f:
            digest = hashlib.sha1(f.read()).hexdigest()[:12]
        out_dir = _build_dir()
        so_path = os.path.join(out_dir, f"libhostshm_cpu_reduce_{digest}.so")
        lock_path = so_path + ".lock"
        with open(lock_path, "a+") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            if not os.path.exists(so_path):
                tmp_so = f"{so_path}.{os.getpid()}.tmp"
                cmd = [
                    "g++",
                    "-std=c++17",
                    "-O3",
                    "-mavx2",
                    "-mfma",
                    "-mbmi2",
                    "-fno-fast-math",
                    "-shared",
                    "-fPIC",
                    "-pthread",
                    cpp_path,
                    "-o",
                    tmp_so,
                ]
                subprocess.run(cmd, check=True)
                os.replace(tmp_so, so_path)
        _CPU_LIB = _configure_cpu_lib(ctypes.CDLL(so_path))
        return _CPU_LIB


def _build_dir() -> str:
    d = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "vllm", "host_shm_all_reduce"
    )
    d = os.path.abspath(d)
    os.makedirs(d, exist_ok=True)
    return d


def _load_module():
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    from vllm_sm80.jit_extension import load_cuda_extension

    _MODULE = load_cuda_extension(
        "hostshm_allreduce",
        CUDA_SRC,
        _build_dir(),
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr",
                           "-gencode", "arch=compute_80,code=sm_80"],
    )
    return _MODULE


def _round_up(x: int, m: int) -> int:
    return ((x + m - 1) // m) * m


def _z12u4_slot_bytes(raw_cap: int, max_ranks: int = MAX_RANKS) -> int:
    """Page-aligned slot size for z12_esc (384 B payload + 256 B coalesced
    overflow worst case per 480 B block) for any 16B-multiple message up to
    ``raw_cap``."""
    max_packs = (raw_cap + 15) // 16
    max_blocks = (max_packs + 29) // 30 + max_ranks + 1
    need = max_blocks * (384 + 256)
    return _round_up(max(raw_cap, need, PAGE), PAGE)


def _p2p_unavailable(world_size: int) -> bool:
    try:
        for i in range(world_size):
            for j in range(world_size):
                if i == j:
                    continue
                vi = current_platform.logical_device_id_to_visible_device_id(i)
                vj = current_platform.logical_device_id_to_visible_device_id(j)
                if torch.cuda.can_device_access_peer(vi, vj):
                    return False
        return True
    except Exception as exc:
        logger.debug("host-shm all-reduce: P2P probe failed (%s)", exc)
        return False


def _p2p_handover_requested() -> bool:
    from vllm_sm80.distributed.pcie_p2p import pcie_p2p_custom_allreduce_allowed

    return pcie_p2p_custom_allreduce_allowed()


def _stand_aside_for_custom_allreduce(world_size: int) -> bool:
    from vllm_sm80.distributed.pcie_p2p import pcie_p2p_custom_allreduce_allowed

    if not pcie_p2p_custom_allreduce_allowed():
        return False
    return not _p2p_unavailable(world_size)


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    if v is None:
        return default
    try:
        return int(v)
    except ValueError:
        return default


class HostShmAllreduce:
    """Host-staged all-reduce and all-gather over shared host memory."""

    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        max_size: int = DEFAULT_HOST_CAP,
        spin_timeout_s: float = DEFAULT_SPIN_TIMEOUT_S,
        check_every: int = 512,
        ag_chunk_cap: int = AG_CHUNK_CAP,
        ag_max_bytes: int = AG_MAX_BYTES,
    ) -> None:
        self.disabled = True
        self._registered = False
        self._mm = None
        self._cbuf = None
        self.mod = None
        self._cpu_lib: ctypes.CDLL | None = None
        self._cpu_handle: int | None = None
        self.cpu_reduce_enabled = False
        self.cpu_reduce_fp32 = False
        self.cpu_reduce_min_bytes = DEFAULT_CPU_REDUCE_MIN_BYTES
        self.cpu_reduce_max_bytes = DEFAULT_CPU_REDUCE_MAX_BYTES
        self.cpu_strips = DEFAULT_CPU_STRIPS
        self.cpu_pipe_blocks = 0
        self.cpu_core_base = DEFAULT_CPU_CORE_BASE
        self.cpu_slot_bytes = 0
        self.cpu_base_off = 0
        self.name: str | None = None
        self._created = False
        self._failed_ranks: list[int] = []
        self._local_error: str | None = None
        self._register_attempts = 0
        self.calls = 0
        self.check_every = max(1, int(check_every))

        if not current_platform.is_cuda():
            return

        self.group = group
        assert dist.get_backend(group) != dist.Backend.NCCL, (
            "HostShmAllreduce should be attached to a non-NCCL (CPU) group"
        )
        self.rank = dist.get_rank(group=group)
        self.world_size = dist.get_world_size(group=group)
        if self.world_size == 1:
            return
        if self.world_size not in SUPPORTED_WORLD_SIZES:
            logger.warning_once(
                "Host-shm all-reduce is disabled: unsupported world size %d "
                "(supported: %s).",
                self.world_size,
                str(SUPPORTED_WORLD_SIZES),
            )
            return

        from vllm.distributed.parallel_state import in_the_same_node_as

        if not all(in_the_same_node_as(group, source_rank=0)):
            logger.warning_once(
                "Host-shm all-reduce is disabled: the group spans more than one "
                "node, and a /dev/shm segment cannot."
            )
            return

        if _p2p_handover_requested():
            stand_aside = (
                _stand_aside_for_custom_allreduce(self.world_size)
                and os.environ.get("VLLM_SM80_HOSTSHM_WITH_P2P", "0") != "1"
            )
            if not self._agree(not stand_aside):
                logger.info_once(
                    "Host-shm all-reduce stands aside: "
                    "VLLM_CUSTOM_ALLREDUCE_PCIE_P2P=1 and this platform has "
                    "working GPU peer-to-peer, so the device-memory custom "
                    "all-reduce owns the fast path."
                )
                return

        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        self.device = device

        self.threads = DEFAULT_THREADS
        self._auto_schedule = os.environ.get("VLLM_SM80_HOSTSHM_BLOCKS") is None
        self.block_cap = max(1, min(MAX_BLOCKS, _env_int("VLLM_SM80_HOSTSHM_BLOCKS", DEFAULT_BLOCK_CAP)))
        self.two_shot_min_bytes = _env_int("VLLM_SM80_HOSTSHM_TWO_SHOT_MIN_BYTES", RAW_TWO_SHOT_MIN_BYTES)
        self.dma_min_bytes = _env_int("VLLM_SM80_HOSTSHM_DMA_MIN_BYTES", DMA_MIN_BYTES)
        self.compress = os.environ.get("VLLM_SM80_HOSTSHM_COMPRESS", "1") != "0"
        self.compress_min_bytes = _env_int("VLLM_SM80_HOSTSHM_COMPRESS_MIN_BYTES", COMPRESS_MIN_BYTES)
        self.compress_two_shot_min_bytes = _env_int(
            "VLLM_SM80_HOSTSHM_COMPRESS_TWO_SHOT_MIN_BYTES", COMPRESS_TWO_SHOT_MIN_BYTES
        )

        self.host_cap = max(0, int(max_size))
        if self.host_cap < 16:
            logger.warning_once(
                "Host-shm all-reduce is disabled: max_size=%d leaves nothing to "
                "serve.",
                self.host_cap,
            )
            return

        self.slot_bytes = _z12u4_slot_bytes(self.host_cap, self.world_size)
        self.ag_chunk_cap = max(PAGE, _round_up(int(ag_chunk_cap), 16))
        self.ag_max_bytes = max(self.ag_chunk_cap, int(ag_max_bytes))
        self.ag_slot_bytes = _z12u4_slot_bytes(self.ag_chunk_cap, 1)
        self.ag_compress_min_bytes = _env_int("VLLM_SM80_HOSTSHM_AG_COMPRESS_MIN_BYTES", AG_COMPRESS_MIN_BYTES)
        self.ag_dma_min_bytes = _env_int("VLLM_SM80_HOSTSHM_AG_DMA_MIN_BYTES", AG_DMA_MIN_BYTES)
        self.ag_blocks = max(1, min(MAX_AG_BLOCKS, _env_int("VLLM_SM80_HOSTSHM_AG_BLOCKS", 8)))
        self.ag_enabled = os.environ.get("VLLM_SM80_HOSTSHM_ALLGATHER", "1") != "0"

        self.cpu_reduce_enabled = (
            os.environ.get("VLLM_SM80_HOSTSHM_CPU_REDUCE", "0") == "1"
        )
        self.cpu_reduce_fp32 = (
            os.environ.get("VLLM_SM80_HOSTSHM_CPU_REDUCE_FP32", "0") == "1"
        )
        self.cpu_reduce_min_bytes = max(
            16,
            _env_int(
                "VLLM_SM80_HOSTSHM_CPU_REDUCE_MIN_BYTES",
                DEFAULT_CPU_REDUCE_MIN_BYTES,
            ),
        )
        self.cpu_reduce_max_bytes = max(
            self.cpu_reduce_min_bytes,
            _env_int(
                "VLLM_SM80_HOSTSHM_CPU_REDUCE_MAX_BYTES",
                DEFAULT_CPU_REDUCE_MAX_BYTES,
            ),
        )
        req_strips = _env_int("VLLM_SM80_HOSTSHM_CPU_STRIPS", DEFAULT_CPU_STRIPS)
        if req_strips not in SUPPORTED_CPU_STRIPS:
            req_strips = min(SUPPORTED_CPU_STRIPS, key=lambda s: abs(s - req_strips))
        self.cpu_strips = req_strips
        self.cpu_pipe_blocks = _env_int("VLLM_SM80_HOSTSHM_CPU_BLOCKS", 0)
        self.cpu_core_base = _env_int(
            "VLLM_SM80_HOSTSHM_CPU_CORE_BASE", DEFAULT_CPU_CORE_BASE
        )

        self.ag_base_off = HEADER_BYTES + (3 * self.world_size + 2) * self.slot_bytes
        self.cpu_base_off = self.ag_base_off + (3 * self.world_size) * self.ag_slot_bytes
        if self.cpu_reduce_enabled:
            cpu_cap = min(self.host_cap, self.cpu_reduce_max_bytes)
            self.cpu_slot_bytes = _round_up(cpu_cap, PAGE) if cpu_cap >= 16 else 0
        else:
            self.cpu_slot_bytes = 0
        self.seg_bytes = self.cpu_base_off + (
            2 * (self.world_size + 1) * self.cpu_slot_bytes
        )
        self.spin_cycles = int(spin_timeout_s * SM_CLOCK_HZ)

        if not self._setup():
            where = (
                "rank(s) " + ", ".join(str(r) for r in self._failed_ranks)
                if self._failed_ranks
                else "a rank (the agreement collective itself failed)"
            )
            logger.warning(
                "Host-shm all-reduce is disabled: setup failed on %s%s. Every "
                "rank of the group falls back to NCCL for every message.",
                where,
                f" -- here: {self._local_error}" if self._local_error else "",
            )
            self.close()
            return

        self.disabled = False
        retried = (
            f", registration retried {self._register_attempts - 1}x on this rank"
            if self._register_attempts > 1
            else ""
        )
        cpu_note = (
            f"on [{self.cpu_reduce_min_bytes >> 10}..{min(self.host_cap, self.cpu_reduce_max_bytes) >> 10} KiB, "
            f"strips={self.cpu_strips}, pipe_blocks={self.cpu_pipe_blocks or 'auto'}, "
            f"core_base={self.cpu_core_base}, fp32={'on' if self.cpu_reduce_fp32 else 'off'}]"
            if self.cpu_reduce_enabled and self.cpu_slot_bytes > 0
            else "off"
        )
        logger.info_once(
            "Host-shm all-reduce enabled for messages <= %d B "
            "(world=%d, threads=%d, blocks=%d, cpu_avx2=%s, "
            "z12_u4=%s [>=%d B, twoshot_z>=%d B], "
            "raw two-shot >= %d B, DMA >= %d B, all_gather=%s [chunk %d KiB, max %d MiB], "
            "segment %.1f MiB; setup agreed by all %d ranks, "
            "registration one rank at a time%s).",
            self.host_cap,
            self.world_size,
            self.threads,
            self.block_cap,
            cpu_note,
            "on" if self.compress else "off",
            self.compress_min_bytes,
            self.compress_two_shot_min_bytes,
            self.two_shot_min_bytes,
            self.dma_min_bytes,
            "on" if self.ag_enabled else "off",
            self.ag_chunk_cap >> 10,
            self.ag_max_bytes >> 20,
            self.seg_bytes / (1 << 20),
            self.world_size,
            retried,
        )

    # -- setup ------------------------------------------------------------
    def _agree(self, ok: bool) -> bool:
        try:
            mine = torch.tensor([1 if ok else 0], dtype=torch.int32)
            flags = [torch.zeros(1, dtype=torch.int32) for _ in range(self.world_size)]
            dist.all_gather(flags, mine, group=self.group)
        except Exception as exc:
            self._failed_ranks = []
            if self._local_error is None:
                self._local_error = f"agreement failed: {type(exc).__name__}: {exc}"
            return False
        bad = [r for r, f in enumerate(flags) if int(f.item()) == 0]
        if bad:
            self._failed_ranks = bad
            return False
        return True

    def _step(self, fn) -> bool:
        ok = True
        if fn is not None:
            try:
                fn()
            except Exception as exc:
                ok = False
                self._local_error = f"{type(exc).__name__}: {exc}"
        return self._agree(ok)

    def _setup(self) -> bool:
        first = self.rank == 0
        try:
            if not self._step(self._load if first else None):
                return False
            if not self._step(None if first else self._load):
                return False
            try:
                self.name = self._segment_name()
            except Exception as exc:
                self._local_error = f"{type(exc).__name__}: {exc}"
                self.name = None
            if not self._agree(self.name is not None):
                return False
            if not self._step(self._create_segment if first else None):
                return False
            if not self._step(self._map_segment):
                return False
            for r in range(self.world_size):
                if not self._step(self._register if self.rank == r else None):
                    return False
            if not self._step(self._alloc_seq):
                return False
            if self.cpu_reduce_enabled and self.cpu_slot_bytes > 0:
                if not self._step(self._start_cpu_workers if first else None):
                    return False
            return True
        finally:
            self._unlink_segment()

    def _load(self) -> None:
        self.mod = _load_module()

    def _segment_name(self) -> str:
        token = None
        if self.rank == 0:
            token = hashlib.sha1(os.urandom(32)).hexdigest()[:16]
        box = [token]
        dist.broadcast_object_list(box, src=dist.get_global_rank(self.group, 0),
                                   group=self.group)
        return f"vllm_hostshm_ar_{box[0]}"

    def _path(self) -> str:
        return f"/dev/shm/{self.name}"

    def _create_segment(self) -> None:
        fd = os.open(self._path(), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        self._created = True
        try:
            os.ftruncate(fd, self.seg_bytes)
            with mmap.mmap(fd, HEADER_BYTES) as hdr:
                hdr.write(b"\0" * HEADER_BYTES)
        finally:
            os.close(fd)

    def _map_segment(self) -> None:
        fd = os.open(self._path(), os.O_RDWR)
        try:
            self._mm = mmap.mmap(fd, self.seg_bytes)
        finally:
            os.close(fd)
        self._cbuf = ctypes.c_char.from_buffer(self._mm)
        self.host_ptr = ctypes.addressof(self._cbuf)
        assert self.host_ptr % PAGE == 0, "mmap base must be page aligned"

    def _register(self) -> None:
        delays = REGISTER_RETRY_DELAYS_S
        for attempt, delay in enumerate((0.0,) + tuple(delays)):
            if delay:
                time.sleep(delay)
            self._register_attempts = attempt + 1
            try:
                self.dev_base = self.mod.host_register(self.host_ptr, self.seg_bytes)
            except Exception as exc:
                if attempt == len(delays):
                    raise
                logger.warning(
                    "Host-shm all-reduce: registering the segment failed on rank "
                    "%d (attempt %d, %s); retrying.",
                    self.rank,
                    attempt + 1,
                    exc,
                )
                continue
            self._registered = True
            return

    def _alloc_seq(self) -> None:
        # Pack seq (MAX_BLOCKS) and cpu_seq (MAX_CPU_STRIPS) into one 192B
        # tensor (fits inside a single 512B CUDA block -> 0 extra GPU VRAM).
        self._seq_backing = torch.zeros(
            MAX_BLOCKS + MAX_CPU_STRIPS, dtype=torch.int32, device=self.device
        )
        self.seq = self._seq_backing[:MAX_BLOCKS]
        self.cpu_seq = self._seq_backing[MAX_BLOCKS:]
        self.ag_seq = torch.zeros(MAX_AG_BLOCKS, dtype=torch.int32, device=self.device)
        self._scratch: dict[tuple, torch.Tensor] = {}

    def _start_cpu_workers(self) -> None:
        global _ATEXIT_REGISTERED
        lib = _load_cpu_reduce_lib()
        n_threads = min(self.cpu_strips, 8)
        handle = lib.hostshm_cpu_worker_start(
            ctypes.c_void_p(self.host_ptr),
            ctypes.c_int64(self.cpu_base_off),
            ctypes.c_int64(self.cpu_slot_bytes),
            ctypes.c_int(self.world_size),
            ctypes.c_int(self.cpu_strips),
            ctypes.c_int(n_threads),
            ctypes.c_int(self.cpu_core_base),
            ctypes.c_int(20000),   # 20 ms hot spin window
            ctypes.c_int(50),      # 50 us light backoff sleep
            ctypes.c_int(200000),  # 200 ms deep idle threshold
            ctypes.c_int(500),     # 500 us deep idle sleep
        )
        if not handle:
            raise RuntimeError("hostshm_cpu_worker_start returned NULL")
        self._cpu_lib = lib
        self._cpu_handle = int(handle)
        with _ACTIVE_CPU_LOCK:
            _ACTIVE_CPU_HANDLES[self._cpu_handle] = lib
            if not _ATEXIT_REGISTERED:
                atexit.register(_shutdown_all_cpu_workers)
                _ATEXIT_REGISTERED = True

    def _stop_cpu_workers(self) -> None:
        handle = getattr(self, "_cpu_handle", None)
        if handle is None:
            return
        self._cpu_handle = None
        lib = None
        with _ACTIVE_CPU_LOCK:
            lib = _ACTIVE_CPU_HANDLES.pop(handle, None)
        if lib is not None:
            try:
                lib.hostshm_cpu_worker_stop(ctypes.c_void_p(handle))
            except Exception as exc:
                logger.debug("host-shm cpu_reduce: worker stop failed (%s)", exc)

    def _unlink_segment(self) -> None:
        if not self._created:
            return
        self._created = False
        try:
            os.unlink(self._path())
        except FileNotFoundError:
            pass

    # -- dispatch: all-reduce ---------------------------------------------
    def _blocks(self, nbytes: int) -> int:
        units = nbytes // 16
        return max(1, min(self.block_cap, (units + self.threads - 1) // self.threads))

    def should_host_ar(self, inp: torch.Tensor) -> bool:
        if self.disabled:
            return False
        if inp.dtype not in _SUPPORTED or not inp.is_cuda:
            return False
        nbytes = inp.numel() * inp.element_size()
        return 0 < nbytes <= self.host_cap and nbytes % 16 == 0

    def _aligned(self, t: torch.Tensor) -> torch.Tensor:
        if t.data_ptr() % 16 == 0:
            return t
        key = (t.dtype, t.numel())
        buf = self._scratch.get(key)
        if buf is None:
            buf = torch.empty(t.numel(), dtype=t.dtype, device=self.device)
            self._scratch[key] = buf
        buf.copy_(t.reshape(-1))
        return buf.view_as(t)

    def _select_ar_algo(self, dtype: torch.dtype, nbytes: int, blocks: int) -> int:
        if (
            self.compress
            and dtype == torch.bfloat16
            and nbytes >= self.compress_min_bytes
        ):
            return 4 if nbytes >= self.compress_two_shot_min_bytes else 3
        if nbytes >= self.dma_min_bytes and blocks == 1:
            return 2
        if nbytes >= self.two_shot_min_bytes:
            return 1
        return 0

    def _select_ar_launch(self, dtype: torch.dtype, nbytes: int) -> tuple[int, int, int]:
        """Select empirically optimal (algo, blocks, threads) on 4x CMP 170HX."""
        if not self._auto_schedule:
            blocks = self._blocks(nbytes)
            algo = self._select_ar_algo(dtype, nbytes, blocks)
            return algo, blocks, self.threads
        nunits = nbytes // 16
        if (
            self.compress
            and dtype == torch.bfloat16
            and nbytes >= self.compress_min_bytes
        ):
            algo = 4 if nbytes >= self.compress_two_shot_min_bytes else 3
            if nbytes >= 160 * 1024:
                return algo, min(16, MAX_BLOCKS), 128
            return algo, min(8, MAX_BLOCKS), 256
        if nbytes >= self.two_shot_min_bytes:
            if nbytes >= 72 * 1024:
                return 1, min(8, MAX_BLOCKS), 256
            return 1, min(4, MAX_BLOCKS), 256
        # Small oneshot (<28 KiB): multi-SM 256-thread blocks cut PCIe latency
        # (e.g. 10 KiB: 14.3 us vs 21+ us single-block).
        blk = max(1, min(4, nunits // 128))
        return 0, blk, 256

    def _use_cpu_reduce(self, dtype: torch.dtype, nbytes: int) -> bool:
        if not self.cpu_reduce_enabled or self.cpu_slot_bytes <= 0:
            return False
        if dtype == torch.float32 and not self.cpu_reduce_fp32:
            return False
        if dtype not in _SUPPORTED:
            return False
        hi = min(self.cpu_reduce_max_bytes, self.cpu_slot_bytes)
        return self.cpu_reduce_min_bytes <= nbytes <= hi

    def _select_cpu_launch(self, nbytes: int) -> tuple[int, int, int]:
        """Select (n_strips, pipe_blocks, threads) for cpu_reduce.
        Pure function of nbytes & shared config so all ranks always agree.
        """
        s = self.cpu_strips
        if self.cpu_pipe_blocks > 0:
            b = max(1, min(s, self.cpu_pipe_blocks))
        elif s <= 4:
            b = 1
        elif s == 8:
            b = 2
        else:
            b = 4
        threads = 256 if b == s else 512
        return s, b, threads

    def host_all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        if not inp.is_contiguous():
            inp = inp.contiguous()
        src = self._aligned(inp)
        out = torch.empty_like(inp)
        nbytes = inp.numel() * inp.element_size()
        if self._use_cpu_reduce(inp.dtype, nbytes):
            n_strips, pipe_blocks, threads = self._select_cpu_launch(nbytes)
            self.mod.cpu_reduce(
                src,
                out,
                self.dev_base,
                self.cpu_base_off,
                self.cpu_seq,
                self.rank,
                self.world_size,
                self.cpu_slot_bytes,
                n_strips,
                pipe_blocks,
                threads,
                self.spin_cycles,
            )
        else:
            algo, blocks, threads = self._select_ar_launch(inp.dtype, nbytes)
            self.mod.all_reduce(
                src,
                out,
                self.dev_base,
                self.host_ptr,
                self.seq,
                self.rank,
                self.world_size,
                self.slot_bytes,
                blocks,
                threads,
                self.spin_cycles,
                algo,
            )
        self.calls += 1
        if self.calls % self.check_every == 0 and not torch.cuda.is_current_stream_capturing():
            self._check_error_flags()
        return out

    # -- dispatch: all-gather ---------------------------------------------
    def should_host_ag(self, inp: torch.Tensor, dim: int = -1) -> bool:
        if self.disabled or not getattr(self, "ag_enabled", False):
            return False
        if not inp.is_cuda:
            return False
        nbytes = inp.numel() * inp.element_size()
        if nbytes <= 0 or nbytes % 16 != 0 or nbytes > self.ag_max_bytes:
            return False
        if nbytes > self.ag_chunk_cap and torch.cuda.is_current_stream_capturing():
            return False
        return True

    def _ag_algo(self, dtype: torch.dtype, chunk_bytes: int) -> int:
        if self.compress and dtype == torch.bfloat16 and chunk_bytes >= self.ag_compress_min_bytes:
            return 2
        if chunk_bytes >= self.ag_dma_min_bytes:
            return 1
        return 0

    def _ag_chunk(self, src: torch.Tensor, out: torch.Tensor, inner_bytes: int) -> None:
        chunk_bytes = src.numel() * src.element_size()
        algo = self._ag_algo(src.dtype, chunk_bytes)
        if algo == 2:
            ag_blk = self.ag_blocks
            ag_th = 256
        elif algo == 1:
            ag_blk = 1
            ag_th = self.threads
        else:
            ag_blk = 1 if chunk_bytes < 48 * 1024 else min(4, self.ag_blocks)
            ag_th = 256 if chunk_bytes < 48 * 1024 else 256
        self.mod.all_gather(
            src,
            out,
            self.dev_base,
            self.host_ptr,
            self.ag_base_off,
            self.ag_seq,
            self.rank,
            self.world_size,
            inner_bytes,
            self.ag_slot_bytes,
            ag_blk,
            ag_th,
            self.spin_cycles,
            algo,
        )

    def host_all_gather(self, inp: torch.Tensor, dim: int = -1) -> torch.Tensor:
        ndim = inp.dim()
        if dim < 0:
            dim += ndim
        if not inp.is_contiguous():
            inp = inp.contiguous()
        src = self._aligned(inp)

        shape = tuple(src.shape)
        elem_size = src.element_size()
        outer = math.prod(shape[:dim]) if dim > 0 else 1
        inner_elems = math.prod(shape[dim:])
        inner_bytes = inner_elems * elem_size
        nbytes = outer * inner_bytes
        out_shape = shape[:dim] + (self.world_size * shape[dim],) + shape[dim + 1:]

        if inner_bytes % 16 == 0:
            out = torch.empty(out_shape, dtype=src.dtype, device=src.device)
            if nbytes <= self.ag_chunk_cap:
                self._ag_chunk(src, out, inner_bytes)
            elif inner_bytes <= self.ag_chunk_cap:
                rows_per_chunk = self.ag_chunk_cap // inner_bytes
                src_2d = src.view(outer, inner_elems)
                out_2d = out.view(outer, self.world_size * inner_elems)
                for o0 in range(0, outer, rows_per_chunk):
                    o1 = min(outer, o0 + rows_per_chunk)
                    s_slice = self._aligned(src_2d[o0:o1])
                    o_slice = out_2d[o0:o1]
                    if o_slice.data_ptr() % 16 == 0:
                        self._ag_chunk(s_slice, o_slice, inner_bytes)
                    else:
                        tmp = torch.empty_like(o_slice)
                        self._ag_chunk(s_slice, tmp, inner_bytes)
                        o_slice.copy_(tmp)
            else:
                out_flat = torch.empty((self.world_size, nbytes), dtype=torch.uint8, device=src.device)
                src_u8 = src.view(-1).view(torch.uint8)
                step = (self.ag_chunk_cap // 16) * 16
                for b0 in range(0, nbytes, step):
                    b1 = min(nbytes, b0 + step)
                    c_len = b1 - b0
                    tmp_out = torch.empty((self.world_size, c_len), dtype=torch.uint8, device=src.device)
                    s_view = src_u8[b0:b1]
                    if src.dtype == torch.bfloat16:
                        self._ag_chunk(s_view.view(torch.bfloat16), tmp_out.view(torch.bfloat16), c_len)
                    else:
                        self._ag_chunk(s_view, tmp_out, c_len)
                    out_flat[:, b0:b1].copy_(tmp_out)
                out = out_flat.view(src.dtype).reshape((self.world_size,) + shape)
                out = out.movedim(0, dim).reshape(out_shape)
        else:
            flat_out = torch.empty((self.world_size,) + shape, dtype=src.dtype, device=src.device)
            if nbytes <= self.ag_chunk_cap:
                self._ag_chunk(src, flat_out, nbytes)
            else:
                out_u8 = flat_out.view(self.world_size, nbytes)
                src_u8 = src.view(-1).view(torch.uint8)
                step = (self.ag_chunk_cap // 16) * 16
                for b0 in range(0, nbytes, step):
                    b1 = min(nbytes, b0 + step)
                    c_len = b1 - b0
                    tmp_out = torch.empty((self.world_size, c_len), dtype=torch.uint8, device=src.device)
                    s_view = src_u8[b0:b1]
                    if src.dtype == torch.bfloat16:
                        self._ag_chunk(s_view.view(torch.bfloat16), tmp_out.view(torch.bfloat16), c_len)
                    else:
                        self._ag_chunk(s_view, tmp_out, c_len)
                    out_u8[:, b0:b1].copy_(tmp_out)
            out = flat_out.movedim(0, dim).reshape(out_shape)

        self.calls += 1
        if self.calls % self.check_every == 0 and not torch.cuda.is_current_stream_capturing():
            self._check_error_flags()
        return out

    # -- diagnostics / teardown -------------------------------------------
    def error_flags(self) -> list[int]:
        if self._mm is None:
            return []
        off = N_BARRIERS * 2 * MAX_BLOCKS * MAX_RANKS * FLAG_STRIDE
        return [
            int.from_bytes(self._mm[off + r * FLAG_STRIDE : off + r * FLAG_STRIDE + 4],
                           "little")
            for r in range(self.world_size)
        ]

    def _check_error_flags(self) -> None:
        flags = self.error_flags()
        if any(flags):
            self.disabled = True
            raise RuntimeError(
                "host-shm all-reduce: an in-kernel spin hit its "
                f"{self.spin_cycles} cycle bound (per-rank error flags {flags}). "
                "A peer rank stopped issuing collectives, or the ranks fell out "
                "of step. Results from the affected calls are invalid. Restart "
                "with VLLM_SM80_ALLREDUCE=0 to use NCCL only."
            )

    def close(self) -> None:
        self.disabled = True
        if self._registered:
            try:
                torch.cuda.synchronize()
            except Exception as exc:
                logger.debug("host-shm all-reduce: synchronize failed (%s)", exc)
        # Stop & join CPU worker threads BEFORE unregistering/unmapping /dev/shm!
        self._stop_cpu_workers()
        if self._registered:
            try:
                self.mod.host_unregister(self.host_ptr)
            except Exception as exc:
                logger.debug("host-shm all-reduce: unregister failed (%s)", exc)
            self._registered = False
        self._cbuf = None
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError:
                pass
            self._mm = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
