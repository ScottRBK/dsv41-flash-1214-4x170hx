# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified 2026-12 for dsv41-flash-1214-4x170hx (from Morrowmake/vllm-cmp170hx e11b375ab9).
"""Copy-engine ring all-reduce and all-gather for large tensor-parallel messages.

The design follows the PCIe DMA all-reduce of b12x (Apache-2.0,
``b12x/comm/pcie/pcie_dma.py``, local-inference-lab): a reduce-scatter +
all-gather ring whose data moves by copy-engine copies
(``cudaMemcpyAsync`` into the next rank's IPC scratch), while the SMs only
signal, wait and add. An NCCL ring moves the same bytes with SM kernels that
stay resident for the whole transfer; the compute beside them then runs
slower. Here the SM work per step is a one-block flag store, a one-block flag
wait and one elementwise add (reduce-scatter) or nothing (all-gather).

Per call, on the caller's stream, with ``epoch`` the call count (the same on
every rank: every rank issues the same calls in the same order):

1. ready: store ``epoch`` into the previous rank's ready flag (this rank's
   scratch is free: its last reader is earlier on this stream), wait until the
   next rank's store reaches this rank's flag;
2. ``2 (world - 1)`` steps ``k``: copy the send shard into the next rank's
   scratch slot ``k``, store ``epoch`` into its flag ``k``, wait for this
   rank's flag ``k`` (the previous rank's copy into this rank's slot ``k`` has
   landed), then add the slot into the received shard (reduce-scatter:
   ``out = input + slot``, the first and only touch of that shard) or copy it
   there (all-gather).

Each element is summed in the order its owner's reduce-scatter visits the
ranks, in the message dtype (FP32 adds for FP32, BF16 rounding per add for
BF16, as NCCL's ring); every rank ends with the same bits.
:func:`emulate` computes those bits on the host. Flags are monotonic epochs
(no reset); scratch slots are per step, so no slot is rewritten within a call.

Lossless BF16 wire compression, coalesced flags & isolated all-gather
---------------------------------------------------------------------
On PCIe Gen2 x16 (4x CMP 170HX, 6.67 GB/s full-duplex DMA), ``round_once``
moves 1.5N bytes per rank over P2P DMA and ``all_gather`` moves (world-1)N
bytes per rank simultaneously TX+RX. Three optimizations cut prefill
communication wall time while staying 100% bitwise identical to
:func:`emulate_owner` and byte-exact ``dist.all_gather``:

1. **Coalesced flags & back-to-back DMAs**: all ``world - 1`` scatter DMAs
   (and all ``world - 1`` gather DMAs) are queued back-to-back on the copy
   engine with zero SM flag kernels sandwiched between them, eliminating
   copy-engine bubbles under main-stream SM contention.
2. **2b+3b split-pool lossless BF16 wire compression** (enabled by default via
   ``VLLM_SM80_CE_RING_COMPRESS=1`` for BF16 shards >= ``COMPRESS_MIN_SHARD_BYTES``):
   each 256-value (512 B) warp block separates sign+7-bit mantissa (50%) and
   mean-centered 2-bit exponent tags (12.5%) into a fixed region (~63.3%) and
   variable 3-bit subcodes + 8-bit escapes into a CTA-batched contiguous pool
   (~5-6%, total ~68.5-69.1% on Gaussian & outlier-heavy activations, 100%
   bit-exact for all 65,536 BF16 bit patterns including -0.0, subnormals, Infs
   and NaN payloads). A fixed DMA budget (default ``0.70`` of raw, tunable via
   ``VLLM_SM80_CE_RING_DMA_RATIO``) transfers the payload asynchronously with
   zero host-GPU sync; if an extreme or uniform-random tensor ever exceeds the
   DMA budget, the post-DMA flag kernel pushes only the overflow tail via P2P
   before releasing the flag (and early-exits without ``__syncthreads()`` on
   the 99.999% zero-overflow fast path).
3. **Isolated compressed P2P DMA ``all_gather``**: uses its own dedicated IPC
   scratch slots, flags, epoch counter, local TX buffer, and cursor so it NEVER
   races with concurrent ``round_once`` calls running on another stream (e.g.
   EarlyEngram ``engram.embed`` on ``_prefetch_stream`` beside decoder compute).
4. **Double-buffered IPC scratch & flags** (enabled by default via
   ``VLLM_SM80_CE_RING_DOUBLE_BUF=1``): alternates two IPC scratch/flag banks
   indexed by ``epoch & 1`` for both ``round_once`` and ``all_gather``.
   Because epoch ``e - 1``'s scatter/gather (or all-gather send) barrier
   guarantees every peer already completed all reads of epoch ``e - 2``'s bank
   before releasing epoch ``e - 1``'s flags, ``ready_set`` and ``ready_wait``
   are completely eliminated (removing 1/3 of all ``wait_flags_kernel`` calls
   and allowing early-arriving ranks to start scatter DMAs immediately).
5. **Configurable peer transfer schedule** (``VLLM_SM80_CE_RING_PEER_ORDER``):
   supports ``"ring"`` (``(rank + 1 + i) % world``, default) and ``"xor"``
   (symmetric full-duplex pairs ``rank ^ (i + 1)`` for power-of-two worlds)
   with 100% bitwise identical results.
6. **Sub-chunked pipelined True-Ring & pipelined All-to-All**
   (``VLLM_SM80_CE_RING_ALGO``: ``"all2all"`` default, ``"all2all_pipe"``, or
   ``"true_ring"``; ``VLLM_SM80_CE_RING_CHUNKS`` in ``{1, 2}``, default ``2``):
   - ``"true_ring"`` runs a unidirectional ``0->1->...->W-1->0`` ring where
     each rank ONLY sends to ``(rank + 1) % world`` and receives from
     ``(rank - 1) % world`` (structurally zero 2-to-1 PCIe RX collisions even
     under arbitrary rank arrival skew), splits each shard into 2 sub-chunks,
     and overlaps 2b+3b codec + FP32 add on a persistent high-priority helper
     stream with back-to-back copy-engine DMAs on the caller's stream. All-gather
     hops forward compressed buffers directly without decode/recompress. Bits
     are 100% bitwise identical to :func:`emulate` (identical semantics to NCCL
     BF16 ring all-reduce).
   - ``"all2all_pipe"`` overlaps outgoing scatter ``compress(i+1)`` on the
     helper stream with ``DMA(i)`` on the caller's stream while staying 100%
     bitwise identical to :func:`emulate_owner`.
"""

from __future__ import annotations

import ctypes
import math
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch

FLAG_STRIDE_BYTES = 128
SCRATCH_ALIGN = 256
DTYPES = (torch.float32, torch.bfloat16)

# Minimum per-rank shard bytes to enable lossless BF16 compression.
COMPRESS_MIN_SHARD_BYTES = 16 * 1024
# Default fixed DMA transfer ratio for 2b+3b compressed BF16 shards (0.70 fits
# Gaussian ~68.5%, 1% 50x outlier ~69.1%, 0.5% 500x outlier ~68.8%, and 50%
# sparse ~67.8% with zero overflow bytes).
DEFAULT_DMA_RATIO = 0.70


def _align_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


def compressed_slot_bytes(shard_bytes: int) -> int:
    """Worst-case compressed slot size (bytes) for a BF16 shard of ``shard_bytes``.

    Each 512 B block (256 BF16 values) uses 4 B metadata + 256 B sign/mantissa
    + 64 B tags + at most 192 B variable pool (RAW_256 fallback) = 516 B.
    """
    n_blocks = max(1, (shard_bytes + 511) // 512)
    sm_off = _align_up(4 * n_blocks, 16)
    var_off = sm_off + 320 * n_blocks
    max_bytes = _align_up(var_off + 192 * n_blocks, 16)
    return _align_up(max(shard_bytes, max_bytes), SCRATCH_ALIGN)


@dataclass(frozen=True)
class Step:
    k: int
    reduce: bool
    send: int
    recv: int


def ring_steps(world: int, rank: int) -> list[Step]:
    """The ring's steps for ``rank``: shard indices it sends to ``rank + 1``
    and receives from ``rank - 1``; after the reduce-scatter it owns shard
    ``rank + 1``."""
    steps = []
    for k in range(2 * (world - 1)):
        if k < world - 1:
            steps.append(Step(k, True, (rank - k) % world, (rank - k - 1) % world))
        else:
            j = k - (world - 1)
            steps.append(Step(k, False, (rank + 1 - j) % world, (rank - j) % world))
    return steps


def emulate(inputs: list[torch.Tensor]) -> torch.Tensor:
    """The ring's result (every rank's) for per-rank ``inputs``, on the host,
    with the device's per-add rounding."""
    world = len(inputs)
    shards = [list(t.reshape(world, -1).unbind(0)) for t in inputs]
    out = [[None] * world for _ in range(world)]
    for k in range(world - 1):
        sent = []
        for r in range(world):
            s = ring_steps(world, r)[k]
            src = shards[r][s.send] if k == 0 else out[r][s.send]
            sent.append(src)
        for r in range(world):
            s = ring_steps(world, r)[k]
            out[r][s.recv] = shards[r][s.recv] + sent[(r - 1) % world]
    return torch.cat([out[(c - 1) % world][c] for c in range(world)])


def _ready_slot(world: int) -> int:
    return 2 * (world - 1)


def flag_bytes(world: int) -> int:
    # Ring: one flag per step plus its ready flag. Owner sum (round_once_ops):
    # the same step flags (reduce-scatter, then all-gather, indexed by the
    # sender's offset) plus one ready flag per receiver, after the ring's.
    # Sub-chunked true_ring (C <= 2): 2*C*(world - 1) hop flags plus one ready
    # flag at 4*(world - 1).
    return (4 * (world - 1) + world + 2) * FLAG_STRIDE_BYTES


def ag_flag_bytes(world: int) -> int:
    # Isolated all-gather flags: (world - 1) send flags + (world - 1) ready flags.
    return 2 * (world - 1) * FLAG_STRIDE_BYTES


def emulate_owner(inputs: list[torch.Tensor]) -> torch.Tensor:
    """:func:`round_once_ops`' result for per-rank ``inputs``: every element
    summed in FP32 in rank order, rounded once to the input dtype."""
    acc = inputs[0].float()
    for t in inputs[1:]:
        acc = acc + t.float()
    return acc.to(inputs[0].dtype)


def _slot_index(world: int, sender: int, receiver: int) -> int:
    """The receiver-side slot (and flag) index of ``sender``'s shard."""
    return (sender - receiver) % world - 1


def round_once_ops(backend, world: int, rank: int, epoch: int, inp: int, out: int,
                   shard_bytes: int, shard_numel: int, dtype: torch.dtype,
                   scratch: list[int], flags: list[int], slot_bytes: int) -> Iterator[None]:
    """One owner-sum call: every rank copies shard ``j`` to rank ``j``'s slot
    for it (copy engine), rank ``j`` sums the ``world`` partials of shard ``j``
    in FP32 in rank order and rounds once, then copies the result to every
    other rank (copy engine). Same bytes as the ring; the sum depends only on
    the element's partials, so a message split anywhere gets the same bits.
    Slots and flags 0..world-2 carry the reduce-scatter, world-1..2world-3 the
    all-gather; the ready flags follow the ring's."""
    ready0 = (_ready_slot(world) + 1) * FLAG_STRIDE_BYTES
    peers = [(rank + o) % world for o in range(1, world)]
    for q in peers:  # my slots in q's buffer: q has freed them
        backend.set_flag(flags[q] + ready0 + _slot_index(world, q, rank) * FLAG_STRIDE_BYTES, epoch)
    for q in peers:
        yield from backend.wait_flag(
            flags[rank] + ready0 + _slot_index(world, rank, q) * FLAG_STRIDE_BYTES, epoch)
    for q in peers:
        k = _slot_index(world, rank, q)
        backend.copy(scratch[q] + k * slot_bytes, inp + q * shard_bytes, shard_bytes)
        backend.set_flag(flags[q] + k * FLAG_STRIDE_BYTES, epoch)
    parts = []
    for s in range(world):
        if s == rank:
            parts.append(inp + rank * shard_bytes)
            continue
        k = _slot_index(world, s, rank)
        yield from backend.wait_flag(flags[rank] + k * FLAG_STRIDE_BYTES, epoch)
        parts.append(scratch[rank] + k * slot_bytes)
    mine = out + rank * shard_bytes
    backend.sum_round(mine, parts, shard_numel, dtype)
    gather = world - 1
    for q in peers:
        k = gather + _slot_index(world, rank, q)
        backend.copy(scratch[q] + k * slot_bytes, mine, shard_bytes)
        backend.set_flag(flags[q] + k * FLAG_STRIDE_BYTES, epoch)
    for s in peers:
        k = gather + _slot_index(world, s, rank)
        yield from backend.wait_flag(flags[rank] + k * FLAG_STRIDE_BYTES, epoch)
        backend.copy(out + s * shard_bytes, scratch[rank] + k * slot_bytes, shard_bytes)


def ring_ops(backend, world: int, rank: int, epoch: int, inp: int, out: int,
             shard_bytes: int, shard_numel: int, dtype: torch.dtype,
             scratch: list[int], flags: list[int], slot_bytes: int) -> Iterator[None]:
    """One call's operations on ``backend`` (pointers are integers). A
    generator: a backend's ``wait_flag`` may yield until the flag is set (the
    host simulation); a device backend queues the wait and never yields."""
    nxt, prv = (rank + 1) % world, (rank - 1) % world
    ready = _ready_slot(world) * FLAG_STRIDE_BYTES
    backend.set_flag(flags[prv] + ready, epoch)
    yield from backend.wait_flag(flags[rank] + ready, epoch)
    for s in ring_steps(world, rank):
        src = (inp if s.k == 0 else out) + s.send * shard_bytes
        backend.copy(scratch[nxt] + s.k * slot_bytes, src, shard_bytes)
        backend.set_flag(flags[nxt] + s.k * FLAG_STRIDE_BYTES, epoch)
        yield from backend.wait_flag(flags[rank] + s.k * FLAG_STRIDE_BYTES, epoch)
        slot = scratch[rank] + s.k * slot_bytes
        dst = out + s.recv * shard_bytes
        if s.reduce:
            backend.add(dst, inp + s.recv * shard_bytes, slot, shard_numel, dtype)
        else:
            backend.copy(dst, slot, shard_bytes)


# --- CUDA C++ extension: lossless BF16 2b+3b split-pool codec & coalesced flags ---

WAIT_TIMEOUT_NS = 60_000_000_000

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <mutex>
#include <vector>

#define CUDA_CHECK(expr)                                                      \
  do {                                                                        \
    cudaError_t _e = (expr);                                                  \
    TORCH_CHECK(_e == cudaSuccess, "CUDA error: ", cudaGetErrorString(_e));   \
  } while (0)

namespace cering {

constexpr int kMaxWorld = 8;
constexpr int kWarpsPerCta = 8;
constexpr int kThreads = kWarpsPerCta * 32;

struct PtrList {
  uint8_t* p[kMaxWorld];
};

union PackBF16 {
  uint4 u;
  __nv_bfloat16 h[8];
};

union PackF32 {
  uint4 u;
  float f[4];
};

__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_relaxed_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

constexpr int kMaxChunks = 2;
constexpr int kMaxDevices = 16;

struct RingPipeState {
  bool initialized = false;
  cudaStream_t codec_stream = nullptr;
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_done = nullptr;
  cudaEvent_t ev_tx[kMaxWorld * kMaxChunks]{};
  cudaEvent_t ev_rx[kMaxWorld * kMaxChunks]{};
  cudaEvent_t ev_dma_done[kMaxWorld * kMaxChunks]{};
};

static std::mutex g_pipe_mu;
static RingPipeState g_pipe_states[kMaxDevices];

static RingPipeState& get_pipe_state(int dev) {
  TORCH_CHECK(dev >= 0 && dev < kMaxDevices, "device id out of range: ", dev);
  RingPipeState& st = g_pipe_states[dev];
  if (!st.initialized) {
    std::lock_guard<std::mutex> lock(g_pipe_mu);
    if (!st.initialized) {
      int low_prio = 0, high_prio = 0;
      CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio));
      CUDA_CHECK(cudaStreamCreateWithPriority(
          &st.codec_stream, cudaStreamNonBlocking, high_prio));
      CUDA_CHECK(cudaEventCreateWithFlags(&st.ev_start, cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&st.ev_done, cudaEventDisableTiming));
      for (int i = 0; i < kMaxWorld * kMaxChunks; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&st.ev_tx[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&st.ev_rx[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&st.ev_dma_done[i], cudaEventDisableTiming));
      }
      st.initialized = true;
    }
  }
  return st;
}

__device__ __forceinline__ uint64_t globaltimer_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ uint32_t half_of(const uint4& v, int i) {
  const uint32_t w = (i >> 1) == 0 ? v.x : ((i >> 1) == 1 ? v.y : ((i >> 1) == 2 ? v.z : v.w));
  return (i & 1) ? (w >> 16) : (w & 0xFFFFu);
}

__host__ __device__ __forceinline__ int peer_rank(int world, int rank, int i, int use_xor) {
  if (use_xor && (world & (world - 1)) == 0) {
    return rank ^ (i + 1);
  }
  return (rank + 1 + i) % world;
}

// ---------------------------------------------------------------------------
// CTA-batched 2b+3b split-pool lossless BF16 encoder & warp decoder.
//
// Each warp encodes or decodes one 256-value (512 B = 32 uint4 packs) block,
// and all 8 warps of a CTA batch their var_pool allocation into ONE single
// atomicAdd so 8 consecutive blocks sit contiguously in var_pool (8x fewer
// global atomics + contiguous L2 reads on decode!).
//
//   meta[b]:
//     bits [0..7]  : M (1..253 compressed, 255 special)
//     bit  [8]     : flag (when M<255: 0=dense {M+1,M,M-1}, 1=zero {M+1,M,0};
//                          when M==255: 0=ALL_ZERO_POS, 1=RAW_256)
//     bits [9..31] : var_word offset into uint32_t var_pool
//   sign_mant[b*256 + l*8 + i]: (sign << 7) | mantissa (8 bits, verbatim)
//   tags_2b[b*64 + l*2]       : 8 x 2-bit tags (or first 64 raw exps in RAW_256)
//   var_pool[var_word..]      : packed 3-bit subcodes + raw 8-bit exp bytes
//                               (or remaining 192 raw exps = 48 words in RAW_256)
//   3-bit subcodes (for tag == 3):
//     0    : zero_mode ? (M - 1) : 0
//     1    : M + 2 (when M <= 252)
//     2..6 : M - c3 (M-2 .. M-6, when ex > 0 && ex < M-1)
//     7    : RAW8 (exact 8-bit exponent byte follows in raw tail)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void encode_block_cta(
    bool active,
    const uint4& v,
    uint8_t* __restrict__ dst_base,
    int64_t b,
    int64_t sm_off,
    int64_t tags_off,
    int64_t var_off,
    uint32_t* __restrict__ cursor,
    int lane,
    int warp,
    uint8_t* __restrict__ sm_c3,    // 272 bytes per warp (16B aligned)
    uint8_t* __restrict__ sm_buf,   // 272 bytes per warp (16B aligned)
    uint32_t* __restrict__ sh_vw,   // kWarpsPerCta words
    uint32_t* __restrict__ sh_base) // kWarpsPerCta words
{
  uint32_t* const meta = reinterpret_cast<uint32_t*>(dst_base);
  uint8_t* const sm_base = dst_base + sm_off;
  uint8_t* const tags_base = dst_base + tags_off;
  uint32_t* const var_pool = reinterpret_cast<uint32_t*>(dst_base + var_off);

  int kind = 0;  // 0: skip/done, 1: COMP, 2: RAW_256
  int my_vw = 0;
  int M = 127;
  int zero_mode = 0;

  if (active) {
    if (__all_sync(0xFFFFFFFFu, (v.x | v.y | v.z | v.w) == 0u)) {
      if (lane == 0) meta[b] = 255u;  // ALL_ZERO_POS
    } else {
      uint32_t e[8];
      uint32_t sm0 = 0u, sm1 = 0u;
      uint32_t sum_e = 0u, cnt_nz = 0u, cnt_zero = 0u;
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
        } else if (ex == 0u) {
          cnt_zero += 1u;
        }
      }

      // Coalesced 8 B/lane = 256 B/warp store of sign+mantissa.
      reinterpret_cast<uint2*>(sm_base + b * 256)[lane] = make_uint2(sm0, sm1);

      const uint32_t tot_sum_e = __reduce_add_sync(0xFFFFFFFFu, sum_e);
      const uint32_t tot_nz = __reduce_add_sync(0xFFFFFFFFu, cnt_nz);
      const uint32_t tot_zero = __reduce_add_sync(0xFFFFFFFFu, cnt_zero);

      if (tot_nz > 0u) {
        M = static_cast<int>((10u * tot_sum_e + 9u * tot_nz) / (10u * tot_nz));
        if (M < 1) M = 1;
        if (M > 253) M = 253;
      }

      uint32_t cnt_m1 = 0u;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (static_cast<int>(e[i]) == M - 1) cnt_m1 += 1u;
      }
      const uint32_t tot_m1 = __reduce_add_sync(0xFFFFFFFFu, cnt_m1);
      zero_mode = (M > 1 && tot_zero > tot_m1) ? 1 : 0;

      uint16_t tag16 = 0u;
      uint8_t my_c3[8];
      uint8_t my_raws[8];
      int n_esc = 0;
      int n_raw = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int ex = static_cast<int>(e[i]);
        uint32_t tag;
        if (ex == M + 1) {
          tag = 0u;
        } else if (ex == M) {
          tag = 1u;
        } else if (ex == (zero_mode ? 0 : (M - 1))) {
          tag = 2u;
        } else {
          tag = 3u;
          uint8_t c3;
          if (ex == (zero_mode ? (M - 1) : 0)) {
            c3 = 0u;
          } else if (ex == M + 2 && M <= 252) {
            c3 = 1u;
          } else if (ex > 0 && ex < M - 1 && (M - ex) <= 6) {
            c3 = static_cast<uint8_t>(M - ex);  // 2..6
          } else {
            c3 = 7u;
            my_raws[n_raw++] = static_cast<uint8_t>(ex);
          }
          my_c3[n_esc++] = c3;
        }
        tag16 |= static_cast<uint16_t>(tag << (2 * i));
      }

      int esc_inc = n_esc, raw_inc = n_raw;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int a = __shfl_up_sync(0xFFFFFFFFu, esc_inc, off);
        const int r = __shfl_up_sync(0xFFFFFFFFu, raw_inc, off);
        if (lane >= off) {
          esc_inc += a;
          raw_inc += r;
        }
      }
      const int esc_off = esc_inc - n_esc;
      const int raw_off = raw_inc - n_raw;
      const int tot_esc = __shfl_sync(0xFFFFFFFFu, esc_inc, 31);
      const int tot_raw = __shfl_sync(0xFFFFFFFFu, raw_inc, 31);
      const int sub_bytes = (3 * tot_esc + 7) >> 3;
      const int var_bytes = sub_bytes + tot_raw;
      const int var_words = (var_bytes + 3) >> 2;

      if (var_words >= 48) {
        kind = 2;
        my_vw = 48;
#pragma unroll
        for (int i = 0; i < 8; ++i) sm_buf[lane * 8 + i] = static_cast<uint8_t>(e[i]);
        __syncwarp();
        const uint32_t* const sm_u32 = reinterpret_cast<const uint32_t*>(sm_buf);
        if (lane < 16) {
          reinterpret_cast<uint32_t*>(tags_base + b * 64)[lane] = sm_u32[lane];
        }
      } else {
        reinterpret_cast<uint16_t*>(tags_base + b * 64)[lane] = tag16;
        if (var_words == 0) {
          if (lane == 0) {
            meta[b] = static_cast<uint32_t>(M) | (static_cast<uint32_t>(zero_mode) << 8);
          }
        } else {
          kind = 1;
          my_vw = var_words;
          for (int j = 0; j < n_esc; ++j) sm_c3[esc_off + j] = my_c3[j];
          if (lane < 8 && (tot_esc + lane) < 264) sm_c3[tot_esc + lane] = 0u;
          __syncwarp();

          // Pack 8 x 3-bit subcodes -> 3 bytes in ONE parallel warp step!
          const int n_grp = (tot_esc + 7) >> 3;
          if (lane < n_grp) {
            const int base = lane * 8;
            const uint32_t v24 =
                static_cast<uint32_t>(sm_c3[base + 0]) |
                (static_cast<uint32_t>(sm_c3[base + 1]) << 3) |
                (static_cast<uint32_t>(sm_c3[base + 2]) << 6) |
                (static_cast<uint32_t>(sm_c3[base + 3]) << 9) |
                (static_cast<uint32_t>(sm_c3[base + 4]) << 12) |
                (static_cast<uint32_t>(sm_c3[base + 5]) << 15) |
                (static_cast<uint32_t>(sm_c3[base + 6]) << 18) |
                (static_cast<uint32_t>(sm_c3[base + 7]) << 21);
            const int dst_b = lane * 3;
            sm_buf[dst_b] = static_cast<uint8_t>(v24 & 0xFFu);
            if (dst_b + 1 < sub_bytes) sm_buf[dst_b + 1] = static_cast<uint8_t>((v24 >> 8) & 0xFFu);
            if (dst_b + 2 < sub_bytes) sm_buf[dst_b + 2] = static_cast<uint8_t>((v24 >> 16) & 0xFFu);
          }
          for (int j = 0; j < n_raw; ++j) sm_buf[sub_bytes + raw_off + j] = my_raws[j];
          if (lane < 4 && (var_bytes + lane) < (var_words << 2)) {
            sm_buf[var_bytes + lane] = 0u;
          }
        }
      }
    }
  }

  if (lane == 0) sh_vw[warp] = static_cast<uint32_t>(my_vw);
  __syncthreads();

  if (warp == 0) {
    uint32_t wv = (lane < kWarpsPerCta) ? sh_vw[lane] : 0u;
    uint32_t inc = wv;
#pragma unroll
    for (int off = 1; off < kWarpsPerCta; off <<= 1) {
      const uint32_t a = __shfl_up_sync(0xFFFFFFFFu, inc, off);
      if (lane >= off && lane < kWarpsPerCta) inc += a;
    }
    const uint32_t tot = __shfl_sync(0xFFFFFFFFu, inc, kWarpsPerCta - 1);
    uint32_t base = 0u;
    if (lane == 0 && tot > 0u) base = atomicAdd(cursor, tot);
    base = __shfl_sync(0xFFFFFFFFu, base, 0);
    if (lane < kWarpsPerCta) sh_base[lane] = base + (inc - wv);
  }
  __syncthreads();

  if (kind != 0) {
    const uint32_t vw = sh_base[warp];
    const uint32_t* const sm_u32 = reinterpret_cast<const uint32_t*>(sm_buf);
    if (kind == 2) {
      for (int w = lane; w < 48; w += 32) {
        var_pool[vw + w] = sm_u32[16 + w];
      }
      if (lane == 0) meta[b] = 255u | (1u << 8) | (vw << 9);
    } else {
      for (int w = lane; w < my_vw; w += 32) {
        var_pool[vw + w] = sm_u32[w];
      }
      if (lane == 0) {
        meta[b] = static_cast<uint32_t>(M) | (static_cast<uint32_t>(zero_mode) << 8) | (vw << 9);
      }
    }
    __syncwarp();
  }
}

__device__ __forceinline__ uint4 decode_block(
    const uint8_t* __restrict__ src_base,
    int64_t b,
    int64_t sm_off,
    int64_t tags_off,
    int64_t var_off,
    int lane,
    uint8_t* __restrict__ sm_buf) { // 272 bytes per warp (16B aligned)
  const uint32_t* const meta = reinterpret_cast<const uint32_t*>(src_base);
  const uint8_t* const sm_base = src_base + sm_off;
  const uint8_t* const tags_base = src_base + tags_off;
  const uint32_t* const var_pool = reinterpret_cast<const uint32_t*>(src_base + var_off);

  uint32_t md = 0u;
  if (lane == 0) md = meta[b];
  md = __shfl_sync(0xFFFFFFFFu, md, 0);

  const int M = static_cast<int>(md & 0xFFu);
  const int flag = static_cast<int>((md >> 8) & 1u);
  const uint32_t vw = md >> 9;

  if (M == 255 && flag == 0) {
    return make_uint4(0u, 0u, 0u, 0u);
  }

  const uint2 sm2 = reinterpret_cast<const uint2*>(sm_base + b * 256)[lane];

  if (M == 255 && flag == 1) {
    uint32_t* const sm_u32 = reinterpret_cast<uint32_t*>(sm_buf);
    if (lane < 16) {
      sm_u32[lane] = reinterpret_cast<const uint32_t*>(tags_base + b * 64)[lane];
    }
    for (int w = lane; w < 48; w += 32) {
      sm_u32[16 + w] = var_pool[vw + w];
    }
    __syncwarp();
    uint32_t o4[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t sb = (((i < 4) ? sm2.x : sm2.y) >> (8 * (i & 3))) & 0xFFu;
      const uint32_t ex = sm_buf[lane * 8 + i];
      const uint32_t h = ((sb & 0x80u) << 8) | (ex << 7) | (sb & 0x7Fu);
      o4[i >> 1] |= h << (16 * (i & 1));
    }
    __syncwarp();
    return make_uint4(o4[0], o4[1], o4[2], o4[3]);
  }

  const int zero_mode = flag;
  const uint16_t tag16 = reinterpret_cast<const uint16_t*>(tags_base + b * 64)[lane];

  int n_esc = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (((tag16 >> (2 * i)) & 3u) == 3u) ++n_esc;
  }
  int esc_inc = n_esc;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int a = __shfl_up_sync(0xFFFFFFFFu, esc_inc, off);
    if (lane >= off) esc_inc += a;
  }
  const int esc_off = esc_inc - n_esc;
  const int tot_esc = __shfl_sync(0xFFFFFFFFu, esc_inc, 31);
  const int sub_bytes = (3 * tot_esc + 7) >> 3;
  const int sub_words = (sub_bytes + 3) >> 2;

  uint32_t* const sm_u32 = reinterpret_cast<uint32_t*>(sm_buf);
  for (int w = lane; w < sub_words; w += 32) {
    sm_u32[w] = var_pool[vw + w];
  }
  __syncwarp();

  uint8_t dec_e[8];
  uint8_t raw_mask = 0u;
  int n_raw = 0;
  int ei = esc_off;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t tag = (tag16 >> (2 * i)) & 3u;
    if (tag == 0u) {
      dec_e[i] = static_cast<uint8_t>(M + 1);
    } else if (tag == 1u) {
      dec_e[i] = static_cast<uint8_t>(M);
    } else if (tag == 2u) {
      dec_e[i] = static_cast<uint8_t>(zero_mode ? 0 : (M - 1));
    } else {
      const int bit = ei * 3;
      const int bi = bit >> 3;
      const int sh = bit & 7;
      uint32_t pair = static_cast<uint32_t>(sm_buf[bi]);
      if (sh > 5) pair |= static_cast<uint32_t>(sm_buf[bi + 1]) << 8;
      const uint32_t c3 = (pair >> sh) & 7u;
      ++ei;
      if (c3 == 0u) {
        dec_e[i] = static_cast<uint8_t>(zero_mode ? (M - 1) : 0);
      } else if (c3 == 1u) {
        dec_e[i] = static_cast<uint8_t>(M + 2);
      } else if (c3 <= 6u) {
        dec_e[i] = static_cast<uint8_t>(M - static_cast<int>(c3));
      } else {
        dec_e[i] = 0u;
        raw_mask |= static_cast<uint8_t>(1u << i);
        ++n_raw;
      }
    }
  }
  __syncwarp();

  int raw_inc = n_raw;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int a = __shfl_up_sync(0xFFFFFFFFu, raw_inc, off);
    if (lane >= off) raw_inc += a;
  }
  const int raw_off = raw_inc - n_raw;
  const int tot_raw = __shfl_sync(0xFFFFFFFFu, raw_inc, 31);
  if (tot_raw > 0) {
    const int tot_words = (sub_bytes + tot_raw + 3) >> 2;
    for (int w = sub_words + lane; w < tot_words; w += 32) {
      sm_u32[w] = var_pool[vw + w];
    }
    __syncwarp();
    int ri = sub_bytes + raw_off;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if ((raw_mask >> i) & 1u) {
        dec_e[i] = sm_buf[ri++];
      }
    }
    __syncwarp();
  }

  uint32_t o4[4] = {0u, 0u, 0u, 0u};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t sb = (((i < 4) ? sm2.x : sm2.y) >> (8 * (i & 3))) & 0xFFu;
    const uint32_t ex = dec_e[i];
    const uint32_t h = ((sb & 0x80u) << 8) | (ex << 7) | (sb & 0x7Fu);
    o4[i >> 1] |= h << (16 * (i & 1));
  }
  return make_uint4(o4[0], o4[1], o4[2], o4[3]);
}

// ---------------------------------------------------------------------------
// Coalesced flag & transfer kernels
// ---------------------------------------------------------------------------
__global__ void set_flags_kernel(PtrList flag_ptrs, int n_peers, uint32_t epoch) {
  const int tid = threadIdx.x;
  if (tid < n_peers) {
    st_release_sys_u32(reinterpret_cast<uint32_t*>(flag_ptrs.p[tid]), epoch);
  }
}

__global__ void wait_flags_kernel(
    PtrList flag_ptrs,
    int n_peers,
    uint32_t epoch,
    int32_t* err_ptr,
    uint64_t timeout_ns,
    int32_t err_code,
    uint32_t* reset_cursor_ptr) {
  const int tid = threadIdx.x;
  if (tid == 0 && reset_cursor_ptr != nullptr) {
    *reset_cursor_ptr = 0u;
  }
  if (tid < n_peers) {
    const uint32_t* f = reinterpret_cast<const uint32_t*>(flag_ptrs.p[tid]);
    const uint64_t t0 = globaltimer_ns();
    int polls = 0;
    while (ld_acquire_sys_u32(f) < epoch) {
      if (globaltimer_ns() - t0 > timeout_ns) {
        atomicOr(err_ptr, err_code);
        break;
      }
      if (polls < 200) {
        ++polls;
      } else {
#if __CUDA_ARCH__ >= 700
        __nanosleep(64u);
#endif
      }
    }
  }
}

// Step 1 (compressed round_once): optionally signal peers our scratch is free
// (single-buffer mode only) + CTA-batched compress of our (world - 1) outgoing
// shards into local_tx[0 .. world-2].
__global__ void __launch_bounds__(kThreads)
compress_scatter_and_set_ready_kernel(
    const uint4* __restrict__ inp,
    PtrList tx_ptrs,
    PtrList ready_flags,
    uint32_t* __restrict__ cursors,
    int world,
    int rank,
    int use_xor,
    int set_ready,
    int64_t shard_packs,
    int64_t n_blocks,
    int64_t sm_off,
    int64_t tags_off,
    int64_t var_off,
    uint32_t epoch) {
  const int n_peers = world - 1;
  if (set_ready && blockIdx.x == 0 && threadIdx.x < n_peers) {
    st_release_sys_u32(reinterpret_cast<uint32_t*>(ready_flags.p[threadIdx.x]), epoch);
  }

  __shared__ __align__(16) uint8_t sh_c3[kWarpsPerCta][272];
  __shared__ __align__(16) uint8_t sh_buf[kWarpsPerCta][272];
  __shared__ uint32_t sh_vw[kWarpsPerCta];
  __shared__ uint32_t sh_base[kWarpsPerCta];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t n_groups = (n_blocks + kWarpsPerCta - 1) / kWarpsPerCta;
  const int64_t total_groups = static_cast<int64_t>(n_peers) * n_groups;

  for (int64_t tg = blockIdx.x; tg < total_groups; tg += gridDim.x) {
    const int peer_i = static_cast<int>(tg / n_groups);
    const int64_t g = tg - static_cast<int64_t>(peer_i) * n_groups;
    const int64_t b = g * kWarpsPerCta + warp;
    const bool active = b < n_blocks;
    const int q = peer_rank(world, rank, peer_i, use_xor);
    const int64_t pack_idx = b * 32 + lane;
    const uint4 v = (active && pack_idx < shard_packs)
                        ? inp[static_cast<int64_t>(q) * shard_packs + pack_idx]
                        : make_uint4(0u, 0u, 0u, 0u);
    encode_block_cta(active, v, tx_ptrs.p[peer_i], b, sm_off, tags_off, var_off,
                     &cursors[peer_i], lane, warp, sh_c3[warp], sh_buf[warp],
                     sh_vw, sh_base);
  }
}

// Step 4 / 8 (compressed): after back-to-back DMAs of dma_bytes, early-exit
// without __syncthreads on the 99.999% zero-overflow fast path; otherwise push
// only [dma_bytes .. total_bytes) via P2P before releasing each peer's flag.
__global__ void __launch_bounds__(256)
finish_sends_and_flags_kernel(
    PtrList tx_ptrs,
    PtrList dst_ptrs,
    PtrList flag_ptrs,
    uint32_t* __restrict__ cursors,
    int cursor_mode, // 0: per-block cursors[i] & reset; 1: shared cursors[shared_idx] no reset
    int shared_cursor_idx,
    int64_t var_off,
    int64_t dma_bytes,
    uint32_t epoch) {
  const int i = blockIdx.x;
  const int cidx = (cursor_mode == 0) ? i : shared_cursor_idx;
  const uint32_t vw = cursors[cidx];
  const int64_t total_bytes = (var_off + static_cast<int64_t>(vw) * 4 + 15) & ~15ll;

  if (total_bytes <= dma_bytes) {
    if (threadIdx.x == 0) {
      if (cursor_mode == 0) cursors[i] = 0u;
      st_release_sys_u32(reinterpret_cast<uint32_t*>(flag_ptrs.p[i]), epoch);
    }
    return;
  }

  const int64_t npacks = (total_bytes - dma_bytes) >> 4;
  const uint4* src = reinterpret_cast<const uint4*>(tx_ptrs.p[i] + dma_bytes);
  uint4* dst = reinterpret_cast<uint4*>(dst_ptrs.p[i] + dma_bytes);
  for (int64_t k = threadIdx.x; k < npacks; k += blockDim.x) {
    dst[k] = src[k];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    if (cursor_mode == 0) cursors[i] = 0u;
    st_release_sys_u32(reinterpret_cast<uint32_t*>(flag_ptrs.p[i]), epoch);
  }
}

// Step 6 (compressed round_once): decode peer shards, sum all `world` partials
// in exact FP32 rank order 0..world-1, round once to BF16 -> out[rank], and
// immediately CTA-batched re-compress into local_tx[0] without re-reading HBM!
template <int W>
__global__ void __launch_bounds__(kThreads)
decode_sum_and_recompress_kernel(
    const uint4* __restrict__ own_inp,
    uint4* __restrict__ own_out,
    PtrList src_slots, // indexed by rank s=0..W-1; nullptr for s==rank
    uint8_t* __restrict__ local_tx0,
    uint32_t* __restrict__ gather_cursor,
    int rank,
    int64_t shard_packs,
    int64_t n_blocks,
    int64_t sm_off,
    int64_t tags_off,
    int64_t var_off) {
  __shared__ __align__(16) uint8_t sh_c3[kWarpsPerCta][272];
  __shared__ __align__(16) uint8_t sh_buf[kWarpsPerCta][272];
  __shared__ uint32_t sh_vw[kWarpsPerCta];
  __shared__ uint32_t sh_base[kWarpsPerCta];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t n_groups = (n_blocks + kWarpsPerCta - 1) / kWarpsPerCta;

  for (int64_t g = blockIdx.x; g < n_groups; g += gridDim.x) {
    const int64_t b = g * kWarpsPerCta + warp;
    const bool active = b < n_blocks;
    uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
      const int64_t pack_idx = b * 32 + lane;
      const bool valid = pack_idx < shard_packs;
      float acc[8];
#pragma unroll
      for (int s = 0; s < W; ++s) {
        uint4 v;
        if (s == rank) {
          v = valid ? own_inp[pack_idx] : make_uint4(0u, 0u, 0u, 0u);
        } else {
          v = decode_block(src_slots.p[s], b, sm_off, tags_off, var_off, lane, sh_buf[warp]);
        }
        PackBF16 pk;
        pk.u = v;
        if (s == 0) {
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[e] = __bfloat162float(pk.h[e]);
        } else {
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[e] += __bfloat162float(pk.h[e]);
        }
      }
      PackBF16 red;
#pragma unroll
      for (int e = 0; e < 8; ++e) red.h[e] = __float2bfloat16(acc[e]);
      out_v = valid ? red.u : make_uint4(0u, 0u, 0u, 0u);
      if (valid) own_out[pack_idx] = out_v;
    }
    encode_block_cta(active, out_v, local_tx0, b, sm_off, tags_off, var_off,
                     gather_cursor, lane, warp, sh_c3[warp], sh_buf[warp],
                     sh_vw, sh_base);
  }
}

// Step 10 (compressed round_once): decode all (world - 1) received gather shards
// directly into `out` (zero extra DtoD copies!).
__global__ void __launch_bounds__(kThreads)
decode_gather_kernel(
    uint4* __restrict__ out,
    PtrList gather_slots, // indexed by peer_i = 0..world-2 for s = peer_rank(world, rank, peer_i, use_xor)
    int world,
    int rank,
    int use_xor,
    int64_t shard_packs,
    int64_t n_blocks,
    int64_t sm_off,
    int64_t tags_off,
    int64_t var_off) {
  __shared__ __align__(16) uint8_t sh_buf[kWarpsPerCta][272];

  const int n_peers = world - 1;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t gw = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp;
  const int64_t gw_stride = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
  const int64_t total_tasks = static_cast<int64_t>(n_peers) * n_blocks;

  for (int64_t t = gw; t < total_tasks; t += gw_stride) {
    const int peer_i = static_cast<int>(t / n_blocks);
    const int64_t b = t - static_cast<int64_t>(peer_i) * n_blocks;
    const int s = peer_rank(world, rank, peer_i, use_xor);
    const int64_t pack_idx = b * 32 + lane;
    const uint4 v = decode_block(gather_slots.p[peer_i], b, sm_off, tags_off, var_off,
                                 lane, sh_buf[warp]);
    if (pack_idx < shard_packs) {
      out[static_cast<int64_t>(s) * shard_packs + pack_idx] = v;
    }
  }
}

// ---------------------------------------------------------------------------
// Isolated compressed & raw P2P DMA all_gather kernels (direct dim-strided!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ int64_t ag_dst_pack(
    int64_t pack_idx, int64_t row_packs, int world, int s) {
  const int64_t o = pack_idx / row_packs;
  const int64_t rem = pack_idx - o * row_packs;
  return (o * static_cast<int64_t>(world) + static_cast<int64_t>(s)) * row_packs + rem;
}

__global__ void __launch_bounds__(kThreads)
compress_ag_and_set_ready_kernel(
    const uint4* __restrict__ inp,
    uint4* __restrict__ out,
    uint8_t* __restrict__ local_tx,
    PtrList ready_flags,
    uint32_t* __restrict__ ag_cursor,
    int world,
    int rank,
    int set_ready,
    int64_t shard_packs,
    int64_t row_packs,
    int64_t n_blocks,
    int64_t sm_off,
    int64_t tags_off,
    int64_t var_off,
    uint32_t epoch) {
  const int n_peers = world - 1;
  if (set_ready && blockIdx.x == 0 && threadIdx.x < n_peers) {
    st_release_sys_u32(reinterpret_cast<uint32_t*>(ready_flags.p[threadIdx.x]), epoch);
  }

  __shared__ __align__(16) uint8_t sh_c3[kWarpsPerCta][272];
  __shared__ __align__(16) uint8_t sh_buf[kWarpsPerCta][272];
  __shared__ uint32_t sh_vw[kWarpsPerCta];
  __shared__ uint32_t sh_base[kWarpsPerCta];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t n_groups = (n_blocks + kWarpsPerCta - 1) / kWarpsPerCta;

  for (int64_t g = blockIdx.x; g < n_groups; g += gridDim.x) {
    const int64_t b = g * kWarpsPerCta + warp;
    const bool active = b < n_blocks;
    const int64_t pack_idx = b * 32 + lane;
    const bool valid = active && (pack_idx < shard_packs);
    const uint4 v = valid ? inp[pack_idx] : make_uint4(0u, 0u, 0u, 0u);
    if (valid) {
      out[ag_dst_pack(pack_idx, row_packs, world, rank)] = v;
    }
    encode_block_cta(active, v, local_tx, b, sm_off, tags_off, var_off,
                     ag_cursor, lane, warp, sh_c3[warp], sh_buf[warp],
                     sh_vw, sh_base);
  }
}

__global__ void __launch_bounds__(kThreads)
decode_ag_kernel(
    uint4* __restrict__ out,
    PtrList recv_slots, // indexed by peer_i = 0..world-2 for s = peer_rank(world, rank, peer_i, use_xor)
    int world,
    int rank,
    int use_xor,
    int64_t shard_packs,
    int64_t row_packs,
    int64_t n_blocks,
    int64_t sm_off,
    int64_t tags_off,
    int64_t var_off) {
  __shared__ __align__(16) uint8_t sh_buf[kWarpsPerCta][272];

  const int n_peers = world - 1;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t gw = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp;
  const int64_t gw_stride = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;
  const int64_t total_tasks = static_cast<int64_t>(n_peers) * n_blocks;

  for (int64_t t = gw; t < total_tasks; t += gw_stride) {
    const int peer_i = static_cast<int>(t / n_blocks);
    const int64_t b = t - static_cast<int64_t>(peer_i) * n_blocks;
    const int s = peer_rank(world, rank, peer_i, use_xor);
    const int64_t pack_idx = b * 32 + lane;
    const uint4 v = decode_block(recv_slots.p[peer_i], b, sm_off, tags_off, var_off,
                                 lane, sh_buf[warp]);
    if (pack_idx < shard_packs) {
      out[ag_dst_pack(pack_idx, row_packs, world, s)] = v;
    }
  }
}

__global__ void __launch_bounds__(256)
copy_ag_raw_kernel(
    const uint4* __restrict__ inp,
    uint4* __restrict__ out,
    PtrList recv_slots, // indexed by peer_i = 0..world-2 for s = peer_rank(world, rank, peer_i, use_xor)
    int world,
    int rank,
    int use_xor,
    int64_t shard_packs,
    int64_t row_packs) {
  const int64_t total = static_cast<int64_t>(world) * shard_packs;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t t = tid; t < total; t += stride) {
    const int idx_s = static_cast<int>(t / shard_packs);
    const int64_t p = t - static_cast<int64_t>(idx_s) * shard_packs;
    const int s = (idx_s == 0) ? rank : peer_rank(world, rank, idx_s - 1, use_xor);
    const uint4 v = (idx_s == 0)
                        ? inp[p]
                        : reinterpret_cast<const uint4*>(recv_slots.p[idx_s - 1])[p];
    out[ag_dst_pack(p, row_packs, world, s)] = v;
  }
}

// ---------------------------------------------------------------------------
// Uncompressed coalesced-flag kernels (FP32 and tiny BF16 messages)
// ---------------------------------------------------------------------------
template <int W, bool IsBF16>
__global__ void __launch_bounds__(256)
sum_round_raw_kernel(
    uint4* __restrict__ own_out,
    PtrList parts, // indexed by s = 0..W-1
    int64_t shard_packs) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = tid; idx < shard_packs; idx += stride) {
    if constexpr (IsBF16) {
      float acc[8];
#pragma unroll
      for (int s = 0; s < W; ++s) {
        PackBF16 pk;
        pk.u = reinterpret_cast<const uint4*>(parts.p[s])[idx];
        if (s == 0) {
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[e] = __bfloat162float(pk.h[e]);
        } else {
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[e] += __bfloat162float(pk.h[e]);
        }
      }
      PackBF16 red;
#pragma unroll
      for (int e = 0; e < 8; ++e) red.h[e] = __float2bfloat16(acc[e]);
      own_out[idx] = red.u;
    } else {
      float acc[4];
#pragma unroll
      for (int s = 0; s < W; ++s) {
        PackF32 pk;
        pk.u = reinterpret_cast<const uint4*>(parts.p[s])[idx];
        if (s == 0) {
#pragma unroll
          for (int e = 0; e < 4; ++e) acc[e] = pk.f[e];
        } else {
#pragma unroll
          for (int e = 0; e < 4; ++e) acc[e] += pk.f[e];
        }
      }
      PackF32 red;
#pragma unroll
      for (int e = 0; e < 4; ++e) red.f[e] = acc[e];
      own_out[idx] = red.u;
    }
  }
}

__global__ void __launch_bounds__(256)
copy_gather_raw_kernel(
    uint4* __restrict__ out,
    PtrList gather_slots,
    int world,
    int rank,
    int use_xor,
    int64_t shard_packs) {
  const int n_peers = world - 1;
  const int64_t total = static_cast<int64_t>(n_peers) * shard_packs;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t t = tid; t < total; t += stride) {
    const int peer_i = static_cast<int>(t / shard_packs);
    const int64_t idx = t - static_cast<int64_t>(peer_i) * shard_packs;
    const int s = peer_rank(world, rank, peer_i, use_xor);
    out[static_cast<int64_t>(s) * shard_packs + idx] =
        reinterpret_cast<const uint4*>(gather_slots.p[peer_i])[idx];
  }
}

// ---------------------------------------------------------------------------
// Sub-chunked True-Ring (0->1->...->W-1->0) & 2-stream pipelined kernels
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(32)
wait_one_flag_kernel(
    const uint32_t* flag_ptr,
    uint32_t epoch,
    int32_t* err_ptr,
    uint64_t timeout_ns,
    int32_t err_code) {
  if (threadIdx.x == 0) {
    const uint64_t t0 = globaltimer_ns();
    int polls = 0;
    while (ld_acquire_sys_u32(flag_ptr) < epoch) {
      if (globaltimer_ns() - t0 > timeout_ns) {
        atomicOr(err_ptr, err_code);
        break;
      }
      if (polls < 200) {
        ++polls;
      } else {
#if __CUDA_ARCH__ >= 700
        __nanosleep(64u);
#endif
      }
    }
  }
}

__global__ void __launch_bounds__(kThreads)
compress_chunk_kernel(
    const uint4* __restrict__ src_inp,
    uint8_t* __restrict__ dst_tx,
    uint32_t* __restrict__ cursor,
    PtrList ready_flags,
    int n_ready,
    uint32_t epoch,
    int64_t chunk_packs,
    int64_t chunk_blocks,
    int64_t sm_off,
    int64_t tags_off,
    int64_t var_off) {
  if (n_ready > 0 && blockIdx.x == 0 && threadIdx.x < n_ready) {
    st_release_sys_u32(reinterpret_cast<uint32_t*>(ready_flags.p[threadIdx.x]), epoch);
  }

  __shared__ __align__(16) uint8_t sh_c3[kWarpsPerCta][272];
  __shared__ __align__(16) uint8_t sh_buf[kWarpsPerCta][272];
  __shared__ uint32_t sh_vw[kWarpsPerCta];
  __shared__ uint32_t sh_base[kWarpsPerCta];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t n_groups = (chunk_blocks + kWarpsPerCta - 1) / kWarpsPerCta;

  for (int64_t g = blockIdx.x; g < n_groups; g += gridDim.x) {
    const int64_t b = g * kWarpsPerCta + warp;
    const bool active = b < chunk_blocks;
    const int64_t pack_idx = b * 32 + lane;
    const uint4 v = (active && pack_idx < chunk_packs)
                        ? src_inp[pack_idx]
                        : make_uint4(0u, 0u, 0u, 0u);
    encode_block_cta(active, v, dst_tx, b, sm_off, tags_off, var_off,
                     cursor, lane, warp, sh_c3[warp], sh_buf[warp],
                     sh_vw, sh_base);
  }
}

// Push rare overflow tail past dma_bytes, record exact var_words into
// dst_flag[1] (for downstream AG forwarding), reset local cursor if local,
// and release dst_flag[0] = epoch. Zero __syncthreads on the 99.999% fast path!
__global__ void __launch_bounds__(256)
finish_ring_hop_kernel(
    const uint8_t* __restrict__ tx_ptr,
    uint8_t* __restrict__ dst_ptr,
    uint32_t* __restrict__ dst_flag,
    uint32_t* __restrict__ cursor_ptr,
    const uint32_t* __restrict__ src_flag_ptr,
    int64_t var_off,
    int64_t dma_bytes,
    int64_t max_bytes,
    uint32_t epoch) {
  const uint32_t vw = (cursor_ptr != nullptr)
                          ? (*cursor_ptr)
                          : ld_relaxed_sys_u32(src_flag_ptr + 1);
  int64_t total_bytes = (var_off + static_cast<int64_t>(vw) * 4 + 15) & ~15ll;
  if (total_bytes > max_bytes) total_bytes = max_bytes;

  if (total_bytes <= dma_bytes) {
    if (threadIdx.x == 0) {
      if (cursor_ptr != nullptr) *cursor_ptr = 0u;
      st_relaxed_sys_u32(dst_flag + 1, vw);
      st_release_sys_u32(dst_flag, epoch);
    }
    return;
  }

  const int64_t npacks = (total_bytes - dma_bytes) >> 4;
  const uint4* src = reinterpret_cast<const uint4*>(tx_ptr + dma_bytes);
  uint4* dst = reinterpret_cast<uint4*>(dst_ptr + dma_bytes);
  const bool from_peer = (src_flag_ptr != nullptr);
  for (int64_t k = threadIdx.x; k < npacks; k += blockDim.x) {
    dst[k] = from_peer ? __ldcg(src + k) : src[k];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    if (cursor_ptr != nullptr) *cursor_ptr = 0u;
    st_relaxed_sys_u32(dst_flag + 1, vw);
    st_release_sys_u32(dst_flag, epoch);
  }
}

// True-Ring Reduce-Scatter step: decode incoming compressed chunk from prev
// rank, add local shard chunk in FP32 and round to BF16 (matching NCCL ring
// / emulate() bit-for-bit), optionally store final_out on the last RS hop,
// and CTA-batched re-compress into dst_tx without re-reading HBM!
__global__ void __launch_bounds__(kThreads)
decode_add_recompress_chunk_kernel(
    const uint4* __restrict__ local_inp,
    uint4* __restrict__ final_out,  // nullptr except on final RS hop
    const uint8_t* __restrict__ recv_slot,
    uint8_t* __restrict__ dst_tx,
    uint32_t* __restrict__ dst_cursor,
    int64_t chunk_packs,
    int64_t chunk_blocks,
    int64_t sm_off,
    int64_t tags_off,
    int64_t var_off) {
  __shared__ __align__(16) uint8_t sh_c3[kWarpsPerCta][272];
  __shared__ __align__(16) uint8_t sh_buf[kWarpsPerCta][272];
  __shared__ uint32_t sh_vw[kWarpsPerCta];
  __shared__ uint32_t sh_base[kWarpsPerCta];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t n_groups = (chunk_blocks + kWarpsPerCta - 1) / kWarpsPerCta;

  for (int64_t g = blockIdx.x; g < n_groups; g += gridDim.x) {
    const int64_t b = g * kWarpsPerCta + warp;
    const bool active = b < chunk_blocks;
    uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
      const int64_t pack_idx = b * 32 + lane;
      const bool valid = pack_idx < chunk_packs;
      const uint4 prev_v = decode_block(recv_slot, b, sm_off, tags_off, var_off,
                                        lane, sh_buf[warp]);
      const uint4 loc_v = valid ? local_inp[pack_idx] : make_uint4(0u, 0u, 0u, 0u);
      PackBF16 p_loc, p_prv, red;
      p_loc.u = loc_v;
      p_prv.u = prev_v;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        red.h[e] = __float2bfloat16(__bfloat162float(p_loc.h[e]) + __bfloat162float(p_prv.h[e]));
      }
      out_v = valid ? red.u : make_uint4(0u, 0u, 0u, 0u);
      if (final_out != nullptr && valid) {
        final_out[pack_idx] = out_v;
      }
    }
    encode_block_cta(active, out_v, dst_tx, b, sm_off, tags_off, var_off,
                     dst_cursor, lane, warp, sh_c3[warp], sh_buf[warp],
                     sh_vw, sh_base);
  }
}

// True-Ring All-Gather decode: decode one received compressed chunk directly
// into out (runs concurrently with forwarding DMA on caller stream!).
__global__ void __launch_bounds__(kThreads)
decode_ag_chunk_kernel(
    uint4* __restrict__ dst_out,
    const uint8_t* __restrict__ recv_slot,
    int64_t chunk_packs,
    int64_t chunk_blocks,
    int64_t sm_off,
    int64_t tags_off,
    int64_t var_off) {
  __shared__ __align__(16) uint8_t sh_buf[kWarpsPerCta][272];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t gw = static_cast<int64_t>(blockIdx.x) * kWarpsPerCta + warp;
  const int64_t gw_stride = static_cast<int64_t>(gridDim.x) * kWarpsPerCta;

  for (int64_t b = gw; b < chunk_blocks; b += gw_stride) {
    const int64_t pack_idx = b * 32 + lane;
    const uint4 v = decode_block(recv_slot, b, sm_off, tags_off, var_off,
                                 lane, sh_buf[warp]);
    if (pack_idx < chunk_packs) {
      dst_out[pack_idx] = v;
    }
  }
}

}  // namespace cering

static inline int slot_index(int world, int sender, int receiver) {
  return ((sender - receiver) % world + world) % world - 1;
}

#define DISPATCH_W_DECODE_SUM(W)                                              \
  cering::decode_sum_and_recompress_kernel<W><<<sum_grid, cering::kThreads, 0, stream>>>( \
      reinterpret_cast<const uint4*>(inp_ptr + static_cast<int64_t>(rank) * shard_bytes), \
      reinterpret_cast<uint4*>(out_ptr + static_cast<int64_t>(rank) * shard_bytes),       \
      src_slots, local_tx_ptr, cursors_ptr + (W - 1),                         \
      static_cast<int>(rank), shard_packs, n_blocks, sm_off, tags_off, var_off)

#define DISPATCH_W_RAW_SUM(W, IS_BF16)                                        \
  cering::sum_round_raw_kernel<W, IS_BF16><<<raw_grid, 256, 0, stream>>>(     \
      reinterpret_cast<uint4*>(out_ptr + static_cast<int64_t>(rank) * shard_bytes), \
      parts, shard_packs)

void round_once_compressed(
    at::Tensor inp,
    at::Tensor out,
    std::vector<int64_t> scratch,
    std::vector<int64_t> flags,
    at::Tensor local_tx,
    at::Tensor var_cursors,
    at::Tensor error_buf,
    int64_t world,
    int64_t rank,
    int64_t epoch,
    int64_t slot_bytes,
    int64_t dma_bytes,
    int64_t timeout_ns,
    int64_t err_code,
    int64_t use_ready_wait,
    int64_t use_xor) {
  TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inputs must be CUDA");
  TORCH_CHECK(inp.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16);
  TORCH_CHECK(world >= 2 && world <= cering::kMaxWorld, "world out of range");
  TORCH_CHECK(var_cursors.is_cuda() && var_cursors.numel() >= world);

  const int n_peers = static_cast<int>(world - 1);
  const int xor_flag = use_xor ? 1 : 0;
  const int ready_flag = use_ready_wait ? 1 : 0;
  const int64_t shard_numel = inp.numel() / world;
  const int64_t shard_bytes = shard_numel * 2;
  const int64_t shard_packs = shard_bytes >> 4;
  const int64_t n_blocks = (shard_numel + 255) / 256;
  const int64_t sm_off = ((4 * n_blocks) + 15) & ~15ll;
  const int64_t tags_off = sm_off + 256 * n_blocks;
  const int64_t var_off = tags_off + 64 * n_blocks;

  TORCH_CHECK(dma_bytes >= var_off && (dma_bytes & 15) == 0, "bad dma_bytes");
  TORCH_CHECK(var_off + 192 * n_blocks <= slot_bytes, "slot_bytes too small for compressed shard");

  const uint8_t* inp_ptr = reinterpret_cast<const uint8_t*>(inp.data_ptr());
  uint8_t* out_ptr = reinterpret_cast<uint8_t*>(out.data_ptr());
  uint8_t* local_tx_ptr = reinterpret_cast<uint8_t*>(local_tx.data_ptr());
  uint32_t* cursors_ptr = reinterpret_cast<uint32_t*>(var_cursors.data_ptr());
  int32_t* err_ptr = reinterpret_cast<int32_t*>(error_buf.data_ptr());
  const uint32_t ep = static_cast<uint32_t>(epoch);
  auto stream = at::cuda::getCurrentCUDAStream();

  const int64_t ready0 = (2 * (world - 1) + 1) * 128;
  const int64_t gather_base = world - 1;

  cering::PtrList tx_ptrs{}, ready_set_ptrs{}, ready_wait_ptrs{};
  cering::PtrList scatter_dst_ptrs{}, scatter_set_ptrs{}, scatter_wait_ptrs{};
  cering::PtrList gather_tx_ptrs{}, gather_dst_ptrs{}, gather_set_ptrs{}, gather_wait_ptrs{};
  cering::PtrList gather_recv_slots{}, src_slots{};

  for (int i = 0; i < n_peers; ++i) {
    const int q = cering::peer_rank(static_cast<int>(world), static_cast<int>(rank), i, xor_flag);
    const int k_send = slot_index(world, rank, q);
    const int k_recv = slot_index(world, q, rank);

    tx_ptrs.p[i] = local_tx_ptr + static_cast<int64_t>(i) * slot_bytes;
    ready_set_ptrs.p[i] = reinterpret_cast<uint8_t*>(flags[q] + ready0 + k_recv * 128);
    ready_wait_ptrs.p[i] = reinterpret_cast<uint8_t*>(flags[rank] + ready0 + k_send * 128);

    scatter_dst_ptrs.p[i] = reinterpret_cast<uint8_t*>(scratch[q] + k_send * slot_bytes);
    scatter_set_ptrs.p[i] = reinterpret_cast<uint8_t*>(flags[q] + k_send * 128);
    scatter_wait_ptrs.p[i] = reinterpret_cast<uint8_t*>(flags[rank] + k_recv * 128);

    gather_tx_ptrs.p[i] = local_tx_ptr;
    gather_dst_ptrs.p[i] = reinterpret_cast<uint8_t*>(scratch[q] + (gather_base + k_send) * slot_bytes);
    gather_set_ptrs.p[i] = reinterpret_cast<uint8_t*>(flags[q] + (gather_base + k_send) * 128);
    gather_wait_ptrs.p[i] = reinterpret_cast<uint8_t*>(flags[rank] + (gather_base + k_recv) * 128);
    gather_recv_slots.p[i] = reinterpret_cast<uint8_t*>(scratch[rank] + (gather_base + k_recv) * slot_bytes);
  }
  for (int s = 0; s < world; ++s) {
    if (s == rank) {
      src_slots.p[s] = nullptr;
    } else {
      const int k_recv = slot_index(world, s, rank);
      src_slots.p[s] = reinterpret_cast<uint8_t*>(scratch[rank] + k_recv * slot_bytes);
    }
  }

  // 1. CTA-batched compress of outgoing shards (and ready signal only in single-buffer mode).
  const int64_t n_groups = (n_blocks + cering::kWarpsPerCta - 1) / cering::kWarpsPerCta;
  const int comp_grid = static_cast<int>(std::min<int64_t>(
      128, std::max<int64_t>(1, static_cast<int64_t>(n_peers) * n_groups)));
  cering::compress_scatter_and_set_ready_kernel<<<comp_grid, cering::kThreads, 0, stream>>>(
      reinterpret_cast<const uint4*>(inp_ptr), tx_ptrs, ready_set_ptrs, cursors_ptr,
      static_cast<int>(world), static_cast<int>(rank), xor_flag, ready_flag,
      shard_packs, n_blocks, sm_off, tags_off, var_off, ep);

  // 2. Single-buffer mode only: wait for peers' ready flags. Eliminated under double-buffering!
  if (ready_flag) {
    cering::wait_flags_kernel<<<1, 32, 0, stream>>>(
        ready_wait_ptrs, n_peers, ep, err_ptr, static_cast<uint64_t>(timeout_ns),
        static_cast<int32_t>(err_code), nullptr);
  }

  // 3. Back-to-back P2P DMAs (zero SM bubbles between copies!).
  for (int i = 0; i < n_peers; ++i) {
    CUDA_CHECK(cudaMemcpyAsync(scatter_dst_ptrs.p[i], tx_ptrs.p[i],
                               static_cast<size_t>(dma_bytes), cudaMemcpyDefault, stream));
  }

  // 4. Push rare overflow tails + release all scatter flags + reset scatter cursors.
  cering::finish_sends_and_flags_kernel<<<n_peers, 256, 0, stream>>>(
      tx_ptrs, scatter_dst_ptrs, scatter_set_ptrs, cursors_ptr,
      0, 0, var_off, dma_bytes, ep);

  // 5. Wait for all peers' scatter flags.
  cering::wait_flags_kernel<<<1, 32, 0, stream>>>(
      scatter_wait_ptrs, n_peers, ep, err_ptr, static_cast<uint64_t>(timeout_ns),
      static_cast<int32_t>(err_code), nullptr);

  // 6. Decode peer shards, exact FP32 rank-order sum, write out[rank], re-compress to local_tx[0].
  const int sum_grid = static_cast<int>(std::min<int64_t>(128, std::max<int64_t>(1, n_groups)));
  switch (world) {
    case 2: DISPATCH_W_DECODE_SUM(2); break;
    case 3: DISPATCH_W_DECODE_SUM(3); break;
    case 4: DISPATCH_W_DECODE_SUM(4); break;
    case 5: DISPATCH_W_DECODE_SUM(5); break;
    case 6: DISPATCH_W_DECODE_SUM(6); break;
    case 7: DISPATCH_W_DECODE_SUM(7); break;
    case 8: DISPATCH_W_DECODE_SUM(8); break;
    default: TORCH_CHECK(false, "unsupported world ", world);
  }

  // 7. Back-to-back P2P gather DMAs.
  for (int i = 0; i < n_peers; ++i) {
    CUDA_CHECK(cudaMemcpyAsync(gather_dst_ptrs.p[i], local_tx_ptr,
                               static_cast<size_t>(dma_bytes), cudaMemcpyDefault, stream));
  }

  // 8. Push rare gather overflow tails + release all gather flags.
  cering::finish_sends_and_flags_kernel<<<n_peers, 256, 0, stream>>>(
      gather_tx_ptrs, gather_dst_ptrs, gather_set_ptrs, cursors_ptr,
      1, n_peers, var_off, dma_bytes, ep);

  // 9. Wait for all peers' gather flags + reset shared gather cursor.
  cering::wait_flags_kernel<<<1, 32, 0, stream>>>(
      gather_wait_ptrs, n_peers, ep, err_ptr, static_cast<uint64_t>(timeout_ns),
      static_cast<int32_t>(err_code), cursors_ptr + n_peers);

  // 10. Decode all received gather shards directly into out (zero extra DtoD copies!).
  const int dec_grid = static_cast<int>(std::min<int64_t>(
      128, std::max<int64_t>(1, (static_cast<int64_t>(n_peers) * n_blocks + cering::kWarpsPerCta - 1) / cering::kWarpsPerCta)));
  cering::decode_gather_kernel<<<dec_grid, cering::kThreads, 0, stream>>>(
      reinterpret_cast<uint4*>(out_ptr), gather_recv_slots,
      static_cast<int>(world), static_cast<int>(rank), xor_flag, shard_packs, n_blocks,
      sm_off, tags_off, var_off);

  CUDA_CHECK(cudaGetLastError());
}

void round_once_raw(
    at::Tensor inp,
    at::Tensor out,
    std::vector<int64_t> scratch,
    std::vector<int64_t> flags,
    at::Tensor error_buf,
    int64_t world,
    int64_t rank,
    int64_t epoch,
    int64_t slot_bytes,
    int64_t timeout_ns,
    int64_t err_code,
    int64_t use_ready_wait,
    int64_t use_xor) {
  TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inputs must be CUDA");
  TORCH_CHECK(inp.scalar_type() == at::kBFloat16 || inp.scalar_type() == at::kFloat);
  TORCH_CHECK(world >= 2 && world <= cering::kMaxWorld, "world out of range");

  const int n_peers = static_cast<int>(world - 1);
  const int xor_flag = use_xor ? 1 : 0;
  const int ready_flag = use_ready_wait ? 1 : 0;
  const int64_t elem_size = inp.element_size();
  const int64_t shard_numel = inp.numel() / world;
  const int64_t shard_bytes = shard_numel * elem_size;
  const int64_t shard_packs = shard_bytes >> 4;
  const bool is_bf16 = (inp.scalar_type() == at::kBFloat16);

  const uint8_t* inp_ptr = reinterpret_cast<const uint8_t*>(inp.data_ptr());
  uint8_t* out_ptr = reinterpret_cast<uint8_t*>(out.data_ptr());
  int32_t* err_ptr = reinterpret_cast<int32_t*>(error_buf.data_ptr());
  const uint32_t ep = static_cast<uint32_t>(epoch);
  auto stream = at::cuda::getCurrentCUDAStream();

  const int64_t ready0 = (2 * (world - 1) + 1) * 128;
  const int64_t gather_base = world - 1;

  cering::PtrList ready_set_ptrs{}, ready_wait_ptrs{};
  cering::PtrList scatter_set_ptrs{}, scatter_wait_ptrs{};
  cering::PtrList gather_set_ptrs{}, gather_wait_ptrs{}, gather_recv_slots{};
  cering::PtrList parts{};

  for (int i = 0; i < n_peers; ++i) {
    const int q = cering::peer_rank(static_cast<int>(world), static_cast<int>(rank), i, xor_flag);
    const int k_send = slot_index(world, rank, q);
    const int k_recv = slot_index(world, q, rank);
    ready_set_ptrs.p[i] = reinterpret_cast<uint8_t*>(flags[q] + ready0 + k_recv * 128);
    ready_wait_ptrs.p[i] = reinterpret_cast<uint8_t*>(flags[rank] + ready0 + k_send * 128);
    scatter_set_ptrs.p[i] = reinterpret_cast<uint8_t*>(flags[q] + k_send * 128);
    scatter_wait_ptrs.p[i] = reinterpret_cast<uint8_t*>(flags[rank] + k_recv * 128);
    gather_set_ptrs.p[i] = reinterpret_cast<uint8_t*>(flags[q] + (gather_base + k_send) * 128);
    gather_wait_ptrs.p[i] = reinterpret_cast<uint8_t*>(flags[rank] + (gather_base + k_recv) * 128);
    gather_recv_slots.p[i] = reinterpret_cast<uint8_t*>(scratch[rank] + (gather_base + k_recv) * slot_bytes);
  }
  for (int s = 0; s < world; ++s) {
    if (s == rank) {
      parts.p[s] = const_cast<uint8_t*>(inp_ptr + static_cast<int64_t>(rank) * shard_bytes);
    } else {
      const int k_recv = slot_index(world, s, rank);
      parts.p[s] = reinterpret_cast<uint8_t*>(scratch[rank] + k_recv * slot_bytes);
    }
  }

  if (ready_flag) {
    cering::set_flags_kernel<<<1, 32, 0, stream>>>(ready_set_ptrs, n_peers, ep);
    cering::wait_flags_kernel<<<1, 32, 0, stream>>>(
        ready_wait_ptrs, n_peers, ep, err_ptr, static_cast<uint64_t>(timeout_ns),
        static_cast<int32_t>(err_code), nullptr);
  }

  for (int i = 0; i < n_peers; ++i) {
    const int q = cering::peer_rank(static_cast<int>(world), static_cast<int>(rank), i, xor_flag);
    const int k_send = slot_index(world, rank, q);
    CUDA_CHECK(cudaMemcpyAsync(
        reinterpret_cast<void*>(scratch[q] + k_send * slot_bytes),
        inp_ptr + static_cast<int64_t>(q) * shard_bytes,
        static_cast<size_t>(shard_bytes), cudaMemcpyDefault, stream));
  }
  cering::set_flags_kernel<<<1, 32, 0, stream>>>(scatter_set_ptrs, n_peers, ep);
  cering::wait_flags_kernel<<<1, 32, 0, stream>>>(
      scatter_wait_ptrs, n_peers, ep, err_ptr, static_cast<uint64_t>(timeout_ns),
      static_cast<int32_t>(err_code), nullptr);

  const int raw_grid = static_cast<int>(std::min<int64_t>(
      256, std::max<int64_t>(1, (shard_packs + 255) / 256)));
  if (is_bf16) {
    switch (world) {
      case 2: DISPATCH_W_RAW_SUM(2, true); break;
      case 3: DISPATCH_W_RAW_SUM(3, true); break;
      case 4: DISPATCH_W_RAW_SUM(4, true); break;
      case 5: DISPATCH_W_RAW_SUM(5, true); break;
      case 6: DISPATCH_W_RAW_SUM(6, true); break;
      case 7: DISPATCH_W_RAW_SUM(7, true); break;
      case 8: DISPATCH_W_RAW_SUM(8, true); break;
      default: TORCH_CHECK(false, "unsupported world ", world);
    }
  } else {
    switch (world) {
      case 2: DISPATCH_W_RAW_SUM(2, false); break;
      case 3: DISPATCH_W_RAW_SUM(3, false); break;
      case 4: DISPATCH_W_RAW_SUM(4, false); break;
      case 5: DISPATCH_W_RAW_SUM(5, false); break;
      case 6: DISPATCH_W_RAW_SUM(6, false); break;
      case 7: DISPATCH_W_RAW_SUM(7, false); break;
      case 8: DISPATCH_W_RAW_SUM(8, false); break;
      default: TORCH_CHECK(false, "unsupported world ", world);
    }
  }

  uint8_t* const mine = out_ptr + static_cast<int64_t>(rank) * shard_bytes;
  for (int i = 0; i < n_peers; ++i) {
    const int q = cering::peer_rank(static_cast<int>(world), static_cast<int>(rank), i, xor_flag);
    const int k_send = slot_index(world, rank, q);
    CUDA_CHECK(cudaMemcpyAsync(
        reinterpret_cast<void*>(scratch[q] + (gather_base + k_send) * slot_bytes),
        mine, static_cast<size_t>(shard_bytes), cudaMemcpyDefault, stream));
  }
  cering::set_flags_kernel<<<1, 32, 0, stream>>>(gather_set_ptrs, n_peers, ep);
  cering::wait_flags_kernel<<<1, 32, 0, stream>>>(
      gather_wait_ptrs, n_peers, ep, err_ptr, static_cast<uint64_t>(timeout_ns),
      static_cast<int32_t>(err_code), nullptr);

  const int copy_grid = static_cast<int>(std::min<int64_t>(
      256, std::max<int64_t>(1, (static_cast<int64_t>(n_peers) * shard_packs + 255) / 256)));
  cering::copy_gather_raw_kernel<<<copy_grid, 256, 0, stream>>>(
      reinterpret_cast<uint4*>(out_ptr), gather_recv_slots,
      static_cast<int>(world), static_cast<int>(rank), xor_flag, shard_packs);

  CUDA_CHECK(cudaGetLastError());
}

void all_gather_compressed(
    at::Tensor inp,
    at::Tensor out,
    std::vector<int64_t> ag_scratch,
    std::vector<int64_t> ag_flags,
    at::Tensor ag_local_tx,
    at::Tensor ag_cursor,
    at::Tensor error_buf,
    int64_t world,
    int64_t rank,
    int64_t epoch,
    int64_t ag_slot_bytes,
    int64_t dma_bytes,
    int64_t row_bytes,
    int64_t timeout_ns,
    int64_t err_code,
    int64_t use_ready_wait,
    int64_t use_xor) {
  TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inputs must be CUDA");
  TORCH_CHECK(inp.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16);
  TORCH_CHECK(world >= 2 && world <= cering::kMaxWorld, "world out of range");
  TORCH_CHECK((row_bytes & 15) == 0 && row_bytes > 0, "bad row_bytes");

  const int n_peers = static_cast<int>(world - 1);
  const int xor_flag = use_xor ? 1 : 0;
  const int ready_flag = use_ready_wait ? 1 : 0;
  const int64_t shard_numel = inp.numel();
  const int64_t shard_bytes = shard_numel * 2;
  const int64_t shard_packs = shard_bytes >> 4;
  const int64_t row_packs = row_bytes >> 4;
  const int64_t n_blocks = (shard_numel + 255) / 256;
  const int64_t sm_off = ((4 * n_blocks) + 15) & ~15ll;
  const int64_t tags_off = sm_off + 256 * n_blocks;
  const int64_t var_off = tags_off + 64 * n_blocks;

  TORCH_CHECK(dma_bytes >= var_off && (dma_bytes & 15) == 0, "bad dma_bytes");
  TORCH_CHECK(var_off + 192 * n_blocks <= ag_slot_bytes, "ag_slot_bytes too small");

  const uint8_t* inp_ptr = reinterpret_cast<const uint8_t*>(inp.data_ptr());
  uint8_t* out_ptr = reinterpret_cast<uint8_t*>(out.data_ptr());
  uint8_t* local_tx_ptr = reinterpret_cast<uint8_t*>(ag_local_tx.data_ptr());
  uint32_t* cursor_ptr = reinterpret_cast<uint32_t*>(ag_cursor.data_ptr());
  int32_t* err_ptr = reinterpret_cast<int32_t*>(error_buf.data_ptr());
  const uint32_t ep = static_cast<uint32_t>(epoch);
  auto stream = at::cuda::getCurrentCUDAStream();

  // ag_flags layout: [0..n_peers-1] send flags, [n_peers..2*n_peers-1] ready flags.
  const int64_t ready0 = static_cast<int64_t>(n_peers) * 128;

  cering::PtrList ready_set_ptrs{}, ready_wait_ptrs{};
  cering::PtrList tx_ptrs{}, dst_ptrs{}, send_set_ptrs{}, send_wait_ptrs{}, recv_slots{};

  for (int i = 0; i < n_peers; ++i) {
    const int q = cering::peer_rank(static_cast<int>(world), static_cast<int>(rank), i, xor_flag);
    const int k_send = slot_index(world, rank, q);
    const int k_recv = slot_index(world, q, rank);

    ready_set_ptrs.p[i] = reinterpret_cast<uint8_t*>(ag_flags[q] + ready0 + k_recv * 128);
    ready_wait_ptrs.p[i] = reinterpret_cast<uint8_t*>(ag_flags[rank] + ready0 + k_send * 128);
    tx_ptrs.p[i] = local_tx_ptr;
    dst_ptrs.p[i] = reinterpret_cast<uint8_t*>(ag_scratch[q] + k_send * ag_slot_bytes);
    send_set_ptrs.p[i] = reinterpret_cast<uint8_t*>(ag_flags[q] + k_send * 128);
    send_wait_ptrs.p[i] = reinterpret_cast<uint8_t*>(ag_flags[rank] + k_recv * 128);
    recv_slots.p[i] = reinterpret_cast<uint8_t*>(ag_scratch[rank] + k_recv * ag_slot_bytes);
  }

  // 1. Copy own slice into out + CTA-batched compress inp -> ag_local_tx (ready signal if single-buf).
  const int64_t n_groups = (n_blocks + cering::kWarpsPerCta - 1) / cering::kWarpsPerCta;
  const int comp_grid = static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(1, n_groups)));
  cering::compress_ag_and_set_ready_kernel<<<comp_grid, cering::kThreads, 0, stream>>>(
      reinterpret_cast<const uint4*>(inp_ptr),
      reinterpret_cast<uint4*>(out_ptr),
      local_tx_ptr,
      ready_set_ptrs,
      cursor_ptr,
      static_cast<int>(world),
      static_cast<int>(rank),
      ready_flag,
      shard_packs,
      row_packs,
      n_blocks,
      sm_off,
      tags_off,
      var_off,
      ep);

  // 2. Single-buffer mode only: wait for peers' ready flags.
  if (ready_flag) {
    cering::wait_flags_kernel<<<1, 32, 0, stream>>>(
        ready_wait_ptrs, n_peers, ep, err_ptr, static_cast<uint64_t>(timeout_ns),
        static_cast<int32_t>(err_code), nullptr);
  }

  // 3. Back-to-back full-duplex P2P DMAs of the compressed local shard to all peers.
  for (int i = 0; i < n_peers; ++i) {
    CUDA_CHECK(cudaMemcpyAsync(dst_ptrs.p[i], local_tx_ptr,
                               static_cast<size_t>(dma_bytes), cudaMemcpyDefault, stream));
  }

  // 4. Push rare overflow tails + release all send flags.
  cering::finish_sends_and_flags_kernel<<<n_peers, 256, 0, stream>>>(
      tx_ptrs, dst_ptrs, send_set_ptrs, cursor_ptr,
      1, 0, var_off, dma_bytes, ep);

  // 5. Wait for all peers' send flags + reset ag_cursor.
  cering::wait_flags_kernel<<<1, 32, 0, stream>>>(
      send_wait_ptrs, n_peers, ep, err_ptr, static_cast<uint64_t>(timeout_ns),
      static_cast<int32_t>(err_code), cursor_ptr);

  // 6. Decode all (world - 1) peers' compressed shards directly into dim-strided out!
  const int dec_grid = static_cast<int>(std::min<int64_t>(
      128, std::max<int64_t>(1, (static_cast<int64_t>(n_peers) * n_blocks + cering::kWarpsPerCta - 1) / cering::kWarpsPerCta)));
  cering::decode_ag_kernel<<<dec_grid, cering::kThreads, 0, stream>>>(
      reinterpret_cast<uint4*>(out_ptr), recv_slots,
      static_cast<int>(world), static_cast<int>(rank), xor_flag,
      shard_packs, row_packs, n_blocks, sm_off, tags_off, var_off);

  CUDA_CHECK(cudaGetLastError());
}

void all_gather_raw(
    at::Tensor inp,
    at::Tensor out,
    std::vector<int64_t> ag_scratch,
    std::vector<int64_t> ag_flags,
    at::Tensor error_buf,
    int64_t world,
    int64_t rank,
    int64_t epoch,
    int64_t ag_slot_bytes,
    int64_t row_bytes,
    int64_t timeout_ns,
    int64_t err_code,
    int64_t use_ready_wait,
    int64_t use_xor) {
  TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inputs must be CUDA");
  TORCH_CHECK(world >= 2 && world <= cering::kMaxWorld, "world out of range");
  TORCH_CHECK((row_bytes & 15) == 0 && row_bytes > 0, "bad row_bytes");

  const int n_peers = static_cast<int>(world - 1);
  const int xor_flag = use_xor ? 1 : 0;
  const int ready_flag = use_ready_wait ? 1 : 0;
  const int64_t shard_bytes = inp.numel() * inp.element_size();
  const int64_t shard_packs = shard_bytes >> 4;
  const int64_t row_packs = row_bytes >> 4;
  const uint8_t* inp_ptr = reinterpret_cast<const uint8_t*>(inp.data_ptr());
  uint8_t* out_ptr = reinterpret_cast<uint8_t*>(out.data_ptr());
  int32_t* err_ptr = reinterpret_cast<int32_t*>(error_buf.data_ptr());
  const uint32_t ep = static_cast<uint32_t>(epoch);
  auto stream = at::cuda::getCurrentCUDAStream();

  const int64_t ready0 = static_cast<int64_t>(n_peers) * 128;
  cering::PtrList ready_set_ptrs{}, ready_wait_ptrs{};
  cering::PtrList send_set_ptrs{}, send_wait_ptrs{}, recv_slots{};

  for (int i = 0; i < n_peers; ++i) {
    const int q = cering::peer_rank(static_cast<int>(world), static_cast<int>(rank), i, xor_flag);
    const int k_send = slot_index(world, rank, q);
    const int k_recv = slot_index(world, q, rank);
    ready_set_ptrs.p[i] = reinterpret_cast<uint8_t*>(ag_flags[q] + ready0 + k_recv * 128);
    ready_wait_ptrs.p[i] = reinterpret_cast<uint8_t*>(ag_flags[rank] + ready0 + k_send * 128);
    send_set_ptrs.p[i] = reinterpret_cast<uint8_t*>(ag_flags[q] + k_send * 128);
    send_wait_ptrs.p[i] = reinterpret_cast<uint8_t*>(ag_flags[rank] + k_recv * 128);
    recv_slots.p[i] = reinterpret_cast<uint8_t*>(ag_scratch[rank] + k_recv * ag_slot_bytes);
  }

  if (ready_flag) {
    cering::set_flags_kernel<<<1, 32, 0, stream>>>(ready_set_ptrs, n_peers, ep);
    cering::wait_flags_kernel<<<1, 32, 0, stream>>>(
        ready_wait_ptrs, n_peers, ep, err_ptr, static_cast<uint64_t>(timeout_ns),
        static_cast<int32_t>(err_code), nullptr);
  }

  for (int i = 0; i < n_peers; ++i) {
    const int q = cering::peer_rank(static_cast<int>(world), static_cast<int>(rank), i, xor_flag);
    const int k_send = slot_index(world, rank, q);
    CUDA_CHECK(cudaMemcpyAsync(
        reinterpret_cast<void*>(ag_scratch[q] + k_send * ag_slot_bytes),
        inp_ptr, static_cast<size_t>(shard_bytes), cudaMemcpyDefault, stream));
  }
  cering::set_flags_kernel<<<1, 32, 0, stream>>>(send_set_ptrs, n_peers, ep);
  cering::wait_flags_kernel<<<1, 32, 0, stream>>>(
      send_wait_ptrs, n_peers, ep, err_ptr, static_cast<uint64_t>(timeout_ns),
      static_cast<int32_t>(err_code), nullptr);

  const int copy_grid = static_cast<int>(std::min<int64_t>(
      256, std::max<int64_t>(1, (static_cast<int64_t>(world) * shard_packs + 255) / 256)));
  cering::copy_ag_raw_kernel<<<copy_grid, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(inp_ptr),
      reinterpret_cast<uint4*>(out_ptr),
      recv_slots, static_cast<int>(world), static_cast<int>(rank), xor_flag,
      shard_packs, row_packs);

  CUDA_CHECK(cudaGetLastError());
}

void round_once_true_ring_compressed(
    at::Tensor inp,
    at::Tensor out,
    std::vector<int64_t> scratch,
    std::vector<int64_t> flags,
    at::Tensor local_tx,
    at::Tensor var_cursors,
    at::Tensor error_buf,
    int64_t world,
    int64_t rank,
    int64_t epoch,
    int64_t slot_bytes,
    int64_t dma_bytes0,
    int64_t dma_bytes1,
    int64_t n_chunks_req,
    int64_t timeout_ns,
    int64_t err_code,
    int64_t use_ready_wait) {
  TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inputs must be CUDA");
  TORCH_CHECK(inp.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16);
  TORCH_CHECK(world >= 2 && world <= cering::kMaxWorld, "world out of range");

  const int W = static_cast<int>(world);
  const int R = static_cast<int>(rank);
  const int nxt = (R + 1) % W;
  const int prv = (R + W - 1) % W;
  const int ready_flag = use_ready_wait ? 1 : 0;

  const int64_t shard_numel = inp.numel() / W;
  const int64_t shard_bytes = shard_numel * 2;
  const int64_t shard_packs = shard_bytes >> 4;
  const int64_t total_blocks = (shard_numel + 255) / 256;
  const int C = (n_chunks_req >= 2 && total_blocks >= 2) ? 2 : 1;

  TORCH_CHECK(local_tx.is_cuda() && local_tx.nbytes() >= 2 * slot_bytes,
              "local_tx too small for true_ring");
  TORCH_CHECK(var_cursors.is_cuda() && var_cursors.numel() >= W * C,
              "var_cursors too small for true_ring");

  int64_t c_blocks[cering::kMaxChunks]{};
  int64_t c_pack_off[cering::kMaxChunks]{};
  int64_t c_packs[cering::kMaxChunks]{};
  int64_t c_dma[cering::kMaxChunks]{};
  int64_t c_sm_off[cering::kMaxChunks]{};
  int64_t c_tags_off[cering::kMaxChunks]{};
  int64_t c_var_off[cering::kMaxChunks]{};
  int64_t c_max_bytes[cering::kMaxChunks]{};
  int c_grid[cering::kMaxChunks]{};

  int64_t chunk_slot_bytes = slot_bytes;
  if (C == 1) {
    c_blocks[0] = total_blocks;
    c_pack_off[0] = 0;
    c_packs[0] = shard_packs;
    c_dma[0] = dma_bytes0;
  } else {
    const int64_t b0 = total_blocks / 2;
    const int64_t b1 = total_blocks - b0;
    c_blocks[0] = b0;
    c_pack_off[0] = 0;
    c_packs[0] = b0 * 32;
    c_dma[0] = dma_bytes0;
    c_blocks[1] = b1;
    c_pack_off[1] = b0 * 32;
    c_packs[1] = shard_packs - b0 * 32;
    c_dma[1] = dma_bytes1;
    chunk_slot_bytes = (slot_bytes / 2) & ~255ll;
  }
  for (int c = 0; c < C; ++c) {
    c_sm_off[c] = ((4 * c_blocks[c]) + 15) & ~15ll;
    c_tags_off[c] = c_sm_off[c] + 256 * c_blocks[c];
    c_var_off[c] = c_tags_off[c] + 64 * c_blocks[c];
    c_max_bytes[c] = (c_var_off[c] + 192 * c_blocks[c] + 15) & ~15ll;
    TORCH_CHECK(c_dma[c] >= c_var_off[c] && (c_dma[c] & 15) == 0, "bad chunk dma_bytes");
    TORCH_CHECK(c_max_bytes[c] <= chunk_slot_bytes, "chunk_slot_bytes too small");
    const int64_t n_groups = (c_blocks[c] + cering::kWarpsPerCta - 1) / cering::kWarpsPerCta;
    c_grid[c] = static_cast<int>(std::min<int64_t>(64, std::max<int64_t>(1, n_groups)));
  }

  const uint8_t* inp_ptr = reinterpret_cast<const uint8_t*>(inp.data_ptr());
  uint8_t* out_ptr = reinterpret_cast<uint8_t*>(out.data_ptr());
  uint8_t* local_tx_ptr = reinterpret_cast<uint8_t*>(local_tx.data_ptr());
  uint32_t* cursors_ptr = reinterpret_cast<uint32_t*>(var_cursors.data_ptr());
  int32_t* err_ptr = reinterpret_cast<int32_t*>(error_buf.data_ptr());
  const uint32_t ep = static_cast<uint32_t>(epoch);
  const uint64_t t_ns = static_cast<uint64_t>(timeout_ns);
  const int32_t e_code = static_cast<int32_t>(err_code);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  cering::RingPipeState& st = cering::get_pipe_state(inp.get_device());
  cudaStream_t codec_stream = st.codec_stream;

  auto tx_buf = [&](int bank, int c) -> uint8_t* {
    return local_tx_ptr + static_cast<int64_t>(bank) * slot_bytes +
           static_cast<int64_t>(c) * chunk_slot_bytes;
  };
  auto nxt_slot = [&](int h, int c) -> uint8_t* {
    return reinterpret_cast<uint8_t*>(scratch[nxt] + static_cast<int64_t>(h) * slot_bytes +
                                      static_cast<int64_t>(c) * chunk_slot_bytes);
  };
  auto my_slot = [&](int h, int c) -> uint8_t* {
    return reinterpret_cast<uint8_t*>(scratch[R] + static_cast<int64_t>(h) * slot_bytes +
                                      static_cast<int64_t>(c) * chunk_slot_bytes);
  };
  auto nxt_flag = [&](int h, int c) -> uint32_t* {
    return reinterpret_cast<uint32_t*>(flags[nxt] + static_cast<int64_t>(h * C + c) * 128);
  };
  auto my_flag = [&](int h, int c) -> uint32_t* {
    return reinterpret_cast<uint32_t*>(flags[R] + static_cast<int64_t>(h * C + c) * 128);
  };

  // Sync codec_stream with caller stream so inp is visible to codec_stream.
  CUDA_CHECK(cudaEventRecord(st.ev_start, stream));
  CUDA_CHECK(cudaStreamWaitEvent(codec_stream, st.ev_start, 0));

  // Single-buffer mode: wait for nxt ready flag on stream (overlapped with hop 0 compress!).
  cering::PtrList ready_list{};
  const int64_t ready_off = static_cast<int64_t>(4 * (W - 1)) * 128;
  ready_list.p[0] = reinterpret_cast<uint8_t*>(flags[prv] + ready_off);
  if (ready_flag) {
    const uint32_t* my_ready_flag = reinterpret_cast<const uint32_t*>(flags[R] + ready_off);
    cering::wait_one_flag_kernel<<<1, 32, 0, stream>>>(my_ready_flag, ep, err_ptr, t_ns, e_code);
  }

  // Hop 0: compress own initial shard R into TX bank 0 on codec_stream, DMA on stream.
  for (int c = 0; c < C; ++c) {
    const uint4* src_p = reinterpret_cast<const uint4*>(
        inp_ptr + static_cast<int64_t>(R) * shard_bytes + c_pack_off[c] * 16);
    uint8_t* dst_t = tx_buf(0, c);
    cering::compress_chunk_kernel<<<c_grid[c], cering::kThreads, 0, codec_stream>>>(
        src_p, dst_t, cursors_ptr + c, ready_list, (ready_flag && c == 0) ? 1 : 0, ep,
        c_packs[c], c_blocks[c], c_sm_off[c], c_tags_off[c], c_var_off[c]);
    CUDA_CHECK(cudaEventRecord(st.ev_tx[c], codec_stream));

    CUDA_CHECK(cudaStreamWaitEvent(stream, st.ev_tx[c], 0));
    uint8_t* d_slot = nxt_slot(0, c);
    CUDA_CHECK(cudaMemcpyAsync(d_slot, dst_t, static_cast<size_t>(c_dma[c]),
                               cudaMemcpyDefault, stream));
    cering::finish_ring_hop_kernel<<<1, 256, 0, stream>>>(
        dst_t, d_slot, nxt_flag(0, c), cursors_ptr + c, nullptr,
        c_var_off[c], c_dma[c], c_max_bytes[c], ep);
    if (W >= 3) {
      CUDA_CHECK(cudaEventRecord(st.ev_dma_done[c], stream));
    }
  }

  // Reduce-Scatter hops h = 0..W-2 -> produce next send nh = h + 1 (1..W-1).
  // When h == W-2, nh == W-1 is the first All-Gather send (final reduced shard (R+1)%W).
  for (int h = 0; h < W - 1; ++h) {
    const int nh = h + 1;
    const int recv_shard = (R - h - 1 + W) % W;
    const int tx_bank = nh & 1;
    const bool is_final_rs = (h == W - 2);

    for (int c = 0; c < C; ++c) {
      cering::wait_one_flag_kernel<<<1, 32, 0, codec_stream>>>(
          my_flag(h, c), ep, err_ptr, t_ns, e_code);
      if (nh >= 2) {
        CUDA_CHECK(cudaStreamWaitEvent(codec_stream, st.ev_dma_done[(nh - 2) * C + c], 0));
      }
      const uint4* loc_p = reinterpret_cast<const uint4*>(
          inp_ptr + static_cast<int64_t>(recv_shard) * shard_bytes + c_pack_off[c] * 16);
      uint4* fin_p = is_final_rs
                         ? reinterpret_cast<uint4*>(
                               out_ptr + static_cast<int64_t>(recv_shard) * shard_bytes +
                               c_pack_off[c] * 16)
                         : nullptr;
      uint8_t* dst_t = tx_buf(tx_bank, c);
      uint32_t* cur_p = cursors_ptr + nh * C + c;
      cering::decode_add_recompress_chunk_kernel<<<c_grid[c], cering::kThreads, 0, codec_stream>>>(
          loc_p, fin_p, my_slot(h, c), dst_t, cur_p,
          c_packs[c], c_blocks[c], c_sm_off[c], c_tags_off[c], c_var_off[c]);
      CUDA_CHECK(cudaEventRecord(st.ev_tx[nh * C + c], codec_stream));

      CUDA_CHECK(cudaStreamWaitEvent(stream, st.ev_tx[nh * C + c], 0));
      uint8_t* d_slot = nxt_slot(nh, c);
      CUDA_CHECK(cudaMemcpyAsync(d_slot, dst_t, static_cast<size_t>(c_dma[c]),
                                 cudaMemcpyDefault, stream));
      cering::finish_ring_hop_kernel<<<1, 256, 0, stream>>>(
          dst_t, d_slot, nxt_flag(nh, c), cur_p, nullptr,
          c_var_off[c], c_dma[c], c_max_bytes[c], ep);
      if (nh <= W - 3) {
        CUDA_CHECK(cudaEventRecord(st.ev_dma_done[nh * C + c], stream));
      }
    }
  }

  // All-Gather receives j = 0..W-2 (h = W-1 + j): forward compressed slot
  // directly on stream (ZERO decode/recompress!) while decoding into out on
  // codec_stream concurrently.
  for (int j = 0; j < W - 1; ++j) {
    const int h = (W - 1) + j;
    const int recv_shard = (R - j + W) % W;
    const bool has_fwd = (j < W - 2);
    for (int c = 0; c < C; ++c) {
      uint32_t* mf = my_flag(h, c);
      uint8_t* ms = my_slot(h, c);
      cering::wait_one_flag_kernel<<<1, 32, 0, codec_stream>>>(mf, ep, err_ptr, t_ns, e_code);
      if (has_fwd) {
        CUDA_CHECK(cudaEventRecord(st.ev_rx[j * C + c], codec_stream));
      }
      uint4* dst_o = reinterpret_cast<uint4*>(
          out_ptr + static_cast<int64_t>(recv_shard) * shard_bytes + c_pack_off[c] * 16);
      cering::decode_ag_chunk_kernel<<<c_grid[c], cering::kThreads, 0, codec_stream>>>(
          dst_o, ms, c_packs[c], c_blocks[c], c_sm_off[c], c_tags_off[c], c_var_off[c]);

      if (has_fwd) {
        const int nh = h + 1;
        CUDA_CHECK(cudaStreamWaitEvent(stream, st.ev_rx[j * C + c], 0));
        uint8_t* d_slot = nxt_slot(nh, c);
        CUDA_CHECK(cudaMemcpyAsync(d_slot, ms, static_cast<size_t>(c_dma[c]),
                                   cudaMemcpyDefault, stream));
        cering::finish_ring_hop_kernel<<<1, 256, 0, stream>>>(
            ms, d_slot, nxt_flag(nh, c), nullptr, mf,
            c_var_off[c], c_dma[c], c_max_bytes[c], ep);
      }
    }
  }

  // Sync caller stream with final AG decode completion on codec_stream.
  CUDA_CHECK(cudaEventRecord(st.ev_done, codec_stream));
  CUDA_CHECK(cudaStreamWaitEvent(stream, st.ev_done, 0));
  CUDA_CHECK(cudaGetLastError());
}

void round_once_all2all_pipe_compressed(
    at::Tensor inp,
    at::Tensor out,
    std::vector<int64_t> scratch,
    std::vector<int64_t> flags,
    at::Tensor local_tx,
    at::Tensor var_cursors,
    at::Tensor error_buf,
    int64_t world,
    int64_t rank,
    int64_t epoch,
    int64_t slot_bytes,
    int64_t dma_bytes,
    int64_t timeout_ns,
    int64_t err_code,
    int64_t use_ready_wait,
    int64_t use_xor) {
  TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inputs must be CUDA");
  TORCH_CHECK(inp.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16);
  TORCH_CHECK(world >= 2 && world <= cering::kMaxWorld, "world out of range");
  TORCH_CHECK(var_cursors.is_cuda() && var_cursors.numel() >= world);

  const int n_peers = static_cast<int>(world - 1);
  const int xor_flag = use_xor ? 1 : 0;
  const int ready_flag = use_ready_wait ? 1 : 0;
  const int64_t shard_numel = inp.numel() / world;
  const int64_t shard_bytes = shard_numel * 2;
  const int64_t shard_packs = shard_bytes >> 4;
  const int64_t n_blocks = (shard_numel + 255) / 256;
  const int64_t sm_off = ((4 * n_blocks) + 15) & ~15ll;
  const int64_t tags_off = sm_off + 256 * n_blocks;
  const int64_t var_off = tags_off + 64 * n_blocks;

  TORCH_CHECK(dma_bytes >= var_off && (dma_bytes & 15) == 0, "bad dma_bytes");
  TORCH_CHECK(var_off + 192 * n_blocks <= slot_bytes, "slot_bytes too small for compressed shard");

  const uint8_t* inp_ptr = reinterpret_cast<const uint8_t*>(inp.data_ptr());
  uint8_t* out_ptr = reinterpret_cast<uint8_t*>(out.data_ptr());
  uint8_t* local_tx_ptr = reinterpret_cast<uint8_t*>(local_tx.data_ptr());
  uint32_t* cursors_ptr = reinterpret_cast<uint32_t*>(var_cursors.data_ptr());
  int32_t* err_ptr = reinterpret_cast<int32_t*>(error_buf.data_ptr());
  const uint32_t ep = static_cast<uint32_t>(epoch);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  cering::RingPipeState& st = cering::get_pipe_state(inp.get_device());
  cudaStream_t codec_stream = st.codec_stream;

  const int64_t ready0 = (2 * (world - 1) + 1) * 128;
  const int64_t gather_base = world - 1;

  cering::PtrList tx_ptrs{}, ready_set_ptrs{}, ready_wait_ptrs{};
  cering::PtrList scatter_dst_ptrs{}, scatter_set_ptrs{}, scatter_wait_ptrs{};
  cering::PtrList gather_tx_ptrs{}, gather_dst_ptrs{}, gather_set_ptrs{}, gather_wait_ptrs{};
  cering::PtrList gather_recv_slots{}, src_slots{};

  for (int i = 0; i < n_peers; ++i) {
    const int q = cering::peer_rank(static_cast<int>(world), static_cast<int>(rank), i, xor_flag);
    const int k_send = slot_index(world, rank, q);
    const int k_recv = slot_index(world, q, rank);

    tx_ptrs.p[i] = local_tx_ptr + static_cast<int64_t>(i) * slot_bytes;
    ready_set_ptrs.p[i] = reinterpret_cast<uint8_t*>(flags[q] + ready0 + k_recv * 128);
    ready_wait_ptrs.p[i] = reinterpret_cast<uint8_t*>(flags[rank] + ready0 + k_send * 128);

    scatter_dst_ptrs.p[i] = reinterpret_cast<uint8_t*>(scratch[q] + k_send * slot_bytes);
    scatter_set_ptrs.p[i] = reinterpret_cast<uint8_t*>(flags[q] + k_send * 128);
    scatter_wait_ptrs.p[i] = reinterpret_cast<uint8_t*>(flags[rank] + k_recv * 128);

    gather_tx_ptrs.p[i] = local_tx_ptr;
    gather_dst_ptrs.p[i] = reinterpret_cast<uint8_t*>(scratch[q] + (gather_base + k_send) * slot_bytes);
    gather_set_ptrs.p[i] = reinterpret_cast<uint8_t*>(flags[q] + (gather_base + k_send) * 128);
    gather_wait_ptrs.p[i] = reinterpret_cast<uint8_t*>(flags[rank] + (gather_base + k_recv) * 128);
    gather_recv_slots.p[i] = reinterpret_cast<uint8_t*>(scratch[rank] + (gather_base + k_recv) * slot_bytes);
  }
  for (int s = 0; s < world; ++s) {
    if (s == rank) {
      src_slots.p[s] = nullptr;
    } else {
      const int k_recv = slot_index(world, s, rank);
      src_slots.p[s] = reinterpret_cast<uint8_t*>(scratch[rank] + k_recv * slot_bytes);
    }
  }

  // Pipelined scatter: compress peer i on codec_stream while DMAing peer i-1 on stream!
  CUDA_CHECK(cudaEventRecord(st.ev_start, stream));
  CUDA_CHECK(cudaStreamWaitEvent(codec_stream, st.ev_start, 0));

  const int64_t n_groups = (n_blocks + cering::kWarpsPerCta - 1) / cering::kWarpsPerCta;
  const int comp_grid = static_cast<int>(std::min<int64_t>(64, std::max<int64_t>(1, n_groups)));
  if (ready_flag) {
    cering::wait_flags_kernel<<<1, 32, 0, stream>>>(
        ready_wait_ptrs, n_peers, ep, err_ptr, static_cast<uint64_t>(timeout_ns),
        static_cast<int32_t>(err_code), nullptr);
  }
  for (int i = 0; i < n_peers; ++i) {
    const int q = cering::peer_rank(static_cast<int>(world), static_cast<int>(rank), i, xor_flag);
    const uint4* src_p = reinterpret_cast<const uint4*>(
        inp_ptr + static_cast<int64_t>(q) * shard_bytes);
    cering::compress_chunk_kernel<<<comp_grid, cering::kThreads, 0, codec_stream>>>(
        src_p, tx_ptrs.p[i], cursors_ptr + i, ready_set_ptrs,
        (ready_flag && i == 0) ? n_peers : 0, ep,
        shard_packs, n_blocks, sm_off, tags_off, var_off);
    CUDA_CHECK(cudaEventRecord(st.ev_tx[i], codec_stream));

    CUDA_CHECK(cudaStreamWaitEvent(stream, st.ev_tx[i], 0));
    CUDA_CHECK(cudaMemcpyAsync(scatter_dst_ptrs.p[i], tx_ptrs.p[i],
                               static_cast<size_t>(dma_bytes), cudaMemcpyDefault, stream));
  }

  // Push rare overflow tails + release all scatter flags + reset scatter cursors.
  cering::finish_sends_and_flags_kernel<<<n_peers, 256, 0, stream>>>(
      tx_ptrs, scatter_dst_ptrs, scatter_set_ptrs, cursors_ptr,
      0, 0, var_off, dma_bytes, ep);

  // Wait for all peers' scatter flags.
  cering::wait_flags_kernel<<<1, 32, 0, stream>>>(
      scatter_wait_ptrs, n_peers, ep, err_ptr, static_cast<uint64_t>(timeout_ns),
      static_cast<int32_t>(err_code), nullptr);

  // Decode peer shards, exact FP32 rank-order sum, write out[rank], re-compress to local_tx[0].
  const int sum_grid = static_cast<int>(std::min<int64_t>(128, std::max<int64_t>(1, n_groups)));
  switch (world) {
    case 2: DISPATCH_W_DECODE_SUM(2); break;
    case 3: DISPATCH_W_DECODE_SUM(3); break;
    case 4: DISPATCH_W_DECODE_SUM(4); break;
    case 5: DISPATCH_W_DECODE_SUM(5); break;
    case 6: DISPATCH_W_DECODE_SUM(6); break;
    case 7: DISPATCH_W_DECODE_SUM(7); break;
    case 8: DISPATCH_W_DECODE_SUM(8); break;
    default: TORCH_CHECK(false, "unsupported world ", world);
  }

  // Back-to-back P2P gather DMAs.
  for (int i = 0; i < n_peers; ++i) {
    CUDA_CHECK(cudaMemcpyAsync(gather_dst_ptrs.p[i], local_tx_ptr,
                               static_cast<size_t>(dma_bytes), cudaMemcpyDefault, stream));
  }

  // Push rare gather overflow tails + release all gather flags.
  cering::finish_sends_and_flags_kernel<<<n_peers, 256, 0, stream>>>(
      gather_tx_ptrs, gather_dst_ptrs, gather_set_ptrs, cursors_ptr,
      1, n_peers, var_off, dma_bytes, ep);

  // Wait for all peers' gather flags + reset shared gather cursor.
  cering::wait_flags_kernel<<<1, 32, 0, stream>>>(
      gather_wait_ptrs, n_peers, ep, err_ptr, static_cast<uint64_t>(timeout_ns),
      static_cast<int32_t>(err_code), cursors_ptr + n_peers);

  // Decode all received gather shards directly into out.
  const int dec_grid = static_cast<int>(std::min<int64_t>(
      128, std::max<int64_t>(1, (static_cast<int64_t>(n_peers) * n_blocks + cering::kWarpsPerCta - 1) / cering::kWarpsPerCta)));
  cering::decode_gather_kernel<<<dec_grid, cering::kThreads, 0, stream>>>(
      reinterpret_cast<uint4*>(out_ptr), gather_recv_slots,
      static_cast<int>(world), static_cast<int>(rank), xor_flag, shard_packs, n_blocks,
      sm_off, tags_off, var_off);

  CUDA_CHECK(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("round_once_compressed", &round_once_compressed,
        "coalesced-flag lossless BF16 2b+3b compressed copy-engine owner-sum all-reduce");
  m.def("round_once_true_ring_compressed", &round_once_true_ring_compressed,
        "sub-chunked pipelined unidirectional true-ring 2b+3b compressed copy-engine all-reduce");
  m.def("round_once_all2all_pipe_compressed", &round_once_all2all_pipe_compressed,
        "2-stream scatter-pipelined lossless BF16 2b+3b compressed copy-engine owner-sum all-reduce");
  m.def("round_once_raw", &round_once_raw,
        "coalesced-flag uncompressed copy-engine owner-sum all-reduce");
  m.def("all_gather_compressed", &all_gather_compressed,
        "isolated lossless BF16 2b+3b compressed copy-engine P2P all-gather");
  m.def("all_gather_raw", &all_gather_raw,
        "isolated uncompressed copy-engine P2P all-gather");
}
"""

_CUDA_MOD = None


def _cuda_build_dir() -> str:
    d = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "vllm", "ce_ring_all_reduce"
    )
    d = os.path.abspath(d)
    os.makedirs(d, exist_ok=True)
    return d


def _load_cuda_module():
    """Compile (or reuse) the CE ring CUDA extension. Frozen across calls."""
    global _CUDA_MOD
    if _CUDA_MOD is not None:
        return _CUDA_MOD
    from vllm_sm80.jit_extension import load_cuda_extension

    _CUDA_MOD = load_cuda_extension(
        "cering_codec",
        CUDA_SRC,
        _cuda_build_dir(),
        extra_cflags=["-O3"],
        # No --use_fast_math: precision and rank-order rounding are frozen.
        extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr",
                           "-gencode", "arch=compute_80,code=sm_80"],
    )
    return _CUDA_MOD


# --- device backend (kept for ring_ops and existing tests) ----------------------

class _Ptr:
    """A raw device pointer with a dtype, as Triton takes a tensor argument."""

    __slots__ = ("_ptr", "dtype")

    def __init__(self, ptr: int, dtype: torch.dtype):
        self._ptr, self.dtype = ptr, dtype

    def data_ptr(self) -> int:
        return self._ptr


def _kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def _store_release_sys(ptr, value):
        # System scope: the peer reads the flag over PCIe and must see the
        # earlier copy-engine writes of the slot first.
        tl.inline_asm_elementwise("st.release.sys.global.u32 [$1], $2; mov.u32 $0, 0;", "=r,l,r",
                                  [ptr, value], dtype=tl.int32, is_pure=False, pack=1)

    @triton.jit
    def _load_acquire_sys(ptr):
        return tl.inline_asm_elementwise("ld.acquire.sys.global.u32 $0, [$1];", "=r,l",
                                         [ptr], dtype=tl.int32, is_pure=False, pack=1)

    @triton.jit
    def _now_ns(ptr):
        # %globaltimer; the pointer only gives the asm an operand.
        return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,l",
                                         [ptr], dtype=tl.int64, is_pure=False, pack=1)

    @triton.jit
    def set_flag(flag_ptr, value):
        # Queued after the copy on the same stream: the copy has completed.
        _store_release_sys(flag_ptr, value)

    @triton.jit
    def wait_flag(flag_ptr, value, err_ptr, timeout_ns, code):
        start = _now_ns(flag_ptr)
        cur = _load_acquire_sys(flag_ptr)
        late = _now_ns(flag_ptr) - start > timeout_ns
        while (cur < value) & (late == 0):
            cur = _load_acquire_sys(flag_ptr)
            late = _now_ns(flag_ptr) - start > timeout_ns
        if cur < value:
            tl.atomic_or(err_ptr, code, sem="relaxed")

    @triton.jit
    def add(dst_ptr, a_ptr, b_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        a = tl.load(a_ptr + offs, mask=mask)
        b = tl.load(b_ptr + offs, mask=mask)
        tl.store(dst_ptr + offs, (a.to(tl.float32) + b.to(tl.float32)).to(a.dtype), mask=mask)

    @triton.jit
    def sum_round(dst_ptr, p0, p1, p2, p3, p4, p5, p6, p7, n, W: tl.constexpr,
                  BLOCK: tl.constexpr):
        # FP32 sum of W partials in rank order, rounded once to dst's dtype.
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        acc = tl.load(p0 + offs, mask=mask).to(tl.float32)
        if W > 1:
            acc = acc + tl.load(p1 + offs, mask=mask).to(tl.float32)
        if W > 2:
            acc = acc + tl.load(p2 + offs, mask=mask).to(tl.float32)
        if W > 3:
            acc = acc + tl.load(p3 + offs, mask=mask).to(tl.float32)
        if W > 4:
            acc = acc + tl.load(p4 + offs, mask=mask).to(tl.float32)
        if W > 5:
            acc = acc + tl.load(p5 + offs, mask=mask).to(tl.float32)
        if W > 6:
            acc = acc + tl.load(p6 + offs, mask=mask).to(tl.float32)
        if W > 7:
            acc = acc + tl.load(p7 + offs, mask=mask).to(tl.float32)
        tl.store(dst_ptr + offs, acc.to(dst_ptr.dtype.element_ty), mask=mask)

    return set_flag, wait_flag, add, sum_round


class DeviceBackend:
    """Queues a call's operations on the current CUDA stream."""

    ADD_BLOCK = 2048

    def __init__(self, memcpy_async: Callable[[int, int, int, int], None], kernels,
                 error: torch.Tensor, timeout_ns: int = WAIT_TIMEOUT_NS):
        self._memcpy, (self._set, self._wait, self._add, self._sum) = memcpy_async, kernels
        self.stream = torch.cuda.current_stream().cuda_stream
        self._error, self._timeout_ns = error, timeout_ns

    def copy(self, dst: int, src: int, nbytes: int) -> None:
        self._memcpy(dst, src, nbytes, self.stream)

    def set_flag(self, ptr: int, value: int) -> None:
        self._set[(1,)](_Ptr(ptr, torch.int32), value)

    def wait_flag(self, ptr: int, value: int) -> Iterator[None]:
        from vllm_sm80.distributed.step_errors import CE_RING_TIMEOUT

        self._wait[(1,)](_Ptr(ptr, torch.int32), value, self._error, self._timeout_ns, CE_RING_TIMEOUT)
        return iter(())

    def add(self, dst: int, a: int, b: int, n: int, dtype: torch.dtype) -> None:
        grid = (triton_cdiv(n, self.ADD_BLOCK),)
        self._add[grid](_Ptr(dst, dtype), _Ptr(a, dtype), _Ptr(b, dtype), n, BLOCK=self.ADD_BLOCK)

    def sum_round(self, dst: int, parts: list[int], n: int, dtype: torch.dtype) -> None:
        if not 1 <= len(parts) <= 8:
            raise ValueError("the owner sum takes 1 to 8 partials")
        ptrs = [_Ptr(p, dtype) for p in parts] + [_Ptr(parts[0], dtype)] * (8 - len(parts))
        grid = (triton_cdiv(n, self.ADD_BLOCK),)
        self._sum[grid](_Ptr(dst, dtype), *ptrs, n, W=len(parts), BLOCK=self.ADD_BLOCK)


def triton_cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _memcpy_async_fn() -> Callable[[int, int, int, int], None]:
    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    lib = CudaRTLibrary().lib
    fn = lib.cudaMemcpyAsync
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]

    def memcpy_async(dst: int, src: int, nbytes: int, stream: int) -> None:
        rc = fn(ctypes.c_void_p(dst), ctypes.c_void_p(src), nbytes, 4, ctypes.c_void_p(stream))
        if rc != 0:
            raise RuntimeError(f"cudaMemcpyAsync failed: cudaError {rc}")

    return memcpy_async


class PeerBuffersUnavailable(RuntimeError):
    """A rank of the group could not map a peer's device IPC buffer."""


def shared_buffer(size_in_bytes: int, group) -> list[int]:
    """``CustomAllreduce.create_shared_buffer`` (the same allocation and handle
    exchange) with the outcome agreed by every rank of the CPU ``group``: when
    any rank cannot open a peer's handle (no PCIe peer access between the
    cards: ``cudaErrorPeerAccessUnsupported``), every rank frees its own buffer
    and raises :class:`PeerBuffersUnavailable`, so no rank is left in a
    collective the others skip."""
    import torch.distributed as dist

    from vllm.distributed.device_communicators import custom_all_reduce as car

    pointer, handle = car.ops.allocate_shared_buffer_and_handle(size_in_bytes)
    world, rank = dist.get_world_size(group=group), dist.get_rank(group=group)
    handles = [None] * world
    dist.all_gather_object(handles, handle, group=group)
    pointers: list[int] = []
    error = None
    for i, h in enumerate(handles):
        if i == rank:
            pointers.append(pointer)
            continue
        try:
            pointers.append(car.ops.open_mem_handle(h))
        except Exception as exc:  # the driver's refusal, whatever its type
            error = f"rank {rank} could not open rank {i}'s device IPC buffer: {exc}"
            break
    if car._all_ranks_true(group, error is None):
        return pointers
    car.ops.free_shared_buffer(pointer)
    raise PeerBuffersUnavailable(error or "another rank could not open a peer's device IPC buffer")


class CeRingAllReduce:
    """The TP group's copy-engine ring: per rank one scratch slot per ring step
    for shards of messages up to ``capacity_bytes`` and one flag block, shared
    across ranks through CUDA IPC (collective: every rank constructs it, and
    every rank raises :class:`PeerBuffersUnavailable` where the ranks cannot
    share device buffers). Also maintains a completely isolated IPC scratch &
    flag set for concurrent full-duplex P2P DMA ``all_gather`` (e.g. prefill
    Engram ``engram.embed`` on ``_prefetch_stream``)."""

    def __init__(self, group, capacity_bytes: int):
        import torch.distributed as dist

        from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
        from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

        self.world, self.rank = group.world_size, group.rank_in_group
        if self.world < 2:
            raise ValueError("the copy-engine ring needs at least two ranks")
        raw_shard = _align_up(-(-capacity_bytes // self.world), SCRATCH_ALIGN)
        self.capacity_bytes = raw_shard * self.world
        # Each IPC slot has ~0.8% headroom so worst-case RAW_256 compressed BF16
        # fits for any message up to self.capacity_bytes — both as a single shard
        # and split into 2 equal sub-chunks for pipelined true_ring.
        max_half_blocks = ((raw_shard + 511) // 512 + 1) // 2
        half_slot = compressed_slot_bytes(max(512, max_half_blocks * 512))
        self.slot_bytes = max(compressed_slot_bytes(raw_shard), 2 * half_slot)
        steps = 2 * (self.world - 1)
        self.num_banks = 2
        self.scratch_bank_bytes = self.slot_bytes * steps
        self.flag_bank_bytes = flag_bytes(self.world)
        cpu = group.cpu_group
        self.scratch = shared_buffer(self.scratch_bank_bytes * self.num_banks, cpu)
        try:
            self.flags = shared_buffer(self.flag_bank_bytes * self.num_banks, cpu)
        except PeerBuffersUnavailable:
            CustomAllreduce.free_shared_buffer(self.scratch, group=cpu, rank=self.rank)
            raise
        CudaRTLibrary().cudaMemset(
            ctypes.c_void_p(self.flags[self.rank]), 0, self.flag_bank_bytes * self.num_banks
        )
        self._scratch_banks = (
            self.scratch,
            [p + self.scratch_bank_bytes for p in self.scratch],
        )
        self._flag_banks = (
            self.flags,
            [p + self.flag_bank_bytes for p in self.flags],
        )

        # Isolated all_gather IPC scratch & flags (never shared with round_once!),
        # double-buffered by ag_epoch & 1 so ready_wait is eliminated there too.
        self.ag_capacity_bytes = (
            min(max(raw_shard, 8 * 1024 * 1024), 16 * 1024 * 1024)
            if capacity_bytes >= 1024 * 1024
            else raw_shard
        )
        self.ag_slot_bytes = compressed_slot_bytes(self.ag_capacity_bytes)
        self.ag_scratch_bank_bytes = self.ag_slot_bytes * (self.world - 1)
        self.ag_flag_bank_bytes = ag_flag_bytes(self.world)
        self.ag_scratch: list[int] | None = None
        self.ag_flags: list[int] | None = None
        self._ag_scratch_banks: tuple[list[int], list[int]] | None = None
        self._ag_flag_banks: tuple[list[int], list[int]] | None = None
        if self.world <= 8:
            try:
                self.ag_scratch = shared_buffer(
                    self.ag_scratch_bank_bytes * self.num_banks, cpu
                )
                try:
                    self.ag_flags = shared_buffer(
                        self.ag_flag_bank_bytes * self.num_banks, cpu
                    )
                except PeerBuffersUnavailable:
                    CustomAllreduce.free_shared_buffer(self.ag_scratch, group=cpu, rank=self.rank)
                    self.ag_scratch = None
                    raise
                CudaRTLibrary().cudaMemset(
                    ctypes.c_void_p(self.ag_flags[self.rank]),
                    0,
                    self.ag_flag_bank_bytes * self.num_banks,
                )
                self._ag_scratch_banks = (
                    self.ag_scratch,
                    [p + self.ag_scratch_bank_bytes for p in self.ag_scratch],
                )
                self._ag_flag_banks = (
                    self.ag_flags,
                    [p + self.ag_flag_bank_bytes for p in self.ag_flags],
                )
            except PeerBuffersUnavailable:
                self.ag_scratch = None
                self.ag_flags = None

        torch.cuda.synchronize()
        dist.barrier(group=cpu)
        self.epoch = 0
        self.ag_epoch = 0
        self._last_stream: torch.cuda.Stream | None = None
        self._ag_last_stream: torch.cuda.Stream | None = None
        self._memcpy = _memcpy_async_fn()
        self._kernels = _kernels()

        # Compile/load the native CUDA extension (rank 0 first to avoid ninja race).
        self._cuda_mod = None
        if self.world <= 8:
            if self.rank == 0:
                self._cuda_mod = _load_cuda_module()
            dist.barrier(group=cpu)
            if self.rank != 0:
                self._cuda_mod = _load_cuda_module()
            dist.barrier(group=cpu)

        self.compress = os.environ.get("VLLM_SM80_CE_RING_COMPRESS", "1") != "0"
        self.double_buffer = os.environ.get("VLLM_SM80_CE_RING_DOUBLE_BUF", "1") != "0"
        peer_order = os.environ.get("VLLM_SM80_CE_RING_PEER_ORDER", "ring").strip().lower()
        if peer_order not in ("ring", "xor"):
            raise ValueError(
                f"VLLM_SM80_CE_RING_PEER_ORDER must be 'ring' or 'xor', got {peer_order!r}"
            )
        self.peer_order = peer_order
        algo = os.environ.get("VLLM_SM80_CE_RING_ALGO", "all2all").strip().lower()
        if algo not in ("all2all", "true_ring", "all2all_pipe"):
            raise ValueError(
                f"VLLM_SM80_CE_RING_ALGO must be 'all2all', 'true_ring', or 'all2all_pipe', got {algo!r}"
            )
        self.algo = algo
        try:
            ring_chunks = int(os.environ.get("VLLM_SM80_CE_RING_CHUNKS", "2"))
        except ValueError:
            ring_chunks = 2
        self.ring_chunks = 2 if ring_chunks >= 2 else 1
        try:
            self.dma_ratio = float(os.environ.get("VLLM_SM80_CE_RING_DMA_RATIO", str(DEFAULT_DMA_RATIO)))
        except ValueError:
            self.dma_ratio = DEFAULT_DMA_RATIO
        self.dma_ratio = max(0.64, min(1.01, self.dma_ratio))

        dev = torch.device("cuda", torch.cuda.current_device())
        # Local non-IPC staging for max(2, world - 1) outgoing compressed shards + cursors
        # (2 ping-pong banks for true_ring, world-1 slots for all2all; 2*world cursors for C=2).
        tx_slots = max(2, self.world - 1)
        self._local_tx = torch.empty(tx_slots * self.slot_bytes, dtype=torch.uint8, device=dev)
        self._var_cursors = torch.zeros(max(self.world, 2 * self.world), dtype=torch.int32, device=dev)
        # Isolated local staging for all_gather (1 compressed local shard + 1 cursor).
        self._ag_local_tx = (
            torch.empty(self.ag_slot_bytes, dtype=torch.uint8, device=dev)
            if self.ag_scratch is not None
            else None
        )
        self._ag_cursor = (
            torch.zeros(1, dtype=torch.int32, device=dev)
            if self.ag_scratch is not None
            else None
        )
        self.device_bytes = (
            self.scratch_bank_bytes * self.num_banks
            + self.flag_bank_bytes * self.num_banks
            + self._local_tx.nbytes
            + self._var_cursors.nbytes
            + (
                self.ag_scratch_bank_bytes * self.num_banks
                + self.ag_flag_bank_bytes * self.num_banks
                + self._ag_local_tx.nbytes
                + self._ag_cursor.nbytes
                if self.ag_scratch is not None
                else 0
            )
        )

    def takes(self, t: torch.Tensor) -> bool:
        """Whether this ring reduces ``t``: an FP32 or BF16 contiguous CUDA
        tensor within the capacity whose shards are 16-byte multiples, outside
        CUDA graph capture."""
        if not t.is_cuda or t.dtype not in DTYPES or not t.is_contiguous():
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        nbytes = t.numel() * t.element_size()
        return 0 < nbytes <= self.capacity_bytes and nbytes % (16 * self.world) == 0

    def takes_all_gather(self, t: torch.Tensor, dim: int = -1) -> bool:
        """Whether this ring all-gathers ``t`` along ``dim`` over isolated P2P DMA."""
        if (
            self.ag_scratch is None
            or self.ag_flags is None
            or self._cuda_mod is None
            or not t.is_cuda
            or not t.is_contiguous()
            or t.ndim == 0
        ):
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        if dim < 0:
            dim += t.ndim
        if dim < 0 or dim >= t.ndim:
            return False
        nbytes = t.numel() * t.element_size()
        if nbytes <= 0 or nbytes > self.ag_capacity_bytes or (nbytes & 15) != 0:
            return False
        row_elems = math.prod(t.shape[dim:])
        row_bytes = row_elems * t.element_size()
        return row_bytes > 0 and (row_bytes & 15) == 0

    def all_reduce(self, t: torch.Tensor) -> torch.Tensor:
        """The sum of every rank's ``t`` around the ring (each add in ``t``'s
        dtype), queued on the current stream."""
        return self._run(ring_ops, t)

    def _dma_bytes_for(self, shard_numel: int, slot_bytes: int) -> int:
        shard_bytes = shard_numel * 2
        n_blocks = (shard_numel + 255) // 256
        sm_off = _align_up(4 * n_blocks, 16)
        var_off = sm_off + 320 * n_blocks
        max_bytes = _align_up(var_off + 192 * n_blocks, 16)
        target = _align_up(int(shard_bytes * self.dma_ratio), SCRATCH_ALIGN)
        min_dma = _align_up(var_off, SCRATCH_ALIGN)
        max_dma = _align_up(max_bytes, SCRATCH_ALIGN)
        return min(slot_bytes, max(min_dma, min(target, max_dma)))

    def _sync_stream_switch(self, device: torch.device, *, is_ag: bool = False) -> None:
        """Order consecutive collectives on this rank if the caller switches CUDA
        streams without an intervening stream wait (zero cost on same stream)."""
        cur = torch.cuda.current_stream(device)
        if is_ag:
            prev = self._ag_last_stream
            if prev is not None and cur.cuda_stream != prev.cuda_stream:
                cur.wait_stream(prev)
            self._ag_last_stream = cur
        else:
            prev = self._last_stream
            if prev is not None and cur.cuda_stream != prev.cuda_stream:
                cur.wait_stream(prev)
            self._last_stream = cur

    def round_once(self, t: torch.Tensor) -> torch.Tensor:
        """The sum of every rank's ``t``, each element summed in FP32 in rank
        order and rounded once (:func:`round_once_ops`), queued on the current
        stream. The same bits for any split of the message."""
        if self.world > 8:
            raise ValueError("the owner sum takes at most eight ranks")
        if self._cuda_mod is None:
            return self._run(round_once_ops, t)
        from vllm_sm80.distributed.step_errors import CE_RING_TIMEOUT, error_buffer

        self._sync_stream_switch(t.device, is_ag=False)
        if t.data_ptr() % 16 != 0:
            t = t.clone()
        out = torch.empty_like(t)
        self.epoch += 1
        bank = (self.epoch & 1) if self.double_buffer else 0
        use_ready_wait = 0 if self.double_buffer else 1
        use_xor = 1 if self.peer_order == "xor" else 0
        scratch_bank = self._scratch_banks[bank]
        flags_bank = self._flag_banks[bank]
        shard_numel = t.numel() // self.world
        shard_bytes = shard_numel * t.element_size()
        err = error_buffer(t.device)
        if self.compress and t.dtype == torch.bfloat16 and shard_bytes >= COMPRESS_MIN_SHARD_BYTES:
            if self.algo == "true_ring":
                total_blocks = (shard_numel + 255) // 256
                n_chunks = self.ring_chunks if total_blocks >= 2 else 1
                if n_chunks == 2:
                    chunk_slot = (self.slot_bytes // 2) & ~255
                    b0 = total_blocks // 2
                    c0_numel = b0 * 256
                    c1_numel = shard_numel - c0_numel
                    dma0 = self._dma_bytes_for(c0_numel, chunk_slot)
                    dma1 = self._dma_bytes_for(c1_numel, chunk_slot)
                else:
                    dma0 = self._dma_bytes_for(shard_numel, self.slot_bytes)
                    dma1 = dma0
                self._cuda_mod.round_once_true_ring_compressed(
                    t,
                    out,
                    scratch_bank,
                    flags_bank,
                    self._local_tx,
                    self._var_cursors,
                    err,
                    self.world,
                    self.rank,
                    self.epoch,
                    self.slot_bytes,
                    dma0,
                    dma1,
                    n_chunks,
                    WAIT_TIMEOUT_NS,
                    CE_RING_TIMEOUT,
                    use_ready_wait,
                )
            elif self.algo == "all2all_pipe":
                dma_bytes = self._dma_bytes_for(shard_numel, self.slot_bytes)
                self._cuda_mod.round_once_all2all_pipe_compressed(
                    t,
                    out,
                    scratch_bank,
                    flags_bank,
                    self._local_tx,
                    self._var_cursors,
                    err,
                    self.world,
                    self.rank,
                    self.epoch,
                    self.slot_bytes,
                    dma_bytes,
                    WAIT_TIMEOUT_NS,
                    CE_RING_TIMEOUT,
                    use_ready_wait,
                    use_xor,
                )
            else:
                dma_bytes = self._dma_bytes_for(shard_numel, self.slot_bytes)
                self._cuda_mod.round_once_compressed(
                    t,
                    out,
                    scratch_bank,
                    flags_bank,
                    self._local_tx,
                    self._var_cursors,
                    err,
                    self.world,
                    self.rank,
                    self.epoch,
                    self.slot_bytes,
                    dma_bytes,
                    WAIT_TIMEOUT_NS,
                    CE_RING_TIMEOUT,
                    use_ready_wait,
                    use_xor,
                )
        else:
            self._cuda_mod.round_once_raw(
                t,
                out,
                scratch_bank,
                flags_bank,
                err,
                self.world,
                self.rank,
                self.epoch,
                self.slot_bytes,
                WAIT_TIMEOUT_NS,
                CE_RING_TIMEOUT,
                use_ready_wait,
                use_xor,
            )
        return out

    def all_gather(self, t: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Byte-exact all-gather along ``dim`` over isolated full-duplex P2P
        DMA (safe to run concurrently with ``round_once`` on another stream)."""
        from vllm_sm80.distributed.step_errors import CE_RING_TIMEOUT, error_buffer

        self._sync_stream_switch(t.device, is_ag=True)
        if dim < 0:
            dim += t.ndim
        if t.data_ptr() % 16 != 0:
            t = t.clone()
        out_shape = list(t.shape)
        out_shape[dim] *= self.world
        out = torch.empty(out_shape, dtype=t.dtype, device=t.device)
        self.ag_epoch += 1
        bank = (self.ag_epoch & 1) if self.double_buffer else 0
        use_ready_wait = 0 if self.double_buffer else 1
        use_xor = 1 if self.peer_order == "xor" else 0
        assert self._ag_scratch_banks is not None and self._ag_flag_banks is not None
        ag_scratch_bank = self._ag_scratch_banks[bank]
        ag_flags_bank = self._ag_flag_banks[bank]
        nbytes = t.numel() * t.element_size()
        row_bytes = math.prod(t.shape[dim:]) * t.element_size()
        err = error_buffer(t.device)
        if self.compress and t.dtype == torch.bfloat16 and nbytes >= COMPRESS_MIN_SHARD_BYTES:
            dma_bytes = self._dma_bytes_for(t.numel(), self.ag_slot_bytes)
            self._cuda_mod.all_gather_compressed(
                t,
                out,
                ag_scratch_bank,
                ag_flags_bank,
                self._ag_local_tx,
                self._ag_cursor,
                err,
                self.world,
                self.rank,
                self.ag_epoch,
                self.ag_slot_bytes,
                dma_bytes,
                row_bytes,
                WAIT_TIMEOUT_NS,
                CE_RING_TIMEOUT,
                use_ready_wait,
                use_xor,
            )
        else:
            self._cuda_mod.all_gather_raw(
                t,
                out,
                ag_scratch_bank,
                ag_flags_bank,
                err,
                self.world,
                self.rank,
                self.ag_epoch,
                self.ag_slot_bytes,
                row_bytes,
                WAIT_TIMEOUT_NS,
                CE_RING_TIMEOUT,
                use_ready_wait,
                use_xor,
            )
        return out

    def _run(self, ops, t: torch.Tensor) -> torch.Tensor:
        from vllm_sm80.distributed.step_errors import error_buffer

        self._sync_stream_switch(t.device, is_ag=False)
        out = torch.empty_like(t)
        self.epoch += 1
        bank = (self.epoch & 1) if self.double_buffer else 0
        shard_numel = t.numel() // self.world
        backend = DeviceBackend(self._memcpy, self._kernels, error_buffer(t.device))
        for _ in ops(backend, self.world, self.rank, self.epoch, t.data_ptr(), out.data_ptr(),
                     shard_numel * t.element_size(), shard_numel, t.dtype,
                     self._scratch_banks[bank], self._flag_banks[bank], self.slot_bytes):
            raise RuntimeError("a device wait yielded")
        return out


_RING: CeRingAllReduce | None = None


def init_ce_ring(group, capacity_bytes: int) -> CeRingAllReduce:
    """Build the process's ring once (collective over ``group``)."""
    global _RING
    if _RING is None:
        _RING = CeRingAllReduce(group, capacity_bytes)
    return _RING


def ce_ring() -> CeRingAllReduce | None:
    return _RING
