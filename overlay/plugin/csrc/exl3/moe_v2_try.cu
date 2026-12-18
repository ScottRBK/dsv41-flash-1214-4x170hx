// Modified 2026-12 for dsv41-flash-1214-4x170hx (from Morrowmake/vllm-cmp170hx e11b375ab9).
// moe_out_v2_try (VLLM_EXL3_MOE_V2_RING): fast EXL3 routed-expert MoE for
// decode-sized calls on Ampere (sm_80), with both 5-launch (unfolded) and
// 3-launch (folded: activation and combine folded into the gate/up and down
// lane launches) variants for uniform and mixed-width (640/512) experts,
// covering target (bits_x2 6, 4) and TP4 drafter (bits_x2 8) layers.
//
// Key sm_80 optimizations:
//   - All side stages (gate/up input H128, activation H128/SiLU, combine
//     H128/weighted sum) run in FP32 (hadamard128_warp, __expf, __fmaf_rn).
//   - Single-FP16 (hi-only) per-row power-of-2 scaled B operand + direct
//     C-accumulating MMA (mma_f16_f32_acc): up to 8 route rows packed into
//     one m16n8k16 (kGroups = 1 always), halving B traffic and accumulators
//     and removing scalar FADD + epilogue shuffle/add.
//   - Specialized bit-exact mul1 unpack for bits_x2 = 4, 6, 8.
//   - FoldGateUp & FoldDown (5 launches -> 3 launches) for both uniform and
//     mixed-width (640/512) layers via per-tile active H128 block counts,
//     fence.acq_rel.gpu + atomic completion counters + __ldcg L2 loads.
//   - Per-warp cp.async shared ring (kLaneRing) for k steps >= 384 bytes
//     (bits_x2 = 6, 8) and L2-prefetched register path for bits_x2 = 4.
#include "moe_v2_try/ops.h"
#include "moe_v2_try/common.h"
#include "moe_v2_try/codec_moe_v2.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <limits>
#include <type_traits>
#include <utility>

namespace exl3_try {
namespace moe_v2 {
namespace {

// The route + gate/up operand launch (block 0 routes with these threads; the
// other blocks run one warp per H128 block of a row).
constexpr int kRouteInputThreads = 640;
// Route kernel shared memory: three int arrays per local expert.
constexpr int64_t kMaxRouteExperts = 4096;

// Integers the route kernel writes into the workspace each call:
//   [0] local assignment count, [1] row-tile count, [2..3] unused,
//   sorted[assignments]: local assignment ids grouped by local expert,
//   tiles[assignments] (16-byte aligned): {expert, first sorted index, rows, 0},
//   experts[assignments]: the local expert of each sorted entry,
//   by_assignment[assignments]: the local expert of each assignment (-1: none),
//   tile_trellis[assignments][3] (int64), tile_columns[assignments][3]: per row
//   tile and projection the trellis address and padded_out / 16.
struct RouteLayout {
  static constexpr int64_t kHeader = 4;
  __host__ __device__ static constexpr int64_t sorted_offset() { return kHeader; }
  __host__ __device__ static constexpr int64_t tiles_offset(int64_t assignments) {
    return kHeader + (assignments + 3) / 4 * 4;
  }
  __host__ __device__ static constexpr int64_t experts_offset(int64_t assignments) {
    return tiles_offset(assignments) + 4 * assignments;
  }
  __host__ __device__ static constexpr int64_t by_assignment_offset(int64_t assignments) {
    return experts_offset(assignments) + assignments;
  }
  // Per row tile and projection: the expert's trellis address (int64, 8-byte
  // aligned) and its tile columns (padded_out / 16).
  __host__ __device__ static constexpr int64_t tile_trellis_offset(int64_t assignments) {
    return (by_assignment_offset(assignments) + assignments + 1) / 2 * 2;
  }
  __host__ __device__ static constexpr int64_t tile_columns_offset(int64_t assignments) {
    return tile_trellis_offset(assignments) + 2 * 3 * assignments;
  }
  __host__ __device__ static constexpr int64_t ints(int64_t assignments) {
    return tile_columns_offset(assignments) + 3 * assignments;
  }
};

struct Routing {
  const void* ids;
  const void* expert_map;
  const int64_t* pointers;
  const int64_t* metadata;
  int64_t global_experts;
  int64_t local_experts;
  int64_t topk;
  bool ids64;
  bool map64;
};

__device__ __forceinline__ int64_t integer_at(const void* ptr, bool wide, int64_t i) {
  return wide ? static_cast<const int64_t*>(ptr)[i]
              : static_cast<const int32_t*>(ptr)[i];
}
__device__ __forceinline__ int64_t local_expert(const Routing& routing, int64_t assignment) {
  const int64_t global = integer_at(routing.ids, routing.ids64, assignment);
  if (global < 0 || global >= routing.global_experts) return -1;
  const int64_t local = integer_at(routing.expert_map, routing.map64, global);
  return local >= 0 && local < routing.local_experts ? local : -1;
}
// [trellis, suh, svh] of one projection of one local expert.
__device__ __forceinline__ const int64_t* expert_pointers(const Routing& routing,
                                                          int64_t expert, int projection) {
  return routing.pointers + expert * 9 + projection * 3;
}
__device__ __forceinline__ const half* expert_suh(const Routing& routing, int64_t expert,
                                                  int projection) {
  return reinterpret_cast<const half*>(expert_pointers(routing, expert, projection)[1]);
}
__device__ __forceinline__ const half* expert_svh(const Routing& routing, int64_t expert,
                                                  int projection) {
  return reinterpret_cast<const half*>(expert_pointers(routing, expert, projection)[2]);
}

// Exclusive block-wide scan of two counters; also returns the totals.
__device__ __forceinline__ void block_scan2(int a, int b, int& a_before, int& b_before,
                                            int& a_total, int& b_total) {
  __shared__ int warp_a[32];
  __shared__ int warp_b[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  int x = a;
  int y = b;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int xu = __shfl_up_sync(0xffffffffu, x, d);
    const int yu = __shfl_up_sync(0xffffffffu, y, d);
    if (lane >= d) {
      x += xu;
      y += yu;
    }
  }
  if (lane == 31) {
    warp_a[warp] = x;
    warp_b[warp] = y;
  }
  __syncthreads();
  if (warp == 0) {
    int wx = lane < warps ? warp_a[lane] : 0;
    int wy = lane < warps ? warp_b[lane] : 0;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int xu = __shfl_up_sync(0xffffffffu, wx, d);
      const int yu = __shfl_up_sync(0xffffffffu, wy, d);
      if (lane >= d) {
        wx += xu;
        wy += yu;
      }
    }
    warp_a[lane] = wx;
    warp_b[lane] = wy;
  }
  __syncthreads();
  a_before = x - a + (warp > 0 ? warp_a[warp - 1] : 0);
  b_before = y - b + (warp > 0 ? warp_b[warp - 1] : 0);
  a_total = warp_a[warps - 1];
  b_total = warp_b[warps - 1];
}

// Bit-exact contiguous-layout H128 warp transform: lane holds 4 contiguous
// columns c = 4 * lane + i (i = 0..3). Performs the EXACT same 7 Walsh-Hadamard
// butterfly stages in bit order 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 as
// hadamard128_warp (0 ULP difference), enabling float4 / uint2 vectorized IO!
__device__ __forceinline__ void hadamard128_warp_contig(float (&v)[4], int lane) {
  // Stage 0 (bit 0 = i & 1) and Stage 1 (bit 1 = i & 2) in registers.
  const float a0 = __fadd_rn(v[0], v[1]);
  const float a1 = __fsub_rn(v[0], v[1]);
  const float a2 = __fadd_rn(v[2], v[3]);
  const float a3 = __fsub_rn(v[2], v[3]);
  v[0] = __fadd_rn(a0, a2);
  v[1] = __fadd_rn(a1, a3);
  v[2] = __fsub_rn(a0, a2);
  v[3] = __fsub_rn(a1, a3);
  // Stages 2..6 (bits 2..6 = lane bits 0..4) via warp XOR shuffles.
#pragma unroll
  for (int distance = 1; distance < 32; distance <<= 1) {
    const bool upper = (lane & distance) != 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float other = __shfl_xor_sync(0xffffffffu, v[i], distance);
      v[i] = upper ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(v[i], kH128Scale);
}

__device__ __forceinline__ void load_half4_f32(const half* ptr, float (&out)[4]) {
  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  out[0] = f0.x;
  out[1] = f0.y;
  out[2] = f1.x;
  out[3] = f1.y;
}

__device__ __forceinline__ void load_bf16x4_f32(const __nv_bfloat16* ptr, float (&out)[4]) {
  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  out[0] = f0.x;
  out[1] = f0.y;
  out[2] = f1.x;
  out[3] = f1.y;
}

// Fast O(1)-in-experts warp-parallel bitonic sort routing for decode
// (assignments <= 64, e.g., M <= 10 at topk=6): zero 384-expert scans, zero
// shared atomics, zero binary searches, zero duplicate global reads.
template <int kBitsX2>
__device__ __forceinline__ void route_block_fast64(
    const Routing& routing, int64_t assignments, int block_rows, int* table,
    uint32_t* sh_key, uint32_t* sh_mask) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  int* by_assignment = table + RouteLayout::by_assignment_offset(assignments);

  uint32_t key = 0xFFFFFFFFu;
  if (tid < 64) {
    if (tid < assignments) {
      const int64_t e = local_expert(routing, tid);
      by_assignment[tid] = static_cast<int>(e);
      if (e >= 0) {
        key = (static_cast<uint32_t>(e) << 8) | static_cast<uint32_t>(tid);
      }
    }
    // 64-element bitonic sort: stages size = 2, 4, 8, 16, 32 purely in-warp!
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
      const bool dir = ((tid & size) == 0);
#pragma unroll
      for (int stride = size >> 1; stride >= 1; stride >>= 1) {
        const uint32_t other = __shfl_xor_sync(0xffffffffu, key, stride);
        const bool is_lo = ((tid & stride) == 0);
        const bool want_min = (is_lo == dir);
        key = want_min ? min(key, other) : max(key, other);
      }
    }
    sh_key[tid] = key;
  }
  __syncthreads();

  // Stage size = 64: cross-warp compare at stride = 32, then in-warp 16..1 (all ascending).
  if (tid < 64) {
    const uint32_t other32 = sh_key[tid ^ 32];
    key = (tid < 32) ? min(key, other32) : max(key, other32);
#pragma unroll
    for (int stride = 16; stride >= 1; stride >>= 1) {
      const uint32_t other = __shfl_xor_sync(0xffffffffu, key, stride);
      const bool is_lo = ((tid & stride) == 0);
      key = is_lo ? min(key, other) : max(key, other);
    }
    sh_key[tid] = key;
    const uint32_t vmask = __ballot_sync(0xffffffffu, key != 0xFFFFFFFFu);
    if (lane == 0) sh_mask[warp] = vmask;
  }
  __syncthreads();

  int row_total = 0;
  uint32_t e_i = 0u;
  if (tid < 64) {
    const uint64_t valid_mask =
        (static_cast<uint64_t>(sh_mask[1]) << 32) | static_cast<uint64_t>(sh_mask[0]);
    row_total = __popcll(valid_mask);
    const bool valid = (tid < row_total);
    e_i = valid ? (key >> 8) : 0u;
    const bool is_run_start = valid && (tid == 0 || (sh_key[tid - 1] >> 8) != e_i);
    const uint32_t rsmask = __ballot_sync(0xffffffffu, is_run_start);
    if (lane == 0) sh_mask[2 + warp] = rsmask;
  }
  __syncthreads();

  bool is_tile_start = false;
  uint64_t starts = 0ull;
  if (tid < 64) {
    starts = (static_cast<uint64_t>(sh_mask[3]) << 32) | static_cast<uint64_t>(sh_mask[2]);
    if (tid < row_total) {
      int* sorted = table + RouteLayout::sorted_offset();
      int* sorted_experts = table + RouteLayout::experts_offset(assignments);
      sorted[tid] = static_cast<int>(key & 0xFFu);
      sorted_experts[tid] = static_cast<int>(e_i);
      const uint64_t mask_le =
          starts & ((tid == 63) ? ~0ull : ((1ull << (tid + 1)) - 1ull));
      const int run_start = 63 - __clzll(mask_le);
      is_tile_start = ((tid - run_start) % block_rows) == 0;
    }
    const uint32_t tsmask = __ballot_sync(0xffffffffu, is_tile_start);
    if (lane == 0) sh_mask[warp] = tsmask;
  }
  __syncthreads();

  if (tid < 64) {
    const uint64_t tile_starts =
        (static_cast<uint64_t>(sh_mask[1]) << 32) | static_cast<uint64_t>(sh_mask[0]);
    const int tile_total = __popcll(tile_starts);
    if (tid == 0) {
      table[0] = row_total;
      table[1] = tile_total;
    }
    if (is_tile_start) {
      const int t = __popcll(tile_starts & ((1ull << tid) - 1ull));
      const uint64_t mask_gt = (tid == 63) ? 0ull : (starts >> (tid + 1));
      const int run_end = (mask_gt == 0ull) ? row_total : (tid + 1 + __ffsll(mask_gt) - 1);
      const int tile_rows = min(block_rows, run_end - tid);
      int4* tile_table = reinterpret_cast<int4*>(table + RouteLayout::tiles_offset(assignments));
      tile_table[t] = make_int4(static_cast<int>(e_i), tid, tile_rows, 0);
      int64_t* tile_trellis = reinterpret_cast<int64_t*>(
          table + RouteLayout::tile_trellis_offset(assignments));
      int* tile_columns = table + RouteLayout::tile_columns_offset(assignments);
#pragma unroll
      for (int q = 0; q < 3; ++q) {
        const int64_t* meta = routing.metadata + int64_t(e_i) * 12 + q * 4;
        const int64_t trellis_addr = routing.pointers[int64_t(e_i) * 9 + q * 3];
        if (meta[2] != kBitsX2 || meta[3] != 2 ||
            (static_cast<uintptr_t>(trellis_addr) & 15) != 0) {
          __trap();
        }
        tile_trellis[t * 3 + q] = trellis_addr;
        tile_columns[t * 3 + q] = static_cast<int>(meta[1] / 16);
      }
    }
  }
}

// Groups the local assignments by local expert into tiles of up to
// block_rows rows (one block, every call), records each sorted entry's
// expert and each assignment's expert, and each row tile's trellis address
// and tile columns per projection. A matrix not stored as bits_x2 kBitsX2 /
// codebook 2 traps.
template <int kBitsX2>
__device__ __forceinline__ void route_block(const Routing& routing, int64_t assignments,
                                            int block_rows, int* table,
                                            uint32_t* fast_key, uint32_t* fast_mask) {
  if (assignments <= 64) {
    route_block_fast64<kBitsX2>(routing, assignments, block_rows, table, fast_key, fast_mask);
    return;
  }
  extern __shared__ int route_shared[];
  const int experts = static_cast<int>(routing.local_experts);
  int* cursor = route_shared;              // counts, then fill cursors
  int* row_begin = cursor + experts;
  int* tile_begin = row_begin + experts;   // experts + 1 entries
  for (int e = threadIdx.x; e < experts; e += blockDim.x) cursor[e] = 0;
  __syncthreads();
  int* by_assignment = table + RouteLayout::by_assignment_offset(assignments);
  // assignments <= kLaneMaxAssignments (1024) and blockDim.x == 640 => at most 2 per thread.
  int cached_e[2] = {-1, -1};
  int n_cached = 0;
  for (int64_t a = threadIdx.x; a < assignments; a += blockDim.x) {
    const int e = static_cast<int>(local_expert(routing, a));
    by_assignment[a] = e;
    if (n_cached < 2) cached_e[n_cached++] = e;
    if (e >= 0) atomicAdd(&cursor[e], 1);
  }
  __syncthreads();
  const int per = (experts + blockDim.x - 1) / blockDim.x;
  const int e0 = min(experts, static_cast<int>(threadIdx.x) * per);
  const int e1 = min(experts, e0 + per);
  int rows = 0;
  int tiles = 0;
  for (int e = e0; e < e1; ++e) {
    rows += cursor[e];
    tiles += (cursor[e] + block_rows - 1) / block_rows;
  }
  int row_at, tile_at, row_total, tile_total;
  block_scan2(rows, tiles, row_at, tile_at, row_total, tile_total);
  for (int e = e0; e < e1; ++e) {
    const int count = cursor[e];
    row_begin[e] = row_at;
    tile_begin[e] = tile_at;
    cursor[e] = row_at;
    row_at += count;
    tile_at += (count + block_rows - 1) / block_rows;
  }
  if (threadIdx.x == 0) {
    tile_begin[experts] = tile_total;
    table[0] = row_total;
    table[1] = tile_total;
  }
  __syncthreads();
  int4* tile_table = reinterpret_cast<int4*>(table + RouteLayout::tiles_offset(assignments));
  for (int t = threadIdx.x; t < tile_total; t += blockDim.x) {
    int lo = 0;
    int hi = experts;
    while (hi - lo > 1) {
      const int mid = (lo + hi) >> 1;
      if (tile_begin[mid] <= t) lo = mid; else hi = mid;
    }
    const int first = row_begin[lo] + (t - tile_begin[lo]) * block_rows;
    const int end = lo + 1 < experts ? row_begin[lo + 1] : row_total;
    tile_table[t] = make_int4(lo, first, min(block_rows, end - first), 0);
    int64_t* tile_trellis = reinterpret_cast<int64_t*>(
        table + RouteLayout::tile_trellis_offset(assignments));
    int* tile_columns = table + RouteLayout::tile_columns_offset(assignments);
    for (int q = 0; q < 3; ++q) {
      const int64_t* meta = routing.metadata + int64_t(lo) * 12 + q * 4;
      const int64_t trellis_addr = routing.pointers[int64_t(lo) * 9 + q * 3];
      if (meta[2] != kBitsX2 || meta[3] != 2 || (static_cast<uintptr_t>(trellis_addr) & 15) != 0) {
        __trap();
      }
      tile_trellis[t * 3 + q] = trellis_addr;
      tile_columns[t * 3 + q] = static_cast<int>(meta[1] / 16);
    }
  }
  int* sorted = table + RouteLayout::sorted_offset();
  int* sorted_experts = table + RouteLayout::experts_offset(assignments);
  int idx = 0;
  for (int64_t a = threadIdx.x; a < assignments; a += blockDim.x) {
    const int e = (idx < 2) ? cached_e[idx++] : static_cast<int>(local_expert(routing, a));
    if (e >= 0) {
      const int at = atomicAdd(&cursor[e], 1);
      sorted[at] = static_cast<int>(a);
      sorted_experts[at] = e;
    }
  }
}

__device__ __forceinline__ float silu_f32(float g) {
  return g / __fadd_rn(1.0f, __expf(-g));
}

// Lane order of a K-long row (MMA B operand): k step k / 16, then lane t's k
// values 2t, 2t + 1, 2t + 8, 2t + 9 (t = (k % 8) / 2).
__device__ __forceinline__ int64_t lane_position(int64_t k) {
  const int kk = static_cast<int>(k & 15);
  return (k & ~int64_t(15)) + ((kk & 7) >> 1) * 4 + ((kk >> 3) << 1) + (kk & 1);
}

// Single-FP16 (hi-only) tensor-core B operand: e per scale group puts
// max |v| 2^e in [2^14, 2^15) (2^e and 2^-e stay normal FP32), hi = f16(v 2^e)
// (exact power-of-2 scaling), stored at lane_position(k).
template <int kVals>
__device__ __forceinline__ float warp_peak(const float (&v)[kVals]) {
  float peak = 0.0f;
#pragma unroll
  for (int i = 0; i < kVals; ++i) peak = fmaxf(peak, fabsf(v[i]));
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
  return peak;
}
__device__ __forceinline__ int halves_exponent(float peak) {
  const int biased = static_cast<int>(__float_as_uint(peak) >> 23);
  return peak == 0.0f ? 0 : min(141 - biased, 126);
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d));
  return v;
}

// The lane's values at k = first + lane + 32 i, scaled by 2^e, stored as FP16.
// Returns the exact FP32 sum of the stored FP16 values so the deferred mul1
// bias cancels the 1024*scale DC offset to 0 ULP.
template <int kVals>
__device__ __forceinline__ float store_scaled_hi(const float (&v)[kVals], int lane, int first,
                                                 int e, __half* hi) {
  const float scale = __uint_as_float(uint32_t(127 + e) << 23);
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < kVals; ++i) {
    const int64_t at = lane_position(first + lane + 32 * i);
    const __half h = __float2half_rn(__fmul_rn(v[i], scale));
    hi[at] = h;
    s = __fadd_rn(s, __half2float(h));
  }
  return s;
}

// Contiguous-layout counterpart of store_scaled_hi: lane holds columns
// first + 4 * lane + {0, 1, 2, 3}. Permutes 4 halves within each 4-lane group
// to exact MMA lane_position(k) order and emits ONE coalesced 64-bit uint2
// (STG.E.64) store per lane!
__device__ __forceinline__ float store_scaled_hi_contig(
    const float (&v)[4], int lane, int first, int e, __half* hi) {
  const float scale = __uint_as_float(uint32_t(127 + e) << 23);
  const __half h0 = __float2half_rn(__fmul_rn(v[0], scale));
  const __half h1 = __float2half_rn(__fmul_rn(v[1], scale));
  const __half h2 = __float2half_rn(__fmul_rn(v[2], scale));
  const __half h3 = __float2half_rn(__fmul_rn(v[3], scale));
  const float s = __fadd_rn(__fadd_rn(__half2float(h0), __half2float(h1)),
                            __fadd_rn(__half2float(h2), __half2float(h3)));
  const __half2 hp01 = __halves2half2(h0, h1);
  const __half2 hp23 = __halves2half2(h2, h3);
  const uint32_t p01 = *reinterpret_cast<const uint32_t*>(&hp01);
  const uint32_t p23 = *reinterpret_cast<const uint32_t*>(&hp23);
  const int r = lane & 3;
  const int src_lo = (lane & ~3) + (r >> 1);
  const int src_hi = src_lo + 2;
  const uint32_t p01_lo = __shfl_sync(0xffffffffu, p01, src_lo);
  const uint32_t p23_lo = __shfl_sync(0xffffffffu, p23, src_lo);
  const uint32_t p01_hi = __shfl_sync(0xffffffffu, p01, src_hi);
  const uint32_t p23_hi = __shfl_sync(0xffffffffu, p23, src_hi);
  const uint32_t w0 = (r & 1) ? p23_lo : p01_lo;
  const uint32_t w1 = (r & 1) ? p23_hi : p01_hi;
  reinterpret_cast<uint2*>(hi + first)[lane] = make_uint2(w0, w1);
  return s;
}

// Where the down GEMM wants its input: per assignment single-FP16 row of ipad
// halves, one (2^-e * kMul1Scale) per (assignment, down K slice), and one
// deferred mul1 bias term (2^-e * kMul1Bias * sum_x) per assignment.
struct DownHalves {
  __half* halves;
  float* unscale;
  float* bias;
};

template <bool kL2>
__device__ __forceinline__ float load_partial(const float* at) {
  if constexpr (kL2) {
    return __ldcg(at);
  } else {
    return __ldg(at);
  }
}

// One task: routing entry at sorted position pos, 128-column block `block`;
// returns false past the routed count, else the FP32 transformed values
// (lane holds columns block * 128 + lane + 32 i) and the assignment.
// kL2: partials were written by other warps in the same launch (folded path)
// and are read past L1 via __ldcg.
// kMixed: each expert is intermediate or intermediate - 128 wide; a block past
// the expert's width reads nothing and returns zeros.
template <int kSlices, bool kL2 = false, bool kMixed = false>
__device__ __forceinline__ bool activation_block(const Routing& routing, const int* table,
                                                 int64_t assignments, int64_t intermediate,
                                                 int64_t ipad, const float* gate, const float* up,
                                                 const float* gate_up_bias, int64_t slice_stride,
                                                 int64_t pos, int64_t block, int lane, float limit,
                                                 float (&v)[4], int64_t& assignment) {
  const int* sorted = table + RouteLayout::sorted_offset();
  const int* sorted_experts = table + RouteLayout::experts_offset(assignments);
  const int count = __ldg(table);
  assignment = __ldg(sorted + pos);
  const int64_t expert = __ldg(sorted_experts + pos);
  if (pos >= count) return false;
  if constexpr (kMixed) {
    if (block * 128 >= __ldg(routing.metadata + expert * 12 + 1)) {
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = 0.0f;
      return true;
    }
  }
  const int64_t base = block * 128 + lane;
  const half* gate_svh = expert_svh(routing, expert, 0);
  const half* up_svh = expert_svh(routing, expert, 1);
  const half* down_suh = expert_suh(routing, expert, 2);
  float gate_scale[4];
  float up_scale[4];
  float down_scale[4];
  float g[4];
  float u[4];
  constexpr int kChunk = kSlices < 8 ? kSlices : 8;
  static_assert(kSlices % kChunk == 0, "whole chunks of slices");
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    gate_scale[i] = __half2float(gate_svh[base + 32 * i]);
    up_scale[i] = __half2float(up_svh[base + 32 * i]);
    down_scale[i] = __half2float(down_suh[base + 32 * i]);
  }
#pragma unroll
  for (int s0 = 0; s0 < kSlices; s0 += kChunk) {
    float gs[kChunk][4];
    float us[kChunk][4];
#pragma unroll
    for (int s = 0; s < kChunk; ++s) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        gs[s][i] = load_partial<kL2>(gate + (s0 + s) * slice_stride + assignment * ipad + base + 32 * i);
        us[s][i] = load_partial<kL2>(up + (s0 + s) * slice_stride + assignment * ipad + base + 32 * i);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int s = 0; s < kChunk; ++s) {
        if (s0 + s == 0) {
          g[i] = gs[0][i];
          u[i] = us[0][i];
        } else {
          g[i] = __fadd_rn(g[i], gs[s][i]);
          u[i] = __fadd_rn(u[i], us[s][i]);
        }
      }
    }
  }
  const float g_bias = __ldg(gate_up_bias + assignment * 2);
  const float u_bias = __ldg(gate_up_bias + assignment * 2 + 1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    g[i] = __fadd_rn(g[i], g_bias);
    u[i] = __fadd_rn(u[i], u_bias);
  }
  hadamard128_warp(g, lane);
  hadamard128_warp(u, lane);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int64_t col = base + 32 * i;
    float gv = __fmul_rn(g[i], gate_scale[i]);
    float uv = __fmul_rn(u[i], up_scale[i]);
    v[i] = 0.0f;
    if (col < intermediate) {
      swiglu_clamp(gv, uv, limit);
      v[i] = __fmul_rn(__fmul_rn(silu_f32(gv), uv), down_scale[i]);
    }
  }
  hadamard128_warp(v, lane);
  return true;
}

template <int kSlices, int kRowBlocks>
constexpr int activate_slice_workers() {
  constexpr int kMaxSW = 32 / kRowBlocks;
  return (kMaxSW >= 4 && kSlices % 4 == 0) ? 4
       : (kMaxSW >= 2 && kSlices % 2 == 0) ? 2 : 1;
}

// Unfolded activation stage: multi-warp-per-block float4 (LDG.E.128) slice
// reduction, vectorized uint2 (4x half) scale loads, bit-exact contiguous
// H128, row peak reduction, and vectorized uint2 (4x half) lane-ordered store.
template <int kSlices, int kRowBlocks, bool kMixed = false>
__global__ void __launch_bounds__(32 * kRowBlocks * activate_slice_workers<kSlices, kRowBlocks>(), 2)
activate_down_row(Routing routing, const int* table, int64_t assignments, int64_t intermediate,
                  int64_t ipad, const float* __restrict__ gate, const float* __restrict__ up,
                  const float* __restrict__ gate_up_bias, int64_t slice_stride,
                  DownHalves halves, int down_slices, float limit) {
  constexpr int kSW = activate_slice_workers<kSlices, kRowBlocks>();
  constexpr int kSlicesPerW = kSlices / kSW;
  __shared__ float warp_peaks[kRowBlocks];
  __shared__ float warp_sums[kRowBlocks];
  // Partial float4 sums from slice workers sw = 1..kSW-1 (zero bank conflicts).
  __shared__ __align__(16) float4 sh_part[(kSW > 1 ? (kSW - 1) : 1)][kRowBlocks][2][32];

  const int lane = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
  const int block = warp_id % kRowBlocks;
  const int sw = warp_id / kRowBlocks;
  const int* sorted = table + RouteLayout::sorted_offset();
  const int* sorted_experts = table + RouteLayout::experts_offset(assignments);
  const int count = __ldg(table);

  for (int64_t pos = blockIdx.x; pos < assignments; pos += gridDim.x) {
    if (pos >= count) break;
    const int64_t assignment = __ldg(sorted + pos);
    const int64_t expert = __ldg(sorted_experts + pos);
    const bool active_block =
        !kMixed || (block * 128 < __ldg(routing.metadata + expert * 12 + 1));

    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float gate_scale[4];
    float up_scale[4];
    float down_scale[4];

    if (active_block) {
      const int64_t col_off = block * 128 + 4 * lane;
      const int64_t base_idx = assignment * ipad + col_off;
      const int s_start = sw * kSlicesPerW;

      // Issue all slice float4 loads in chunks of 4 (<= 32 regs, full MLP!).
      constexpr int kChunk = (kSlicesPerW < 4) ? kSlicesPerW : 4;
      static_assert(kSlicesPerW % kChunk == 0, "whole chunks per slice worker");
#pragma unroll
      for (int s0 = 0; s0 < kSlicesPerW; s0 += kChunk) {
        float4 gf[kChunk];
        float4 uf[kChunk];
#pragma unroll
        for (int s = 0; s < kChunk; ++s) {
          const int64_t off = (s_start + s0 + s) * slice_stride + base_idx;
          gf[s] = __ldg(reinterpret_cast<const float4*>(gate + off));
          uf[s] = __ldg(reinterpret_cast<const float4*>(up + off));
        }
#pragma unroll
        for (int s = 0; s < kChunk; ++s) {
          if (s0 + s == 0) {
            g[0] = gf[s].x; g[1] = gf[s].y; g[2] = gf[s].z; g[3] = gf[s].w;
            u[0] = uf[s].x; u[1] = uf[s].y; u[2] = uf[s].z; u[3] = uf[s].w;
          } else {
            g[0] = __fadd_rn(g[0], gf[s].x); g[1] = __fadd_rn(g[1], gf[s].y);
            g[2] = __fadd_rn(g[2], gf[s].z); g[3] = __fadd_rn(g[3], gf[s].w);
            u[0] = __fadd_rn(u[0], uf[s].x); u[1] = __fadd_rn(u[1], uf[s].y);
            u[2] = __fadd_rn(u[2], uf[s].z); u[3] = __fadd_rn(u[3], uf[s].w);
          }
        }
      }
      if (sw == 0) {
        load_half4_f32(expert_svh(routing, expert, 0) + col_off, gate_scale);
        load_half4_f32(expert_svh(routing, expert, 1) + col_off, up_scale);
        load_half4_f32(expert_suh(routing, expert, 2) + col_off, down_scale);
      } else if constexpr (kSW > 1) {
        sh_part[sw - 1][block][0][lane] = make_float4(g[0], g[1], g[2], g[3]);
        sh_part[sw - 1][block][1][lane] = make_float4(u[0], u[1], u[2], u[3]);
      }
    }
    if constexpr (kSW > 1) __syncthreads();

    float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (sw == 0) {
      if (active_block) {
        if constexpr (kSW > 1) {
#pragma unroll
          for (int w = 0; w < kSW - 1; ++w) {
            const float4 gp = sh_part[w][block][0][lane];
            const float4 up_v = sh_part[w][block][1][lane];
            g[0] = __fadd_rn(g[0], gp.x); g[1] = __fadd_rn(g[1], gp.y);
            g[2] = __fadd_rn(g[2], gp.z); g[3] = __fadd_rn(g[3], gp.w);
            u[0] = __fadd_rn(u[0], up_v.x); u[1] = __fadd_rn(u[1], up_v.y);
            u[2] = __fadd_rn(u[2], up_v.z); u[3] = __fadd_rn(u[3], up_v.w);
          }
        }
        const float g_bias = __ldg(gate_up_bias + assignment * 2);
        const float u_bias = __ldg(gate_up_bias + assignment * 2 + 1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          g[i] = __fadd_rn(g[i], g_bias);
          u[i] = __fadd_rn(u[i], u_bias);
        }
        hadamard128_warp_contig(g, lane);
        hadamard128_warp_contig(u, lane);
        const int64_t col_off = block * 128 + 4 * lane;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float gv = __fmul_rn(g[i], gate_scale[i]);
          float uv = __fmul_rn(u[i], up_scale[i]);
          if (col_off + i < intermediate) {
            swiglu_clamp(gv, uv, limit);
            f[i] = __fmul_rn(__fmul_rn(silu_f32(gv), uv), down_scale[i]);
          }
        }
        hadamard128_warp_contig(f, lane);
      }
      const float peak = warp_peak(f);
      if (lane == 0) warp_peaks[block] = peak;
    }
    __syncthreads();

    if (sw == 0) {
      float row_peak = 0.0f;
#pragma unroll
      for (int w = 0; w < kRowBlocks; ++w) row_peak = fmaxf(row_peak, warp_peaks[w]);
      const int e = halves_exponent(row_peak);
      __half* hi = halves.halves + assignment * ipad;
      const float wsum = warp_sum(store_scaled_hi_contig(f, lane, block * 128, e, hi));
      if (lane == 0) warp_sums[block] = wsum;
    }
    __syncthreads();

    if (sw == 0 && block == 0) {
      float row_peak = 0.0f;
#pragma unroll
      for (int w = 0; w < kRowBlocks; ++w) row_peak = fmaxf(row_peak, warp_peaks[w]);
      const int e = halves_exponent(row_peak);
      const float unscale_val = __uint_as_float(uint32_t(127 - e) << 23);
      if (lane < down_slices) {
        halves.unscale[assignment * down_slices + lane] = __fmul_rn(unscale_val, kMul1Scale);
      }
      if (lane == 0) {
        float total_sum = 0.0f;
#pragma unroll
        for (int w = 0; w < kRowBlocks; ++w) total_sum = __fadd_rn(total_sum, warp_sums[w]);
        halves.bias[assignment] = __fmul_rn(__fmul_rn(unscale_val, total_sum), kMul1Bias);
      }
    }
    if (pos + gridDim.x < assignments) __syncthreads();
  }
}

__device__ __forceinline__ void store_out(float* out, float sum) { *out = sum; }
__device__ __forceinline__ void store_out(__nv_bfloat16* out, float sum) {
  *out = __float2bfloat16_rn(sum);
}
__device__ __forceinline__ void store_out4(float* out, int64_t base, int lane, float4 s,
                                           int64_t hidden) {
  if (base + 128 <= hidden && ((reinterpret_cast<uintptr_t>(out + base) & 15) == 0)) {
    reinterpret_cast<float4*>(out + base)[lane] = s;
  } else {
    const int64_t c = base + 4 * lane;
    if (c + 0 < hidden) out[c + 0] = s.x;
    if (c + 1 < hidden) out[c + 1] = s.y;
    if (c + 2 < hidden) out[c + 2] = s.z;
    if (c + 3 < hidden) out[c + 3] = s.w;
  }
}
__device__ __forceinline__ void store_out4(__nv_bfloat16* out, int64_t base, int lane, float4 s,
                                           int64_t hidden) {
  if (base + 128 <= hidden && ((reinterpret_cast<uintptr_t>(out + base) & 7) == 0)) {
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(s.x, s.y);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(s.z, s.w);
    reinterpret_cast<uint2*>(out + base)[lane] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&b01),
        *reinterpret_cast<const uint32_t*>(&b23));
  } else {
    const int64_t c = base + 4 * lane;
    if (c + 0 < hidden) out[c + 0] = __float2bfloat16_rn(s.x);
    if (c + 1 < hidden) out[c + 1] = __float2bfloat16_rn(s.y);
    if (c + 2 < hidden) out[c + 2] = __float2bfloat16_rn(s.z);
    if (c + 3 < hidden) out[c + 3] = __float2bfloat16_rn(s.w);
  }
}

constexpr int kCombineMaxThreads = 1024;
size_t combine_shared_bytes(int64_t topk) {
  return size_t(topk) * (128 * sizeof(float) + sizeof(float) + sizeof(int));
}
template <int kSlices, class OutT, int kMaxThreads = kCombineMaxThreads, int kMinBlocks = 1>
__global__ void __launch_bounds__(kMaxThreads, kMinBlocks)
combine_routes(const float* __restrict__ down, const float* __restrict__ down_bias,
               const float* __restrict__ weights, Routing routing,
               const int* __restrict__ table, int64_t rows, int64_t hidden, int64_t hpad,
               int64_t slice_stride, OutT* __restrict__ out) {
  extern __shared__ __align__(16) unsigned char combine_shared[];
  const int64_t topk = routing.topk;
  float* values = reinterpret_cast<float*>(combine_shared);      // [topk][128]
  float* route_weight = values + topk * 128;
  int* route_local = reinterpret_cast<int*>(route_weight + topk);
  const int* by_assignment = table + RouteLayout::by_assignment_offset(rows * topk);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t blocks = hpad / 128;
  const int64_t total_tasks = rows * blocks;
  for (int64_t task = blockIdx.x; task < total_tasks; task += gridDim.x) {
    const int64_t row = task / blocks;
    const int64_t col0 = (task % blocks) * 128;
    for (int64_t r = warp; r < topk; r += blockDim.x / 32) {
      const int64_t assignment = row * topk + r;
      const int64_t expert = __ldg(by_assignment + assignment);
      if (lane == 0) {
        route_local[r] = expert >= 0;
        route_weight[r] = __ldg(weights + assignment);
      }
      if (expert < 0) continue;
      const half* svh = expert_svh(routing, expert, 2);
      const int64_t col_off = col0 + 4 * lane;
      float4 v[kSlices];
#pragma unroll
      for (int s = 0; s < kSlices; ++s) {
        v[s] = __ldg(reinterpret_cast<const float4*>(
            down + s * slice_stride + assignment * hpad + col_off));
      }
      float scale[4];
      load_half4_f32(svh + col_off, scale);
      const float dbias = __ldg(down_bias + assignment);
      float x[4] = {v[0].x, v[0].y, v[0].z, v[0].w};
#pragma unroll
      for (int s = 1; s < kSlices; ++s) {
        x[0] = __fadd_rn(x[0], v[s].x);
        x[1] = __fadd_rn(x[1], v[s].y);
        x[2] = __fadd_rn(x[2], v[s].z);
        x[3] = __fadd_rn(x[3], v[s].w);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) x[i] = __fadd_rn(x[i], dbias);
      hadamard128_warp_contig(x, lane);
      reinterpret_cast<float4*>(values + r * 128)[lane] = make_float4(
          __fmul_rn(x[0], scale[0]),
          __fmul_rn(x[1], scale[1]),
          __fmul_rn(x[2], scale[2]),
          __fmul_rn(x[3], scale[3]));
    }
    __syncthreads();
    if (warp == 0) {
      float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int64_t r = 0; r < topk; ++r) {
        if (route_local[r]) {
          const float w = route_weight[r];
          const float4 val = reinterpret_cast<const float4*>(values + r * 128)[lane];
          sum.x = __fmaf_rn(val.x, w, sum.x);
          sum.y = __fmaf_rn(val.y, w, sum.y);
          sum.z = __fmaf_rn(val.z, w, sum.z);
          sum.w = __fmaf_rn(val.w, w, sum.w);
        }
      }
      store_out4(out + row * hidden, col0, lane, sum, hidden);
    }
    if (task + gridDim.x < total_tasks) __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// Lane-tile expert GEMM (codebook 2, one bits_x2 per instance).
//
// Each warp computes kNT output n16 tiles x one K slice of one route tile
// (up to kLaneRows = 8 route rows packed directly into ONE m16n8k16 MMA with
// single-FP16 hi-only B operand and direct C accumulation via mma_f16_f32_acc).
constexpr int kLaneRows = 8;                    // route rows per tile (fits 1 m16n8k16!)
constexpr int64_t kLaneMaxAssignments = 1024;   // routed rows the workspace layout covers
constexpr int kLaneThreads = 256;
constexpr int kLaneAhead = 3;                   // k steps prefetched to L2 (register loads)
enum LaneLoad { kLaneHalves, kLaneWords, kLaneRing };
constexpr int lane_step_bytes(int nt, int bits_x2) { return nt * 16 * bits_x2; }
constexpr bool lane_uses_ring(int nt, int bits_x2) { return lane_step_bytes(nt, bits_x2) >= 384; }
constexpr int lane_stages(int nt, int bits_x2) {
  int stages = 4;
  while (stages > 2 && lane_step_bytes(nt, bits_x2) * stages * (kLaneThreads / 32) > 65536) {
    stages /= 2;
  }
  return stages;
}
constexpr int lane_ring_bytes(int nt, int bits_x2) {
  return lane_uses_ring(nt, bits_x2)
             ? lane_stages(nt, bits_x2) * lane_step_bytes(nt, bits_x2) * (kLaneThreads / 32)
             : 0;
}

struct LaneProblem {
  const int* table;
  int64_t assignments;       // routing table capacity
  int k_tiles;               // K / 16
  int n_tiles;               // N / 16
  int projections;           // 2: gate (out0) and up (out1); 1: down (out0)
  int first_projection;
  float* out0;               // [slice][assignment][N] partials
  float* out1;
  int64_t slice_stride;
  // B operand: per (assignment, projection) single-FP16 (hi-only) row of K
  // halves in lane order, and 2^-e per (assignment, projection, K slice).
  const __half* halves;
  const float* unscale;
};

// Direct C-accumulating m16n8k16 FP16 -> FP32 MMA: d = a * b + d.
__device__ __forceinline__ void mma_f16_f32_acc(const uint32_t (&a)[4], uint2 b, float (&d)[4]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}

// One warp: kNT output n16 tiles x kt_len k16 steps of one route tile (1..8
// rows in one m16n8k16 group; row_of: lane r holds tile row r's assignment).
// Uses deferred mul1 scale/bias (no HFMA2 in K-loop) and double-buffered ring
// word registers (wbuf[2]) to keep register count low (56 regs NT=4 / 72 NT=8).
template <int kNT, int kBitsX2, int kLoad, bool kUnroll4>
__device__ __forceinline__ void lane_tiles(const LaneProblem& p, int pi, int slice, int slices,
                                           int kt_len, int row_of, int rows,
                                           const uint16_t* trellis, int64_t tiles_n, int n0,
                                           int lane, const LaneWindow<kBitsX2>& window,
                                           unsigned char* ring, float* out) {
  using Ring = TileRing<kBitsX2>;
  constexpr int kTileWords = Ring::kTileHalfwords / 2;
  constexpr int kStepBytes = lane_step_bytes(kNT, kBitsX2);
  constexpr int kLaneStages = lane_stages(kNT, kBitsX2);
  const int kt0 = slice * kt_len;
  const int64_t row_halves = int64_t(p.k_tiles) * 16;
  const int t = lane & 3;
  const int gq = lane >> 2;
  const bool bok = gq < rows;
  const int64_t b_assign = __shfl_sync(0xffffffffu, row_of, bok ? gq : 0);
  const uint2* bsrc = reinterpret_cast<const uint2*>(
                          p.halves + (b_assign * p.projections + pi) * row_halves + kt0 * 16) +
                      t;
  const uint16_t* step = trellis + (int64_t(kt0) * tiles_n + n0) * Ring::kTileHalfwords;
  const int64_t stride = tiles_n * Ring::kTileHalfwords;
  const int shift = window.shift;
  const int rshift = 27 - shift;
  float acc[kNT][4];
#pragma unroll
  for (int j = 0; j < kNT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
  }
  uint2 bnext = bok ? __ldg(bsrc) : make_uint2(0u, 0u);

  if constexpr (kLoad == kLaneRing) {
    const uint32_t ring_at = static_cast<uint32_t>(__cvta_generic_to_shared(ring));
    const uint32_t wr_base = ring_at + lane * 16;
    const char* fill = reinterpret_cast<const char*>(step) + lane * 16;
    const int64_t stride_bytes = stride * 2;
    uint32_t rd[Ring::kLoadWords];
#pragma unroll
    for (int i = 0; i < Ring::kLoadWords; ++i) rd[i] = ring_at + 4 * window.word[i];

    auto issue_stage = [&](int stage_idx) {
      const uint32_t dst = wr_base + stage_idx * kStepBytes;
#pragma unroll
      for (int c = 0; c < kStepBytes / 16; c += 32) {
        if (c + lane < kStepBytes / 16) {
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst + c * 16),
                       "l"(fill + c * 16));
        }
      }
      asm volatile("cp.async.commit_group;");
      fill += stride_bytes;
    };

    if constexpr (kUnroll4 && kLaneStages == 4) {
      // 4-stage unrolled K-loop: compile-time stage offsets in LDS/LDGSTS and
      // zero inner-loop branches across the main (kt_len - 4) steps.
#pragma unroll
      for (int s = 0; s < 3; ++s) issue_stage(s);

      for (int kt = 0; kt < kt_len - 4; kt += 4) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const uint2 b = bnext;
          if (bok) bnext = __ldg(bsrc + 4 * (kt + u + 1));
          asm volatile("cp.async.wait_group 2;");
          asm volatile("bar.warp.sync -1;" ::: "memory");
          const uint32_t slot = u * kStepBytes;
          uint32_t wbuf[2][Ring::kLoadWords];
#pragma unroll
          for (int i = 0; i < Ring::kLoadWords; ++i) {
            asm volatile("ld.shared.u32 %0, [%1];" : "=r"(wbuf[0][i]) : "r"(rd[i] + slot));
          }
          issue_stage((u + 3) & 3);
#pragma unroll
          for (int j = 0; j < kNT; ++j) {
            if (j + 1 < kNT) {
#pragma unroll
              for (int i = 0; i < Ring::kLoadWords; ++i) {
                asm volatile("ld.shared.u32 %0, [%1];"
                             : "=r"(wbuf[(j + 1) & 1][i])
                             : "r"(rd[i] + slot + (j + 1) * kTileWords * 4));
              }
            }
            uint32_t a[4];
            decode_lane_fragment_mul1_raw<kBitsX2>(wbuf[j & 1], shift, rshift, a);
            mma_f16_f32_acc(a, b, acc[j]);
          }
        }
      }
      const int kt_tail = kt_len - 4;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint2 b = bnext;
        if (u < 3 && bok) bnext = __ldg(bsrc + 4 * (kt_tail + u + 1));
        if constexpr (true) {
          if (u <= 1) {
            asm volatile("cp.async.wait_group 2;");
          } else if (u == 2) {
            asm volatile("cp.async.wait_group 1;");
          } else {
            asm volatile("cp.async.wait_group 0;");
          }
        }
        asm volatile("bar.warp.sync -1;" ::: "memory");
        const uint32_t slot = u * kStepBytes;
        uint32_t wbuf[2][Ring::kLoadWords];
#pragma unroll
        for (int i = 0; i < Ring::kLoadWords; ++i) {
          asm volatile("ld.shared.u32 %0, [%1];" : "=r"(wbuf[0][i]) : "r"(rd[i] + slot));
        }
        if (u == 0) issue_stage(3);
#pragma unroll
        for (int j = 0; j < kNT; ++j) {
          if (j + 1 < kNT) {
#pragma unroll
            for (int i = 0; i < Ring::kLoadWords; ++i) {
              asm volatile("ld.shared.u32 %0, [%1];"
                           : "=r"(wbuf[(j + 1) & 1][i])
                           : "r"(rd[i] + slot + (j + 1) * kTileWords * 4));
            }
          }
          uint32_t a[4];
          decode_lane_fragment_mul1_raw<kBitsX2>(wbuf[j & 1], shift, rshift, a);
          mma_f16_f32_acc(a, b, acc[j]);
        }
      }
    } else {
      auto issue = [&](int s) {
        if (s < kt_len) {
          issue_stage(s & (kLaneStages - 1));
        } else {
          asm volatile("cp.async.commit_group;");
          fill += stride_bytes;
        }
      };
#pragma unroll
      for (int s = 0; s < kLaneStages - 1; ++s) issue(s);

#pragma unroll 1
      for (int kt = 0; kt < kt_len; ++kt) {
        const uint2 b = bnext;
        if (kt + 1 < kt_len && bok) bnext = __ldg(bsrc + 4 * (kt + 1));
        asm volatile("cp.async.wait_group %0;" ::"n"(kLaneStages - 2));
        asm volatile("bar.warp.sync -1;" ::: "memory");
        const uint32_t slot = (kt & (kLaneStages - 1)) * kStepBytes;
        uint32_t wbuf[2][Ring::kLoadWords];
#pragma unroll
        for (int i = 0; i < Ring::kLoadWords; ++i) {
          asm volatile("ld.shared.u32 %0, [%1];" : "=r"(wbuf[0][i]) : "r"(rd[i] + slot));
        }
        issue(kt + kLaneStages - 1);
#pragma unroll
        for (int j = 0; j < kNT; ++j) {
          if (j + 1 < kNT) {
#pragma unroll
            for (int i = 0; i < Ring::kLoadWords; ++i) {
              asm volatile("ld.shared.u32 %0, [%1];"
                           : "=r"(wbuf[(j + 1) & 1][i])
                           : "r"(rd[i] + slot + (j + 1) * kTileWords * 4));
            }
          }
          uint32_t a[4];
          decode_lane_fragment_mul1_raw<kBitsX2>(wbuf[j & 1], shift, rshift, a);
          mma_f16_f32_acc(a, b, acc[j]);
        }
      }
      asm volatile("cp.async.wait_all;");
      __syncwarp();
    }
  } else {
    uint32_t words[kNT][Ring::kLoadWords];
    const uint32_t* wp[Ring::kLoadWords];
#pragma unroll
    for (int i = 0; i < Ring::kLoadWords; ++i) {
      wp[i] = reinterpret_cast<const uint32_t*>(step) + window.word[i];
    }
    auto fetch = [&](int j) {
      if constexpr (kLoad == kLaneWords) {
#pragma unroll
        for (int i = 0; i < Ring::kLoadWords; ++i) words[j][i] = __ldg(wp[i] + j * kTileWords);
      } else {
        load_lane_words<kBitsX2>(step + j * Ring::kTileHalfwords, window, false, words[j]);
      }
    };
#pragma unroll
    for (int j = 0; j < kNT; ++j) fetch(j);
    const char* ahead = reinterpret_cast<const char*>(step + kLaneAhead * stride) +
                        min(lane * 128, kStepBytes - 1);
#pragma unroll 1
    for (int kt = 0; kt < kt_len; ++kt) {
      const bool more = kt + 1 < kt_len;
      const uint2 b = bnext;
      if (more && bok) bnext = __ldg(bsrc + 4 * (kt + 1));
      if (lane * 128 < kStepBytes + 127 && kt + kLaneAhead < kt_len) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(ahead));
      }
      ahead += stride * 2;
      if constexpr (kLoad == kLaneWords) {
#pragma unroll
        for (int i = 0; i < Ring::kLoadWords; ++i) wp[i] += stride / 2;
      } else {
        step += stride;
      }
#pragma unroll
      for (int j = 0; j < kNT; ++j) {
        uint32_t a[4];
        decode_lane_fragment_mul1_raw<kBitsX2>(words[j], shift, rshift, a);
        if (more) fetch(j);
        mma_f16_f32_acc(a, b, acc[j]);
      }
    }
  }

  // Every lane holds output cols (n0 + j)*16 + gq (+ 8) for rows 2*t + {0, 1}.
  const int64_t n_stride = int64_t(p.n_tiles) * 16;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int r = 2 * t + c;
    const int64_t assignment = __shfl_sync(0xffffffffu, row_of, r < rows ? r : 0);
    if (r < rows) {
      const float unscale_c = __ldg(p.unscale + (assignment * p.projections + pi) * slices + slice);
      float* dst = out + assignment * n_stride + n0 * 16 + gq;
#pragma unroll
      for (int j = 0; j < kNT; ++j) {
        dst[j * 16] = __fmul_rn(acc[j][c], unscale_c);
        dst[j * 16 + 8] = __fmul_rn(acc[j][2 + c], unscale_c);
      }
    }
  }
}



// ---------------------------------------------------------------------------
// Folded 3-launch execution (FoldGateUp & FoldDown, supporting both uniform
// and mixed-width 640/512 experts):
//   - Launch 1: route_and_gate_up_input (with fold_route_prologue)
//   - Launch 2: gate/up moe_lane_kernel + FoldGateUp (runs FP32 activation +
//               down B operand preparation as each (tile, H128 block) / tile
//               completes)
//   - Launch 3: down moe_lane_kernel + FoldDown (runs FP32 combine and writes
//               BF16 output as each (token, H128 block) completes)
// Mixed widths: each tile reads its active H128 block count from
// tile_columns[tile_index * 3] / 8 (5 for 640-wide, 4 for 512-wide); narrow
// tiles never produce or inspect block 4.
struct FoldArgs {
  Routing routing;
  int* tile_counters;       // [assignments][kRowBlocks] items, then [assignments] blocks activated
  int64_t tile_counter_ints;
  float* values;            // [assignment][ipad] activation values, FP32
  float* peaks;             // [assignment][kRowBlocks] their warp peaks
  int* token_counters;      // [token][hpad / 128] down items
  int64_t token_counter_ints;
  int* token_routes;        // [token] local routes
  DownHalves down;
  const float* gate_up_bias;
  int down_slices;
  int64_t intermediate;
  float limit;
  const float* weights;
  __nv_bfloat16* out;
  int64_t rows;
  int64_t hidden;
};

__host__ __device__ constexpr int64_t fold_ints(int64_t rows, int64_t hpad) {
  return rows * (hpad / 128 + 1);
}

__device__ __forceinline__ int groups_over_block(int block, int group_tiles, int n_tiles) {
  return min(8 * block + 7, n_tiles - 1) / group_tiles - 8 * block / group_tiles + 1;
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}
__device__ __forceinline__ void release_item() {
  __syncwarp();
  fence_acq_rel_gpu();
}
__device__ __forceinline__ void acquire_item() {
  __syncwarp();
  fence_acq_rel_gpu();
  __syncwarp();
}

__device__ __forceinline__ void fold_route_prologue(const Routing& routing, const FoldArgs& f) {
  const int64_t thread = int64_t(blockIdx.x - 1) * blockDim.x + threadIdx.x;
  const int64_t threads = int64_t(gridDim.x - 1) * blockDim.x;
  for (int64_t i = thread; i < f.tile_counter_ints; i += threads) f.tile_counters[i] = 0;
  for (int64_t i = thread; i < f.token_counter_ints; i += threads) f.token_counters[i] = 0;
  const int lane = threadIdx.x & 31;
  for (int64_t token = thread >> 5; token < f.rows; token += threads >> 5) {
    int local = 0;
    for (int64_t r = lane; r < routing.topk; r += 32) {
      local += local_expert(routing, token * routing.topk + r) >= 0;
    }
    local = __reduce_add_sync(0xffffffffu, local);
    if (lane == 0) f.token_routes[token] = local;
    if (local == 0) {
      for (int64_t col = lane; col < f.hidden; col += 32) {
        f.out[token * f.hidden + col] = __float2bfloat16_rn(0.0f);
      }
    }
  }
}

template <int kRowBlocks, bool kMixed = false>
__device__ __noinline__ void fold_down_operand(LaneProblem p, FoldArgs f, int4 tile,
                                               int tile_row_blocks, int lane) {
  constexpr int kChunk = kRowBlocks < 6 ? kRowBlocks : 6;
  const int64_t ipad = int64_t(p.n_tiles) * 16;
  const int active_blocks = kMixed ? tile_row_blocks : kRowBlocks;
  const int* sorted = p.table + RouteLayout::sorted_offset();
  for (int r = 0; r < tile.z; ++r) {
    const int64_t assignment = __ldg(sorted + tile.y + r);
    float row_peak = 0.0f;
#pragma unroll
    for (int w = 0; w < kRowBlocks; ++w) {
      if (!kMixed || w < active_blocks) {
        row_peak = fmaxf(row_peak, __ldcg(f.peaks + assignment * kRowBlocks + w));
      }
    }
    const int e = halves_exponent(row_peak);
    __half* hi = f.down.halves + assignment * ipad;
    float lane_sum = 0.0f;
#pragma unroll 1
    for (int b0 = 0; b0 < active_blocks; b0 += kChunk) {
      float v[kChunk][4];
#pragma unroll
      for (int b = 0; b < kChunk; ++b) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          v[b][i] = b0 + b < active_blocks
                        ? __ldcg(f.values + assignment * ipad + (b0 + b) * 128 + lane + 32 * i)
                        : 0.0f;
        }
      }
#pragma unroll
      for (int b = 0; b < kChunk; ++b) {
        if (b0 + b < active_blocks) {
          lane_sum = __fadd_rn(lane_sum, store_scaled_hi(v[b], lane, (b0 + b) * 128, e, hi));
        }
      }
    }
    const float row_sum = warp_sum(lane_sum);
    const float unscale_val = __uint_as_float(uint32_t(127 - e) << 23);
    if (lane < f.down_slices) {
      f.down.unscale[assignment * f.down_slices + lane] = __fmul_rn(unscale_val, kMul1Scale);
    }
    if (lane == 0) {
      f.down.bias[assignment] = __fmul_rn(__fmul_rn(unscale_val, row_sum), kMul1Bias);
    }
  }
}

template <int kSlices, int kRowBlocks, bool kMixed = false>
__device__ __noinline__ void fold_activate(LaneProblem p, FoldArgs f, int64_t tile_index,
                                           int4 tile, int tile_row_blocks, int b0, unsigned ready,
                                           int lane) {
  acquire_item();
  const int64_t ipad = int64_t(p.n_tiles) * 16;
  const int active_blocks = kMixed ? tile_row_blocks : kRowBlocks;
  int* blocks_done = f.tile_counters + p.assignments * kRowBlocks;
  while (ready != 0) {
    const int block = b0 + __ffs(ready) - 1;
    ready &= ready - 1;
    for (int r = 0; r < tile.z; ++r) {
      float values[4];
      int64_t assignment;
      activation_block<kSlices, true, kMixed>(f.routing, p.table, p.assignments, f.intermediate,
                                              ipad, p.out0, p.out1, f.gate_up_bias, p.slice_stride,
                                              tile.y + r, block, lane, f.limit, values, assignment);
      const float peak = warp_peak(values);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        f.values[assignment * ipad + block * 128 + lane + 32 * i] = values[i];
      }
      if (lane == 0) f.peaks[assignment * kRowBlocks + block] = peak;
    }
    release_item();
    int last = 0;
    if (lane == 0) last = atomicAdd(blocks_done + tile_index, 1) == active_blocks - 1;
    if (__shfl_sync(0xffffffffu, last, 0)) {
      acquire_item();
      fold_down_operand<kRowBlocks, kMixed>(p, f, tile, active_blocks, lane);
    }
  }
}

template <int kSlices>
__device__ __noinline__ void fold_combine(LaneProblem p, FoldArgs f, unsigned lanes,
                                          unsigned mine, int row_of, int b0, int lane) {
  acquire_item();
  const int64_t hpad = int64_t(p.n_tiles) * 16;
  const int64_t topk = f.routing.topk;
  const int* by_assignment = p.table + RouteLayout::by_assignment_offset(p.assignments);
  while (lanes != 0) {
    const int source = __ffs(lanes) - 1;
    lanes &= lanes - 1;
    const unsigned blocks = __shfl_sync(0xffffffffu, mine, source);
    const int64_t token = __shfl_sync(0xffffffffu, row_of, source) / topk;
    for (unsigned bits = blocks; bits != 0; bits &= bits - 1) {
      const int64_t col0 = int64_t(b0 + __ffs(bits) - 1) * 128;
      float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int64_t r = 0; r < topk; ++r) {
        const int64_t assignment = token * topk + r;
        const int64_t expert = __ldg(by_assignment + assignment);
        if (expert < 0) continue;
        const half* svh = expert_svh(f.routing, expert, 2);
        float v[kSlices][4];
#pragma unroll
        for (int s = 0; s < kSlices; ++s) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            v[s][i] = __ldcg(p.out0 + s * p.slice_stride + assignment * hpad + col0 + lane +
                             32 * i);
          }
        }
        float scale[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) scale[i] = __half2float(svh[col0 + lane + 32 * i]);
        const float dbias = __ldcg(f.down.bias + assignment);
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          x[i] = v[0][i];
#pragma unroll
          for (int s = 1; s < kSlices; ++s) x[i] = __fadd_rn(x[i], v[s][i]);
          x[i] = __fadd_rn(x[i], dbias);
        }
        hadamard128_warp(x, lane);
        const float weight = f.weights[assignment];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          sum[i] = __fmaf_rn(__fmul_rn(x[i], scale[i]), weight, sum[i]);
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int64_t col = col0 + lane + 32 * i;
        if (col < f.hidden) {
          f.out[token * f.hidden + col] = __float2bfloat16_rn(sum[i]);
        }
      }
    }
  }
}

struct NoFold {
  template <int kNT>
  __device__ __forceinline__ static void item_done(const LaneProblem&, const FoldArgs&, int64_t,
                                                   int4, int, int, int, int, int, int) {}
};

template <int kSlices, int kRowBlocks, bool kMixed = false>
struct FoldGateUp {
  template <int kNT>
  __device__ __forceinline__ static void item_done(const LaneProblem& p, const FoldArgs& f,
                                                   int64_t tile_index, int4 tile, int n0,
                                                   int tile_n_tiles, int row_of, int rows,
                                                   int slices, int lane) {
    release_item();
    const int b0 = n0 / 8;
    const int tile_row_blocks = kMixed ? tile_n_tiles / 8 : kRowBlocks;
    bool last = false;
    if (lane <= (n0 + kNT - 1) / 8 - b0) {
      const int block = b0 + lane;
      const int expected = p.projections * slices * groups_over_block(block, kNT, tile_n_tiles);
      last = atomicAdd(f.tile_counters + tile_index * kRowBlocks + block, 1) == expected - 1;
    }
    const unsigned ready = __ballot_sync(0xffffffffu, last);
    if (ready != 0) {
      fold_activate<kSlices, kRowBlocks, kMixed>(p, f, tile_index, tile, tile_row_blocks, b0,
                                                 ready, lane);
    }
  }
};

template <int kSlices>
struct FoldDown {
  template <int kNT>
  __device__ __forceinline__ static void item_done(const LaneProblem& p, const FoldArgs& f,
                                                   int64_t, int4, int n0, int, int row_of,
                                                   int rows, int slices, int lane) {
    release_item();
    const int blocks = p.n_tiles / 8;
    const int b0 = n0 / 8;
    unsigned mine = 0;
    if (lane < rows) {
      const int64_t token = row_of / f.routing.topk;
      const int routes = f.token_routes[token];
      for (int j = 0; j <= (n0 + kNT - 1) / 8 - b0; ++j) {
        const int expected = routes * slices * groups_over_block(b0 + j, kNT, p.n_tiles);
        if (atomicAdd(f.token_counters + token * blocks + b0 + j, 1) == expected - 1) {
          mine |= 1u << j;
        }
      }
    }
    const unsigned lanes = __ballot_sync(0xffffffffu, mine != 0);
    if (lanes != 0) fold_combine<kSlices>(p, f, lanes, mine, row_of, b0, lane);
  }
};

// Warp items: (route tile, projection, K slice, column group of kNT n16
// tiles), column groups fastest so a block's warps share B rows in L1.
template <int kNT, int kKT, int kBitsX2, class Fold = NoFold, bool kMixed = false,
          int kNarrowKT = 0>
__global__ void __launch_bounds__(kLaneThreads, std::is_same_v<Fold, NoFold> ? (kNT <= 4 ? 4 : 3) : 2)
moe_lane_kernel(LaneProblem p, FoldArgs fold) {
  const int item = static_cast<int>(blockIdx.x) * (kLaneThreads / 32) + (threadIdx.x >> 5);
  const int slices = p.k_tiles / kKT;
  const int groups_n = p.n_tiles / kNT;
  const int per_tile = p.projections * slices * groups_n;
  const int items = __ldg(p.table + 1) * per_tile;
  if (item >= items) return;

  const int tile_index = item / per_tile;
  int rest = item - tile_index * per_tile;
  const int column_group = rest % groups_n;
  rest /= groups_n;
  const int slice = rest % slices;
  const int pi = rest / slices;
  const int projection = p.first_projection + pi;

  const int* tile_columns = p.table + RouteLayout::tile_columns_offset(p.assignments);
  const int tiles_n = __ldg(tile_columns + tile_index * 3 + projection);
  const int n0 = column_group * kNT;
  if constexpr (kMixed) {
    if (n0 >= tiles_n) return;
  }

  const int lane = threadIdx.x & 31;
  const LaneWindow<kBitsX2> window(lane);
  extern __shared__ __align__(16) unsigned char lane_rings[];
  unsigned char* ring =
      lane_rings + (threadIdx.x >> 5) * lane_stages(kNT, kBitsX2) * lane_step_bytes(kNT, kBitsX2);

  const int4* tiles = reinterpret_cast<const int4*>(p.table + RouteLayout::tiles_offset(p.assignments));
  const int4 tile = tiles[tile_index];
  const int rows = tile.z;
  const int* sorted = p.table + RouteLayout::sorted_offset();
  const int row_of = lane < rows ? __ldg(sorted + tile.y + lane) : 0;
  const long long* tile_trellis = reinterpret_cast<const long long*>(
      p.table + RouteLayout::tile_trellis_offset(p.assignments));
  const uint16_t* trellis = reinterpret_cast<const uint16_t*>(
      __ldg(tile_trellis + tile_index * 3 + projection));

  constexpr bool kRing = lane_uses_ring(kNT, kBitsX2);
  constexpr int kLoad = kRing ? kLaneRing : kLaneWords;
  float* out = (pi == 0 ? p.out0 : p.out1) + int64_t(slice) * p.slice_stride;
  int kt_len = kKT;
  if constexpr (kMixed && kNarrowKT > 0) {
    if (__ldg(tile_columns + tile_index * 3) != p.k_tiles) kt_len = kNarrowKT;
  }
  constexpr bool kUnroll4 =
      kRing && (lane_stages(kNT, kBitsX2) == 4) && ((kKT % 4) == 0) && ((kNarrowKT % 4) == 0);
  lane_tiles<kNT, kBitsX2, kLoad, kUnroll4>(p, pi, slice, slices, kt_len, row_of, rows, trellis,
                                            tiles_n, n0, lane, window, ring, out);
  Fold::template item_done<kNT>(p, fold, tile_index, tile, n0, tiles_n, row_of, rows, slices, lane);
}

// Launch 1: block 0 routes while the remaining blocks zero fold counters (when
// kFold) and build the gate/up single-FP16 B operands + deferred mul1 bias.
// Fuses gate and up into one block per assignment so x[row] is read only once.
template <int kBitsX2, int kBlocksPerWarp, int kScaleK, int kSplit, bool kFold = false>
__global__ void __launch_bounds__(kRouteInputThreads)
route_and_gate_up_input(Routing routing, int64_t assignments, int block_rows, int* table,
                        const __nv_bfloat16* __restrict__ x, int64_t hidden, int64_t hpad,
                        __half* __restrict__ halves, float* __restrict__ unscale,
                        float* __restrict__ row_bias, FoldArgs fold) {
  constexpr int kWarps = kRouteInputThreads / 32;
  // Shared union: block 0 uses fast_route buffers; blocks >= 1 use warp_peaks/warp_sums.
  __shared__ union {
    struct {
      uint32_t key[64];
      uint32_t mask[4];
    } route;
    struct {
      float peaks[2][kWarps];
      float sums[2][kWarps];
    } input;
  } sh;

  if (blockIdx.x == 0) {
    route_block<kBitsX2>(routing, assignments, block_rows, table, sh.route.key, sh.route.mask);
    return;
  }
  if constexpr (kFold) fold_route_prologue(routing, fold);
  constexpr int kBlocks = kScaleK / 128;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t slices = hpad / kScaleK * kSplit;
  constexpr int kWarpsPerGroup = kBlocks / kBlocksPerWarp;
  static_assert(kBlocks % kBlocksPerWarp == 0 && kWarps % kWarpsPerGroup == 0 && kSplit <= 32,
                "input warps must tile whole groups");
  const int group = warp / kWarpsPerGroup;
  const int member = warp % kWarpsPerGroup;
  const int active_warps = static_cast<int>(hpad / (128 * kBlocksPerWarp));
  for (int64_t assignment = blockIdx.x - 1; assignment < assignments;
       assignment += gridDim.x - 1) {
    const int64_t expert = local_expert(routing, assignment);
    if (expert < 0) continue;
    const __nv_bfloat16* row = x + (assignment / routing.topk) * hidden;
    const half* suh0 = expert_suh(routing, expert, 0);
    const half* suh1 = expert_suh(routing, expert, 1);
    const bool row_aligned = ((reinterpret_cast<uintptr_t>(row) & 7) == 0);

    // Issue x, suh[0], AND suh[1] vectorized uint2 loads together so both cold
    // HBM2e suh streams overlap in flight before the first H128 butterfly!
    float v[2][kBlocksPerWarp][4];
#pragma unroll
    for (int b = 0; b < kBlocksPerWarp; ++b) {
      const int64_t first = (int64_t(warp) * kBlocksPerWarp + b) * 128;
      const int64_t col_off = first + 4 * lane;
      float xs[4];
      float s0[4];
      float s1[4];
      if (first + 128 <= hidden && row_aligned) {
        load_bf16x4_f32(row + col_off, xs);
        load_half4_f32(suh0 + col_off, s0);
        load_half4_f32(suh1 + col_off, s1);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int64_t col = col_off + i;
          xs[i] = col < hidden ? __bfloat162float(__ldg(row + col)) : 0.0f;
          s0[i] = col < hidden ? __half2float(__ldg(suh0 + col)) : 0.0f;
          s1[i] = col < hidden ? __half2float(__ldg(suh1 + col)) : 0.0f;
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[0][b][i] = __fmul_rn(xs[i], s0[i]);
        v[1][b][i] = __fmul_rn(xs[i], s1[i]);
      }
    }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      float wpeak = 0.0f;
#pragma unroll
      for (int b = 0; b < kBlocksPerWarp; ++b) {
        hadamard128_warp_contig(v[q][b], lane);
        wpeak = fmaxf(wpeak, warp_peak(v[q][b]));
      }
      if (lane == 0) sh.input.peaks[q][warp] = wpeak;
    }
    __syncthreads();
    if (warp < active_warps) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        float group_peak = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarpsPerGroup; ++w) {
          group_peak = fmaxf(group_peak, sh.input.peaks[q][group * kWarpsPerGroup + w]);
        }
        const int e = halves_exponent(group_peak);
        const float unscale_val = __uint_as_float(uint32_t(127 - e) << 23);
        __half* hi = halves + (assignment * 2 + q) * hpad + int64_t(group) * kScaleK;
        float lsum = 0.0f;
#pragma unroll
        for (int b = 0; b < kBlocksPerWarp; ++b) {
          lsum = __fadd_rn(
              lsum, store_scaled_hi_contig(v[q][b], lane, (member * kBlocksPerWarp + b) * 128,
                                           e, hi));
        }
        const float wsum = __fmul_rn(warp_sum(lsum), unscale_val);
        if (lane == 0) sh.input.sums[q][warp] = wsum;
        if (member == 0 && lane < kSplit) {
          unscale[(assignment * 2 + q) * slices + group * kSplit + lane] =
              __fmul_rn(unscale_val, kMul1Scale);
        }
      }
    }
    __syncthreads();
    if (warp == 0) {
      const float s0 = lane < active_warps ? sh.input.sums[0][lane] : 0.0f;
      const float s1 = lane < active_warps ? sh.input.sums[1][lane] : 0.0f;
      const float tot0 = warp_sum(s0);
      const float tot1 = warp_sum(s1);
      if (lane == 0) {
        row_bias[assignment * 2 + 0] = __fmul_rn(tot0, kMul1Bias);
        row_bias[assignment * 2 + 1] = __fmul_rn(tot1, kMul1Bias);
      }
    }
    if (assignment + gridDim.x - 1 < assignments) __syncthreads();
  }
}

template <int64_t kHidden, int64_t kIntermediate>
struct LaneTiling;

template <>
struct LaneTiling<2560, 640> {
  using Bits = std::integer_sequence<int, 10>;
  static constexpr int kColumnTiles = 5;
  static constexpr int kGateUpShortScaleK = 2560;
  static constexpr int kGateUpShortSliceTiles = 20;
  static constexpr int kGateUpLongScaleK = 640;
  static constexpr int kGateUpLongSliceTiles = 40;
  static constexpr int kDownShortSliceTiles = 20;
  static constexpr int kDownLongSliceTiles = 40;
  static constexpr int64_t kLongSliceAssignments = 160;
  static constexpr int64_t kLongDownAssignments = 160;
};

template <>
struct LaneTiling<5120, 2304> {
  using Bits = std::integer_sequence<int, 6, 4>;
  static constexpr int kColumnTiles = 8;
  static constexpr int kGateUpShortScaleK = 5120;
  static constexpr int kGateUpShortSliceTiles = 20;
  static constexpr int kGateUpLongScaleK = kGateUpShortScaleK;
  static constexpr int kGateUpLongSliceTiles = kGateUpShortSliceTiles;
  static constexpr int kDownShortSliceTiles = 18;
  static constexpr int kDownLongSliceTiles = kDownShortSliceTiles;
  static constexpr int64_t kLongSliceAssignments = std::numeric_limits<int64_t>::max();
  static constexpr int64_t kLongDownAssignments = std::numeric_limits<int64_t>::max();
};

// Tensor-split routed experts (640- and 512-column chunks): target layers
// (bits_x2 6, 4) and TP4 drafter layers (bits_x2 8).
template <>
struct LaneTiling<5120, 640> {
  using Bits = std::integer_sequence<int, 6, 4, 8>;
  static constexpr int kColumnTiles = 8;
  static constexpr int kGateUpShortScaleK = 5120;
  static constexpr int kGateUpShortSliceTiles = 20;
  static constexpr int kGateUpLongScaleK = kGateUpShortScaleK;
  static constexpr int kGateUpLongSliceTiles = kGateUpShortSliceTiles;
  static constexpr int kDownShortSliceTiles = 20;
  static constexpr int kDownLongSliceTiles = kDownShortSliceTiles;
  static constexpr int64_t kLongSliceAssignments = std::numeric_limits<int64_t>::max();
  static constexpr int64_t kLongDownAssignments = std::numeric_limits<int64_t>::max();
};

template <>
struct LaneTiling<5120, 512> {
  using Bits = std::integer_sequence<int, 6, 4, 8>;
  static constexpr int kColumnTiles = 8;
  static constexpr int kGateUpShortScaleK = 5120;
  static constexpr int kGateUpShortSliceTiles = 20;
  static constexpr int kGateUpLongScaleK = kGateUpShortScaleK;
  static constexpr int kGateUpLongSliceTiles = kGateUpShortSliceTiles;
  static constexpr int kDownShortSliceTiles = 16;
  static constexpr int kDownLongSliceTiles = kDownShortSliceTiles;
  static constexpr int64_t kLongSliceAssignments = std::numeric_limits<int64_t>::max();
  static constexpr int64_t kLongDownAssignments = std::numeric_limits<int64_t>::max();
};

template <int64_t kH, int64_t kI>
struct LaneShape : LaneTiling<kH, kI> {
  using Tiling = LaneTiling<kH, kI>;
  static constexpr int64_t kHidden = kH;
  static constexpr int64_t kIntermediate = kI;
  static constexpr int kGateUpShortSlices = int(kH / (16 * Tiling::kGateUpShortSliceTiles));
  static constexpr int kGateUpLongSlices = int(kH / (16 * Tiling::kGateUpLongSliceTiles));
  static constexpr int kDownShortSlices = int(kI / (16 * Tiling::kDownShortSliceTiles));
  static constexpr int kDownLongSlices = int(kI / (16 * Tiling::kDownLongSliceTiles));
  static constexpr int kGateUpSlices = kGateUpShortSlices;
  static constexpr int kDownSlices = kDownShortSlices;
  static constexpr int kInputBlocksPerWarp = int(kH / 128) / (kRouteInputThreads / 32);
  static constexpr int kRowBlocks = int(kI / 128);
  static_assert(kH % (16 * Tiling::kGateUpShortSliceTiles) == 0 &&
                    kH % (16 * Tiling::kGateUpLongSliceTiles) == 0 &&
                    kGateUpShortSlices >= kGateUpLongSlices &&
                    Tiling::kGateUpShortScaleK % (16 * Tiling::kGateUpShortSliceTiles) == 0 &&
                    Tiling::kGateUpLongScaleK % (16 * Tiling::kGateUpLongSliceTiles) == 0 &&
                    kH % Tiling::kGateUpShortScaleK == 0 && kH % Tiling::kGateUpLongScaleK == 0 &&
                    kI % (16 * Tiling::kDownShortSliceTiles) == 0 &&
                    kI % (16 * Tiling::kDownLongSliceTiles) == 0 &&
                    kDownShortSlices >= kDownLongSlices && kDownShortSlices <= 32 &&
                    kH % (16 * Tiling::kColumnTiles) == 0 &&
                    kI % (16 * Tiling::kColumnTiles) == 0,
                "column groups, K slices and scale groups must divide the shape; a "
                "gate/up scale group holds whole K slices");
  static_assert(kH % (128 * (kRouteInputThreads / 32)) == 0 && kI % 128 == 0 &&
                    kRowBlocks * 32 <= 1024,
                "the input warps cover whole H128 blocks of a row; one activation warp "
                "per H128 block of the intermediate");
};

constexpr const char* kShapeMessage =
    "EXL3 MoE v2 supports padded hidden 2560 with intermediate 640 and padded hidden 5120 "
    "with intermediate 2304, 640 or 512 only";

template <class F>
bool with_shape(int64_t hpad, int64_t ipad, F&& f) {
  if (hpad == 2560 && ipad == 640) {
    f(LaneShape<2560, 640>{});
    return true;
  }
  if (hpad == 5120 && ipad == 2304) {
    f(LaneShape<5120, 2304>{});
    return true;
  }
  if (hpad == 5120 && ipad == 640) {
    f(LaneShape<5120, 640>{});
    return true;
  }
  if (hpad == 5120 && ipad == 512) {
    f(LaneShape<5120, 512>{});
    return true;
  }
  return false;
}

template <int... kBits, class F>
bool with_bits(std::integer_sequence<int, kBits...>, int64_t bits_x2, F&& f) {
  return ((bits_x2 == kBits ? (f(std::integral_constant<int, kBits>{}), true) : false) || ...);
}

void check_assignments(int64_t assignments) {
  TORCH_CHECK(assignments <= kLaneMaxAssignments,
              "EXL3 MoE v2 supports at most 1024 routed assignments per call");
}

template <class S, int kBitsX2, bool kIsDown>
constexpr int opt_column_tiles() {
  if constexpr (S::kColumnTiles == 8) {
    if constexpr (kBitsX2 == 6) return kIsDown ? 8 : 4;
    if constexpr (kBitsX2 == 8) return 4;
    return 8;
  } else {
    return S::kColumnTiles;
  }
}

template <int kNT, int kKT, int kBitsX2, class Fold = NoFold, bool kMixed = false,
          int kNarrowKT = 0>
void launch_lane(const LaneProblem& p, const FoldArgs& fold, int64_t max_tiles,
                 cudaStream_t stream) {
  auto* kernel = &moe_lane_kernel<kNT, kKT, kBitsX2, Fold, kMixed, kNarrowKT>;
  constexpr int kRingBytes = lane_ring_bytes(kNT, kBitsX2);
  static const bool configured = [kernel] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        kRingBytes));
    return true;
  }();
  (void)configured;
  const int64_t per_tile = int64_t(p.projections) * (p.k_tiles / kKT) * (p.n_tiles / kNT);
  constexpr int64_t kWarps = kLaneThreads / 32;
  const int64_t grid = (max_tiles * per_tile + kWarps - 1) / kWarps;
  TORCH_CHECK(grid <= std::numeric_limits<int>::max(), "EXL3 MoE v2 grid too large");
  if (grid <= 0) return;
  kernel<<<static_cast<unsigned int>(grid), kLaneThreads, kRingBytes, stream>>>(p, fold);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// FP32 workspace elements before the routing table: gate, up and down slice
// partials; single-FP16 (hi-only) gate/up and down B operands and their 2^-e.
template <class S>
int64_t lane_workspace(int64_t assignments, int64_t hpad, int64_t ipad) {
  const int64_t gate_up = checked_mul(2 * S::kGateUpSlices, ipad);
  const int64_t down = checked_mul(S::kDownSlices, hpad);
  const int64_t operands = checked_add(hpad, ipad / 2);   // single-FP16 hi-only
  const int64_t unscale =
      (assignments * (2 * S::kGateUpSlices + S::kDownSlices + 3) + 3) / 4 * 4;
  return checked_add(
      checked_mul(assignments, checked_add(checked_add(gate_up, down), operands)), unscale);
}

struct LaneCall {
  Routing routing;
  const __nv_bfloat16* x;
  const float* topk_weights;
  void* out;  // __nv_bfloat16 (moe_out / fold) or float (moe_out_fp32)
  bool out_fp32;
  bool fold;
  float* workspace;
  int64_t rows;
  int64_t hidden;
  int64_t hpad;
  int64_t ipad;
  int64_t intermediate;
  int64_t experts;
  int64_t assignments;
  float limit;
  cudaStream_t stream;
};

template <class S, bool kMixed>
using NarrowShape =
    std::conditional_t<kMixed, LaneShape<S::kHidden, S::kIntermediate - 128>, S>;

template <class S, int kBitsX2, bool kMixed = false>
void run_lanes(const LaneCall& c) {
  using N = NarrowShape<S, kMixed>;
  if constexpr (kMixed) {
    static_assert(N::kGateUpShortSliceTiles == S::kGateUpShortSliceTiles &&
                      N::kGateUpLongSliceTiles == S::kGateUpLongSliceTiles &&
                      N::kGateUpShortScaleK == S::kGateUpShortScaleK &&
                      N::kGateUpLongScaleK == S::kGateUpLongScaleK &&
                      N::kColumnTiles == S::kColumnTiles &&
                      N::kLongSliceAssignments == S::kLongSliceAssignments &&
                      N::kLongDownAssignments == S::kLongDownAssignments &&
                      N::kDownShortSlices == S::kDownShortSlices &&
                      N::kDownLongSlices == S::kDownLongSlices &&
                      S::kIntermediate / 16 / N::kDownShortSliceTiles == N::kDownShortSlices &&
                      S::kIntermediate / 16 / N::kDownLongSliceTiles == N::kDownLongSlices &&
                      std::is_same_v<typename N::Bits, typename S::Bits>,
                  "a mixed call's narrow experts take the wide shape's gate/up stages and "
                  "slice counts (lane_tiles counts down slices from the wide K)");
  }
  Routing routing = c.routing;
  const int64_t assignments = c.assignments;
  const int64_t hpad = c.hpad;
  const int64_t ipad = c.ipad;
  float* input = c.workspace;
  const float* down_out = input;
  const float* down_bias_out = nullptr;
  int64_t down_stride = 0;
  const int* route_table = nullptr;
  FoldArgs fold{};
  if (c.experts > 0 && assignments > 0) {
    const int64_t gate_up_stride = assignments * ipad;
    down_stride = assignments * hpad;
    float* gate = input;
    float* up = gate + S::kGateUpSlices * gate_up_stride;
    float* down = up + S::kGateUpSlices * gate_up_stride;
    // B operands (single-FP16 hi-only): [assignment][gate, up][hpad] and
    // [assignment][ipad] FP16, then (2^-e * kMul1Scale) per slice and deferred
    // mul1 bias per (assignment, proj).
    __half* gate_up_halves = reinterpret_cast<__half*>(down + S::kDownSlices * down_stride);
    __half* down_halves = gate_up_halves + assignments * 2 * hpad;
    float* gate_up_unscale = reinterpret_cast<float*>(down_halves + assignments * ipad);
    float* down_unscale = gate_up_unscale + assignments * 2 * S::kGateUpSlices;
    float* gate_up_bias = down_unscale + assignments * S::kDownSlices;
    float* down_bias = gate_up_bias + assignments * 2;
    down_bias_out = down_bias;
    int* table = reinterpret_cast<int*>(
        gate_up_unscale +
        (assignments * (2 * S::kGateUpSlices + S::kDownSlices + 3) + 3) / 4 * 4);
    route_table = table;
    down_out = down;
    const bool long_down = assignments >= S::kLongDownAssignments;
    const int down_used = long_down ? S::kDownLongSlices : S::kDownShortSlices;
    if (c.fold) {
      static_assert(S::kDownSlices * S::kHidden >= S::kIntermediate + 2 * S::kRowBlocks + 5,
                    "the folded gate/up stage keeps its counters, values and peaks in the "
                    "down partials' region");
      int* tile_counters = reinterpret_cast<int*>(down);
      const int64_t tile_counter_ints = assignments * (S::kRowBlocks + 1);
      float* values = down + (tile_counter_ints + 3) / 4 * 4;
      int* token_counters = table + RouteLayout::ints(assignments);
      const int64_t token_counter_ints = c.rows * (hpad / 128);
      fold = FoldArgs{routing,
                      tile_counters,
                      tile_counter_ints,
                      values,
                      values + assignments * ipad,
                      token_counters,
                      token_counter_ints,
                      token_counters + token_counter_ints,
                      DownHalves{down_halves, down_unscale, down_bias},
                      gate_up_bias,
                      down_used,
                      c.intermediate,
                      c.limit,
                      c.topk_weights,
                      static_cast<__nv_bfloat16*>(c.out),
                      c.rows,
                      c.hidden};
    }
    const auto gate_up = [&](auto scale_k, auto slice_tiles) {
      constexpr int kScaleK = decltype(scale_k)::value;
      constexpr int kSplit = kScaleK / (16 * decltype(slice_tiles)::value);
      const auto launch = [&](auto folded) {
        route_and_gate_up_input<kBitsX2, S::kInputBlocksPerWarp, kScaleK, kSplit,
                                decltype(folded)::value>
            <<<launch_blocks(1 + assignments), kRouteInputThreads,
               (3 * c.experts + 1) * sizeof(int), c.stream>>>(
                routing, assignments, kLaneRows, table, c.x, c.hidden, hpad, gate_up_halves,
                gate_up_unscale, gate_up_bias, fold);
      };
      if (c.fold) {
        launch(std::true_type{});
      } else {
        launch(std::false_type{});
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    const bool long_slices = assignments >= S::kLongSliceAssignments;
    if (long_slices) {
      gate_up(std::integral_constant<int, S::kGateUpLongScaleK>{},
              std::integral_constant<int, S::kGateUpLongSliceTiles>{});
    } else {
      gate_up(std::integral_constant<int, S::kGateUpShortScaleK>{},
              std::integral_constant<int, S::kGateUpShortSliceTiles>{});
    }
    const int64_t max_tiles = std::min<int64_t>(
        assignments, assignments / kLaneRows + std::min<int64_t>(c.experts, assignments) + 1);
    LaneProblem p{};
    p.table = table;
    p.assignments = assignments;
    p.k_tiles = static_cast<int>(hpad / 16);
    p.n_tiles = static_cast<int>(ipad / 16);
    p.projections = 2;
    p.first_projection = 0;
    p.out0 = gate;
    p.out1 = up;
    p.slice_stride = gate_up_stride;
    p.halves = gate_up_halves;
    p.unscale = gate_up_unscale;
    const auto activate = [&](auto slices) {
      constexpr int kActSlices = decltype(slices)::value;
      constexpr int kActThreads = 32 * S::kRowBlocks * activate_slice_workers<kActSlices, S::kRowBlocks>();
      activate_down_row<kActSlices, S::kRowBlocks, kMixed>
          <<<launch_blocks(assignments), kActThreads, 0, c.stream>>>(
              routing, table, assignments, c.intermediate, ipad, gate, up, gate_up_bias,
              gate_up_stride, DownHalves{down_halves, down_unscale, down_bias}, down_used, c.limit);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    constexpr int kGateUpNT = opt_column_tiles<S, kBitsX2, false>();
    constexpr int kDownNT = opt_column_tiles<S, kBitsX2, true>();
    const auto gate_up_lane = [&](auto slice_tiles, auto slices) {
      constexpr int kSliceTiles = decltype(slice_tiles)::value;
      constexpr int kSlices = decltype(slices)::value;
      if (c.fold) {
        launch_lane<kGateUpNT, kSliceTiles, kBitsX2,
                    FoldGateUp<kSlices, S::kRowBlocks, kMixed>, kMixed>(p, fold, max_tiles,
                                                                        c.stream);
      } else {
        launch_lane<kGateUpNT, kSliceTiles, kBitsX2, NoFold, kMixed>(p, fold, max_tiles,
                                                                     c.stream);
        activate(std::integral_constant<int, kSlices>{});
      }
    };
    if (long_slices) {
      gate_up_lane(std::integral_constant<int, S::kGateUpLongSliceTiles>{},
                   std::integral_constant<int, S::kGateUpLongSlices>{});
    } else {
      gate_up_lane(std::integral_constant<int, S::kGateUpShortSliceTiles>{},
                   std::integral_constant<int, S::kGateUpShortSlices>{});
    }
    p.k_tiles = static_cast<int>(ipad / 16);
    p.n_tiles = static_cast<int>(hpad / 16);
    p.projections = 1;
    p.first_projection = 2;
    p.out0 = down;
    p.out1 = nullptr;
    p.slice_stride = down_stride;
    p.halves = down_halves;
    p.unscale = down_unscale;
    const auto down_lane = [&](auto slice_tiles, auto slices, auto narrow_tiles) {
      constexpr int kSliceTiles = decltype(slice_tiles)::value;
      constexpr int kNarrow = kMixed ? decltype(narrow_tiles)::value : 0;
      if (c.fold) {
        launch_lane<kDownNT, kSliceTiles, kBitsX2,
                    FoldDown<decltype(slices)::value>, kMixed, kNarrow>(p, fold, max_tiles,
                                                                        c.stream);
      } else {
        launch_lane<kDownNT, kSliceTiles, kBitsX2, NoFold, kMixed, kNarrow>(
            p, fold, max_tiles, c.stream);
      }
    };
    if (long_down) {
      down_lane(std::integral_constant<int, S::kDownLongSliceTiles>{},
                std::integral_constant<int, S::kDownLongSlices>{},
                std::integral_constant<int, N::kDownLongSliceTiles>{});
    } else {
      down_lane(std::integral_constant<int, S::kDownShortSliceTiles>{},
                std::integral_constant<int, S::kDownShortSlices>{},
                std::integral_constant<int, N::kDownShortSliceTiles>{});
    }
    if (c.fold) return;
  } else {
    routing.topk = 0;
  }
  const size_t shared = combine_shared_bytes(routing.topk);
  TORCH_CHECK(shared <= 48 * 1024, "EXL3 MoE topk too large for the combine stage");
  const auto combine = [&](auto slices) {
    constexpr int kCombSlices = decltype(slices)::value;
    const dim3 grid(launch_blocks(c.rows * (hpad / 128)));
    const int n_warps = static_cast<int>(std::min<int64_t>(std::max<int64_t>(routing.topk, 1), 32));
    const dim3 block(32 * n_warps);
    if (n_warps <= 8) {
      if (c.out_fp32) {
        combine_routes<kCombSlices, float, 256, 4><<<grid, block, shared, c.stream>>>(
            down_out, down_bias_out, c.topk_weights, routing, route_table, c.rows, c.hidden, hpad,
            down_stride, static_cast<float*>(c.out));
      } else {
        combine_routes<kCombSlices, __nv_bfloat16, 256, 4><<<grid, block, shared, c.stream>>>(
            down_out, down_bias_out, c.topk_weights, routing, route_table, c.rows, c.hidden, hpad,
            down_stride, static_cast<__nv_bfloat16*>(c.out));
      }
    } else {
      if (c.out_fp32) {
        combine_routes<kCombSlices, float, kCombineMaxThreads, 1><<<grid, block, shared, c.stream>>>(
            down_out, down_bias_out, c.topk_weights, routing, route_table, c.rows, c.hidden, hpad,
            down_stride, static_cast<float*>(c.out));
      } else {
        combine_routes<kCombSlices, __nv_bfloat16, kCombineMaxThreads, 1>
            <<<grid, block, shared, c.stream>>>(
                down_out, down_bias_out, c.topk_weights, routing, route_table, c.rows, c.hidden,
                hpad, down_stride, static_cast<__nv_bfloat16*>(c.out));
      }
    }
  };
  if (assignments >= S::kLongDownAssignments) {
    combine(std::integral_constant<int, S::kDownLongSlices>{});
  } else {
    combine(std::integral_constant<int, S::kDownSlices>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace moe_v2

int64_t moe_workspace_size(int64_t max_rows, int64_t hidden_size,
                           int64_t intermediate_size, int64_t topk,
                           int64_t local_experts) {
  using namespace moe_v2;
  TORCH_CHECK(max_rows >= 0 && topk >= 0 && local_experts >= 0,
              "EXL3 rows/topk/local_experts must be nonnegative");
  const int64_t hpad = padded_size(hidden_size);
  const int64_t ipad = padded_size(intermediate_size);
  if (local_experts == 0) return 0;
  const int64_t assignments = checked_mul(max_rows, topk);
  int64_t lane = 0;
  TORCH_CHECK(with_shape(hpad, ipad,
                         [&](auto shape) {
                           check_assignments(assignments);
                           lane = lane_workspace<decltype(shape)>(assignments, hpad, ipad);
                         }),
              kShapeMessage);
  return workspace_elements(checked_add(
      lane, checked_add(RouteLayout::ints(assignments), fold_ints(max_rows, hpad))));
}

namespace {
using MixedShape = moe_v2::LaneShape<5120, 640>;

void moe_out_any(const torch::Tensor& x, const torch::Tensor& topk_ids,
                 const torch::Tensor& topk_weights,
                 const torch::Tensor& packed_ptrs,
                 const torch::Tensor& packed_meta,
                 const torch::Tensor& expert_map, int64_t intermediate_size,
                 int64_t bits_x2, torch::Tensor& out, torch::Tensor& workspace,
                 double swiglu_limit, bool out_fp32, bool mixed = false, bool fold = false) {
  using namespace moe_v2;
  TORCH_CHECK(!(fold && out_fp32), "EXL3 MoE v2 try fold supports BF16 out only");
  const float limit = checked_swiglu_limit(swiglu_limit);
  TORCH_CHECK(x.is_cuda(), "EXL3 x must be CUDA");
  check_tensor(x, x, at::kBFloat16, "x");
  check_integer(topk_ids, x, "topk_ids");
  check_integer(expert_map, x, "expert_map");
  check_tensor(topk_weights, x, at::kFloat, "topk_weights");
  check_tensor(packed_ptrs, x, at::kLong, "packed_ptrs");
  check_tensor(packed_meta, x, at::kLong, "packed_meta");
  check_tensor(out, x, out_fp32 ? at::kFloat : at::kBFloat16, "out");
  check_tensor(workspace, x, at::kFloat, "workspace");
  TORCH_CHECK(x.dim() == 2 && out.dim() == 2 && topk_ids.dim() == 2 &&
                  topk_weights.dim() == 2 && expert_map.dim() == 1 &&
                  packed_ptrs.dim() == 3 && packed_meta.dim() == 3,
              "EXL3 MoE tensor ranks mismatch");
  const int64_t rows = x.size(0);
  const int64_t hidden = x.size(1);
  const int64_t topk = topk_ids.size(1);
  const int64_t experts = packed_ptrs.size(0);
  const int64_t hpad = padded_size(hidden);
  const int64_t ipad = padded_size(intermediate_size);
  TORCH_CHECK(topk_ids.size(0) == rows && topk_weights.sizes() == topk_ids.sizes() &&
                  out.sizes() == x.sizes(), "EXL3 MoE row/topk/output geometry mismatch");
  TORCH_CHECK(packed_ptrs.size(1) == 3 && packed_ptrs.size(2) == 3 &&
                  packed_meta.size(0) == experts && packed_meta.size(1) == 3 &&
                  packed_meta.size(2) == 4, "EXL3 MoE pointer/metadata geometry mismatch");
  TORCH_CHECK(experts <= kMaxRouteExperts, "EXL3 MoE has too many local experts");
  const int64_t assignments = checked_mul(rows, topk);
  bool built = false;
  TORCH_CHECK(with_shape(hpad, ipad,
                         [&](auto shape) {
                           check_assignments(assignments);
                           built = with_bits(typename decltype(shape)::Bits{}, bits_x2,
                                             [](auto) {});
                         }),
              kShapeMessage);
  TORCH_CHECK(built, "EXL3 MoE v2 has no bits_x2 ", bits_x2, " kernels for padded hidden ",
              hpad, " and intermediate ", ipad);
  TORCH_CHECK(!mixed || (hpad == MixedShape::kHidden && ipad == MixedShape::kIntermediate),
              "EXL3 MoE v2 mixed-width experts: padded hidden 5120 with experts of 640 or 512 "
              "columns (intermediate_size 640) only, not hidden ", hpad, " and intermediate ",
              ipad);
  const int64_t required =
      moe_workspace_size(rows, hidden, intermediate_size, topk, experts);
  TORCH_CHECK(workspace.numel() >= required, "EXL3 MoE workspace is too small");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 16 == 0,
              "EXL3 MoE workspace must be 16-byte aligned");
  check_mutations(out, workspace,
                  {&x, &topk_ids, &topk_weights, &packed_ptrs, &packed_meta, &expert_map});
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(x.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
  const LaneCall call{
      Routing{topk_ids.data_ptr(), expert_map.data_ptr(), packed_ptrs.data_ptr<int64_t>(),
              packed_meta.data_ptr<int64_t>(), expert_map.numel(), experts, topk,
              topk_ids.scalar_type() == at::kLong, expert_map.scalar_type() == at::kLong},
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      topk_weights.data_ptr<float>(),
      out.data_ptr(),
      out_fp32,
      fold,
      workspace.data_ptr<float>(),
      rows,
      hidden,
      hpad,
      ipad,
      intermediate_size,
      experts,
      assignments,
      limit,
      stream};
  if (mixed) {
    with_bits(MixedShape::Bits{}, bits_x2, [&](auto bits) {
      run_lanes<MixedShape, decltype(bits)::value, true>(call);
    });
    return;
  }
  with_shape(hpad, ipad, [&](auto shape) {
    with_bits(typename decltype(shape)::Bits{}, bits_x2, [&](auto bits) {
      run_lanes<decltype(shape), decltype(bits)::value>(call);
    });
  });
}
}  // namespace

void moe_out(const torch::Tensor& x, const torch::Tensor& topk_ids,
             const torch::Tensor& topk_weights, const torch::Tensor& packed_ptrs,
             const torch::Tensor& packed_meta, const torch::Tensor& expert_map,
             int64_t intermediate_size, int64_t bits_x2, torch::Tensor& out,
             torch::Tensor& workspace, double swiglu_limit) {
  moe_out_any(x, topk_ids, topk_weights, packed_ptrs, packed_meta, expert_map,
              intermediate_size, bits_x2, out, workspace, swiglu_limit, false, false, false);
}

void moe_out_fold(const torch::Tensor& x, const torch::Tensor& topk_ids,
                  const torch::Tensor& topk_weights, const torch::Tensor& packed_ptrs,
                  const torch::Tensor& packed_meta, const torch::Tensor& expert_map,
                  int64_t intermediate_size, int64_t bits_x2, torch::Tensor& out,
                  torch::Tensor& workspace, double swiglu_limit) {
  moe_out_any(x, topk_ids, topk_weights, packed_ptrs, packed_meta, expert_map,
              intermediate_size, bits_x2, out, workspace, swiglu_limit, false, false, true);
}

void moe_out_fp32(const torch::Tensor& x, const torch::Tensor& topk_ids,
                  const torch::Tensor& topk_weights, const torch::Tensor& packed_ptrs,
                  const torch::Tensor& packed_meta, const torch::Tensor& expert_map,
                  int64_t intermediate_size, int64_t bits_x2, torch::Tensor& out,
                  torch::Tensor& workspace, double swiglu_limit) {
  moe_out_any(x, topk_ids, topk_weights, packed_ptrs, packed_meta, expert_map,
              intermediate_size, bits_x2, out, workspace, swiglu_limit, true, false, false);
}

void moe_out_mixed(const torch::Tensor& x, const torch::Tensor& topk_ids,
                   const torch::Tensor& topk_weights, const torch::Tensor& packed_ptrs,
                   const torch::Tensor& packed_meta, const torch::Tensor& expert_map,
                   int64_t intermediate_size, int64_t bits_x2, torch::Tensor& out,
                   torch::Tensor& workspace, double swiglu_limit) {
  moe_out_any(x, topk_ids, topk_weights, packed_ptrs, packed_meta, expert_map,
              intermediate_size, bits_x2, out, workspace, swiglu_limit, false, true, false);
}

void moe_out_mixed_fold(const torch::Tensor& x, const torch::Tensor& topk_ids,
                        const torch::Tensor& topk_weights, const torch::Tensor& packed_ptrs,
                        const torch::Tensor& packed_meta, const torch::Tensor& expert_map,
                        int64_t intermediate_size, int64_t bits_x2, torch::Tensor& out,
                        torch::Tensor& workspace, double swiglu_limit) {
  moe_out_any(x, topk_ids, topk_weights, packed_ptrs, packed_meta, expert_map,
              intermediate_size, bits_x2, out, workspace, swiglu_limit, false, true, true);
}

}  // namespace exl3_try

TORCH_LIBRARY_FRAGMENT(_exl3_C, m) {
  m.def("moe_out_v2_try(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, int bits_x2, Tensor(a!) out, "
        "Tensor(b!) workspace, float swiglu_limit=0.0) -> ()");
  m.def("moe_out_v2_try_fold(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, int bits_x2, Tensor(a!) out, "
        "Tensor(b!) workspace, float swiglu_limit=0.0) -> ()");
  m.def("moe_out_v2_try_mixed(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, int bits_x2, Tensor(a!) out, "
        "Tensor(b!) workspace, float swiglu_limit=0.0) -> ()");
  m.def("moe_out_v2_try_mixed_fold(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, int bits_x2, Tensor(a!) out, "
        "Tensor(b!) workspace, float swiglu_limit=0.0) -> ()");
  m.def("moe_workspace_size_v2_try(int max_rows, int hidden_size, "
        "int intermediate_size, int topk, int local_experts) -> int",
        &exl3_try::moe_workspace_size);
}

TORCH_LIBRARY_IMPL(_exl3_C, CUDA, m) {
  m.impl("moe_out_v2_try", &exl3_try::moe_out);
  m.impl("moe_out_v2_try_fold", &exl3_try::moe_out_fold);
  m.impl("moe_out_v2_try_mixed", &exl3_try::moe_out_mixed);
  m.impl("moe_out_v2_try_mixed_fold", &exl3_try::moe_out_mixed_fold);
}
