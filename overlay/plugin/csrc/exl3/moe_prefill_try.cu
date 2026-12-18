// Modified 2026-12 for dsv41-flash-1214-4x170hx (from Morrowmake/vllm-cmp170hx e11b375ab9).
// EXL3 routed-expert MoE on the tensor cores for prefill-sized calls of
// DeepSeek-V4.1-Flash on Ampere (sm_80), uniform and mixed-width (640/512).
//
// Key sm_80 optimizations:
//   - Tight per-lane window kLoadWords via max_lane_shift() (2 words instead
//     of 3 for bits_x2 = 6), eliminating 33% of trellis LDS.32 traffic and
//     address registers.
//   - Specialized bit-exact mul1 unpack for bits_x2 = 4 and bits_x2 = 6.
//   - Single-FP16 (hi-only) per-row power-of-2 scaled B operand + direct
//     C-accumulating MMA (mma_acc): 1 HMMA per k16 step (no lo MMA, no scalar
//     FP32 FADD), halved B GMEM & SMEM footprint (kStageW = 8 KiB), paired
//     ldmatrix.m8n8.x4 loading two 8-row groups at once (halved ldmatrix).
//   - kJointRows = 2048: halved operand workspace allows joint gate+up
//     (6 launches instead of 8) across the entire 65..2048-row range within
//     the existing workspace cap.
//   - TPW = 2 (256-column blocks) across all shapes including 640 and mixed
//     640/512 (with partial tail column-block guarding on cb = 2 for 640-wide
//     and early exit on cb = 2 for 512-wide), cutting GateUp B traffic ~44%.
//   - FP32 combine accumulation and fast __expf SiLU.

#include "moe_prefill_try.h"
#include "common.h"
#include "codec.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <algorithm>
#include <cstddef>
#include <limits>

namespace exl3 {
namespace moe_prefill_try {

constexpr int kCodebook = 2;
// Rows per route tile (expert GEMM block).
constexpr int kTileRows = 64;
// Calls of up to 2048 rows run as ONE joint gate+up sequence (6 launches).
constexpr int64_t kChunkRows = 2048;
constexpr int64_t kJointRows = 2048;
constexpr int64_t kMaxExperts = 4096;

template <int Hidden, int Intermediate, int BitsX2>
struct Config {
  static constexpr int kHidden = Hidden;
  static constexpr int kIntermediate = Intermediate;
  static constexpr int kBitsX2 = BitsX2;
  static constexpr int kTileBytes = 16 * BitsX2;   // one 16x16 trellis tile
  static constexpr int kInIters = Hidden / 512;
  static constexpr int kMidFull = Intermediate / 512;
  static constexpr int kMidTail = (Intermediate % 512) / 128;
  static_assert(Hidden % 512 == 0, "hidden in 512-column spans");
  static_assert(Intermediate % 128 == 0, "intermediate in H128 blocks");
};

// Tight per-lane ring window using exact max_lane_shift(): bits_x2 6 needs
// kLoadWords = 2 (not 3 from generic codec.cuh).
template <int kBitsX2>
struct PrefillTileRing {
  static constexpr int kWhole = kBitsX2 / 2;
  static constexpr bool kOdd = (kBitsX2 & 1) != 0;
  static constexpr int kRingBits = 128 * kBitsX2;
  static constexpr int kWords = 4 * kBitsX2;
  static constexpr int rel(int j) { return j * kWhole + (kOdd ? (j + 1) / 2 : 0); }
  static constexpr int kWindowBits = rel(7) + 16;
  static constexpr int kWindowWords = (kWindowBits + 31) / 32;
  static constexpr int max_lane_shift() {
    int peak = 0;
    for (int lane = 0; lane < 32; ++lane) {
      int start = (8 * lane + 1) * kWhole + (kOdd ? 4 * lane : 0) - 16;
      if (start < 0) start += kRingBits;
      peak = (start & 31) > peak ? (start & 31) : peak;
    }
    return peak;
  }
  static constexpr int kLoadWords = (max_lane_shift() + kWindowBits + 31) / 32;
  static_assert(kLoadWords <= kWords, "window exceeds the ring");
};

template <int kBitsX2>
struct PrefillLaneWindow {
  using Ring = PrefillTileRing<kBitsX2>;
  int word[Ring::kLoadWords];
  int shift;

  __device__ __forceinline__ explicit PrefillLaneWindow(int lane) {
    int start = (8 * lane + 1) * Ring::kWhole + (Ring::kOdd ? 4 * lane : 0) - 16;
    if (start < 0) start += Ring::kRingBits;
    shift = start & 31;
    int w = start >> 5;
#pragma unroll
    for (int i = 0; i < Ring::kLoadWords; ++i) {
      word[i] = w;
      w = w + 1 == Ring::kWords ? 0 : w + 1;
    }
  }
};

__host__ __device__ constexpr int64_t tile_capacity(int64_t assignments, int64_t experts) {
  const int64_t bound = assignments / kTileRows + (experts < assignments ? experts : assignments) + 1;
  return bound < assignments ? bound : assignments;
}

struct Layout {
  static constexpr int64_t kHeader = 4;
  __host__ __device__ static constexpr int64_t sorted_offset() { return kHeader; }
  __host__ __device__ static constexpr int64_t tiles_offset(int64_t assignments) {
    return kHeader + (assignments + 3) / 4 * 4;
  }
  __host__ __device__ static constexpr int64_t position_offset(int64_t assignments, int64_t experts) {
    return tiles_offset(assignments) + 4 * tile_capacity(assignments, experts);
  }
  __host__ __device__ static constexpr int64_t ints(int64_t assignments, int64_t experts) {
    return position_offset(assignments, experts) + assignments;
  }
};

namespace {

constexpr int kRouteThreads = 1024;
constexpr int kOperandWarps = 8;
constexpr int kDownWarps = 4;

// Exact FP16 constants of the mul1 codebook affine transform:
//   w = half(0x1eee) * (1024 + byte_sum) + half(0xc931).
constexpr float kMul1Scale = 0.00676727294921875f;  // float(half(0x1eee))
constexpr float kMul1Bias = -10.3828125f;           // float(half(0xc931))

// Expert GEMM block: kWarps warps, each owning Shape::kTPW adjacent n16 output
// tiles, over one route tile of up to S::kTR rows; K streamed in S::kKC chunks,
// S::kStages deep.
constexpr int kWarps = 8;
constexpr int kThreads = 32 * kWarps;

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
  return wide ? static_cast<const int64_t*>(ptr)[i] : static_cast<const int32_t*>(ptr)[i];
}
__device__ __forceinline__ int64_t local_expert(const Routing& routing, int64_t assignment) {
  const int64_t global = integer_at(routing.ids, routing.ids64, assignment);
  if (global < 0 || global >= routing.global_experts) return -1;
  const int64_t local = integer_at(routing.expert_map, routing.map64, global);
  return local >= 0 && local < routing.local_experts ? local : -1;
}
__device__ __forceinline__ const half* expert_part(const Routing& routing, int64_t expert,
                                                  int projection, int part) {
  return reinterpret_cast<const half*>(routing.pointers[expert * 9 + projection * 3 + part]);
}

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

template <class C, bool kMixed>
__global__ void __launch_bounds__(kRouteThreads)
route(Routing routing, int64_t assignments, int* table) {
  extern __shared__ int route_shared[];
  const int experts = static_cast<int>(routing.local_experts);
  int* cursor = route_shared;
  int* row_begin = cursor + experts;
  int* tile_begin = row_begin + experts;   // experts + 1 entries
  for (int e = threadIdx.x; e < experts; e += blockDim.x) {
    cursor[e] = 0;
    int64_t width = C::kIntermediate;
    if constexpr (kMixed) {
      width = routing.metadata[int64_t(e) * 12 + 1];
      if (width != C::kIntermediate && width != C::kIntermediate - 128) __trap();
    }
    for (int q = 0; q < 3; ++q) {
      const int64_t* meta = routing.metadata + int64_t(e) * 12 + q * 4;
      const int64_t in = q < 2 ? C::kHidden : width;
      const int64_t out = q < 2 ? width : C::kHidden;
      const uintptr_t trellis = static_cast<uintptr_t>(routing.pointers[int64_t(e) * 9 + q * 3]);
      if (meta[0] != in || meta[1] != out || meta[2] != C::kBitsX2 || meta[3] != kCodebook ||
          (trellis & 15) != 0) {
        __trap();
      }
    }
  }
  __syncthreads();
  for (int64_t a = threadIdx.x; a < assignments; a += blockDim.x) {
    const int64_t e = local_expert(routing, a);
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
    tiles += (cursor[e] + kTileRows - 1) / kTileRows;
  }
  int row_at, tile_at, row_total, tile_total;
  block_scan2(rows, tiles, row_at, tile_at, row_total, tile_total);
  for (int e = e0; e < e1; ++e) {
    const int count = cursor[e];
    row_begin[e] = row_at;
    tile_begin[e] = tile_at;
    cursor[e] = row_at;
    row_at += count;
    tile_at += (count + kTileRows - 1) / kTileRows;
  }
  if (threadIdx.x == 0) {
    tile_begin[experts] = tile_total;
    table[0] = row_total;
    table[1] = tile_total;
    table[2] = 0;
  }
  __syncthreads();
  int* slot_begin = tile_begin + experts + 1;
  int* by_rank = slot_begin + experts;
  auto rows_of = [&](int e) {
    return (e + 1 < experts ? row_begin[e + 1] : row_total) - row_begin[e];
  };
  for (int e = threadIdx.x; e < experts; e += blockDim.x) {
    const int rows_e = rows_of(e);
    int rank = 0;
    for (int o = 0; o < experts; ++o) {
      const int rows_o = rows_of(o);
      rank += rows_o > rows_e || (rows_o == rows_e && o < e);
    }
    by_rank[rank] = e;
  }
  __syncthreads();
  // Count hi tiles (rows > 32) and lo tiles (rows <= 32) separately so hi tiles
  // occupy contiguous [0 .. hi_total - 1] and lo tiles [hi_total .. tile_total - 1],
  // still ordered descending by expert size within each partition!
  int hi_here = 0;
  int lo_here = 0;
  for (int r = e0; r < e1; ++r) {
    const int cnt = rows_of(by_rank[r]);
    const int n_tiles = (cnt + kTileRows - 1) / kTileRows;
    const int n_hi = cnt / kTileRows + ((cnt % kTileRows) > 32 ? 1 : 0);
    hi_here += n_hi;
    lo_here += n_tiles - n_hi;
  }
  int hi_at, lo_at, hi_total, lo_total;
  block_scan2(hi_here, lo_here, hi_at, lo_at, hi_total, lo_total);
  if (threadIdx.x == 0) table[2] = hi_total;
  // Store hi slot in slot_begin[e] (packed: low 16 = hi_start, high 16 = lo_start).
  // Use row_begin/tile_begin safely: assignments <= 2048*6 = 12288 < 65535.
  for (int r = e0; r < e1; ++r) {
    const int e = by_rank[r];
    const int cnt = rows_of(e);
    const int n_tiles = (cnt + kTileRows - 1) / kTileRows;
    const int n_hi = cnt / kTileRows + ((cnt % kTileRows) > 32 ? 1 : 0);
    slot_begin[e] = (hi_at & 0xffff) | ((hi_total + lo_at) << 16);
    hi_at += n_hi;
    lo_at += n_tiles - n_hi;
  }
  __syncthreads();
  int4* tile_table = reinterpret_cast<int4*>(table + Layout::tiles_offset(assignments));
  for (int t = threadIdx.x; t < tile_total; t += blockDim.x) {
    int lo = 0;
    int hi = experts;
    while (hi - lo > 1) {
      const int mid = (lo + hi) >> 1;
      if (tile_begin[mid] <= t) lo = mid; else hi = mid;
    }
    const int local_t = t - tile_begin[lo];
    const int first = row_begin[lo] + local_t * kTileRows;
    const int end = lo + 1 < experts ? row_begin[lo + 1] : row_total;
    const int width = kMixed ? static_cast<int>(routing.metadata[int64_t(lo) * 12 + 1]) : 0;
    const int tile_rows = min(kTileRows, end - first);
    const int packed = slot_begin[lo];
    // For any expert, all full 64-row tiles precede the single possible <=32-row tail tile.
    const int dst = tile_rows > 32 ? ((packed & 0xffff) + local_t) : (static_cast<unsigned int>(packed) >> 16);
    tile_table[dst] = make_int4(lo, first, tile_rows, width);
  }
  int* sorted = table + Layout::sorted_offset();
  int* position = table + Layout::position_offset(assignments, routing.local_experts);
  for (int64_t a = threadIdx.x; a < assignments; a += blockDim.x) {
    const int64_t e = local_expert(routing, a);
    int at = -1;
    if (e >= 0) {
      at = atomicAdd(&cursor[e], 1);
      sorted[at] = static_cast<int>(a);
    }
    position[a] = at;
  }
}

// --------------------------------------------------------------------------
// Tensor-core operands (single-FP16 hi-only with exact per-row power-of-2 scale).

__device__ __forceinline__ int split_exponent(float peak) {
  const int biased = static_cast<int>(__float_as_uint(peak) >> 23);
  return peak == 0.0f ? 0 : min(141 - biased, 126);
}
__device__ __forceinline__ float pow2(int e) { return __uint_as_float(uint32_t(127 + e) << 23); }

__device__ __forceinline__ void h128_register_stage(float (&v)[16], int distance) {
  float next[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float other = v[i ^ distance];
    next[i] = (i & distance) ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = next[i];
}
template <bool kScale = true>
__device__ __forceinline__ void hadamard128_group(float (&v)[16], int lane) {
  h128_register_stage(v, 1);
  h128_register_stage(v, 2);
  h128_register_stage(v, 4);
#pragma unroll
  for (int d = 1; d < 8; d <<= 1) {
    const bool upper = (lane & d) != 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float other = __shfl_xor_sync(0xffffffffu, v[i], d);
      v[i] = upper ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
    }
  }
  h128_register_stage(v, 8);
  if constexpr (kScale) {
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = __fmul_rn(v[i], kH128Scale);
  }
}

__device__ __forceinline__ void load8(const __nv_bfloat16* p, bool vec, float* f) {
  if (vec) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      f[2 * q] = __uint_as_float(w[q] << 16);
      f[2 * q + 1] = __uint_as_float(w[q] & 0xffff0000u);
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) f[j] = __bfloat162float(p[j]);
  }
}
__device__ __forceinline__ void load8(const half* p, bool vec, float* f) {
  if (vec) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 pair = __half22float2(*reinterpret_cast<const __half2*>(&w[q]));
      f[2 * q] = pair.x;
      f[2 * q + 1] = pair.y;
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) f[j] = __half2float(p[j]);
  }
}
__device__ __forceinline__ void load8(const float* p, float* f) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  const float4 b = *reinterpret_cast<const float4*>(p + 4);
  f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w;
  f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
}
__device__ __forceinline__ bool aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

template <int kVals>
__device__ __forceinline__ float lane_peak(const float (&v)[kVals]) {
  float peak = 0.0f;
#pragma unroll
  for (int i = 0; i < kVals; ++i) peak = fmaxf(peak, fabsf(v[i]));
  return peak;
}

__device__ __forceinline__ uint32_t pack_halves(__half a, __half b) {
  return uint32_t(__half_as_ushort(a)) | (uint32_t(__half_as_ushort(b)) << 16);
}
// Eight consecutive operand values y = v 2^e as single FP16 halves (16-byte aligned).
// Returns the exact FP32 sum of the 8 stored FP16 halves (for deferred mul1 bias).
__device__ __forceinline__ float store8_hi(const float* v, float scale, __half* hi) {
  uint32_t h[4];
  float s = 0.0f;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const __half2 hh = __float22half2_rn(
        make_float2(__fmul_rn(v[2 * q], scale), __fmul_rn(v[2 * q + 1], scale)));
    h[q] = *reinterpret_cast<const uint32_t*>(&hh);
    const float2 pr = __half22float2(hh);
    s = __fadd_rn(s, __fadd_rn(pr.x, pr.y));
  }
  *reinterpret_cast<uint4*>(hi) = make_uint4(h[0], h[1], h[2], h[3]);
  return s;
}

__device__ __forceinline__ void input_span(const __nv_bfloat16* row, const half* suh, bool vec,
                                           int it, int lane_col, int lane, float (&v)[16]) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int col = 512 * it + 64 * h + lane_col;
    float xf[8];
    float sf[8];
    load8(row + col, vec, xf);
    load8(suh + col, vec, sf);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[8 * h + j] = __fmul_rn(xf[j], sf[j]);
  }
  hadamard128_group<false>(v, lane);
}

template <class C>
struct InputBlock {
  static constexpr int kSpansPerWarp = 2;
  static constexpr int kWarps = C::kInIters / kSpansPerWarp;
  static_assert(C::kInIters % kSpansPerWarp == 0 && kWarps <= 32, "input spans per warp");
};

// Single-sync gate/up operand builder: reduces both peak and FP32 row sum
// before the single __syncthreads() (zero __half2float conversions).
template <class C, int Projections>
__global__ void __launch_bounds__(32 * InputBlock<C>::kWarps)
gate_up_operand(const __nv_bfloat16* x, Routing routing, const int* table, int first,
                __half* operand, float2* unscale) {
  constexpr int kSpans = InputBlock<C>::kSpansPerWarp;
  constexpr int kW = InputBlock<C>::kWarps;
  __shared__ float warp_peak[kW];
  __shared__ float warp_sum[kW];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int lane_col = 128 * (lane >> 3) + 8 * (lane & 7);
  const int* sorted = table + Layout::sorted_offset();
  const int64_t tasks = int64_t(table[0]) * Projections;
  for (int64_t task = blockIdx.x; task < tasks; task += gridDim.x) {
    const int64_t pos = task / Projections;
    const int projection = first + static_cast<int>(task % Projections);
    const int64_t assignment = __ldg(sorted + pos);
    const half* suh = expert_part(routing, local_expert(routing, assignment), projection, 1);
    const __nv_bfloat16* row = x + (assignment / routing.topk) * C::kHidden;
    const bool vec = aligned16(row) && aligned16(suh);
    float v[kSpans][16];
    float peak = 0.0f;
#pragma unroll
    for (int s = 0; s < kSpans; ++s) {
      input_span(row, suh, vec, kSpans * warp + s, lane_col, lane, v[s]);
      peak = fmaxf(peak, lane_peak(v[s]));
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    if (lane == 0) warp_peak[warp] = peak;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < kW; ++w) peak = fmaxf(peak, warp_peak[w]);
    const int e = split_exponent(__fmul_rn(peak, kH128Scale));
    const float scale = __fmul_rn(pow2(e), kH128Scale);
    __half* out = operand + task * C::kHidden;
    float lsum = 0.0f;
#pragma unroll
    for (int s = 0; s < kSpans; ++s) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = 512 * (kSpans * warp + s) + 64 * h + lane_col;
        lsum = __fadd_rn(lsum, store8_hi(&v[s][8 * h], scale, out + col));
      }
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) lsum = __fadd_rn(lsum, __shfl_xor_sync(0xffffffffu, lsum, d));
    if (lane == 0) warp_sum[warp] = lsum;
    __syncthreads();
    if (threadIdx.x == 0) {
      float total_sum = 0.0f;
#pragma unroll
      for (int w = 0; w < kW; ++w) total_sum = __fadd_rn(total_sum, warp_sum[w]);
      const float inv = pow2(-e);
      unscale[task] =
          make_float2(__fmul_rn(inv, kMul1Scale), __fmul_rn(__fmul_rn(inv, total_sum), kMul1Bias));
    }
    if (task + gridDim.x < tasks) __syncthreads();
  }
}

__device__ __forceinline__ float down_input(float g, float u, float gate_svh, float up_svh,
                                            float down_suh, float limit) {
  float gv = __fmul_rn(g, gate_svh);
  float uv = __fmul_rn(u, up_svh);
  swiglu_clamp(gv, uv, limit);
  const float silu = gv / __fadd_rn(1.0f, __expf(-gv));
  return __fmul_rn(__fmul_rn(silu, uv), down_suh);
}

// Writes each position's single-FP16 down operand into the first half of its
// own FP32 gate_result row (stride 2 * C::kIntermediate halves -> race-free).
template <class C, bool kMixed>
__global__ void __launch_bounds__(32 * kDownWarps)
down_operand(Routing routing, const int* table, float* gate_result, const float* up_result,
             float2* unscale, float limit) {
  constexpr int kFull = C::kMidFull;
  constexpr int kTail = C::kMidTail;
  constexpr int kTailBase = 512 * kFull;
  static_assert(!kMixed || kTail > 0, "mixed widths drop the last tail block");
  const int lane = threadIdx.x & 31;
  const int lane_col = 128 * (lane >> 3) + 8 * (lane & 7);
  const int* sorted = table + Layout::sorted_offset();
  const int64_t tasks = table[0];
  for (int64_t pos = int64_t(blockIdx.x) * kDownWarps + (threadIdx.x >> 5); pos < tasks;
       pos += int64_t(gridDim.x) * kDownWarps) {
    const int64_t expert = local_expert(routing, sorted[pos]);
    const half* gate_svh = expert_part(routing, expert, 0, 2);
    const half* up_svh = expert_part(routing, expert, 1, 2);
    const half* down_suh = expert_part(routing, expert, 2, 1);
    const bool vec = aligned16(gate_svh) && aligned16(up_svh) && aligned16(down_suh);
    const float* gate = gate_result + pos * C::kIntermediate;
    const float* up = up_result + pos * C::kIntermediate;
    bool narrow = false;
    if constexpr (kMixed) narrow = routing.metadata[expert * 12 + 1] != C::kIntermediate;

    float v[kFull > 0 ? kFull : 1][16];
#pragma unroll
    for (int f = 0; f < kFull; ++f) {
      float g[16];
      float u[16];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        load8(gate + 512 * f + lane_col + 64 * h, &g[8 * h]);
        load8(up + 512 * f + lane_col + 64 * h, &u[8 * h]);
      }
      hadamard128_group(g, lane);
      hadamard128_group(u, lane);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = 512 * f + lane_col + 64 * h;
        float gs[8];
        float us[8];
        float ds[8];
        load8(gate_svh + col, vec, gs);
        load8(up_svh + col, vec, us);
        load8(down_suh + col, vec, ds);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          v[f][8 * h + j] = down_input(g[8 * h + j], u[8 * h + j], gs[j], us[j], ds[j], limit);
        }
      }
      hadamard128_group(v[f], lane);
    }
    float w[kTail > 0 ? kTail : 1][4];
#pragma unroll
    for (int t = 0; t < kTail; ++t) {
      if (narrow && t == kTail - 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) w[t][i] = 0.0f;
        continue;
      }
      const int base = kTailBase + 128 * t;
      float g[4];
      float u[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        g[i] = gate[base + lane + 32 * i];
        u[i] = up[base + lane + 32 * i];
      }
      hadamard128_warp(g, lane);
      hadamard128_warp(u, lane);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int col = base + lane + 32 * i;
        w[t][i] = down_input(g[i], u[i], __half2float(gate_svh[col]), __half2float(up_svh[col]),
                             __half2float(down_suh[col]), limit);
      }
      hadamard128_warp(w[t], lane);
    }

    float peak = 0.0f;
#pragma unroll
    for (int f = 0; f < kFull; ++f) peak = fmaxf(peak, lane_peak(v[f]));
#pragma unroll
    for (int t = 0; t < kTail; ++t) peak = fmaxf(peak, lane_peak(w[t]));
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    const int e = split_exponent(peak);
    const float scale = pow2(e);
    __half* out = reinterpret_cast<__half*>(gate_result + pos * C::kIntermediate);
    float lsum = 0.0f;
#pragma unroll
    for (int f = 0; f < kFull; ++f) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int col = 512 * f + lane_col + 64 * h;
        lsum = __fadd_rn(lsum, store8_hi(&v[f][8 * h], scale, out + col));
      }
    }
#pragma unroll
    for (int t = 0; t < kTail; ++t) {
      if (narrow && t == kTail - 1) continue;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int k = kTailBase + 128 * t + lane + 32 * i;
        const __half hval = __float2half_rn(__fmul_rn(w[t][i], scale));
        out[k] = hval;
        lsum = __fadd_rn(lsum, __half2float(hval));
      }
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) lsum = __fadd_rn(lsum, __shfl_xor_sync(0xffffffffu, lsum, d));
    if (lane == 0) {
      const float inv = pow2(-e);
      unscale[pos] =
          make_float2(__fmul_rn(inv, kMul1Scale), __fmul_rn(__fmul_rn(inv, lsum), kMul1Bias));
    }
  }
}

// --------------------------------------------------------------------------
// Expert GEMM.

__device__ __forceinline__ uint32_t smem_address(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void copy16_to(uint32_t dst, const void* src, int src_size) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src),
               "r"(src_size));
}
__device__ __forceinline__ void copy_commit() { asm volatile("cp.async.commit_group;"); }
template <int kPending>
__device__ __forceinline__ void copy_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kPending));
}
// Direct C-accumulating MMA: d = A * B + d (FP16 in, FP32 accumulate).
__device__ __forceinline__ void mma_acc(const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                        float (&d)[4]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <bool kUseImad>
__device__ __forceinline__ uint32_t mul1_raw_half2(uint32_t s0, uint32_t s1) {
  const uint32_t sum0 = __dp4a(s0 * 0x83DCD12Du, 0x01010101u, 0x6400u);
  const uint32_t sum1 = __dp4a(s1 * 0x83DCD12Du, 0x01010101u, 0x6400u);
  if constexpr (kUseImad) {
    uint32_t packed;
    asm("mad.lo.u32 %0, %1, 65536, %2;" : "=r"(packed) : "r"(sum1), "r"(sum0));
    return packed;
  } else {
    return __byte_perm(sum0, sum1, 0x5410);
  }
}

template <int kPos>
__device__ __forceinline__ uint32_t bfe16(uint32_t x) {
  if constexpr (kPos == 0) {
    return x & 0xffffu;
  } else if constexpr (kPos == 8) {
    return __byte_perm(x, 0u, 0x4421);
  } else if constexpr (kPos == 16) {
    return x >> 16;
  } else {
    uint32_t out;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(out) : "r"(x), "n"(kPos));
    return out;
  }
}

// Specialized bit-exact mul1 A-fragment unpack for bits_x2 = 4 and 6.
template <int kBitsX2>
__device__ __forceinline__ void decode_fragment(
    const uint32_t (&words)[PrefillTileRing<kBitsX2>::kLoadWords], int shift, int rshift,
    uint32_t (&a)[4]) {
  uint32_t s[8];
  if constexpr (kBitsX2 == 4) {
    const uint32_t u0 = __funnelshift_l(words[1], words[0], shift);
    const uint32_t u2 = u0 >> 2;
    const uint32_t u4 = u0 >> 4;
    const uint32_t u6 = u0 >> 6;
    s[0] = u0 >> 16;
    s[1] = __byte_perm(u6, 0u, 0x4421);
    s[2] = __byte_perm(u4, 0u, 0x4421);
    s[3] = __byte_perm(u2, 0u, 0x4421);
    s[4] = __byte_perm(u0, 0u, 0x4421);
    s[5] = u6 & 0xffffu;
    s[6] = u4 & 0xffffu;
    s[7] = u2 & 0xffffu;
  } else if constexpr (kBitsX2 == 6) {
    const uint32_t u0 = __funnelshift_l(words[1], words[0], shift);
    const uint32_t v = __funnelshift_r(words[1], words[0], rshift);
    s[0] = u0 >> 16;
    s[1] = bfe16<13>(u0);
    s[2] = bfe16<10>(u0);
    s[3] = bfe16<7>(u0);
    s[4] = bfe16<4>(u0);
    s[5] = bfe16<1>(u0);
    s[6] = bfe16<3>(v);
    s[7] = v & 0xffffu;
  } else {
    using Ring = PrefillTileRing<kBitsX2>;
    uint32_t u[Ring::kWindowWords];
#pragma unroll
    for (int i = 0; i < Ring::kWindowWords; ++i) {
      const uint32_t next = i + 1 < Ring::kLoadWords ? words[i + 1] : 0u;
      u[i] = __funnelshift_l(next, words[i], shift);
    }
    s[0] = window_state<Ring::rel(0), Ring::kWindowWords>(u);
    s[1] = window_state<Ring::rel(1), Ring::kWindowWords>(u);
    s[2] = window_state<Ring::rel(2), Ring::kWindowWords>(u);
    s[3] = window_state<Ring::rel(3), Ring::kWindowWords>(u);
    s[4] = window_state<Ring::rel(4), Ring::kWindowWords>(u);
    s[5] = window_state<Ring::rel(5), Ring::kWindowWords>(u);
    s[6] = window_state<Ring::rel(6), Ring::kWindowWords>(u);
    s[7] = window_state<Ring::rel(7), Ring::kWindowWords>(u);
  }
  a[0] = mul1_raw_half2<true>(s[0], s[1]);
  a[1] = mul1_raw_half2<true>(s[4], s[5]);
  a[2] = mul1_raw_half2<false>(s[2], s[3]);
  a[3] = mul1_raw_half2<false>(s[6], s[7]);
}

struct Gemm {
  const int* table;
  int64_t assignments;     // routing table capacity
  const int64_t* pointers;
  const __half* operand;   // GateUp: [pos][projection][k]; Down: [pos][k] at stride 2*K
  const float2* unscale;   // [pos][projection] = {2^-e * kMul1Scale, 2^-e * kMul1Bias * sum_x}
  float* out;              // [projection][pos][n]
  int64_t out_projection;  // FP32 elements between the projections' outputs
};

// Compile-time GEMM shape parameterized by tile row budget kTR (32 -> 3 blk/SM
// for small tiles, 64 -> 2 blk/SM for large tiles), kKC (64 or 128), and
// kStages (2 or 3).
template <int K, int N, int Projections, int First, int TPW, int BitsX2, bool Mixed, int TR,
          int KC, int Stages, int MinBlks>
struct Shape {
  static constexpr bool kMixed = Mixed;
  static constexpr int kK = K;
  static constexpr int kN = N;
  static constexpr int kProjections = Projections;
  static constexpr int kFirst = First;
  static constexpr int kTPW = TPW;
  static constexpr int kBitsX2 = BitsX2;
  static constexpr int kTR = TR;
  static constexpr int kKC = KC;
  static constexpr int kSteps = KC / 16;
  static constexpr int kStages = Stages;
  static constexpr int kMinBlks = MinBlks;
  static constexpr int kTileBytes = 16 * BitsX2;
  static constexpr int kBlockTiles = kWarps * TPW;
  static constexpr int kChunks = K / KC;
  static constexpr int kTilesN = N / 16;
  static constexpr int kColBlocks = (N + 16 * kBlockTiles - 1) / (16 * kBlockTiles);
  static constexpr bool kPartialColBlock = (N % (16 * kBlockTiles)) != 0;
  // GateUp operand is packed [pos][pi][K] in FP16; Down operand lives in-place
  // in FP32 gate_result [pos][K] floats = stride 2 * K halves.
  static constexpr int64_t kRowHalves =
      First < 2 ? int64_t(Projections) * K : 2 * int64_t(K);
  static constexpr uint32_t kStageW = TR * KC * 2;
  static constexpr uint32_t kStageBytes = kStageW + kSteps * kBlockTiles * kTileBytes;
  static constexpr int kSmemBytes = Stages * kStageBytes;
  static_assert(K % KC == 0 && KC % 64 == 0 && N % 128 == 0 && kChunks >= Stages - 1, "GEMM shape");
  static_assert(kStageBytes % 16 == 0 && kTileBytes % 16 == 0, "16-byte aligned stages and tiles");
  static_assert(!Mixed || (First < 2 ? (N - 128) % 128 == 0
                                     : (K - 128) % KC == 0 && (K - 128) / KC >= Stages - 1),
                "mixed-width GEMM shape");
};

// Two-tier occupancy GEMM shapes (TPW = 2 across all shapes including 640 and
// mixed 640/512):
//   - Lo (rows <= 32): TR=32, KC=64, 3 stages, 3 blk/SM (80 regs, 30 KiB SMEM)
//   - Hi (rows > 32):  TR=64, GateUp KC=128 2 stages (56 KiB, half barriers),
//                      Down KC=64 3 stages (42 KiB), 2 blk/SM (128 regs)
template <class C, int Projections, int First, bool Mixed = false>
using GateUpLoShape =
    Shape<C::kHidden, C::kIntermediate, Projections, First, 2, C::kBitsX2, Mixed, 32, 64, 3, 3>;
template <class C, int Projections, int First, bool Mixed = false>
using GateUpHiShape =
    Shape<C::kHidden, C::kIntermediate, Projections, First, 2, C::kBitsX2, Mixed, 64, 128, 2, 2>;
template <class C, bool Mixed = false>
using DownLoShape = Shape<C::kIntermediate, C::kHidden, 1, 2, 2, C::kBitsX2, Mixed, 32, 64, 3, 3>;
template <class C, bool Mixed = false>
using DownHiShape = Shape<C::kIntermediate, C::kHidden, 1, 2, 2, C::kBitsX2, Mixed, 64, 64, 3, 2>;

template <class S>
__device__ __forceinline__ uint32_t next_stage(uint32_t offset) {
  return offset + S::kStageBytes == S::kStages * S::kStageBytes ? 0u : offset + S::kStageBytes;
}
__device__ __forceinline__ void ldmatrix4_at(uint32_t address, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(address));
}
__device__ __forceinline__ void ldmatrix2_at(uint32_t address, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(r0), "=r"(r1)
               : "r"(address));
}
__device__ __forceinline__ uint32_t lds32(uint32_t address) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(address));
  return v;
}

// K loop and epilogue for kG 8-row groups (single-FP16 hi-only B, paired
// ldmatrix.x4 loading two 8-row groups at once, direct C-accumulating MMA,
// deferred mul1 scale+bias, and partial tail warp-active guard).
template <int kG, class S, class Load>
__device__ __forceinline__ void run_tile(const Gemm& p, uint32_t smem, Load& load, int rows,
                                         int first, int pi, int cb, int tile_chunks,
                                         int tiles_n) {
  const int chunks = S::kMixed ? tile_chunks : S::kChunks;
  constexpr int TPW = S::kTPW;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const bool warp_active = !S::kPartialColBlock || (cb * S::kBlockTiles + TPW * warp < tiles_n);
  using Ring = PrefillTileRing<S::kBitsX2>;
  float sum[TPW][kG][4];
#pragma unroll
  for (int j = 0; j < TPW; ++j) {
#pragma unroll
    for (int g = 0; g < kG; ++g) {
#pragma unroll
      for (int i = 0; i < 4; ++i) sum[j][g][i] = 0.0f;
    }
  }
  // Sub-chunked 64-half (128-byte) swizzled B layout: supports both kKC=64
  // (1 sub-chunk) and kKC=128 (2 sub-chunks) identically and bank-conflict-free.
  const int x = ((lane >> 3) & 1) ^ (lane & 7);
  const uint32_t b_lane = smem + ((lane >> 4) * 8 + (lane & 7)) * 128;
  uint32_t w_lane[Ring::kLoadWords];
  int shift;
  int rshift;
  {
    const PrefillLaneWindow<S::kBitsX2> window(lane);
    shift = window.shift;
    rshift = 27 - shift;
#pragma unroll
    for (int i = 0; i < Ring::kLoadWords; ++i) {
      w_lane[i] = smem + S::kStageW + TPW * warp * S::kTileBytes + 4 * window.word[i];
    }
  }

  constexpr int kBLoads = (kG + 1) / 2;
  auto compute_stage = [&](uint32_t read_off) {
    if (!warp_active) return;
#pragma unroll
    for (int step = 0; step < S::kSteps; ++step) {
      uint32_t a[TPW][4];
#pragma unroll
      for (int j = 0; j < TPW; ++j) {
        uint32_t words[Ring::kLoadWords];
#pragma unroll
        for (int i = 0; i < Ring::kLoadWords; ++i) {
          words[i] = lds32(w_lane[i] + read_off + step * (S::kBlockTiles * S::kTileBytes) +
                           j * S::kTileBytes);
        }
        decode_fragment<S::kBitsX2>(words, shift, rshift, a[j]);
      }
      const int sub = step >> 2;
      const int st4 = step & 3;
      const uint32_t bsrc = b_lane + read_off + sub * (S::kTR * 128) + ((x ^ (2 * st4)) * 16);
      uint32_t b[2][4];
      auto load_b = [&](int idx) {
        const uint32_t addr = bsrc + idx * 16 * 128;
        if (2 * idx + 1 < kG) {
          ldmatrix4_at(addr, b[idx & 1]);
        } else {
          ldmatrix2_at(addr, b[idx & 1][0], b[idx & 1][1]);
        }
      };
      load_b(0);
#pragma unroll
      for (int idx = 0; idx < kBLoads; ++idx) {
        if (idx + 1 < kBLoads) load_b(idx + 1);
        const uint32_t (&bp)[4] = b[idx & 1];
        const int g0 = 2 * idx;
#pragma unroll
        for (int j = 0; j < TPW; ++j) {
          mma_acc(a[j], bp[0], bp[1], sum[j][g0]);
        }
        if (g0 + 1 < kG) {
#pragma unroll
          for (int j = 0; j < TPW; ++j) {
            mma_acc(a[j], bp[2], bp[3], sum[j][g0 + 1]);
          }
        }
      }
    }
  };

  if constexpr (S::kStages == 2 && (S::kChunks % 2 == 0)) {
    // 2-stage unrolled chunk loop (GateUpHiShape KC=128): compile-time stage
    // offsets (0 and S::kStageBytes) eliminate read/stage muxing.
    load(0u);
    copy_commit();
#pragma unroll 1
    for (int chunk = 0; chunk < chunks; chunk += 2) {
      copy_wait<0>();
      __syncthreads();
      load(S::kStageBytes);
      copy_commit();
      compute_stage(0u);
      copy_wait<0>();
      __syncthreads();
      if (chunk + 2 < chunks) {
        load(0u);
        copy_commit();
      }
      compute_stage(S::kStageBytes);
    }
  } else {
    uint32_t write_off = 0;
#pragma unroll
    for (int s = 0; s < S::kStages - 1; ++s) {
      load(write_off);
      write_off = next_stage<S>(write_off);
      copy_commit();
    }
    uint32_t read = 0;
    for (int chunk = 0; chunk < chunks; ++chunk) {
      copy_wait<S::kStages - 2>();
      __syncthreads();
      if (chunk + S::kStages - 1 < chunks) {
        load(write_off);
        write_off = next_stage<S>(write_off);
      }
      copy_commit();
      compute_stage(read);
      read = next_stage<S>(read);
    }
  }

  if (!warp_active) return;
  const int t = lane & 3;
#pragma unroll
  for (int j = 0; j < TPW; ++j) {
    const int tile_col = cb * S::kBlockTiles + TPW * warp + j;
    if constexpr (S::kPartialColBlock) {
      if (tile_col >= tiles_n) continue;
    }
    const int col = tile_col * 16 + (lane >> 2);
#pragma unroll
    for (int g = 0; g < kG; ++g) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int r = 8 * g + 2 * t + c;
        if (r < rows) {
          const int64_t pos = first + r;
          const float2 sb = __ldg(p.unscale + pos * S::kProjections + pi);
          float* out = p.out + pi * p.out_projection + pos * S::kN + col;
          out[0] = __fmaf_rn(sum[j][g][c], sb.x, sb.y);
          out[8] = __fmaf_rn(sum[j][g][2 + c], sb.x, sb.y);
        }
      }
    }
  }
}

// kRowMode: 0 = all rows 1..64, 1 = lo rows 1..32 (TR=32, 3 blk/SM), 2 = hi rows 33..64 (TR=64, 2 blk/SM).
template <class S, int kRowMode>
__global__ void __launch_bounds__(kThreads, S::kMinBlks) gemm(Gemm p) {
  extern __shared__ __align__(16) unsigned char gemm_shared[];
  const uint32_t smem = smem_address(gemm_shared);
  const int item = static_cast<int>(blockIdx.x);
  int tile_begin = 0;
  int tile_count = __ldg(p.table + 1);
  if constexpr (kRowMode == 1) {
    const int hi_total = __ldg(p.table + 2);
    tile_begin = hi_total;
    tile_count -= hi_total;
  } else if constexpr (kRowMode == 2) {
    tile_count = __ldg(p.table + 2);
  }
  const int items = tile_count * (S::kProjections * S::kColBlocks);
  if (item >= items) return;
  const int local_tile = item / (S::kProjections * S::kColBlocks);
  const int rest = item - local_tile * (S::kProjections * S::kColBlocks);
  const int tile_index = tile_begin + local_tile;
  const int pi = rest / S::kColBlocks;
  const int cb = rest % S::kColBlocks;
  const int4 tile =
      reinterpret_cast<const int4*>(p.table + Layout::tiles_offset(p.assignments))[tile_index];
  const int rows = tile.z;
  const unsigned char* trellis = reinterpret_cast<const unsigned char*>(
      __ldg(p.pointers + int64_t(tile.x) * 9 + (S::kFirst + pi) * 3));
  const __half* operand =
      p.operand + int64_t(tile.y) * S::kRowHalves + int64_t(pi) * S::kK;
  int tiles_n = S::kTilesN;
  int tile_chunks = S::kChunks;
  if constexpr (S::kMixed) {
    if constexpr (S::kFirst < 2) {
      if (cb * 16 * S::kBlockTiles >= tile.w) return;
      tiles_n = tile.w / 16;
    } else {
      tile_chunks = tile.w / S::kKC;
    }
  }
  const int64_t w_chunk = int64_t(S::kSteps) * tiles_n * S::kTileBytes;

  const int tid = threadIdx.x;
  constexpr int kTileVecs = S::kTileBytes / 16;
  constexpr int kStepVectors = S::kBlockTiles * kTileVecs;
  constexpr int kWVectors = S::kSteps * kStepVectors;
  constexpr int kWCopies = (kWVectors + kThreads - 1) / kThreads;
  constexpr int kBVecsPerRow = S::kKC / 8;
  constexpr int kBRowsPerPass = kThreads / kBVecsPerRow;
  constexpr int kBPasses = S::kTR / kBRowsPerPass;
  const int r0 = tid / kBVecsPerRow;
  const int ck = tid % kBVecsPerRow;
  const int sub = ck >> 3;
  const int ck8 = ck & 7;
  const int padded_rows = (rows + 7) & ~7;
  bool b_live[kBPasses];
  int b_size[kBPasses];
  const __half* b_src[kBPasses];
  uint32_t b_dst[kBPasses];
#pragma unroll
  for (int bp = 0; bp < kBPasses; ++bp) {
    const int r = r0 + bp * kBRowsPerPass;
    b_live[bp] = r < padded_rows;
    b_size[bp] = r < rows ? 16 : 0;
    b_src[bp] = operand + int64_t(r < rows ? r : 0) * S::kRowHalves + ck * 8;
    b_dst[bp] = smem + sub * (S::kTR * 128) + r * 128 + (ck8 ^ (r & 7)) * 16;
  }
  const int valid_tiles =
      S::kPartialColBlock ? min(S::kBlockTiles, tiles_n - cb * S::kBlockTiles) : S::kBlockTiles;
  const int valid_step_vecs = valid_tiles * kTileVecs;
  bool w_live[kWCopies];
  const unsigned char* w_src[kWCopies];
#pragma unroll
  for (int j = 0; j < kWCopies; ++j) {
    const int w = tid + j * kThreads;
    const int step_idx = w / kStepVectors;
    const int vec_in_step = w % kStepVectors;
    w_live[j] = (w < kWVectors) && (!S::kPartialColBlock || vec_in_step < valid_step_vecs);
    if (w_live[j]) {
      w_src[j] = trellis +
                 (int64_t(step_idx) * tiles_n + int64_t(cb) * S::kBlockTiles) * S::kTileBytes +
                 vec_in_step * 16;
    } else {
      w_src[j] = trellis;
    }
  }
  const uint32_t w_dst = smem + S::kStageW + tid * 16;
  auto load = [&](uint32_t stage_off) {
#pragma unroll
    for (int bp = 0; bp < kBPasses; ++bp) {
      if (b_live[bp]) {
        copy16_to(b_dst[bp] + stage_off, b_src[bp], b_size[bp]);
        b_src[bp] += S::kKC;
      }
    }
#pragma unroll
    for (int j = 0; j < kWCopies; ++j) {
      if (w_live[j]) {
        copy16_to(w_dst + stage_off + j * kThreads * 16, w_src[j], 16);
        w_src[j] += w_chunk;
      }
    }
  };

  if constexpr (kRowMode == 1) {
    switch ((rows + 7) >> 3) {
#define EXL3_GROUPS_LO(G)       case G: run_tile<G, S>(p, smem, load, rows, tile.y, pi, cb, tile_chunks, tiles_n); break;
      EXL3_GROUPS_LO(1) EXL3_GROUPS_LO(2) EXL3_GROUPS_LO(3) EXL3_GROUPS_LO(4)
#undef EXL3_GROUPS_LO
      default: break;
    }
  } else if constexpr (kRowMode == 2) {
    switch ((rows + 7) >> 3) {
#define EXL3_GROUPS_HI(G)       case G: run_tile<G, S>(p, smem, load, rows, tile.y, pi, cb, tile_chunks, tiles_n); break;
      EXL3_GROUPS_HI(5) EXL3_GROUPS_HI(6) EXL3_GROUPS_HI(7) EXL3_GROUPS_HI(8)
#undef EXL3_GROUPS_HI
      default: break;
    }
  } else {
    switch ((rows + 7) >> 3) {
#define EXL3_GROUPS_ALL(G)       case G: run_tile<G, S>(p, smem, load, rows, tile.y, pi, cb, tile_chunks, tiles_n); break;
      EXL3_GROUPS_ALL(1) EXL3_GROUPS_ALL(2) EXL3_GROUPS_ALL(3) EXL3_GROUPS_ALL(4)
      EXL3_GROUPS_ALL(5) EXL3_GROUPS_ALL(6) EXL3_GROUPS_ALL(7) EXL3_GROUPS_ALL(8)
#undef EXL3_GROUPS_ALL
      default: break;
    }
  }
}

__device__ __forceinline__ void store8_sum(__nv_bfloat16* out, bool vec, const float* sum) {
  if (vec) {
    uint32_t w[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(sum[2 * q], sum[2 * q + 1]));
      w[q] = *reinterpret_cast<const uint32_t*>(&b2);
    }
    *reinterpret_cast<uint4*>(out) = make_uint4(w[0], w[1], w[2], w[3]);
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = __float2bfloat16_rn(sum[j]);
  }
}
__device__ __forceinline__ void store8_sum(float* out, bool vec, const float* sum) {
  if (vec) {
    *reinterpret_cast<float4*>(out) = make_float4(sum[0], sum[1], sum[2], sum[3]);
    *reinterpret_cast<float4*>(out + 4) = make_float4(sum[4], sum[5], sum[6], sum[7]);
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = sum[j];
  }
}

// FP32 combine over local routes.
template <class C, typename Out>
__global__ void combine(const float* down, const float* weights, Routing routing,
                        const int* table, int64_t assignments, int64_t rows, Out* out) {
  constexpr int kSpans = C::kHidden / 512;
  const int lane = threadIdx.x & 31;
  const int lane_col = 128 * (lane >> 3) + 8 * (lane & 7);
  const int* position = table + Layout::position_offset(assignments, routing.local_experts);
  const bool out_vec = aligned16(out);
  {
    const int64_t task = int64_t(blockIdx.x) * kOperandWarps + (threadIdx.x >> 5);
    if (task >= rows * kSpans) return;
    const int64_t row = task / kSpans;
    const int base = static_cast<int>(task % kSpans) * 512 + lane_col;
    float sum[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) sum[i] = 0.0f;
    for (int64_t route = 0; route < routing.topk; ++route) {
      const int64_t assignment = row * routing.topk + route;
      const int pos = position[assignment];
      if (pos < 0) continue;
      const half* svh = expert_part(routing, local_expert(routing, assignment), 2, 2);
      const bool vec = aligned16(svh);
      const float wscale = __fmul_rn(weights[assignment], kH128Scale);
      const float* src = down + int64_t(pos) * C::kHidden + base;
      float v[16];
      load8(src, v);
      load8(src + 64, v + 8);
      hadamard128_group<false>(v, lane);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float s[8];
        load8(svh + base + 64 * h, vec, s);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          sum[8 * h + j] = __fmaf_rn(__fmul_rn(v[8 * h + j], s[j]), wscale, sum[8 * h + j]);
        }
      }
    }
    Out* dst = out + row * C::kHidden + base;
    store8_sum(dst, out_vec, sum);
    store8_sum(dst + 64, out_vec, sum + 8);
  }
}

unsigned int warp_grid(int64_t tasks, int warps = kOperandWarps) {
  return static_cast<unsigned int>(std::min<int64_t>((tasks + warps - 1) / warps, 65535));
}

template <class S, int kRowMode>
void launch_gemm_one(const Gemm& p, int64_t max_items, cudaStream_t stream) {
  static const bool configured = [] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(gemm<S, kRowMode>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        S::kSmemBytes));
    return true;
  }();
  (void)configured;
  TORCH_CHECK(max_items <= std::numeric_limits<int>::max(), "EXL3 MoE prefill grid too large");
  if (max_items == 0) return;
  gemm<S, kRowMode><<<static_cast<unsigned int>(max_items), kThreads, S::kSmemBytes, stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <class SLo, class SHi>
void launch_gemm_tiered(const Gemm& p, int64_t max_tiles, int64_t assignments,
                        int64_t local_experts, cudaStream_t stream) {
  const int64_t max_items = max_tiles * SLo::kProjections * SLo::kColBlocks;
  if (assignments > local_experts * 24) {
    // High average rows/expert (e.g., M=2048, avg 32): single launch avoids
    // double wave-tail overhead and uses KC=128 (GateUp) / KC=64 (Down).
    launch_gemm_one<SHi, 0>(p, max_items, stream);
  } else {
    // Low/medium rows/expert (M=512, M=1024): gemm_lo runs at 3 blk/SM (80 regs);
    // gemm_hi launches at most assignments/33 tiles (4-5x smaller grid!).
    launch_gemm_one<SLo, 1>(p, max_items, stream);
    const int64_t max_hi_tiles = std::min<int64_t>(max_tiles, assignments / 33);
    if (max_hi_tiles > 0) {
      launch_gemm_one<SHi, 2>(p, max_hi_tiles * SHi::kProjections * SHi::kColBlocks, stream);
    }
  }
}

int gate_up_projections(int64_t rows) { return rows <= kJointRows ? 2 : 1; }

// FP32 workspace elements of one launch sequence of `rows` rows.
int64_t sequence_elements(int64_t hidden, int64_t intermediate, int64_t rows, int64_t topk,
                          int64_t local_experts) {
  const int64_t assignments = rows * topk;
  const int64_t projections = gate_up_projections(rows);
  const int64_t operand = std::max<int64_t>(assignments * projections * (hidden / 2),
                                            assignments * hidden);
  const int64_t results = assignments * 2 * intermediate;
  const int64_t unscale = (assignments * projections * 2 + 3) / 4 * 4;
  return operand + results + unscale + (Layout::ints(assignments, local_experts) + 3) / 4 * 4;
}

template <class C, int Projections, int First, bool kMixed>
void run_gate_up(const __nv_bfloat16* x, const Routing& routing, const Gemm& p, __half* operand,
                 float2* unscale, int64_t assignments, int64_t local_experts, int64_t max_tiles,
                 cudaStream_t stream) {
  using SLo = GateUpLoShape<C, Projections, First, kMixed>;
  using SHi = GateUpHiShape<C, Projections, First, kMixed>;
  gate_up_operand<C, Projections>
      <<<warp_grid(assignments * Projections, 1), 32 * InputBlock<C>::kWarps, 0, stream>>>(
          x, routing, p.table, First, operand, unscale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  launch_gemm_tiered<SLo, SHi>(p, max_tiles, assignments, local_experts, stream);
}

template <class C, typename Out, bool kMixed>
void run_rows(const __nv_bfloat16* x, const void* ids, bool ids64, const float* weights,
              const void* expert_map, bool map64, int64_t global_experts, const int64_t* pointers,
              const int64_t* metadata, int64_t local_experts, int64_t rows, int64_t topk, Out* out,
              float* workspace, float limit, cudaStream_t stream) {
  const int64_t assignments = rows * topk;
  const int projections = gate_up_projections(rows);
  Routing routing{ids, expert_map, pointers, metadata, global_experts, local_experts, topk,
                  ids64, map64};
  const int64_t operand_floats = std::max<int64_t>(assignments * projections * (C::kHidden / 2),
                                                   assignments * C::kHidden);
  __half* operand = reinterpret_cast<__half*>(workspace);
  float* down_result = workspace;
  float* gate_result = workspace + operand_floats;
  float* up_result = gate_result + assignments * C::kIntermediate;
  float2* unscale = reinterpret_cast<float2*>(up_result + assignments * C::kIntermediate);
  int* table = reinterpret_cast<int*>(
      up_result + assignments * C::kIntermediate + (assignments * projections * 2 + 3) / 4 * 4);
  static const bool route_configured = [] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(route<C, kMixed>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        int((5 * kMaxExperts + 1) * sizeof(int))));
    return true;
  }();
  (void)route_configured;
  route<C, kMixed><<<1, kRouteThreads, (5 * local_experts + 1) * sizeof(int), stream>>>(
      routing, assignments, table);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const int64_t max_tiles = tile_capacity(assignments, local_experts);
  Gemm p{};
  p.table = table;
  p.assignments = assignments;
  p.pointers = pointers;
  p.operand = operand;
  p.unscale = unscale;
  p.out = gate_result;
  p.out_projection = up_result - gate_result;
  static_assert(kJointRows >= kChunkRows, "all chunks run joint gate+up");
  run_gate_up<C, 2, 0, kMixed>(x, routing, p, operand, unscale, assignments, local_experts,
                               max_tiles, stream);
  using DNLo = DownLoShape<C, kMixed>;
  using DNHi = DownHiShape<C, kMixed>;
  down_operand<C, kMixed><<<warp_grid(assignments, kDownWarps), 32 * kDownWarps, 0, stream>>>(
      routing, table, gate_result, up_result, unscale, limit);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  p.operand = reinterpret_cast<const __half*>(gate_result);
  p.out = down_result;
  p.out_projection = 0;
  launch_gemm_tiered<DNLo, DNHi>(p, max_tiles, assignments, local_experts, stream);
  const int64_t combine_blocks = (rows * (C::kHidden / 512) + kOperandWarps - 1) / kOperandWarps;
  TORCH_CHECK(combine_blocks <= std::numeric_limits<int>::max(), "EXL3 MoE prefill grid too large");
  combine<C, Out><<<static_cast<unsigned int>(combine_blocks), 32 * kOperandWarps, 0, stream>>>(
      down_result, weights, routing, table, assignments, rows, out);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <class C, typename Out, bool kMixed>
void run_call(const torch::Tensor& x, const torch::Tensor& topk_ids, const torch::Tensor& topk_weights,
              const torch::Tensor& packed_ptrs, const torch::Tensor& packed_meta,
              const torch::Tensor& expert_map, Out* out, float* workspace, float limit,
              cudaStream_t stream) {
  const int64_t rows = x.size(0);
  const int64_t topk = topk_ids.size(1);
  const bool ids64 = topk_ids.scalar_type() == at::kLong;
  const int64_t id_bytes = ids64 ? 8 : 4;
  const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  const auto* ids = static_cast<const unsigned char*>(topk_ids.data_ptr());
  const float* weights = topk_weights.data_ptr<float>();
  const int64_t chunks = (rows + kChunkRows - 1) / kChunkRows;
  const int64_t chunk_rows = (rows + chunks - 1) / chunks;
  for (int64_t start = 0; start < rows; start += chunk_rows) {
    const int64_t n = std::min<int64_t>(chunk_rows, rows - start);
    run_rows<C, Out, kMixed>(xb + start * C::kHidden, ids + start * topk * id_bytes, ids64,
                             weights + start * topk, expert_map.data_ptr(),
                             expert_map.scalar_type() == at::kLong, expert_map.numel(),
                             packed_ptrs.data_ptr<int64_t>(), packed_meta.data_ptr<int64_t>(),
                             packed_ptrs.size(0), n, topk, out + start * C::kHidden, workspace,
                             limit, stream);
  }
}

#define EXL3_MOE_PREFILL_CONFIGS(X)                                                            \
  X(5120, 2304, 6) X(5120, 2304, 4) X(5120, 640, 6) X(5120, 640, 4) X(5120, 512, 6)            \
      X(5120, 512, 4)
#define EXL3_MOE_PREFILL_MIXED_CONFIGS(X) X(5120, 640, 6) X(5120, 640, 4)

bool covered(int64_t hidden, int64_t intermediate, int64_t bits_x2, bool mixed) {
#define EXL3_COVERED(H, I, B) if (hidden == H && intermediate == I && bits_x2 == B) return true;
  if (mixed) {
    EXL3_MOE_PREFILL_MIXED_CONFIGS(EXL3_COVERED)
  } else {
    EXL3_MOE_PREFILL_CONFIGS(EXL3_COVERED)
  }
#undef EXL3_COVERED
  return false;
}

template <typename Out, bool kMixed>
void dispatch(int64_t hidden, int64_t intermediate, int64_t bits_x2, const torch::Tensor& x,
              const torch::Tensor& topk_ids, const torch::Tensor& topk_weights,
              const torch::Tensor& packed_ptrs, const torch::Tensor& packed_meta,
              const torch::Tensor& expert_map, Out* out, float* workspace, float limit,
              cudaStream_t stream) {
#define EXL3_DISPATCH(H, I, B)                                                                \
  if (hidden == H && intermediate == I && bits_x2 == B) {                                     \
    return run_call<Config<H, I, B>, Out, kMixed>(x, topk_ids, topk_weights, packed_ptrs,     \
                                                  packed_meta, expert_map, out, workspace,    \
                                                  limit, stream);                             \
  }
  if constexpr (kMixed) {
    EXL3_MOE_PREFILL_MIXED_CONFIGS(EXL3_DISPATCH)
  } else {
    EXL3_MOE_PREFILL_CONFIGS(EXL3_DISPATCH)
  }
#undef EXL3_DISPATCH
  TORCH_CHECK(false, "EXL3 MoE prefill: unsupported configuration");
}

}  // namespace

void moe(const torch::Tensor& x, const torch::Tensor& topk_ids, const torch::Tensor& topk_weights,
         const torch::Tensor& packed_ptrs, const torch::Tensor& packed_meta,
         const torch::Tensor& expert_map, int64_t intermediate_size, int64_t bits_x2,
         torch::Tensor& out, torch::Tensor& workspace, double swiglu_limit, bool fp32_out,
         bool mixed) {
  const float limit = checked_swiglu_limit(swiglu_limit);
  TORCH_CHECK(x.is_cuda(), "EXL3 x must be CUDA");
  check_tensor(x, x, at::kBFloat16, "x");
  check_integer(topk_ids, x, "topk_ids");
  check_integer(expert_map, x, "expert_map");
  check_tensor(topk_weights, x, at::kFloat, "topk_weights");
  check_tensor(packed_ptrs, x, at::kLong, "packed_ptrs");
  check_tensor(packed_meta, x, at::kLong, "packed_meta");
  check_tensor(out, x, fp32_out ? at::kFloat : at::kBFloat16, "out");
  check_tensor(workspace, x, at::kFloat, "workspace");
  TORCH_CHECK(x.dim() == 2 && out.dim() == 2 && topk_ids.dim() == 2 &&
                  topk_weights.dim() == 2 && expert_map.dim() == 1 &&
                  packed_ptrs.dim() == 3 && packed_meta.dim() == 3,
              "EXL3 MoE tensor ranks mismatch");
  const int64_t rows = x.size(0);
  const int64_t hidden = x.size(1);
  const int64_t topk = topk_ids.size(1);
  const int64_t experts = packed_ptrs.size(0);
  TORCH_CHECK(topk_ids.size(0) == rows && topk_weights.sizes() == topk_ids.sizes() &&
                  out.sizes() == x.sizes(), "EXL3 MoE row/topk/output geometry mismatch");
  TORCH_CHECK(packed_ptrs.size(1) == 3 && packed_ptrs.size(2) == 3 &&
                  packed_meta.size(0) == experts && packed_meta.size(1) == 3 &&
                  packed_meta.size(2) == 4, "EXL3 MoE pointer/metadata geometry mismatch");
  TORCH_CHECK(experts > 0 && experts <= kMaxExperts, "EXL3 MoE prefill needs 1..", kMaxExperts,
              " local experts");
  if (mixed) {
    TORCH_CHECK(covered(hidden, intermediate_size, bits_x2, true),
                "EXL3 MoE prefill mixed widths: supports (hidden, intermediate, bits_x2) = (5120, 640, "
                "6 or 4) only, got (", hidden, ", ", intermediate_size, ", ", bits_x2, ")");
  } else {
    TORCH_CHECK(covered(hidden, intermediate_size, bits_x2, false),
                "EXL3 MoE prefill: unsupported (hidden, intermediate, bits_x2) = (", hidden, ", ",
                intermediate_size, ", ", bits_x2, ")");
  }
  const int64_t required =
      moe_workspace_size_prefill_try(rows, hidden, intermediate_size, topk, experts);
  TORCH_CHECK(workspace.numel() >= required, "EXL3 MoE workspace is too small");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 16 == 0,
              "EXL3 MoE workspace must be 16-byte aligned");
  check_mutations(out, workspace,
                  {&x, &topk_ids, &topk_weights, &packed_ptrs, &packed_meta, &expert_map});
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(x.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
  if (mixed) {
    dispatch<__nv_bfloat16, true>(hidden, intermediate_size, bits_x2, x, topk_ids, topk_weights,
                                  packed_ptrs, packed_meta, expert_map,
                                  reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
                                  workspace.data_ptr<float>(), limit, stream);
  } else if (fp32_out) {
    dispatch<float, false>(hidden, intermediate_size, bits_x2, x, topk_ids, topk_weights,
                           packed_ptrs, packed_meta, expert_map, out.data_ptr<float>(),
                           workspace.data_ptr<float>(), limit, stream);
  } else {
    dispatch<__nv_bfloat16, false>(hidden, intermediate_size, bits_x2, x, topk_ids, topk_weights,
                                   packed_ptrs, packed_meta, expert_map,
                                   reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
                                   workspace.data_ptr<float>(), limit, stream);
  }
}

}  // namespace moe_prefill_try

int64_t moe_workspace_size_prefill_try(int64_t max_rows, int64_t hidden_size, int64_t intermediate_size,
                           int64_t topk, int64_t local_experts) {
  TORCH_CHECK(max_rows >= 0 && topk >= 0 && local_experts >= 0 && hidden_size > 0 &&
                  intermediate_size > 0,
              "EXL3 rows/topk/local_experts must be nonnegative and dimensions positive");
  if (local_experts == 0 || max_rows == 0) return 0;
  const int64_t rows = std::min<int64_t>(max_rows, moe_prefill_try::kChunkRows);
  TORCH_CHECK(checked_mul(rows, topk) <= std::numeric_limits<int>::max(),
              "EXL3 MoE has too many routed assignments");
  const int64_t joint_rows = std::min<int64_t>(rows, moe_prefill_try::kJointRows);
  return workspace_elements(std::max(
      moe_prefill_try::sequence_elements(hidden_size, intermediate_size, rows, topk, local_experts),
      moe_prefill_try::sequence_elements(hidden_size, intermediate_size, joint_rows, topk,
                                        local_experts)));
}

void moe_out_prefill_try(const torch::Tensor& x, const torch::Tensor& topk_ids,
                         const torch::Tensor& topk_weights, const torch::Tensor& packed_ptrs,
                         const torch::Tensor& packed_meta, const torch::Tensor& expert_map,
                         int64_t intermediate_size, int64_t bits_x2, torch::Tensor& out,
                         torch::Tensor& workspace, double swiglu_limit) {
  moe_prefill_try::moe(x, topk_ids, topk_weights, packed_ptrs, packed_meta, expert_map,
                       intermediate_size, bits_x2, out, workspace, swiglu_limit, false, false);
}

void moe_out_prefill_try_mixed(const torch::Tensor& x, const torch::Tensor& topk_ids,
                               const torch::Tensor& topk_weights, const torch::Tensor& packed_ptrs,
                               const torch::Tensor& packed_meta, const torch::Tensor& expert_map,
                               int64_t intermediate_size, int64_t bits_x2, torch::Tensor& out,
                               torch::Tensor& workspace, double swiglu_limit) {
  moe_prefill_try::moe(x, topk_ids, topk_weights, packed_ptrs, packed_meta, expert_map,
                       intermediate_size, bits_x2, out, workspace, swiglu_limit, false, true);
}

}  // namespace exl3

TORCH_LIBRARY_FRAGMENT(_exl3_C, m) {
  m.def("moe_out_prefill_try(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, int bits_x2, Tensor(a!) out, "
        "Tensor(b!) workspace, float swiglu_limit=0.0) -> ()");
  m.def("moe_out_prefill_try_mixed(Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor packed_ptrs, Tensor packed_meta, Tensor expert_map, "
        "int intermediate_size, int bits_x2, Tensor(a!) out, "
        "Tensor(b!) workspace, float swiglu_limit=0.0) -> ()");
  m.def("moe_workspace_size_prefill_try(int max_rows, int hidden_size, "
        "int intermediate_size, int topk, int local_experts) -> int",
        &exl3::moe_workspace_size_prefill_try);
}

TORCH_LIBRARY_IMPL(_exl3_C, CUDA, m) {
  m.impl("moe_out_prefill_try", &exl3::moe_out_prefill_try);
  m.impl("moe_out_prefill_try_mixed", &exl3::moe_out_prefill_try_mixed);
}
