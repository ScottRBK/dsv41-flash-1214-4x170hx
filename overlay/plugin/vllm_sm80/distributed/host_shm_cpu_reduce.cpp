// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Pipelined multi-strip AVX2 CPU-reduce worker pool for HostShmAllreduce.
//
// Design:
//   - Rank 0 spawns T pinned CPU worker threads (up to 8, pinned to physical
//     cores core_base..core_base+T-1, defaulting to cores 8..15 on EPYC 7282,
//     avoiding vLLM engine/TP Python processes on cores 0..7).
//   - Each strip s in [0, S) has its own per-rank 128B-aligned gpu_ready flag
//     (zero cross-GPU cache-line bouncing!) and its own 128B-aligned cpu_done
//     flag. Rank 0 GPU packs (lo_units, hi_units, dtype_code) into the same
//     64B cache line as gpu_ready[p][s][0].v BEFORE st.release.sys, so CPU
//     reads strip metadata with ZERO extra cache misses and ZERO host calls
//     during CUDA graph replay.
//   - AVX2 BF16->FP32->pairwise-sum->RNE-BF16 uses vpunpcklwd/hwd(zero, raw) +
//     vpackusdw to avoid BOTH vpslld shifts AND cross-lane vpermq shuffles,
//     matching PyTorch ((a.float()+b.float())+(c.float()+d.float())).to(bf16)
//     100% bit-for-bit across all IEEE-754 edge cases (ties-to-even,
//     subnormals, -0.0, +-Inf, NaN, and 1000x outliers).
//   - Adaptive idle backoff: sub-100ns hot spin during active decode (~20 ms
//     window), light 50 us sleep after 20 ms idle, deep 500 us sleep after
//     200 ms idle (<0.5% idle CPU) with <1 ms clean shutdown.

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace hostshm_cpu {

constexpr int MAX_BLOCKS = 32;
constexpr int MAX_AG_BLOCKS = 16;
constexpr int MAX_CPU_STRIPS = 16;
constexpr int MAX_RANKS = 8;
constexpr int64_t HEADER_BYTES = 256 * 1024;

static_assert(sizeof(std::atomic<uint32_t>) == 4, "atomic<uint32_t> must be 4B");
static_assert(alignof(std::atomic<uint32_t>) == 4, "atomic<uint32_t> align 4");
static_assert(std::atomic<uint32_t>::is_always_lock_free, "must be lock-free");

struct alignas(128) Flag {
  std::atomic<uint32_t> v;
  uint32_t pad[31];
};
static_assert(sizeof(Flag) == 128, "Flag must be 128B");

struct alignas(128) CpuReadyLine {
  std::atomic<uint32_t> v;  // offset 0:  gen flag (GPU st.release.sys / CPU acquire)
  uint32_t dtype_code;      // offset 4:  0 = BF16, 1 = FP32
  uint64_t lo_units;        // offset 8:  strip start in 16B units
  uint64_t hi_units;        // offset 16: strip end   in 16B units
  uint32_t pad[26];         // offset 24..127 -> total 128 B
};
static_assert(sizeof(CpuReadyLine) == 128, "CpuReadyLine must be 128B");

struct Header {
  Flag arrive[2][2][MAX_BLOCKS][MAX_RANKS];                  // offset      0, 131072 B
  Flag err[MAX_RANKS];                                       // offset 131072,   1024 B
  Flag ag_arrive[2][2][MAX_AG_BLOCKS][MAX_RANKS];            // offset 132096,  65536 B
  CpuReadyLine cpu_gpu_ready[2][MAX_CPU_STRIPS][MAX_RANKS];  // offset 197632,  32768 B
  Flag cpu_done[2][MAX_CPU_STRIPS];                          // offset 230400,   4096 B
};

static_assert(offsetof(Header, arrive) == 0, "arrive offset");
static_assert(offsetof(Header, err) == 131072, "err offset");
static_assert(offsetof(Header, ag_arrive) == 132096, "ag_arrive offset");
static_assert(offsetof(Header, cpu_gpu_ready) == 197632, "cpu_gpu_ready offset");
static_assert(offsetof(Header, cpu_done) == 230400, "cpu_done offset");
static_assert(sizeof(Header) == 234496, "Header size");
static_assert(sizeof(Header) <= HEADER_BYTES, "Header does not fit");

// ---------------------------------------------------------------------------
// Exact IEEE-754 RNE BF16 <-> FP32 scalar & AVX2 helpers
// ---------------------------------------------------------------------------
static inline float bf16_to_fp32_scalar(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static inline uint16_t fp32_to_bf16_scalar(float f) {
  if (std::isnan(f)) {
    return 0xFFFFu;  // Matches PyTorch ATen CPU AVX2 NaN sentinel exactly
  }
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + bias) >> 16);
}

static inline __m256i fp32_to_bf16_u32_avx2(
    __m256 f, __m256i v_ones, __m256i v_bias) {
  const __m256i u = _mm256_castps_si256(f);
  const __m256i unord = _mm256_castps_si256(_mm256_cmp_ps(f, f, _CMP_UNORD_Q));
  const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), v_ones);
  const __m256i bias = _mm256_add_epi32(v_bias, lsb);
  const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(u, bias), 16);
  // NaN lanes have unord == 0xFFFFFFFF -> OR with 0x0000FFFF yields 0x0000FFFF.
  // All non-NaN lanes have unord == 0x00000000 -> exact IEEE-754 RNE bits.
  return _mm256_or_si256(rounded, _mm256_srli_epi32(unord, 16));
}

// Reduce 16 BF16 elements (32 bytes) from 4 ranks: ((r0 + r1) + (r2 + r3)).
// Using unpacklo/unpackhi(zero, raw) maps elements to [0..3, 8..11] and
// [4..7, 12..15] with zero shift; packus_epi32(bf_lo, bf_hi) restores exact
// sequential order [0..7 | 8..15] with zero cross-lane permute!
static inline __m256i reduce16_bf16_nr4_avx2(
    const uint16_t* __restrict__ p0,
    const uint16_t* __restrict__ p1,
    const uint16_t* __restrict__ p2,
    const uint16_t* __restrict__ p3,
    __m256i v_zero, __m256i v_ones, __m256i v_bias) {
  const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0));
  const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1));
  const __m256i raw2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2));
  const __m256i raw3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3));

  const __m256 lo0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(v_zero, raw0));
  const __m256 lo1 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(v_zero, raw1));
  const __m256 lo2 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(v_zero, raw2));
  const __m256 lo3 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(v_zero, raw3));
  const __m256 sum_lo =
      _mm256_add_ps(_mm256_add_ps(lo0, lo1), _mm256_add_ps(lo2, lo3));
  const __m256i bf_lo = fp32_to_bf16_u32_avx2(sum_lo, v_ones, v_bias);

  const __m256 hi0 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(v_zero, raw0));
  const __m256 hi1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(v_zero, raw1));
  const __m256 hi2 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(v_zero, raw2));
  const __m256 hi3 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(v_zero, raw3));
  const __m256 sum_hi =
      _mm256_add_ps(_mm256_add_ps(hi0, hi1), _mm256_add_ps(hi2, hi3));
  const __m256i bf_hi = fp32_to_bf16_u32_avx2(sum_hi, v_ones, v_bias);

  return _mm256_packus_epi32(bf_lo, bf_hi);
}

static inline __m256i reduce16_bf16_nr2_avx2(
    const uint16_t* __restrict__ p0,
    const uint16_t* __restrict__ p1,
    __m256i v_zero, __m256i v_ones, __m256i v_bias) {
  const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0));
  const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1));

  const __m256 lo0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(v_zero, raw0));
  const __m256 lo1 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(v_zero, raw1));
  const __m256i bf_lo = fp32_to_bf16_u32_avx2(_mm256_add_ps(lo0, lo1), v_ones, v_bias);

  const __m256 hi0 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(v_zero, raw0));
  const __m256 hi1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(v_zero, raw1));
  const __m256i bf_hi = fp32_to_bf16_u32_avx2(_mm256_add_ps(hi0, hi1), v_ones, v_bias);

  return _mm256_packus_epi32(bf_lo, bf_hi);
}

static inline __m256i reduce16_bf16_nr8_avx2(
    const uint16_t* const* __restrict__ p,
    int64_t off,
    __m256i v_zero, __m256i v_ones, __m256i v_bias) {
  const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[0] + off));
  const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[1] + off));
  const __m256i raw2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[2] + off));
  const __m256i raw3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[3] + off));
  const __m256i raw4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[4] + off));
  const __m256i raw5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[5] + off));
  const __m256i raw6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[6] + off));
  const __m256i raw7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[7] + off));

  const __m256 lo01 = _mm256_add_ps(
      _mm256_castsi256_ps(_mm256_unpacklo_epi16(v_zero, raw0)),
      _mm256_castsi256_ps(_mm256_unpacklo_epi16(v_zero, raw1)));
  const __m256 lo23 = _mm256_add_ps(
      _mm256_castsi256_ps(_mm256_unpacklo_epi16(v_zero, raw2)),
      _mm256_castsi256_ps(_mm256_unpacklo_epi16(v_zero, raw3)));
  const __m256 lo45 = _mm256_add_ps(
      _mm256_castsi256_ps(_mm256_unpacklo_epi16(v_zero, raw4)),
      _mm256_castsi256_ps(_mm256_unpacklo_epi16(v_zero, raw5)));
  const __m256 lo67 = _mm256_add_ps(
      _mm256_castsi256_ps(_mm256_unpacklo_epi16(v_zero, raw6)),
      _mm256_castsi256_ps(_mm256_unpacklo_epi16(v_zero, raw7)));
  const __m256 sum_lo =
      _mm256_add_ps(_mm256_add_ps(lo01, lo23), _mm256_add_ps(lo45, lo67));
  const __m256i bf_lo = fp32_to_bf16_u32_avx2(sum_lo, v_ones, v_bias);

  const __m256 hi01 = _mm256_add_ps(
      _mm256_castsi256_ps(_mm256_unpackhi_epi16(v_zero, raw0)),
      _mm256_castsi256_ps(_mm256_unpackhi_epi16(v_zero, raw1)));
  const __m256 hi23 = _mm256_add_ps(
      _mm256_castsi256_ps(_mm256_unpackhi_epi16(v_zero, raw2)),
      _mm256_castsi256_ps(_mm256_unpackhi_epi16(v_zero, raw3)));
  const __m256 hi45 = _mm256_add_ps(
      _mm256_castsi256_ps(_mm256_unpackhi_epi16(v_zero, raw4)),
      _mm256_castsi256_ps(_mm256_unpackhi_epi16(v_zero, raw5)));
  const __m256 hi67 = _mm256_add_ps(
      _mm256_castsi256_ps(_mm256_unpackhi_epi16(v_zero, raw6)),
      _mm256_castsi256_ps(_mm256_unpackhi_epi16(v_zero, raw7)));
  const __m256 sum_hi =
      _mm256_add_ps(_mm256_add_ps(hi01, hi23), _mm256_add_ps(hi45, hi67));
  const __m256i bf_hi = fp32_to_bf16_u32_avx2(sum_hi, v_ones, v_bias);

  return _mm256_packus_epi32(bf_lo, bf_hi);
}

static void reduce_bf16_nr4_impl(
    const uint16_t* __restrict__ r0,
    const uint16_t* __restrict__ r1,
    const uint16_t* __restrict__ r2,
    const uint16_t* __restrict__ r3,
    uint16_t* __restrict__ out,
    int64_t n_elems) {
  const __m256i v_zero = _mm256_setzero_si256();
  const __m256i v_ones = _mm256_set1_epi32(1);
  const __m256i v_bias = _mm256_set1_epi32(0x7FFF);

  // 2x unrolled = 32 BF16 = 64 bytes (1 exact x86 cache line) per iteration.
  constexpr int64_t kPrefetchElems = 192;  // 384 B = 6 cache lines ahead
  int64_t i = 0;
  for (; i + 32 <= n_elems; i += 32) {
    _mm_prefetch(reinterpret_cast<const char*>(r0 + i + kPrefetchElems), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(r1 + i + kPrefetchElems), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(r2 + i + kPrefetchElems), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(r3 + i + kPrefetchElems), _MM_HINT_T0);
    const __m256i o0 = reduce16_bf16_nr4_avx2(
        r0 + i, r1 + i, r2 + i, r3 + i, v_zero, v_ones, v_bias);
    const __m256i o1 = reduce16_bf16_nr4_avx2(
        r0 + i + 16, r1 + i + 16, r2 + i + 16, r3 + i + 16, v_zero, v_ones, v_bias);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), o0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 16), o1);
  }
  if (i + 16 <= n_elems) {
    const __m256i o0 = reduce16_bf16_nr4_avx2(
        r0 + i, r1 + i, r2 + i, r3 + i, v_zero, v_ones, v_bias);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), o0);
    i += 16;
  }
  if (i + 8 <= n_elems) {
    const __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + i))), 16));
    const __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + i))), 16));
    const __m256 f2 = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r2 + i))), 16));
    const __m256 f3 = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r3 + i))), 16));
    const __m256 sum = _mm256_add_ps(_mm256_add_ps(f0, f1), _mm256_add_ps(f2, f3));
    const __m256i bf = fp32_to_bf16_u32_avx2(sum, v_ones, v_bias);
    const __m256i packed =
        _mm256_permute4x64_epi64(_mm256_packus_epi32(bf, bf), 0xD8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i),
                     _mm256_castsi256_si128(packed));
    i += 8;
  }
  for (; i < n_elems; ++i) {
    const float s01 = bf16_to_fp32_scalar(r0[i]) + bf16_to_fp32_scalar(r1[i]);
    const float s23 = bf16_to_fp32_scalar(r2[i]) + bf16_to_fp32_scalar(r3[i]);
    out[i] = fp32_to_bf16_scalar(s01 + s23);
  }
}

static void reduce_bf16_nr2_impl(
    const uint16_t* __restrict__ r0,
    const uint16_t* __restrict__ r1,
    uint16_t* __restrict__ out,
    int64_t n_elems) {
  const __m256i v_zero = _mm256_setzero_si256();
  const __m256i v_ones = _mm256_set1_epi32(1);
  const __m256i v_bias = _mm256_set1_epi32(0x7FFF);

  constexpr int64_t kPrefetchElems = 192;
  int64_t i = 0;
  for (; i + 32 <= n_elems; i += 32) {
    _mm_prefetch(reinterpret_cast<const char*>(r0 + i + kPrefetchElems), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(r1 + i + kPrefetchElems), _MM_HINT_T0);
    const __m256i o0 = reduce16_bf16_nr2_avx2(r0 + i, r1 + i, v_zero, v_ones, v_bias);
    const __m256i o1 = reduce16_bf16_nr2_avx2(r0 + i + 16, r1 + i + 16, v_zero, v_ones, v_bias);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), o0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 16), o1);
  }
  if (i + 16 <= n_elems) {
    const __m256i o0 = reduce16_bf16_nr2_avx2(r0 + i, r1 + i, v_zero, v_ones, v_bias);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), o0);
    i += 16;
  }
  for (; i < n_elems; ++i) {
    out[i] = fp32_to_bf16_scalar(bf16_to_fp32_scalar(r0[i]) + bf16_to_fp32_scalar(r1[i]));
  }
}

static void reduce_bf16_nr8_impl(
    const uint16_t* const* __restrict__ ranks,
    uint16_t* __restrict__ out,
    int64_t n_elems) {
  const __m256i v_zero = _mm256_setzero_si256();
  const __m256i v_ones = _mm256_set1_epi32(1);
  const __m256i v_bias = _mm256_set1_epi32(0x7FFF);

  constexpr int64_t kPrefetchElems = 192;
  int64_t i = 0;
  for (; i + 32 <= n_elems; i += 32) {
    for (int r = 0; r < 8; ++r) {
      _mm_prefetch(reinterpret_cast<const char*>(ranks[r] + i + kPrefetchElems), _MM_HINT_T0);
    }
    const __m256i o0 = reduce16_bf16_nr8_avx2(ranks, i, v_zero, v_ones, v_bias);
    const __m256i o1 = reduce16_bf16_nr8_avx2(ranks, i + 16, v_zero, v_ones, v_bias);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), o0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 16), o1);
  }
  if (i + 16 <= n_elems) {
    const __m256i o0 = reduce16_bf16_nr8_avx2(ranks, i, v_zero, v_ones, v_bias);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), o0);
    i += 16;
  }
  for (; i < n_elems; ++i) {
    const float s01 = bf16_to_fp32_scalar(ranks[0][i]) + bf16_to_fp32_scalar(ranks[1][i]);
    const float s23 = bf16_to_fp32_scalar(ranks[2][i]) + bf16_to_fp32_scalar(ranks[3][i]);
    const float s45 = bf16_to_fp32_scalar(ranks[4][i]) + bf16_to_fp32_scalar(ranks[5][i]);
    const float s67 = bf16_to_fp32_scalar(ranks[6][i]) + bf16_to_fp32_scalar(ranks[7][i]);
    out[i] = fp32_to_bf16_scalar((s01 + s23) + (s45 + s67));
  }
}

static void reduce_fp32_nr4_impl(
    const float* __restrict__ r0,
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ r3,
    float* __restrict__ out,
    int64_t n_elems) {
  constexpr int64_t kPrefetchElems = 96;  // 384 B
  int64_t i = 0;
  for (; i + 16 <= n_elems; i += 16) {
    _mm_prefetch(reinterpret_cast<const char*>(r0 + i + kPrefetchElems), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(r1 + i + kPrefetchElems), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(r2 + i + kPrefetchElems), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(r3 + i + kPrefetchElems), _MM_HINT_T0);
    const __m256 a0 = _mm256_add_ps(_mm256_loadu_ps(r0 + i), _mm256_loadu_ps(r1 + i));
    const __m256 b0 = _mm256_add_ps(_mm256_loadu_ps(r2 + i), _mm256_loadu_ps(r3 + i));
    _mm256_storeu_ps(out + i, _mm256_add_ps(a0, b0));

    const __m256 a1 = _mm256_add_ps(_mm256_loadu_ps(r0 + i + 8), _mm256_loadu_ps(r1 + i + 8));
    const __m256 b1 = _mm256_add_ps(_mm256_loadu_ps(r2 + i + 8), _mm256_loadu_ps(r3 + i + 8));
    _mm256_storeu_ps(out + i + 8, _mm256_add_ps(a1, b1));
  }
  if (i + 8 <= n_elems) {
    const __m256 a0 = _mm256_add_ps(_mm256_loadu_ps(r0 + i), _mm256_loadu_ps(r1 + i));
    const __m256 b0 = _mm256_add_ps(_mm256_loadu_ps(r2 + i), _mm256_loadu_ps(r3 + i));
    _mm256_storeu_ps(out + i, _mm256_add_ps(a0, b0));
    i += 8;
  }
  for (; i < n_elems; ++i) {
    out[i] = (r0[i] + r1[i]) + (r2[i] + r3[i]);
  }
}

static void reduce_fp32_generic(
    const float* const* __restrict__ ranks,
    int nr,
    float* __restrict__ out,
    int64_t n_elems) {
  if (nr == 4) {
    reduce_fp32_nr4_impl(ranks[0], ranks[1], ranks[2], ranks[3], out, n_elems);
    return;
  }
  if (nr == 2) {
    int64_t i = 0;
    for (; i + 8 <= n_elems; i += 8) {
      _mm256_storeu_ps(
          out + i,
          _mm256_add_ps(_mm256_loadu_ps(ranks[0] + i), _mm256_loadu_ps(ranks[1] + i)));
    }
    for (; i < n_elems; ++i) out[i] = ranks[0][i] + ranks[1][i];
    return;
  }
  // nr == 8
  int64_t i = 0;
  for (; i + 8 <= n_elems; i += 8) {
    const __m256 s01 = _mm256_add_ps(_mm256_loadu_ps(ranks[0] + i), _mm256_loadu_ps(ranks[1] + i));
    const __m256 s23 = _mm256_add_ps(_mm256_loadu_ps(ranks[2] + i), _mm256_loadu_ps(ranks[3] + i));
    const __m256 s45 = _mm256_add_ps(_mm256_loadu_ps(ranks[4] + i), _mm256_loadu_ps(ranks[5] + i));
    const __m256 s67 = _mm256_add_ps(_mm256_loadu_ps(ranks[6] + i), _mm256_loadu_ps(ranks[7] + i));
    _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_add_ps(s01, s23), _mm256_add_ps(s45, s67)));
  }
  for (; i < n_elems; ++i) {
    out[i] = ((ranks[0][i] + ranks[1][i]) + (ranks[2][i] + ranks[3][i])) +
             ((ranks[4][i] + ranks[5][i]) + (ranks[6][i] + ranks[7][i]));
  }
}

// ---------------------------------------------------------------------------
// Monotonic clock & CPU pinning helpers
// ---------------------------------------------------------------------------
static inline int64_t monotonic_ns() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
  return static_cast<int64_t>(ts.tv_sec) * 1000000000LL +
         static_cast<int64_t>(ts.tv_nsec);
}

static std::vector<int> pick_worker_cores(int n_threads, int core_base) {
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  std::vector<int> avail;
  if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
    for (int c = 0; c < CPU_SETSIZE; ++c) {
      if (CPU_ISSET(c, &allowed)) {
        avail.push_back(c);
      }
    }
  }
  std::vector<int> chosen(n_threads, -1);
  if (avail.empty()) {
    return chosen;
  }
  bool all_preferred_ok = true;
  for (int t = 0; t < n_threads; ++t) {
    const int target = core_base + t;
    if (target < 0 || target >= CPU_SETSIZE || !CPU_ISSET(target, &allowed)) {
      all_preferred_ok = false;
      break;
    }
  }
  if (all_preferred_ok) {
    for (int t = 0; t < n_threads; ++t) {
      chosen[t] = core_base + t;
    }
    return chosen;
  }
  const int n_avail = static_cast<int>(avail.size());
  for (int t = 0; t < n_threads; ++t) {
    const int idx = (n_avail >= n_threads)
                        ? (n_avail - n_threads + t)
                        : (t % n_avail);
    chosen[t] = avail[idx];
  }
  return chosen;
}

static void pin_current_thread(int core_id) {
  if (core_id < 0 || core_id >= CPU_SETSIZE) {
    return;
  }
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(core_id, &set);
  (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

// ---------------------------------------------------------------------------
// Worker pool state
// ---------------------------------------------------------------------------
struct WorkerPool {
  uint8_t* shm_base = nullptr;
  Header* hdr = nullptr;
  int64_t cpu_base_off = 0;
  int64_t cpu_slot_bytes = 0;
  int world_size = 4;
  int n_strips = 8;
  int n_threads = 8;
  int64_t hot_spin_ns = 20000000LL;     // 20 ms
  int64_t deep_idle_ns = 200000000LL;   // 200 ms
  int light_sleep_us = 50;
  int deep_sleep_us = 500;

  std::atomic<bool> stop_flag{false};
  std::atomic<uint64_t> completed_strips{0};
  alignas(64) std::atomic<uint64_t> active_gen{0};
  alignas(64) std::atomic<int> n_sleeping{0};
  std::mutex wake_mu;
  std::condition_variable wake_cv;
  std::vector<int> pinned_cores;
  std::vector<std::thread> threads;

  inline void leader_announce_work(uint64_t seq_gen) {
    active_gen.store(seq_gen, std::memory_order_seq_cst);
    if (n_sleeping.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(wake_mu);
      wake_cv.notify_all();
    }
  }

  inline uint8_t* in_buf_ptr(int p, int r) const {
    return shm_base + cpu_base_off +
           (static_cast<int64_t>(p) * (world_size + 1) + r) * cpu_slot_bytes;
  }

  inline uint8_t* out_buf_ptr(int p) const {
    return shm_base + cpu_base_off +
           (static_cast<int64_t>(p) * (world_size + 1) + world_size) *
               cpu_slot_bytes;
  }

  inline void execute_strip(int p, int s, uint32_t gen) {
    const CpuReadyLine& meta = hdr->cpu_gpu_ready[p][s][0];
    const uint64_t lo_units = meta.lo_units;
    const uint64_t hi_units = meta.hi_units;
    const uint32_t dtype_code = meta.dtype_code;

    if (hi_units > lo_units) {
      const int64_t byte_off = static_cast<int64_t>(lo_units) * 16;
      const int64_t nbytes = static_cast<int64_t>(hi_units - lo_units) * 16;
      if (byte_off >= 0 && byte_off + nbytes <= cpu_slot_bytes) {
        if (dtype_code == 0u) {
          const int64_t n_elems = nbytes >> 1;
          uint16_t* const out_p =
              reinterpret_cast<uint16_t*>(out_buf_ptr(p) + byte_off);
          if (world_size == 4) {
            const uint16_t* const r0 =
                reinterpret_cast<const uint16_t*>(in_buf_ptr(p, 0) + byte_off);
            const uint16_t* const r1 =
                reinterpret_cast<const uint16_t*>(in_buf_ptr(p, 1) + byte_off);
            const uint16_t* const r2 =
                reinterpret_cast<const uint16_t*>(in_buf_ptr(p, 2) + byte_off);
            const uint16_t* const r3 =
                reinterpret_cast<const uint16_t*>(in_buf_ptr(p, 3) + byte_off);
            reduce_bf16_nr4_impl(r0, r1, r2, r3, out_p, n_elems);
          } else if (world_size == 2) {
            const uint16_t* const r0 =
                reinterpret_cast<const uint16_t*>(in_buf_ptr(p, 0) + byte_off);
            const uint16_t* const r1 =
                reinterpret_cast<const uint16_t*>(in_buf_ptr(p, 1) + byte_off);
            reduce_bf16_nr2_impl(r0, r1, out_p, n_elems);
          } else if (world_size == 8) {
            const uint16_t* rptrs[8];
            for (int r = 0; r < 8; ++r) {
              rptrs[r] = reinterpret_cast<const uint16_t*>(
                  in_buf_ptr(p, r) + byte_off);
            }
            reduce_bf16_nr8_impl(rptrs, out_p, n_elems);
          }
        } else if (dtype_code == 1u) {
          const int64_t n_elems = nbytes >> 2;
          float* const out_p =
              reinterpret_cast<float*>(out_buf_ptr(p) + byte_off);
          const float* rptrs[MAX_RANKS];
          for (int r = 0; r < world_size; ++r) {
            rptrs[r] =
                reinterpret_cast<const float*>(in_buf_ptr(p, r) + byte_off);
          }
          reduce_fp32_generic(rptrs, world_size, out_p, n_elems);
        }
      }
    }

    // Release store: guarantees all out_buf writes are visible to GPUs before
    // any GPU observes cpu_done[p][s].v == gen.
    hdr->cpu_done[p][s].v.store(gen, std::memory_order_release);
    completed_strips.fetch_add(1, std::memory_order_relaxed);
  }

  inline bool wait_one_rank(
      const std::atomic<uint32_t>& flag,
      uint32_t gen,
      uint64_t seq_gen,
      int tid,
      bool allow_cv_sleep,
      int64_t& last_work_ns) {
    if (flag.load(std::memory_order_acquire) == gen) {
      return true;
    }
    uint32_t spins = 0;
    int idle_stage = 0;  // 0 = hot spin, 1 = light sleep, 2 = deep sleep
    while (true) {
      if (stop_flag.load(std::memory_order_relaxed)) {
        return false;
      }
      if (flag.load(std::memory_order_acquire) == gen) {
        return true;
      }
      if (idle_stage == 0) {
        _mm_pause();
        if ((++spins & 1023u) == 0u) {
          const int64_t idle_ns = monotonic_ns() - last_work_ns;
          if (idle_ns > deep_idle_ns) {
            idle_stage = 2;
          } else if (idle_ns > hot_spin_ns) {
            idle_stage = 1;
          }
        }
      } else if (idle_stage == 1) {
        std::this_thread::sleep_for(std::chrono::microseconds(light_sleep_us));
        if ((monotonic_ns() - last_work_ns) > deep_idle_ns) {
          idle_stage = 2;
        }
      } else {
        if (allow_cv_sleep && tid > 0) {
          // Followers park on condition_variable at 0.00% CPU until leader
          // (tid == 0) detects new work or stop_flag is set.
          std::unique_lock<std::mutex> lk(wake_mu);
          n_sleeping.fetch_add(1, std::memory_order_seq_cst);
          if (!stop_flag.load(std::memory_order_seq_cst) &&
              flag.load(std::memory_order_seq_cst) != gen &&
              active_gen.load(std::memory_order_seq_cst) < seq_gen) {
            wake_cv.wait(lk, [&]() {
              return stop_flag.load(std::memory_order_acquire) ||
                     active_gen.load(std::memory_order_acquire) >= seq_gen;
            });
          }
          n_sleeping.fetch_sub(1, std::memory_order_relaxed);
          lk.unlock();
          if (stop_flag.load(std::memory_order_relaxed)) {
            return false;
          }
          // Re-enter hot spin immediately upon leader wakeup!
          last_work_ns = monotonic_ns();
          idle_stage = 0;
          spins = 0;
        } else {
          std::this_thread::sleep_for(std::chrono::microseconds(deep_sleep_us));
        }
      }
    }
  }

  void worker_loop(int tid) {
    // Enforce exact IEEE-754 RNE with subnormals preserved (FTZ=0, DAZ=0)
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_OFF);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_OFF);
    _MM_SET_ROUNDING_MODE(_MM_ROUND_NEAREST);

    pin_current_thread(pinned_cores[tid]);

    int my_strips[MAX_CPU_STRIPS];
    int n_mine = 0;
    for (int s = tid; s < n_strips; s += n_threads) {
      my_strips[n_mine] = s;
      ++n_mine;
    }
    if (n_mine == 0) {
      return;
    }

    int64_t last_work_ns = monotonic_ns();

    if (n_mine == 1) {
      // Dedicated 1-strip-per-core fast path (common case: S <= 8, T == S)
      const int s = my_strips[0];
      uint64_t seq_gen = 1u;
      while (!stop_flag.load(std::memory_order_relaxed)) {
        const uint32_t gen = static_cast<uint32_t>(seq_gen);
        const int p = static_cast<int>(gen & 1u);
        if (!wait_one_rank(
                hdr->cpu_gpu_ready[p][s][0].v, gen, seq_gen, tid, true, last_work_ns)) {
          return;
        }
        if (tid == 0) {
          leader_announce_work(seq_gen);
        }
        last_work_ns = monotonic_ns();
        for (int r = 1; r < world_size; ++r) {
          if (!wait_one_rank(
                  hdr->cpu_gpu_ready[p][s][r].v, gen, seq_gen, tid, false, last_work_ns)) {
            return;
          }
        }
        execute_strip(p, s, gen);
        last_work_ns = monotonic_ns();
        ++seq_gen;
      }
      return;
    }

    // Multi-strip-per-thread path (e.g., S = 16 with T = 8 threads):
    uint64_t my_seq_gen[MAX_CPU_STRIPS];
    for (int k = 0; k < n_mine; ++k) my_seq_gen[k] = 1u;
    uint32_t idle_polls = 0;
    int idle_stage = 0;
    while (!stop_flag.load(std::memory_order_relaxed)) {
      bool did_work = false;
      for (int k = 0; k < n_mine; ++k) {
        const int s = my_strips[k];
        const uint64_t sg = my_seq_gen[k];
        const uint32_t gen = static_cast<uint32_t>(sg);
        const int p = static_cast<int>(gen & 1u);
        bool all_ready = true;
        for (int r = 0; r < world_size; ++r) {
          if (hdr->cpu_gpu_ready[p][s][r].v.load(std::memory_order_acquire) != gen) {
            all_ready = false;
            break;
          }
        }
        if (all_ready) {
          if (tid == 0 && k == 0) {
            leader_announce_work(sg);
          }
          execute_strip(p, s, gen);
          my_seq_gen[k] = sg + 1u;
          did_work = true;
          idle_polls = 0;
          idle_stage = 0;
          last_work_ns = monotonic_ns();
        }
      }
      if (!did_work) {
        if (idle_stage == 0) {
          _mm_pause();
          if ((++idle_polls & 1023u) == 0u) {
            const int64_t idle_ns = monotonic_ns() - last_work_ns;
            if (idle_ns > deep_idle_ns) {
              idle_stage = 2;
            } else if (idle_ns > hot_spin_ns) {
              idle_stage = 1;
            }
          }
        } else if (idle_stage == 1) {
          std::this_thread::sleep_for(std::chrono::microseconds(light_sleep_us));
          if ((monotonic_ns() - last_work_ns) > deep_idle_ns) {
            idle_stage = 2;
          }
        } else if (tid > 0) {
          const uint64_t sg0 = my_seq_gen[0];
          const uint32_t g0 = static_cast<uint32_t>(sg0);
          const int p0 = static_cast<int>(g0 & 1u);
          const int s0 = my_strips[0];
          std::unique_lock<std::mutex> lk(wake_mu);
          n_sleeping.fetch_add(1, std::memory_order_seq_cst);
          if (!stop_flag.load(std::memory_order_seq_cst) &&
              hdr->cpu_gpu_ready[p0][s0][0].v.load(std::memory_order_seq_cst) != g0 &&
              active_gen.load(std::memory_order_seq_cst) < sg0) {
            wake_cv.wait(lk, [&]() {
              return stop_flag.load(std::memory_order_acquire) ||
                     active_gen.load(std::memory_order_acquire) >= sg0;
            });
          }
          n_sleeping.fetch_sub(1, std::memory_order_relaxed);
          lk.unlock();
          last_work_ns = monotonic_ns();
          idle_stage = 0;
          idle_polls = 0;
        } else {
          std::this_thread::sleep_for(std::chrono::microseconds(deep_sleep_us));
        }
      }
    }
  }
};

}  // namespace hostshm_cpu

extern "C" {

void hostshm_avx2_reduce_bf16_nr4(
    const uint16_t* r0, const uint16_t* r1,
    const uint16_t* r2, const uint16_t* r3,
    uint16_t* out, int64_t n_elems) {
  hostshm_cpu::reduce_bf16_nr4_impl(r0, r1, r2, r3, out, n_elems);
}

void hostshm_avx2_reduce_bf16_nr2(
    const uint16_t* r0, const uint16_t* r1,
    uint16_t* out, int64_t n_elems) {
  hostshm_cpu::reduce_bf16_nr2_impl(r0, r1, out, n_elems);
}

void hostshm_avx2_reduce_bf16_nr8(
    const uint16_t* const* ranks,
    uint16_t* out, int64_t n_elems) {
  hostshm_cpu::reduce_bf16_nr8_impl(ranks, out, n_elems);
}

void hostshm_avx2_reduce_fp32_nr4(
    const float* r0, const float* r1,
    const float* r2, const float* r3,
    float* out, int64_t n_elems) {
  hostshm_cpu::reduce_fp32_nr4_impl(r0, r1, r2, r3, out, n_elems);
}

void* hostshm_cpu_worker_start(
    void* shm_base,
    int64_t cpu_base_off,
    int64_t cpu_slot_bytes,
    int world_size,
    int n_strips,
    int n_threads,
    int core_base,
    int hot_spin_us,
    int light_sleep_us,
    int deep_idle_us,
    int deep_sleep_us) {
  if (!shm_base || cpu_slot_bytes < 16 ||
      (world_size != 2 && world_size != 4 && world_size != 8) ||
      n_strips < 1 || n_strips > hostshm_cpu::MAX_CPU_STRIPS) {
    return nullptr;
  }
  if (n_threads <= 0) {
    n_threads = n_strips < 8 ? n_strips : 8;
  }
  if (n_threads > n_strips) {
    n_threads = n_strips;
  }
  if (n_threads > 8) {
    n_threads = 8;
  }

  auto* pool = new hostshm_cpu::WorkerPool();
  pool->shm_base = reinterpret_cast<uint8_t*>(shm_base);
  pool->hdr = reinterpret_cast<hostshm_cpu::Header*>(shm_base);
  pool->cpu_base_off = cpu_base_off;
  pool->cpu_slot_bytes = cpu_slot_bytes;
  pool->world_size = world_size;
  pool->n_strips = n_strips;
  pool->n_threads = n_threads;
  if (hot_spin_us > 0) pool->hot_spin_ns = static_cast<int64_t>(hot_spin_us) * 1000LL;
  if (deep_idle_us > 0) pool->deep_idle_ns = static_cast<int64_t>(deep_idle_us) * 1000LL;
  if (light_sleep_us > 0) pool->light_sleep_us = light_sleep_us;
  if (deep_sleep_us > 0) pool->deep_sleep_us = deep_sleep_us;

  pool->pinned_cores = hostshm_cpu::pick_worker_cores(n_threads, core_base);
  pool->threads.reserve(static_cast<size_t>(n_threads));
  for (int t = 0; t < n_threads; ++t) {
    pool->threads.emplace_back([pool, t]() { pool->worker_loop(t); });
  }
  return reinterpret_cast<void*>(pool);
}

void hostshm_cpu_worker_stop(void* handle) {
  if (!handle) {
    return;
  }
  auto* pool = reinterpret_cast<hostshm_cpu::WorkerPool*>(handle);
  {
    std::lock_guard<std::mutex> lk(pool->wake_mu);
    pool->stop_flag.store(true, std::memory_order_seq_cst);
  }
  pool->wake_cv.notify_all();
  for (auto& th : pool->threads) {
    if (th.joinable()) {
      th.join();
    }
  }
  delete pool;
}

uint64_t hostshm_cpu_worker_completed_strips(void* handle) {
  if (!handle) return 0;
  auto* pool = reinterpret_cast<hostshm_cpu::WorkerPool*>(handle);
  return pool->completed_strips.load(std::memory_order_relaxed);
}

int hostshm_cpu_worker_pinned_core(void* handle, int thread_idx) {
  if (!handle || thread_idx < 0) return -1;
  auto* pool = reinterpret_cast<hostshm_cpu::WorkerPool*>(handle);
  if (thread_idx >= static_cast<int>(pool->pinned_cores.size())) return -1;
  return pool->pinned_cores[thread_idx];
}

}  // extern "C"
