// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
/*
 * Skinny-M (M <= 24) MXFP8 (E4M3 weights + UE8M0 block-32 scales) W8A16
 * weight-streaming GEMM for NVIDIA Ampere (sm_80, CMP 170HX, 74 SMs).
 *
 * Reads vLLM Marlin-repacked MXFP8 weights and scales directly (ZERO extra VRAM):
 *   - b_q_weight: [padded_k / 16, padded_n * 4] int32 (uint32_t)
 *   - b_scales:   [padded_k / 32, padded_n] float8_e8m0fnu (uint8_t)
 *   - b_bias:     optional [padded_n] bfloat16 (marlin_permute_bias, period 32)
 *
 * Architecture:
 *   - Direct register streaming via ld.global.cs.v4.u32 (ZERO weight SMEM!).
 *   - 2x k16 group prefetch for MT=1 (M <= 8: 64B/lane = 2 KB/warp in flight ->
 *     up to 1,405 GB/s HBM2e saturation on CMP 170HX while staying <= 64 regs!).
 *   - Fused 1-HFMA2 (2^120 * E8M0) fast path for e <= 127 with exact 2-HFMA2
 *     fallback for e >= 128 (bit-exact match to Marlin across all E8M0 0..254).
 *   - Single-barrier 8-row bank-conflict-free SMEM epilogue (KW in {4, 6, 8, 16}).
 *   - Zero-atomic Direct (split_k=1) for high-N shapes; lock-free, spinlock-free,
 *     self-resetting deterministic single-launch Split-K (st.global.cg +
 *     atom.acq_rel.gpu + last-block ld.global.cg) for low-N / very-deep-K shapes.
 *   - 0 register spills across every compiled kernel; 100% CUDA Graph safe.
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <utility>

namespace mxfp8_thin {
namespace {

constexpr int kRedStride = 68;  // 64 cols + 4 float pad => 0 SMEM bank conflicts

// ---------------------------------------------------------------------------
// Low-level sm_80 PTX primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ __nv_bfloat162 as_bf2(uint32_t v) {
  return *reinterpret_cast<const __nv_bfloat162*>(&v);
}

__device__ __forceinline__ uint32_t as_u32(__nv_bfloat162 v) {
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
#else
  return *ptr;
#endif
}

__device__ __forceinline__ void st_global_cg_f32(float* addr, float val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(addr), "f"(val) : "memory");
#else
  *addr = val;
#endif
}

__device__ __forceinline__ float ld_global_cg_f32(const float* addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  float val;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(val) : "l"(addr) : "memory");
  return val;
#else
  return *addr;
#endif
}

__device__ __forceinline__ void st_global_cg_s32(int* addr, int val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("st.global.cg.s32 [%0], %1;\n" :: "l"(addr), "r"(val) : "memory");
#else
  *addr = val;
#endif
}

__device__ __forceinline__ int atomic_add_acq_rel_gpu(int* addr, int val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n"
               : "=r"(old) : "l"(addr), "r"(val) : "memory");
  return old;
#else
  return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
#endif
}

__device__ __forceinline__ void cp_async_cg_16(
    void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
#endif
}

__device__ __forceinline__ void cp_async_ca_8(
    void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 8;\n"
      :: "r"(smem_addr), "l"(gmem_ptr));
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
#endif
}

// Exact match to marlin::dequant_fp8_scales<nv_bfloat162, kFE8M0fnu>
__device__ __forceinline__ void dequant_e8m0_pair(
    uint32_t s_word, __nv_bfloat162& s0, __nv_bfloat162& s1) {
  uint32_t out1 = (s_word & 0xFF00FF00u) >> 1;
  uint32_t out0 = (s_word << 7) & 0x7F807F80u;
  s0 = as_bf2(out0);
  s1 = as_bf2(out1);
}

// Fast 1-HFMA2 dequant (valid for all e <= 127 after fusing 2^120 into scale)
__device__ __forceinline__ void dequant_e4m3_fused(
    uint32_t q, __nv_bfloat162 s_fused, uint32_t& frag_lo, uint32_t& frag_hi) {
  uint32_t out1 = (q & 0x80008000u) | ((q & 0x7F007F00u) >> 4);
  uint32_t q_sh = q << 8;
  uint32_t out0 = (q_sh & 0x80008000u) | ((q_sh & 0x7F007F00u) >> 4);
  frag_lo = as_u32(__hmul2(as_bf2(out0), s_fused));
  frag_hi = as_u32(__hmul2(as_bf2(out1), s_fused));
}

// Exact 2-HFMA2 dequant for general scales including e >= 128 (up to 254)
__device__ __forceinline__ void dequant_e4m3_general(
    uint32_t q, __nv_bfloat162 s_col, uint32_t& frag_lo, uint32_t& frag_hi) {
  constexpr uint32_t kBf16Bias = 0x7B807B80u;
  const __nv_bfloat162 bias2 = as_bf2(kBf16Bias);
  uint32_t out1 = (q & 0x80008000u) | ((q & 0x7F007F00u) >> 4);
  uint32_t q_sh = q << 8;
  uint32_t out0 = (q_sh & 0x80008000u) | ((q_sh & 0x7F007F00u) >> 4);
  frag_lo = as_u32(__hmul2(__hmul2(as_bf2(out0), bias2), s_col));
  frag_hi = as_u32(__hmul2(__hmul2(as_bf2(out1), bias2), s_col));
}

// Inverse of marlin_permute_bias (period 32)
__device__ __forceinline__ int marlin_bias_idx(int col) {
  return (col & ~31) | (((col >> 1) & 3) << 3) | (((col >> 3) & 3) << 1) |
         (col & 1);
}

// ---------------------------------------------------------------------------
// Direct / Deterministic Split-K Weight-Streaming Kernel
// ---------------------------------------------------------------------------

template <int KW, int MT, bool SPLIT_K>
__global__ void __launch_bounds__(
    KW * 32,
    (KW == 16 ? 2
              : (KW == 6 ? (MT == 1 ? 5 : 4)
                         : (MT == 1 ? (KW == 4 ? 8 : 4)
                                    : (MT == 2 ? (KW == 4 ? 6 : 3)
                                               : (KW == 4 ? 4 : 2))))))
    mxfp8_thin_kernel(
        const uint32_t* __restrict__ A_u32,         // [M, size_k/2]
        const uint4* __restrict__ B_u4,             // [padded_k/16, padded_n]
        const uint2* __restrict__ S_u2,             // [padded_k/32, padded_n/8]
        const __nv_bfloat16* __restrict__ bias_ptr, // [padded_n] or nullptr
        __nv_bfloat16* __restrict__ Y,              // [M, size_n]
        float* __restrict__ partials,               // [split_k, M, size_n] or nullptr
        int* __restrict__ counters,                 // [padded_n/64] or nullptr
        int M, int size_n, int size_k, int padded_n, int split_k) {
  static_assert(KW == 4 || KW == 6 || KW == 8 || KW == 16);
  static_assert(MT >= 1 && MT <= 3);

  __shared__ float smem_red[KW * 8 * kRedStride];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int g = lane >> 2;  // 0..7
  const int c = lane & 3;   // 0..3

  const int n_tile = blockIdx.x;
  const int k_split = SPLIT_K ? blockIdx.y : 0;
  const int k_groups = size_k >> 5;
  const int a_stride_u32 = size_k >> 1;
  const int s_stride_u2 = padded_n >> 3;

  const int cta_g0 = SPLIT_K ? ((k_groups * k_split) / split_k) : 0;
  const int cta_g1 = SPLIT_K ? ((k_groups * (k_split + 1)) / split_k) : k_groups;

  float acc[MT][4][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) acc[mt][j][v] = 0.0f;

  constexpr uint32_t kBf16Bias = 0x7B807B80u;
  const __nv_bfloat162 bias2 = as_bf2(kBf16Bias);

  const int g_start = cta_g0 + warp_id;
  const uint4* b_ptr = B_u4 + (int64_t)(g_start * 2) * padded_n + n_tile * 64 + 2 * lane;
  const uint2* s_ptr = S_u2 + (int64_t)g_start * s_stride_u2 + n_tile * 8 + g;
  const uint32_t* a_ptr = A_u32 + (int64_t)g * a_stride_u32 + g_start * 16 + c;
  const int64_t b_step = (int64_t)(2 * KW) * padded_n;
  const int64_t s_step = (int64_t)KW * s_stride_u2;
  const int64_t a_step = 16 * KW;

  for (int gk = g_start; gk < cta_g1; gk += KW) {
    if constexpr (MT == 1) {
      // Issue ALL HBM loads (weights + scales + activations) back-to-back BEFORE
      // consuming s_u2 or voting, so 64B/lane weights & 8B/lane scales overlap 100%!
      const uint4 w0_lo = ld_global_cs_u4(b_ptr);
      const uint4 w0_hi = ld_global_cs_u4(b_ptr + 1);
      const uint4 w1_lo = ld_global_cs_u4(b_ptr + padded_n);
      const uint4 w1_hi = ld_global_cs_u4(b_ptr + padded_n + 1);
      const uint2 s_u2 = __ldg(s_ptr);
      s_ptr += s_step;

      uint32_t x0a = 0u, x0b = 0u, x1a = 0u, x1b = 0u;
      if (g < M) {
        x0a = __ldg(a_ptr);
        x0b = __ldg(a_ptr + 4);
        x1a = __ldg(a_ptr + 8);
        x1b = __ldg(a_ptr + 12);
      }

      __nv_bfloat162 s_pair[4];
      dequant_e8m0_pair(s_u2.x, s_pair[0], s_pair[1]);
      dequant_e8m0_pair(s_u2.y, s_pair[2], s_pair[3]);

      const bool fast_sc =
          __all_sync(0xffffffffu, (((s_u2.x | s_u2.y) & 0x80808080u) == 0u));
      if (fast_sc) {
#pragma unroll
        for (int j = 0; j < 4; ++j) s_pair[j] = __hmul2(s_pair[j], bias2);
      }

      auto run_k16 = [&](const uint4& wlo, const uint4& whi,
                         uint32_t xa, uint32_t xb) {
        const uint32_t wq[8] = {wlo.x, wlo.y, wlo.z, wlo.w,
                                whi.x, whi.y, whi.z, whi.w};
        if (fast_sc) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            uint32_t a0, a1, a2, a3;
            dequant_e4m3_fused(wq[2 * j + 0], __low2bfloat162(s_pair[j]), a0, a2);
            dequant_e4m3_fused(wq[2 * j + 1], __high2bfloat162(s_pair[j]), a1, a3);
            mma_m16n8k16_bf16(acc[0][j], a0, a1, a2, a3, xa, xb);
          }
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            uint32_t a0, a1, a2, a3;
            dequant_e4m3_general(wq[2 * j + 0], __low2bfloat162(s_pair[j]), a0, a2);
            dequant_e4m3_general(wq[2 * j + 1], __high2bfloat162(s_pair[j]), a1, a3);
            mma_m16n8k16_bf16(acc[0][j], a0, a1, a2, a3, xa, xb);
          }
        }
      };
      run_k16(w0_lo, w0_hi, x0a, x0b);
      run_k16(w1_lo, w1_hi, x1a, x1b);
    } else {
      // Issue k_sub=0 weights + scales together before touching s_u2!
      const uint4 w0_lo = ld_global_cs_u4(b_ptr);
      const uint4 w0_hi = ld_global_cs_u4(b_ptr + 1);
      const uint2 s_u2 = __ldg(s_ptr);
      s_ptr += s_step;

      uint32_t xa0[MT], xb0[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        if (mt * 8 + g < M) {
          const uint32_t* ap = a_ptr + (int64_t)(mt * 8) * a_stride_u32;
          xa0[mt] = __ldg(ap);
          xb0[mt] = __ldg(ap + 4);
        } else {
          xa0[mt] = 0u;
          xb0[mt] = 0u;
        }
      }

      __nv_bfloat162 s_pair[4];
      dequant_e8m0_pair(s_u2.x, s_pair[0], s_pair[1]);
      dequant_e8m0_pair(s_u2.y, s_pair[2], s_pair[3]);

      const bool fast_sc =
          __all_sync(0xffffffffu, (((s_u2.x | s_u2.y) & 0x80808080u) == 0u));
      if (fast_sc) {
#pragma unroll
        for (int j = 0; j < 4; ++j) s_pair[j] = __hmul2(s_pair[j], bias2);
      }

      uint4 w1_lo, w1_hi;
      if constexpr (KW < 16) {
        // Issue k_sub=1 weights BEFORE k_sub=0 MMAs (0 spills for KW<=8; KW=16 stays <=64 regs!)
        w1_lo = ld_global_cs_u4(b_ptr + padded_n);
        w1_hi = ld_global_cs_u4(b_ptr + padded_n + 1);
      }

      auto run_k16_mt = [&](const uint4& wlo, const uint4& whi,
                            const uint32_t xa[MT], const uint32_t xb[MT]) {
        const uint32_t wq[8] = {wlo.x, wlo.y, wlo.z, wlo.w,
                                whi.x, whi.y, whi.z, whi.w};
        if (fast_sc) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            uint32_t a0, a1, a2, a3;
            dequant_e4m3_fused(wq[2 * j + 0], __low2bfloat162(s_pair[j]), a0, a2);
            dequant_e4m3_fused(wq[2 * j + 1], __high2bfloat162(s_pair[j]), a1, a3);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              mma_m16n8k16_bf16(acc[mt][j], a0, a1, a2, a3, xa[mt], xb[mt]);
            }
          }
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            uint32_t a0, a1, a2, a3;
            dequant_e4m3_general(wq[2 * j + 0], __low2bfloat162(s_pair[j]), a0, a2);
            dequant_e4m3_general(wq[2 * j + 1], __high2bfloat162(s_pair[j]), a1, a3);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              mma_m16n8k16_bf16(acc[mt][j], a0, a1, a2, a3, xa[mt], xb[mt]);
            }
          }
        }
      };

      run_k16_mt(w0_lo, w0_hi, xa0, xb0);

      if constexpr (KW == 16) {
        w1_lo = ld_global_cs_u4(b_ptr + padded_n);
        w1_hi = ld_global_cs_u4(b_ptr + padded_n + 1);
      }

      uint32_t xa1[MT], xb1[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        if (mt * 8 + g < M) {
          const uint32_t* ap = a_ptr + (int64_t)(mt * 8) * a_stride_u32 + 8;
          xa1[mt] = __ldg(ap);
          xb1[mt] = __ldg(ap + 4);
        } else {
          xa1[mt] = 0u;
          xb1[mt] = 0u;
        }
      }
      run_k16_mt(w1_lo, w1_hi, xa1, xb1);
    }
    b_ptr += b_step;
    a_ptr += a_step;
  }

  // Single-barrier 8-row SMEM warp reduction
  const int col = tid & 63;
  const int g_col = n_tile * 64 + col;
  const bool col_ok = (g_col < size_n);
  constexpr int kRowsStep = (KW * 32) / 64;

  __nv_bfloat16 b_val = __float2bfloat16(0.0f);
  if constexpr (!SPLIT_K) {
    if (bias_ptr != nullptr && col_ok) {
      b_val = __ldg(bias_ptr + marlin_bias_idx(g_col));
    }
  }

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int m0 = mt * 8;
    const int m_count = min(8, M - m0);
    if (m_count <= 0) break;

    const int r0 = 2 * c;
    const int r1 = r0 + 1;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = 16 * j + g;
      const int c1 = c0 + 8;
      if (r0 < m_count) {
        smem_red[(warp_id * 8 + r0) * kRedStride + c0] = acc[mt][j][0];
        smem_red[(warp_id * 8 + r0) * kRedStride + c1] = acc[mt][j][2];
      }
      if (r1 < m_count) {
        smem_red[(warp_id * 8 + r1) * kRedStride + c0] = acc[mt][j][1];
        smem_red[(warp_id * 8 + r1) * kRedStride + c1] = acc[mt][j][3];
      }
    }
    __syncthreads();

    if (col_ok) {
      for (int r = tid >> 6; r < m_count; r += kRowsStep) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < KW; ++w) {
          sum += smem_red[(w * 8 + r) * kRedStride + col];
        }
        const int m_abs = m0 + r;
        if constexpr (!SPLIT_K) {
          __nv_bfloat16 out_val = __float2bfloat16(sum);
          if (bias_ptr != nullptr) out_val = __hadd(out_val, b_val);
          Y[(int64_t)m_abs * size_n + g_col] = out_val;
        } else {
          st_global_cg_f32(
              partials + ((int64_t)k_split * M + m_abs) * size_n + g_col, sum);
        }
      }
    }
    if constexpr (MT > 1) {
      __syncthreads();
    }
  }

  // Deterministic, lock-free, self-resetting last-block Split-K reduction
  if constexpr (SPLIT_K) {
    if constexpr (MT == 1) __syncthreads();
    __shared__ int s_is_last;
    if (tid == 0) {
      int old = atomic_add_acq_rel_gpu(counters + n_tile, 1);
      bool is_last = (old == split_k - 1);
      if (is_last) st_global_cg_s32(counters + n_tile, 0);
      s_is_last = is_last ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    if (col_ok) {
      if (bias_ptr != nullptr) {
        b_val = __ldg(bias_ptr + marlin_bias_idx(g_col));
      }
      for (int m_abs = tid >> 6; m_abs < M; m_abs += kRowsStep) {
        float total = 0.0f;
        for (int s = 0; s < split_k; ++s) {
          total += ld_global_cg_f32(
              partials + ((int64_t)s * M + m_abs) * size_n + g_col);
        }
        __nv_bfloat16 out_val = __float2bfloat16(total);
        if (bias_ptr != nullptr) out_val = __hadd(out_val, b_val);
        Y[(int64_t)m_abs * size_n + g_col] = out_val;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Prefill W8A16 MXFP8 Dense GEMM: BM=128, BN=128, BK=64, STAGES=3
//   - Reads Marlin-repacked b_q_weight & b_scales directly (0 extra VRAM).
//   - 8 warps (256 threads): WARPS_M=2 (64 M-rows/warp = 8 m8 tiles),
//     WARPS_N=4 (32 N-cols/warp = 2 n16 tiles) -> 8 MMAs per E4M3 dequant!
//   - 3-stage cp.async.cg (X, W) + cp.async.ca (scales) pipeline with
//     1 __syncthreads() per BK=64 iteration, XOR-swizzled X for 0-conflict
//     ldmatrix.x4, de-interleaved W for 0-conflict LDS.128, Group-M=8 L2
//     CTA swizzle, and vectorized uint4 (STG.E.128) SMEM-staged epilogue.
//   - 74,496 B dynamic SMEM -> fits 2 CTAs/SM on sm_80 (164 KB SMEM/SM)!
// ---------------------------------------------------------------------------

constexpr int kPrefillBM = 128;
constexpr int kPrefillBN = 128;
constexpr int kPrefillBK = 64;
constexpr int kPrefillStages = 3;
constexpr int kPrefillXStageU4 = kPrefillBM * (kPrefillBK / 8);   // 1024 uint4 = 16 KB
constexpr int kPrefillWStageU4 = (kPrefillBK / 16) * kPrefillBN; // 512 uint4  = 8 KB
constexpr int kPrefillSStageU2 = (kPrefillBK / 32) * (kPrefillBN / 8); // 32 uint2 = 256 B
constexpr size_t kPrefillSmemBytes =
    kPrefillStages * (kPrefillXStageU4 * sizeof(uint4) +
                      kPrefillWStageU4 * sizeof(uint4) +
                      kPrefillSStageU2 * sizeof(uint2)); // 74,496 B

__device__ __forceinline__ int swizzle_x_u4(int row, int chunk) {
  return row * 8 + (chunk ^ (row & 7));
}

__global__ void __launch_bounds__(256, 2)
mxfp8_prefill_bm128_bn128_bk64_kernel(
    const uint4* __restrict__ X_u4,             // [M, size_k/8] BF16 as uint4
    const uint4* __restrict__ B_u4,             // [size_k/16, padded_n] Marlin packed
    const uint2* __restrict__ S_u2,             // [size_k/32, padded_n/8] UE8M0 scales
    const __nv_bfloat16* __restrict__ bias_ptr, // [padded_n] Marlin-permuted or nullptr
    __nv_bfloat16* __restrict__ Y,              // [M, size_n] BF16
    int M, int size_n, int size_k, int padded_n) {
  // Group-M = 8 L2 CTA swizzle (maximizes weight reuse in 40 MB L2!)
  constexpr int kGroupM = 8;
  const int grid_m = (M + kPrefillBM - 1) >> 7;
  const int grid_n = padded_n >> 7;
  const int linear_id = blockIdx.x;
  const int tiles_per_group = kGroupM * grid_n;
  const int group_id = linear_id / tiles_per_group;
  const int first_m = group_id * kGroupM;
  const int group_size_m = min(grid_m - first_m, kGroupM);
  const int in_group = linear_id - group_id * tiles_per_group;
  const int bid_m = first_m + (in_group % group_size_m);
  const int bid_n = in_group / group_size_m;

  const int m0 = bid_m * kPrefillBM;
  const int n0 = bid_n * kPrefillBN;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int c = lane & 3;   // 0..3

  // WARPS_M = 2 (64 M-rows/warp), WARPS_N = 4 (32 N-cols/warp)
  const int warp_m = warp_id >> 2;   // 0..1
  const int warp_n = warp_id & 3;    // 0..3
  const int n64_sub = warp_n >> 1;   // 0..1 (which 64-col Marlin tile)
  const int half_n = warp_n & 1;     // 0..1 (low 32 cols vs high 32 cols)

  extern __shared__ __align__(16) uint8_t smem_raw[];
  uint4* smem_x = reinterpret_cast<uint4*>(smem_raw);
  uint4* smem_w = smem_x + kPrefillStages * kPrefillXStageU4;
  uint2* smem_s = reinterpret_cast<uint2*>(smem_w + kPrefillStages * kPrefillWStageU4);

  const int x_row_u4 = size_k >> 3;
  const int s_row_u2 = padded_n >> 3;
  const int k_tiles = size_k >> 6;

  auto issue_stage = [&](int kt, int stage) {
    if (kt >= k_tiles) {
      cp_async_commit();
      return;
    }
    uint4* dst_x = smem_x + stage * kPrefillXStageU4;
    uint4* dst_w = smem_w + stage * kPrefillWStageU4;
    uint2* dst_s = smem_s + stage * kPrefillSStageU2;

    // 1. Load X tile: 128 x 64 BF16 = 1024 uint4 -> 4 per thread (XOR swizzled!)
    const int x_k_u4 = kt * 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * 256;
      const int r = idx >> 3;
      const int ch = idx & 7;
      const int g_row = m0 + r;
      const int safe_row = min(g_row, M - 1);
      const void* src = X_u4 + (int64_t)safe_row * x_row_u4 + x_k_u4 + ch;
      cp_async_cg_16(dst_x + swizzle_x_u4(r, ch), src, (g_row < M) ? 16 : 0);
    }

    // 2. Load W tile: 4 k16 slices x 128 uint4 = 512 uint4 -> 2 per thread.
    //    De-interleave into [k16][warp_n * 32 + lane] for 0-bank-conflict LDS.128!
    const int k16_base = kt * 4;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256;
      const int k16 = idx >> 7;
      const int w_idx = idx & 127;
      const int wn = ((w_idx >> 6) << 1) | (w_idx & 1);
      const int wl = (w_idx >> 1) & 31;
      const void* src = B_u4 + (int64_t)(k16_base + k16) * padded_n + n0 + w_idx;
      cp_async_cg_16(dst_w + k16 * 128 + wn * 32 + wl, src, 16);
    }

    // 3. Load S tile: 2 k32 groups x 16 uint2 = 32 uint2 (256 B) via cp.async.ca!
    if (tid < 32) {
      const int k32 = tid >> 4;
      const int sc = tid & 15;
      const void* src = S_u2 + (int64_t)(kt * 2 + k32) * s_row_u2 + (n0 >> 3) + sc;
      cp_async_ca_8(dst_s + tid, src);
    }
    cp_async_commit();
  };

  // Prologue: fill first STAGES - 1 stages (0 and 1).
#pragma unroll
  for (int s = 0; s < kPrefillStages - 1; ++s) {
    issue_stage(s, s);
  }

  float acc[8][2][4];
#pragma unroll
  for (int mt = 0; mt < 8; ++mt)
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) acc[mt][j][v] = 0.0f;

  constexpr uint32_t kBf16Bias = 0x7B807B80u;
  const __nv_bfloat162 bias2 = as_bf2(kBf16Bias);

  // Precompute warp-invariant ldmatrix row offsets & swizzle masks.
  const int wm_row_base = warp_m * 64 + ((lane >> 4) * 8) + (lane & 7);
  const int ld_ch_lsb = (lane >> 3) & 1;

  for (int kt = 0; kt < k_tiles; ++kt) {
    cp_async_wait<kPrefillStages - 2>();
    __syncthreads();

    // Overlap next stage HBM loads with this stage's 64 Tensor Core MMAs!
    const int load_kt = kt + (kPrefillStages - 1);
    issue_stage(load_kt, load_kt % kPrefillStages);

    const int comp_stage = kt % kPrefillStages;
    const uint4* cur_x = smem_x + comp_stage * kPrefillXStageU4;
    const uint4* cur_w = smem_w + comp_stage * kPrefillWStageU4;
    const uint2* cur_s = smem_s + comp_stage * kPrefillSStageU2;

#pragma unroll
    for (int k32 = 0; k32 < 2; ++k32) {
      const uint2 s_u2 = cur_s[k32 * 16 + n64_sub * 8 + g];
      const uint32_t s_word = (half_n == 0) ? s_u2.x : s_u2.y;
      __nv_bfloat162 sp0, sp1;
      dequant_e8m0_pair(s_word, sp0, sp1);
      const bool fast_sc = __all_sync(0xffffffffu, (s_word & 0x80808080u) == 0u);
      if (fast_sc) {
        sp0 = __hmul2(sp0, bias2);
        sp1 = __hmul2(sp1, bias2);
      }

#pragma unroll
      for (int ksub = 0; ksub < 2; ++ksub) {
        const int k16 = k32 * 2 + ksub;
        const uint4 w = cur_w[k16 * 128 + warp_n * 32 + lane];

        // Dequant both 16-col tiles (j=0 and j=1) ONCE for all 8 M-tiles!
        uint32_t a0_0, a1_0, a2_0, a3_0;
        uint32_t a0_1, a1_1, a2_1, a3_1;
        if (fast_sc) {
          dequant_e4m3_fused(w.x, __low2bfloat162(sp0), a0_0, a2_0);
          dequant_e4m3_fused(w.y, __high2bfloat162(sp0), a1_0, a3_0);
          dequant_e4m3_fused(w.z, __low2bfloat162(sp1), a0_1, a2_1);
          dequant_e4m3_fused(w.w, __high2bfloat162(sp1), a1_1, a3_1);
        } else {
          dequant_e4m3_general(w.x, __low2bfloat162(sp0), a0_0, a2_0);
          dequant_e4m3_general(w.y, __high2bfloat162(sp0), a1_0, a3_0);
          dequant_e4m3_general(w.z, __low2bfloat162(sp1), a0_1, a2_1);
          dequant_e4m3_general(w.w, __high2bfloat162(sp1), a1_1, a3_1);
        }

        const int ch = k16 * 2 + ld_ch_lsb;
#pragma unroll
        for (int mt2 = 0; mt2 < 4; ++mt2) {
          const int row = wm_row_base + mt2 * 16;
          uint32_t b0, b1, b2, b3;
          ldmatrix_x4(b0, b1, b2, b3, cur_x + swizzle_x_u4(row, ch));
          mma_m16n8k16_bf16(acc[mt2 * 2 + 0][0], a0_0, a1_0, a2_0, a3_0, b0, b1);
          mma_m16n8k16_bf16(acc[mt2 * 2 + 0][1], a0_1, a1_1, a2_1, a3_1, b0, b1);
          mma_m16n8k16_bf16(acc[mt2 * 2 + 1][0], a0_0, a1_0, a2_0, a3_0, b2, b3);
          mma_m16n8k16_bf16(acc[mt2 * 2 + 1][1], a0_1, a1_1, a2_1, a3_1, b2, b3);
        }
      }
    }
  }

  cp_async_wait<0>();
  __syncthreads();

  // Epilogue: reuse SMEM (34.8 KB <= 74.5 KB) with +8 BF16 stride padding
  // for 0-conflict warp scatter -> coalesced uint4 (STG.E.128) global store!
  constexpr int kEpiStride = 136;  // 128 + 8 BF16 pad = 272 B
  __nv_bfloat16* smem_y = reinterpret_cast<__nv_bfloat16*>(smem_raw);

  __nv_bfloat16 bias_c[2][2];
  const bool has_bias = (bias_ptr != nullptr);
  if (has_bias) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int gc0 = n0 + warp_n * 32 + j * 16 + g;
      const int gc1 = gc0 + 8;
      bias_c[j][0] = (gc0 < size_n) ? __ldg(bias_ptr + marlin_bias_idx(gc0)) : __float2bfloat16(0.0f);
      bias_c[j][1] = (gc1 < size_n) ? __ldg(bias_ptr + marlin_bias_idx(gc1)) : __float2bfloat16(0.0f);
    }
  }

#pragma unroll
  for (int mt = 0; mt < 8; ++mt) {
    const int r0 = warp_m * 64 + mt * 8 + 2 * c;
    const int r1 = r0 + 1;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c0 = warp_n * 32 + j * 16 + g;
      const int c1 = c0 + 8;
      __nv_bfloat16 v0 = __float2bfloat16(acc[mt][j][0]);
      __nv_bfloat16 v1 = __float2bfloat16(acc[mt][j][1]);
      __nv_bfloat16 v2 = __float2bfloat16(acc[mt][j][2]);
      __nv_bfloat16 v3 = __float2bfloat16(acc[mt][j][3]);
      if (has_bias) {
        v0 = __hadd(v0, bias_c[j][0]);
        v1 = __hadd(v1, bias_c[j][0]);
        v2 = __hadd(v2, bias_c[j][1]);
        v3 = __hadd(v3, bias_c[j][1]);
      }
      smem_y[r0 * kEpiStride + c0] = v0;
      smem_y[r1 * kEpiStride + c0] = v1;
      smem_y[r0 * kEpiStride + c1] = v2;
      smem_y[r1 * kEpiStride + c1] = v3;
    }
  }
  __syncthreads();

  // Coalesced 16-byte uint4 (8 x BF16) global stores when N-tile is full & aligned.
  const bool fast_store =
      (n0 + kPrefillBN <= size_n) && ((size_n & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(Y) & 15) == 0);
  if (fast_store) {
    // 16 threads per row (16 * 8 = 128 BF16s) -> 16 rows per step, 8 steps = 128 rows.
    const int row_in_step = tid >> 4;
    const int u4_col = tid & 15;
    const int y_row_u4 = size_n >> 3;
    uint4* Y_u4 = reinterpret_cast<uint4*>(Y);
#pragma unroll
    for (int step = 0; step < 8; ++step) {
      const int r = step * 16 + row_in_step;
      const int g_row = m0 + r;
      if (g_row < M) {
        Y_u4[(int64_t)g_row * y_row_u4 + (n0 >> 3) + u4_col] =
            *reinterpret_cast<const uint4*>(smem_y + r * kEpiStride + u4_col * 8);
      }
    }
  } else {
    const int col = tid & 127;
    const int g_col = n0 + col;
    if (g_col < size_n) {
      for (int r = tid >> 7; r < kPrefillBM; r += 2) {
        const int g_row = m0 + r;
        if (g_row < M) {
          Y[(int64_t)g_row * size_n + g_col] = smem_y[r * kEpiStride + col];
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Per-(device, stream) persistent workspace + carveout setup
// ---------------------------------------------------------------------------

constexpr int kWsSlots = 8;

struct DeviceWorkspacePool {
  at::Tensor partials[kWsSlots];  // FP32, independent per concurrent stream
  at::Tensor counters[kWsSlots];  // int32, always 0 between launches
  cudaStream_t streams[kWsSlots] = {};
  int next_slot = 0;
  int64_t cap_f = 0;
  int64_t cap_c = 0;
};

std::mutex g_ws_mutex;
std::map<int, DeviceWorkspacePool> g_workspaces;
int g_sm_count[64] = {0};
bool g_carveout_set[64] = {false};

void ensure_carveout(int dev) {
  if (dev >= 0 && dev < 64 && g_carveout_set[dev]) return;
  cudaFuncSetAttribute(mxfp8_thin_kernel<16, 1, false>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 60);
  cudaFuncSetAttribute(mxfp8_thin_kernel<16, 1, true>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 60);
  cudaFuncSetAttribute(mxfp8_thin_kernel<16, 2, false>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 60);
  cudaFuncSetAttribute(mxfp8_thin_kernel<16, 2, true>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 60);
  cudaFuncSetAttribute(mxfp8_prefill_bm128_bn128_bk64_kernel,
                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                       static_cast<int>(kPrefillSmemBytes));
  cudaFuncSetAttribute(mxfp8_prefill_bm128_bn128_bk64_kernel,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  if (dev >= 0 && dev < 64) g_carveout_set[dev] = true;
}

int get_sm_count(int dev) {
  if (dev >= 0 && dev < 64 && g_sm_count[dev] > 0) return g_sm_count[dev];
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  if (sms <= 0) sms = 74;
  if (dev >= 0 && dev < 64) g_sm_count[dev] = sms;
  return sms;
}

void get_or_alloc_workspace(int dev, cudaStream_t stream,
                            int64_t need_floats, int64_t need_counters,
                            float*& floats_ptr, int*& counters_ptr,
                            at::Tensor& tmp_f, at::Tensor& tmp_c) {
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(stream, &cap_status);
  const bool capturing = (cap_status != cudaStreamCaptureStatusNone);

  auto opts_f32 = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev);
  auto opts_i32 = at::TensorOptions().dtype(at::kInt).device(at::kCUDA, dev);

  {
    std::lock_guard<std::mutex> lock(g_ws_mutex);
    auto it = g_workspaces.find(dev);
    if (it == g_workspaces.end() ||
        it->second.cap_f < need_floats ||
        it->second.cap_c < need_counters) {
      if (!capturing) {
        int64_t cap_f = std::max<int64_t>(need_floats, 8LL * 24LL * 9216LL);
        int64_t cap_c = std::max<int64_t>(need_counters, 512);
        DeviceWorkspacePool pool;
        pool.cap_f = cap_f;
        pool.cap_c = cap_c;
        for (int i = 0; i < kWsSlots; ++i) {
          pool.partials[i] = at::empty({cap_f}, opts_f32);
          pool.counters[i] = at::zeros({cap_c}, opts_i32);
          pool.streams[i] = nullptr;
        }
        pool.next_slot = 0;
        g_workspaces[dev] = std::move(pool);
        it = g_workspaces.find(dev);
      }
    }
    if (it != g_workspaces.end() &&
        it->second.cap_f >= need_floats &&
        it->second.cap_c >= need_counters) {
      auto& pool = it->second;
      int slot = -1;
      for (int i = 0; i < kWsSlots; ++i) {
        if (pool.streams[i] == stream) {
          slot = i;
          break;
        }
      }
      if (slot < 0) {
        slot = pool.next_slot % kWsSlots;
        pool.next_slot = (pool.next_slot + 1) % kWsSlots;
        pool.streams[slot] = stream;
      }
      floats_ptr = pool.partials[slot].data_ptr<float>();
      counters_ptr = pool.counters[slot].data_ptr<int>();
      return;
    }
  }

  tmp_f = at::empty({need_floats}, opts_f32);
  tmp_c = at::zeros({need_counters}, opts_i32);
  floats_ptr = tmp_f.data_ptr<float>();
  counters_ptr = tmp_c.data_ptr<int>();
}

void ensure_workspace_impl(int64_t device_index, int64_t max_m, int64_t max_n,
                           int64_t max_split_k) {
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index));
  ensure_carveout(static_cast<int>(device_index));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_index).stream();
  int64_t need_f = std::max<int64_t>(max_split_k * max_m * max_n, 8LL * 24LL * 9216LL);
  int64_t need_c = std::max<int64_t>((max_n + 63) / 64, 512);
  float* f = nullptr;
  int* c = nullptr;
  at::Tensor tf, tc;
  get_or_alloc_workspace(static_cast<int>(device_index), stream, need_f, need_c,
                         f, c, tf, tc);
}

// ---------------------------------------------------------------------------
// Empirically tuned sm_80 (74-SM) shape-aware planner
// ---------------------------------------------------------------------------

struct Plan {
  int kw;
  int split_k;
};

Plan select_plan(int n_tiles, int k_groups, int sm_count, int M) {
  // High-N shapes (>= 80% of SMs)
  if (n_tiles * 10 >= sm_count * 8) {
    // Very deep K (e.g. engram_wkv K=6144, main_proj K=15360):
    // 4-way split-K with KW=4 saturates ~1,370-1,405 GB/s!
    if (k_groups >= 128) {
      return {4, 4};
    }
    // Shallow K (e.g. shared_down K=576 -> 18 groups): zero-atomic direct;
    // KW=6 divides 18 evenly (3 groups/warp, zero stragglers) at M <= 8.
    if (k_groups <= 24) {
      int kw = (M <= 8 && (k_groups % 6 == 0)) ? 6 : 8;
      return {kw, 1};
    }
    // Medium K (wq_b 128 tiles, wo_b 80 tiles, indexer_wqb 64 tiles):
    // zero-atomic direct, 1-barrier epilogue!
    if (n_tiles >= (sm_count * 3) / 2) {
      return {8, 1};  // already >= 1.5 CTAs/SM (wq_b 128 tiles)
    }
    return {(M <= 16 ? 16 : 8), 1};
  }

  // Low-N shapes (e.g. shared_gu N=1152 -> 18 tiles, fused_wqa_wkv N=1792/1856 -> 28/29 tiles):
  // Deterministic single-launch Split-K with KW=8.
  int max_sk = std::min(8, std::max(1, k_groups / 8));
  if (max_sk <= 1) {
    return {8, 1};
  }
  int sk;
  if (M <= 8) {
    // High parallelism: 8-way split on deep K (shared_gu 18*8=144 CTAs, fused_wqa_wkv 28*8=224 CTAs)
    sk = (k_groups >= 96) ? 8 : std::min(max_sk, std::max(2, (sm_count * 2 + n_tiles - 1) / n_tiles));
  } else {
    // At M > 8 (MT=2,3), partials scale with M; 8-way for very narrow N (<= 20 tiles), 4-way otherwise
    sk = (n_tiles <= 20 && k_groups >= 96) ? 8 : std::min(4, max_sk);
  }
  return {8, std::min(sk, max_sk)};
}

// ---------------------------------------------------------------------------
// Dispatch entry point
// ---------------------------------------------------------------------------

at::Tensor mxfp8_thin_gemm(
    const at::Tensor& a,
    const at::Tensor& b_q_weight,
    const at::Tensor& b_scales,
    const c10::optional<at::Tensor>& b_bias_opt,
    int64_t size_n,
    int64_t size_k,
    int64_t mode) {
  TORCH_CHECK(a.is_cuda() && b_q_weight.is_cuda() && b_scales.is_cuda(), "CUDA required");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16, "a must be bfloat16");
  TORCH_CHECK(b_q_weight.scalar_type() == at::kInt, "b_q_weight must be int32");
  TORCH_CHECK(b_scales.scalar_type() == at::kFloat8_e8m0fnu ||
                  b_scales.scalar_type() == at::kByte,
              "b_scales must be float8_e8m0fnu or uint8");

  const int64_t M = a.size(0);
  TORCH_CHECK(M >= 0 && M <= 24, "mxfp8_thin_gemm supports 0 <= M <= 24, got ", M);
  TORCH_CHECK(a.size(1) == size_k && size_k % 32 == 0 && size_n > 0, "shape mismatch");

  const int64_t padded_k = b_q_weight.size(0) * 16;
  const int64_t padded_n = b_q_weight.size(1) / 4;
  TORCH_CHECK(padded_n % 64 == 0 && padded_n >= size_n && padded_k >= size_k, "padded mismatch");
  TORCH_CHECK(b_scales.size(0) == padded_k / 32 && b_scales.size(1) == padded_n, "scale mismatch");

  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev));
  ensure_carveout(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor out = at::empty({M, size_n}, a.options());
  if (M == 0) return out;

  at::Tensor a_contig = a.is_contiguous() ? a : a.contiguous();

  const __nv_bfloat16* bias_ptr = nullptr;
  at::Tensor bias_contig;
  if (b_bias_opt.has_value() && b_bias_opt->defined()) {
    bias_contig = b_bias_opt->is_contiguous() ? *b_bias_opt : b_bias_opt->contiguous();
    bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias_contig.data_ptr());
  }

  const int n_tiles = static_cast<int>(padded_n / 64);
  const int k_groups = static_cast<int>(size_k / 32);
  const int sm_count = get_sm_count(dev);

  Plan plan = select_plan(n_tiles, k_groups, sm_count, static_cast<int>(M));
  if (mode >= 100 && mode < 200) {
    plan.kw = static_cast<int>(mode - 100);
    plan.split_k = 1;
  } else if (mode >= 2000 && mode < 3000) {
    plan.kw = static_cast<int>((mode - 2000) / 100);
    plan.split_k = std::max(2, std::min(static_cast<int>((mode - 2000) % 100),
                                        std::max(2, k_groups / 2)));
  }
  if (M > 16 && plan.kw == 16) plan.kw = 8;

  const uint32_t* A_u32 = reinterpret_cast<const uint32_t*>(a_contig.data_ptr());
  const uint4* B_u4 = reinterpret_cast<const uint4*>(b_q_weight.data_ptr());
  const uint2* S_u2 = reinterpret_cast<const uint2*>(b_scales.data_ptr());
  __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

  float* p_ptr = nullptr;
  int* c_ptr = nullptr;
  at::Tensor tf, tc;
  const bool use_split_k = (plan.split_k > 1);
  if (use_split_k) {
    get_or_alloc_workspace(dev, stream,
                           static_cast<int64_t>(plan.split_k) * M * size_n,
                           n_tiles, p_ptr, c_ptr, tf, tc);
  }

  dim3 grid(n_tiles, plan.split_k, 1);
  dim3 block(plan.kw * 32, 1, 1);

#define LAUNCH_K(KW_V, MT_V, SK_V)                                            \
  mxfp8_thin_kernel<KW_V, MT_V, SK_V><<<grid, block, 0, stream>>>(            \
      A_u32, B_u4, S_u2, bias_ptr, Y, p_ptr, c_ptr,                           \
      static_cast<int>(M), static_cast<int>(size_n),                          \
      static_cast<int>(size_k), static_cast<int>(padded_n), plan.split_k)

  if (!use_split_k) {
    if (M <= 8) {
      if (plan.kw == 16) LAUNCH_K(16, 1, false);
      else if (plan.kw == 8) LAUNCH_K(8, 1, false);
      else if (plan.kw == 6) LAUNCH_K(6, 1, false);
      else LAUNCH_K(4, 1, false);
    } else if (M <= 16) {
      if (plan.kw == 16) LAUNCH_K(16, 2, false);
      else if (plan.kw == 8) LAUNCH_K(8, 2, false);
      else if (plan.kw == 6) LAUNCH_K(6, 2, false);
      else LAUNCH_K(4, 2, false);
    } else {
      if (plan.kw == 8) LAUNCH_K(8, 3, false);
      else if (plan.kw == 6) LAUNCH_K(6, 3, false);
      else LAUNCH_K(4, 3, false);
    }
  } else {
    if (M <= 8) {
      if (plan.kw == 16) LAUNCH_K(16, 1, true);
      else if (plan.kw == 8) LAUNCH_K(8, 1, true);
      else LAUNCH_K(4, 1, true);
    } else if (M <= 16) {
      if (plan.kw == 16) LAUNCH_K(16, 2, true);
      else if (plan.kw == 8) LAUNCH_K(8, 2, true);
      else LAUNCH_K(4, 2, true);
    } else {
      if (plan.kw == 8) LAUNCH_K(8, 3, true);
      else LAUNCH_K(4, 3, true);
    }
  }
#undef LAUNCH_K

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor mxfp8_prefill_gemm(
    const at::Tensor& a,
    const at::Tensor& b_q_weight,
    const at::Tensor& b_scales,
    const c10::optional<at::Tensor>& b_bias_opt,
    int64_t size_n,
    int64_t size_k) {
  TORCH_CHECK(a.is_cuda() && b_q_weight.is_cuda() && b_scales.is_cuda(),
              "mxfp8_prefill_gemm: inputs must be CUDA tensors");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16, "mxfp8_prefill_gemm: a must be bfloat16");
  TORCH_CHECK(b_q_weight.scalar_type() == at::kInt, "mxfp8_prefill_gemm: b_q_weight must be int32");
  TORCH_CHECK(b_scales.element_size() == 1, "mxfp8_prefill_gemm: b_scales must be 1-byte E8M0");
  TORCH_CHECK(a.dim() == 2 && a.size(1) == size_k, "mxfp8_prefill_gemm: a shape mismatch");
  TORCH_CHECK(size_k > 0 && size_k % 64 == 0, "mxfp8_prefill_gemm: size_k must be multiple of 64");

  const int64_t M = a.size(0);
  const int64_t padded_n = b_q_weight.size(1) / 4;
  TORCH_CHECK(padded_n >= size_n && padded_n % 128 == 0,
              "mxfp8_prefill_gemm: padded_n must be multiple of 128");
  TORCH_CHECK(b_q_weight.is_contiguous() && b_scales.is_contiguous(),
              "mxfp8_prefill_gemm: weights/scales must be contiguous");
  TORCH_CHECK(b_q_weight.size(0) == size_k / 16, "mxfp8_prefill_gemm: weight K mismatch");
  TORCH_CHECK(b_scales.size(0) == size_k / 32 && b_scales.size(1) == padded_n,
              "mxfp8_prefill_gemm: scale mismatch");

  const int dev = a.get_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev));
  ensure_carveout(dev);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

  at::Tensor out = at::empty({M, size_n}, a.options());
  if (M == 0) return out;

  at::Tensor a_contig = a.is_contiguous() ? a : a.contiguous();
  if ((reinterpret_cast<uintptr_t>(a_contig.data_ptr()) & 15) != 0) {
    a_contig = a_contig.clone();
  }

  const __nv_bfloat16* bias_ptr = nullptr;
  at::Tensor bias_contig;
  if (b_bias_opt.has_value() && b_bias_opt->defined()) {
    bias_contig = b_bias_opt->is_contiguous() ? *b_bias_opt : b_bias_opt->contiguous();
    bias_ptr = reinterpret_cast<const __nv_bfloat16*>(bias_contig.data_ptr());
  }

  const int grid_m = static_cast<int>((M + kPrefillBM - 1) / kPrefillBM);
  const int grid_n = static_cast<int>(padded_n / kPrefillBN);
  const dim3 grid(grid_m * grid_n, 1, 1);
  const dim3 block(256, 1, 1);

  mxfp8_prefill_bm128_bn128_bk64_kernel<<<grid, block, kPrefillSmemBytes, stream>>>(
      reinterpret_cast<const uint4*>(a_contig.data_ptr()),
      reinterpret_cast<const uint4*>(b_q_weight.data_ptr()),
      reinterpret_cast<const uint2*>(b_scales.data_ptr()),
      bias_ptr,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<int>(M),
      static_cast<int>(size_n),
      static_cast<int>(size_k),
      static_cast<int>(padded_n));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace
}  // namespace mxfp8_thin

TORCH_LIBRARY(_mxfp8_thin_C, m) {
  m.def(
      "mxfp8_thin_gemm(Tensor a, Tensor b_q_weight, Tensor b_scales, "
      "Tensor? b_bias, int size_n, int size_k, int mode=0) -> Tensor");
  m.def(
      "mxfp8_prefill_gemm(Tensor a, Tensor b_q_weight, Tensor b_scales, "
      "Tensor? b_bias, int size_n, int size_k) -> Tensor");
  m.def(
      "ensure_workspace(int device_index, int max_m=24, int max_n=9216, "
      "int max_split_k=8) -> ()");
}

TORCH_LIBRARY_IMPL(_mxfp8_thin_C, CUDA, m) {
  m.impl("mxfp8_thin_gemm", &mxfp8_thin::mxfp8_thin_gemm);
  m.impl("mxfp8_prefill_gemm", &mxfp8_thin::mxfp8_prefill_gemm);
}

TORCH_LIBRARY_IMPL(_mxfp8_thin_C, CatchAll, m) {
  m.impl("ensure_workspace", &mxfp8_thin::ensure_workspace_impl);
}
