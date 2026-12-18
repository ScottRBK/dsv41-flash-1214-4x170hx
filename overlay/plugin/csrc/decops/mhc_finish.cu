// SPDX-License-Identifier: Apache-2.0
// Native sm_80 CUDA implementation of DeepSeek-V4.1 delayed mHC finish v2 (FP32).
//
// Replaces the Triton/Gluon `_delayed_finish_v2_fp32_kernel` in
// `vllm_sm80/models/deepseek_v41/ops/sm80_mhc_finish_v2.py` for both decode
// (M=1..64, PART=0/1/2) and prefill (M=65..2048, PART=0/1/2).
//
// Design highlights (CMP 170HX / GA100 sm_80, 74 SMs):
//   - PART=1 (coefficients: pre, post, 20-iter 4x4 Sinkhorn comb):
//       * Vectorized 16B float4 loads on mix[KS, M, 24] (6 float4s per k-slice)
//         paired with sqr[KS, M] in the same 8-thread group (FP64 accumulation
//         across KS to eliminate summation-order drift).
//       * Decode / large-KS (M <= 64 or KS > 32): 1 CTA of 256 threads (32
//         groups x 8 threads) per token, 4-way unrolled loads for full MLP.
//       * Prefill / small-KS (M > 64 && KS <= 32): 1 warp per token (8 tokens
//         per 256-thread CTA, zero __syncthreads()).
//       * Parallel 16-lane softmax + first col norm, then zero-shuffle 1-thread
//         register scale-vector Sinkhorn (~56 cycles/iter) + corrected final
//         row/col normalization (`div_c`).
//   - PART=2 (layer_input: 4-stream collapse + RMSNorm):
//       * Register-resident collapse (ZERO shared memory for obuf! Only 40-80 B
//         smem for warp sum reduction and ONE __syncthreads()).
//       * H=5120: BLOCK=640 (20 warps, 1 uint4/thread) for M<=32; BLOCK=320
//         (10 warps, 2 uint4/thread, 6 CTAs/SM) for M>32.
//       * H=4096: BLOCK=512 for M<=32; BLOCK=256 for M>32.
//       * Arbitrary H % 8 == 0: generic vectorized fallback kernel.
//       * Skips loading streams 1..3 when !HAS_PRE_IN (identity collapse).
//   - PART=0 (single-launch fused coefficients + layer_input):
//       * Prefill small-KS: 1D grid (cdiv(M, 8) + M) so coeff CTAs run 8 tokens
//         each and finish in ~2 us without starving collapse CTAs.
//       * Decode / large-KS: 2D grid (M, 2) with 320/256 threads/CTA.
//   - 100% stateless, zero dynamic allocations, zero host syncs -> CUDA-graph
//     capture/replay safe and multi-stream safe.

#include "common_sm80.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <cmath>
#include <cstdint>

namespace decops {

namespace {

__device__ __forceinline__ float rcp_approx_ftz(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float rcp_nr(float s) {
    float r = rcp_approx_ftz(s);
    return fmaf(fmaf(-s, r, 1.0f), r, r);
}

__device__ __forceinline__ float div_c_with_r(float x, float s, float r) {
    float q = x * r;
    return fmaf(fmaf(-s, q, x), r, q);
}

__device__ __forceinline__ float div_c(float x, float s) {
    return div_c_with_r(x, s, rcp_approx_ftz(s));
}

__device__ __forceinline__ float rsqrt_rms(double sq, int hc_hidden, double rms_eps) {
    double ms = sq * (1.0 / static_cast<double>(hc_hidden)) + rms_eps;
    if (isinf(ms) && ms > 0.0) return 0.0f;
    return static_cast<float>(rsqrt(ms));
}

// Warp-level finish of coefficients for one token `m` from `s_totals[0..24]`
// (24 mix sums + s_totals[24] = sqr sum) and `s_comb[16]` scratch in smem.
// All 32 lanes of the warp must enter convergently.
__device__ __forceinline__ void warp_finish_coeffs(
    int lane,
    const float* __restrict__ s_totals,
    float* __restrict__ s_comb,
    const float* __restrict__ scale_ptr,
    const float* __restrict__ base_ptr,
    float* __restrict__ post_m,
    float* __restrict__ comb_m,
    float* __restrict__ pre_m,
    double sq_total,
    int hidden,
    double rms_eps,
    float hc_eps,
    float post_mult,
    int sink_repeat) {
    const float rsq = rsqrt_rms(sq_total, 4 * hidden, rms_eps);
    const float s0 = scale_ptr[0];
    const float s1 = scale_ptr[1];
    const float s2 = scale_ptr[2];

    // Lanes 0..3: pre = sigmoid(a0 * m + b) + hc_eps
    // Lanes 4..7: post = post_mult * sigmoid(a1 * m + b)
    if (lane < 8) {
        const bool is_pre = lane < 4;
        const float sc = is_pre ? s0 : s1;
        const float v = (s_totals[lane] * rsq) * sc + base_ptr[lane];
        // Clamp below -87 to keep exp(-v) finite normal while preserving NaN.
        const float v_safe = (v < -87.0f) ? -87.0f : v;
        const float sg = rcp_nr(1.0f + expf(-v_safe));
        if (is_pre) {
            pre_m[lane] = sg + hc_eps;
        } else {
            post_m[lane - 4] = post_mult * sg;
        }
    }

    // Lanes 0..15: 4x4 comb matrix, row softmax + hc_eps + first col norm
    float cm = 0.0f;
    if (lane < 16) {
        cm = (s_totals[8 + lane] * rsq) * s2 + base_ptr[8 + lane];
    }
    // Row max across 4-lane groups (all 32 lanes execute shfl convergently)
    float rmax = cm;
    float other = __shfl_xor_sync(0xFFFFFFFFu, rmax, 1);
    rmax = (other > rmax) ? other : rmax;
    other = __shfl_xor_sync(0xFFFFFFFFu, rmax, 2);
    rmax = (other > rmax) ? other : rmax;

    float e = (lane < 16) ? expf(cm - rmax) : 0.0f;
    float rsum = e;
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
    cm = (lane < 16) ? (e * rcp_approx_ftz(rsum) + hc_eps) : 0.0f;

    // First column norm (column lanes differ by 4 and 8)
    float csum = cm;
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
    cm = (lane < 16) ? (cm * rcp_approx_ftz(csum + hc_eps)) : 0.0f;

    if (sink_repeat <= 1) {
        if (lane < 16) {
            comb_m[lane] = cm;
        }
        return;
    }

    if (sink_repeat == 2) {
        float rs2 = cm;
        rs2 += __shfl_xor_sync(0xFFFFFFFFu, rs2, 1);
        rs2 += __shfl_xor_sync(0xFFFFFFFFu, rs2, 2);
        cm = (lane < 16) ? div_c(cm, rs2 + hc_eps) : 0.0f;

        float cs2 = cm;
        cs2 += __shfl_xor_sync(0xFFFFFFFFu, cs2, 4);
        cs2 += __shfl_xor_sync(0xFFFFFFFFu, cs2, 8);
        cm = (lane < 16) ? div_c(cm, cs2 + hc_eps) : 0.0f;
        if (lane < 16) {
            comb_m[lane] = cm;
        }
        return;
    }

    // sink_repeat > 2: zero-shuffle register scale-vector Sinkhorn on lane 0
    if (lane < 16) {
        s_comb[lane] = cm;
    }
    __syncwarp();

    if (lane == 0) {
        const float4 r0_v = *reinterpret_cast<const float4*>(s_comb + 0);
        const float4 r1_v = *reinterpret_cast<const float4*>(s_comb + 4);
        const float4 r2_v = *reinterpret_cast<const float4*>(s_comb + 8);
        const float4 r3_v = *reinterpret_cast<const float4*>(s_comb + 12);

        const float v00 = r0_v.x, v01 = r0_v.y, v02 = r0_v.z, v03 = r0_v.w;
        const float v10 = r1_v.x, v11 = r1_v.y, v12 = r1_v.z, v13 = r1_v.w;
        const float v20 = r2_v.x, v21 = r2_v.y, v22 = r2_v.z, v23 = r2_v.w;
        const float v30 = r3_v.x, v31 = r3_v.y, v32 = r3_v.z, v33 = r3_v.w;

        float c0 = 1.0f, c1 = 1.0f, c2 = 1.0f, c3 = 1.0f;
        float h0 = hc_eps, h1 = hc_eps, h2 = hc_eps, h3 = hc_eps;
        float ew0 = hc_eps, ew1 = hc_eps, ew2 = hc_eps, ew3 = hc_eps;

        const int n_iters = sink_repeat - 2;
        #pragma unroll 1
        for (int it = 0; it < n_iters; ++it) {
            const float u0 = fmaf(v01, c1, fmaf(v00, c0, h0)) + fmaf(v03, c3, v02 * c2);
            const float u1 = fmaf(v11, c1, fmaf(v10, c0, h1)) + fmaf(v13, c3, v12 * c2);
            const float u2 = fmaf(v21, c1, fmaf(v20, c0, h2)) + fmaf(v23, c3, v22 * c2);
            const float u3 = fmaf(v31, c1, fmaf(v30, c0, h3)) + fmaf(v33, c3, v32 * c2);
            const float rr0 = rcp_approx_ftz(u0);
            const float rr1 = rcp_approx_ftz(u1);
            const float rr2 = rcp_approx_ftz(u2);
            const float rr3 = rcp_approx_ftz(u3);
            h0 = hc_eps * u0;
            h1 = hc_eps * u1;
            h2 = hc_eps * u2;
            h3 = hc_eps * u3;

            const float w0 = fmaf(v10, rr1, fmaf(v00, rr0, ew0)) + fmaf(v30, rr3, v20 * rr2);
            const float w1 = fmaf(v11, rr1, fmaf(v01, rr0, ew1)) + fmaf(v31, rr3, v21 * rr2);
            const float w2 = fmaf(v12, rr1, fmaf(v02, rr0, ew2)) + fmaf(v32, rr3, v22 * rr2);
            const float w3 = fmaf(v13, rr1, fmaf(v03, rr0, ew3)) + fmaf(v33, rr3, v23 * rr2);
            c0 = rcp_approx_ftz(w0);
            c1 = rcp_approx_ftz(w1);
            c2 = rcp_approx_ftz(w2);
            c3 = rcp_approx_ftz(w3);
            ew0 = hc_eps * w0;
            ew1 = hc_eps * w1;
            ew2 = hc_eps * w2;
            ew3 = hc_eps * w3;
        }

        // Final row norm on Y = V diag(C) divided by D = Y 1 + eps * U
        float y00 = v00 * c0, y01 = v01 * c1, y02 = v02 * c2, y03 = v03 * c3;
        float y10 = v10 * c0, y11 = v11 * c1, y12 = v12 * c2, y13 = v13 * c3;
        float y20 = v20 * c0, y21 = v21 * c1, y22 = v22 * c2, y23 = v23 * c3;
        float y30 = v30 * c0, y31 = v31 * c1, y32 = v32 * c2, y33 = v33 * c3;

        const float d0 = (y00 + y01) + (y02 + y03) + h0;
        const float d1 = (y10 + y11) + (y12 + y13) + h1;
        const float d2 = (y20 + y21) + (y22 + y23) + h2;
        const float d3 = (y30 + y31) + (y32 + y33) + h3;
        const float rd0 = rcp_approx_ftz(d0);
        const float rd1 = rcp_approx_ftz(d1);
        const float rd2 = rcp_approx_ftz(d2);
        const float rd3 = rcp_approx_ftz(d3);

        y00 = div_c_with_r(y00, d0, rd0); y01 = div_c_with_r(y01, d0, rd0);
        y02 = div_c_with_r(y02, d0, rd0); y03 = div_c_with_r(y03, d0, rd0);
        y10 = div_c_with_r(y10, d1, rd1); y11 = div_c_with_r(y11, d1, rd1);
        y12 = div_c_with_r(y12, d1, rd1); y13 = div_c_with_r(y13, d1, rd1);
        y20 = div_c_with_r(y20, d2, rd2); y21 = div_c_with_r(y21, d2, rd2);
        y22 = div_c_with_r(y22, d2, rd2); y23 = div_c_with_r(y23, d2, rd2);
        y30 = div_c_with_r(y30, d3, rd3); y31 = div_c_with_r(y31, d3, rd3);
        y32 = div_c_with_r(y32, d3, rd3); y33 = div_c_with_r(y33, d3, rd3);

        // Final column norm with corrected div_c
        const float cs0 = (y00 + y10) + (y20 + y30) + hc_eps;
        const float cs1 = (y01 + y11) + (y21 + y31) + hc_eps;
        const float cs2 = (y02 + y12) + (y22 + y32) + hc_eps;
        const float cs3 = (y03 + y13) + (y23 + y33) + hc_eps;
        const float rc0 = rcp_approx_ftz(cs0);
        const float rc1 = rcp_approx_ftz(cs1);
        const float rc2 = rcp_approx_ftz(cs2);
        const float rc3 = rcp_approx_ftz(cs3);

        *reinterpret_cast<float4*>(comb_m + 0) = make_float4(
            div_c_with_r(y00, cs0, rc0), div_c_with_r(y01, cs1, rc1),
            div_c_with_r(y02, cs2, rc2), div_c_with_r(y03, cs3, rc3));
        *reinterpret_cast<float4*>(comb_m + 4) = make_float4(
            div_c_with_r(y10, cs0, rc0), div_c_with_r(y11, cs1, rc1),
            div_c_with_r(y12, cs2, rc2), div_c_with_r(y13, cs3, rc3));
        *reinterpret_cast<float4*>(comb_m + 8) = make_float4(
            div_c_with_r(y20, cs0, rc0), div_c_with_r(y21, cs1, rc1),
            div_c_with_r(y22, cs2, rc2), div_c_with_r(y23, cs3, rc3));
        *reinterpret_cast<float4*>(comb_m + 12) = make_float4(
            div_c_with_r(y30, cs0, rc0), div_c_with_r(y31, cs1, rc1),
            div_c_with_r(y32, cs2, rc2), div_c_with_r(y33, cs3, rc3));
    }
}

// ---------------------------------------------------------------------------
// Device body: 256-thread CTA coefficient reduction + Sinkhorn for one token m
// (Uses tid 0..255; safe inside a >=256-thread CTA when gated cleanly.)
// ---------------------------------------------------------------------------
struct CoeffCtaSmem {
    double warp_mix[8][24];
    double warp_sq[8];
    float totals[24];
    float comb[16];
};

__device__ __forceinline__ void cta_run_coeffs_256(
    int tid,
    int m,
    CoeffCtaSmem& smem,
    const float* __restrict__ mix_ptr,
    int64_t mix_stride_k,
    int64_t mix_stride_m,
    const float* __restrict__ sqr_ptr,
    int64_t sqr_stride_k,
    int64_t sqr_stride_m,
    const float* __restrict__ scale_ptr,
    const float* __restrict__ base_ptr,
    float* __restrict__ post_ptr,
    int64_t post_stride_m,
    float* __restrict__ comb_ptr,
    int64_t comb_stride_m,
    float* __restrict__ pre_ptr,
    int64_t pre_stride_m,
    int ks,
    int hidden,
    double rms_eps,
    float hc_eps,
    float post_mult,
    int sink_repeat) {
    if (tid < 256) {
        const int warp_id = tid >> 5;   // 0..7
        const int lane = tid & 31;      // 0..31
        const int g_id = tid >> 3;      // 0..31 (32 groups of 8 threads)
        const int lane_g = tid & 7;     // 0..5: float4 mix, 6: sqr, 7: idle

        const float* mix_m = mix_ptr + static_cast<int64_t>(m) * mix_stride_m;
        const float* sqr_m = sqr_ptr + static_cast<int64_t>(m) * sqr_stride_m;

        double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
        double sq = 0.0;

        // 4-way batched issue so HBM/L2 loads overlap in flight (KS=160 -> 1 batch + 1 tail)
        int k = g_id;
        for (; k + 96 < ks; k += 128) {
            if (lane_g < 6) {
                const int c4 = lane_g * 4;
                const float4 v0 = *reinterpret_cast<const float4*>(mix_m + static_cast<int64_t>(k) * mix_stride_k + c4);
                const float4 v1 = *reinterpret_cast<const float4*>(mix_m + static_cast<int64_t>(k + 32) * mix_stride_k + c4);
                const float4 v2 = *reinterpret_cast<const float4*>(mix_m + static_cast<int64_t>(k + 64) * mix_stride_k + c4);
                const float4 v3 = *reinterpret_cast<const float4*>(mix_m + static_cast<int64_t>(k + 96) * mix_stride_k + c4);
                a0 += (static_cast<double>(v0.x) + static_cast<double>(v1.x))
                    + (static_cast<double>(v2.x) + static_cast<double>(v3.x));
                a1 += (static_cast<double>(v0.y) + static_cast<double>(v1.y))
                    + (static_cast<double>(v2.y) + static_cast<double>(v3.y));
                a2 += (static_cast<double>(v0.z) + static_cast<double>(v1.z))
                    + (static_cast<double>(v2.z) + static_cast<double>(v3.z));
                a3 += (static_cast<double>(v0.w) + static_cast<double>(v1.w))
                    + (static_cast<double>(v2.w) + static_cast<double>(v3.w));
            } else if (lane_g == 6) {
                const float s0 = sqr_m[static_cast<int64_t>(k) * sqr_stride_k];
                const float s1 = sqr_m[static_cast<int64_t>(k + 32) * sqr_stride_k];
                const float s2 = sqr_m[static_cast<int64_t>(k + 64) * sqr_stride_k];
                const float s3 = sqr_m[static_cast<int64_t>(k + 96) * sqr_stride_k];
                sq += (static_cast<double>(s0) + static_cast<double>(s1))
                    + (static_cast<double>(s2) + static_cast<double>(s3));
            }
        }
        for (; k < ks; k += 32) {
            if (lane_g < 6) {
                const float4 v = *reinterpret_cast<const float4*>(
                    mix_m + static_cast<int64_t>(k) * mix_stride_k + lane_g * 4);
                a0 += static_cast<double>(v.x);
                a1 += static_cast<double>(v.y);
                a2 += static_cast<double>(v.z);
                a3 += static_cast<double>(v.w);
            } else if (lane_g == 6) {
                sq += static_cast<double>(sqr_m[static_cast<int64_t>(k) * sqr_stride_k]);
            }
        }

        // Intra-warp reduction across the 4 groups of 8 threads (xor 16, xor 8)
        a0 += shfl_xor_f64(0xFFFFFFFFu, a0, 16);
        a0 += shfl_xor_f64(0xFFFFFFFFu, a0, 8);
        a1 += shfl_xor_f64(0xFFFFFFFFu, a1, 16);
        a1 += shfl_xor_f64(0xFFFFFFFFu, a1, 8);
        a2 += shfl_xor_f64(0xFFFFFFFFu, a2, 16);
        a2 += shfl_xor_f64(0xFFFFFFFFu, a2, 8);
        a3 += shfl_xor_f64(0xFFFFFFFFu, a3, 16);
        a3 += shfl_xor_f64(0xFFFFFFFFu, a3, 8);
        sq += shfl_xor_f64(0xFFFFFFFFu, sq, 16);
        sq += shfl_xor_f64(0xFFFFFFFFu, sq, 8);

        if (lane < 6) {
            smem.warp_mix[warp_id][lane * 4 + 0] = a0;
            smem.warp_mix[warp_id][lane * 4 + 1] = a1;
            smem.warp_mix[warp_id][lane * 4 + 2] = a2;
            smem.warp_mix[warp_id][lane * 4 + 3] = a3;
        } else if (lane == 6) {
            smem.warp_sq[warp_id] = sq;
        }
    }
    __syncthreads();

    if (tid < 32) {
        const int lane = tid;
        if (lane < 24) {
            double s = (smem.warp_mix[0][lane] + smem.warp_mix[1][lane])
                     + (smem.warp_mix[2][lane] + smem.warp_mix[3][lane])
                     + (smem.warp_mix[4][lane] + smem.warp_mix[5][lane])
                     + (smem.warp_mix[6][lane] + smem.warp_mix[7][lane]);
            smem.totals[lane] = static_cast<float>(s);
        }
        double sq_all = (smem.warp_sq[0] + smem.warp_sq[1])
                      + (smem.warp_sq[2] + smem.warp_sq[3])
                      + (smem.warp_sq[4] + smem.warp_sq[5])
                      + (smem.warp_sq[6] + smem.warp_sq[7]);
        __syncwarp();

        warp_finish_coeffs(
            lane, smem.totals, smem.comb, scale_ptr, base_ptr,
            post_ptr + static_cast<int64_t>(m) * post_stride_m,
            comb_ptr + static_cast<int64_t>(m) * comb_stride_m,
            pre_ptr + static_cast<int64_t>(m) * pre_stride_m,
            sq_all, hidden, rms_eps, hc_eps, post_mult, sink_repeat);
    }
}

// ---------------------------------------------------------------------------
// Device body: 1-warp-per-token coefficient reduction + Sinkhorn (zero CTA sync!)
// ---------------------------------------------------------------------------
struct CoeffWarpSmem {
    float totals[8][24];
    float comb[8][16];
};

__device__ __forceinline__ void warp_run_coeffs(
    int warp_id,
    int lane,
    int m,
    CoeffWarpSmem& smem,
    const float* __restrict__ mix_ptr,
    int64_t mix_stride_k,
    int64_t mix_stride_m,
    const float* __restrict__ sqr_ptr,
    int64_t sqr_stride_k,
    int64_t sqr_stride_m,
    const float* __restrict__ scale_ptr,
    const float* __restrict__ base_ptr,
    float* __restrict__ post_ptr,
    int64_t post_stride_m,
    float* __restrict__ comb_ptr,
    int64_t comb_stride_m,
    float* __restrict__ pre_ptr,
    int64_t pre_stride_m,
    int ks,
    int hidden,
    double rms_eps,
    float hc_eps,
    float post_mult,
    int sink_repeat) {
    const int g = lane >> 3;       // 0..3
    const int lane_g = lane & 7;   // 0..5: float4 mix, 6: sqr, 7: idle

    const float* mix_m = mix_ptr + static_cast<int64_t>(m) * mix_stride_m;
    const float* sqr_m = sqr_ptr + static_cast<int64_t>(m) * sqr_stride_m;

    double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
    double sq = 0.0;

    for (int k = g; k < ks; k += 4) {
        if (lane_g < 6) {
            const float4 v = *reinterpret_cast<const float4*>(
                mix_m + static_cast<int64_t>(k) * mix_stride_k + lane_g * 4);
            a0 += static_cast<double>(v.x);
            a1 += static_cast<double>(v.y);
            a2 += static_cast<double>(v.z);
            a3 += static_cast<double>(v.w);
        } else if (lane_g == 6) {
            sq += static_cast<double>(sqr_m[static_cast<int64_t>(k) * sqr_stride_k]);
        }
    }

    a0 += shfl_xor_f64(0xFFFFFFFFu, a0, 16);
    a0 += shfl_xor_f64(0xFFFFFFFFu, a0, 8);
    a1 += shfl_xor_f64(0xFFFFFFFFu, a1, 16);
    a1 += shfl_xor_f64(0xFFFFFFFFu, a1, 8);
    a2 += shfl_xor_f64(0xFFFFFFFFu, a2, 16);
    a2 += shfl_xor_f64(0xFFFFFFFFu, a2, 8);
    a3 += shfl_xor_f64(0xFFFFFFFFu, a3, 16);
    a3 += shfl_xor_f64(0xFFFFFFFFu, a3, 8);
    sq += shfl_xor_f64(0xFFFFFFFFu, sq, 16);
    sq += shfl_xor_f64(0xFFFFFFFFu, sq, 8);

    if (lane < 6) {
        smem.totals[warp_id][lane * 4 + 0] = static_cast<float>(a0);
        smem.totals[warp_id][lane * 4 + 1] = static_cast<float>(a1);
        smem.totals[warp_id][lane * 4 + 2] = static_cast<float>(a2);
        smem.totals[warp_id][lane * 4 + 3] = static_cast<float>(a3);
    }
    const double sq_all = shfl_sync_f64(0xFFFFFFFFu, sq, 6);
    __syncwarp();

    warp_finish_coeffs(
        lane, smem.totals[warp_id], smem.comb[warp_id], scale_ptr, base_ptr,
        post_ptr + static_cast<int64_t>(m) * post_stride_m,
        comb_ptr + static_cast<int64_t>(m) * comb_stride_m,
        pre_ptr + static_cast<int64_t>(m) * pre_stride_m,
        sq_all, hidden, rms_eps, hc_eps, post_mult, sink_repeat);
}

// ---------------------------------------------------------------------------
// Device body: Register-resident collapse + RMSNorm for fixed BLOCK * VECS * 8 == HIDDEN
// ---------------------------------------------------------------------------
template <int BLOCK, int VECS, bool HAS_PRE_IN, bool HAS_NORM>
__device__ __forceinline__ void cta_run_layer_input_fixed(
    int tid,
    int m,
    float* __restrict__ smem_sq,
    const __nv_bfloat16* __restrict__ rc_ptr,
    int64_t rc_stride_m,
    int64_t rc_stride_s,
    const float* __restrict__ pre_in_ptr,
    int64_t pre_in_stride_m,
    const __nv_bfloat16* __restrict__ nw_ptr,
    __nv_bfloat16* __restrict__ li_ptr,
    int64_t li_stride_m,
    float norm_eps) {
    constexpr int HIDDEN = BLOCK * VECS * 8;
    constexpr int N_WARPS = BLOCK / 32;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float w0 = 1.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    if constexpr (HAS_PRE_IN) {
        const float4 wp = *reinterpret_cast<const float4*>(
            pre_in_ptr + static_cast<int64_t>(m) * pre_in_stride_m);
        w0 = wp.x; w1 = wp.y; w2 = wp.z; w3 = wp.w;
    }

    const __nv_bfloat16* rc_m = rc_ptr + static_cast<int64_t>(m) * rc_stride_m;
    __nv_bfloat16* li_m = li_ptr + static_cast<int64_t>(m) * li_stride_m;

    // Issue ALL global loads upfront before arithmetic (maximum MLP!)
    uint4 r0[VECS], r1[VECS], r2[VECS], r3[VECS], nw_v[VECS];
    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
        const int h_off = (v * BLOCK + tid) * 8;
        r0[v] = *reinterpret_cast<const uint4*>(rc_m + h_off);
        if constexpr (HAS_PRE_IN) {
            r1[v] = *reinterpret_cast<const uint4*>(rc_m + rc_stride_s + h_off);
            r2[v] = *reinterpret_cast<const uint4*>(rc_m + 2 * rc_stride_s + h_off);
            r3[v] = *reinterpret_cast<const uint4*>(rc_m + 3 * rc_stride_s + h_off);
        }
        if constexpr (HAS_NORM) {
            nw_v[v] = *reinterpret_cast<const uint4*>(nw_ptr + h_off);
        }
    }

    uint4 ob_v[VECS];
    float local_sq = 0.0f;

    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
        if constexpr (HAS_PRE_IN) {
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0[v]);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1[v]);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&r2[v]);
            const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&r3[v]);
            __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&ob_v[v]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f0 = __bfloat1622float2(p0[i]);
                const float2 f1 = __bfloat1622float2(p1[i]);
                const float2 f2 = __bfloat1622float2(p2[i]);
                const float2 f3 = __bfloat1622float2(p3[i]);
                const float px = ((f0.x * w0 + f1.x * w1) + f2.x * w2) + f3.x * w3;
                const float py = ((f0.y * w0 + f1.y * w1) + f2.y * w2) + f3.y * w3;
                const __nv_bfloat16 bx = __float2bfloat16_rn(px);
                const __nv_bfloat16 by = __float2bfloat16_rn(py);
                po[i] = __halves2bfloat162(bx, by);
                if constexpr (HAS_NORM) {
                    const float ox = __bfloat162float(bx);
                    const float oy = __bfloat162float(by);
                    local_sq = fmaf(ox, ox, local_sq);
                    local_sq = fmaf(oy, oy, local_sq);
                }
            }
        } else {
            ob_v[v] = r0[v];
            if constexpr (HAS_NORM) {
                const __nv_bfloat162* po = reinterpret_cast<const __nv_bfloat162*>(&ob_v[v]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 o = __bfloat1622float2(po[i]);
                    local_sq = fmaf(o.x, o.x, local_sq);
                    local_sq = fmaf(o.y, o.y, local_sq);
                }
            }
        }
    }

    if constexpr (!HAS_NORM) {
        #pragma unroll
        for (int v = 0; v < VECS; ++v) {
            const int h_off = (v * BLOCK + tid) * 8;
            *reinterpret_cast<uint4*>(li_m + h_off) = ob_v[v];
        }
        return;
    }

    // Single-barrier CTA reduction of local_sq
    local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, 16);
    local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, 8);
    local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, 4);
    local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, 2);
    local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, 1);
    if (lane == 0) {
        smem_sq[warp_id] = local_sq;
    }
    __syncthreads();

    // Every warp sums all N_WARPS partials locally -> ZERO second __syncthreads()!
    float total_sq = (lane < N_WARPS) ? smem_sq[lane] : 0.0f;
    total_sq += __shfl_xor_sync(0xFFFFFFFFu, total_sq, 16);
    total_sq += __shfl_xor_sync(0xFFFFFFFFu, total_sq, 8);
    total_sq += __shfl_xor_sync(0xFFFFFFFFu, total_sq, 4);
    total_sq += __shfl_xor_sync(0xFFFFFFFFu, total_sq, 2);
    total_sq += __shfl_xor_sync(0xFFFFFFFFu, total_sq, 1);

    const float ms = __fdiv_rn(total_sq, static_cast<float>(HIDDEN));
    const float rn = __fdiv_rn(1.0f, __fsqrt_rn(ms + norm_eps));

    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
        const __nv_bfloat162* po = reinterpret_cast<const __nv_bfloat162*>(&ob_v[v]);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&nw_v[v]);
        uint4 out_v;
        __nv_bfloat162* pout = reinterpret_cast<__nv_bfloat162*>(&out_v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 o = __bfloat1622float2(po[i]);
            const float2 w = __bfloat1622float2(pw[i]);
            pout[i] = __halves2bfloat162(
                __float2bfloat16_rn(w.x * (o.x * rn)),
                __float2bfloat16_rn(w.y * (o.y * rn)));
        }
        const int h_off = (v * BLOCK + tid) * 8;
        *reinterpret_cast<uint4*>(li_m + h_off) = out_v;
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: PART=1 Coefficients (1 CTA of 256 threads per token; M<=64 or KS>32)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) mhc_finish_coeff_cta_kernel(
    const float* __restrict__ mix_ptr,
    int64_t mix_stride_k,
    int64_t mix_stride_m,
    const float* __restrict__ sqr_ptr,
    int64_t sqr_stride_k,
    int64_t sqr_stride_m,
    const float* __restrict__ scale_ptr,
    const float* __restrict__ base_ptr,
    float* __restrict__ post_ptr,
    int64_t post_stride_m,
    float* __restrict__ comb_ptr,
    int64_t comb_stride_m,
    float* __restrict__ pre_ptr,
    int64_t pre_stride_m,
    int ks,
    int hidden,
    double rms_eps,
    float hc_eps,
    float post_mult,
    int sink_repeat) {
    __shared__ CoeffCtaSmem smem;
    cta_run_coeffs_256(
        threadIdx.x, blockIdx.x, smem,
        mix_ptr, mix_stride_k, mix_stride_m,
        sqr_ptr, sqr_stride_k, sqr_stride_m,
        scale_ptr, base_ptr,
        post_ptr, post_stride_m, comb_ptr, comb_stride_m, pre_ptr, pre_stride_m,
        ks, hidden, rms_eps, hc_eps, post_mult, sink_repeat);
}

// ---------------------------------------------------------------------------
// Kernel 2: PART=1 Coefficients (8 tokens per 256-thread CTA; M>64 && KS<=32)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) mhc_finish_coeff_warp_kernel(
    const float* __restrict__ mix_ptr,
    int64_t mix_stride_k,
    int64_t mix_stride_m,
    const float* __restrict__ sqr_ptr,
    int64_t sqr_stride_k,
    int64_t sqr_stride_m,
    const float* __restrict__ scale_ptr,
    const float* __restrict__ base_ptr,
    float* __restrict__ post_ptr,
    int64_t post_stride_m,
    float* __restrict__ comb_ptr,
    int64_t comb_stride_m,
    float* __restrict__ pre_ptr,
    int64_t pre_stride_m,
    int M,
    int ks,
    int hidden,
    double rms_eps,
    float hc_eps,
    float post_mult,
    int sink_repeat) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * 8 + warp_id;
    if (m >= M) return;
    __shared__ CoeffWarpSmem smem;
    warp_run_coeffs(
        warp_id, lane, m, smem,
        mix_ptr, mix_stride_k, mix_stride_m,
        sqr_ptr, sqr_stride_k, sqr_stride_m,
        scale_ptr, base_ptr,
        post_ptr, post_stride_m, comb_ptr, comb_stride_m, pre_ptr, pre_stride_m,
        ks, hidden, rms_eps, hc_eps, post_mult, sink_repeat);
}

// ---------------------------------------------------------------------------
// Kernel 3: PART=2 Layer Input (fixed BLOCK * VECS * 8 == HIDDEN)
// ---------------------------------------------------------------------------
template <int BLOCK, int VECS, bool HAS_PRE_IN, bool HAS_NORM>
__global__ void __launch_bounds__(BLOCK, 2) mhc_finish_li_fixed_kernel(
    const __nv_bfloat16* __restrict__ rc_ptr,
    int64_t rc_stride_m,
    int64_t rc_stride_s,
    const float* __restrict__ pre_in_ptr,
    int64_t pre_in_stride_m,
    const __nv_bfloat16* __restrict__ nw_ptr,
    __nv_bfloat16* __restrict__ li_ptr,
    int64_t li_stride_m,
    float norm_eps) {
    __shared__ float smem_sq[BLOCK / 32];
    cta_run_layer_input_fixed<BLOCK, VECS, HAS_PRE_IN, HAS_NORM>(
        threadIdx.x, blockIdx.x, smem_sq,
        rc_ptr, rc_stride_m, rc_stride_s,
        pre_in_ptr, pre_in_stride_m, nw_ptr,
        li_ptr, li_stride_m, norm_eps);
}

// ---------------------------------------------------------------------------
// Kernel 4: PART=0 Fused Both (2D grid (M, 2) for decode/large-KS, or
//           1D grid (cdiv(M,8) + M) for prefill small-KS!)
// ---------------------------------------------------------------------------
template <int BLOCK, int VECS, bool HAS_PRE_IN, bool HAS_NORM, bool PREFILL_1D>
__global__ void __launch_bounds__(BLOCK, 2) mhc_finish_both_fixed_kernel(
    const float* __restrict__ mix_ptr,
    int64_t mix_stride_k,
    int64_t mix_stride_m,
    const float* __restrict__ sqr_ptr,
    int64_t sqr_stride_k,
    int64_t sqr_stride_m,
    const float* __restrict__ scale_ptr,
    const float* __restrict__ base_ptr,
    const __nv_bfloat16* __restrict__ rc_ptr,
    int64_t rc_stride_m,
    int64_t rc_stride_s,
    const float* __restrict__ pre_in_ptr,
    int64_t pre_in_stride_m,
    const __nv_bfloat16* __restrict__ nw_ptr,
    float* __restrict__ post_ptr,
    int64_t post_stride_m,
    float* __restrict__ comb_ptr,
    int64_t comb_stride_m,
    float* __restrict__ pre_ptr,
    int64_t pre_stride_m,
    __nv_bfloat16* __restrict__ li_ptr,
    int64_t li_stride_m,
    int M,
    int coeff_ctas,
    int ks,
    double rms_eps,
    float hc_eps,
    float post_mult,
    float norm_eps,
    int sink_repeat) {
    constexpr int HIDDEN = BLOCK * VECS * 8;
    __shared__ union {
        CoeffCtaSmem cta_c;
        CoeffWarpSmem warp_c;
        float li_sq[BLOCK / 32];
    } smem;

    if constexpr (PREFILL_1D) {
        if (blockIdx.x < static_cast<unsigned int>(coeff_ctas)) {
            if (threadIdx.x >= 256) return;
            const int warp_id = threadIdx.x >> 5;
            const int lane = threadIdx.x & 31;
            const int m = static_cast<int>(blockIdx.x) * 8 + warp_id;
            if (m >= M) return;
            warp_run_coeffs(
                warp_id, lane, m, smem.warp_c,
                mix_ptr, mix_stride_k, mix_stride_m,
                sqr_ptr, sqr_stride_k, sqr_stride_m,
                scale_ptr, base_ptr,
                post_ptr, post_stride_m, comb_ptr, comb_stride_m, pre_ptr, pre_stride_m,
                ks, HIDDEN, rms_eps, hc_eps, post_mult, sink_repeat);
        } else {
            const int m = static_cast<int>(blockIdx.x) - coeff_ctas;
            cta_run_layer_input_fixed<BLOCK, VECS, HAS_PRE_IN, HAS_NORM>(
                threadIdx.x, m, smem.li_sq,
                rc_ptr, rc_stride_m, rc_stride_s,
                pre_in_ptr, pre_in_stride_m, nw_ptr,
                li_ptr, li_stride_m, norm_eps);
        }
    } else {
        if (blockIdx.y == 0) {
            cta_run_coeffs_256(
                threadIdx.x, blockIdx.x, smem.cta_c,
                mix_ptr, mix_stride_k, mix_stride_m,
                sqr_ptr, sqr_stride_k, sqr_stride_m,
                scale_ptr, base_ptr,
                post_ptr, post_stride_m, comb_ptr, comb_stride_m, pre_ptr, pre_stride_m,
                ks, HIDDEN, rms_eps, hc_eps, post_mult, sink_repeat);
        } else {
            cta_run_layer_input_fixed<BLOCK, VECS, HAS_PRE_IN, HAS_NORM>(
                threadIdx.x, blockIdx.x, smem.li_sq,
                rc_ptr, rc_stride_m, rc_stride_s,
                pre_in_ptr, pre_in_stride_m, nw_ptr,
                li_ptr, li_stride_m, norm_eps);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: Generic Layer Input for arbitrary HIDDEN % 8 == 0
// ---------------------------------------------------------------------------
template <bool HAS_PRE_IN, bool HAS_NORM>
__global__ void __launch_bounds__(256, 4) mhc_finish_li_generic_kernel(
    const __nv_bfloat16* __restrict__ rc_ptr,
    int64_t rc_stride_m,
    int64_t rc_stride_s,
    const float* __restrict__ pre_in_ptr,
    int64_t pre_in_stride_m,
    const __nv_bfloat16* __restrict__ nw_ptr,
    __nv_bfloat16* __restrict__ li_ptr,
    int64_t li_stride_m,
    int hidden,
    float norm_eps) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m = blockIdx.x;

    float w0 = 1.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    if constexpr (HAS_PRE_IN) {
        const float4 wp = *reinterpret_cast<const float4*>(
            pre_in_ptr + static_cast<int64_t>(m) * pre_in_stride_m);
        w0 = wp.x; w1 = wp.y; w2 = wp.z; w3 = wp.w;
    }

    const __nv_bfloat16* rc_m = rc_ptr + static_cast<int64_t>(m) * rc_stride_m;
    __nv_bfloat16* li_m = li_ptr + static_cast<int64_t>(m) * li_stride_m;

    auto collapse8 = [&](int h_off) -> uint4 {
        const uint4 r0 = *reinterpret_cast<const uint4*>(rc_m + h_off);
        if constexpr (!HAS_PRE_IN) {
            return r0;
        }
        const uint4 r1 = *reinterpret_cast<const uint4*>(rc_m + rc_stride_s + h_off);
        const uint4 r2 = *reinterpret_cast<const uint4*>(rc_m + 2 * rc_stride_s + h_off);
        const uint4 r3 = *reinterpret_cast<const uint4*>(rc_m + 3 * rc_stride_s + h_off);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
        const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&r3);
        uint4 ob;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&ob);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f0 = __bfloat1622float2(p0[i]);
            const float2 f1 = __bfloat1622float2(p1[i]);
            const float2 f2 = __bfloat1622float2(p2[i]);
            const float2 f3 = __bfloat1622float2(p3[i]);
            const float px = ((f0.x * w0 + f1.x * w1) + f2.x * w2) + f3.x * w3;
            const float py = ((f0.y * w0 + f1.y * w1) + f2.y * w2) + f3.y * w3;
            po[i] = __halves2bfloat162(__float2bfloat16_rn(px), __float2bfloat16_rn(py));
        }
        return ob;
    };

    if constexpr (!HAS_NORM) {
        for (int h = tid * 8; h < hidden; h += 256 * 8) {
            *reinterpret_cast<uint4*>(li_m + h) = collapse8(h);
        }
        return;
    }

    float local_sq = 0.0f;
    for (int h = tid * 8; h < hidden; h += 256 * 8) {
        uint4 ob = collapse8(h);
        const __nv_bfloat162* po = reinterpret_cast<const __nv_bfloat162*>(&ob);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 o = __bfloat1622float2(po[i]);
            local_sq = fmaf(o.x, o.x, local_sq);
            local_sq = fmaf(o.y, o.y, local_sq);
        }
    }

    __shared__ float smem_sq[8];
    local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, 16);
    local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, 8);
    local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, 4);
    local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, 2);
    local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, 1);
    if (lane == 0) smem_sq[warp_id] = local_sq;
    __syncthreads();

    float total_sq = (lane < 8) ? smem_sq[lane] : 0.0f;
    total_sq += __shfl_xor_sync(0xFFFFFFFFu, total_sq, 16);
    total_sq += __shfl_xor_sync(0xFFFFFFFFu, total_sq, 8);
    total_sq += __shfl_xor_sync(0xFFFFFFFFu, total_sq, 4);
    total_sq += __shfl_xor_sync(0xFFFFFFFFu, total_sq, 2);
    total_sq += __shfl_xor_sync(0xFFFFFFFFu, total_sq, 1);

    const float ms = __fdiv_rn(total_sq, static_cast<float>(hidden));
    const float rn = __fdiv_rn(1.0f, __fsqrt_rn(ms + norm_eps));

    for (int h = tid * 8; h < hidden; h += 256 * 8) {
        uint4 ob = collapse8(h);
        uint4 nw_v = *reinterpret_cast<const uint4*>(nw_ptr + h);
        const __nv_bfloat162* po = reinterpret_cast<const __nv_bfloat162*>(&ob);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&nw_v);
        uint4 out_v;
        __nv_bfloat162* pout = reinterpret_cast<__nv_bfloat162*>(&out_v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 o = __bfloat1622float2(po[i]);
            const float2 w = __bfloat1622float2(pw[i]);
            pout[i] = __halves2bfloat162(
                __float2bfloat16_rn(w.x * (o.x * rn)),
                __float2bfloat16_rn(w.y * (o.y * rn)));
        }
        *reinterpret_cast<uint4*>(li_m + h) = out_v;
    }
}

}  // namespace

void mhc_finish_v2_fp32_cuda(
    torch::Tensor mix,
    torch::Tensor sqr,
    torch::Tensor hc_scale,
    torch::Tensor hc_base,
    torch::Tensor rc,
    torch::Tensor pre_in,
    torch::Tensor nw,
    torch::Tensor post,
    torch::Tensor comb,
    torch::Tensor next_pre,
    torch::Tensor layer_input,
    double rms_eps,
    double hc_eps,
    double hc_post_mult_value,
    double norm_eps,
    int64_t sinkhorn_repeat,
    bool has_pre_in,
    bool has_norm,
    int64_t part) {
    const int ks = static_cast<int>(mix.size(0));
    const int M = static_cast<int>(mix.size(1));
    const int hidden = static_cast<int>(rc.size(2));
    if (M == 0) return;

    TORCH_CHECK(mix.is_cuda() && mix.scalar_type() == torch::kFloat32);
    TORCH_CHECK(sqr.is_cuda() && sqr.scalar_type() == torch::kFloat32);
    TORCH_CHECK(hc_scale.is_cuda() && hc_scale.scalar_type() == torch::kFloat32 && hc_scale.is_contiguous());
    TORCH_CHECK(hc_base.is_cuda() && hc_base.scalar_type() == torch::kFloat32 && hc_base.is_contiguous());
    TORCH_CHECK(rc.is_cuda() && rc.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(rc.size(1) == 4 && mix.size(2) == 24 && (hidden % 8 == 0));
    TORCH_CHECK(part == 0 || part == 1 || part == 2, "part must be 0, 1, or 2");
    TORCH_CHECK(sinkhorn_repeat >= 1, "sinkhorn_repeat must be >= 1");

    const int64_t mix_stride_k = mix.stride(0);
    const int64_t mix_stride_m = mix.stride(1);
    const int64_t sqr_stride_k = sqr.stride(0);
    const int64_t sqr_stride_m = sqr.stride(1);
    const int64_t rc_stride_m = rc.stride(0);
    const int64_t rc_stride_s = rc.stride(1);
    const int64_t li_stride_m = layer_input.stride(0);
    const int64_t pre_in_stride_m = has_pre_in ? pre_in.stride(0) : 4;
    const int64_t post_stride_m = post.stride(0);
    const int64_t comb_stride_m = comb.stride(0);
    const int64_t pre_stride_m = next_pre.stride(0);

    const float* mix_p = mix.data_ptr<float>();
    const float* sqr_p = sqr.data_ptr<float>();
    const float* scale_p = hc_scale.data_ptr<float>();
    const float* base_p = hc_base.data_ptr<float>();
    const __nv_bfloat16* rc_p = reinterpret_cast<const __nv_bfloat16*>(rc.data_ptr());
    const float* pre_in_p = has_pre_in ? pre_in.data_ptr<float>() : nullptr;
    const __nv_bfloat16* nw_p = has_norm ? reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()) : nullptr;
    float* post_p = post.data_ptr<float>();
    float* comb_p = comb.data_ptr<float>();
    float* next_pre_p = next_pre.data_ptr<float>();
    __nv_bfloat16* li_p = reinterpret_cast<__nv_bfloat16*>(layer_input.data_ptr());

    const float hc_eps_f = static_cast<float>(hc_eps);
    const float post_mult_f = static_cast<float>(hc_post_mult_value);
    const float norm_eps_f = static_cast<float>(norm_eps);
    const int sink = static_cast<int>(sinkhorn_repeat);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto dispatch_li_flags = [&](auto fn) {
        if (has_pre_in && has_norm) {
            fn(std::true_type{}, std::true_type{});
        } else if (has_pre_in && !has_norm) {
            fn(std::true_type{}, std::false_type{});
        } else if (!has_pre_in && has_norm) {
            fn(std::false_type{}, std::true_type{});
        } else {
            fn(std::false_type{}, std::false_type{});
        }
    };

    if (part == 1) {
        if (M > 64 && ks <= 32) {
            dim3 grid((M + 7) / 8);
            dim3 block(256);
            mhc_finish_coeff_warp_kernel<<<grid, block, 0, stream>>>(
                mix_p, mix_stride_k, mix_stride_m, sqr_p, sqr_stride_k, sqr_stride_m,
                scale_p, base_p, post_p, post_stride_m, comb_p, comb_stride_m,
                next_pre_p, pre_stride_m, M, ks, hidden,
                rms_eps, hc_eps_f, post_mult_f, sink);
        } else {
            dim3 grid(M);
            dim3 block(256);
            mhc_finish_coeff_cta_kernel<<<grid, block, 0, stream>>>(
                mix_p, mix_stride_k, mix_stride_m, sqr_p, sqr_stride_k, sqr_stride_m,
                scale_p, base_p, post_p, post_stride_m, comb_p, comb_stride_m,
                next_pre_p, pre_stride_m, ks, hidden,
                rms_eps, hc_eps_f, post_mult_f, sink);
        }
    } else if (part == 2) {
        dispatch_li_flags([&](auto hp, auto hn) {
            constexpr bool HP = decltype(hp)::value;
            constexpr bool HN = decltype(hn)::value;
            if (hidden == 5120) {
                if (M <= 32) {
                    mhc_finish_li_fixed_kernel<640, 1, HP, HN><<<M, 640, 0, stream>>>(
                        rc_p, rc_stride_m, rc_stride_s, pre_in_p, pre_in_stride_m,
                        nw_p, li_p, li_stride_m, norm_eps_f);
                } else {
                    mhc_finish_li_fixed_kernel<320, 2, HP, HN><<<M, 320, 0, stream>>>(
                        rc_p, rc_stride_m, rc_stride_s, pre_in_p, pre_in_stride_m,
                        nw_p, li_p, li_stride_m, norm_eps_f);
                }
            } else if (hidden == 4096) {
                if (M <= 32) {
                    mhc_finish_li_fixed_kernel<512, 1, HP, HN><<<M, 512, 0, stream>>>(
                        rc_p, rc_stride_m, rc_stride_s, pre_in_p, pre_in_stride_m,
                        nw_p, li_p, li_stride_m, norm_eps_f);
                } else {
                    mhc_finish_li_fixed_kernel<256, 2, HP, HN><<<M, 256, 0, stream>>>(
                        rc_p, rc_stride_m, rc_stride_s, pre_in_p, pre_in_stride_m,
                        nw_p, li_p, li_stride_m, norm_eps_f);
                }
            } else {
                mhc_finish_li_generic_kernel<HP, HN><<<M, 256, 0, stream>>>(
                    rc_p, rc_stride_m, rc_stride_s, pre_in_p, pre_in_stride_m,
                    nw_p, li_p, li_stride_m, hidden, norm_eps_f);
            }
        });
    } else {
        // part == 0: fused single-launch both coefficients + layer_input
        const bool prefill_1d = (M > 64 && ks <= 32);
        const int coeff_ctas = (M + 7) / 8;
        if (hidden == 5120) {
            dispatch_li_flags([&](auto hp, auto hn) {
                constexpr bool HP = decltype(hp)::value;
                constexpr bool HN = decltype(hn)::value;
                if (prefill_1d) {
                    dim3 grid(coeff_ctas + M);
                    mhc_finish_both_fixed_kernel<320, 2, HP, HN, true><<<grid, 320, 0, stream>>>(
                        mix_p, mix_stride_k, mix_stride_m, sqr_p, sqr_stride_k, sqr_stride_m,
                        scale_p, base_p, rc_p, rc_stride_m, rc_stride_s,
                        pre_in_p, pre_in_stride_m, nw_p,
                        post_p, post_stride_m, comb_p, comb_stride_m, next_pre_p, pre_stride_m,
                        li_p, li_stride_m, M, coeff_ctas, ks,
                        rms_eps, hc_eps_f, post_mult_f, norm_eps_f, sink);
                } else {
                    dim3 grid(M, 2);
                    mhc_finish_both_fixed_kernel<320, 2, HP, HN, false><<<grid, 320, 0, stream>>>(
                        mix_p, mix_stride_k, mix_stride_m, sqr_p, sqr_stride_k, sqr_stride_m,
                        scale_p, base_p, rc_p, rc_stride_m, rc_stride_s,
                        pre_in_p, pre_in_stride_m, nw_p,
                        post_p, post_stride_m, comb_p, comb_stride_m, next_pre_p, pre_stride_m,
                        li_p, li_stride_m, M, coeff_ctas, ks,
                        rms_eps, hc_eps_f, post_mult_f, norm_eps_f, sink);
                }
            });
        } else if (hidden == 4096) {
            dispatch_li_flags([&](auto hp, auto hn) {
                constexpr bool HP = decltype(hp)::value;
                constexpr bool HN = decltype(hn)::value;
                if (prefill_1d) {
                    dim3 grid(coeff_ctas + M);
                    mhc_finish_both_fixed_kernel<256, 2, HP, HN, true><<<grid, 256, 0, stream>>>(
                        mix_p, mix_stride_k, mix_stride_m, sqr_p, sqr_stride_k, sqr_stride_m,
                        scale_p, base_p, rc_p, rc_stride_m, rc_stride_s,
                        pre_in_p, pre_in_stride_m, nw_p,
                        post_p, post_stride_m, comb_p, comb_stride_m, next_pre_p, pre_stride_m,
                        li_p, li_stride_m, M, coeff_ctas, ks,
                        rms_eps, hc_eps_f, post_mult_f, norm_eps_f, sink);
                } else {
                    dim3 grid(M, 2);
                    mhc_finish_both_fixed_kernel<256, 2, HP, HN, false><<<grid, 256, 0, stream>>>(
                        mix_p, mix_stride_k, mix_stride_m, sqr_p, sqr_stride_k, sqr_stride_m,
                        scale_p, base_p, rc_p, rc_stride_m, rc_stride_s,
                        pre_in_p, pre_in_stride_m, nw_p,
                        post_p, post_stride_m, comb_p, comb_stride_m, next_pre_p, pre_stride_m,
                        li_p, li_stride_m, M, coeff_ctas, ks,
                        rms_eps, hc_eps_f, post_mult_f, norm_eps_f, sink);
                }
            });
        } else {
            // Generic hidden: launch coeff + generic li back-to-back on same stream
            if (prefill_1d) {
                mhc_finish_coeff_warp_kernel<<<coeff_ctas, 256, 0, stream>>>(
                    mix_p, mix_stride_k, mix_stride_m, sqr_p, sqr_stride_k, sqr_stride_m,
                    scale_p, base_p, post_p, post_stride_m, comb_p, comb_stride_m,
                    next_pre_p, pre_stride_m, M, ks, hidden,
                    rms_eps, hc_eps_f, post_mult_f, sink);
            } else {
                mhc_finish_coeff_cta_kernel<<<M, 256, 0, stream>>>(
                    mix_p, mix_stride_k, mix_stride_m, sqr_p, sqr_stride_k, sqr_stride_m,
                    scale_p, base_p, post_p, post_stride_m, comb_p, comb_stride_m,
                    next_pre_p, pre_stride_m, ks, hidden,
                    rms_eps, hc_eps_f, post_mult_f, sink);
            }
            dispatch_li_flags([&](auto hp, auto hn) {
                mhc_finish_li_generic_kernel<decltype(hp)::value, decltype(hn)::value>
                    <<<M, 256, 0, stream>>>(
                        rc_p, rc_stride_m, rc_stride_s, pre_in_p, pre_in_stride_m,
                        nw_p, li_p, li_stride_m, hidden, norm_eps_f);
            });
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace decops
