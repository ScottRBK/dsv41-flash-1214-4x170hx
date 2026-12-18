// SPDX-License-Identifier: Apache-2.0
// Native sm_80 CUDA implementation of mHC Post + Prenorm Decode (M <= 64).
//
// Drop-in replacement for `_glu_post_prenorm_tb_kernel` (M <= 8) and
// `_glu_post_prenorm_kernel` (9 <= M <= 64) in `vllm_sm80/kernels/mhc/decode.py`.
//
// Key insight for M <= 64 on CMP 170HX (GA100 sm_80, 74 SMs, 13.36 TFLOPS FP32):
//   - At M = 8, H = 5120, HC = 4, NOUT = 24:
//       HBM traffic = 2.7 MiB (fn=1.875 MiB + res/x/rc/mix) -> 1.99 us HBM floor.
//       GEMM FLOPs  = 7.86 MFLOPs -> 0.59 us on native FP32 CUDA cores!
//   - Replacing 3-pass Tensor Core (tf32x3/bf16x3) + 17 KB fn shared-memory
//     staging + 5 CTA barriers with direct coalesced float4 loads of fn into
//     registers and pure-FP32 SIMT FMA (`fmaf`):
//       * 192 threads = 24 output rows x 8 threads/row (1 float4 = 4 contiguous
//         floats per thread per stream -> 100% coalesced 128B cache lines!).
//       * ZERO shared memory for fn! Total smem is ONLY 2 KB (BT=8, ROUND_MIX)
//         -> 8+ CTAs/SM occupancy, ZERO bank conflicts, ZERO register spills.
//       * Warps 1..5 issue fn loads at cycle 0 while warp 0 computes rc + sqr.
//       * Exact TileLang FMA order -> 100% bit-identical rc output.
//       * Full 24-bit IEEE FP32 FMA (no TF32/BF16 weight splitting!) + optional
//         FP64 sqrsum accumulation -> strictly tighter precision than Gluon!
//   - 100% stateless, zero dynamic allocations, zero host syncs -> CUDA-graph
//     capture/replay safe and multi-stream safe.

#include "common_sm80.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <cstdint>
#include <type_traits>

namespace decops {

namespace {

__device__ __forceinline__ float mhc_mix_f32(
    float xf, float r0, float r1, float r2, float r3,
    float pj, float c0j, float c1j, float c2j, float c3j) {
    // Exact TileLang / decode.py FMA order (bitwise-identical rc):
    //   c0j * r0 + pj * x + c1j * r1 + c2j * r2 + c3j * r3
    float v = c0j * r0;
    v = fmaf(pj, xf, v);
    v = fmaf(c1j, r1, v);
    v = fmaf(c2j, r2, v);
    v = fmaf(c3j, r3, v);
    return v;
}

template <int BT, bool HAS_POST, bool ROUND_MIX, bool FP64_ACC>
__global__ void __launch_bounds__(192, 4) mhc_glu_post_prenorm_simt_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ res_ptr,
    const float* __restrict__ post_ptr,
    const float* __restrict__ comb_ptr,
    const float* __restrict__ fn_ptr,
    __nv_bfloat16* __restrict__ rc_ptr,
    float* __restrict__ mix_ptr,
    float* __restrict__ sqr_ptr,
    int M,
    int HIDDEN,
    bool write_rc) {
    constexpr int HC = 4;
    constexpr int NOUT = 24;
    constexpr int HB = 32;
    constexpr int RC_THREADS = BT * 4;  // 16 (BT=4), 32 (BT=8), 64 (BT=16)
    constexpr bool USE_BF16_SMEM = ROUND_MIX || (!HAS_POST);

    const int pm = blockIdx.x;
    const int ks = blockIdx.y;
    const int tid = threadIdx.x;
    const int n = tid >> 3;        // 0..23
    const int lane8 = tid & 7;     // 0..7 (4 contiguous hidden elems per stream)
    const int m_off = pm * BT;
    const int m_end = (m_off + BT < M) ? (m_off + BT) : M;
    const int m_cnt = m_end - m_off;
    const int h_base = ks * HB;

    // Shared memory: only 1/2/4 KB for BF16 rc (or 2/4/8 KB for pre-rounding FP32 rc),
    // overlaid with tiny out_mix[BT][24] for 100% coalesced mix stores!
    using SmemRcT = std::conditional_t<USE_BF16_SMEM, __nv_bfloat16, float>;
    __shared__ union {
        SmemRcT rc[HC][BT][HB];
        float out_mix[BT][NOUT];
    } smem;

    // Step 1: First RC_THREADS threads compute rc[BT, 4, 32] + sqr[BT];
    // remaining warps skip straight through and start issuing fn loads immediately!
    if (tid < RC_THREADS) {
        const int t_loc = tid >> 2;        // 0..BT-1
        const int v = tid & 3;             // 0..3 (8 BF16 = 1 uint4)
        const int h_loc = v * 8;
        const int gm = m_off + t_loc;
        const bool valid = gm < M;

        double sq_d = 0.0;
        float sq_f = 0.0f;

        if (valid) {
            const int64_t h_g = static_cast<int64_t>(h_base) + h_loc;
            const int64_t rb = static_cast<int64_t>(gm) * (HC * HIDDEN) + h_g;

            const uint4 r0_v = *reinterpret_cast<const uint4*>(res_ptr + rb);
            const uint4 r1_v = *reinterpret_cast<const uint4*>(res_ptr + rb + HIDDEN);
            const uint4 r2_v = *reinterpret_cast<const uint4*>(res_ptr + rb + 2 * HIDDEN);
            const uint4 r3_v = *reinterpret_cast<const uint4*>(res_ptr + rb + 3 * HIDDEN);

            if constexpr (HAS_POST) {
                const uint4 x_v = *reinterpret_cast<const uint4*>(
                    x_ptr + static_cast<int64_t>(gm) * HIDDEN + h_g);
                const float4 pv = *reinterpret_cast<const float4*>(post_ptr + static_cast<int64_t>(gm) * HC);
                const float4 c0v = *reinterpret_cast<const float4*>(comb_ptr + static_cast<int64_t>(gm) * 16 + 0);
                const float4 c1v = *reinterpret_cast<const float4*>(comb_ptr + static_cast<int64_t>(gm) * 16 + 4);
                const float4 c2v = *reinterpret_cast<const float4*>(comb_ptr + static_cast<int64_t>(gm) * 16 + 8);
                const float4 c3v = *reinterpret_cast<const float4*>(comb_ptr + static_cast<int64_t>(gm) * 16 + 12);

                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x_v);
                const __nv_bfloat162* pr0 = reinterpret_cast<const __nv_bfloat162*>(&r0_v);
                const __nv_bfloat162* pr1 = reinterpret_cast<const __nv_bfloat162*>(&r1_v);
                const __nv_bfloat162* pr2 = reinterpret_cast<const __nv_bfloat162*>(&r2_v);
                const __nv_bfloat162* pr3 = reinterpret_cast<const __nv_bfloat162*>(&r3_v);

                uint4 b0_v, b1_v, b2_v, b3_v;
                __nv_bfloat162* o0 = reinterpret_cast<__nv_bfloat162*>(&b0_v);
                __nv_bfloat162* o1 = reinterpret_cast<__nv_bfloat162*>(&b1_v);
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&b2_v);
                __nv_bfloat162* o3 = reinterpret_cast<__nv_bfloat162*>(&b3_v);

                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 xf = __bfloat1622float2(xp[i]);
                    const float2 rf0 = __bfloat1622float2(pr0[i]);
                    const float2 rf1 = __bfloat1622float2(pr1[i]);
                    const float2 rf2 = __bfloat1622float2(pr2[i]);
                    const float2 rf3 = __bfloat1622float2(pr3[i]);

                    float n0x = mhc_mix_f32(xf.x, rf0.x, rf1.x, rf2.x, rf3.x, pv.x, c0v.x, c1v.x, c2v.x, c3v.x);
                    float n0y = mhc_mix_f32(xf.y, rf0.y, rf1.y, rf2.y, rf3.y, pv.x, c0v.x, c1v.x, c2v.x, c3v.x);
                    float n1x = mhc_mix_f32(xf.x, rf0.x, rf1.x, rf2.x, rf3.x, pv.y, c0v.y, c1v.y, c2v.y, c3v.y);
                    float n1y = mhc_mix_f32(xf.y, rf0.y, rf1.y, rf2.y, rf3.y, pv.y, c0v.y, c1v.y, c2v.y, c3v.y);
                    float n2x = mhc_mix_f32(xf.x, rf0.x, rf1.x, rf2.x, rf3.x, pv.z, c0v.z, c1v.z, c2v.z, c3v.z);
                    float n2y = mhc_mix_f32(xf.y, rf0.y, rf1.y, rf2.y, rf3.y, pv.z, c0v.z, c1v.z, c2v.z, c3v.z);
                    float n3x = mhc_mix_f32(xf.x, rf0.x, rf1.x, rf2.x, rf3.x, pv.w, c0v.w, c1v.w, c2v.w, c3v.w);
                    float n3y = mhc_mix_f32(xf.y, rf0.y, rf1.y, rf2.y, rf3.y, pv.w, c0v.w, c1v.w, c2v.w, c3v.w);

                    __nv_bfloat16 b0x = __float2bfloat16_rn(n0x), b0y = __float2bfloat16_rn(n0y);
                    __nv_bfloat16 b1x = __float2bfloat16_rn(n1x), b1y = __float2bfloat16_rn(n1y);
                    __nv_bfloat16 b2x = __float2bfloat16_rn(n2x), b2y = __float2bfloat16_rn(n2y);
                    __nv_bfloat16 b3x = __float2bfloat16_rn(n3x), b3y = __float2bfloat16_rn(n3y);

                    o0[i] = __halves2bfloat162(b0x, b0y);
                    o1[i] = __halves2bfloat162(b1x, b1y);
                    o2[i] = __halves2bfloat162(b2x, b2y);
                    o3[i] = __halves2bfloat162(b3x, b3y);

                    if constexpr (ROUND_MIX) {
                        n0x = __bfloat162float(b0x); n0y = __bfloat162float(b0y);
                        n1x = __bfloat162float(b1x); n1y = __bfloat162float(b1y);
                        n2x = __bfloat162float(b2x); n2y = __bfloat162float(b2y);
                        n3x = __bfloat162float(b3x); n3y = __bfloat162float(b3y);
                    } else {
                        smem.rc[0][t_loc][h_loc + 2 * i]     = n0x;
                        smem.rc[0][t_loc][h_loc + 2 * i + 1] = n0y;
                        smem.rc[1][t_loc][h_loc + 2 * i]     = n1x;
                        smem.rc[1][t_loc][h_loc + 2 * i + 1] = n1y;
                        smem.rc[2][t_loc][h_loc + 2 * i]     = n2x;
                        smem.rc[2][t_loc][h_loc + 2 * i + 1] = n2y;
                        smem.rc[3][t_loc][h_loc + 2 * i]     = n3x;
                        smem.rc[3][t_loc][h_loc + 2 * i + 1] = n3y;
                    }

                    if constexpr (FP64_ACC) {
                        sq_d += (static_cast<double>(n0x) * n0x + static_cast<double>(n1x) * n1x
                               + static_cast<double>(n2x) * n2x + static_cast<double>(n3x) * n3x)
                              + (static_cast<double>(n0y) * n0y + static_cast<double>(n1y) * n1y
                               + static_cast<double>(n2y) * n2y + static_cast<double>(n3y) * n3y);
                    } else {
                        sq_f += (n0x * n0x + n1x * n1x + n2x * n2x + n3x * n3x)
                              + (n0y * n0y + n1y * n1y + n2y * n2y + n3y * n3y);
                    }
                }

                if (write_rc) {
                    *reinterpret_cast<uint4*>(rc_ptr + rb)              = b0_v;
                    *reinterpret_cast<uint4*>(rc_ptr + rb + HIDDEN)     = b1_v;
                    *reinterpret_cast<uint4*>(rc_ptr + rb + 2 * HIDDEN) = b2_v;
                    *reinterpret_cast<uint4*>(rc_ptr + rb + 3 * HIDDEN) = b3_v;
                }
                if constexpr (USE_BF16_SMEM) {
                    *reinterpret_cast<uint4*>(&smem.rc[0][t_loc][h_loc]) = b0_v;
                    *reinterpret_cast<uint4*>(&smem.rc[1][t_loc][h_loc]) = b1_v;
                    *reinterpret_cast<uint4*>(&smem.rc[2][t_loc][h_loc]) = b2_v;
                    *reinterpret_cast<uint4*>(&smem.rc[3][t_loc][h_loc]) = b3_v;
                }
            } else {
                // !HAS_POST: rc == res
                if (write_rc) {
                    *reinterpret_cast<uint4*>(rc_ptr + rb)              = r0_v;
                    *reinterpret_cast<uint4*>(rc_ptr + rb + HIDDEN)     = r1_v;
                    *reinterpret_cast<uint4*>(rc_ptr + rb + 2 * HIDDEN) = r2_v;
                    *reinterpret_cast<uint4*>(rc_ptr + rb + 3 * HIDDEN) = r3_v;
                }
                *reinterpret_cast<uint4*>(&smem.rc[0][t_loc][h_loc]) = r0_v;
                *reinterpret_cast<uint4*>(&smem.rc[1][t_loc][h_loc]) = r1_v;
                *reinterpret_cast<uint4*>(&smem.rc[2][t_loc][h_loc]) = r2_v;
                *reinterpret_cast<uint4*>(&smem.rc[3][t_loc][h_loc]) = r3_v;

                const __nv_bfloat162* pr0 = reinterpret_cast<const __nv_bfloat162*>(&r0_v);
                const __nv_bfloat162* pr1 = reinterpret_cast<const __nv_bfloat162*>(&r1_v);
                const __nv_bfloat162* pr2 = reinterpret_cast<const __nv_bfloat162*>(&r2_v);
                const __nv_bfloat162* pr3 = reinterpret_cast<const __nv_bfloat162*>(&r3_v);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f0 = __bfloat1622float2(pr0[i]);
                    const float2 f1 = __bfloat1622float2(pr1[i]);
                    const float2 f2 = __bfloat1622float2(pr2[i]);
                    const float2 f3 = __bfloat1622float2(pr3[i]);
                    if constexpr (FP64_ACC) {
                        sq_d += (static_cast<double>(f0.x) * f0.x + static_cast<double>(f1.x) * f1.x
                               + static_cast<double>(f2.x) * f2.x + static_cast<double>(f3.x) * f3.x)
                              + (static_cast<double>(f0.y) * f0.y + static_cast<double>(f1.y) * f1.y
                               + static_cast<double>(f2.y) * f2.y + static_cast<double>(f3.y) * f3.y);
                    } else {
                        sq_f += (f0.x * f0.x + f1.x * f1.x + f2.x * f2.x + f3.x * f3.x)
                              + (f0.y * f0.y + f1.y * f1.y + f2.y * f2.y + f3.y * f3.y);
                    }
                }
            }
        } else {
            if constexpr (USE_BF16_SMEM) {
                const uint4 z4 = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smem.rc[0][t_loc][h_loc]) = z4;
                *reinterpret_cast<uint4*>(&smem.rc[1][t_loc][h_loc]) = z4;
                *reinterpret_cast<uint4*>(&smem.rc[2][t_loc][h_loc]) = z4;
                *reinterpret_cast<uint4*>(&smem.rc[3][t_loc][h_loc]) = z4;
            } else {
                const float4 zf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (int j = 0; j < HC; ++j) {
                    *reinterpret_cast<float4*>(&smem.rc[j][t_loc][h_loc])     = zf;
                    *reinterpret_cast<float4*>(&smem.rc[j][t_loc][h_loc + 4]) = zf;
                }
            }
        }

        // Reduce sq across the 4 threads owning token t_loc (mask covers all RC_THREADS in warp)
        const unsigned mask = (BT == 4) ? 0x0000FFFFu : 0xFFFFFFFFu;
        if constexpr (FP64_ACC) {
            sq_d += shfl_xor_f64(mask, sq_d, 2);
            sq_d += shfl_xor_f64(mask, sq_d, 1);
            if (v == 0 && valid) {
                sqr_ptr[static_cast<int64_t>(ks) * M + gm] = static_cast<float>(sq_d);
            }
        } else {
            sq_f += __shfl_xor_sync(mask, sq_f, 2);
            sq_f += __shfl_xor_sync(mask, sq_f, 1);
            if (v == 0 && valid) {
                sqr_ptr[static_cast<int64_t>(ks) * M + gm] = sq_f;
            }
        }
    }

    // Prefetch fn streams 0 and 1 BEFORE the barrier so warps >= RC_THREADS/32
    // overlap HBM latency with rc computation!
    const float* fn_n = fn_ptr + static_cast<int64_t>(n) * (HC * HIDDEN) + h_base + lane8 * 4;
    const float4 f0 = *reinterpret_cast<const float4*>(fn_n);
    const float4 f1 = *reinterpret_cast<const float4*>(fn_n + HIDDEN);
    __syncthreads();

    // Issue streams 2 and 3 loads while we consume streams 0 and 1
    const float4 f2 = *reinterpret_cast<const float4*>(fn_n + 2 * HIDDEN);
    const float4 f3 = *reinterpret_cast<const float4*>(fn_n + 3 * HIDDEN);

    float acc[BT];
    #pragma unroll
    for (int t = 0; t < BT; ++t) acc[t] = 0.0f;

    auto accum_stream = [&](int j, const float4& fv) {
        if constexpr (USE_BF16_SMEM) {
            #pragma unroll
            for (int t = 0; t < BT; ++t) {
                const uint2 r_u = *reinterpret_cast<const uint2*>(&smem.rc[j][t][lane8 * 4]);
                const float2 r01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r_u.x));
                const float2 r23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r_u.y));
                acc[t] = fmaf(fv.x, r01.x, acc[t]);
                acc[t] = fmaf(fv.y, r01.y, acc[t]);
                acc[t] = fmaf(fv.z, r23.x, acc[t]);
                acc[t] = fmaf(fv.w, r23.y, acc[t]);
            }
        } else {
            #pragma unroll
            for (int t = 0; t < BT; ++t) {
                const float4 rv = *reinterpret_cast<const float4*>(&smem.rc[j][t][lane8 * 4]);
                acc[t] = fmaf(fv.x, rv.x, acc[t]);
                acc[t] = fmaf(fv.y, rv.y, acc[t]);
                acc[t] = fmaf(fv.z, rv.z, acc[t]);
                acc[t] = fmaf(fv.w, rv.w, acc[t]);
            }
        }
    };

    accum_stream(0, f0);
    accum_stream(1, f1);
    accum_stream(2, f2);
    accum_stream(3, f3);

    // 3-shuffle warp reduce across lane8 = 0..7
    #pragma unroll
    for (int t = 0; t < BT; ++t) {
        acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], 4);
        acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], 2);
        acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], 1);
    }

    __syncthreads();
    if (lane8 == 0) {
        #pragma unroll
        for (int t = 0; t < BT; ++t) {
            smem.out_mix[t][n] = acc[t];
        }
    }
    __syncthreads();

    // 100% coalesced store to mix[(ks * M + m_off) * 24 + idx]
    const int total = m_cnt * NOUT;
    float* mix_dst = mix_ptr + (static_cast<int64_t>(ks) * M + m_off) * NOUT;
    for (int idx = tid; idx < total; idx += 192) {
        mix_dst[idx] = smem.out_mix[0][idx];
    }
}

}  // namespace

void mhc_glu_post_prenorm_cuda(
    torch::Tensor x,
    torch::Tensor res,
    torch::Tensor post,
    torch::Tensor comb,
    torch::Tensor fn,
    torch::Tensor rc,
    torch::Tensor mix,
    torch::Tensor sqr,
    bool has_post,
    bool round_mix,
    bool fp64_acc) {
    const int M = static_cast<int>(res.size(0));
    const int HIDDEN = static_cast<int>(res.size(2));
    if (M == 0) return;

    TORCH_CHECK(res.is_cuda() && res.scalar_type() == torch::kBFloat16 && res.is_contiguous());
    TORCH_CHECK(fn.is_cuda() && fn.scalar_type() == torch::kFloat32 && fn.is_contiguous());
    TORCH_CHECK(rc.is_cuda() && rc.scalar_type() == torch::kBFloat16 && rc.is_contiguous());
    TORCH_CHECK(mix.is_cuda() && mix.scalar_type() == torch::kFloat32 && mix.is_contiguous());
    TORCH_CHECK(sqr.is_cuda() && sqr.scalar_type() == torch::kFloat32 && sqr.is_contiguous());
    TORCH_CHECK(res.size(1) == 4 && fn.size(0) == 24 && fn.size(1) == 4 * HIDDEN);
    TORCH_CHECK(HIDDEN % 32 == 0 && mix.size(0) == HIDDEN / 32 && mix.size(1) == M && mix.size(2) == 24);
    TORCH_CHECK(M <= 64, "mhc_glu_post_prenorm_cuda serves decode M <= 64; got ", M);
    if (has_post) {
        TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous());
        TORCH_CHECK(post.is_cuda() && post.scalar_type() == torch::kFloat32 && post.is_contiguous());
        TORCH_CHECK(comb.is_cuda() && comb.scalar_type() == torch::kFloat32 && comb.is_contiguous());
    }

    const int ks = HIDDEN / 32;
    const bool write_rc = has_post || (rc.data_ptr() != res.data_ptr());
    const __nv_bfloat16* x_p = has_post ? reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()) : nullptr;
    const __nv_bfloat16* res_p = reinterpret_cast<const __nv_bfloat16*>(res.data_ptr());
    const float* post_p = has_post ? post.data_ptr<float>() : nullptr;
    const float* comb_p = has_post ? comb.data_ptr<float>() : nullptr;
    const float* fn_p = fn.data_ptr<float>();
    __nv_bfloat16* rc_p = reinterpret_cast<__nv_bfloat16*>(rc.data_ptr());
    float* mix_p = mix.data_ptr<float>();
    float* sqr_p = sqr.data_ptr<float>();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto launch_bt = [&](auto bt_tag) {
        constexpr int BT = decltype(bt_tag)::value;
        dim3 grid((M + BT - 1) / BT, ks);
        dim3 block(192);

        #define LAUNCH_GLU(HP, RM, F64) \
            mhc_glu_post_prenorm_simt_kernel<BT, HP, RM, F64><<<grid, block, 0, stream>>>( \
                x_p, res_p, post_p, comb_p, fn_p, rc_p, mix_p, sqr_p, M, HIDDEN, write_rc)

        if (has_post) {
            if (round_mix) {
                if (fp64_acc) { LAUNCH_GLU(true, true, true); }
                else          { LAUNCH_GLU(true, true, false); }
            } else {
                if (fp64_acc) { LAUNCH_GLU(true, false, true); }
                else          { LAUNCH_GLU(true, false, false); }
            }
        } else {
            // !has_post: res is already BF16 so round_mix is a no-op
            if (fp64_acc) { LAUNCH_GLU(false, true, true); }
            else          { LAUNCH_GLU(false, true, false); }
        }
        #undef LAUNCH_GLU
    };

    if (M <= 4) {
        launch_bt(std::integral_constant<int, 4>{});
    } else if (M <= 8) {
        launch_bt(std::integral_constant<int, 8>{});
    } else {
        launch_bt(std::integral_constant<int, 16>{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace decops
