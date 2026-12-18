// SPDX-License-Identifier: Apache-2.0
// Optimized mHC Post + Prenorm GEMM (Kernel A) on sm_80 (CMP 170HX).
//
// Exploits the DeepSeek-V4.1 contract (ROUND_MIX=True, hc=4, NOUT=24):
//   - residual_cur (rc) is rounded to BF16 before the prenorm GEMM and sqrsum,
//     so operand A is EXACT BF16 (zero TF32 low part!).
//   - Replaces the 4x TF32 MMA + FP64 accumulator loop in decode.py with
//     exact 24-bit bf16x3 on the 2x faster BF16 Tensor Core pipe (m16n8k16),
//     small-terms-first fresh-block FP32 accumulation (zero MMA truncation),
//     and FP32 sqrsum.
//   - Prefill (M > 8) uses larger HB (64/128/320 -> KS = 80/40/16 instead of
//     160), cutting mix partial traffic by up to 10x (31.5 MB -> 3.1 MB at
//     M=2048), cutting fn L2 reads by 4x, and simultaneously accelerating
//     _delayed_finish_v2_fp32_kernel.
//   - rc is computed in exact TileLang FMA order -> 100% bit-identical to decode.py.

#include "common_sm80.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

namespace decops {

__device__ __forceinline__ __nv_bfloat16 mhc_mix_elem(
    float xf, float r0, float r1, float r2, float r3,
    float pj, float c0j, float c1j, float c2j, float c3j) {
    float v = c0j * r0;
    v = fmaf(pj, xf, v);
    v = fmaf(c1j, r1, v);
    v = fmaf(c2j, r2, v);
    v = fmaf(c3j, r3, v);
    return __float2bfloat16_rn(v);
}

// Decode kernel: M <= 8, HB = 32, KS = H / 32 (160 for H=5120).
// Grid: (1, H / 32), Block: 128 threads (4 warps).
template <bool HAS_POST, bool BF16_X3>
__global__ void __launch_bounds__(128, 6) mhc_post_prenorm_decode_sm80_kernel(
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
    constexpr int FN_STRIDE = 36;  // 144 B (16B aligned, bank-conflict free)

    const int ks = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const int h_base = ks * HB;

    __shared__ union {
        float fn[HC][NOUT][FN_STRIDE];
        float red[2][2][16][8];  // [wk][wn][n16][t8]
    } smem_fn;
    __shared__ __nv_bfloat16 smem_rc[HC][8][HB];

    // Step 1: Issue cp.async for all 4 streams of fn[24, 32] FP32
    {
        const int r_lo = tid >> 3;         // 0..15
        const int c4 = (tid & 7) * 4;      // 0..28
        const int r_hi = 16 + (tid >> 3);  // 16..23 for tid < 64
        #pragma unroll
        for (int j = 0; j < HC; ++j) {
            const float* fbase = fn_ptr + static_cast<int64_t>(j) * HIDDEN + h_base;
            cp_async_cg_16(
                &smem_fn.fn[j][r_lo][c4],
                fbase + static_cast<int64_t>(r_lo) * (HC * HIDDEN) + c4,
                true);
            if (tid < 64) {
                cp_async_cg_16(
                    &smem_fn.fn[j][r_hi][c4],
                    fbase + static_cast<int64_t>(r_hi) * (HC * HIDDEN) + c4,
                    true);
            }
            cp_async_commit();
        }
    }

    // Step 2: Compute rc[M, 4, 32] BF16 + sqr[M] FP32 (16 threads per token, 2 elems/thread)
    {
        const int t = tid >> 4;           // 0..7
        const int h2 = (tid & 15) * 2;    // 0, 2, ..., 30
        const int c = h2 >> 3;            // 0..3 (16B chunk)
        const int sc = swz4(t, c);
        const int off_in_c = h2 & 7;      // 0, 2, 4, 6

        float sq = 0.0f;
        if (t < M) {
            const int64_t h_off = h_base + h2;
            const int64_t rb = static_cast<int64_t>(t) * (HC * HIDDEN) + h_off;
            uint32_t r0_u = *reinterpret_cast<const uint32_t*>(res_ptr + rb);
            uint32_t r1_u = *reinterpret_cast<const uint32_t*>(res_ptr + rb + HIDDEN);
            uint32_t r2_u = *reinterpret_cast<const uint32_t*>(res_ptr + rb + 2 * HIDDEN);
            uint32_t r3_u = *reinterpret_cast<const uint32_t*>(res_ptr + rb + 3 * HIDDEN);

            uint32_t b0_u, b1_u, b2_u, b3_u;
            if constexpr (HAS_POST) {
                uint32_t x_u = *reinterpret_cast<const uint32_t*>(
                    x_ptr + static_cast<int64_t>(t) * HIDDEN + h_off);
                const float* pb = post_ptr + t * HC;
                const float* cb = comb_ptr + t * (HC * HC);
                float p0 = pb[0], p1 = pb[1], p2 = pb[2], p3 = pb[3];
                float c00 = cb[0], c01 = cb[1], c02 = cb[2], c03 = cb[3];
                float c10 = cb[4], c11 = cb[5], c12 = cb[6], c13 = cb[7];
                float c20 = cb[8], c21 = cb[9], c22 = cb[10], c23 = cb[11];
                float c30 = cb[12], c31 = cb[13], c32 = cb[14], c33 = cb[15];

                __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&x_u);
                __nv_bfloat162 v0 = *reinterpret_cast<__nv_bfloat162*>(&r0_u);
                __nv_bfloat162 v1 = *reinterpret_cast<__nv_bfloat162*>(&r1_u);
                __nv_bfloat162 v2 = *reinterpret_cast<__nv_bfloat162*>(&r2_u);
                __nv_bfloat162 v3 = *reinterpret_cast<__nv_bfloat162*>(&r3_u);

                float2 xf = __bfloat1622float2(x2);
                float2 rf0 = __bfloat1622float2(v0);
                float2 rf1 = __bfloat1622float2(v1);
                float2 rf2 = __bfloat1622float2(v2);
                float2 rf3 = __bfloat1622float2(v3);

                b0_u = pack_bf16x2(
                    mhc_mix_elem(xf.x, rf0.x, rf1.x, rf2.x, rf3.x, p0, c00, c10, c20, c30),
                    mhc_mix_elem(xf.y, rf0.y, rf1.y, rf2.y, rf3.y, p0, c00, c10, c20, c30));
                b1_u = pack_bf16x2(
                    mhc_mix_elem(xf.x, rf0.x, rf1.x, rf2.x, rf3.x, p1, c01, c11, c21, c31),
                    mhc_mix_elem(xf.y, rf0.y, rf1.y, rf2.y, rf3.y, p1, c01, c11, c21, c31));
                b2_u = pack_bf16x2(
                    mhc_mix_elem(xf.x, rf0.x, rf1.x, rf2.x, rf3.x, p2, c02, c12, c22, c32),
                    mhc_mix_elem(xf.y, rf0.y, rf1.y, rf2.y, rf3.y, p2, c02, c12, c22, c32));
                b3_u = pack_bf16x2(
                    mhc_mix_elem(xf.x, rf0.x, rf1.x, rf2.x, rf3.x, p3, c03, c13, c23, c33),
                    mhc_mix_elem(xf.y, rf0.y, rf1.y, rf2.y, rf3.y, p3, c03, c13, c23, c33));
            } else {
                b0_u = r0_u;
                b1_u = r1_u;
                b2_u = r2_u;
                b3_u = r3_u;
            }

            if (write_rc) {
                *reinterpret_cast<uint32_t*>(rc_ptr + rb) = b0_u;
                *reinterpret_cast<uint32_t*>(rc_ptr + rb + HIDDEN) = b1_u;
                *reinterpret_cast<uint32_t*>(rc_ptr + rb + 2 * HIDDEN) = b2_u;
                *reinterpret_cast<uint32_t*>(rc_ptr + rb + 3 * HIDDEN) = b3_u;
            }

            *reinterpret_cast<uint32_t*>(&smem_rc[0][t][sc * 8 + off_in_c]) = b0_u;
            *reinterpret_cast<uint32_t*>(&smem_rc[1][t][sc * 8 + off_in_c]) = b1_u;
            *reinterpret_cast<uint32_t*>(&smem_rc[2][t][sc * 8 + off_in_c]) = b2_u;
            *reinterpret_cast<uint32_t*>(&smem_rc[3][t][sc * 8 + off_in_c]) = b3_u;

            float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&b0_u));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&b1_u));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&b2_u));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&b3_u));
            sq = (f0.x * f0.x + f1.x * f1.x + f2.x * f2.x + f3.x * f3.x)
               + (f0.y * f0.y + f1.y * f1.y + f2.y * f2.y + f3.y * f3.y);
        } else {
            *reinterpret_cast<uint32_t*>(&smem_rc[0][t][sc * 8 + off_in_c]) = 0u;
            *reinterpret_cast<uint32_t*>(&smem_rc[1][t][sc * 8 + off_in_c]) = 0u;
            *reinterpret_cast<uint32_t*>(&smem_rc[2][t][sc * 8 + off_in_c]) = 0u;
            *reinterpret_cast<uint32_t*>(&smem_rc[3][t][sc * 8 + off_in_c]) = 0u;
        }
        // Unconditional warp-wide reduce within each 16-thread half-warp (token t)
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        if (t < M && (tid & 15) == 0) {
            sqr_ptr[static_cast<int64_t>(ks) * M + t] = sq;
        }
    }

    // Step 3: Transposed bf16x3 (or bf16x2) MMA: fn[24, 32] @ rc[8, 32]^T
    // 4 warps: wn = warp_id >> 1 (n 0..15 or 16..31), wk = warp_id & 1 (k 0..15 or 16..31)
    const int wn = warp_id >> 1;
    const int wk = warp_id & 1;
    const int row0 = wn * 16 + group_id;
    const int row1 = row0 + 8;
    const int k0 = wk * 16 + 2 * tid4;
    const int k2 = k0 + 8;
    const int rc_r = lane & 7;
    const int rc_c = swz4(rc_r, wk * 2 + ((lane >> 3) & 1));

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    auto run_stream = [&](int j) {
        uint32_t b0, b1;
        ldmatrix_x2(b0, b1, &smem_rc[j][rc_r][rc_c * 8]);

        float v00 = (row0 < NOUT) ? smem_fn.fn[j][row0][k0] : 0.0f;
        float v01 = (row0 < NOUT) ? smem_fn.fn[j][row0][k0 + 1] : 0.0f;
        float v02 = (row0 < NOUT) ? smem_fn.fn[j][row0][k2] : 0.0f;
        float v03 = (row0 < NOUT) ? smem_fn.fn[j][row0][k2 + 1] : 0.0f;
        float v10 = (row1 < NOUT) ? smem_fn.fn[j][row1][k0] : 0.0f;
        float v11 = (row1 < NOUT) ? smem_fn.fn[j][row1][k0 + 1] : 0.0f;
        float v12 = (row1 < NOUT) ? smem_fn.fn[j][row1][k2] : 0.0f;
        float v13 = (row1 < NOUT) ? smem_fn.fn[j][row1][k2 + 1] : 0.0f;

        __nv_bfloat16 h00, m00, l00, h01, m01, l01, h02, m02, l02, h03, m03, l03;
        __nv_bfloat16 h10, m10, l10, h11, m11, l11, h12, m12, l12, h13, m13, l13;
        f32_to_bf16x3(v00, h00, m00, l00);
        f32_to_bf16x3(v01, h01, m01, l01);
        f32_to_bf16x3(v02, h02, m02, l02);
        f32_to_bf16x3(v03, h03, m03, l03);
        f32_to_bf16x3(v10, h10, m10, l10);
        f32_to_bf16x3(v11, h11, m11, l11);
        f32_to_bf16x3(v12, h12, m12, l12);
        f32_to_bf16x3(v13, h13, m13, l13);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        if constexpr (BF16_X3) {
            mma_m16n8k16_bf16(
                d0, d1, d2, d3,
                pack_bf16x2(l00, l01), pack_bf16x2(l10, l11),
                pack_bf16x2(l02, l03), pack_bf16x2(l12, l13),
                b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
            mma_m16n8k16_bf16(
                d0, d1, d2, d3,
                pack_bf16x2(m00, m01), pack_bf16x2(m10, m11),
                pack_bf16x2(m02, m03), pack_bf16x2(m12, m13),
                b0, b1, d0, d1, d2, d3);
        } else {
            mma_m16n8k16_bf16(
                d0, d1, d2, d3,
                pack_bf16x2(m00, m01), pack_bf16x2(m10, m11),
                pack_bf16x2(m02, m03), pack_bf16x2(m12, m13),
                b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
        }
        mma_m16n8k16_bf16(
            d0, d1, d2, d3,
            pack_bf16x2(h00, h01), pack_bf16x2(h10, h11),
            pack_bf16x2(h02, h03), pack_bf16x2(h12, h13),
            b0, b1, d0, d1, d2, d3);

        acc0 += d0;
        acc1 += d1;
        acc2 += d2;
        acc3 += d3;
    };

    cp_async_wait<3>(); __syncthreads(); run_stream(0);
    cp_async_wait<2>(); __syncthreads(); run_stream(1);
    cp_async_wait<1>(); __syncthreads(); run_stream(2);
    cp_async_wait<0>(); __syncthreads(); run_stream(3);

    // Step 4: Reduce wk = 0, 1 in shared memory and store mix[(ks * M + t) * 24 + n]
    __syncthreads();
    smem_fn.red[wk][wn][group_id][2 * tid4] = acc0;
    smem_fn.red[wk][wn][group_id][2 * tid4 + 1] = acc1;
    smem_fn.red[wk][wn][group_id + 8][2 * tid4] = acc2;
    smem_fn.red[wk][wn][group_id + 8][2 * tid4 + 1] = acc3;
    __syncthreads();

    const int total = M * NOUT;
    for (int idx = tid; idx < total; idx += 128) {
        int t = idx / NOUT;
        int n = idx % NOUT;
        int w_n = n >> 4;
        int n16 = n & 15;
        float val = smem_fn.red[0][w_n][n16][t] + smem_fn.red[1][w_n][n16][t];
        mix_ptr[(static_cast<int64_t>(ks) * M + t) * NOUT + n] = val;
    }
}

// Prefill kernel: BM in {32, 64}, HB in {64, 128, 320} (multiple of BK=32), 4 warps = 128 threads.
// Grid: (cdiv(M, BM), HIDDEN / HB), Block: 128 threads.
template <int BM, int HB, bool HAS_POST, bool BF16_X3>
__global__ void __launch_bounds__(128, 4) mhc_post_prenorm_prefill_sm80_kernel(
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
    constexpr int BK = 32;
    constexpr int N_STEPS = HB / BK;
    constexpr int WARPS_M = BM / 16;     // 2 for BM=32, 4 for BM=64
    constexpr int WARPS_K = 4 / WARPS_M; // 2 for BM=32, 1 for BM=64

    const int pm = blockIdx.x;
    const int ks = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const int m_base = pm * BM;
    const int h_slice = ks * HB;

    // Shared memory: rc[4][BM][32] BF16 + fn[3][24][32] BF16 (or mix_red for WARPS_K=2)
    __shared__ union {
        __nv_bfloat16 rc[HC][BM][BK];
        float mix_red[2][BM][NOUT];
    } smem_rc;
    __shared__ __nv_bfloat16 smem_fn[3][NOUT][BK];

    // Each thread owns one token tm for rc+sqr work across ALL N_STEPS iterations!
    // BM=64 -> 2 threads/token (16 elems/thread); BM=32 -> 4 threads/token (8 elems/thread).
    constexpr int THR_PER_TOK = 128 / BM;
    constexpr int ELEMS_PER_THR = BK / THR_PER_TOK;  // 16 or 8
    constexpr int VECS_PER_THR = ELEMS_PER_THR / 8;  // 2 or 1 uint4 loads

    const int tm = tid / THR_PER_TOK;        // 0..BM-1
    const int th_off = (tid % THR_PER_TOK) * ELEMS_PER_THR;
    const int gm = m_base + tm;
    const bool m_valid = gm < M;

    // Load post[4] and comb[16] ONCE per CTA into registers
    float p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    float c00 = 0, c01 = 0, c02 = 0, c03 = 0;
    float c10 = 0, c11 = 0, c12 = 0, c13 = 0;
    float c20 = 0, c21 = 0, c22 = 0, c23 = 0;
    float c30 = 0, c31 = 0, c32 = 0, c33 = 0;
    if constexpr (HAS_POST) {
        if (m_valid) {
            const float* pb = post_ptr + static_cast<int64_t>(gm) * HC;
            const float* cb = comb_ptr + static_cast<int64_t>(gm) * (HC * HC);
            p0 = pb[0]; p1 = pb[1]; p2 = pb[2]; p3 = pb[3];
            c00 = cb[0]; c01 = cb[1]; c02 = cb[2]; c03 = cb[3];
            c10 = cb[4]; c11 = cb[5]; c12 = cb[6]; c13 = cb[7];
            c20 = cb[8]; c21 = cb[9]; c22 = cb[10]; c23 = cb[11];
            c30 = cb[12]; c31 = cb[13]; c32 = cb[14]; c33 = cb[15];
        }
    }

    // Kahan-compensated FP32 sqrsum across N_STEPS
    float sq_sum = 0.0f;
    float sq_comp = 0.0f;

    // Warp MMA accumulators: 1 M-tile (16 tokens) x 3 N-tiles (24 outputs exact!)
    const int wm = (WARPS_K == 1) ? warp_id : (warp_id >> 1);
    const int wk = (WARPS_K == 1) ? 0 : (warp_id & 1);
    float acc[3][4];
    #pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    const int rc_ld_r = wm * 16 + (lane & 15);
    const int fn_ld_r8 = lane & 7;
    const int fn_ld_c_off = (lane >> 3) & 1;

    for (int step = 0; step < N_STEPS; ++step) {
        const int h0 = h_slice + step * BK;

        // 1. Compute rc[4][BM][32] and accumulate sqrsum
        float step_sq = 0.0f;
        #pragma unroll
        for (int v = 0; v < VECS_PER_THR; ++v) {
            int h_loc = th_off + v * 8;
            int chunk = h_loc >> 3;
            int sc = swz4(tm, chunk);
            if (m_valid) {
                const int64_t h_g = h0 + h_loc;
                const int64_t rb = static_cast<int64_t>(gm) * (HC * HIDDEN) + h_g;
                uint4 r0_v = *reinterpret_cast<const uint4*>(res_ptr + rb);
                uint4 r1_v = *reinterpret_cast<const uint4*>(res_ptr + rb + HIDDEN);
                uint4 r2_v = *reinterpret_cast<const uint4*>(res_ptr + rb + 2 * HIDDEN);
                uint4 r3_v = *reinterpret_cast<const uint4*>(res_ptr + rb + 3 * HIDDEN);

                uint4 b0_v, b1_v, b2_v, b3_v;
                if constexpr (HAS_POST) {
                    uint4 x_v = *reinterpret_cast<const uint4*>(
                        x_ptr + static_cast<int64_t>(gm) * HIDDEN + h_g);
                    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&x_v);
                    const __nv_bfloat16* p_r0 = reinterpret_cast<const __nv_bfloat16*>(&r0_v);
                    const __nv_bfloat16* p_r1 = reinterpret_cast<const __nv_bfloat16*>(&r1_v);
                    const __nv_bfloat16* p_r2 = reinterpret_cast<const __nv_bfloat16*>(&r2_v);
                    const __nv_bfloat16* p_r3 = reinterpret_cast<const __nv_bfloat16*>(&r3_v);
                    __nv_bfloat16* o0 = reinterpret_cast<__nv_bfloat16*>(&b0_v);
                    __nv_bfloat16* o1 = reinterpret_cast<__nv_bfloat16*>(&b1_v);
                    __nv_bfloat16* o2 = reinterpret_cast<__nv_bfloat16*>(&b2_v);
                    __nv_bfloat16* o3 = reinterpret_cast<__nv_bfloat16*>(&b3_v);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        float xf = __bfloat162float(xp[e]);
                        float rf0 = __bfloat162float(p_r0[e]);
                        float rf1 = __bfloat162float(p_r1[e]);
                        float rf2 = __bfloat162float(p_r2[e]);
                        float rf3 = __bfloat162float(p_r3[e]);
                        o0[e] = mhc_mix_elem(xf, rf0, rf1, rf2, rf3, p0, c00, c10, c20, c30);
                        o1[e] = mhc_mix_elem(xf, rf0, rf1, rf2, rf3, p1, c01, c11, c21, c31);
                        o2[e] = mhc_mix_elem(xf, rf0, rf1, rf2, rf3, p2, c02, c12, c22, c32);
                        o3[e] = mhc_mix_elem(xf, rf0, rf1, rf2, rf3, p3, c03, c13, c23, c33);
                    }
                } else {
                    b0_v = r0_v;
                    b1_v = r1_v;
                    b2_v = r2_v;
                    b3_v = r3_v;
                }

                if (write_rc) {
                    *reinterpret_cast<uint4*>(rc_ptr + rb) = b0_v;
                    *reinterpret_cast<uint4*>(rc_ptr + rb + HIDDEN) = b1_v;
                    *reinterpret_cast<uint4*>(rc_ptr + rb + 2 * HIDDEN) = b2_v;
                    *reinterpret_cast<uint4*>(rc_ptr + rb + 3 * HIDDEN) = b3_v;
                }

                *reinterpret_cast<uint4*>(&smem_rc.rc[0][tm][sc * 8]) = b0_v;
                *reinterpret_cast<uint4*>(&smem_rc.rc[1][tm][sc * 8]) = b1_v;
                *reinterpret_cast<uint4*>(&smem_rc.rc[2][tm][sc * 8]) = b2_v;
                *reinterpret_cast<uint4*>(&smem_rc.rc[3][tm][sc * 8]) = b3_v;

                const __nv_bfloat162* q0 = reinterpret_cast<const __nv_bfloat162*>(&b0_v);
                const __nv_bfloat162* q1 = reinterpret_cast<const __nv_bfloat162*>(&b1_v);
                const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&b2_v);
                const __nv_bfloat162* q3 = reinterpret_cast<const __nv_bfloat162*>(&b3_v);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float2 f0 = __bfloat1622float2(q0[e]);
                    float2 f1 = __bfloat1622float2(q1[e]);
                    float2 f2 = __bfloat1622float2(q2[e]);
                    float2 f3 = __bfloat1622float2(q3[e]);
                    step_sq += (f0.x * f0.x + f1.x * f1.x + f2.x * f2.x + f3.x * f3.x)
                             + (f0.y * f0.y + f1.y * f1.y + f2.y * f2.y + f3.y * f3.y);
                }
            } else {
                uint4 zero4 = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smem_rc.rc[0][tm][sc * 8]) = zero4;
                *reinterpret_cast<uint4*>(&smem_rc.rc[1][tm][sc * 8]) = zero4;
                *reinterpret_cast<uint4*>(&smem_rc.rc[2][tm][sc * 8]) = zero4;
                *reinterpret_cast<uint4*>(&smem_rc.rc[3][tm][sc * 8]) = zero4;
            }
        }
        // Kahan add step_sq
        float y = step_sq - sq_comp;
        float t = sq_sum + y;
        sq_comp = (t - sq_sum) - y;
        sq_sum = t;

        // 2. For each of the 4 streams, cooperatively load & split fn[24, 32] -> bf16x3, then MMA
        #pragma unroll
        for (int j = 0; j < HC; ++j) {
            const float* fbase = fn_ptr + static_cast<int64_t>(j) * HIDDEN + h0;
            auto load_split_fn = [&](int r, int c4) {
                float4 fv = *reinterpret_cast<const float4*>(
                    fbase + static_cast<int64_t>(r) * (HC * HIDDEN) + c4);
                __nv_bfloat16 h_a[4], m_a[4], l_a[4];
                f32_to_bf16x3(fv.x, h_a[0], m_a[0], l_a[0]);
                f32_to_bf16x3(fv.y, h_a[1], m_a[1], l_a[1]);
                f32_to_bf16x3(fv.z, h_a[2], m_a[2], l_a[2]);
                f32_to_bf16x3(fv.w, h_a[3], m_a[3], l_a[3]);
                int sc = swz4(r, c4 >> 3);
                int off = c4 & 7;
                *reinterpret_cast<uint2*>(&smem_fn[0][r][sc * 8 + off]) =
                    *reinterpret_cast<const uint2*>(h_a);
                *reinterpret_cast<uint2*>(&smem_fn[1][r][sc * 8 + off]) =
                    *reinterpret_cast<const uint2*>(m_a);
                if constexpr (BF16_X3) {
                    *reinterpret_cast<uint2*>(&smem_fn[2][r][sc * 8 + off]) =
                        *reinterpret_cast<const uint2*>(l_a);
                }
            };

            load_split_fn(tid >> 3, (tid & 7) * 4);
            if (tid < 64) {
                load_split_fn(16 + (tid >> 3), (tid & 7) * 4);
            }
            __syncthreads();

            // Run K halves owned by this warp (WARPS_K=1 -> both halves 0,1; WARPS_K=2 -> wk only)
            constexpr int K_HALVES = (WARPS_K == 1) ? 2 : 1;
            #pragma unroll
            for (int kh_i = 0; kh_i < K_HALVES; ++kh_i) {
                int kh = (WARPS_K == 1) ? kh_i : wk;
                int rc_c = swz4(rc_ld_r, kh * 2 + (lane >> 4));
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, &smem_rc.rc[j][rc_ld_r][rc_c * 8]);

                int fn_c_base = kh * 2 + fn_ld_c_off;
                #pragma unroll
                for (int nt = 0; nt < 3; ++nt) {
                    int fn_r = nt * 8 + fn_ld_r8;
                    int fn_c = swz4(fn_r, fn_c_base);
                    uint32_t bh0, bh1, bm0, bm1, bl0, bl1;
                    ldmatrix_x2(bh0, bh1, &smem_fn[0][fn_r][fn_c * 8]);
                    ldmatrix_x2(bm0, bm1, &smem_fn[1][fn_r][fn_c * 8]);
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    if constexpr (BF16_X3) {
                        ldmatrix_x2(bl0, bl1, &smem_fn[2][fn_r][fn_c * 8]);
                        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, bl0, bl1,
                                          0.0f, 0.0f, 0.0f, 0.0f);
                        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, bm0, bm1,
                                          d0, d1, d2, d3);
                    } else {
                        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, bm0, bm1,
                                          0.0f, 0.0f, 0.0f, 0.0f);
                    }
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1,
                                      d0, d1, d2, d3);
                    acc[nt][0] += d0;
                    acc[nt][1] += d1;
                    acc[nt][2] += d2;
                    acc[nt][3] += d3;
                }
            }
            __syncthreads();
        }
    }

    // Store sqrsum partial (reduce THR_PER_TOK threads per token)
    float sq_final = sq_sum - sq_comp;
    if constexpr (THR_PER_TOK == 4) {
        sq_final += __shfl_xor_sync(0xFFFFFFFFu, sq_final, 2);
    }
    sq_final += __shfl_xor_sync(0xFFFFFFFFu, sq_final, 1);
    if ((tid % THR_PER_TOK) == 0 && m_valid) {
        sqr_ptr[static_cast<int64_t>(ks) * M + gm] = sq_final;
    }

    // Store mix partial [(ks * M + gm) * 24 + n]
    if constexpr (WARPS_K == 1) {
        const int m0 = m_base + wm * 16 + group_id;
        const int m1 = m0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            int n0 = nt * 8 + 2 * tid4;
            if (m0 < M) {
                mix_ptr[(static_cast<int64_t>(ks) * M + m0) * NOUT + n0] = acc[nt][0];
                mix_ptr[(static_cast<int64_t>(ks) * M + m0) * NOUT + n0 + 1] = acc[nt][1];
            }
            if (m1 < M) {
                mix_ptr[(static_cast<int64_t>(ks) * M + m1) * NOUT + n0] = acc[nt][2];
                mix_ptr[(static_cast<int64_t>(ks) * M + m1) * NOUT + n0 + 1] = acc[nt][3];
            }
        }
    } else {
        // Reduce wk = 0, 1 via smem_rc.mix_red[2][BM][24]
        const int m0 = wm * 16 + group_id;
        const int m1 = m0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            int n0 = nt * 8 + 2 * tid4;
            smem_rc.mix_red[wk][m0][n0] = acc[nt][0];
            smem_rc.mix_red[wk][m0][n0 + 1] = acc[nt][1];
            smem_rc.mix_red[wk][m1][n0] = acc[nt][2];
            smem_rc.mix_red[wk][m1][n0 + 1] = acc[nt][3];
        }
        __syncthreads();
        constexpr int TOTAL = BM * NOUT;
        for (int idx = tid; idx < TOTAL; idx += 128) {
            int ml = idx / NOUT;
            int n = idx % NOUT;
            int g_m = m_base + ml;
            if (g_m < M) {
                float v = smem_rc.mix_red[0][ml][n] + smem_rc.mix_red[1][ml][n];
                mix_ptr[(static_cast<int64_t>(ks) * M + g_m) * NOUT + n] = v;
            }
        }
    }
}

int64_t mhc_prenorm_hb_for(int64_t M, int64_t hidden) {
    if (M <= 8) return 32;
    if (M <= 64 && (hidden % 64 == 0)) return 64;
    if (M <= 256 && (hidden % 128 == 0)) return 128;
    if (M > 256 && (hidden % 320 == 0)) return 320;
    if (hidden % 128 == 0) return 128;
    if (hidden % 64 == 0) return 64;
    return 32;
}

void mhc_post_prenorm_cuda(
    torch::Tensor x,
    torch::Tensor res,
    torch::Tensor post,
    torch::Tensor comb,
    torch::Tensor fn,
    torch::Tensor rc,
    torch::Tensor mix,
    torch::Tensor sqr,
    bool has_post,
    bool bf16_x3) {
    const int M = static_cast<int>(res.size(0));
    const int HIDDEN = static_cast<int>(res.size(2));
    if (M == 0) return;

    TORCH_CHECK(res.is_cuda() && res.scalar_type() == torch::kBFloat16 && res.is_contiguous());
    TORCH_CHECK(fn.is_cuda() && fn.scalar_type() == torch::kFloat32 && fn.is_contiguous());
    TORCH_CHECK(res.size(1) == 4 && fn.size(0) == 24 && fn.size(1) == 4 * HIDDEN);

    const int ks = static_cast<int>(mix.size(0));
    const int hb = HIDDEN / ks;
    TORCH_CHECK(HIDDEN == ks * hb, "mix.size(0) must evenly divide HIDDEN");
    const bool write_rc = has_post || (rc.data_ptr() != res.data_ptr());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto dispatch_flags = [&](auto launch_fn) {
        if (has_post && bf16_x3) {
            launch_fn(std::true_type{}, std::true_type{});
        } else if (has_post && !bf16_x3) {
            launch_fn(std::true_type{}, std::false_type{});
        } else if (!has_post && bf16_x3) {
            launch_fn(std::false_type{}, std::true_type{});
        } else {
            launch_fn(std::false_type{}, std::false_type{});
        }
    };

    if (M <= 8 && hb == 32) {
        dim3 grid(1, ks);
        dim3 block(128);
        dispatch_flags([&](auto hp, auto x3) {
            mhc_post_prenorm_decode_sm80_kernel<decltype(hp)::value, decltype(x3)::value>
                <<<grid, block, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(res.data_ptr()),
                    post.data_ptr<float>(), comb.data_ptr<float>(), fn.data_ptr<float>(),
                    reinterpret_cast<__nv_bfloat16*>(rc.data_ptr()),
                    mix.data_ptr<float>(), sqr.data_ptr<float>(),
                    M, HIDDEN, write_rc);
        });
    } else if (hb == 320) {
        dim3 grid((M + 63) / 64, ks);
        dim3 block(128);
        dispatch_flags([&](auto hp, auto x3) {
            mhc_post_prenorm_prefill_sm80_kernel<64, 320, decltype(hp)::value, decltype(x3)::value>
                <<<grid, block, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(res.data_ptr()),
                    post.data_ptr<float>(), comb.data_ptr<float>(), fn.data_ptr<float>(),
                    reinterpret_cast<__nv_bfloat16*>(rc.data_ptr()),
                    mix.data_ptr<float>(), sqr.data_ptr<float>(),
                    M, HIDDEN, write_rc);
        });
    } else if (hb == 128) {
        dim3 grid((M + 31) / 32, ks);
        dim3 block(128);
        dispatch_flags([&](auto hp, auto x3) {
            mhc_post_prenorm_prefill_sm80_kernel<32, 128, decltype(hp)::value, decltype(x3)::value>
                <<<grid, block, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(res.data_ptr()),
                    post.data_ptr<float>(), comb.data_ptr<float>(), fn.data_ptr<float>(),
                    reinterpret_cast<__nv_bfloat16*>(rc.data_ptr()),
                    mix.data_ptr<float>(), sqr.data_ptr<float>(),
                    M, HIDDEN, write_rc);
        });
    } else if (hb == 64) {
        dim3 grid((M + 31) / 32, ks);
        dim3 block(128);
        dispatch_flags([&](auto hp, auto x3) {
            mhc_post_prenorm_prefill_sm80_kernel<32, 64, decltype(hp)::value, decltype(x3)::value>
                <<<grid, block, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(res.data_ptr()),
                    post.data_ptr<float>(), comb.data_ptr<float>(), fn.data_ptr<float>(),
                    reinterpret_cast<__nv_bfloat16*>(rc.data_ptr()),
                    mix.data_ptr<float>(), sqr.data_ptr<float>(),
                    M, HIDDEN, write_rc);
        });
    } else {
        TORCH_CHECK(hb == 32, "supported HB values: 32, 64, 128, 320; got ", hb);
        dim3 grid((M + 31) / 32, ks);
        dim3 block(128);
        dispatch_flags([&](auto hp, auto x3) {
            mhc_post_prenorm_prefill_sm80_kernel<32, 32, decltype(hp)::value, decltype(x3)::value>
                <<<grid, block, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(res.data_ptr()),
                    post.data_ptr<float>(), comb.data_ptr<float>(), fn.data_ptr<float>(),
                    reinterpret_cast<__nv_bfloat16*>(rc.data_ptr()),
                    mix.data_ptr<float>(), sqr.data_ptr<float>(),
                    M, HIDDEN, write_rc);
        });
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace decops
