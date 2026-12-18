// SPDX-License-Identifier: Apache-2.0
// Optimized v3 grouped MXFP8 wo_a GEMM on sm_80 (CMP 170HX):
//   out[m, g*R + r] = sum_k x[m, g, k] * dequant(w[g*R + r, k], s[g*R + r, k/32])
//
// Key v3 breakthroughs:
//   1. Exact pre-scaled E4M3 -> BF16x2 decode (e4m3x4_to_bf16x2_scaled via
//      fma.rn.bf16x2 with scale = e << 7 and -0.0, matching Triton & Marlin):
//      eliminates ALL 32 tmp registers and ALL 32 post-scale FP32 FMAs per k_blk!
//   2. Decode (M <= 16): BN=64, BK=128, STAGES=3, 4 warps ALONG N (16 rows/warp,
//      ZERO intra-CTA warp reduction), SPLIT_K=8 (256 CTAs = 3.5 CTAs/SM, 8 KB W
//      bursts per step, 4x less X L2 traffic than BN=16), non-volatile __ldcg &
//      relaxed st.global.cg.f32 split-K epilogue, 100% async 8B scale prefetch.
//   3. Prefill (M > 16): WARPS_M=1, WARPS_N=4 (ZERO redundant W decode across
//      warps!), ldmatrix.x4 shared across mi=0..1 (halves X SMEM reads!),
//      BM=32/BN=64 (M<=256, 4 CTAs/SM) and BM=64/BN=128 (M>256, 3 CTAs/SM,
//      0 spills, 8 MMAs per E4M3 unpack!), L2 Group-M CTA swizzle.

#include "common_sm80.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

namespace decops {

__device__ __forceinline__ void cp_async_ca_8(
    void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_in_bytes = pred ? 8 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_in_bytes)
    );
}

__device__ __forceinline__ void st_cg_f32_relaxed(float* addr, float val) {
    asm("st.global.cg.f32 [%0], %1;" :: "l"(addr), "f"(val));
}

// Pack one E8M0 scale byte e into BF16x2 exponent bits {(e << 7), (e << 7)}.
__device__ __forceinline__ uint32_t e8m0_to_bf16x2(uint8_t e) {
    uint32_t b = static_cast<uint32_t>(e) << 7;
    return b | (b << 16);
}

// Exact E4M3x4 -> scaled BF16x2 (2x fma.rn.bf16x2 with -0.0, exact for subnormals & signed 0).
__device__ __forceinline__ void e4m3x4_to_bf16x2_scaled(
    uint32_t u, uint32_t scale_bf16x2, uint32_t& out01, uint32_t& out23) {
    const uint32_t bias = 0x7B807B80u;  // 2**120 in BF16x2
    const uint32_t nz   = 0x80008000u;  // -0.0 in BF16x2
    uint32_t hi = ((u & 0x7F007F00u) >> 4) | (u & 0x80008000u);
    uint32_t s  = u << 8;
    uint32_t lo = ((s & 0x7F007F00u) >> 4) | (s & 0x80008000u);
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out01) : "r"(lo), "r"(hi));
    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(out23) : "r"(lo), "r"(hi));
    asm("fma.rn.bf16x2 %0, %0, %1, %2;" : "+r"(out01) : "r"(bias), "r"(nz));
    asm("fma.rn.bf16x2 %0, %0, %1, %2;" : "+r"(out23) : "r"(bias), "r"(nz));
    asm("fma.rn.bf16x2 %0, %0, %1, %2;" : "+r"(out01) : "r"(scale_bf16x2), "r"(nz));
    asm("fma.rn.bf16x2 %0, %0, %1, %2;" : "+r"(out23) : "r"(scale_bf16x2), "r"(nz));
}

// ============================================================================
// 1. Decode kernel v3: M <= 16, BN=64, BK=128, STAGES=3, 4 warps ALONG N
//    Grid: (N_total / 64, SPLIT_K), Block: 128 threads.
//    Each warp owns 16 disjoint N-rows across all BK=128 (zero warp_red!).
// ============================================================================
template <int BT, int SPLIT_K>
__global__ void __launch_bounds__(128, 4) wo_a_decode_v3_sm80_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    int64_t stride_xm,
    int64_t stride_xg,
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ s_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ part_buf,     // [SPLIT_K, M, N_total] FP32
    int32_t* __restrict__ locks,      // [N_total / 64]
    int M,
    int G,
    int R,
    int D) {
    constexpr int BN = 64;
    constexpr int BK = 128;
    constexpr int STAGES = 3;
    constexpr int MT = BT / 8;

    const int pid_n = blockIdx.x;
    const int pid_s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;     // 0..3 -> owns 16 rows each
    const int lane = tid & 31;
    const int group_id = lane >> 2;   // 0..7
    const int tid4 = lane & 3;        // 0..3

    const int N_total = G * R;
    const int n_base = pid_n * BN;
    const int g = n_base / R;
    const int ks = D / SPLIT_K;       // multiple of 256
    const int k_base = pid_s * ks;
    const int n_k_steps = ks / BK;
    const int s_stride = D >> 5;      // multiple of 8

    __shared__ union {
        struct {
            uint8_t w[STAGES][BN][BK];       // 24,576 B
            __nv_bfloat16 x[STAGES][BT][BK]; //  6,144 B (BT=8) or 12,288 B (BT=16)
            uint8_t s[2][BN][8];             //  1,024 B (2 BK=128 steps = 256 K-cols)
        } tiles;
        float out_f32[BT][BN];               //  2,048 B or 4,096 B
    } smem;
    __shared__ int s_last;

    const uint8_t* w_base_ptr = w_ptr + static_cast<int64_t>(n_base) * D;
    const uint8_t* s_base_ptr = s_ptr + static_cast<int64_t>(n_base) * s_stride;
    const __nv_bfloat16* x_g_ptr = x_ptr + static_cast<int64_t>(g) * stride_xg;

    float acc[MT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    auto issue_stage = [&](int stage, int k_step) {
        const int k_col = k_base + k_step * BK;
        // W[64, 128] uint8 = 512 chunks of 16B -> 4 per thread, swz8
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx = tid + it * 128;
            int r = idx >> 3;   // 0..63
            int c = idx & 7;    // 0..7
            int sc = swz8(r, c);
            cp_async_cg_16(
                &smem.tiles.w[stage][r][sc * 16],
                w_base_ptr + static_cast<int64_t>(r) * D + k_col + c * 16,
                true);
        }
        // X[BT, 128] bf16 = BT * 16 chunks of 16B -> 1 (BT=8) or 2 (BT=16) per thread
        constexpr int X_ITERS = (BT * 16) / 128;
        #pragma unroll
        for (int it = 0; it < X_ITERS; ++it) {
            int idx = tid + it * 128;
            int r = idx >> 4;
            int c = idx & 15;
            bool valid = r < M;
            int safe_r = valid ? r : 0;
            int sc = swz8(r, c);
            cp_async_ca_16(
                &smem.tiles.x[stage][r][sc * 8],
                x_g_ptr + static_cast<int64_t>(safe_r) * stride_xm + k_col + c * 8,
                valid);
        }
        // Async 8B scale prefetch every 2 k_steps (256 K-cols = 8 scale bytes per row)
        if ((k_step & 1) == 0 && tid < BN) {
            int s_slot = (k_step >> 1) & 1;
            cp_async_ca_8(
                &smem.tiles.s[s_slot][tid][0],
                s_base_ptr + static_cast<int64_t>(tid) * s_stride + (k_col >> 5),
                true);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    if (n_k_steps > 1) {
        issue_stage(1, 1);
    }

    const int row0 = warp_id * 16 + group_id;
    const int row1 = row0 + 8;
    const int x_r8 = lane & 7;
    const int x_c_off = (lane >> 3) & 1;
    const int x_r16 = ((lane >> 4) << 3) + (lane & 7);

    int cur = 0;
    for (int k_step = 0; k_step < n_k_steps; ++k_step) {
        if (k_step + 2 < n_k_steps) {
            int nxt = (cur + 2 >= STAGES) ? (cur + 2 - STAGES) : (cur + 2);
            issue_stage(nxt, k_step + 2);
            cp_async_wait<2>();
        } else if (k_step + 1 < n_k_steps) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int s_slot = (k_step >> 1) & 1;
        const int s_base_idx = (k_step & 1) << 2;  // 0 or 4

        // 4 E8M0 blocks x 2 k_subs = 8 m16n8k16 steps per BK=128
        #pragma unroll
        for (int k_blk = 0; k_blk < 4; ++k_blk) {
            uint32_t s0_bf = e8m0_to_bf16x2(smem.tiles.s[s_slot][row0][s_base_idx + k_blk]);
            uint32_t s1_bf = e8m0_to_bf16x2(smem.tiles.s[s_slot][row1][s_base_idx + k_blk]);

            #pragma unroll
            for (int k_sub = 0; k_sub < 2; ++k_sub) {
                int wc = k_blk * 2 + k_sub;  // 0..7
                int sc0 = swz8(row0, wc);
                int sc1 = swz8(row1, wc);
                const uint8_t* w0p = &smem.tiles.w[cur][row0][sc0 * 16];
                const uint8_t* w1p = &smem.tiles.w[cur][row1][sc1 * 16];

                uint16_t p00 = *reinterpret_cast<const uint16_t*>(w0p + 2 * tid4);
                uint16_t p02 = *reinterpret_cast<const uint16_t*>(w0p + 2 * tid4 + 8);
                uint16_t p10 = *reinterpret_cast<const uint16_t*>(w1p + 2 * tid4);
                uint16_t p12 = *reinterpret_cast<const uint16_t*>(w1p + 2 * tid4 + 8);

                uint32_t a0, a1, a2, a3;
                e4m3x4_to_bf16x2_scaled(
                    static_cast<uint32_t>(p00) | (static_cast<uint32_t>(p02) << 16), s0_bf, a0, a2);
                e4m3x4_to_bf16x2_scaled(
                    static_cast<uint32_t>(p10) | (static_cast<uint32_t>(p12) << 16), s1_bf, a1, a3);

                int x_chunk = wc * 2 + x_c_off;
                if constexpr (BT == 8) {
                    int xc = swz8(x_r8, x_chunk);
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, &smem.tiles.x[cur][x_r8][xc * 8]);
                    mma_m16n8k16_bf16(
                        acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                        a0, a1, a2, a3, b0, b1,
                        acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                } else {
                    int xc = swz8(x_r16, x_chunk);
                    uint32_t b00, b01, b10, b11;
                    ldmatrix_x4(b00, b01, b10, b11, &smem.tiles.x[cur][x_r16][xc * 8]);
                    mma_m16n8k16_bf16(
                        acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                        a0, a1, a2, a3, b00, b01,
                        acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                    mma_m16n8k16_bf16(
                        acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                        a0, a1, a2, a3, b10, b11,
                        acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
                }
            }
        }

        cur = (cur + 1 == STAGES) ? 0 : (cur + 1);
        if (k_step + 1 < n_k_steps) {
            __syncthreads();
        }
    }

    // Transpose accumulators to coalesced [M, 64] in shared memory
    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int m0 = mt * 8 + 2 * tid4;
        int m1 = m0 + 1;
        smem.out_f32[m0][row0] = acc[mt][0];
        smem.out_f32[m1][row0] = acc[mt][1];
        smem.out_f32[m0][row1] = acc[mt][2];
        smem.out_f32[m1][row1] = acc[mt][3];
    }
    __syncthreads();

    const int elems = M * BN;
    if constexpr (SPLIT_K == 1) {
        for (int idx = tid; idx < elems; idx += 128) {
            int m = idx >> 6;
            int n64 = idx & 63;
            out_ptr[static_cast<int64_t>(m) * N_total + n_base + n64] =
                __float2bfloat16_rn(smem.out_f32[m][n64]);
        }
        return;
    }

    // Vectorized 128-bit float4 .cg stores to L2 (4x fewer STG.STRONG.GPU!)
    const int vecs = M * (BN / 4);  // 16 float4 per row
    for (int idx = tid; idx < vecs; idx += 128) {
        int m = idx >> 4;
        int n64 = (idx & 15) << 2;
        float4 v = *reinterpret_cast<const float4*>(&smem.out_f32[m][n64]);
        float4* dst = reinterpret_cast<float4*>(
            &part_buf[(static_cast<int64_t>(pid_s) * M + m) * N_total + n_base + n64]);
        asm("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};"
            :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        int prev = atomic_add_acq_rel_gpu(&locks[pid_n], 1);
        s_last = (prev == SPLIT_K - 1) ? 1 : 0;
    }
    __syncthreads();
    if (s_last == 0) return;

    if (tid == 0) {
        st_cg_s32(&locks[pid_n], 0);
    }

    // Last CTA: vectorized 128-bit float4 __ldcg across SPLIT_K slices (4x fewer LDG!)
    for (int idx = tid; idx < vecs; idx += 128) {
        int m = idx >> 4;
        int n64 = (idx & 15) << 2;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int s = 0; s < SPLIT_K; ++s) {
            const float4* src = reinterpret_cast<const float4*>(
                &part_buf[(static_cast<int64_t>(s) * M + m) * N_total + n_base + n64]);
            float4 v = __ldcg(src);
            s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
        }
        uint2 out4;
        out4.x = pack_bf16x2(__float2bfloat16_rn(s0), __float2bfloat16_rn(s1));
        out4.y = pack_bf16x2(__float2bfloat16_rn(s2), __float2bfloat16_rn(s3));
        *reinterpret_cast<uint2*>(&out_ptr[static_cast<int64_t>(m) * N_total + n_base + n64]) = out4;
    }
}

// ============================================================================
// 2. Prefill kernel v3: WARPS_M=1, WARPS_N=4 (128 threads, ZERO redundant W decode!)
//    - M <= 256: BM=32, BN=64,  BK=64, STAGES=3 (W_M=32, W_N=16 -> 16 acc regs, 4 CTAs/SM)
//    - M >  256: BM=64, BN=128, BK=64, STAGES=3 (W_M=64, W_N=32 -> 64 acc regs, 3 CTAs/SM)
//    Pre-scaled E4M3->BF16x2 eliminates tmp regs & post-scale FMAs; ldmatrix.x4 shared
//    across WM_TILES halves X SMEM reads!
// ============================================================================
template <int BM, int BN, int MIN_BLKS>
__global__ void __launch_bounds__(128, MIN_BLKS)
wo_a_prefill_v3_sm80_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    int64_t stride_xm,
    int64_t stride_xg,
    const uint8_t* __restrict__ w_ptr,
    const uint8_t* __restrict__ s_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int M,
    int G,
    int R,
    int D) {
    constexpr int BK = 64;
    constexpr int STAGES = 3;
    constexpr int THREADS = 128;
    constexpr int WARPS_N = 4;
    constexpr int W_N = BN / WARPS_N;       // 16 (BN=64) or 32 (BN=128)
    constexpr int WM_TILES = W_N / 16;      // 1 or 2
    constexpr int WN_TILES = BM / 8;        // 4 (BM=32) or 8 (BM=64)
    constexpr int GROUP_M = 8;

    const int N_total = G * R;
    const int num_m = (M + BM - 1) / BM;
    const int num_n = N_total / BN;

    // L2-friendly Group-M CTA swizzle
    const int pid = blockIdx.x;
    const int num_pid_in_group = GROUP_M * num_n;
    const int group_cta = pid / num_pid_in_group;
    const int first_pid_m = group_cta * GROUP_M;
    const int group_size_m = (num_m - first_pid_m < GROUP_M) ? (num_m - first_pid_m) : GROUP_M;
    const int pid_m = first_pid_m + (pid % group_size_m);
    const int pid_n = (pid % num_pid_in_group) / group_size_m;

    const int tid = threadIdx.x;
    const int wn = tid >> 5;                // 0..3 (along N; WARPS_M = 1!)
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;

    const int m_base = pid_m * BM;
    const int n_base = pid_n * BN;
    const int g = n_base / R;
    const int n_k_steps = D / BK;
    const int s_stride = D >> 5;

    union SmemLayout {
        struct {
            uint8_t w[STAGES][BN][BK];
            __nv_bfloat16 x[STAGES][BM][BK];
            uint8_t s[2][BN][8];
        } tiles;
        __nv_bfloat16 out_tile[BM][BN];
    };
    extern __shared__ uint8_t smem_raw[];
    SmemLayout& smem = *reinterpret_cast<SmemLayout*>(smem_raw);

    const uint8_t* w_base_ptr = w_ptr + static_cast<int64_t>(n_base) * D;
    const uint8_t* s_base_ptr = s_ptr + static_cast<int64_t>(n_base) * s_stride;
    const __nv_bfloat16* x_g_ptr = x_ptr + static_cast<int64_t>(g) * stride_xg;

    float acc[WM_TILES][WN_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    constexpr int W_CHUNKS = (BN * BK) / 16;
    constexpr int X_CHUNKS = (BM * BK * 2) / 16;
    constexpr int W_ITERS = W_CHUNKS / THREADS;    // 2 (BN=64) or 4 (BN=128)
    constexpr int X_ITERS = X_CHUNKS / THREADS;    // 2 (BM=32) or 4 (BM=64)

    auto issue_stage = [&](int stage, int k_step) {
        const int k_col = k_step * BK;
        #pragma unroll
        for (int it = 0; it < W_ITERS; ++it) {
            int idx = tid + it * THREADS;
            int r = idx >> 2;
            int c = idx & 3;
            int sc = swz4(r, c);
            cp_async_cg_16(
                &smem.tiles.w[stage][r][sc * 16],
                w_base_ptr + static_cast<int64_t>(r) * D + k_col + c * 16,
                true);
        }
        #pragma unroll
        for (int it = 0; it < X_ITERS; ++it) {
            int idx = tid + it * THREADS;
            int r = idx >> 3;
            int c = idx & 7;
            int gm = m_base + r;
            bool valid = gm < M;
            int safe_gm = valid ? gm : 0;
            int sc = swz8(r, c);
            cp_async_ca_16(
                &smem.tiles.x[stage][r][sc * 8],
                x_g_ptr + static_cast<int64_t>(safe_gm) * stride_xm + k_col + c * 8,
                valid);
        }
        if ((k_step & 3) == 0 && tid < BN) {
            int s_slot = (k_step >> 2) & 1;
            cp_async_ca_8(
                &smem.tiles.s[s_slot][tid][0],
                s_base_ptr + static_cast<int64_t>(tid) * s_stride + (k_col >> 5),
                true);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    if (n_k_steps > 1) {
        issue_stage(1, 1);
    }

    const int x_r16 = ((lane >> 4) << 3) + (lane & 7);
    const int x_c_off = (lane >> 3) & 1;

    int cur = 0;
    for (int k_step = 0; k_step < n_k_steps; ++k_step) {
        if (k_step + 2 < n_k_steps) {
            int nxt = (cur + 2 >= STAGES) ? (cur + 2 - STAGES) : (cur + 2);
            issue_stage(nxt, k_step + 2);
            cp_async_wait<2>();
        } else if (k_step + 1 < n_k_steps) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int s_slot = (k_step >> 2) & 1;
        const int s_base_idx = (k_step & 3) * 2;

        #pragma unroll
        for (int k_blk = 0; k_blk < 2; ++k_blk) {
            uint32_t s0_bf[WM_TILES];
            uint32_t s1_bf[WM_TILES];
            #pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                int r0 = wn * W_N + mi * 16 + group_id;
                s0_bf[mi] = e8m0_to_bf16x2(smem.tiles.s[s_slot][r0][s_base_idx + k_blk]);
                s1_bf[mi] = e8m0_to_bf16x2(smem.tiles.s[s_slot][r0 + 8][s_base_idx + k_blk]);
            }

            #pragma unroll
            for (int k_sub = 0; k_sub < 2; ++k_sub) {
                int wc = k_blk * 2 + k_sub;
                // Pre-decode all WM_TILES (1 or 2) scaled BF16 weight fragments once,
                // then share every ldmatrix.x4 X fragment across all WM_TILES!
                uint32_t a[WM_TILES][4];
                #pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    int r0 = wn * W_N + mi * 16 + group_id;
                    int r1 = r0 + 8;
                    int sc0 = swz4(r0, wc);
                    int sc1 = swz4(r1, wc);
                    const uint8_t* w0p = &smem.tiles.w[cur][r0][sc0 * 16];
                    const uint8_t* w1p = &smem.tiles.w[cur][r1][sc1 * 16];

                    uint16_t p00 = *reinterpret_cast<const uint16_t*>(w0p + 2 * tid4);
                    uint16_t p02 = *reinterpret_cast<const uint16_t*>(w0p + 2 * tid4 + 8);
                    uint16_t p10 = *reinterpret_cast<const uint16_t*>(w1p + 2 * tid4);
                    uint16_t p12 = *reinterpret_cast<const uint16_t*>(w1p + 2 * tid4 + 8);

                    e4m3x4_to_bf16x2_scaled(
                        static_cast<uint32_t>(p00) | (static_cast<uint32_t>(p02) << 16),
                        s0_bf[mi], a[mi][0], a[mi][2]);
                    e4m3x4_to_bf16x2_scaled(
                        static_cast<uint32_t>(p10) | (static_cast<uint32_t>(p12) << 16),
                        s1_bf[mi], a[mi][1], a[mi][3]);
                }

                int x_chunk = wc * 2 + x_c_off;
                #pragma unroll
                for (int ni2 = 0; ni2 < WN_TILES / 2; ++ni2) {
                    int xr = ni2 * 16 + x_r16;
                    int xc = swz8(xr, x_chunk);
                    uint32_t b00, b01, b10, b11;
                    ldmatrix_x4(b00, b01, b10, b11, &smem.tiles.x[cur][xr][xc * 8]);

                    int n0 = ni2 * 2;
                    int n1 = n0 + 1;
                    #pragma unroll
                    for (int mi = 0; mi < WM_TILES; ++mi) {
                        mma_m16n8k16_bf16(
                            acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3],
                            a[mi][0], a[mi][1], a[mi][2], a[mi][3], b00, b01,
                            acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3]);
                        mma_m16n8k16_bf16(
                            acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3],
                            a[mi][0], a[mi][1], a[mi][2], a[mi][3], b10, b11,
                            acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3]);
                    }
                }
            }
        }

        cur = (cur + 1 == STAGES) ? 0 : (cur + 1);
        if (k_step + 1 < n_k_steps) {
            __syncthreads();
        }
    }

    // Coalesced BF16 store via shared memory
    __syncthreads();
    #pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        int n0 = wn * W_N + mi * 16 + group_id;
        int n1 = n0 + 8;
        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            int m0 = ni * 8 + 2 * tid4;
            int m1 = m0 + 1;
            smem.out_tile[m0][n0] = __float2bfloat16_rn(acc[mi][ni][0]);
            smem.out_tile[m1][n0] = __float2bfloat16_rn(acc[mi][ni][1]);
            smem.out_tile[m0][n1] = __float2bfloat16_rn(acc[mi][ni][2]);
            smem.out_tile[m1][n1] = __float2bfloat16_rn(acc[mi][ni][3]);
        }
    }
    __syncthreads();

    constexpr int VEC_PER_ROW = BN / 8;
    constexpr int TOTAL_VECS = BM * VEC_PER_ROW;
    for (int idx = tid; idx < TOTAL_VECS; idx += THREADS) {
        int mr = idx / VEC_PER_ROW;
        int nc = (idx % VEC_PER_ROW) * 8;
        int gm = m_base + mr;
        if (gm < M) {
            *reinterpret_cast<uint4*>(&out_ptr[static_cast<int64_t>(gm) * N_total + n_base + nc]) =
                *reinterpret_cast<const uint4*>(&smem.out_tile[mr][nc]);
        }
    }
}

void wo_a_grouped_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor scale,
    torch::Tensor out,
    torch::Tensor part_buf,
    torch::Tensor locks) {
    const int M = static_cast<int>(x.size(0));
    const int G = static_cast<int>(x.size(1));
    const int D = static_cast<int>(x.size(2));
    const int N_total = static_cast<int>(weight.size(0));
    const int R = N_total / G;
    if (M == 0) return;

    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.stride(2) == 1);
    TORCH_CHECK((x.stride(0) % 8 == 0) && (x.stride(1) % 8 == 0), "x strides must be 16B aligned");
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == torch::kUInt8 && weight.is_contiguous());
    TORCH_CHECK(scale.is_cuda() && scale.scalar_type() == torch::kUInt8 && scale.is_contiguous());
    TORCH_CHECK(R % 128 == 0 && D % 256 == 0, "R % 128 == 0 and D % 256 == 0 required");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (M <= 16) {
        auto launch_dec = [&](auto bt_tag, auto sk_tag) {
            constexpr int BT_C = decltype(bt_tag)::value;
            constexpr int SK_C = decltype(sk_tag)::value;
            dim3 grid(N_total / 64, SK_C);
            dim3 block(128);
            static bool dec_attr = false;
            if (!dec_attr) {
                cudaFuncSetAttribute(
                    wo_a_decode_v3_sm80_kernel<BT_C, SK_C>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared);
                dec_attr = true;
            }
            wo_a_decode_v3_sm80_kernel<BT_C, SK_C><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                x.stride(0), x.stride(1),
                weight.data_ptr<uint8_t>(), scale.data_ptr<uint8_t>(),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                part_buf.data_ptr<float>(), locks.data_ptr<int32_t>(),
                M, G, R, D);
        };
        auto disp_sk = [&](auto bt_tag) {
            if (D % 2048 == 0) {
                launch_dec(bt_tag, std::integral_constant<int, 8>{});
            } else if (D % 1024 == 0) {
                launch_dec(bt_tag, std::integral_constant<int, 4>{});
            } else {
                launch_dec(bt_tag, std::integral_constant<int, 1>{});
            }
        };
        if (M <= 8) disp_sk(std::integral_constant<int, 8>{});
        else        disp_sk(std::integral_constant<int, 16>{});
    } else if (M <= 256) {
        constexpr size_t SMEM_SMALL = 3 * (64 * 64 + 32 * 64 * 2) + 2 * 64 * 8;  // 25,600 B
        int num_m = (M + 31) / 32;
        int num_n = N_total / 64;
        dim3 grid(num_m * num_n);
        dim3 block(128);
        wo_a_prefill_v3_sm80_kernel<32, 64, 4><<<grid, block, SMEM_SMALL, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            x.stride(0), x.stride(1),
            weight.data_ptr<uint8_t>(), scale.data_ptr<uint8_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            M, G, R, D);
    } else {
        constexpr size_t SMEM_LARGE = 3 * (128 * 64 + 64 * 64 * 2) + 2 * 128 * 8;  // 51,200 B
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(
                wo_a_prefill_v3_sm80_kernel<64, 128, 3>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(SMEM_LARGE));
            cudaFuncSetAttribute(
                wo_a_prefill_v3_sm80_kernel<64, 128, 3>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared);
            attr_set = true;
        }
        int num_m = (M + 63) / 64;
        int num_n = N_total / 128;
        dim3 grid(num_m * num_n);
        dim3 block(128);
        wo_a_prefill_v3_sm80_kernel<64, 128, 3><<<grid, block, SMEM_LARGE, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            x.stride(0), x.stride(1),
            weight.data_ptr<uint8_t>(), scale.data_ptr<uint8_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            M, G, R, D);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace decops
