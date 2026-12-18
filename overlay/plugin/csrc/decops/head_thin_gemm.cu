// SPDX-License-Identifier: Apache-2.0
// Skinny-M BF16 -> FP32 (or BF16) Thin GEMM on sm_80 (CMP 170HX) for wide heads:
//   - lm_head:         N = 32320, K = 5120, M <= 32, out_dtype = float32
//   - markov_w2_slice: N = 32320, K = 256,  M <= 16, out_dtype = float32 / bfloat16
//
// SPLIT_K = 1 (505 CTAs at BN = 64 -> zero split-K scratch or reduce launch),
// 3-stage cp.async.cg (bypass L1 on streaming W) + cp.async.ca (keep X hot in L1),
// mma.sync.m16n8k16.bf16 with W as A (16 rows/warp) and X as B (8 tokens, exact n8),
// coalesced 128-bit float4 / uint4 epilogue via shared memory.

#include "common_sm80.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

namespace decops {

template <int BT, int STAGES, bool OUT_FP32>
__global__ void __launch_bounds__(128, 3) bf16_thin_gemm_sm80_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    int64_t x_stride,
    const __nv_bfloat16* __restrict__ w_ptr,
    void* __restrict__ out_ptr,
    int M,
    int N,
    int K) {
    constexpr int BN = 64;
    constexpr int BK = 128;
    constexpr int MT = BT / 8;

    const int pid_n = blockIdx.x;
    const int n_base = pid_n * BN;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const int n_k_steps = K / BK;

    extern __shared__ char raw_smem[];
    __nv_bfloat16* smem_w = reinterpret_cast<__nv_bfloat16*>(raw_smem);
    __nv_bfloat16* smem_x = smem_w + STAGES * BN * BK;

    auto w_tile = [&](int st, int r, int c_chunk) -> __nv_bfloat16* {
        return smem_w + ((st * BN + r) * BK + swz8(r, c_chunk) * 8);
    };
    auto x_tile = [&](int st, int r, int c_chunk) -> __nv_bfloat16* {
        return smem_x + ((st * BT + r) * BK + swz8(r, c_chunk) * 8);
    };

    float acc[MT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    auto issue_stage = [&](int stage, int k_step) {
        const int k_col = k_step * BK;
        // W[64, 128] BF16 = 64 * 16 = 1024 chunks of 16B -> 8 per thread
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int idx = it * 128 + tid;
            int r = idx >> 4;
            int c = idx & 15;
            int gn = n_base + r;
            bool valid = gn < N;
            int safe_n = valid ? gn : 0;
            cp_async_cg_16(
                w_tile(stage, r, c),
                w_ptr + static_cast<int64_t>(safe_n) * K + k_col + c * 8,
                valid);
        }
        // X[BT, 128] BF16 = BT * 16 chunks of 16B
        constexpr int X_ITERS = (BT * 16) / 128;
        #pragma unroll
        for (int it = 0; it < X_ITERS; ++it) {
            int idx = it * 128 + tid;
            int r = idx >> 4;
            int c = idx & 15;
            bool valid = r < M;
            int safe_r = valid ? r : 0;
            cp_async_ca_16(
                x_tile(stage, r, c),
                x_ptr + static_cast<int64_t>(safe_r) * x_stride + k_col + c * 8,
                valid);
        }
        cp_async_commit();
    };

    // Prologue: fill STAGES - 1 stages
    constexpr int PREFETCH = STAGES - 1;
    #pragma unroll
    for (int s = 0; s < PREFETCH; ++s) {
        if (s < n_k_steps) {
            issue_stage(s, s);
        }
    }

    const int w_ld_r = warp_id * 16 + (lane & 15);
    const int w_ld_c_off = lane >> 4;
    const int x_ld_r8 = lane & 7;
    const int x_ld_c_off = (lane >> 3) & 1;

    for (int k_step = 0; k_step < n_k_steps; ++k_step) {
        const int cur = k_step % STAGES;
        const int nxt_step = k_step + PREFETCH;
        if (nxt_step < n_k_steps) {
            issue_stage(nxt_step % STAGES, nxt_step);
            cp_async_wait<PREFETCH>();
        } else {
            int remain = n_k_steps - 1 - k_step;
            if (remain == 1) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
        }
        __syncthreads();

        // 8 steps of k = 16 inside BK = 128
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, w_tile(cur, w_ld_r, ks * 2 + w_ld_c_off));

            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, x_tile(cur, mt * 8 + x_ld_r8, ks * 2 + x_ld_c_off));
                mma_m16n8k16_bf16(
                    acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]);
            }
        }
        __syncthreads();
    }

    // Coalesced epilogue via shared memory (reusing raw_smem)
    if constexpr (OUT_FP32) {
        float* out_smem = reinterpret_cast<float*>(raw_smem);
        const int n0 = warp_id * 16 + group_id;
        const int n1 = n0 + 8;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int m0 = mt * 8 + 2 * tid4;
            int m1 = m0 + 1;
            out_smem[m0 * BN + n0] = acc[mt][0];
            out_smem[m1 * BN + n0] = acc[mt][1];
            out_smem[m0 * BN + n1] = acc[mt][2];
            out_smem[m1 * BN + n1] = acc[mt][3];
        }
        __syncthreads();

        float* g_out = static_cast<float*>(out_ptr);
        // 16 float4 (64 floats) per row
        const int total_vec = M * (BN / 4);
        for (int idx = tid; idx < total_vec; idx += 128) {
            int m = idx >> 4;
            int nc = (idx & 15) * 4;
            int gn = n_base + nc;
            if (gn + 3 < N) {
                *reinterpret_cast<float4*>(&g_out[static_cast<int64_t>(m) * N + gn]) =
                    *reinterpret_cast<const float4*>(&out_smem[m * BN + nc]);
            } else {
                for (int i = 0; i < 4; ++i) {
                    if (gn + i < N) {
                        g_out[static_cast<int64_t>(m) * N + gn + i] = out_smem[m * BN + nc + i];
                    }
                }
            }
        }
    } else {
        __nv_bfloat16* out_smem = reinterpret_cast<__nv_bfloat16*>(raw_smem);
        const int n0 = warp_id * 16 + group_id;
        const int n1 = n0 + 8;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int m0 = mt * 8 + 2 * tid4;
            int m1 = m0 + 1;
            out_smem[m0 * BN + n0] = __float2bfloat16_rn(acc[mt][0]);
            out_smem[m1 * BN + n0] = __float2bfloat16_rn(acc[mt][1]);
            out_smem[m0 * BN + n1] = __float2bfloat16_rn(acc[mt][2]);
            out_smem[m1 * BN + n1] = __float2bfloat16_rn(acc[mt][3]);
        }
        __syncthreads();

        __nv_bfloat16* g_out = static_cast<__nv_bfloat16*>(out_ptr);
        const int total_vec = M * (BN / 8);
        for (int idx = tid; idx < total_vec; idx += 128) {
            int m = idx >> 3;
            int nc = (idx & 7) * 8;
            int gn = n_base + nc;
            if (gn + 7 < N) {
                *reinterpret_cast<uint4*>(&g_out[static_cast<int64_t>(m) * N + gn]) =
                    *reinterpret_cast<const uint4*>(&out_smem[m * BN + nc]);
            } else {
                for (int i = 0; i < 8; ++i) {
                    if (gn + i < N) {
                        g_out[static_cast<int64_t>(m) * N + gn + i] = out_smem[m * BN + nc + i];
                    }
                }
            }
        }
    }
}

void bf16_thin_gemm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor out) {
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(weight.size(0));
    if (M == 0) return;

    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.stride(1) == 1);
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == torch::kBFloat16 && weight.is_contiguous());
    TORCH_CHECK(out.is_cuda() && out.is_contiguous());
    TORCH_CHECK(M <= 32 && K % 128 == 0 && x.stride(0) % 8 == 0);
    const bool out_fp32 = (out.scalar_type() == torch::kFloat32);
    TORCH_CHECK(out_fp32 || out.scalar_type() == torch::kBFloat16, "out must be FP32 or BF16");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((N + 63) / 64);
    dim3 block(128);

    auto launch = [&](auto bt_tag, auto st_tag, auto fp32_tag) {
        constexpr int BT_C = decltype(bt_tag)::value;
        constexpr int ST_C = decltype(st_tag)::value;
        constexpr bool F32_C = decltype(fp32_tag)::value;
        const size_t smem_bytes = static_cast<size_t>(ST_C) * (64 + BT_C) * 128 * sizeof(__nv_bfloat16);
        auto kernel = bf16_thin_gemm_sm80_kernel<BT_C, ST_C, F32_C>;
        if constexpr (ST_C * (64 + BT_C) * 128 * sizeof(__nv_bfloat16) > 48 * 1024) {
            static bool attr_set = false;
            if (!attr_set) {
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(smem_bytes));
                attr_set = true;
            }
        }
        kernel<<<grid, block, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            x.stride(0),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
            out.data_ptr(),
            M, N, K);
    };

    const bool use_3stage = (K >= 384);
    auto dispatch_st = [&](auto bt_tag) {
        if (use_3stage) {
            if (out_fp32) launch(bt_tag, std::integral_constant<int, 3>{}, std::true_type{});
            else          launch(bt_tag, std::integral_constant<int, 3>{}, std::false_type{});
        } else {
            if (out_fp32) launch(bt_tag, std::integral_constant<int, 2>{}, std::true_type{});
            else          launch(bt_tag, std::integral_constant<int, 2>{}, std::false_type{});
        }
    };

    if (M <= 8) {
        dispatch_st(std::integral_constant<int, 8>{});
    } else if (M <= 16) {
        dispatch_st(std::integral_constant<int, 16>{});
    } else {
        dispatch_st(std::integral_constant<int, 32>{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace decops
