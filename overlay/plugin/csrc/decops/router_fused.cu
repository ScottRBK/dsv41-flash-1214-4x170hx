// SPDX-License-Identifier: Apache-2.0
// v6 Exact-FP64 Single-launch fused MoE Gate + Top-K Route (M <= 64) and
// Exact-IEEE Fast Warp-Register Top-K Route (M > 64) for DeepSeek-V4.1-Flash
// on sm_80 (CMP 170HX / GA100, 74 SMs, 13.0 TFLOPS FP64 Tensor Cores).
//
// Precision fix over v5:
//   - Phase 1 GEMM uses native sm_80 FP64 Tensor Cores (`mma.m8n8k4.f64`) on
//     exact BF16->FP64 operands, FP64 warp reduction, and FP64 L2 `part_buf`
//     (matching `sm80_gate_gemv` & `x.double() @ w.double().T` bit-for-bit,
//     even under 1000x LLM outlier channels, with zero extra VRAM!).
//   - Phase 3 selection & `fast_route` use exact IEEE `exact_sqrt_softplus_f32`
//     (`__fsqrt_rn(x > 20.0f ? x : log1pf(expf(x)))`, compiled without FTZ),
//     matching `sm80_route.py` / `sm80_route_gluon.py` / `sm80_moe.py`
//     bit-for-bit instead of approximate MUFU `__expf`/`__logf`/`sqrt.approx`.
//   - Top-K routing weights use exact FP64 `sqrt_softplus_f64` directly on the
//     exact FP64 logits `my_l64` (matching `sm80_route_gluon.py` without any
//     second recompute pass!).

#include "common_sm80.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <climits>
#include <cmath>

namespace decops {

__device__ __forceinline__ void st_cg_f64_relaxed(double* addr, double val) {
    asm("st.global.cg.f64 [%0], %1;" :: "l"(addr), "d"(val));
}

__device__ __forceinline__ int32_t score_to_order_s32(float biased) {
    int32_t bits = __float_as_int(biased);
    int32_t o = bits ^ ((bits >> 31) & 0x7FFFFFFF);
    return isnan(biased) ? 0x7FFFFFFF : o;
}

__device__ __forceinline__ float exact_sqrt_softplus_f32(float x) {
    // Exact match to sm80_route.py & sm80_route_gluon.py (compiled without FTZ):
    //   sqrt_rn(x > 20.0f ? x : log1pf(expf(x)))
    // Preserves NaN (x > 20.0f is false -> log1pf(expf(NaN)) = NaN) and +Inf.
    float sp = (x > 20.0f) ? x : log1pf(expf(x));
    return __fsqrt_rn(sp);
}

__device__ __forceinline__ double sqrt_softplus_f64(double lg) {
    double sp = fmax(lg, 0.0) + log1p(exp(-fabs(lg)));
    return sqrt(sp);
}

// 256 threads (8 warps), BT = 8 ALWAYS -> <= 1 token per warp in Phase 3!
// Phase 1 accumulates W[BLOCK_E, K] @ X[BT, K]^T in exact IEEE FP64 on GA100
// FP64 Tensor Cores (`mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64`).
template <int BLOCK_E, int SPLIT_K, int E_CONST, int TOP_K,
          bool HAS_VL, bool TOK_I64, bool HAS_ROW_MASK>
__global__ void __launch_bounds__(256, 1) fused_gate_route_v6_sm80_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    int64_t x_stride,
    const __nv_bfloat16* __restrict__ w_ptr,
    const float* __restrict__ bias_ptr,
    const float* __restrict__ bias_vl_ptr,
    const void* __restrict__ token_ptr,
    const int8_t* __restrict__ row_live_ptr,
    double* __restrict__ part_buf,     // [SPLIT_K, M, E] FP64 in L2
    int32_t* __restrict__ locks,       // [8] (one per M-block of 8 tokens)
    float* __restrict__ out_weights,   // [M, TOP_K]
    int32_t* __restrict__ out_ids,     // [M, TOP_K]
    int M,
    int K,
    int64_t sentinel_lo,
    int64_t sentinel_hi,
    float scale,
    double eps) {
    constexpr int BT = 8;
    constexpr int BLOCK_K = 128;
    constexpr int STAGES = 3;
    constexpr int NB_E = E_CONST / BLOCK_E;
    constexpr int MAX_R = (E_CONST + 31) / 32;
    constexpr int WARPS_E = BLOCK_E / 16;  // 2 for BE=32, 1 for BE=16
    constexpr int WARPS_K = 8 / WARPS_E;   // 4 for BE=32, 8 for BE=16

    const int e_blk = blockIdx.x;
    const int k_split = blockIdx.y;
    const int m_blk = blockIdx.z;
    const int m_off = m_blk * BT;
    const int m_end = (m_off + BT < M) ? (m_off + BT) : M;
    const int m_cnt = m_end - m_off;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;          // 0..7
    const int lane = tid & 31;
    const int group_id = lane >> 2;        // 0..7
    const int tid4 = lane & 3;             // 0..3
    const int we = (WARPS_E == 2) ? (warp_id >> 2) : 0;  // 0..1 (BE=32) or 0 (BE=16)
    const int wk = (WARPS_E == 2) ? (warp_id & 3) : warp_id;  // 0..3 or 0..7

    const int total_chunks = K / BLOCK_K;
    const int c_start = (k_split * total_chunks) / SPLIT_K;
    const int c_end = ((k_split + 1) * total_chunks) / SPLIT_K;
    const int k_base = c_start * BLOCK_K;
    const int n_k_steps = c_end - c_start;

    __shared__ union {
        struct {
            __nv_bfloat16 w[STAGES][BLOCK_E][BLOCK_K];  // 24 KB (BE=32) or 12 KB (BE=16)
            __nv_bfloat16 x[STAGES][BT][BLOCK_K];       //  6 KB
        } tiles;
        double warp_red[WARPS_K][WARPS_E][BT][16];      //  8 KB (fits inside union!)
    } smem;
    __shared__ int s_last;

    const __nv_bfloat16* w_base_ptr = w_ptr + static_cast<int64_t>(e_blk * BLOCK_E) * K;

    double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;

    auto issue_stage = [&](int stage, int k_step) {
        const int k_col = k_base + k_step * BLOCK_K;
        // W[BLOCK_E, 128] BF16: 512 chunks (BE=32 -> 2/thr) or 256 chunks (BE=16 -> 1/thr)
        constexpr int W_ITERS = (BLOCK_E * 16) / 256;
        #pragma unroll
        for (int it = 0; it < W_ITERS; ++it) {
            int idx = it * 256 + tid;
            int r = idx >> 4;
            int c = idx & 15;
            int sc = swz8(r, c);
            cp_async_cg_16(
                &smem.tiles.w[stage][r][sc * 8],
                w_base_ptr + static_cast<int64_t>(r) * K + k_col + c * 8,
                true);
        }
        // X[8, 128] BF16 = 128 chunks of 16B -> first 128 threads issue 1 each
        if (tid < 128) {
            int r = tid >> 4;
            int c = tid & 15;
            bool valid = r < m_cnt;
            int safe_m = valid ? (m_off + r) : 0;
            int sc = swz8(r, c);
            cp_async_ca_16(
                &smem.tiles.x[stage][r][sc * 8],
                x_ptr + static_cast<int64_t>(safe_m) * x_stride + k_col + c * 8,
                valid);
        }
        cp_async_commit();
    };

    constexpr int PREFETCH = STAGES - 1;
    #pragma unroll
    for (int s = 0; s < PREFETCH; ++s) {
        if (s < n_k_steps) issue_stage(s, s);
    }

    // 16 chunks of 8 BF16 per BLOCK_K=128 -> WARPS_K warps split chunks evenly
    constexpr int K_CHUNKS_PER_WARP = 16 / WARPS_K;  // 4 for BE=32, 2 for BE=16
    const int e_row0 = we * 16 + group_id;
    const int e_row1 = e_row0 + 8;

    for (int k_step = 0; k_step < n_k_steps; ++k_step) {
        const int cur = k_step % STAGES;
        const int nxt = k_step + PREFETCH;
        if (nxt < n_k_steps) {
            issue_stage(nxt % STAGES, nxt);
            cp_async_wait<PREFETCH>();
        } else {
            int rem = n_k_steps - 1 - k_step;
            if (rem == 1) cp_async_wait<1>();
            else          cp_async_wait<0>();
        }
        __syncthreads();

        // Exact FP64 Tensor Core DMMA (zero smem bank conflicts via swz8!)
        #pragma unroll
        for (int ci = 0; ci < K_CHUNKS_PER_WARP; ++ci) {
            const int c = wk * K_CHUNKS_PER_WARP + ci;
            const int wc0 = swz8(e_row0, c);
            const int wc1 = swz8(e_row1, c);
            const int xc  = swz8(group_id, c);

            const uint32_t w0_u = *reinterpret_cast<const uint32_t*>(
                &smem.tiles.w[cur][e_row0][wc0 * 8 + 2 * tid4]);
            const uint32_t w1_u = *reinterpret_cast<const uint32_t*>(
                &smem.tiles.w[cur][e_row1][wc1 * 8 + 2 * tid4]);
            const uint32_t x_u = *reinterpret_cast<const uint32_t*>(
                &smem.tiles.x[cur][group_id][xc * 8 + 2 * tid4]);

            const float2 w0_f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0_u));
            const float2 w1_f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1_u));
            const float2 x_f  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_u));

            const double xd0 = static_cast<double>(x_f.x);
            const double xd1 = static_cast<double>(x_f.y);
            mma_m8n8k4_f64(acc0, acc1, static_cast<double>(w0_f.x), xd0, acc0, acc1);
            mma_m8n8k4_f64(acc0, acc1, static_cast<double>(w0_f.y), xd1, acc0, acc1);
            mma_m8n8k4_f64(acc2, acc3, static_cast<double>(w1_f.x), xd0, acc2, acc3);
            mma_m8n8k4_f64(acc2, acc3, static_cast<double>(w1_f.y), xd1, acc2, acc3);
        }
        if (k_step + 1 < n_k_steps) __syncthreads();
    }

    // Reduce WARPS_K warps in FP64 shared memory -> store FP64 partial to L2
    __syncthreads();
    smem.warp_red[wk][we][2 * tid4][group_id] = acc0;
    smem.warp_red[wk][we][2 * tid4 + 1][group_id] = acc1;
    smem.warp_red[wk][we][2 * tid4][group_id + 8] = acc2;
    smem.warp_red[wk][we][2 * tid4 + 1][group_id + 8] = acc3;
    __syncthreads();

    const int elems = m_cnt * BLOCK_E;  // <= 256 (BE=32) or <= 128 (BE=16) -> <= 1 per thread!
    if (tid < elems) {
        int ml = tid / BLOCK_E;
        int el = tid % BLOCK_E;
        int w_e = el >> 4;
        int e16 = el & 15;
        double s = 0.0;
        #pragma unroll
        for (int w = 0; w < WARPS_K; ++w) {
            s += smem.warp_red[w][w_e][ml][e16];
        }
        st_cg_f64_relaxed(
            &part_buf[(static_cast<int64_t>(k_split) * M + (m_off + ml)) * E_CONST + e_blk * BLOCK_E + el],
            s);
    }

    // SINGLE global arrival barrier across all NB_E * SPLIT_K CTAs of this M-block!
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        int prev = atomic_add_acq_rel_gpu(&locks[m_blk], 1);
        s_last = (prev == NB_E * SPLIT_K - 1) ? 1 : 0;
    }
    __syncthreads();
    if (s_last == 0) return;

    if (tid == 0) {
        st_cg_s32(&locks[m_blk], 0);
    }

    // Last CTA of m_blk: 8 warps handle <= 8 tokens -> STRICTLY 1 TOKEN PER WARP!
    if (warp_id >= m_cnt) return;
    const int m = m_off + warp_id;
    const float* bptr = bias_ptr;
    if constexpr (HAS_VL) {
        int64_t tok = TOK_I64
            ? static_cast<const int64_t*>(token_ptr)[m]
            : static_cast<int64_t>(static_cast<const int32_t*>(token_ptr)[m]);
        if (tok >= sentinel_lo && tok < sentinel_hi) {
            bptr = bias_vl_ptr;
        }
    }

    double l64[MAX_R];
    float b_val[MAX_R];
    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        int e = lane + r * 32;
        b_val[r] = (e < E_CONST) ? bptr[e] : 0.0f;
        l64[r] = 0.0;
    }
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
        const double* row_p = &part_buf[(static_cast<int64_t>(s) * M + m) * E_CONST];
        #pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
            int e = lane + r * 32;
            if (e < E_CONST) {
                l64[r] += __ldcg(&row_p[e]);
            }
        }
    }

    int32_t ord[MAX_R];
    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        int e = lane + r * 32;
        if (e < E_CONST) {
            float lg = static_cast<float>(l64[r]);
            float sc = exact_sqrt_softplus_f32(lg);
            float biased = __fadd_rn(sc, b_val[r]);
            ord[r] = score_to_order_s32(biased);
        } else {
            ord[r] = INT32_MIN;
        }
    }

    int32_t my_id = 0;
    double my_l64 = 0.0;

    #pragma unroll
    for (int j = 0; j < TOP_K; ++j) {
        int32_t lmax = INT32_MIN;
        int32_t lbest_e = E_CONST;
        #pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
            if (ord[r] > lmax) {
                lmax = ord[r];
                lbest_e = lane + r * 32;
            }
        }
        int32_t wmax = redux_max_s32(lmax);
        int32_t cand = (lmax == wmax) ? lbest_e : 0x7FFFFFFF;
        int32_t pick = redux_min_s32(cand);
        if (pick >= E_CONST) pick = E_CONST - 1;

        int win_lane = pick & 31;
        int win_r = pick >> 5;
        double picked_val = 0.0;
        if (lane == win_lane) {
            #pragma unroll
            for (int r = 0; r < MAX_R; ++r) {
                if (r == win_r) {
                    picked_val = l64[r];
                    ord[r] = INT32_MIN;
                }
            }
        }
        double bcast_val = shfl_sync_f64(0xFFFFFFFFu, picked_val, win_lane);
        if (lane == j) {
            my_id = pick;
            my_l64 = bcast_val;
        }
    }

    double score = (lane < TOP_K) ? sqrt_softplus_f64(my_l64) : 0.0;
    double total = score;
    total += shfl_xor_f64(0xFFFFFFFFu, total, 4);
    total += shfl_xor_f64(0xFFFFFFFFu, total, 2);
    total += shfl_xor_f64(0xFFFFFFFFu, total, 1);

    float w32 = static_cast<float>(score / (total + eps) * static_cast<double>(scale));
    if constexpr (HAS_ROW_MASK) {
        if (row_live_ptr[m] == 0) {
            w32 = 0.0f;
            my_id = -1;
        }
    }
    if (lane < TOP_K) {
        out_weights[m * TOP_K + lane] = w32;
        out_ids[m * TOP_K + lane] = my_id;
    }
}

// Fast standalone warp-register Top-K Route kernel for prefill (M > 64) or FP32 logits.
// Uses exact IEEE `exact_sqrt_softplus_f32` -> 100% bit-identical to `sm80_route.py`.
template <int E_MAX, int TOP_K, int MAX_R, bool HAS_VL, bool TOK_I64, bool HAS_ROW_MASK, bool FP64_WEIGHTS>
__global__ void __launch_bounds__(128, 4) fast_route_f32_sm80_kernel(
    const float* __restrict__ logits_ptr,
    int64_t logits_stride,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const void* __restrict__ tokens,
    const int8_t* __restrict__ row_live,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_ids,
    int M,
    int E,
    int64_t sentinel_lo,
    int64_t sentinel_hi,
    float scale,
    double eps) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * 4 + warp_id;
    if (m >= M) return;

    const float* bptr = bias;
    if constexpr (HAS_VL) {
        int64_t tok = TOK_I64
            ? static_cast<const int64_t*>(tokens)[m]
            : static_cast<int64_t>(static_cast<const int32_t*>(tokens)[m]);
        if (tok >= sentinel_lo && tok < sentinel_hi) {
            bptr = bias_vl;
        }
    }

    const float* lrow = logits_ptr + static_cast<int64_t>(m) * logits_stride;

    float l32[MAX_R];
    float bval[MAX_R];
    float s32_arr[MAX_R];
    int32_t ord[MAX_R];

    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        int e = lane + r * 32;
        l32[r] = (e < E) ? lrow[e] : 0.0f;
        bval[r] = (e < E) ? bptr[e] : 0.0f;
    }
    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        int e = lane + r * 32;
        if (e < E) {
            float sc = exact_sqrt_softplus_f32(l32[r]);
            float biased = __fadd_rn(sc, bval[r]);
            s32_arr[r] = sc;
            ord[r] = score_to_order_s32(biased);
        } else {
            s32_arr[r] = 0.0f;
            ord[r] = INT32_MIN;
        }
    }

    int32_t my_id = 0;
    float my_l32 = 0.0f;
    float my_s32 = 0.0f;

    #pragma unroll
    for (int j = 0; j < TOP_K; ++j) {
        int32_t lmax = INT32_MIN;
        int32_t lbest_e = E;
        #pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
            if (ord[r] > lmax) {
                lmax = ord[r];
                lbest_e = lane + r * 32;
            }
        }
        int32_t wmax = redux_max_s32(lmax);
        int32_t cand = (lmax == wmax) ? lbest_e : 0x7FFFFFFF;
        int32_t pick = redux_min_s32(cand);
        if (pick >= E) pick = E - 1;

        int win_lane = pick & 31;
        int win_r = pick >> 5;
        float picked_l = 0.0f;
        float picked_s = 0.0f;
        if (lane == win_lane) {
            #pragma unroll
            for (int r = 0; r < MAX_R; ++r) {
                if (r == win_r) {
                    picked_l = l32[r];
                    picked_s = s32_arr[r];
                    ord[r] = INT32_MIN;
                }
            }
        }
        float bcast_l = __shfl_sync(0xFFFFFFFFu, picked_l, win_lane);
        float bcast_s = __shfl_sync(0xFFFFFFFFu, picked_s, win_lane);
        if (lane == j) {
            my_id = pick;
            my_l32 = bcast_l;
            my_s32 = bcast_s;
        }
    }

    float w32;
    if constexpr (FP64_WEIGHTS) {
        double score = (lane < TOP_K) ? sqrt_softplus_f64(static_cast<double>(my_l32)) : 0.0;
        double total = score;
        total += shfl_xor_f64(0xFFFFFFFFu, total, 4);
        total += shfl_xor_f64(0xFFFFFFFFu, total, 2);
        total += shfl_xor_f64(0xFFFFFFFFu, total, 1);
        w32 = static_cast<float>(score / (total + eps) * static_cast<double>(scale));
    } else {
        float sc = (lane < TOP_K) ? my_s32 : 0.0f;
        float total = sc;
        if constexpr (TOP_K > 4) {
            total = __fadd_rn(total, __shfl_xor_sync(0xFFFFFFFFu, total, 4));
            total = __fadd_rn(total, __shfl_xor_sync(0xFFFFFFFFu, total, 2));
            total = __fadd_rn(total, __shfl_xor_sync(0xFFFFFFFFu, total, 1));
        } else if constexpr (TOP_K > 2) {
            total = __fadd_rn(total, __shfl_xor_sync(0xFFFFFFFFu, total, 2));
            total = __fadd_rn(total, __shfl_xor_sync(0xFFFFFFFFu, total, 1));
        } else if constexpr (TOP_K == 2) {
            total = __fadd_rn(total, __shfl_xor_sync(0xFFFFFFFFu, total, 1));
        }
        float denom = __fadd_rn(total, static_cast<float>(eps));
        w32 = __fmul_rn(__fdiv_rn(sc, denom), scale);
    }

    if constexpr (HAS_ROW_MASK) {
        if (row_live[m] == 0) {
            w32 = 0.0f;
            my_id = -1;
        }
    }
    if (lane < TOP_K) {
        out_weights[static_cast<int64_t>(m) * TOP_K + lane] = w32;
        out_ids[static_cast<int64_t>(m) * TOP_K + lane] = my_id;
    }
}

#define DISPATCH_BOOL(cond, NAME, ...) \
    if (cond) { constexpr bool NAME = true; __VA_ARGS__ } \
    else { constexpr bool NAME = false; __VA_ARGS__ }

void fused_gate_route_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    c10::optional<torch::Tensor> bias_vl,
    c10::optional<torch::Tensor> input_ids,
    c10::optional<torch::Tensor> row_live,
    torch::Tensor part_buf,
    torch::Tensor /*logits_f64_unused*/,
    torch::Tensor locks,
    torch::Tensor out_weights,
    torch::Tensor out_ids,
    int64_t top_k,
    int64_t sentinel_lo,
    int64_t sentinel_hi,
    double scale,
    double eps) {
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int E = static_cast<int>(weight.size(0));
    if (M == 0) return;

    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == torch::kBFloat16 && weight.is_contiguous());
    TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == torch::kFloat32 && bias.is_contiguous());
    TORCH_CHECK(part_buf.is_cuda() && part_buf.scalar_type() == torch::kFloat64);
    TORCH_CHECK(M <= 64 && x.stride(1) == 1 && (x.stride(0) % 8 == 0));
    TORCH_CHECK((E == 384 && top_k == 6) || (E == 128 && top_k == 3));
    TORCH_CHECK(K % 128 == 0 && K >= 1024);

    const bool has_vl = bias_vl.has_value() && input_ids.has_value() && sentinel_lo > 0;
    const bool tok_i64 = has_vl && (input_ids->scalar_type() == torch::kInt64);
    const bool has_mask = row_live.has_value();

    const float* bias_vl_ptr = has_vl ? bias_vl->data_ptr<float>() : bias.data_ptr<float>();
    const void* token_ptr = has_vl ? input_ids->data_ptr() : nullptr;
    const int8_t* mask_ptr = has_mask ? row_live->data_ptr<int8_t>() : nullptr;
    double* part_f64 = part_buf.data_ptr<double>();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto launch = [&](auto be_tag, auto sk_tag, auto e_tag, auto k_tag) {
        constexpr int BE_C = decltype(be_tag)::value;
        constexpr int SK_C = decltype(sk_tag)::value;
        constexpr int E_C = decltype(e_tag)::value;
        constexpr int K_C = decltype(k_tag)::value;
        dim3 grid(E_C / BE_C, SK_C, (M + 7) / 8);
        dim3 block(256);
        DISPATCH_BOOL(has_vl, HV, {
            DISPATCH_BOOL(tok_i64, T64, {
                DISPATCH_BOOL(has_mask, HM, {
                    fused_gate_route_v6_sm80_kernel<BE_C, SK_C, E_C, K_C, HV, T64, HM>
                        <<<grid, block, 0, stream>>>(
                            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                            x.stride(0),
                            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
                            bias.data_ptr<float>(), bias_vl_ptr, token_ptr, mask_ptr,
                            part_f64, locks.data_ptr<int32_t>(),
                            out_weights.data_ptr<float>(), out_ids.data_ptr<int32_t>(),
                            M, K, sentinel_lo, sentinel_hi,
                            static_cast<float>(scale), eps);
                });
            });
        });
    };

    if (E == 384) {
        if (M <= 8) {
            // 12 x 6 x 1 = 72 CTAs (1 wave, 1 token/warp in Phase 3!)
            launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 6>{},
                   std::integral_constant<int, 384>{}, std::integral_constant<int, 6>{});
        } else if (M <= 16) {
            // 12 x 3 x 2 = 72 CTAs (1 wave, 2 parallel final CTAs, 1 token/warp!)
            launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 3>{},
                   std::integral_constant<int, 384>{}, std::integral_constant<int, 6>{});
        } else if (M <= 24) {
            // 12 x 2 x 3 = 72 CTAs (1 wave, 3 parallel final CTAs, 1 token/warp!)
            launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 2>{},
                   std::integral_constant<int, 384>{}, std::integral_constant<int, 6>{});
        } else {
            // M=25..64: 12 x 1 x cdiv(M,8) = 48..96 CTAs, ZERO split-K, 1 token/warp!
            launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 1>{},
                   std::integral_constant<int, 384>{}, std::integral_constant<int, 6>{});
        }
    } else {
        if (M <= 8) {
            // 8 x 8 x 1 = 64 CTAs (1 wave, 1 token/warp!)
            launch(std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{},
                   std::integral_constant<int, 128>{}, std::integral_constant<int, 3>{});
        } else if (M <= 16) {
            // 8 x 4 x 2 = 64 CTAs (1 wave, 1 token/warp!)
            launch(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{},
                   std::integral_constant<int, 128>{}, std::integral_constant<int, 3>{});
        } else {
            // M=17..64: 8 x 2 x cdiv(M,8), 1 token/warp!
            launch(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{},
                   std::integral_constant<int, 128>{}, std::integral_constant<int, 3>{});
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fast_route_cuda(
    torch::Tensor logits,
    torch::Tensor bias,
    c10::optional<torch::Tensor> bias_vl,
    c10::optional<torch::Tensor> input_ids,
    c10::optional<torch::Tensor> row_live,
    torch::Tensor out_weights,
    torch::Tensor out_ids,
    int64_t top_k,
    int64_t sentinel_lo,
    int64_t sentinel_hi,
    double scale,
    double eps,
    bool fp64_weights) {
    const int M = static_cast<int>(logits.size(0));
    const int E = static_cast<int>(logits.size(1));
    if (M == 0) return;

    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kFloat32 && logits.stride(1) == 1);
    TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == torch::kFloat32 && bias.is_contiguous());
    TORCH_CHECK(E <= 512 && (top_k == 6 || top_k == 3));

    const bool has_vl = bias_vl.has_value() && input_ids.has_value() && sentinel_lo > 0;
    const bool tok_i64 = has_vl && (input_ids->scalar_type() == torch::kInt64);
    const bool has_mask = row_live.has_value();

    const float* bias_vl_ptr = has_vl ? bias_vl->data_ptr<float>() : bias.data_ptr<float>();
    const void* token_ptr = has_vl ? input_ids->data_ptr() : nullptr;
    const int8_t* mask_ptr = has_mask ? row_live->data_ptr<int8_t>() : nullptr;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((M + 3) / 4);
    dim3 block(128);

    auto launch_ek = [&](auto emax_tag, auto k_tag) {
        constexpr int EM = decltype(emax_tag)::value;
        constexpr int KC = decltype(k_tag)::value;
        constexpr int MR = (EM + 31) / 32;
        DISPATCH_BOOL(has_vl, HV, {
            DISPATCH_BOOL(tok_i64, T64, {
                DISPATCH_BOOL(has_mask, HM, {
                    DISPATCH_BOOL(fp64_weights, F64, {
                        fast_route_f32_sm80_kernel<EM, KC, MR, HV, T64, HM, F64>
                            <<<grid, block, 0, stream>>>(
                                logits.data_ptr<float>(), logits.stride(0),
                                bias.data_ptr<float>(), bias_vl_ptr, token_ptr, mask_ptr,
                                out_weights.data_ptr<float>(), out_ids.data_ptr<int32_t>(),
                                M, E, sentinel_lo, sentinel_hi,
                                static_cast<float>(scale), eps);
                    });
                });
            });
        });
    };

    if (E <= 128 && top_k == 3) {
        launch_ek(std::integral_constant<int, 128>{}, std::integral_constant<int, 3>{});
    } else if (E <= 384 && top_k == 6) {
        launch_ek(std::integral_constant<int, 384>{}, std::integral_constant<int, 6>{});
    } else if (top_k == 3) {
        launch_ek(std::integral_constant<int, 512>{}, std::integral_constant<int, 3>{});
    } else {
        launch_ek(std::integral_constant<int, 512>{}, std::integral_constant<int, 6>{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace decops
