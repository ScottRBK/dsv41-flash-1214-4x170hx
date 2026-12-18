// SPDX-License-Identifier: Apache-2.0
// Coalesced zero-spill SM80 CUDA H_8 butterfly pre-rotation kernel for FITQ rot_in=1024.
//
// Computes x_out = (H_8 \otimes I_128) (suh \odot x) in FP32 registers and stores BF16,
// where H_1024 = (I_8 \otimes H_128) (H_8 \otimes I_128).
// Downstream _a4nx_tp4_i{640,512}_C.so applies (I_8 \otimes H_128) with suh = +1.0,
// yielding exact R_in(x) = H_1024(suh \odot x) in a single fused launch with 0 SMEM and 0 spills.
//
// Shapes:
//   x:   [M, K] contiguous bfloat16 (K > 0, K % 1024 == 0; DeepSeek-V4.1 K = 5120)
//   suh: [K]    contiguous float16  (shared gate_up sign_in vector, +1/-1)
//   out: [M, K] contiguous bfloat16 (may alias x for in-place or be distinct)

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace rot1024_h8 {

constexpr float kInvSqrt8 = 0.3535533905932737622f;  // 1 / sqrt(8)

__device__ __forceinline__ void load4_bf16(const __nv_bfloat16* p, float (&dst)[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  dst[0] = __uint_as_float(u.x << 16);
  dst[1] = __uint_as_float(u.x & 0xffff0000u);
  dst[2] = __uint_as_float(u.y << 16);
  dst[3] = __uint_as_float(u.y & 0xffff0000u);
}

__device__ __forceinline__ void load4_fp16(const __half* p, float (&dst)[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  dst[0] = p0.x;
  dst[1] = p0.y;
  dst[2] = p1.x;
  dst[3] = p1.y;
}

__device__ __forceinline__ void store4_bf16(__nv_bfloat16* p, const float (&src)[4]) {
  const uint32_t w0 =
      static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(src[0]))) |
      (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(src[1]))) << 16);
  const uint32_t w1 =
      static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(src[2]))) |
      (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(src[3]))) << 16);
  *reinterpret_cast<uint2*>(p) = make_uint2(w0, w1);
}

// One warp (32 threads) processes one (row, 1024-block).
// Lane l covers 4 consecutive sub-offsets r = 4*l + {0,1,2,3} in [0, 128),
// giving 32 * 8B = 256B perfectly coalesced reads/writes per q in 0..7.
template <int kWarpsPerBlock>
__global__ void __launch_bounds__(32 * kWarpsPerBlock)
rot1024_h8_kernel(const __nv_bfloat16* __restrict__ x,
                  const __half* __restrict__ suh,
                  __nv_bfloat16* __restrict__ out,
                  int64_t total_blocks,
                  int blocks_per_row,
                  int K) {
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t blk_idx = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_in_blk;
  if (blk_idx >= total_blocks) return;

  const int64_t row = blk_idx / blocks_per_row;
  const int b = static_cast<int>(blk_idx - row * blocks_per_row);
  const int col_base = b * 1024 + lane * 4;
  const __nv_bfloat16* x_row = x + row * K + col_base;
  const __half* s_base = suh + col_base;
  __nv_bfloat16* o_row = out + row * K + col_base;

  float v[8][4];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    float xf[4];
    float sf[4];
    load4_bf16(x_row + q * 128, xf);
    load4_fp16(s_base + q * 128, sf);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[q][j] = __fmul_rn(xf[j], sf[j]);
    }
  }

  // Exact Sylvester H_8 butterfly on each of the 4 lanes independently, purely in registers.
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    // Stage 1 (stride 1)
    const float a0 = __fadd_rn(v[0][j], v[1][j]);
    const float a1 = __fsub_rn(v[0][j], v[1][j]);
    const float a2 = __fadd_rn(v[2][j], v[3][j]);
    const float a3 = __fsub_rn(v[2][j], v[3][j]);
    const float a4 = __fadd_rn(v[4][j], v[5][j]);
    const float a5 = __fsub_rn(v[4][j], v[5][j]);
    const float a6 = __fadd_rn(v[6][j], v[7][j]);
    const float a7 = __fsub_rn(v[6][j], v[7][j]);

    // Stage 2 (stride 2)
    const float b0 = __fadd_rn(a0, a2);
    const float b1 = __fadd_rn(a1, a3);
    const float b2 = __fsub_rn(a0, a2);
    const float b3 = __fsub_rn(a1, a3);
    const float b4 = __fadd_rn(a4, a6);
    const float b5 = __fadd_rn(a5, a7);
    const float b6 = __fsub_rn(a4, a6);
    const float b7 = __fsub_rn(a5, a7);

    // Stage 3 (stride 4) + 1/sqrt(8) normalization
    v[0][j] = __fmul_rn(__fadd_rn(b0, b4), kInvSqrt8);
    v[1][j] = __fmul_rn(__fadd_rn(b1, b5), kInvSqrt8);
    v[2][j] = __fmul_rn(__fadd_rn(b2, b6), kInvSqrt8);
    v[3][j] = __fmul_rn(__fadd_rn(b3, b7), kInvSqrt8);
    v[4][j] = __fmul_rn(__fsub_rn(b0, b4), kInvSqrt8);
    v[5][j] = __fmul_rn(__fsub_rn(b1, b5), kInvSqrt8);
    v[6][j] = __fmul_rn(__fsub_rn(b2, b6), kInvSqrt8);
    v[7][j] = __fmul_rn(__fsub_rn(b3, b7), kInvSqrt8);
  }

#pragma unroll
  for (int q = 0; q < 8; ++q) {
    store4_bf16(o_row + q * 128, v[q]);
  }
}

void rot1024_h8_out(const torch::Tensor& x,
                    const torch::Tensor& suh,
                    torch::Tensor& out) {
  TORCH_CHECK(x.is_cuda() && suh.is_cuda() && out.is_cuda(),
              "rot1024_h8: all tensors must be CUDA");
  TORCH_CHECK(x.is_contiguous() && suh.is_contiguous() && out.is_contiguous(),
              "rot1024_h8: all tensors must be contiguous");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "rot1024_h8: x must be bfloat16");
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16, "rot1024_h8: out must be bfloat16");
  TORCH_CHECK(suh.scalar_type() == torch::kFloat16, "rot1024_h8: suh must be float16");
  TORCH_CHECK(x.dim() == 2 && out.sizes() == x.sizes(),
              "rot1024_h8: x and out must have matching 2D shape [M, K]");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  TORCH_CHECK(K > 0 && (K % 1024) == 0, "rot1024_h8: K must be a positive multiple of 1024");
  TORCH_CHECK(suh.numel() == K, "rot1024_h8: suh must have K elements");
  if (M == 0) return;

  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 7) == 0 &&
              (reinterpret_cast<uintptr_t>(suh.data_ptr()) & 7) == 0 &&
              (reinterpret_cast<uintptr_t>(out.data_ptr()) & 7) == 0,
              "rot1024_h8: pointers must be 8-byte aligned");

  const c10::cuda::CUDAGuard device_guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  const int blocks_per_row = static_cast<int>(K / 1024);
  const int64_t total_blocks = M * blocks_per_row;
  const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* s_ptr = reinterpret_cast<const __half*>(suh.data_ptr());
  auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

  // Small M (decode): 1 warp/CTA spreads across SMs for minimum latency.
  // Large M (prefill): 4 warps/CTA reaches 100% SM occupancy on sm_80.
  if (total_blocks <= 256) {
    rot1024_h8_kernel<1><<<static_cast<unsigned int>(total_blocks), 32, 0, stream>>>(
        x_ptr, s_ptr, o_ptr, total_blocks, blocks_per_row, static_cast<int>(K));
  } else {
    const unsigned int grid = static_cast<unsigned int>((total_blocks + 3) / 4);
    rot1024_h8_kernel<4><<<grid, 128, 0, stream>>>(
        x_ptr, s_ptr, o_ptr, total_blocks, blocks_per_row, static_cast<int>(K));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor rot1024_h8(const torch::Tensor& x, const torch::Tensor& suh) {
  auto out = torch::empty_like(x);
  rot1024_h8_out(x, suh, out);
  return out;
}

}  // namespace rot1024_h8

TORCH_LIBRARY(_rot1024_h8_C, m) {
  m.def("rot1024_h8(Tensor x, Tensor suh) -> Tensor");
  m.def("rot1024_h8_out(Tensor x, Tensor suh, Tensor(a!) out) -> ()");
}

TORCH_LIBRARY_IMPL(_rot1024_h8_C, CUDA, m) {
  m.impl("rot1024_h8", &rot1024_h8::rot1024_h8);
  m.impl("rot1024_h8_out", &rot1024_h8::rot1024_h8_out);
}
