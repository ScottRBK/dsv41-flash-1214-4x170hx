// SPDX-License-Identifier: Apache-2.0
// Common sm_80 (Ampere GA100 / CMP 170HX) PTX primitives for decops micro-kernels.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace decops {

__device__ __forceinline__ void cp_async_ca_16(
    void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_in_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_in_bytes)
    );
}

__device__ __forceinline__ void cp_async_cg_16(
    void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_in_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_in_bytes)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ void mma_m8n8k4_f64(
    double& d0, double& d1,
    double a0, double b0,
    double c0, double c1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
        "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=d"(d0), "=d"(d1)
        : "d"(a0), "d"(b0), "d"(c0), "d"(c1)
    );
}

__device__ __forceinline__ int32_t redux_max_s32(int32_t val) {
    int32_t out;
    asm volatile("redux.sync.max.s32 %0, %1, 0xffffffff;\n" : "=r"(out) : "r"(val));
    return out;
}

__device__ __forceinline__ int32_t redux_min_s32(int32_t val) {
    int32_t out;
    asm volatile("redux.sync.min.s32 %0, %1, 0xffffffff;\n" : "=r"(out) : "r"(val));
    return out;
}

__device__ __forceinline__ double shfl_sync_f64(unsigned mask, double val, int src_lane) {
    uint64_t bits = __double_as_longlong(val);
    uint32_t lo = static_cast<uint32_t>(bits);
    uint32_t hi = static_cast<uint32_t>(bits >> 32);
    lo = __shfl_sync(mask, lo, src_lane);
    hi = __shfl_sync(mask, hi, src_lane);
    return __longlong_as_double((static_cast<uint64_t>(hi) << 32) | lo);
}

__device__ __forceinline__ double shfl_xor_f64(unsigned mask, double val, int lane_mask) {
    uint64_t bits = __double_as_longlong(val);
    uint32_t lo = static_cast<uint32_t>(bits);
    uint32_t hi = static_cast<uint32_t>(bits >> 32);
    lo = __shfl_xor_sync(mask, lo, lane_mask);
    hi = __shfl_xor_sync(mask, hi, lane_mask);
    return __longlong_as_double((static_cast<uint64_t>(hi) << 32) | lo);
}

// Four E4M3 bytes [b0, b1, b2, b3] -> two packed BF16x2 words:
//   out01 = {bf16(b0), bf16(b1)}, out23 = {bf16(b2), bf16(b3)}
// Unscaled (exact E4M3 values, including subnormals & signed zeros).
__device__ __forceinline__ void e4m3x4_to_bf16x2_unscaled(
    uint32_t u, uint32_t& out01, uint32_t& out23) {
    const uint32_t bias = 0x7B807B80u;  // 2**120 in BF16x2
    const uint32_t nz   = 0x80008000u;  // -0.0 in BF16x2
    uint32_t hi = ((u & 0x7F007F00u) >> 4) | (u & 0x80008000u);
    uint32_t s  = u << 8;
    uint32_t lo = ((s & 0x7F007F00u) >> 4) | (s & 0x80008000u);
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out01) : "r"(lo), "r"(hi));
    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(out23) : "r"(lo), "r"(hi));
    asm("fma.rn.bf16x2 %0, %0, %1, %2;" : "+r"(out01) : "r"(bias), "r"(nz));
    asm("fma.rn.bf16x2 %0, %0, %1, %2;" : "+r"(out23) : "r"(bias), "r"(nz));
}

// E8M0 exponent byte -> FP32 scale:
//   e == 0 -> +0.0f, e in 1..254 -> 2^(e - 127), e == 255 -> +Inf.
__device__ __forceinline__ float e8m0_to_f32(uint8_t e) {
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Exact FP32 -> 3 BF16 terms (hi + mid + lo covers all 24 significand bits).
__device__ __forceinline__ void f32_to_bf16x3(
    float v, __nv_bfloat16& hi, __nv_bfloat16& mid, __nv_bfloat16& lo) {
    hi = __float2bfloat16_rn(v);
    float r1 = v - __bfloat162float(hi);
    mid = __float2bfloat16_rn(r1);
    float r2 = r1 - __bfloat162float(mid);
    lo = __float2bfloat16_rn(r2);
}

// Pack two __nv_bfloat16 values into a uint32_t (lo in bits 0..15, hi in 16..31).
__device__ __forceinline__ uint32_t pack_bf16x2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    uint16_t a = __bfloat16_as_ushort(lo);
    uint16_t b = __bfloat16_as_ushort(hi);
    return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}

// Swizzle helpers for 16-byte chunk index c in row r:
//   stride = 64 B  (4 chunks, e.g. 32 BF16 or 64 uint8): c ^ ((r >> 1) & 3)
//   stride = 128 B (8 chunks, e.g. 64 BF16):             c ^ (r & 7)
//   stride = 256 B (16 chunks, e.g. 128 BF16):           c ^ (r & 7)
__device__ __forceinline__ int swz4(int r, int c) { return c ^ ((r >> 1) & 3); }
__device__ __forceinline__ int swz8(int r, int c) { return c ^ (r & 7); }

}  // namespace decops

// Cross-CTA L2-coherent memory ops for spinless split-K & fused reductions.
namespace decops {

__device__ __forceinline__ int atomic_add_acq_rel_gpu(int* addr, int val) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n"
                 : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ void st_cg_f64(double* addr, double val) {
    asm volatile("st.global.cg.f64 [%0], %1;\n" :: "l"(addr), "d"(val) : "memory");
}

__device__ __forceinline__ double ld_cg_f64(const double* addr) {
    double val;
    asm volatile("ld.global.cg.f64 %0, [%1];\n" : "=d"(val) : "l"(addr) : "memory");
    return val;
}

__device__ __forceinline__ void st_cg_f32(float* addr, float val) {
    asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(addr), "f"(val) : "memory");
}

__device__ __forceinline__ float ld_cg_f32(const float* addr) {
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(val) : "l"(addr) : "memory");
    return val;
}

__device__ __forceinline__ void st_cg_s32(int* addr, int val) {
    asm volatile("st.global.cg.s32 [%0], %1;\n" :: "l"(addr), "r"(val) : "memory");
}

}  // namespace decops
