// Modified 2026-12 for dsv41-flash-1214-4x170hx (from Morrowmake/vllm-cmp170hx e11b375ab9).
#pragma once

// Tensor-core forms of the EXL3 codec for moe_v2_try.cu: a lane's decoded tile
// values as an m16n8k16 A fragment with bit-exact specialized unpack for
// bits_x2 = 4, 6, 8 and deferred mul1 scale/bias support. Built on codec.cuh.

#include "codec.cuh"

namespace exl3_try {
namespace moe_v2 {

// Exact FP16 constants of the mul1 codebook linear transform:
//   w = half(0x1eee) * (1024 + byte_sum) + half(0xc931).
// Deferring this affine transform out of the K-loop eliminates 4 HFMA2 ops per
// 16x16 weight tile while keeping exact FP32 accumulation precision.
constexpr float kMul1Scale = 0.00676727294921875f;  // float(half(0x1eee))
constexpr float kMul1Bias = -10.3828125f;           // float(half(0xc931))

// Two unscaled mul1 codebook values (1024 + byte_sum) packed as an FP16 pair.
// When kUseImad is true, packs (sum0, sum1) on the FMA pipe (IMAD) to balance
// ALU vs FMA pipe utilization on Ampere (sm_80).
template <bool kUseImad = false>
__device__ __forceinline__ uint32_t mul1_raw_half2(uint32_t s0, uint32_t s1) {
  const uint32_t sum0 = __dp4a(s0 * 0x83DCD12Du, 0x01010101u, 0x6400u);
  const uint32_t sum1 = __dp4a(s1 * 0x83DCD12Du, 0x01010101u, 0x6400u);
  if constexpr (kUseImad) {
    uint32_t packed;
    asm("mad.lo.u32 %0, %1, 65536, %2;" : "=r"(packed) : "r"(sum1), "r"(sum0));
    return packed;
  } else {
    return __byte_perm(sum0, sum1, 0x5410);
  }
}

// Two mul1 codebook values at once, as an FP16 pair (low half = s0).
__device__ __forceinline__ uint32_t mul1_half2(uint32_t s0, uint32_t s1) {
  const uint32_t packed = mul1_raw_half2<false>(s0, s1);
  const uint32_t scale = 0x1eee1eeeu;
  const uint32_t bias = 0xc931c931u;
  const __half2 value = __hfma2(*reinterpret_cast<const __half2*>(&packed),
                                *reinterpret_cast<const __half2*>(&scale),
                                *reinterpret_cast<const __half2*>(&bias));
  return *reinterpret_cast<const uint32_t*>(&value);
}

// 16-bit unsigned bit-field extract at compile-time LSB offset kPos.
template <int kPos>
__device__ __forceinline__ uint32_t bfe16(uint32_t x) {
  if constexpr (kPos == 0) {
    return x & 0xffffu;
  } else if constexpr (kPos == 8) {
    return __byte_perm(x, 0u, 0x4421);
  } else if constexpr (kPos == 16) {
    return x >> 16;
  } else {
    uint32_t out;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(out) : "r"(x), "n"(kPos));
    return out;
  }
}

// Encoder lane `lane`'s eight 16-bit states from its loaded window words.
// Specialized bit-exact unpack for bits_x2 = 4, 6, 8; generic fallback else.
template <int kBitsX2>
__device__ __forceinline__ void lane_states(
    const uint32_t (&words)[TileRing<kBitsX2>::kLoadWords], int shift, int rshift,
    uint32_t (&state)[8]) {
  if constexpr (kBitsX2 == 4) {
    const uint32_t u0 = __funnelshift_l(words[1], words[0], shift);
    const uint32_t u2 = u0 >> 2;
    const uint32_t u4 = u0 >> 4;
    const uint32_t u6 = u0 >> 6;
    state[0] = u0 >> 16;
    state[1] = __byte_perm(u6, 0u, 0x4421);
    state[2] = __byte_perm(u4, 0u, 0x4421);
    state[3] = __byte_perm(u2, 0u, 0x4421);
    state[4] = __byte_perm(u0, 0u, 0x4421);
    state[5] = u6 & 0xffffu;
    state[6] = u4 & 0xffffu;
    state[7] = u2 & 0xffffu;
  } else if constexpr (kBitsX2 == 6) {
    const uint32_t u0 = __funnelshift_l(words[1], words[0], shift);
    const uint32_t v = __funnelshift_r(words[1], words[0], rshift);
    state[0] = u0 >> 16;
    state[1] = bfe16<13>(u0);
    state[2] = bfe16<10>(u0);
    state[3] = bfe16<7>(u0);
    state[4] = bfe16<4>(u0);
    state[5] = bfe16<1>(u0);
    state[6] = bfe16<3>(v);
    state[7] = v & 0xffffu;
  } else if constexpr (kBitsX2 == 8) {
    const uint32_t x = __funnelshift_r(words[1], words[0], 12);
    state[0] = x >> 16;
    state[1] = bfe16<12>(x);
    state[2] = __byte_perm(x, 0u, 0x4421);
    state[3] = words[1] >> 16;
    state[4] = x & 0xffffu;
    state[5] = __byte_perm(words[1], 0u, 0x4421);
    state[6] = bfe16<4>(words[1]);
    state[7] = words[1] & 0xffffu;
  } else {
    using Ring = TileRing<kBitsX2>;
    uint32_t u[Ring::kWindowWords];
#pragma unroll
    for (int i = 0; i < Ring::kWindowWords; ++i) {
      const uint32_t next = i + 1 < Ring::kLoadWords ? words[i + 1] : 0u;
      u[i] = __funnelshift_l(next, words[i], shift);
    }
    state[0] = window_state<Ring::rel(0), Ring::kWindowWords>(u);
    state[1] = window_state<Ring::rel(1), Ring::kWindowWords>(u);
    state[2] = window_state<Ring::rel(2), Ring::kWindowWords>(u);
    state[3] = window_state<Ring::rel(3), Ring::kWindowWords>(u);
    state[4] = window_state<Ring::rel(4), Ring::kWindowWords>(u);
    state[5] = window_state<Ring::rel(5), Ring::kWindowWords>(u);
    state[6] = window_state<Ring::rel(6), Ring::kWindowWords>(u);
    state[7] = window_state<Ring::rel(7), Ring::kWindowWords>(u);
  }
}

// Unscaled (1024 + byte_sum) m16n8k16 A fragment of W^T (deferred mul1 scale+bias).
template <int kBitsX2, int kImadPairs = (kBitsX2 == 6 ? 4 : 2)>
__device__ __forceinline__ void decode_lane_fragment_mul1_raw(
    const uint32_t (&words)[TileRing<kBitsX2>::kLoadWords], int shift, int rshift,
    uint32_t (&a)[4]) {
  uint32_t state[8];
  lane_states<kBitsX2>(words, shift, rshift, state);
  a[0] = mul1_raw_half2<(0 < kImadPairs)>(state[0], state[1]);
  a[1] = mul1_raw_half2<(1 < kImadPairs)>(state[4], state[5]);
  a[2] = mul1_raw_half2<(2 < kImadPairs)>(state[2], state[3]);
  a[3] = mul1_raw_half2<(3 < kImadPairs)>(state[6], state[7]);
}

template <int kBitsX2>
__device__ __forceinline__ void decode_lane_fragment_mul1(
    const uint32_t (&words)[TileRing<kBitsX2>::kLoadWords], int shift, uint32_t (&a)[4]) {
  uint32_t state[8];
  lane_states<kBitsX2>(words, shift, 27 - shift, state);
  a[0] = mul1_half2(state[0], state[1]);
  a[1] = mul1_half2(state[4], state[5]);
  a[2] = mul1_half2(state[2], state[3]);
  a[3] = mul1_half2(state[6], state[7]);
}

}  // namespace moe_v2
}  // namespace exl3_try
