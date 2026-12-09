// Universal Gated DeltaNet + Qwen4 Hybrid Architecture Forward & Backward Metal Kernels.
// Covers: Q8/Q5 MLX affine linear backward, causal dilated Conv1D+SiLU, DeltaNet Q/K L2-norm,
// chunk-checkpointed exact Gated DeltaNet forward/backward (Qwen3.5 & Qwen4), Gated RMSNorm
// (sigmoid & SiLU), 4-stream GatedResidual Hyper-Connections, PLE Gate, QSA/Shared sigmoid gate,
// and Top-K renormalized softmax router backward.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

static inline float tq_bf(ushort h) {
  return as_type<float>(uint(h) << 16);
}

static inline float4 tq_nib4(uint v) {
  return float4((uint4(v) >> uint4(0, 4, 8, 12)) & 15u);
}

static inline float4 tq_u8x4(uint v) {
  return float4((uint4(v) >> uint4(0, 8, 16, 24)) & 255u);
}

static inline void tq_unpack5_8_bf(const device uchar *bp, float sc, float bi, threadgroup bfloat4 *dst) {
  uint lo = uint(bp[0]) | (uint(bp[1]) << 8) | (uint(bp[2]) << 16) | (uint(bp[3]) << 24);
  uint hi = uint(bp[4]);
  dst[0] = bfloat4(float4(
      float(lo & 31u),
      float((lo >> 5) & 31u),
      float((lo >> 10) & 31u),
      float((lo >> 15) & 31u)) * sc + bi);
  dst[1] = bfloat4(float4(
      float((lo >> 20) & 31u),
      float((lo >> 25) & 31u),
      float(((lo >> 30) | (hi << 2)) & 31u),
      float((hi >> 3) & 31u)) * sc + bi);
}

static inline void tq_unpack5_8_vec(const device uchar *bp, float sc, float bi, thread float4 &v0, thread float4 &v1) {
  uint lo = uint(bp[0]) | (uint(bp[1]) << 8) | (uint(bp[2]) << 16) | (uint(bp[3]) << 24);
  uint hi = uint(bp[4]);
  v0 = float4(
      float(lo & 31u),
      float((lo >> 5) & 31u),
      float((lo >> 10) & 31u),
      float((lo >> 15) & 31u)) * sc + bi;
  v1 = float4(
      float((lo >> 20) & 31u),
      float((lo >> 25) & 31u),
      float(((lo >> 30) | (hi << 2)) & 31u),
      float((hi >> 3) & 31u)) * sc + bi;
}

static inline void tq_unpack5_8_f32(const device uchar *bp, float sc, float bi, threadgroup packed_float4 *dst) {
  float4 v0, v1;
  tq_unpack5_8_vec(bp, sc, bi, v0, v1);
  dst[0] = packed_float4(v0);
  dst[1] = packed_float4(v1);
}

static inline void tq_unpack5_8_h(const device uchar *bp, float sc, float bi, threadgroup packed_half4 *dst) {
  float4 v0, v1;
  tq_unpack5_8_vec(bp, sc, bi, v0, v1);
  dst[0] = packed_half4(half4(v0));
  dst[1] = packed_half4(half4(v1));
}

static inline void tq_load_moe_q4_b32(
    const device uint *w, ulong wrow, uint kb, uint H, uint half_k,
    bool valid_b, float sc, float bi, threadgroup packed_float4 *dst) {
  uint kc = kb + half_k * 16u;
  if (valid_b && kc + 8u < H) {
    packed_uint2 p2 = *(const device packed_uint2 *)(w + wrow + (kc >> 3));
    dst[0] = packed_float4(tq_nib4(p2.x) * sc + bi);
    dst[1] = packed_float4(tq_nib4(p2.x >> 16) * sc + bi);
    dst[2] = packed_float4(tq_nib4(p2.y) * sc + bi);
    dst[3] = packed_float4(tq_nib4(p2.y >> 16) * sc + bi);
  } else if (valid_b && kc < H) {
    uint p = w[wrow + (kc >> 3)];
    dst[0] = packed_float4(tq_nib4(p) * sc + bi);
    dst[1] = packed_float4(tq_nib4(p >> 16) * sc + bi);
    dst[2] = packed_float4(float4(0.0f));
    dst[3] = packed_float4(float4(0.0f));
  } else {
    dst[0] = packed_float4(float4(0.0f));
    dst[1] = packed_float4(float4(0.0f));
    dst[2] = packed_float4(float4(0.0f));
    dst[3] = packed_float4(float4(0.0f));
  }
}

static inline float tq_silu(float x) {
  return x / (1.0f + exp(-x));
}

static inline float tq_dsilu(float x) {
  float s = 1.0f / (1.0f + exp(-x));
  return s * (1.0f + x * (1.0f - s));
}

static inline float tq_sig(float x) {
  return 1.0f / (1.0f + exp(-x));
}

// ============================================================================
// 1. Apple M5 NAX `matmul2d` MLX 8-bit & 5-bit Affine Linear Forward & Backward (group_size = 64)
//    x: [T, D_in], W: [D_out, D_in], y: [T, D_out], dy: [T, D_out], dx: [T, D_in]
//    p = [T, D_out, D_in, accumulate]
//    Dispatch: run_tile64 (gx = ((N + 63) / 64) * 128, gy = (M + 63) / 64, gw = 128)
// ============================================================================

// Keep fwd_linear_q8 in exact FP32 (rp=false): affine u8*sc+bi + 515 dense/DeltaNet/HC/lm_head
// calls per step fail Q8 adjoint tests and violate RL logprob parity if staged in half/bfloat.
// Opt-in fwd_linear_q8_f16 uses half wt[64*64] (8 KB SMEM) + reduced_precision_allow=true for SFT-only speedup.
static inline void tq_store_q8_quad(threadgroup float *wt, uint off, uint4 v, float sc, float bi) {
  threadgroup packed_float4 *dst = (threadgroup packed_float4 *)(wt + off);
  dst[0] = tq_u8x4(v.x) * sc + bi;
  dst[1] = tq_u8x4(v.y) * sc + bi;
  dst[2] = tq_u8x4(v.z) * sc + bi;
  dst[3] = tq_u8x4(v.w) * sc + bi;
}

static inline void tq_store_q8_quad(threadgroup half *wt, uint off, uint4 v, float sc, float bi) {
  threadgroup packed_half4 *dst = (threadgroup packed_half4 *)(wt + off);
  dst[0] = packed_half4(half4(tq_u8x4(v.x) * sc + bi));
  dst[1] = packed_half4(half4(tq_u8x4(v.y) * sc + bi));
  dst[2] = packed_half4(half4(tq_u8x4(v.z) * sc + bi));
  dst[3] = packed_half4(half4(tq_u8x4(v.w) * sc + bi));
}

static inline void tq_store_q8_word(threadgroup float *wt, uint off, uint j, uint v, float sc, float bi) {
  threadgroup packed_float4 *dst = (threadgroup packed_float4 *)(wt + off);
  dst[j] = tq_u8x4(v) * sc + bi;
}

static inline void tq_store_q8_word(threadgroup half *wt, uint off, uint j, uint v, float sc, float bi) {
  threadgroup packed_half4 *dst = (threadgroup packed_half4 *)(wt + off);
  dst[j] = packed_half4(half4(tq_u8x4(v) * sc + bi));
}

static inline void tq_store_q8_word_zero(threadgroup float *wt, uint off, uint j) {
  threadgroup packed_float4 *dst = (threadgroup packed_float4 *)(wt + off);
  dst[j] = float4(0.0f);
}

static inline void tq_store_q8_word_zero(threadgroup half *wt, uint off, uint j) {
  threadgroup packed_half4 *dst = (threadgroup packed_half4 *)(wt + off);
  dst[j] = packed_half4(half4(0.0h));
}

static inline void tq_store_q8_quad_zero(threadgroup float *wt, uint off) {
  threadgroup packed_float4 *dst = (threadgroup packed_float4 *)(wt + off);
  dst[0] = float4(0.0f);
  dst[1] = float4(0.0f);
  dst[2] = float4(0.0f);
  dst[3] = float4(0.0f);
}

static inline void tq_store_q8_quad_zero(threadgroup half *wt, uint off) {
  threadgroup packed_half4 *dst = (threadgroup packed_half4 *)(wt + off);
  dst[0] = packed_half4(half4(0.0h));
  dst[1] = packed_half4(half4(0.0h));
  dst[2] = packed_half4(half4(0.0h));
  dst[3] = packed_half4(half4(0.0h));
}

template <typename WT, bool RP, bool M_FIRST>
static inline void fwd_linear_q8_core(
    device const float  *x,
    device const uint   *w_q8,
    device const ushort *scales,
    device const ushort *biases,
    device float        *y,
    threadgroup WT      *wt,
    uint M, uint N, uint K, uint accum,
    uint2 tg, uint lid) {
  uint m0 = (M_FIRST ? tg.x : tg.y) * 64u;
  uint n0 = (M_FIRST ? tg.y : tg.x) * 64u;
  if (m0 >= M || n0 >= N) return;
  uint words_per_row = K >> 2;
  uint groups_per_row = K >> 6;
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A((device float *)x, dextents<int32_t, 2>(K, M));
  tensor<threadgroup WT, dextents<int32_t, 2>, tensor_inline> B(wt, dextents<int32_t, 2>(64, 64));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(y, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, RP, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mC = C.slice(n0, m0);
  auto a0 = A.slice(0, m0);
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(B)>, float>();
  if (accum != 0u) {
    ct.load(mC);
  } else {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }
  }
  for (uint kk = 0u; kk < K; kk += 64u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint rep = 0u; rep < 2u; rep++) {
      uint idx = lid + rep * 128u;
      uint r = idx >> 2;
      uint wq = idx & 3u;
      uint o = n0 + r;
      uint col = kk + wq * 16u;
      uint woff = r * 64u + wq * 16u;
      if (o < N && col + 15u < K) {
        ulong goff = ulong(o) * ulong(groups_per_row) + (kk >> 6);
        float sc = tq_bf(scales[goff]);
        float bi = tq_bf(biases[goff]);
        uint4 v = ((const device uint4 *)(w_q8 + ulong(o) * ulong(words_per_row) + (kk >> 2)))[wq];
        tq_store_q8_quad(wt, woff, v, sc, bi);
      } else if (o < N && col < K) {
        ulong goff = ulong(o) * ulong(groups_per_row) + (kk >> 6);
        float sc = tq_bf(scales[goff]);
        float bi = tq_bf(biases[goff]);
        for (uint j = 0u; j < 4u; j++) {
          uint wc = wq * 4u + j;
          if (kk + wc * 4u < K) {
            uint v = w_q8[ulong(o) * ulong(words_per_row) + (kk >> 2) + wc];
            tq_store_q8_word(wt, woff, j, v, sc, bi);
          } else {
            tq_store_q8_word_zero(wt, woff, j);
          }
        }
      } else {
        tq_store_q8_quad_zero(wt, woff);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mA = A.slice(kk, m0);
    op.run(mA, B, ct);
  }
  ct.store(mC);
}

kernel void fwd_linear_q8(
    device const float  *x      [[buffer(0)]],
    device const uint   *w_q8   [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant uint       *p      [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  threadgroup float wt[64 * 64];
  fwd_linear_q8_core<float, false, false>(x, w_q8, scales, biases, y, wt, p[0], p[1], p[2], p[3], tg, lid);
}

// Fast FP16-staged + reduced_precision_allow=true Q8 NAX matmul (M-first L2/SLC weight reuse)
// for SFT/CPT ONLY (--fast-sft 1). Dispatch: gx = ((M+63)/64)*128, gy = (N+63)/64, gw = 128.
kernel void fwd_linear_q8_f16(
    device const float  *x      [[buffer(0)]],
    device const uint   *w_q8   [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant uint       *p      [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  threadgroup half wt[64 * 64];
  fwd_linear_q8_core<half, true, true>(x, w_q8, scales, biases, y, wt, p[0], p[1], p[2], p[3], tg, lid);
}

// High-reuse BM=128, BN=64, BK=64 (8 SIMD groups = 256 threads, 1 uint4/thread, 2x fewer W dequants!)
// for large-N Q8 projections (N >= 1024, M >= 128) in --fast-sft 1.
// Dispatch: gx = ((M+127)/128)*256, gy = (N+63)/64, gw = 256.
kernel void fwd_linear_q8_f16_m128(
    device const float  *x      [[buffer(0)]],
    device const uint   *w_q8   [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant uint       *p      [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  uint M = p[0], N = p[1], K = p[2], accum = p[3];
  uint m0 = tg.x * 128u, n0 = tg.y * 64u;
  if (m0 >= M || n0 >= N) return;
  uint words_per_row = K >> 2;
  uint groups_per_row = K >> 6;
  threadgroup half wt[64 * 64];
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A((device float *)x, dextents<int32_t, 2>(K, M));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> B(wt, dextents<int32_t, 2>(64, 64));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(y, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto mC = C.slice(n0, m0);
  auto a0 = A.slice(0, m0);
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(B)>, float>();
  if (accum != 0u) {
    ct.load(mC);
  } else {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }
  }
  uint r = lid >> 2;
  uint wq = lid & 3u;
  uint o = n0 + r;
  uint woff = r * 64u + wq * 16u;
  for (uint kk = 0u; kk < K; kk += 64u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint col = kk + wq * 16u;
    if (o < N && col + 15u < K) {
      ulong goff = ulong(o) * ulong(groups_per_row) + (kk >> 6);
      float sc = tq_bf(scales[goff]);
      float bi = tq_bf(biases[goff]);
      uint4 v = ((const device uint4 *)(w_q8 + ulong(o) * ulong(words_per_row) + (kk >> 2)))[wq];
      tq_store_q8_quad(wt, woff, v, sc, bi);
    } else if (o < N && col < K) {
      ulong goff = ulong(o) * ulong(groups_per_row) + (kk >> 6);
      float sc = tq_bf(scales[goff]);
      float bi = tq_bf(biases[goff]);
      for (uint j = 0u; j < 4u; j++) {
        uint wc = wq * 4u + j;
        if (kk + wc * 4u < K) {
          uint v = w_q8[ulong(o) * ulong(words_per_row) + (kk >> 2) + wc];
          tq_store_q8_word(wt, woff, j, v, sc, bi);
        } else {
          tq_store_q8_word_zero(wt, woff, j);
        }
      }
    } else {
      tq_store_q8_quad_zero(wt, woff);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mA = A.slice(kk, m0);
    op.run(mA, B, ct);
  }
  ct.store(mC);
}

// Fast N <= 32 Q8 NAX matmul (BM=32, BN=32, BK=64, 4KB SMEM, 1 uint4/thread, 2x TGs)
// for `hc.up` (N=24) and `ly.a`/`ly.b` (N=32) in --fast-sft 1.
// Dispatch: gx = ((M+31)/32)*128, gy = (N+31)/32, gw = 128.
kernel void fwd_linear_q8_f16_n32(
    device const float  *x      [[buffer(0)]],
    device const uint   *w_q8   [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant uint       *p      [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  uint M = p[0], N = p[1], K = p[2], accum = p[3];
  uint m0 = tg.x * 32u, n0 = tg.y * 32u;
  if (m0 >= M || n0 >= N) return;
  uint words_per_row = K >> 2;
  uint groups_per_row = K >> 6;
  threadgroup half wt[32 * 64];
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A((device float *)x, dextents<int32_t, 2>(K, M));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> B(wt, dextents<int32_t, 2>(64, 32));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(y, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mC = C.slice(n0, m0);
  auto a0 = A.slice(0, m0);
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(B)>, float>();
  if (accum != 0u) {
    ct.load(mC);
  } else {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }
  }
  uint r = lid >> 2;
  uint wq = lid & 3u;
  uint o = n0 + r;
  uint woff = r * 64u + wq * 16u;
  for (uint kk = 0u; kk < K; kk += 64u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint col = kk + wq * 16u;
    if (o < N && col + 15u < K) {
      ulong goff = ulong(o) * ulong(groups_per_row) + (kk >> 6);
      float sc = tq_bf(scales[goff]);
      float bi = tq_bf(biases[goff]);
      uint4 v = ((const device uint4 *)(w_q8 + ulong(o) * ulong(words_per_row) + (kk >> 2)))[wq];
      tq_store_q8_quad(wt, woff, v, sc, bi);
    } else if (o < N && col < K) {
      ulong goff = ulong(o) * ulong(groups_per_row) + (kk >> 6);
      float sc = tq_bf(scales[goff]);
      float bi = tq_bf(biases[goff]);
      for (uint j = 0u; j < 4u; j++) {
        uint wc = wq * 4u + j;
        if (kk + wc * 4u < K) {
          uint v = w_q8[ulong(o) * ulong(words_per_row) + (kk >> 2) + wc];
          tq_store_q8_word(wt, woff, j, v, sc, bi);
        } else {
          tq_store_q8_word_zero(wt, woff, j);
        }
      }
    } else {
      tq_store_q8_quad_zero(wt, woff);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mA = A.slice(kk, m0);
    op.run(mA, B, ct);
  }
  ct.store(mC);
}

// Fast N == 1 Q8 GEMV (`ly.sg` scalar gate): processes 4 tokens per TG sharing 1 weight load.
// Dispatch: gx = ((M + 3) / 4) * 128, gy = 1, gw = 128. Requires K % 64 == 0. p = [M, N=1, K, accum]
kernel void fwd_linear_q8_n1(
    device const float  *x      [[buffer(0)]],
    device const uint   *w_q8   [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant uint       *p      [[buffer(30)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]],
    uint sidx                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]) {
  uint M = p[0], K = p[2], accum = p[3];
  uint m0 = tgid * 4u;
  if (m0 >= M) return;

  threadgroup float red[4][4];
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint k0 = 0u; k0 < K; k0 += 512u) {
    uint col = k0 + (lid << 2);
    if (col + 3u < K) {
      uint goff = col >> 6;
      float sc = tq_bf(scales[goff]), bi = tq_bf(biases[goff]);
      float4 wv = tq_u8x4(w_q8[col >> 2]) * sc + bi;
      acc0 += dot(wv, float4(*(const device packed_float4 *)(x + ulong(m0) * ulong(K) + col)));
      if (m0 + 1u < M) acc1 += dot(wv, float4(*(const device packed_float4 *)(x + ulong(m0 + 1u) * ulong(K) + col)));
      if (m0 + 2u < M) acc2 += dot(wv, float4(*(const device packed_float4 *)(x + ulong(m0 + 2u) * ulong(K) + col)));
      if (m0 + 3u < M) acc3 += dot(wv, float4(*(const device packed_float4 *)(x + ulong(m0 + 3u) * ulong(K) + col)));
    }
  }
  float s0 = simd_sum(acc0), s1 = simd_sum(acc1), s2 = simd_sum(acc2), s3 = simd_sum(acc3);
  if (lane == 0u) {
    red[0][sidx] = s0; red[1][sidx] = s1; red[2][sidx] = s2; red[3][sidx] = s3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid < 4u && m0 + lid < M) {
    float tot = red[lid][0] + red[lid][1] + red[lid][2] + red[lid][3];
    if (accum != 0u) y[m0 + lid] += tot;
    else y[m0 + lid] = tot;
  }
}

// Backward-only (zero RL fwd parity impact): half (10-bit mantissa) preserves all 8 Q8 bits
// and passes FD/audit tests at 2.5x-2.9x speed; do NOT downgrade to bfloat (7-bit fails audit).
// M-first dispatch: gx = ((M+63)/64)*128, gy = (N+63)/64, gw = 128.
kernel void bwd_q8_dx(
    device const float  *dy     [[buffer(0)]],
    device const uint   *w_q8   [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *dx     [[buffer(4)]],
    constant uint       *p      [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  uint M = p[0], K = p[1], N = p[2], accum = p[3]; // M=T, K=D_out, N=D_in
  uint m0 = tg.x * 64u, n0 = tg.y * 64u;
  if (m0 >= M || n0 >= N) return;
  uint words_per_row = N >> 2;
  uint groups_per_row = N >> 6;
  uint gidx = n0 >> 6;
  threadgroup half wt[64 * 64];
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A((device float *)dy, dextents<int32_t, 2>(K, M));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> B(wt, dextents<int32_t, 2>(64, 64));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(dx, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mC = C.slice(n0, m0);
  auto a0 = A.slice(0, m0);
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(B)>, float>();
  if (accum != 0u) {
    ct.load(mC);
  } else {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }
  }
  for (uint k0 = 0u; k0 < K; k0 += 64u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint rep = 0u; rep < 2u; rep++) {
      uint idx = lid + rep * 128u;
      uint r = idx >> 2;
      uint wq = idx & 3u;
      uint o = k0 + r;
      threadgroup packed_half4 *dst = (threadgroup packed_half4 *)(wt + r * 64u + wq * 16u);
      if (o < K && n0 + wq * 16u + 15u < N) {
        ulong goff = ulong(o) * ulong(groups_per_row) + gidx;
        float sc = tq_bf(scales[goff]);
        float bi = tq_bf(biases[goff]);
        uint4 v = ((const device uint4 *)(w_q8 + ulong(o) * ulong(words_per_row) + (n0 >> 2)))[wq];
        dst[0] = packed_half4(half4(tq_u8x4(v.x) * sc + bi));
        dst[1] = packed_half4(half4(tq_u8x4(v.y) * sc + bi));
        dst[2] = packed_half4(half4(tq_u8x4(v.z) * sc + bi));
        dst[3] = packed_half4(half4(tq_u8x4(v.w) * sc + bi));
      } else if (o < K && n0 + wq * 16u < N) {
        ulong goff = ulong(o) * ulong(groups_per_row) + gidx;
        float sc = tq_bf(scales[goff]);
        float bi = tq_bf(biases[goff]);
        for (uint j = 0u; j < 4u; j++) {
          uint wc = wq * 4u + j;
          if (n0 + wc * 4u < N) {
            uint v = w_q8[ulong(o) * ulong(words_per_row) + (n0 >> 2) + wc];
            dst[j] = packed_half4(half4(tq_u8x4(v) * sc + bi));
          } else {
            dst[j] = packed_half4(half4(0.0h));
          }
        }
      } else {
        dst[0] = packed_half4(half4(0.0h));
        dst[1] = packed_half4(half4(0.0h));
        dst[2] = packed_half4(half4(0.0h));
        dst[3] = packed_half4(half4(0.0h));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mA = A.slice(k0, m0);
    op.run(mA, B, ct);
  }
  ct.store(mC);
}

// High-reuse BM=128, BN=64, BK=64 (8 SIMD groups = 256 threads, 1 uint4/thread) for Q8 backward.
// Dispatch: gx = ((M+127)/128)*256, gy = (N+63)/64, gw = 256.
kernel void bwd_q8_dx_m128(
    device const float  *dy     [[buffer(0)]],
    device const uint   *w_q8   [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *dx     [[buffer(4)]],
    constant uint       *p      [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  uint M = p[0], K = p[1], N = p[2], accum = p[3];
  uint m0 = tg.x * 128u, n0 = tg.y * 64u;
  if (m0 >= M || n0 >= N) return;
  uint words_per_row = N >> 2;
  uint groups_per_row = N >> 6;
  uint gidx = n0 >> 6;
  threadgroup half wt[64 * 64];
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A((device float *)dy, dextents<int32_t, 2>(K, M));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> B(wt, dextents<int32_t, 2>(64, 64));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(dx, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto mC = C.slice(n0, m0);
  auto a0 = A.slice(0, m0);
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(B)>, float>();
  if (accum != 0u) {
    ct.load(mC);
  } else {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }
  }
  uint r = lid >> 2;
  uint wq = lid & 3u;
  threadgroup packed_half4 *dst = (threadgroup packed_half4 *)(wt + r * 64u + wq * 16u);
  for (uint k0 = 0u; k0 < K; k0 += 64u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint o = k0 + r;
    if (o < K && n0 + wq * 16u + 15u < N) {
      ulong goff = ulong(o) * ulong(groups_per_row) + gidx;
      float sc = tq_bf(scales[goff]);
      float bi = tq_bf(biases[goff]);
      uint4 v = ((const device uint4 *)(w_q8 + ulong(o) * ulong(words_per_row) + (n0 >> 2)))[wq];
      dst[0] = packed_half4(half4(tq_u8x4(v.x) * sc + bi));
      dst[1] = packed_half4(half4(tq_u8x4(v.y) * sc + bi));
      dst[2] = packed_half4(half4(tq_u8x4(v.z) * sc + bi));
      dst[3] = packed_half4(half4(tq_u8x4(v.w) * sc + bi));
    } else if (o < K && n0 + wq * 16u < N) {
      ulong goff = ulong(o) * ulong(groups_per_row) + gidx;
      float sc = tq_bf(scales[goff]);
      float bi = tq_bf(biases[goff]);
      for (uint j = 0u; j < 4u; j++) {
        uint wc = wq * 4u + j;
        if (n0 + wc * 4u < N) {
          uint v = w_q8[ulong(o) * ulong(words_per_row) + (n0 >> 2) + wc];
          dst[j] = packed_half4(half4(tq_u8x4(v) * sc + bi));
        } else {
          dst[j] = packed_half4(half4(0.0h));
        }
      }
    } else {
      dst[0] = packed_half4(half4(0.0h));
      dst[1] = packed_half4(half4(0.0h));
      dst[2] = packed_half4(half4(0.0h));
      dst[3] = packed_half4(half4(0.0h));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mA = A.slice(k0, m0);
    op.run(mA, B, ct);
  }
  ct.store(mC);
}

// Fast K_out <= 32 Q8 backward (BM=32, BN=64, BK=32, 4KB SMEM, single op.run, 2x TGs)
// for `hc.up` (K=24) and `ly.a`/`ly.b` (K=32).
// Dispatch: gx = ((M+31)/32)*128, gy = (N+63)/64, gw = 128.
kernel void bwd_q8_dx_k32(
    device const float  *dy     [[buffer(0)]],
    device const uint   *w_q8   [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *dx     [[buffer(4)]],
    constant uint       *p      [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  uint M = p[0], K = p[1], N = p[2], accum = p[3];
  uint m0 = tg.x * 32u, n0 = tg.y * 64u;
  if (m0 >= M || n0 >= N) return;
  uint words_per_row = N >> 2;
  uint groups_per_row = N >> 6;
  uint gidx = n0 >> 6;
  threadgroup half wt[32 * 64];
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A((device float *)dy, dextents<int32_t, 2>(K, M));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> B(wt, dextents<int32_t, 2>(64, 32));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(dx, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mC = C.slice(n0, m0);
  auto mA = A.slice(0, m0);
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(mA)>, metal::remove_addrspace_t<decltype(B)>, float>();
  if (accum != 0u) {
    ct.load(mC);
  } else {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }
  }
  uint r = lid >> 2;
  uint wq = lid & 3u;
  threadgroup packed_half4 *dst = (threadgroup packed_half4 *)(wt + r * 64u + wq * 16u);
  if (r < K && n0 + wq * 16u + 15u < N) {
    ulong goff = ulong(r) * ulong(groups_per_row) + gidx;
    float sc = tq_bf(scales[goff]);
    float bi = tq_bf(biases[goff]);
    uint4 v = ((const device uint4 *)(w_q8 + ulong(r) * ulong(words_per_row) + (n0 >> 2)))[wq];
    dst[0] = packed_half4(half4(tq_u8x4(v.x) * sc + bi));
    dst[1] = packed_half4(half4(tq_u8x4(v.y) * sc + bi));
    dst[2] = packed_half4(half4(tq_u8x4(v.z) * sc + bi));
    dst[3] = packed_half4(half4(tq_u8x4(v.w) * sc + bi));
  } else if (r < K && n0 + wq * 16u < N) {
    ulong goff = ulong(r) * ulong(groups_per_row) + gidx;
    float sc = tq_bf(scales[goff]);
    float bi = tq_bf(biases[goff]);
    for (uint j = 0u; j < 4u; j++) {
      uint wc = wq * 4u + j;
      if (n0 + wc * 4u < N) {
        uint v = w_q8[ulong(r) * ulong(words_per_row) + (n0 >> 2) + wc];
        dst[j] = packed_half4(half4(tq_u8x4(v) * sc + bi));
      } else {
        dst[j] = packed_half4(half4(0.0h));
      }
    }
  } else {
    dst[0] = packed_half4(half4(0.0h));
    dst[1] = packed_half4(half4(0.0h));
    dst[2] = packed_half4(half4(0.0h));
    dst[3] = packed_half4(half4(0.0h));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  op.run(mA, B, ct);
  ct.store(mC);
}

// Fast K_out == 1 Q8 backward (`ly.sg`): dx[m, n] (+)= dy[m, 0] * W[0, n], zero matmul2d.
// Requires N % 64 == 0. Dispatch: gx = M * (N / 4), gw = 0. p = [M, K_out=1, N, accum]
kernel void bwd_q8_dx_k1(
    device const float  *dy     [[buffer(0)]],
    device const uint   *w_q8   [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *dx     [[buffer(4)]],
    constant uint       *p      [[buffer(30)]],
    uint idx                    [[thread_position_in_grid]]) {
  uint M = p[0], N = p[2], accum = p[3];
  uint n4 = N >> 2;
  if (idx >= M * n4) return;
  uint m = idx / n4;
  uint c = idx % n4;
  uint col = c << 2;
  uint goff = col >> 6;
  float sc = tq_bf(scales[goff]), bi = tq_bf(biases[goff]);
  float4 wv = tq_u8x4(w_q8[c]) * sc + bi;
  float4 contrib = wv * dy[m];
  device packed_float4 *out = (device packed_float4 *)(dx + ulong(m) * ulong(N) + col);
  if (accum != 0u) *out = packed_float4(float4(*out) + contrib);
  else *out = packed_float4(contrib);
}

kernel void fwd_linear_q5(
    device const float  *x      [[buffer(0)]],
    device const uchar  *w_q5   [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant uint       *p      [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  uint M = p[0], N = p[1], K = p[2], accum = p[3];
  uint m0 = tg.y * 64u, n0 = tg.x * 64u;
  if (m0 >= M || n0 >= N) return;
  uint row_bytes = (K >> 3) * 5u;
  uint groups_per_row = K >> 6;
  threadgroup bfloat wt[64 * 64];
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A((device float *)x, dextents<int32_t, 2>(K, M));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> B(wt, dextents<int32_t, 2>(64, 64));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(y, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mC = C.slice(n0, m0);
  auto a0 = A.slice(0, m0);
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(B)>, float>();
  if (accum != 0u) {
    ct.load(mC);
  } else {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }
  }
  for (uint kk = 0u; kk < K; kk += 64u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = 0u; q < 4u; q++) {
      uint wi = lid * 4u + q;
      uint r = wi >> 3;
      uint ch = wi & 7u;
      uint o = n0 + r;
      threadgroup bfloat4 *dst = (threadgroup bfloat4 *)(wt + r * 64u + ch * 8u);
      if (o < N && kk + ch * 8u < K) {
        ulong goff = ulong(o) * ulong(groups_per_row) + (kk >> 6);
        float sc = tq_bf(scales[goff]);
        float bi = tq_bf(biases[goff]);
        const device uchar *bp = w_q5 + ulong(o) * ulong(row_bytes) + ulong((kk >> 3) + ch) * 5ul;
        tq_unpack5_8_bf(bp, sc, bi, dst);
      } else {
        dst[0] = bfloat4(bfloat(0.0f));
        dst[1] = bfloat4(bfloat(0.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mA = A.slice(kk, m0);
    op.run(mA, B, ct);
  }
  ct.store(mC);
}

kernel void bwd_q5_dx(
    device const float  *dy     [[buffer(0)]],
    device const uchar  *w_q5   [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *dx     [[buffer(4)]],
    constant uint       *p      [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  uint M = p[0], K = p[1], N = p[2], accum = p[3]; // M=T, K=D_out, N=D_in
  uint m0 = tg.y * 64u, n0 = tg.x * 64u;
  if (m0 >= M || n0 >= N) return;
  uint row_bytes = (N >> 3) * 5u;
  uint groups_per_row = N >> 6;
  uint gidx = n0 >> 6;
  threadgroup bfloat wt[64 * 64];
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A((device float *)dy, dextents<int32_t, 2>(K, M));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> B(wt, dextents<int32_t, 2>(64, 64));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(dx, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mC = C.slice(n0, m0);
  auto a0 = A.slice(0, m0);
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(B)>, float>();
  if (accum != 0u) {
    ct.load(mC);
  } else {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }
  }
  for (uint k0 = 0u; k0 < K; k0 += 64u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = 0u; q < 4u; q++) {
      uint wi = lid * 4u + q;
      uint r = wi >> 3;
      uint ch = wi & 7u;
      uint o = k0 + r;
      threadgroup bfloat4 *dst = (threadgroup bfloat4 *)(wt + r * 64u + ch * 8u);
      if (o < K && n0 + ch * 8u < N) {
        ulong goff = ulong(o) * ulong(groups_per_row) + gidx;
        float sc = tq_bf(scales[goff]);
        float bi = tq_bf(biases[goff]);
        const device uchar *bp = w_q5 + ulong(o) * ulong(row_bytes) + ulong((n0 >> 3) + ch) * 5ul;
        tq_unpack5_8_bf(bp, sc, bi, dst);
      } else {
        dst[0] = bfloat4(bfloat(0.0f));
        dst[1] = bfloat4(bfloat(0.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mA = A.slice(k0, m0);
    op.run(mA, B, ct);
  }
  ct.store(mC);
}

// ============================================================================
// 2. Causal Dilated Depthwise Conv1D (K=4) + SiLU Forward & Backward
//    Handles BOTH DeltaNet conv1d (dilation=1) AND Qwen4 PLE conv1d (dilation=3)!
//    x: [T, C], w: [C, 4] (F32), pre: [T, C], out: [T, C]
//    Forward:  pre[t, c] = sum_{j=0..3} w[c*4 + j] * x[t - (3 - j) * dil, c]
//              out[t, c] = silu(pre[t, c])
//    Backward: dv[t, c] = dout[t, c] * dsilu(pre[t, c])
//              dx[t, c] = sum_{j=0..3} w[c*4 + j] * dv[t + (3 - j) * dil, c]
//    p = [T, C, dilation]
// ============================================================================

kernel void fwd_conv1d_silu(
    device const float *x   [[buffer(0)]],
    device const float *w   [[buffer(1)]],
    device float       *pre [[buffer(2)]],
    device float       *out [[buffer(3)]],
    constant uint      *p   [[buffer(30)]],
    uint idx                [[thread_position_in_grid]]) {
  uint T = p[0], C = p[1], dil = p[2];
  if (idx >= T * C) return;
  uint t = idx / C;
  uint c = idx % C;
  float v = 0.0f;
  for (uint j = 0u; j < 4u; j++) {
    uint back = (3u - j) * dil;
    if (t >= back) {
      v += w[ulong(c) * 4ul + j] * x[ulong(t - back) * ulong(C) + c];
    }
  }
  pre[idx] = v;
  out[idx] = tq_silu(v);
}

kernel void bwd_conv1d_silu(
    device const float *pre  [[buffer(0)]],
    device const float *w    [[buffer(1)]],
    device const float *dout [[buffer(2)]],
    device float       *dx   [[buffer(3)]],
    constant uint      *p    [[buffer(30)]],
    uint idx                 [[thread_position_in_grid]]) {
  uint T = p[0], C = p[1], dil = p[2];
  if (idx >= T * C) return;
  uint t = idx / C;
  uint c = idx % C;
  float acc = 0.0f;
  for (uint j = 0u; j < 4u; j++) {
    uint fwd = (3u - j) * dil;
    uint t2 = t + fwd;
    if (t2 < T) {
      ulong off = ulong(t2) * ulong(C) + c;
      float dv = dout[off] * tq_dsilu(pre[off]);
      acc += w[ulong(c) * 4ul + j] * dv;
    }
  }
  dx[idx] = acc;
}

// ============================================================================
// 3. DeltaNet Q/K Head L2/RMS Normalization Forward & Backward (matches `q35qkb`)
//    c: [T, cdim] where Q is [0..Hk*Dk), K is [Hk*Dk..2*Hk*Dk), V is [2*Hk*Dk..cdim)
//    qn: [T, Hk, Dk], kn: [T, Hk, Dk]
//    r = rsqrt(mean(v^2) + eps / Dk), sc = (is_q ? 1/Dk : 1/sqrt(Dk)) * r
//    p = [T, Hk, Dk, cdim, as_type<uint>(eps)]
//    Dispatch: grid = (T * 2 * Hk * 32, 1, 1), tg = (32, 1, 1)
// ============================================================================

kernel void fwd_qk_l2norm(
    device const float *c  [[buffer(0)]],
    device float       *qn [[buffer(1)]],
    device float       *kn [[buffer(2)]],
    constant uint      *p  [[buffer(30)]],
    uint gid               [[threadgroup_position_in_grid]],
    uint lane              [[thread_index_in_simdgroup]]) {
  uint T = p[0], Hk = p[1], Dk = p[2], cdim = p[3];
  float eps = as_type<float>(p[4]);
  uint total = T * 2u * Hk;
  if (gid >= total) return;

  uint t = gid / (2u * Hk);
  uint rem = gid % (2u * Hk);
  bool is_q = rem < Hk;
  uint hi = is_q ? rem : (rem - Hk);
  ulong coff = ulong(t) * ulong(cdim) + ulong(is_q ? 0u : (Hk * Dk)) + ulong(hi) * ulong(Dk);
  ulong ooff = (ulong(t) * ulong(Hk) + ulong(hi)) * ulong(Dk);

  float ss = 0.0f;
  for (uint d = lane; d < Dk; d += 32u) {
    float v = c[coff + d];
    ss += v * v;
  }
  ss = simd_sum(ss);
  float inv_dk = 1.0f / float(Dk);
  float r = rsqrt(ss * inv_dk + eps * inv_dk);
  float mult = is_q ? inv_dk : sqrt(inv_dk);
  float sc = mult * r;
  device float *dst = is_q ? qn : kn;
  for (uint d = lane; d < Dk; d += 32u) {
    dst[ooff + d] = c[coff + d] * sc;
  }
}

kernel void bwd_qk_l2norm(
    device const float *c   [[buffer(0)]],
    device const float *dqn [[buffer(1)]],
    device const float *dkn [[buffer(2)]],
    device float       *dc  [[buffer(3)]],
    constant uint      *p   [[buffer(30)]],
    uint gid                [[threadgroup_position_in_grid]],
    uint lane               [[thread_index_in_simdgroup]]) {
  uint T = p[0], Hk = p[1], Dk = p[2], cdim = p[3];
  float eps = as_type<float>(p[4]);
  uint total = T * 2u * Hk;
  if (gid >= total) return;

  uint t = gid / (2u * Hk);
  uint rem = gid % (2u * Hk);
  bool is_q = rem < Hk;
  uint hi = is_q ? rem : (rem - Hk);
  ulong coff = ulong(t) * ulong(cdim) + ulong(is_q ? 0u : (Hk * Dk)) + ulong(hi) * ulong(Dk);
  ulong doff = (ulong(t) * ulong(Hk) + ulong(hi)) * ulong(Dk);

  const device float *dy = is_q ? dqn : dkn;
  float ss = 0.0f;
  float dot_vdy = 0.0f;
  for (uint d = lane; d < Dk; d += 32u) {
    float v = c[coff + d];
    ss += v * v;
    dot_vdy += v * dy[doff + d];
  }
  ss = simd_sum(ss);
  dot_vdy = simd_sum(dot_vdy);

  float inv_dk = 1.0f / float(Dk);
  float r = rsqrt(ss * inv_dk + eps * inv_dk);
  float mult = is_q ? inv_dk : sqrt(inv_dk);
  float sc = mult * r;
  // d(v * mult * r)/dv = mult * r * (dy - (r^2 / Dk) * dot(v, dy) * v)
  float coeff = (r * r) * inv_dk * dot_vdy;
  for (uint d = lane; d < Dk; d += 32u) {
    dc[coff + d] = sc * (dy[doff + d] - coeff * c[coff + d]);
  }
}

// ============================================================================
// 4. Chunk-Checkpointed Exact Gated DeltaNet Forward & Backward (Qwen3.5 & Qwen4)
//    Supports any Dk <= 128 and chunk_size C <= 32, zero divide-by-g cancellation!
//    qn, kn: [T, Hk, Dk],  v: [T, Hv, Dv],  a, b: [T, Hv],  alog, dtb: [Hv]
//    S_ckpt: [num_chunks, Hv, Dv, Dk]
//    y:      [T, Hv, Dv]
//    p = [T, Hk, Hv, Dk, Dv, chunk_size]
//    Dispatch: grid = (Hv * Dv * 32, 1, 1), tg = (32, 1, 1) — 1 SIMD group per (hv, dv)
// ============================================================================

kernel void fwd_gated_deltanet(
    device const float *qn     [[buffer(0)]],
    device const float *kn     [[buffer(1)]],
    device const float *v      [[buffer(2)]],
    device const float *a      [[buffer(3)]],
    device const float *b      [[buffer(4)]],
    device const float *alog   [[buffer(5)]],
    device const float *dtb    [[buffer(6)]],
    device float       *S_ckpt [[buffer(7)]],
    device float       *y      [[buffer(8)]],
    constant uint      *p      [[buffer(30)]],
    uint gid                   [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]) {
  uint T = p[0], Hk = p[1], Hv = p[2], Dk = p[3], Dv = p[4], C = p[5];
  if (gid >= Hv * Dv) return;

  uint hv = gid / Dv;
  uint hk = hv / (Hv / Hk);
  float exp_alog = exp(alog[hv]);
  float dtb_h = dtb[hv];

  ulong row_stride = ulong(Hv) * ulong(Dv) * ulong(Dk);
  ulong my_row = ulong(gid) * ulong(Dk);

  // Fast vectorized float4 path for Dk == 128 (exact Qwen4 DeltaNet key dim; caches kn in register!)
  if (Dk == 128u) {
    float4 s_vec = float4(0.0f);
    uint k4 = lane * 4u;
    for (uint t = 0u; t < T; t++) {
      if ((t % C) == 0u) {
        ulong ck = ulong(t / C) * row_stride + my_row + k4;
        *(device packed_float4 *)(S_ckpt + ck) = packed_float4(s_vec);
      }
      float sp_in = a[ulong(t) * ulong(Hv) + hv] + dtb_h;
      float sp = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
      float g = exp(-exp_alog * sp);
      float beta = tq_sig(b[ulong(t) * ulong(Hv) + hv]);

      ulong qk_off = (ulong(t) * ulong(Hk) + ulong(hk)) * 128ul + k4;
      const device float *kp = kn + qk_off;
      const device float *qp = qn + qk_off;
      float4 kv = float4(kp[0], kp[1], kp[2], kp[3]);
      float4 qv = float4(qp[0], qp[1], qp[2], qp[3]);

      float4 sg_vec = s_vec * g;
      float mem = simd_sum(dot(sg_vec, kv));
      float vt = v[ulong(t) * ulong(Hv * Dv) + gid];
      float delta = (vt - mem) * beta;

      s_vec = sg_vec + kv * delta;
      float o = simd_sum(dot(s_vec, qv));
      if (lane == 0u) {
        y[ulong(t) * ulong(Hv * Dv) + gid] = o;
      }
    }
    return;
  }

  float s_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint t = 0u; t < T; t++) {
    if ((t % C) == 0u) {
      ulong ck = ulong(t / C) * row_stride + my_row;
      for (uint j = 0u; j < 4u; j++) {
        uint k = lane + j * 32u;
        if (k < Dk) S_ckpt[ck + k] = s_reg[j];
      }
    }
    float sp_in = a[ulong(t) * ulong(Hv) + hv] + dtb_h;
    float sp = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
    float g = exp(-exp_alog * sp);
    float beta = tq_sig(b[ulong(t) * ulong(Hv) + hv]);

    ulong qk_off = (ulong(t) * ulong(Hk) + ulong(hk)) * ulong(Dk);
    float k_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mem = 0.0f;
    for (uint j = 0u; j < 4u; j++) {
      uint k = lane + j * 32u;
      if (k < Dk) {
        float kv = kn[qk_off + k];
        k_reg[j] = kv;
        mem += (s_reg[j] * g) * kv;
      }
    }
    mem = simd_sum(mem);

    float vt = v[ulong(t) * ulong(Hv * Dv) + gid];
    float delta = (vt - mem) * beta;

    float o = 0.0f;
    for (uint j = 0u; j < 4u; j++) {
      uint k = lane + j * 32u;
      if (k < Dk) {
        s_reg[j] = s_reg[j] * g + k_reg[j] * delta;
        o += s_reg[j] * qn[qk_off + k];
      }
    }
    o = simd_sum(o);
    if (lane == 0u) {
      y[ulong(t) * ulong(Hv * Dv) + gid] = o;
    }
  }
}

// Fast exact FP32 Gated DeltaNet forward for Dk == 128, (Dv % 8) == 0:
// Packs 8 contiguous dv rows (256 threads = 8 SIMD groups) per TG with an 8-step SMEM cache
// (`sh_kn/sh_qn/sh_v/sh_y/sh_g/sh_beta`, ~8.6 KB): 8x fewer global kn/qn reads, 256x fewer
// exp/log transcendentals, coalesced v/y loads & stores, zero modulo/div in the inner loop.
// Grid: gx = Hv * (Dv / 8) * 256, tg = (256, 1, 1). p = [T, Hk, Hv, Dk=128, Dv, chunk_size]
kernel void fwd_gated_deltanet_128(
    device const float *qn     [[buffer(0)]],
    device const float *kn     [[buffer(1)]],
    device const float *v      [[buffer(2)]],
    device const float *a      [[buffer(3)]],
    device const float *b      [[buffer(4)]],
    device const float *alog   [[buffer(5)]],
    device const float *dtb    [[buffer(6)]],
    device float       *S_ckpt [[buffer(7)]],
    device float       *y      [[buffer(8)]],
    constant uint      *p      [[buffer(30)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint lid                   [[thread_index_in_threadgroup]],
    uint sidx                  [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
  uint T = p[0], Hk = p[1], Hv = p[2], Dv = p[4], C = p[5];
  uint n_tg = Hv * (Dv >> 3);
  if (tgid >= n_tg) return;

  uint gid = tgid * 8u + sidx;
  uint hv = gid / Dv;
  uint hk = hv / (Hv / Hk);
  float exp_alog = exp(alog[hv]);
  float dtb_h = dtb[hv];
  uint k4 = lane * 4u;
  uint hv_dv = Hv * Dv;

  threadgroup float sh_kn[8][128];
  threadgroup float sh_qn[8][128];
  threadgroup float sh_v[8][8];
  threadgroup float sh_y[8][8];
  threadgroup float sh_g[8];
  threadgroup float sh_beta[8];

  float4 s_vec = float4(0.0f);
  ulong row_stride = ulong(hv_dv) * 128ul;
  ulong my_row = ulong(gid) * 128ul;
  uint ck_idx = 0u;
  uint ck_rem = 0u;

  uint tu = lid >> 5;
  uint tk4 = (lid & 31u) << 2;
  uint vu = lid >> 3;
  uint vs = lid & 7u;

  for (uint t0 = 0u; t0 < T; t0 += 8u) {
    uint blen = min(8u, T - t0);
    if (lid < blen) {
      uint t = t0 + lid;
      float sp_in = a[ulong(t) * ulong(Hv) + hv] + dtb_h;
      float sp = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
      sh_g[lid] = exp(-exp_alog * sp);
      sh_beta[lid] = tq_sig(b[ulong(t) * ulong(Hv) + hv]);
    }
    if (tu < blen) {
      ulong qk_off = (ulong(t0 + tu) * ulong(Hk) + ulong(hk)) * 128ul + tk4;
      *(threadgroup packed_float4 *)(sh_kn[tu] + tk4) = *(const device packed_float4 *)(kn + qk_off);
      *(threadgroup packed_float4 *)(sh_qn[tu] + tk4) = *(const device packed_float4 *)(qn + qk_off);
    }
    if (lid < blen * 8u) {
      sh_v[vu][vs] = v[ulong(t0 + vu) * ulong(hv_dv) + ulong(tgid * 8u + vs)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint u = 0u; u < blen; u++) {
      if (ck_rem == 0u) {
        *(device packed_float4 *)(S_ckpt + ulong(ck_idx) * row_stride + my_row + k4) = packed_float4(s_vec);
        ck_idx++;
        ck_rem = C - 1u;
      } else {
        ck_rem--;
      }
      float g = sh_g[u];
      float beta = sh_beta[u];
      float4 kv = float4(*(threadgroup packed_float4 *)(sh_kn[u] + k4));
      float4 qv = float4(*(threadgroup packed_float4 *)(sh_qn[u] + k4));

      float4 sg_vec = s_vec * g;
      float mem = simd_sum(dot(sg_vec, kv));
      float delta = (sh_v[u][sidx] - mem) * beta;

      s_vec = sg_vec + kv * delta;
      float o = simd_sum(dot(s_vec, qv));
      if (lane == 0u) {
        sh_y[u][sidx] = o;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < blen * 8u) {
      y[ulong(t0 + vu) * ulong(hv_dv) + ulong(tgid * 8u + vs)] = sh_y[vu][vs];
    }
  }
}

// Exact reverse-mode Gated DeltaNet backward via chunk replay (0 bytes TG mem = max occupancy!).
// Uses SLC-resident S_chunk with register-cached kn/qn and coalesced k = lane + j * 32u atomics.
// Outputs dq, dk, da, db MUST be zeroed before dispatch!
// Grid: gx = Hv * Dv * 32, tg = (32, 1, 1). p = [T, Hk, Hv, Dk, Dv, chunk_size]
kernel void bwd_gated_deltanet(
    device const float   *qn      [[buffer(0)]],
    device const float   *kn      [[buffer(1)]],
    device const float   *v       [[buffer(2)]],
    device const float   *a       [[buffer(3)]],
    device const float   *b       [[buffer(4)]],
    device const float   *alog    [[buffer(5)]],
    device const float   *dtb     [[buffer(6)]],
    device const float   *S_ckpt  [[buffer(7)]],
    device const float   *dy      [[buffer(8)]],
    device float         *S_chunk [[buffer(9)]],
    device atomic<float> *dq      [[buffer(10)]],
    device atomic<float> *dk      [[buffer(11)]],
    device float         *dv_out  [[buffer(12)]],
    device atomic<float> *da      [[buffer(13)]],
    device atomic<float> *db      [[buffer(14)]],
    constant uint        *p       [[buffer(30)]],
    uint gid                      [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]) {
  uint T = p[0], Hk = p[1], Hv = p[2], Dk = p[3], Dv = p[4], C = p[5];
  if (gid >= Hv * Dv) return;

  uint hv = gid / Dv;
  uint hk = hv / (Hv / Hk);
  float exp_alog = exp(alog[hv]);
  float dtb_h = dtb[hv];

  float ds_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float mem_arr[32];
  float delta_arr[32];

  ulong ck_stride = ulong(Hv) * ulong(Dv) * ulong(Dk);
  ulong my_row = ulong(gid) * ulong(Dk);
  ulong my_chunk_base = ulong(gid) * ulong(C) * ulong(Dk);
  uint num_chunks = (T + C - 1u) / C;

  for (int ci = int(num_chunks) - 1; ci >= 0; ci--) {
    uint t0 = uint(ci) * C;
    uint t1 = min(t0 + C, T);
    uint clen = t1 - t0;

    // 1. Local forward replay from S_ckpt[ci] -> populate S_chunk[0..clen-1], mem_arr, delta_arr
    float s_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ulong ck = ulong(ci) * ck_stride + my_row;
    for (uint j = 0u; j < 4u; j++) {
      uint k = lane + j * 32u;
      if (k < Dk) s_reg[j] = S_ckpt[ck + k];
    }

    for (uint u = 0u; u < clen; u++) {
      uint t = t0 + u;
      ulong sc_off = my_chunk_base + ulong(u) * ulong(Dk);
      for (uint j = 0u; j < 4u; j++) {
        uint k = lane + j * 32u;
        if (k < Dk) S_chunk[sc_off + k] = s_reg[j];
      }
      float sp_in = a[ulong(t) * ulong(Hv) + hv] + dtb_h;
      float sp = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
      float g = exp(-exp_alog * sp);
      float beta = tq_sig(b[ulong(t) * ulong(Hv) + hv]);
      ulong qk_off = (ulong(t) * ulong(Hk) + ulong(hk)) * ulong(Dk);

      float k_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float mem = 0.0f;
      for (uint j = 0u; j < 4u; j++) {
        uint k = lane + j * 32u;
        if (k < Dk) {
          float kv = kn[qk_off + k];
          k_reg[j] = kv;
          mem += (s_reg[j] * g) * kv;
        }
      }
      mem = simd_sum(mem);
      float vt = v[ulong(t) * ulong(Hv * Dv) + gid];
      float delta = (vt - mem) * beta;
      mem_arr[u] = mem;
      delta_arr[u] = delta;

      for (uint j = 0u; j < 4u; j++) {
        uint k = lane + j * 32u;
        if (k < Dk) s_reg[j] = s_reg[j] * g + k_reg[j] * delta;
      }
    }

    // 2. Exact reverse-mode sweep over chunk [t1-1 .. t0] (register-cached kn, coalesced atomics)
    for (int ui = int(clen) - 1; ui >= 0; ui--) {
      uint u = uint(ui);
      uint t = t0 + u;
      ulong sc_off = my_chunk_base + ulong(u) * ulong(Dk);
      ulong qk_off = (ulong(t) * ulong(Hk) + ulong(hk)) * ulong(Dk);

      float sp_in = a[ulong(t) * ulong(Hv) + hv] + dtb_h;
      float sp = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
      float sig_sp = (sp_in > 20.0f) ? 1.0f : tq_sig(sp_in);
      float g = exp(-exp_alog * sp);
      float dg_da = -g * exp_alog * sig_sp;
      float beta = tq_sig(b[ulong(t) * ulong(Hv) + hv]);

      float dy_t = dy[ulong(t) * ulong(Hv * Dv) + gid];
      float vt = v[ulong(t) * ulong(Hv * Dv) + gid];
      float mem = mem_arr[u];
      float delta = delta_arr[u];

      float s_prev[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float k_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float ddelta = 0.0f;
      for (uint j = 0u; j < 4u; j++) {
        uint k = lane + j * 32u;
        if (k < Dk) {
          float spv = S_chunk[sc_off + k];
          s_prev[j] = spv;
          float kv = kn[qk_off + k];
          k_reg[j] = kv;
          float qv = qn[qk_off + k];
          float s_cur = spv * g + kv * delta;
          atomic_fetch_add_explicit(&dq[qk_off + k], dy_t * s_cur, memory_order_relaxed);
          ds_reg[j] += dy_t * qv;
          ddelta += ds_reg[j] * kv;
        }
      }
      ddelta = simd_sum(ddelta);

      float b_dd = beta * ddelta;
      if (lane == 0u) {
        dv_out[ulong(t) * ulong(Hv * Dv) + gid] = b_dd;
        float db_val = ddelta * (vt - mem) * beta * (1.0f - beta);
        atomic_fetch_add_explicit(&db[ulong(t) * ulong(Hv) + hv], db_val, memory_order_relaxed);
      }

      float dg_sum = 0.0f;
      for (uint j = 0u; j < 4u; j++) {
        uint k = lane + j * 32u;
        if (k < Dk) {
          float kv = k_reg[j];
          float spv = s_prev[j];
          float ds_dec = ds_reg[j] - b_dd * kv;
          float dk_val = delta * ds_reg[j] - b_dd * (g * spv);
          atomic_fetch_add_explicit(&dk[qk_off + k], dk_val, memory_order_relaxed);
          dg_sum += ds_dec * spv;
          ds_reg[j] = g * ds_dec;
        }
      }
      dg_sum = simd_sum(dg_sum);
      if (lane == 0u) {
        atomic_fetch_add_explicit(&da[ulong(t) * ulong(Hv) + hv], dg_sum * dg_da, memory_order_relaxed);
      }
    }
  }
}

// Fast multi-SG (8 SIMD groups = 256 threads/TG, Dk == 128, Dv % 8 == 0, C <= 32)
// Gated DeltaNet backward: vectorized packed_float4 S_ckpt/S_chunk/qn/kn, SMEM chunk
// scalar cache (zero register spills), and coalesced 8-way SMEM reduction of dq/dk/da/db
// (8x fewer global atomics and 8x fewer qn/kn/a/b reads).
// Grid: gx = Hv * (Dv / 8) * 256, gy = 1, gw = 256. p = [T, Hk, Hv, Dk, Dv, chunk_size]
kernel void bwd_gated_deltanet_128(
    device const float   *qn      [[buffer(0)]],
    device const float   *kn      [[buffer(1)]],
    device const float   *v       [[buffer(2)]],
    device const float   *a       [[buffer(3)]],
    device const float   *b       [[buffer(4)]],
    device const float   *alog    [[buffer(5)]],
    device const float   *dtb     [[buffer(6)]],
    device const float   *S_ckpt  [[buffer(7)]],
    device const float   *dy      [[buffer(8)]],
    device float         *S_chunk [[buffer(9)]],
    device atomic<float> *dq      [[buffer(10)]],
    device atomic<float> *dk      [[buffer(11)]],
    device float         *dv_out  [[buffer(12)]],
    device atomic<float> *da      [[buffer(13)]],
    device atomic<float> *db      [[buffer(14)]],
    constant uint        *p       [[buffer(30)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint lid                      [[thread_index_in_threadgroup]],
    uint sidx                     [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]) {
  uint T = p[0], Hk = p[1], Hv = p[2], Dv = p[4], C = p[5];
  uint n_tg = Hv * (Dv >> 3);
  if (tgid >= n_tg) return;

  uint gid = tgid * 8u + sidx;
  uint hv = gid / Dv;
  uint hk = hv / (Hv / Hk);
  float exp_alog = exp(alog[hv]);
  float dtb_h = dtb[hv];
  uint k4 = lane * 4u;

  threadgroup float red_dq[8][128];
  threadgroup float red_dk[8][128];
  threadgroup float sh_mem[8][32];
  threadgroup float sh_delta[8][32];
  threadgroup float sh_v[8][32];
  threadgroup float sh_dy[8][32];
  threadgroup float sh_g[32];
  threadgroup float sh_beta[32];
  threadgroup float sh_dg_da[32];
  threadgroup float sh_da[8];
  threadgroup float sh_db[8];

  float4 ds_vec = float4(0.0f);
  ulong ck_stride = ulong(Hv) * ulong(Dv) * 128ul;
  ulong my_row = ulong(gid) * 128ul;
  ulong my_chunk_base = ulong(gid) * ulong(C) * 128ul;
  uint num_chunks = (T + C - 1u) / C;
  uint hv_dv = Hv * Dv;

  for (int ci = int(num_chunks) - 1; ci >= 0; ci--) {
    uint t0 = uint(ci) * C;
    uint t1 = min(t0 + C, T);
    uint clen = t1 - t0;

    if (sidx == 0u && lane < clen) {
      uint t = t0 + lane;
      float sp_in = a[ulong(t) * ulong(Hv) + hv] + dtb_h;
      float sp = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
      float sig_sp = (sp_in > 20.0f) ? 1.0f : tq_sig(sp_in);
      float gv = exp(-exp_alog * sp);
      sh_g[lane] = gv;
      sh_dg_da[lane] = -gv * exp_alog * sig_sp;
      sh_beta[lane] = tq_sig(b[ulong(t) * ulong(Hv) + hv]);
    }
    uint pu = lid >> 3;
    uint ps = lid & 7u;
    if (pu < clen) {
      ulong idx_vd = ulong(t0 + pu) * ulong(hv_dv) + ulong(tgid * 8u + ps);
      sh_v[ps][pu] = v[idx_vd];
      sh_dy[ps][pu] = dy[idx_vd];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Forward replay from S_ckpt[ci] -> S_chunk, sh_mem, sh_delta
    float4 s_vec = float4(*(const device packed_float4 *)(S_ckpt + ulong(ci) * ck_stride + my_row + k4));
    for (uint u = 0u; u < clen; u++) {
      *(device packed_float4 *)(S_chunk + my_chunk_base + ulong(u) * 128ul + k4) = packed_float4(s_vec);
      float g = sh_g[u];
      float beta = sh_beta[u];
      ulong qk_off = (ulong(t0 + u) * ulong(Hk) + ulong(hk)) * 128ul + k4;
      float4 kv = float4(*(const device packed_float4 *)(kn + qk_off));
      float4 sg_vec = s_vec * g;
      float mem = simd_sum(dot(sg_vec, kv));
      float delta = (sh_v[sidx][u] - mem) * beta;
      if (lane == 0u) {
        sh_mem[sidx][u] = mem;
        sh_delta[sidx][u] = delta;
      }
      s_vec = sg_vec + kv * delta;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Exact reverse-mode sweep with 8-way SMEM reduction before coalesced atomics
    for (int ui = int(clen) - 1; ui >= 0; ui--) {
      uint u = uint(ui);
      uint t = t0 + u;
      float g = sh_g[u];
      float dg_da = sh_dg_da[u];
      float beta = sh_beta[u];
      float dy_t = sh_dy[sidx][u];
      float vt = sh_v[sidx][u];
      float mem = sh_mem[sidx][u];
      float delta = sh_delta[sidx][u];

      ulong qk_base = (ulong(t) * ulong(Hk) + ulong(hk)) * 128ul;
      float4 s_prev = float4(*(const device packed_float4 *)(S_chunk + my_chunk_base + ulong(u) * 128ul + k4));
      float4 kv = float4(*(const device packed_float4 *)(kn + qk_base + k4));
      float4 qv = float4(*(const device packed_float4 *)(qn + qk_base + k4));

      float4 s_cur = s_prev * g + kv * delta;
      float4 dq_v = dy_t * s_cur;
      red_dq[sidx][k4]      = dq_v.x;
      red_dq[sidx][k4 + 1u] = dq_v.y;
      red_dq[sidx][k4 + 2u] = dq_v.z;
      red_dq[sidx][k4 + 3u] = dq_v.w;

      ds_vec += dy_t * qv;
      float ddelta = simd_sum(dot(ds_vec, kv));
      float b_dd = beta * ddelta;
      float4 ds_dec = ds_vec - b_dd * kv;
      float4 dk_v = delta * ds_vec - b_dd * (g * s_prev);
      red_dk[sidx][k4]      = dk_v.x;
      red_dk[sidx][k4 + 1u] = dk_v.y;
      red_dk[sidx][k4 + 2u] = dk_v.z;
      red_dk[sidx][k4 + 3u] = dk_v.w;

      float dg_sum = simd_sum(dot(ds_dec, s_prev));
      ds_vec = g * ds_dec;

      if (lane == 0u) {
        dv_out[ulong(t) * ulong(hv_dv) + gid] = b_dd;
        sh_db[sidx] = ddelta * (vt - mem) * beta * (1.0f - beta);
        sh_da[sidx] = dg_sum * dg_da;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (lid < 128u) {
        uint k = lid;
        float sdq = red_dq[0][k] + red_dq[1][k] + red_dq[2][k] + red_dq[3][k]
                  + red_dq[4][k] + red_dq[5][k] + red_dq[6][k] + red_dq[7][k];
        atomic_fetch_add_explicit(&dq[qk_base + k], sdq, memory_order_relaxed);
      } else {
        uint k = lid - 128u;
        float sdk = red_dk[0][k] + red_dk[1][k] + red_dk[2][k] + red_dk[3][k]
                  + red_dk[4][k] + red_dk[5][k] + red_dk[6][k] + red_dk[7][k];
        atomic_fetch_add_explicit(&dk[qk_base + k], sdk, memory_order_relaxed);
      }
      if (lid == 0u) {
        float sda = sh_da[0] + sh_da[1] + sh_da[2] + sh_da[3]
                  + sh_da[4] + sh_da[5] + sh_da[6] + sh_da[7];
        atomic_fetch_add_explicit(&da[ulong(t) * ulong(Hv) + hv], sda, memory_order_relaxed);
      } else if (lid == 1u) {
        float sdb = sh_db[0] + sh_db[1] + sh_db[2] + sh_db[3]
                  + sh_db[4] + sh_db[5] + sh_db[6] + sh_db[7];
        atomic_fetch_add_explicit(&db[ulong(t) * ulong(Hv) + hv], sdb, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// 4b. GQA-Shared NAX `matmul2d` FlashAttention Forward & Backward (Hd == 256)
//     Supports exact FP32 (float ST) and fast SFT FP16 (half ST), FP32 softmax & accum.
//     Packs GQA heads together into 32 Q-rows (BT = 32 / g_ratio) for massive KV reuse.
// ============================================================================

static inline void tq_store_tg4(threadgroup float *dst, float4 v) {
  *(threadgroup packed_float4 *)dst = packed_float4(v);
}

static inline void tq_store_tg4(threadgroup half *dst, float4 v) {
  *(threadgroup packed_half4 *)dst = packed_half4(half4(v));
}

template <typename ST, uint KSTEP>
static inline void tq_load_q_32xk(
    device const float *src, threadgroup ST *dst,
    uint t0, uint T, uint Hq, uint hkv, uint g_ratio, uint k0, uint lid) {
  uint n4 = (32u * KSTEP) >> 2;
  uint s4 = KSTEP >> 2;
  for (uint el4 = lid; el4 < n4; el4 += 128u) {
    uint r = el4 / s4;
    uint c4 = (el4 % s4) << 2;
    uint tok_r = t0 + (r / g_ratio);
    uint hq = hkv * g_ratio + (r % g_ratio);
    float4 v = float4(0.0f);
    if (tok_r < T) {
      v = float4(*(const device packed_float4 *)(src + (ulong(tok_r) * ulong(Hq) + ulong(hq)) * 256ul + k0 + c4));
    }
    tq_store_tg4(dst + r * KSTEP + c4, v);
  }
}

template <typename ST, uint W>
static inline void tq_load_kv_32xw(
    device const float *src, threadgroup ST *dst,
    uint s0, uint T, uint Hkv, uint hkv, uint k0, uint lid) {
  uint n4 = (32u * W) >> 2;
  uint s4 = W >> 2;
  for (uint el4 = lid; el4 < n4; el4 += 128u) {
    uint r = el4 / s4;
    uint c4 = (el4 % s4) << 2;
    uint s = s0 + r;
    float4 v = float4(0.0f);
    if (s < T) {
      v = float4(*(const device packed_float4 *)(src + (ulong(s) * ulong(Hkv) + ulong(hkv)) * 256ul + k0 + c4));
    }
    tq_store_tg4(dst + r * W + c4, v);
  }
}

template <typename ST, uint W>
static inline void tq_load_q_32xw_rows(
    device const float *src, threadgroup ST *dst,
    const threadgroup uint *tok_q, const threadgroup uint *hq_q,
    uint T, uint Hq, uint k0, uint lid) {
  uint n4 = (32u * W) >> 2;
  uint s4 = W >> 2;
  for (uint el4 = lid; el4 < n4; el4 += 128u) {
    uint r = el4 / s4;
    uint c4 = (el4 % s4) << 2;
    uint tr = tok_q[r];
    float4 v = float4(0.0f);
    if (tr < T) {
      v = float4(*(const device packed_float4 *)(src + (ulong(tr) * ulong(Hq) + ulong(hq_q[r])) * 256ul + k0 + c4));
    }
    tq_store_tg4(dst + r * W + c4, v);
  }
}

template <typename ST, uint KSTEP>
struct TqAttnFwdSmem {
  float mx[32];
  float sm[32];
  float fac[32];
  float pmx[128];
  float psm[128];
  union {
    struct { ST a[32 * KSTEP]; ST b[32 * KSTEP]; } qk;
    struct { ST a[32 * 32];    ST b[32 * 128];   } pv;
    float s[32 * 32];
    float out[32 * 128];
  } u;
};

template <typename ST, uint KSTEP>
struct TqAttnDqSmem {
  float d_sm[32];
  float lse_sm[32];
  float pd[128];
  union {
    struct { ST a[32 * KSTEP]; ST b[32 * KSTEP]; } qk;
    struct { ST a[32 * 32];    ST b[32 * 128];   } pv;
    float s[32 * 32];
    float out[32 * 128];
  } u;
};

template <typename ST, uint KSTEP>
struct TqAttnDkvSmem {
  float lse_sm[32];
  float d_sm[32];
  uint  tok_q[32];
  uint  hq_q[32];
  union {
    struct {
      ST a[32 * KSTEP];
      ST b[32 * KSTEP];
      float s[32 * 32];
      float dp[32 * 32];
    } qk;
    struct {
      ST a[32 * 32];
      ST b[32 * 128];
    } pv;
    float out[32 * 128];
  } u;
};

template <typename ST, bool RP, uint KSTEP>
static inline void fwd_q4_attn_core(
    device const float *Q,
    device const float *K,
    device const float *V,
    device float       *O,
    device float       *lse_v,
    threadgroup TqAttnFwdSmem<ST, KSTEP> *shm,
    uint T, uint Hq, uint Hkv, float scale,
    uint2 tg, uint lid) {
  uint g_ratio = Hq / Hkv;
  uint BT = 32u / g_ratio;
  uint hkv = tg.x;
  uint t0 = tg.y * BT;
  if (hkv >= Hkv || t0 >= T) return;
  uint t_max = min(t0 + BT - 1u, T - 1u);

  if (lid < 32u) { shm->mx[lid] = 0.0f; shm->sm[lid] = 0.0f; shm->fac[lid] = 1.0f; }

  tensor<threadgroup ST, dextents<int32_t, 2>, tensor_inline> A_qk(shm->u.qk.a, dextents<int32_t, 2>(KSTEP, 32));
  tensor<threadgroup ST, dextents<int32_t, 2>, tensor_inline> B_qk(shm->u.qk.b, dextents<int32_t, 2>(KSTEP, 32));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> S_ten(shm->u.s, dextents<int32_t, 2>(32, 32));
  constexpr auto d_qk = matmul2d_descriptor(32, 32, KSTEP, false, true, RP, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_qk, execution_simdgroups<4>> op_qk;

  tensor<threadgroup ST, dextents<int32_t, 2>, tensor_inline> A_pv(shm->u.pv.a, dextents<int32_t, 2>(32, 32));
  tensor<threadgroup ST, dextents<int32_t, 2>, tensor_inline> B_pv(shm->u.pv.b, dextents<int32_t, 2>(128, 32));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Out128(shm->u.out, dextents<int32_t, 2>(128, 32));
  constexpr auto d_pv = matmul2d_descriptor(32, 128, 32, false, false, RP, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_pv, execution_simdgroups<4>> op_pv;

  auto o0 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A_pv)>, metal::remove_addrspace_t<decltype(B_pv)>, float>();
  auto o1 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A_pv)>, metal::remove_addrspace_t<decltype(B_pv)>, float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
    if (o0.is_valid_element(i)) o0[i] = 0.0f;
    if (o1.is_valid_element(i)) o1[i] = 0.0f;
  }

  uint row = lid & 31u;
  uint c0 = (lid >> 5) * 8u;
  uint tok_r = t0 + (row / g_ratio);

  for (uint s0 = 0u; s0 <= t_max; s0 += 32u) {
    auto ct_s = op_qk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A_qk)>, metal::remove_addrspace_t<decltype(B_qk)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_s.get_capacity(); ++i) {
      if (ct_s.is_valid_element(i)) ct_s[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < 256u; k0 += KSTEP) {
      tq_load_q_32xk<ST, KSTEP>(Q, shm->u.qk.a, t0, T, Hq, hkv, g_ratio, k0, lid);
      tq_load_kv_32xw<ST, KSTEP>(K, shm->u.qk.b, s0, T, Hkv, hkv, k0, lid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op_qk.run(A_qk, B_qk, ct_s);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ct_s.store(S_ten);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool live = (tok_r < T) && (s0 <= tok_r);
    float sv[8];
    float lm = -1e38f;
    for (uint j = 0u; j < 8u; j++) {
      float v_s = shm->u.s[row * 32u + c0 + j] * scale;
      sv[j] = v_s;
      if (live && (s0 + c0 + j) <= tok_r) lm = max(lm, v_s);
    }
    shm->pmx[lid] = lm;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tile_m = max(max(shm->pmx[row], shm->pmx[row + 32u]), max(shm->pmx[row + 64u], shm->pmx[row + 96u]));
    float nm = shm->mx[row];
    float f = 1.0f;
    float p_reg[8];
    float lsum = 0.0f;
    if (live) {
      if (s0 == 0u) {
        nm = tile_m;
        f = 0.0f;
      } else {
        nm = max(shm->mx[row], tile_m);
        f = exp(shm->mx[row] - nm);
      }
      for (uint j = 0u; j < 8u; j++) {
        float pv = ((s0 + c0 + j) <= tok_r) ? exp(sv[j] - nm) : 0.0f;
        p_reg[j] = pv;
        lsum += pv;
      }
    } else {
      for (uint j = 0u; j < 8u; j++) p_reg[j] = 0.0f;
    }
    shm->psm[lid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 32u) {
      float tot_add = shm->psm[row] + shm->psm[row + 32u] + shm->psm[row + 64u] + shm->psm[row + 96u];
      shm->sm[row] = (s0 == 0u) ? tot_add : (shm->sm[row] * f + tot_add);
      shm->mx[row] = nm;
      shm->fac[row] = f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s0 > 0u) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) { auto id = o0.get_multidimensional_index(i); o0[i] *= shm->fac[id[1]]; }
        if (o1.is_valid_element(i)) { auto id = o1.get_multidimensional_index(i); o1[i] *= shm->fac[id[1]]; }
      }
    }

    for (uint j = 0u; j < 8u; j++) shm->u.pv.a[row * 32u + c0 + j] = ST(p_reg[j]);
    tq_load_kv_32xw<ST, 128u>(V, shm->u.pv.b, s0, T, Hkv, hkv, 0u, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_pv.run(A_pv, B_pv, o0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tq_load_kv_32xw<ST, 128u>(V, shm->u.pv.b, s0, T, Hkv, hkv, 128u, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_pv.run(A_pv, B_pv, o1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  o0.store(Out128);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint el4 = lid; el4 < 1024u; el4 += 128u) {
    uint r = el4 >> 5, d4 = (el4 & 31u) << 2;
    uint tr = t0 + (r / g_ratio);
    if (tr < T) {
      uint hq = hkv * g_ratio + (r % g_ratio);
      float inv = 1.0f / shm->sm[r];
      *(device packed_float4 *)(O + (ulong(tr) * ulong(Hq) + ulong(hq)) * 256ul + d4) =
          packed_float4(float4(*(threadgroup packed_float4 *)(shm->u.out + r * 128u + d4)) * inv);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  o1.store(Out128);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint el4 = lid; el4 < 1024u; el4 += 128u) {
    uint r = el4 >> 5, d4 = (el4 & 31u) << 2;
    uint tr = t0 + (r / g_ratio);
    if (tr < T) {
      uint hq = hkv * g_ratio + (r % g_ratio);
      float inv = 1.0f / shm->sm[r];
      *(device packed_float4 *)(O + (ulong(tr) * ulong(Hq) + ulong(hq)) * 256ul + 128u + d4) =
          packed_float4(float4(*(threadgroup packed_float4 *)(shm->u.out + r * 128u + d4)) * inv);
    }
  }
  if (lid < 32u) {
    uint tr = t0 + (lid / g_ratio);
    if (tr < T) {
      uint hq = hkv * g_ratio + (lid % g_ratio);
      lse_v[ulong(tr) * ulong(Hq) + ulong(hq)] = shm->mx[lid] + log(shm->sm[lid]);
    }
  }
}

kernel void fwd_q4_attn_f32(
    device const float *Q     [[buffer(0)]],
    device const float *K     [[buffer(1)]],
    device const float *V     [[buffer(2)]],
    device float       *O     [[buffer(3)]],
    device float       *lse_v [[buffer(4)]],
    constant uint      *p     [[buffer(30)]],
    uint2 tg                  [[threadgroup_position_in_grid]],
    uint lid                  [[thread_index_in_threadgroup]]) {
  threadgroup TqAttnFwdSmem<float, 32u> shm;
  fwd_q4_attn_core<float, false, 32u>(Q, K, V, O, lse_v, &shm, p[0], p[1], p[2], as_type<float>(p[4]), tg, lid);
}

kernel void fwd_q4_attn_f16(
    device const float *Q     [[buffer(0)]],
    device const float *K     [[buffer(1)]],
    device const float *V     [[buffer(2)]],
    device float       *O     [[buffer(3)]],
    device float       *lse_v [[buffer(4)]],
    constant uint      *p     [[buffer(30)]],
    uint2 tg                  [[threadgroup_position_in_grid]],
    uint lid                  [[thread_index_in_threadgroup]]) {
  threadgroup TqAttnFwdSmem<half, 64u> shm;
  fwd_q4_attn_core<half, true, 64u>(Q, K, V, O, lse_v, &shm, p[0], p[1], p[2], as_type<float>(p[4]), tg, lid);
}

template <typename ST, bool RP, uint KSTEP>
static inline void bwd_q4_attn_dq_core(
    device const float *Q,
    device const float *K,
    device const float *V,
    device const float *O,
    device const float *dO,
    device const float *lse_v,
    device float       *dQ,
    device float       *D_vec,
    threadgroup TqAttnDqSmem<ST, KSTEP> *shm,
    uint T, uint Hq, uint Hkv, float scale,
    uint2 tg, uint lid) {
  uint g_ratio = Hq / Hkv;
  uint BT = 32u / g_ratio;
  uint hkv = tg.x;
  uint t0 = tg.y * BT;
  if (hkv >= Hkv || t0 >= T) return;
  uint t_max = min(t0 + BT - 1u, T - 1u);

  uint row = lid & 31u;
  uint grp = lid >> 5;
  uint tok_r = t0 + (row / g_ratio);
  uint hq_r = hkv * g_ratio + (row % g_ratio);

  float d_part = 0.0f;
  if (tok_r < T) {
    ulong q_row_off = (ulong(tok_r) * ulong(Hq) + ulong(hq_r)) * 256ul + ulong(grp * 64u);
    for (uint q = 0u; q < 16u; q++) {
      float4 do4 = float4(*(const device packed_float4 *)(dO + q_row_off + q * 4u));
      float4 o4  = float4(*(const device packed_float4 *)(O  + q_row_off + q * 4u));
      d_part += dot(do4, o4);
    }
  }
  shm->pd[lid] = d_part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid < 32u) {
    float di = shm->pd[lid] + shm->pd[lid + 32u] + shm->pd[lid + 64u] + shm->pd[lid + 96u];
    shm->d_sm[lid] = di;
    if (tok_r < T) {
      ulong qid = ulong(tok_r) * ulong(Hq) + ulong(hq_r);
      D_vec[qid] = di;
      shm->lse_sm[lid] = lse_v[qid];
    } else {
      shm->lse_sm[lid] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  tensor<threadgroup ST, dextents<int32_t, 2>, tensor_inline> A_qk(shm->u.qk.a, dextents<int32_t, 2>(KSTEP, 32));
  tensor<threadgroup ST, dextents<int32_t, 2>, tensor_inline> B_qk(shm->u.qk.b, dextents<int32_t, 2>(KSTEP, 32));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> S_ten(shm->u.s, dextents<int32_t, 2>(32, 32));
  constexpr auto d_qk = matmul2d_descriptor(32, 32, KSTEP, false, true, RP, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_qk, execution_simdgroups<4>> op_qk;

  tensor<threadgroup ST, dextents<int32_t, 2>, tensor_inline> A_pv(shm->u.pv.a, dextents<int32_t, 2>(32, 32));
  tensor<threadgroup ST, dextents<int32_t, 2>, tensor_inline> B_pv(shm->u.pv.b, dextents<int32_t, 2>(128, 32));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Out128(shm->u.out, dextents<int32_t, 2>(128, 32));
  constexpr auto d_pv = matmul2d_descriptor(32, 128, 32, false, false, RP, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_pv, execution_simdgroups<4>> op_pv;

  auto dq0 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A_pv)>, metal::remove_addrspace_t<decltype(B_pv)>, float>();
  auto dq1 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A_pv)>, metal::remove_addrspace_t<decltype(B_pv)>, float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < dq0.get_capacity(); ++i) {
    if (dq0.is_valid_element(i)) dq0[i] = 0.0f;
    if (dq1.is_valid_element(i)) dq1[i] = 0.0f;
  }

  uint c0 = grp * 8u;
  for (uint s0 = 0u; s0 <= t_max; s0 += 32u) {
    auto ct_s = op_qk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A_qk)>, metal::remove_addrspace_t<decltype(B_qk)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_s.get_capacity(); ++i) { if (ct_s.is_valid_element(i)) ct_s[i] = 0.0f; }

    for (uint k0 = 0u; k0 < 256u; k0 += KSTEP) {
      tq_load_q_32xk<ST, KSTEP>(Q, shm->u.qk.a, t0, T, Hq, hkv, g_ratio, k0, lid);
      tq_load_kv_32xw<ST, KSTEP>(K, shm->u.qk.b, s0, T, Hkv, hkv, k0, lid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op_qk.run(A_qk, B_qk, ct_s);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    ct_s.store(S_ten);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p_reg[8];
    bool live = (tok_r < T) && (s0 <= tok_r);
    float lse_r = shm->lse_sm[row];
    for (uint j = 0u; j < 8u; j++) {
      if (live && (s0 + c0 + j) <= tok_r) {
        p_reg[j] = exp(shm->u.s[row * 32u + c0 + j] * scale - lse_r);
      } else {
        p_reg[j] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ct_dp = op_qk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A_qk)>, metal::remove_addrspace_t<decltype(B_qk)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_dp.get_capacity(); ++i) { if (ct_dp.is_valid_element(i)) ct_dp[i] = 0.0f; }

    for (uint k0 = 0u; k0 < 256u; k0 += KSTEP) {
      tq_load_q_32xk<ST, KSTEP>(dO, shm->u.qk.a, t0, T, Hq, hkv, g_ratio, k0, lid);
      tq_load_kv_32xw<ST, KSTEP>(V, shm->u.qk.b, s0, T, Hkv, hkv, k0, lid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op_qk.run(A_qk, B_qk, ct_dp);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    ct_dp.store(S_ten);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float d_r = shm->d_sm[row];
    float ds_reg[8];
    for (uint j = 0u; j < 8u; j++) {
      ds_reg[j] = p_reg[j] * (shm->u.s[row * 32u + c0 + j] - d_r) * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0u; j < 8u; j++) shm->u.pv.a[row * 32u + c0 + j] = ST(ds_reg[j]);
    tq_load_kv_32xw<ST, 128u>(K, shm->u.pv.b, s0, T, Hkv, hkv, 0u, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_pv.run(A_pv, B_pv, dq0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tq_load_kv_32xw<ST, 128u>(K, shm->u.pv.b, s0, T, Hkv, hkv, 128u, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_pv.run(A_pv, B_pv, dq1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  dq0.store(Out128);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint el4 = lid; el4 < 1024u; el4 += 128u) {
    uint r = el4 >> 5, d4 = (el4 & 31u) << 2;
    uint tr = t0 + (r / g_ratio);
    if (tr < T) {
      uint hq = hkv * g_ratio + (r % g_ratio);
      *(device packed_float4 *)(dQ + (ulong(tr) * ulong(Hq) + ulong(hq)) * 256ul + d4) =
          *(threadgroup packed_float4 *)(shm->u.out + r * 128u + d4);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  dq1.store(Out128);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint el4 = lid; el4 < 1024u; el4 += 128u) {
    uint r = el4 >> 5, d4 = (el4 & 31u) << 2;
    uint tr = t0 + (r / g_ratio);
    if (tr < T) {
      uint hq = hkv * g_ratio + (r % g_ratio);
      *(device packed_float4 *)(dQ + (ulong(tr) * ulong(Hq) + ulong(hq)) * 256ul + 128u + d4) =
          *(threadgroup packed_float4 *)(shm->u.out + r * 128u + d4);
    }
  }
}

kernel void bwd_q4_attn_dq_f32(
    device const float *Q     [[buffer(0)]],
    device const float *K     [[buffer(1)]],
    device const float *V     [[buffer(2)]],
    device const float *O     [[buffer(3)]],
    device const float *dO    [[buffer(4)]],
    device const float *lse_v [[buffer(5)]],
    device float       *dQ    [[buffer(6)]],
    device float       *D_vec [[buffer(7)]],
    constant uint      *p     [[buffer(30)]],
    uint2 tg                  [[threadgroup_position_in_grid]],
    uint lid                  [[thread_index_in_threadgroup]]) {
  threadgroup TqAttnDqSmem<float, 32u> shm;
  bwd_q4_attn_dq_core<float, false, 32u>(Q, K, V, O, dO, lse_v, dQ, D_vec, &shm, p[0], p[1], p[2], as_type<float>(p[4]), tg, lid);
}

kernel void bwd_q4_attn_dq_f16(
    device const float *Q     [[buffer(0)]],
    device const float *K     [[buffer(1)]],
    device const float *V     [[buffer(2)]],
    device const float *O     [[buffer(3)]],
    device const float *dO    [[buffer(4)]],
    device const float *lse_v [[buffer(5)]],
    device float       *dQ    [[buffer(6)]],
    device float       *D_vec [[buffer(7)]],
    constant uint      *p     [[buffer(30)]],
    uint2 tg                  [[threadgroup_position_in_grid]],
    uint lid                  [[thread_index_in_threadgroup]]) {
  threadgroup TqAttnDqSmem<half, 64u> shm;
  bwd_q4_attn_dq_core<half, true, 64u>(Q, K, V, O, dO, lse_v, dQ, D_vec, &shm, p[0], p[1], p[2], as_type<float>(p[4]), tg, lid);
}

// Note: caller MUST zero dK and dV before dispatching (atomic accumulators).
// Grid: gx = Hkv * 128, gy = ((T + 31) / 32) * split_t, gw = 128.
template <typename ST, bool RP, uint KSTEP>
static inline void bwd_q4_attn_dkv_core(
    device const float   *Q,
    device const float   *K,
    device const float   *V,
    device const float   *dO,
    device const float   *D_vec,
    device const float   *lse_v,
    device atomic<float> *dK,
    device atomic<float> *dV,
    threadgroup TqAttnDkvSmem<ST, KSTEP> *shm,
    uint T, uint Hq, uint Hkv, float scale, uint split_t,
    uint2 tg, uint lid) {
  uint g_ratio = Hq / Hkv;
  uint BT = 32u / g_ratio;
  uint ns = (T + 31u) >> 5;
  uint hkv = tg.x;
  uint s_tile = tg.y % ns;
  uint gz_i = tg.y / ns;
  uint s0 = s_tile * 32u;
  uint t0_base = (s0 / BT) * BT + gz_i * BT;
  if (hkv >= Hkv || gz_i >= split_t || s0 >= T || t0_base >= T) return;

  tensor<threadgroup ST, dextents<int32_t, 2>, tensor_inline> A_qk(shm->u.qk.a, dextents<int32_t, 2>(KSTEP, 32));
  tensor<threadgroup ST, dextents<int32_t, 2>, tensor_inline> B_qk(shm->u.qk.b, dextents<int32_t, 2>(KSTEP, 32));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> S_ten(shm->u.qk.s, dextents<int32_t, 2>(32, 32));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> DP_ten(shm->u.qk.dp, dextents<int32_t, 2>(32, 32));
  constexpr auto d_qk = matmul2d_descriptor(32, 32, KSTEP, false, true, RP, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_qk, execution_simdgroups<4>> op_qk;

  tensor<threadgroup ST, dextents<int32_t, 2>, tensor_inline> A_pv(shm->u.pv.a, dextents<int32_t, 2>(32, 32));
  tensor<threadgroup ST, dextents<int32_t, 2>, tensor_inline> B_pv(shm->u.pv.b, dextents<int32_t, 2>(128, 32));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Out128(shm->u.out, dextents<int32_t, 2>(128, 32));
  constexpr auto d_pv = matmul2d_descriptor(32, 128, 32, false, false, RP, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_pv, execution_simdgroups<4>> op_pv;

  auto dk0 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A_pv)>, metal::remove_addrspace_t<decltype(B_pv)>, float>();
  auto dk1 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A_pv)>, metal::remove_addrspace_t<decltype(B_pv)>, float>();
  auto dv0 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A_pv)>, metal::remove_addrspace_t<decltype(B_pv)>, float>();
  auto dv1 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A_pv)>, metal::remove_addrspace_t<decltype(B_pv)>, float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < dk0.get_capacity(); ++i) {
    if (dk0.is_valid_element(i)) dk0[i] = 0.0f;
    if (dk1.is_valid_element(i)) dk1[i] = 0.0f;
    if (dv0.is_valid_element(i)) dv0[i] = 0.0f;
    if (dv1.is_valid_element(i)) dv1[i] = 0.0f;
  }

  uint s_row = lid & 31u;
  uint c0 = (lid >> 5) * 8u;
  uint s_abs = s0 + s_row;

  for (uint t0 = t0_base; t0 < T; t0 += split_t * BT) {
    if (lid < 32u) {
      uint tr = t0 + (lid / g_ratio);
      uint hqr = hkv * g_ratio + (lid % g_ratio);
      shm->tok_q[lid] = tr;
      shm->hq_q[lid] = hqr;
      if (tr < T) {
        ulong qid = ulong(tr) * ulong(Hq) + ulong(hqr);
        shm->lse_sm[lid] = lse_v[qid];
        shm->d_sm[lid] = D_vec[qid];
      } else {
        shm->lse_sm[lid] = 0.0f;
        shm->d_sm[lid] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ct_tmp = op_qk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A_qk)>, metal::remove_addrspace_t<decltype(B_qk)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_tmp.get_capacity(); ++i) { if (ct_tmp.is_valid_element(i)) ct_tmp[i] = 0.0f; }

    for (uint k0 = 0u; k0 < 256u; k0 += KSTEP) {
      tq_load_kv_32xw<ST, KSTEP>(K, shm->u.qk.a, s0, T, Hkv, hkv, k0, lid);
      tq_load_q_32xw_rows<ST, KSTEP>(Q, shm->u.qk.b, shm->tok_q, shm->hq_q, T, Hq, k0, lid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op_qk.run(A_qk, B_qk, ct_tmp);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    ct_tmp.store(S_ten);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_tmp.get_capacity(); ++i) { if (ct_tmp.is_valid_element(i)) ct_tmp[i] = 0.0f; }

    for (uint k0 = 0u; k0 < 256u; k0 += KSTEP) {
      tq_load_kv_32xw<ST, KSTEP>(V, shm->u.qk.a, s0, T, Hkv, hkv, k0, lid);
      tq_load_q_32xw_rows<ST, KSTEP>(dO, shm->u.qk.b, shm->tok_q, shm->hq_q, T, Hq, k0, lid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op_qk.run(A_qk, B_qk, ct_tmp);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    ct_tmp.store(DP_ten);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p_reg[8];
    float ds_reg[8];
    for (uint j = 0u; j < 8u; j++) {
      uint qc = c0 + j;
      uint tr = shm->tok_q[qc];
      if (s_abs < T && tr < T && s_abs <= tr) {
        float pv = exp(shm->u.qk.s[s_row * 32u + qc] * scale - shm->lse_sm[qc]);
        float dpv = shm->u.qk.dp[s_row * 32u + qc];
        p_reg[j] = pv;
        ds_reg[j] = pv * (dpv - shm->d_sm[qc]) * scale;
      } else {
        p_reg[j] = 0.0f;
        ds_reg[j] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0u; j < 8u; j++) shm->u.pv.a[s_row * 32u + c0 + j] = ST(p_reg[j]);
    tq_load_q_32xw_rows<ST, 128u>(dO, shm->u.pv.b, shm->tok_q, shm->hq_q, T, Hq, 0u, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_pv.run(A_pv, B_pv, dv0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tq_load_q_32xw_rows<ST, 128u>(dO, shm->u.pv.b, shm->tok_q, shm->hq_q, T, Hq, 128u, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_pv.run(A_pv, B_pv, dv1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0u; j < 8u; j++) shm->u.pv.a[s_row * 32u + c0 + j] = ST(ds_reg[j]);
    tq_load_q_32xw_rows<ST, 128u>(Q, shm->u.pv.b, shm->tok_q, shm->hq_q, T, Hq, 0u, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_pv.run(A_pv, B_pv, dk0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tq_load_q_32xw_rows<ST, 128u>(Q, shm->u.pv.b, shm->tok_q, shm->hq_q, T, Hq, 128u, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_pv.run(A_pv, B_pv, dk1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  dk0.store(Out128);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint el = lid; el < 4096u; el += 128u) {
    uint r = el >> 7, c = el & 127u;
    if (s0 + r < T) {
      atomic_fetch_add_explicit(&dK[(ulong(s0 + r) * ulong(Hkv) + ulong(hkv)) * 256ul + c], shm->u.out[el], memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  dk1.store(Out128);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint el = lid; el < 4096u; el += 128u) {
    uint r = el >> 7, c = el & 127u;
    if (s0 + r < T) {
      atomic_fetch_add_explicit(&dK[(ulong(s0 + r) * ulong(Hkv) + ulong(hkv)) * 256ul + 128u + c], shm->u.out[el], memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  dv0.store(Out128);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint el = lid; el < 4096u; el += 128u) {
    uint r = el >> 7, c = el & 127u;
    if (s0 + r < T) {
      atomic_fetch_add_explicit(&dV[(ulong(s0 + r) * ulong(Hkv) + ulong(hkv)) * 256ul + c], shm->u.out[el], memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  dv1.store(Out128);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint el = lid; el < 4096u; el += 128u) {
    uint r = el >> 7, c = el & 127u;
    if (s0 + r < T) {
      atomic_fetch_add_explicit(&dV[(ulong(s0 + r) * ulong(Hkv) + ulong(hkv)) * 256ul + 128u + c], shm->u.out[el], memory_order_relaxed);
    }
  }
}

kernel void bwd_q4_attn_dkv_f32(
    device const float   *Q     [[buffer(0)]],
    device const float   *K     [[buffer(1)]],
    device const float   *V     [[buffer(2)]],
    device const float   *dO    [[buffer(3)]],
    device const float   *D_vec [[buffer(4)]],
    device const float   *lse_v [[buffer(5)]],
    device atomic<float> *dK    [[buffer(6)]],
    device atomic<float> *dV    [[buffer(7)]],
    constant uint        *p     [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  threadgroup TqAttnDkvSmem<float, 32u> shm;
  bwd_q4_attn_dkv_core<float, false, 32u>(Q, K, V, dO, D_vec, lse_v, dK, dV, &shm, p[0], p[1], p[2], as_type<float>(p[4]), p[5], tg, lid);
}

kernel void bwd_q4_attn_dkv_f16(
    device const float   *Q     [[buffer(0)]],
    device const float   *K     [[buffer(1)]],
    device const float   *V     [[buffer(2)]],
    device const float   *dO    [[buffer(3)]],
    device const float   *D_vec [[buffer(4)]],
    device const float   *lse_v [[buffer(5)]],
    device atomic<float> *dK    [[buffer(6)]],
    device atomic<float> *dV    [[buffer(7)]],
    constant uint        *p     [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  threadgroup TqAttnDkvSmem<half, 64u> shm;
  bwd_q4_attn_dkv_core<half, true, 64u>(Q, K, V, dO, D_vec, lse_v, dK, dV, &shm, p[0], p[1], p[2], as_type<float>(p[4]), p[5], tg, lid);
}

// ============================================================================
// 5. Compiler-Derived Gated RMSNorm Forward & Backward (`compiler/autodiff`, ADR 0794)
//    `out = rmsnorm(y, w) * act(z)` (`use_sigmoid = 1`: sigmoid, `0`: silu).
//    y, z, out, dy, dz: [N, Dv], w: [Dv] (F32); p = [N, Dv, as_type<uint>(eps), use_sigmoid]
// ============================================================================

static inline float wg_sum_q4_ad(float v, threadgroup float *s_red, uint lid, uint lane, uint sidx, uint n_sg) {
  float s = simd_sum(v);
  if (n_sg == 1u) return s;
  if (lane == 0u) s_red[sidx] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sidx == 0u) {
    float t = (lane < n_sg) ? s_red[lane] : 0.0f;
    t = simd_sum(t);
    if (lane == 0u) s_red[0] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float res = s_red[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return res;
}

kernel void fwd_gnorm_gated(
    device const float *y [[buffer(0)]],
    device const float *z [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint *p [[buffer(30)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint2 tg_sz [[threads_per_threadgroup]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]) {
  threadgroup float s_red[8];
  uint row = tgp.y * ntg.x + tgp.x;
  uint tg_w = tg_sz.x;
  uint T_cnt = p[0];
  uint D = p[1];
  if (row >= T_cnt || D == 0u) return;
  ulong base = ulong(row) * ulong(D);
  if ((D & 3u) == 0u) {
    float4 acc4_6 = float4(0.0f);
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(y + base))[d4];
      float4 v_5 = (v_0 * v_0);
      acc4_6 += v_5;
    }
    float acc_6 = (acc4_6.x + acc4_6.y) + (acc4_6.z + acc4_6.w);
    float s_6 = wg_sum_q4_ad(acc_6, s_red, lid, lane, sidx, n_sg);
    float s_8 = (s_6 / float(D));
    float s_9 = (s_8 + as_type<float>(p[2]));
    float s_10 = rsqrt(s_9);
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(y + base))[d4];
      float4 v_1 = ((device const float4 *)(z + base))[d4];
      float4 v_2 = ((device const float4 *)w)[d4];
      float4 v_11 = (1.0f / (1.0f + exp(-v_1)));
      float4 v_12 = (v_1 * v_11);
      float4 v_13 = ((p[3] != 0u) ? float4(v_11) : float4(v_12));
      float4 v_14 = (v_0 * s_10);
      float4 v_15 = (v_14 * v_2);
      float4 v_16 = (v_15 * v_13);
      ((device float4 *)(out + base))[d4] = float4(v_16);
    }
  } else {
    float acc_6 = 0.0f;
    for (uint d = lid; d < D; d += tg_w) {
      float v_0 = y[base + d];
      float v_5 = (v_0 * v_0);
      acc_6 += v_5;
    }
    float s_6 = wg_sum_q4_ad(acc_6, s_red, lid, lane, sidx, n_sg);
    float s_8 = (s_6 / float(D));
    float s_9 = (s_8 + as_type<float>(p[2]));
    float s_10 = rsqrt(s_9);
    for (uint d = lid; d < D; d += tg_w) {
      float v_0 = y[base + d];
      float v_1 = z[base + d];
      float v_2 = w[d];
      float v_11 = (1.0f / (1.0f + exp(-v_1)));
      float v_12 = (v_1 * v_11);
      float v_13 = ((p[3] != 0u) ? v_11 : v_12);
      float v_14 = (v_0 * s_10);
      float v_15 = (v_14 * v_2);
      float v_16 = (v_15 * v_13);
      out[base + d] = v_16;
    }
  }
}

kernel void bwd_gnorm_gated(
    device const float *y [[buffer(0)]],
    device const float *z [[buffer(1)]],
    device const float *w [[buffer(2)]],
    device const float *dout [[buffer(3)]],
    device float *dy [[buffer(4)]],
    device float *dz [[buffer(5)]],
    constant uint *p [[buffer(30)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint2 tg_sz [[threads_per_threadgroup]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]) {
  threadgroup float s_red[8];
  uint row = tgp.y * ntg.x + tgp.x;
  uint tg_w = tg_sz.x;
  uint T_cnt = p[0];
  uint D = p[1];
  if (row >= T_cnt || D == 0u) return;
  ulong base = ulong(row) * ulong(D);
  if ((D & 3u) == 0u) {
    float4 acc4_6 = float4(0.0f);
    float4 acc4_22 = float4(0.0f);
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(y + base))[d4];
      float4 v_1 = ((device const float4 *)(z + base))[d4];
      float4 v_2 = ((device const float4 *)w)[d4];
      float4 v_5 = (v_0 * v_0);
      float4 v_11 = (1.0f / (1.0f + exp(-v_1)));
      float4 v_12 = (v_1 * v_11);
      float4 v_13 = ((p[3] != 0u) ? float4(v_11) : float4(v_12));
      float4 v_16 = ((device const float4 *)(dout + base))[d4];
      float4 v_17 = (v_16 * v_13);
      float4 v_19 = (v_17 * v_2);
      float4 v_21 = (v_19 * v_0);
      acc4_6 += v_5;
      acc4_22 += v_21;
    }
    float acc_6 = (acc4_6.x + acc4_6.y) + (acc4_6.z + acc4_6.w);
    float acc_22 = (acc4_22.x + acc4_22.y) + (acc4_22.z + acc4_22.w);
    float s_6 = wg_sum_q4_ad(acc_6, s_red, lid, lane, sidx, n_sg);
    float s_22 = wg_sum_q4_ad(acc_22, s_red, lid, lane, sidx, n_sg);
    float s_8 = (s_6 / float(D));
    float s_9 = (s_8 + as_type<float>(p[2]));
    float s_10 = rsqrt(s_9);
    float s_35 = (s_10 * s_10);
    float s_36 = (s_35 * s_10);
    float s_37 = (-0.5f * s_36);
    float s_38 = (s_22 * s_37);
    float s_39 = (s_38 / float(D));
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(y + base))[d4];
      float4 v_1 = ((device const float4 *)(z + base))[d4];
      float4 v_2 = ((device const float4 *)w)[d4];
      float4 v_11 = (1.0f / (1.0f + exp(-v_1)));
      float4 v_12 = (v_1 * v_11);
      float4 v_13 = ((p[3] != 0u) ? float4(v_11) : float4(v_12));
      float4 v_14 = (v_0 * s_10);
      float4 v_15 = (v_14 * v_2);
      float4 v_16 = ((device const float4 *)(dout + base))[d4];
      float4 v_17 = (v_16 * v_13);
      float4 v_18 = (v_16 * v_15);
      float4 v_19 = (v_17 * v_2);
      float4 v_20 = (v_19 * s_10);
      float4 v_24 = ((p[3] != 0u) ? float4(v_18) : float4(0.0f));
      float4 v_25 = ((p[3] != 0u) ? float4(0.0f) : float4(v_18));
      float4 v_26 = (v_25 * v_11);
      float4 v_27 = (v_25 * v_1);
      float4 v_28 = (v_24 + v_27);
      float4 v_30 = (1.0f - v_11);
      float4 v_31 = (v_11 * v_30);
      float4 v_32 = (v_28 * v_31);
      float4 v_33 = (v_26 + v_32);
      float4 v_40 = (s_39 * v_0);
      float4 v_41 = (v_20 + v_40);
      float4 v_42 = (v_41 + v_40);
      ((device float4 *)(dy + base))[d4] = float4(v_42);
      ((device float4 *)(dz + base))[d4] = float4(v_33);
    }
  } else {
    float acc_6 = 0.0f;
    float acc_22 = 0.0f;
    for (uint d = lid; d < D; d += tg_w) {
      float v_0 = y[base + d];
      float v_1 = z[base + d];
      float v_2 = w[d];
      float v_5 = (v_0 * v_0);
      float v_11 = (1.0f / (1.0f + exp(-v_1)));
      float v_12 = (v_1 * v_11);
      float v_13 = ((p[3] != 0u) ? v_11 : v_12);
      float v_16 = dout[base + d];
      float v_17 = (v_16 * v_13);
      float v_19 = (v_17 * v_2);
      float v_21 = (v_19 * v_0);
      acc_6 += v_5;
      acc_22 += v_21;
    }
    float s_6 = wg_sum_q4_ad(acc_6, s_red, lid, lane, sidx, n_sg);
    float s_22 = wg_sum_q4_ad(acc_22, s_red, lid, lane, sidx, n_sg);
    float s_8 = (s_6 / float(D));
    float s_9 = (s_8 + as_type<float>(p[2]));
    float s_10 = rsqrt(s_9);
    float s_35 = (s_10 * s_10);
    float s_36 = (s_35 * s_10);
    float s_37 = (-0.5f * s_36);
    float s_38 = (s_22 * s_37);
    float s_39 = (s_38 / float(D));
    for (uint d = lid; d < D; d += tg_w) {
      float v_0 = y[base + d];
      float v_1 = z[base + d];
      float v_2 = w[d];
      float v_11 = (1.0f / (1.0f + exp(-v_1)));
      float v_12 = (v_1 * v_11);
      float v_13 = ((p[3] != 0u) ? v_11 : v_12);
      float v_14 = (v_0 * s_10);
      float v_15 = (v_14 * v_2);
      float v_16 = dout[base + d];
      float v_17 = (v_16 * v_13);
      float v_18 = (v_16 * v_15);
      float v_19 = (v_17 * v_2);
      float v_20 = (v_19 * s_10);
      float v_24 = ((p[3] != 0u) ? v_18 : 0.0f);
      float v_25 = ((p[3] != 0u) ? 0.0f : v_18);
      float v_26 = (v_25 * v_11);
      float v_27 = (v_25 * v_1);
      float v_28 = (v_24 + v_27);
      float v_30 = (1.0f - v_11);
      float v_31 = (v_11 * v_30);
      float v_32 = (v_28 * v_31);
      float v_33 = (v_26 + v_32);
      float v_40 = (s_39 * v_0);
      float v_41 = (v_20 + v_40);
      float v_42 = (v_41 + v_40);
      dy[base + d] = v_42;
      dz[base + d] = v_33;
    }
  }
}

// ============================================================================
// 6. Compiler-Derived Qwen4 4-Stream Group RMSNorm Forward & Backward (`compiler/autodiff`, ADR 0794)
//    x [T, hc, D], w [hc, D] (F32) -> out [T, hc, D]; p = [T, D, hc, as_type<uint>(eps)]
// ============================================================================

kernel void fwd_q4_grms(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint *p [[buffer(30)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint2 tg_sz [[threads_per_threadgroup]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]) {
  threadgroup float s_red[8];
  uint row = tgp.y * ntg.x + tgp.x;
  uint tg_w = tg_sz.x;
  uint T_cnt = p[0];
  uint D = p[1];
  uint HC = p[2];
  if (row >= T_cnt * HC || D == 0u) return;
  ulong base = ulong(row) * ulong(D);
  ulong wbase = ulong(row % HC) * ulong(D);
  if ((D & 3u) == 0u) {
    float4 acc4_4 = float4(0.0f);
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(x + base))[d4];
      float4 v_3 = (v_0 * v_0);
      acc4_4 += v_3;
    }
    float acc_4 = (acc4_4.x + acc4_4.y) + (acc4_4.z + acc4_4.w);
    float s_4 = wg_sum_q4_ad(acc_4, s_red, lid, lane, sidx, n_sg);
    float s_6 = (s_4 / float(D));
    float s_7 = (s_6 + as_type<float>(p[3]));
    float s_8 = rsqrt(s_7);
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(x + base))[d4];
      float4 v_1 = ((device const float4 *)(w + wbase))[d4];
      float4 v_9 = (v_0 * s_8);
      float4 v_10 = (v_9 * v_1);
      ((device float4 *)(out + base))[d4] = float4(v_10);
    }
  } else {
    float acc_4 = 0.0f;
    for (uint d = lid; d < D; d += tg_w) {
      float v_0 = x[base + d];
      float v_3 = (v_0 * v_0);
      acc_4 += v_3;
    }
    float s_4 = wg_sum_q4_ad(acc_4, s_red, lid, lane, sidx, n_sg);
    float s_6 = (s_4 / float(D));
    float s_7 = (s_6 + as_type<float>(p[3]));
    float s_8 = rsqrt(s_7);
    for (uint d = lid; d < D; d += tg_w) {
      float v_0 = x[base + d];
      float v_1 = w[wbase + d];
      float v_9 = (v_0 * s_8);
      float v_10 = (v_9 * v_1);
      out[base + d] = v_10;
    }
  }
}

kernel void bwd_q4_grms(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *dy [[buffer(2)]],
    device float *dx [[buffer(3)]],
    constant uint *p [[buffer(30)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint2 tg_sz [[threads_per_threadgroup]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]) {
  threadgroup float s_red[8];
  uint row = tgp.y * ntg.x + tgp.x;
  uint tg_w = tg_sz.x;
  uint T_cnt = p[0];
  uint D = p[1];
  uint HC = p[2];
  if (row >= T_cnt * HC || D == 0u) return;
  ulong base = ulong(row) * ulong(D);
  ulong wbase = ulong(row % HC) * ulong(D);
  if ((D & 3u) == 0u) {
    float4 acc4_4 = float4(0.0f);
    float4 acc4_13 = float4(0.0f);
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(x + base))[d4];
      float4 v_1 = ((device const float4 *)(w + wbase))[d4];
      float4 v_3 = (v_0 * v_0);
      float4 v_9 = ((device const float4 *)(dy + base))[d4];
      float4 v_10 = (v_9 * v_1);
      float4 v_12 = (v_10 * v_0);
      acc4_4 += v_3;
      acc4_13 += v_12;
    }
    float acc_4 = (acc4_4.x + acc4_4.y) + (acc4_4.z + acc4_4.w);
    float acc_13 = (acc4_13.x + acc4_13.y) + (acc4_13.z + acc4_13.w);
    float s_4 = wg_sum_q4_ad(acc_4, s_red, lid, lane, sidx, n_sg);
    float s_13 = wg_sum_q4_ad(acc_13, s_red, lid, lane, sidx, n_sg);
    float s_6 = (s_4 / float(D));
    float s_7 = (s_6 + as_type<float>(p[3]));
    float s_8 = rsqrt(s_7);
    float s_15 = (s_8 * s_8);
    float s_16 = (s_15 * s_8);
    float s_17 = (-0.5f * s_16);
    float s_18 = (s_13 * s_17);
    float s_19 = (s_18 / float(D));
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(x + base))[d4];
      float4 v_1 = ((device const float4 *)(w + wbase))[d4];
      float4 v_9 = ((device const float4 *)(dy + base))[d4];
      float4 v_10 = (v_9 * v_1);
      float4 v_11 = (v_10 * s_8);
      float4 v_20 = (s_19 * v_0);
      float4 v_21 = (v_11 + v_20);
      float4 v_22 = (v_21 + v_20);
      ((device float4 *)(dx + base))[d4] = float4(v_22);
    }
  } else {
    float acc_4 = 0.0f;
    float acc_13 = 0.0f;
    for (uint d = lid; d < D; d += tg_w) {
      float v_0 = x[base + d];
      float v_1 = w[wbase + d];
      float v_3 = (v_0 * v_0);
      float v_9 = dy[base + d];
      float v_10 = (v_9 * v_1);
      float v_12 = (v_10 * v_0);
      acc_4 += v_3;
      acc_13 += v_12;
    }
    float s_4 = wg_sum_q4_ad(acc_4, s_red, lid, lane, sidx, n_sg);
    float s_13 = wg_sum_q4_ad(acc_13, s_red, lid, lane, sidx, n_sg);
    float s_6 = (s_4 / float(D));
    float s_7 = (s_6 + as_type<float>(p[3]));
    float s_8 = rsqrt(s_7);
    float s_15 = (s_8 * s_8);
    float s_16 = (s_15 * s_8);
    float s_17 = (-0.5f * s_16);
    float s_18 = (s_13 * s_17);
    float s_19 = (s_18 / float(D));
    for (uint d = lid; d < D; d += tg_w) {
      float v_0 = x[base + d];
      float v_1 = w[wbase + d];
      float v_9 = dy[base + d];
      float v_10 = (v_9 * v_1);
      float v_11 = (v_10 * s_8);
      float v_20 = (s_19 * v_0);
      float v_21 = (v_11 + v_20);
      float v_22 = (v_21 + v_20);
      dx[base + d] = v_22;
    }
  }
}

// Accumulating variant of bwd_q4_grms (keeps bwd_q4_grms bit-identical for autodiff manifest checks).
kernel void bwd_q4_grms_add(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device const float *dy [[buffer(2)]],
    device float *dx [[buffer(3)]],
    constant uint *p [[buffer(30)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint2 tg_sz [[threads_per_threadgroup]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]) {
  threadgroup float s_red[8];
  uint row = tgp.y * ntg.x + tgp.x;
  uint tg_w = tg_sz.x;
  uint T_cnt = p[0];
  uint D = p[1];
  uint HC = p[2];
  if (row >= T_cnt * HC || D == 0u) return;
  ulong base = ulong(row) * ulong(D);
  ulong wbase = ulong(row % HC) * ulong(D);
  float acc_4 = 0.0f;
  float acc_13 = 0.0f;
  for (uint d = lid; d < D; d += tg_w) {
    float v_0 = x[base + d];
    float v_1 = w[wbase + d];
    float v_9 = dy[base + d];
    acc_4 += v_0 * v_0;
    acc_13 += (v_9 * v_1) * v_0;
  }
  float s_4 = wg_sum_q4_ad(acc_4, s_red, lid, lane, sidx, n_sg);
  float s_13 = wg_sum_q4_ad(acc_13, s_red, lid, lane, sidx, n_sg);
  float s_8 = rsqrt(s_4 / float(D) + as_type<float>(p[3]));
  float s_19 = (s_13 * (-0.5f * s_8 * s_8 * s_8)) / float(D);
  for (uint d = lid; d < D; d += tg_w) {
    float v_0 = x[base + d];
    float v_11 = (dy[base + d] * w[wbase + d]) * s_8;
    float v_20 = s_19 * v_0;
    dx[base + d] += (v_11 + v_20) + v_20;
  }
}

// hc_down_act forward & backward:
//   raw: [T, rows], low: [T, lr], inj: [T, hc] (when rows == lr + hc)
//   p = [T, lr, rows, hc]
kernel void fwd_q4_hc_down_act(
    device const float *raw [[buffer(0)]],
    device float       *low [[buffer(1)]],
    device float       *inj [[buffer(2)]],
    constant uint      *p   [[buffer(30)]],
    uint idx                [[thread_position_in_grid]]) {
  uint T = p[0], lr = p[1], rows = p[2], hc = p[3];
  if (idx >= T * rows) return;
  uint t = idx / rows;
  uint r = idx % rows;
  float sc = raw[idx] / float(hc);
  if (r < lr) {
    low[ulong(t) * ulong(lr) + r] = tq_silu(sc);
  } else {
    inj[ulong(t) * ulong(hc) + (r - lr)] = 2.0f * tq_sig(sc);
  }
}

kernel void bwd_q4_hc_down_act(
    device const float *raw  [[buffer(0)]],
    device const float *dlow [[buffer(1)]],
    device const float *dinj [[buffer(2)]],
    device float       *draw [[buffer(3)]],
    constant uint      *p    [[buffer(30)]],
    uint idx                 [[thread_position_in_grid]]) {
  uint T = p[0], lr = p[1], rows = p[2], hc = p[3];
  if (idx >= T * rows) return;
  uint t = idx / rows;
  uint r = idx % rows;
  float inv_hc = 1.0f / float(hc);
  float sc = raw[idx] * inv_hc;
  if (r < lr) {
    draw[idx] = dlow[ulong(t) * ulong(lr) + r] * tq_dsilu(sc) * inv_hc;
  } else {
    float s = tq_sig(sc);
    draw[idx] = dinj[ulong(t) * ulong(hc) + (r - lr)] * (2.0f * s * (1.0f - s)) * inv_hc;
  }
}

// hc_up_mix forward & backward:
//   up_raw, normed: [T, hc, D], mixed: [T, D]
//   p = [T, D, hc]
kernel void fwd_q4_hc_up_mix(
    device const float *up_raw [[buffer(0)]],
    device const float *normed [[buffer(1)]],
    device float       *mixed  [[buffer(2)]],
    constant uint      *p      [[buffer(30)]],
    uint idx                   [[thread_position_in_grid]]) {
  uint T = p[0], D = p[1], hc = p[2];
  if (idx >= T * D) return;
  uint t = idx / D;
  uint d = idx % D;
  ulong base = ulong(t) * ulong(hc * D);
  float acc = 0.0f;
  for (uint c = 0u; c < hc; c++) {
    ulong off = base + ulong(c) * ulong(D) + d;
    acc += tq_sig(up_raw[off]) * normed[off];
  }
  mixed[idx] = acc / float(hc);
}

kernel void bwd_q4_hc_up_mix(
    device const float *up_raw  [[buffer(0)]],
    device const float *normed  [[buffer(1)]],
    device const float *dmixed  [[buffer(2)]],
    device float       *dup_raw [[buffer(3)]],
    device float       *dnormed [[buffer(4)]],
    constant uint      *p       [[buffer(30)]],
    uint idx                    [[thread_position_in_grid]]) {
  uint T = p[0], D = p[1], hc = p[2];
  if (idx >= T * hc * D) return;
  uint t = idx / (hc * D);
  uint d = idx % D;
  float dm = dmixed[ulong(t) * ulong(D) + d] / float(hc);
  float s = tq_sig(up_raw[idx]);
  dnormed[idx] = dm * s;
  dup_raw[idx] = dm * normed[idx] * s * (1.0f - s);
}

// inject backward: H[t, c, d] += x[t, d] * inj[t, c]
//   Given dH [T, hc, D], x [T, D], inj [T, hc]:
//   dx[t, d] = sum_c dH[t, c, d] * inj[t, c]
//   dinj[t, c] = sum_d dH[t, c, d] * x[t, d]
//   p = [T, D, hc]
//   bwd_q4_inject_dx:   grid = T * D
//   bwd_q4_inject_dinj: grid = T * hc * 32, tg = 32
kernel void bwd_q4_inject_dx(
    device const float *dH  [[buffer(0)]],
    device const float *inj [[buffer(1)]],
    device float       *dx  [[buffer(2)]],
    constant uint      *p   [[buffer(30)]],
    uint idx                [[thread_position_in_grid]]) {
  uint T = p[0], D = p[1], hc = p[2];
  if (idx >= T * D) return;
  uint t = idx / D;
  uint d = idx % D;
  ulong base = ulong(t) * ulong(hc * D);
  float acc = 0.0f;
  for (uint c = 0u; c < hc; c++) {
    acc += dH[base + ulong(c) * ulong(D) + d] * inj[ulong(t) * ulong(hc) + c];
  }
  dx[idx] = acc;
}

kernel void bwd_q4_inject_dinj(
    device const float *dH   [[buffer(0)]],
    device const float *x    [[buffer(1)]],
    device float       *dinj [[buffer(2)]],
    constant uint      *p    [[buffer(30)]],
    uint gid                 [[threadgroup_position_in_grid]],
    uint lane                [[thread_index_in_simdgroup]]) {
  uint T = p[0], D = p[1], hc = p[2];
  if (gid >= T * hc) return;
  uint t = gid / hc;
  ulong hoff = ulong(gid) * ulong(D);
  ulong xoff = ulong(t) * ulong(D);
  float acc = 0.0f;
  for (uint d = lane; d < D; d += 32u) {
    acc += dH[hoff + d] * x[xoff + d];
  }
  acc = simd_sum(acc);
  if (lane == 0u) dinj[gid] = acc;
}

// ============================================================================
// 7. Qwen4 PLE Gate Backward & Sigmoid-Mul Backward (QSA gate + shared expert gate)
//    PLE gate forward:
//      g = dot(key[t, c], query[t, c]) / sqrt(D)
//      sg = sign(g) * sqrt(max(|g|, 1e-6))
//      sig = sigmoid(sg)
//      gated[t, c, d] = sig * val[t, d]
//    p = [T, D, hc]
//    Dispatch: grid = (T * hc * 32, 1, 1), tg = (32, 1, 1); dval MUST be zeroed!
// ============================================================================

kernel void fwd_q4_ple_gate(
    device const float *key   [[buffer(0)]],
    device const float *query [[buffer(1)]],
    device const float *val   [[buffer(2)]],
    device float       *gated [[buffer(3)]],
    constant uint      *p     [[buffer(30)]],
    uint gid                  [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]) {
  uint T = p[0], D = p[1], hc = p[2];
  if (gid >= T * hc) return;
  uint t = gid / hc;
  ulong row = ulong(gid) * ulong(D);
  ulong vrow = ulong(t) * ulong(D);
  float acc = 0.0f;
  for (uint d = lane; d < D; d += 32u) {
    acc += key[row + d] * query[row + d];
  }
  float g = simd_sum(acc) * rsqrt(float(D));
  float sg = (g >= 0.0f ? 1.0f : -1.0f) * sqrt(max(fabs(g), 1e-6f));
  float sig = tq_sig(sg);
  for (uint d = lane; d < D; d += 32u) {
    gated[row + d] = val[vrow + d] * sig;
  }
}

kernel void bwd_q4_ple_gate(
    device const float   *key    [[buffer(0)]],
    device const float   *query  [[buffer(1)]],
    device const float   *val    [[buffer(2)]],
    device const float   *dgated [[buffer(3)]],
    device float         *dkey   [[buffer(4)]],
    device float         *dquery [[buffer(5)]],
    device atomic<float> *dval   [[buffer(6)]],
    constant uint        *p      [[buffer(30)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]) {
  uint T = p[0], D = p[1], hc = p[2];
  if (gid >= T * hc) return;
  uint t = gid / hc;
  ulong row = ulong(gid) * ulong(D);
  ulong vrow = ulong(t) * ulong(D);
  float acc = 0.0f;
  float dsig = 0.0f;
  for (uint d = lane; d < D; d += 32u) {
    acc += key[row + d] * query[row + d];
    dsig += dgated[row + d] * val[vrow + d];
  }
  float inv_sqrt_d = rsqrt(float(D));
  float g = simd_sum(acc) * inv_sqrt_d;
  dsig = simd_sum(dsig);
  float abs_g = fabs(g);
  float root = sqrt(max(abs_g, 1e-6f));
  float sg = (g >= 0.0f ? 1.0f : -1.0f) * root;
  float sig = tq_sig(sg);
  float dsg_dg = (abs_g > 1e-6f) ? (0.5f / root) : 0.0f;
  float dg = dsig * sig * (1.0f - sig) * dsg_dg * inv_sqrt_d;
  for (uint d = lane; d < D; d += 32u) {
    dkey[row + d] = dg * query[row + d];
    dquery[row + d] = dg * key[row + d];
    atomic_fetch_add_explicit(&dval[vrow + d], dgated[row + d] * sig, memory_order_relaxed);
  }
}

// Compiler-derived sigmoid-gated multiply backward (`compiler/autodiff`, ADR 0794): y = a * sigmoid(b)
//   p = [N]
kernel void bwd_q4_sig_mul(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device const float *dy [[buffer(2)]],
    device float *da [[buffer(3)]],
    device float *db [[buffer(4)]],
    constant uint *p [[buffer(30)]],
    uint idx [[thread_position_in_grid]]) {
  uint N = p[0];
  if (idx >= N) return;
  float v_0 = a[idx];
  float v_1 = b[idx];
  float v_2 = (1.0f / (1.0f + exp(-v_1)));
  float v_3 = dy[idx];
  float v_4 = (v_3 * v_2);
  float v_5 = (v_3 * v_0);
  float v_7 = (1.0f - v_2);
  float v_8 = (v_2 * v_7);
  float v_9 = (v_5 * v_8);
  da[idx] = v_4;
  db[idx] = v_9;
}

// Top-K renormalized softmax backward for MoE router (clears dlogits [T, E] internally):
//   For selected k in 0..K-1: dlogits[t, sel_i[t,k]] = sel_w[t,k] * (dsel_w[t,k] - sum_j sel_w[t,j] * dsel_w[t,j])
//   p = [T, E, K]
//   Dispatch: grid = T * 32, tg = 32
kernel void bwd_q4_topk_softmax(
    device const uint  *sel_i   [[buffer(0)]],
    device const float *sel_w   [[buffer(1)]],
    device const float *dsel_w  [[buffer(2)]],
    device float       *dlogits [[buffer(3)]],
    constant uint      *p       [[buffer(30)]],
    uint gid                    [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]]) {
  uint T = p[0], E = p[1], K = p[2];
  if (gid >= T) return;
  ulong soff = ulong(gid) * ulong(K);
  float dot_wd = 0.0f;
  for (uint k = lane; k < K; k += 32u) {
    dot_wd += sel_w[soff + k] * dsel_w[soff + k];
  }
  dot_wd = simd_sum(dot_wd);
  ulong loff = ulong(gid) * ulong(E);
  for (uint e = lane; e < E; e += 32u) {
    dlogits[loff + e] = 0.0f;
  }
  simdgroup_barrier(mem_flags::mem_device);
  for (uint k = lane; k < K; k += 32u) {
    uint e = sel_i[soff + k];
    if (e < E) {
      dlogits[loff + e] = sel_w[soff + k] * (dsel_w[soff + k] - dot_wd);
    }
  }
}

// ============================================================================
// 8. Qwen4 Hybrid Graph Glue & Sparse MoE Forward/Backward Kernels
// ============================================================================

// Tile token embeddings [T, D] into 4-stream hyper-connection state H [T, hc, D]
// p = [T, D, hc]
kernel void fwd_q4_tile_hc(
    device const float *emb [[buffer(0)]],
    device float       *H   [[buffer(1)]],
    constant uint      *p   [[buffer(30)]],
    uint idx                [[thread_position_in_grid]]) {
  uint T = p[0], D = p[1], hc = p[2];
  if (idx >= T * hc * D) return;
  uint t = idx / (hc * D);
  uint d = idx % D;
  H[idx] = emb[ulong(t) * ulong(D) + d];
}

// Forward inject: H[t, c, d] += x[t, d] * inj[t, c]. p = [T, D, hc]
kernel void fwd_q4_inject(
    device float       *H   [[buffer(0)]],
    device const float *x   [[buffer(1)]],
    device const float *inj [[buffer(2)]],
    constant uint      *p   [[buffer(30)]],
    uint idx                [[thread_position_in_grid]]) {
  uint T = p[0], D = p[1], hc = p[2];
  if (idx >= T * hc * D) return;
  uint t = idx / (hc * D);
  uint rem = idx % (hc * D);
  uint c = rem / D;
  uint d = rem % D;
  H[idx] += x[ulong(t) * ulong(D) + d] * inj[ulong(t) * ulong(hc) + c];
}

// Fused out-of-place inject: H_out[t, c, d] = H_base[t, c, d] + x[t, d] * inj[t, c].
// Eliminates vec_zero + vec_add_inplace copies before fwd_inject. p = [T, D, hc, vec4]
kernel void fwd_q4_inject_add(
    device float       *H_out  [[buffer(0)]],
    device const float *H_base [[buffer(1)]],
    device const float *x      [[buffer(2)]],
    device const float *inj    [[buffer(3)]],
    constant uint      *p      [[buffer(30)]],
    uint idx                   [[thread_position_in_grid]]) {
  uint T = p[0], D = p[1], hc = p[2], vec4 = p[3];
  if (vec4 != 0u) {
    uint d4 = D >> 2;
    if (idx >= T * hc * d4) return;
    uint hc_d4 = hc * d4;
    uint t = idx / hc_d4;
    uint rem = idx % hc_d4;
    uint c = rem / d4;
    uint d = (rem % d4) << 2;
    ulong dst_off = ulong(t) * ulong(hc * D) + ulong(c) * ulong(D) + d;
    float sc = inj[ulong(t) * ulong(hc) + c];
    float4 xv = *(const device packed_float4 *)(x + ulong(t) * ulong(D) + d);
    float4 bv = *(const device packed_float4 *)(H_base + dst_off);
    *(device packed_float4 *)(H_out + dst_off) = packed_float4(bv + xv * sc);
    return;
  }
  if (idx >= T * hc * D) return;
  uint t = idx / (hc * D);
  uint rem = idx % (hc * D);
  uint c = rem / D;
  uint d = rem % D;
  H_out[idx] = H_base[idx] + x[ulong(t) * ulong(D) + d] * inj[ulong(t) * ulong(hc) + c];
}

// Fused MoE+shared sum and HC inject: tot[t,d] = moe[t,d]+sh[t,d], H_out = H_base + tot * inj. p = [T, D, hc, vec4]
kernel void fwd_q4_sum_inject(
    device float       *H_out  [[buffer(0)]],
    device const float *H_base [[buffer(1)]],
    device const float *moe    [[buffer(2)]],
    device const float *sh     [[buffer(3)]],
    device float       *tot    [[buffer(4)]],
    device const float *inj    [[buffer(5)]],
    constant uint      *p      [[buffer(30)]],
    uint idx                   [[thread_position_in_grid]]) {
  uint T = p[0], D = p[1], hc = p[2], vec4 = p[3];
  if (vec4 != 0u) {
    uint d4 = D >> 2;
    if (idx >= T * hc * d4) return;
    uint hc_d4 = hc * d4;
    uint t = idx / hc_d4;
    uint rem = idx % hc_d4;
    uint c = rem / d4;
    uint d = (rem % d4) << 2;
    ulong td = ulong(t) * ulong(D) + d;
    float4 sum = float4(*(const device packed_float4 *)(moe + td)) +
                 float4(*(const device packed_float4 *)(sh + td));
    if (c == 0u) *(device packed_float4 *)(tot + td) = packed_float4(sum);
    ulong dst_off = ulong(t) * ulong(hc * D) + ulong(c) * ulong(D) + d;
    float sc = inj[ulong(t) * ulong(hc) + c];
    float4 bv = *(const device packed_float4 *)(H_base + dst_off);
    *(device packed_float4 *)(H_out + dst_off) = packed_float4(bv + sum * sc);
    return;
  }
  if (idx >= T * hc * D) return;
  uint t = idx / (hc * D);
  uint rem = idx % (hc * D);
  uint c = rem / D;
  uint d = rem % D;
  ulong td = ulong(t) * ulong(D) + d;
  float sum = moe[td] + sh[td];
  if (c == 0u) tot[td] = sum;
  H_out[idx] = H_base[idx] + sum * inj[ulong(t) * ulong(hc) + c];
}

// Fused 3-way PLE residual sum: dst[i] = h_in[i] + gated[i] + cout[i]. p = [N, vec4]
kernel void fwd_q4_ple_res_add(
    device float       *dst    [[buffer(0)]],
    device const float *h_in   [[buffer(1)]],
    device const float *gated  [[buffer(2)]],
    device const float *cout   [[buffer(3)]],
    constant uint      *p      [[buffer(30)]],
    uint idx                   [[thread_position_in_grid]]) {
  if (p[1] != 0u) {
    if (idx >= (p[0] >> 2)) return;
    uint off = idx << 2;
    float4 s = float4(*(const device packed_float4 *)(h_in + off)) +
               float4(*(const device packed_float4 *)(gated + off)) +
               float4(*(const device packed_float4 *)(cout + off));
    *(device packed_float4 *)(dst + off) = packed_float4(s);
    return;
  }
  if (idx >= p[0]) return;
  dst[idx] = h_in[idx] + gated[idx] + cout[idx];
}

// Split/merge interleaved QSA q_raw [T, Hq, 2*Hd] <-> q_pre [T, Hq, Hd] + gate [T, Hq, Hd]
// p = [T, Hq, Hd]
kernel void fwd_q4_split_qg(
    device const float *qraw  [[buffer(0)]],
    device float       *qpre  [[buffer(1)]],
    device float       *gate  [[buffer(2)]],
    constant uint      *p     [[buffer(30)]],
    uint idx                  [[thread_position_in_grid]]) {
  uint T = p[0], Hq = p[1], Hd = p[2];
  if (idx >= T * Hq * Hd) return;
  uint th = idx / Hd;
  uint d = idx % Hd;
  ulong raw_base = ulong(th) * ulong(2u * Hd);
  qpre[idx] = qraw[raw_base + d];
  gate[idx] = qraw[raw_base + Hd + d];
}

kernel void bwd_q4_split_qg(
    device const float *dqpre [[buffer(0)]],
    device const float *dgate [[buffer(1)]],
    device float       *dqraw [[buffer(2)]],
    constant uint      *p     [[buffer(30)]],
    uint idx                  [[thread_position_in_grid]]) {
  uint T = p[0], Hq = p[1], Hd = p[2];
  if (idx >= T * Hq * Hd) return;
  uint th = idx / Hd;
  uint d = idx % Hd;
  ulong raw_base = ulong(th) * ulong(2u * Hd);
  dqraw[raw_base + d] = dqpre[idx];
  dqraw[raw_base + Hd + d] = dgate[idx];
}

// Elementwise sigmoid-gated multiply forward (compiler-derived): out = a * sigmoid(b). p = [N]
// xo:shape a: [N]
// xo:shape b: [N]
// xo:shape out: [N]
kernel void fwd_q4_sig_mul(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint *p [[buffer(30)]],
    uint idx [[thread_position_in_grid]]) {
  uint N = p[0];
  if (idx >= N) return;
  float v_0 = a[idx];
  float v_1 = b[idx];
  float v_2 = (1.0f / (1.0f + exp(-v_1)));
  float v_3 = (v_0 * v_2);
  out[idx] = v_3;
}

// Slice/scatter V [T, vdim] from/to DeltaNet c [T, cdim] at offset v_off = 2*Hk*Dk
// p = [T, cdim, v_off, vdim]
kernel void fwd_q4_slice_v(
    device const float *c [[buffer(0)]],
    device float       *v [[buffer(1)]],
    constant uint      *p [[buffer(30)]],
    uint idx              [[thread_position_in_grid]]) {
  uint T = p[0], cdim = p[1], v_off = p[2], vdim = p[3];
  if (idx >= T * vdim) return;
  uint t = idx / vdim;
  uint d = idx % vdim;
  v[idx] = c[ulong(t) * ulong(cdim) + v_off + d];
}

kernel void bwd_q4_scatter_v(
    device const float *dv [[buffer(0)]],
    device float       *dc [[buffer(1)]],
    constant uint      *p  [[buffer(30)]],
    uint idx               [[thread_position_in_grid]]) {
  uint T = p[0], cdim = p[1], v_off = p[2], vdim = p[3];
  if (idx >= T * vdim) return;
  uint t = idx / vdim;
  uint d = idx % vdim;
  dc[ulong(t) * ulong(cdim) + v_off + d] = dv[idx];
}

// Scalar shared-expert sigmoid gate forward & backward:
//   out[t, d] = sh_down[t, d] * sigmoid(sg1[t])
//   p = [T, D]
kernel void fwd_q4_sh_gate(
    device const float *sh_down [[buffer(0)]],
    device const float *sg1     [[buffer(1)]],
    device float       *out     [[buffer(2)]],
    constant uint      *p       [[buffer(30)]],
    uint idx                    [[thread_position_in_grid]]) {
  uint T = p[0], D = p[1];
  if (idx >= T * D) return;
  uint t = idx / D;
  out[idx] = sh_down[idx] * tq_sig(sg1[t]);
}

// Dispatch: grid = T * 32, tg = 32
kernel void bwd_q4_sh_gate(
    device const float *sh_down  [[buffer(0)]],
    device const float *sg1      [[buffer(1)]],
    device const float *dout     [[buffer(2)]],
    device float       *dsh_down [[buffer(3)]],
    device float       *dsg1     [[buffer(4)]],
    constant uint      *p        [[buffer(30)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]) {
  uint T = p[0], D = p[1];
  if (gid >= T) return;
  float s = tq_sig(sg1[gid]);
  ulong row = ulong(gid) * ulong(D);
  float acc = 0.0f;
  for (uint d = lane; d < D; d += 32u) {
    float dov = dout[row + d];
    dsh_down[row + d] = dov * s;
    acc += dov * sh_down[row + d];
  }
  acc = simd_sum(acc);
  if (lane == 0u) dsg1[gid] = acc * s * (1.0f - s);
}

// Top-K renormalized softmax forward for MoE router:
//   logits [T, E] -> sel_i [T, K], sel_w [T, K]
//   p = [T, E, K]; Dispatch: grid = T * 32, tg = 32 (works for any E, K <= 16)
kernel void fwd_q4_topk_softmax(
    device const float *logits [[buffer(0)]],
    device uint        *sel_i  [[buffer(1)]],
    device float       *sel_w  [[buffer(2)]],
    constant uint      *p      [[buffer(30)]],
    uint gid                   [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]) {
  uint T = p[0], E = p[1], K = p[2];
  if (gid >= T) return;
  const device float *sc = logits + ulong(gid) * ulong(E);
  device uint *oi = sel_i + ulong(gid) * ulong(K);
  device float *ow = sel_w + ulong(gid) * ulong(K);

  uint picked_i[16];
  float picked_v[16];
  for (uint k = 0u; k < K; k++) {
    float best_v = -INFINITY;
    uint best_e = 0u;
    for (uint e = lane; e < E; e += 32u) {
      bool used = false;
      for (uint j = 0u; j < k; j++) {
        if (picked_i[j] == e) used = true;
      }
      if (!used) {
        float v = sc[e];
        if (v > best_v) { best_v = v; best_e = e; }
      }
    }
    float gmax = simd_max(best_v);
    uint cand = (best_v == gmax) ? best_e : 0xFFFFFFFFu;
    uint win_e = simd_min(cand);
    picked_i[k] = win_e;
    picked_v[k] = gmax;
  }
  if (lane == 0u) {
    float mx = picked_v[0];
    float sum_e = 0.0f;
    for (uint k = 0u; k < K; k++) {
      picked_v[k] = exp(picked_v[k] - mx);
      sum_e += picked_v[k];
    }
    for (uint k = 0u; k < K; k++) {
      oi[k] = picked_i[k];
      ow[k] = picked_v[k] / sum_e;
    }
  }
}

// Sparse MoE Top-K expert forward & backward (F32 version for tests, Q4/Q5 version for real Qwen4-35B!)
// F32 forward: x [T, H], eg [E, I, H], eu [E, I, H], ed [E, H, I], sel_i [T, K], sel_w [T, K]
//   -> g_out [T, K, I], u_out [T, K, I], m_out [T, K, I], part [T, K, H], moe_out [T, H]
// p = [T, H, I, K]
kernel void fwd_q4_moe_gu_f32(
    device const float *x     [[buffer(0)]],
    device const float *eg    [[buffer(1)]],
    device const float *eu    [[buffer(2)]],
    device const uint  *sel_i [[buffer(3)]],
    device float       *g_out [[buffer(4)]],
    device float       *u_out [[buffer(5)]],
    device float       *m_out [[buffer(6)]],
    constant uint      *p     [[buffer(30)]],
    uint idx                  [[thread_position_in_grid]]) {
  uint T = p[0], H = p[1], I = p[2], K = p[3];
  if (idx >= T * K * I) return;
  uint tk = idx / I;
  uint i = idx % I;
  uint t = tk / K;
  uint e = sel_i[tk];
  ulong xoff = ulong(t) * ulong(H);
  ulong woff = (ulong(e) * ulong(I) + ulong(i)) * ulong(H);
  float ag = 0.0f, au = 0.0f;
  for (uint h = 0u; h < H; h++) {
    float xv = x[xoff + h];
    ag += xv * eg[woff + h];
    au += xv * eu[woff + h];
  }
  g_out[idx] = ag;
  u_out[idx] = au;
  m_out[idx] = tq_silu(ag) * au;
}

kernel void fwd_q4_moe_down_f32(
    device const float *m_in  [[buffer(0)]],
    device const float *ed    [[buffer(1)]],
    device const uint  *sel_i [[buffer(2)]],
    device float       *part  [[buffer(3)]],
    constant uint      *p     [[buffer(30)]],
    uint idx                  [[thread_position_in_grid]]) {
  uint T = p[0], H = p[1], I = p[2], K = p[3];
  if (idx >= T * K * H) return;
  uint tk = idx / H;
  uint h = idx % H;
  uint e = sel_i[tk];
  ulong moff = ulong(tk) * ulong(I);
  ulong woff = (ulong(e) * ulong(H) + ulong(h)) * ulong(I);
  float acc = 0.0f;
  for (uint i = 0u; i < I; i++) {
    acc += m_in[moff + i] * ed[woff + i];
  }
  part[idx] = acc;
}

// Weighted reduce: moe_out[t, h] = sum_k sel_w[t, k] * part[t, k, h]. p = [T, H, K]
kernel void fwd_q4_moe_reduce(
    device const float *part    [[buffer(0)]],
    device const float *sel_w   [[buffer(1)]],
    device float       *moe_out [[buffer(2)]],
    constant uint      *p       [[buffer(30)]],
    uint idx                    [[thread_position_in_grid]]) {
  uint T = p[0], H = p[1], K = p[2];
  if (idx >= T * H) return;
  uint t = idx / H;
  uint h = idx % H;
  float acc = 0.0f;
  for (uint k = 0u; k < K; k++) {
    uint tk = t * K + k;
    acc += sel_w[tk] * part[ulong(tk) * ulong(H) + h];
  }
  moe_out[idx] = acc;
}

// MoE reduce backward: dsel_w[t, k] = dot(dmoe[t], part[t, k]). Grid = T * K * 32, tg = 32. p = [T, H, K]
kernel void bwd_q4_moe_dselw(
    device const float *part   [[buffer(0)]],
    device const float *dmoe   [[buffer(1)]],
    device float       *dsel_w [[buffer(2)]],
    constant uint      *p      [[buffer(30)]],
    uint gid                   [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]) {
  uint T = p[0], H = p[1], K = p[2];
  if (gid >= T * K) return;
  uint t = gid / K;
  ulong poff = ulong(gid) * ulong(H);
  ulong doff = ulong(t) * ulong(H);
  float acc = 0.0f;
  for (uint h = lane; h < H; h += 32u) {
    acc += part[poff + h] * dmoe[doff + h];
  }
  acc = simd_sum(acc);
  if (lane == 0u) dsel_w[gid] = acc;
}

// F32 MoE expert backward: (dmoe, sel_i, sel_w, g_in, u_in, eg, eu, ed) -> dm, dg, du, dx_moe (accumulated!)
// Step 1: dm[tk, i] = sel_w[tk] * sum_h dmoe[t, h] * ed[e, h, i] -> dg[tk, i], du[tk, i]
// p = [T, H, I, K]
kernel void bwd_q4_moe_down_f32(
    device const float *dmoe  [[buffer(0)]],
    device const float *ed    [[buffer(1)]],
    device const uint  *sel_i [[buffer(2)]],
    device const float *sel_w [[buffer(3)]],
    device const float *g_in  [[buffer(4)]],
    device const float *u_in  [[buffer(5)]],
    device float       *dg    [[buffer(6)]],
    device float       *du    [[buffer(7)]],
    constant uint      *p     [[buffer(30)]],
    uint idx                  [[thread_position_in_grid]]) {
  uint T = p[0], H = p[1], I = p[2], K = p[3];
  if (idx >= T * K * I) return;
  uint tk = idx / I;
  uint i = idx % I;
  uint t = tk / K;
  uint e = sel_i[tk];
  float sw = sel_w[tk];
  ulong doff = ulong(t) * ulong(H);
  ulong ebase = ulong(e) * ulong(H) * ulong(I);
  float dm = 0.0f;
  for (uint h = 0u; h < H; h++) {
    dm += dmoe[doff + h] * ed[ebase + ulong(h) * ulong(I) + i];
  }
  dm *= sw;
  float gv = g_in[idx];
  float uv = u_in[idx];
  dg[idx] = dm * uv * tq_dsilu(gv);
  du[idx] = dm * tq_silu(gv);
}

// Step 2: dx[t, h] += sum_{k, i} (dg[tk, i] * eg[e, i, h] + du[tk, i] * eu[e, i, h])
// p = [T, H, I, K]
kernel void bwd_q4_moe_gu_f32(
    device const float *dg    [[buffer(0)]],
    device const float *du    [[buffer(1)]],
    device const float *eg    [[buffer(2)]],
    device const float *eu    [[buffer(3)]],
    device const uint  *sel_i [[buffer(4)]],
    device float       *dx    [[buffer(5)]],
    constant uint      *p     [[buffer(30)]],
    uint idx                  [[thread_position_in_grid]]) {
  uint T = p[0], H = p[1], I = p[2], K = p[3];
  if (idx >= T * H) return;
  uint t = idx / H;
  uint h = idx % H;
  float acc = 0.0f;
  for (uint k = 0u; k < K; k++) {
    uint tk = t * K + k;
    uint e = sel_i[tk];
    ulong dgoff = ulong(tk) * ulong(I);
    ulong ebase = ulong(e) * ulong(I) * ulong(H);
    for (uint i = 0u; i < I; i++) {
      ulong woff = ebase + ulong(i) * ulong(H) + h;
      acc += dg[dgoff + i] * eg[woff] + du[dgoff + i] * eu[woff];
    }
  }
  dx[idx] += acc;
}

// Group T*K MoE routing slots by expert e in 0..E-1 (1 TG of 256 threads).
// Produces x_off[E], x_cnt[E], x_slot[T*K] (sorted tk indices).
// Dispatch: gx = 256, gy = 1, gw = 256. p = [E, total_slots(=T*K)]
kernel void q4_moe_group(
    device const uint *sel_i  [[buffer(0)]],
    device uint       *x_off  [[buffer(1)]],
    device uint       *x_cnt  [[buffer(2)]],
    device uint       *x_slot [[buffer(3)]],
    constant uint     *p      [[buffer(30)]],
    uint lid                  [[thread_index_in_threadgroup]]) {
  uint E = p[0], total = p[1];
  threadgroup atomic_uint counts[256];
  threadgroup uint offs[256];
  if (lid < 256u) atomic_store_explicit(&counts[lid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint tk = lid; tk < total; tk += 256u) {
    uint e = sel_i[tk];
    if (e < E) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lid == 0u) {
    uint acc = 0u;
    for (uint e = 0u; e < E; e++) {
      uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
      offs[e] = acc;
      x_off[e] = acc;
      x_cnt[e] = c;
      acc += c;
      atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint tk = lid; tk < total; tk += 256u) {
    uint e = sel_i[tk];
    if (e < E) {
      uint pos = offs[e] + atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
      x_slot[pos] = tk;
    }
  }
}

// Expert-Grouped Apple M5 NAX `matmul2d(32, 64, 32)` Exact FP32-staged Q4 Gate+Up+SwiGLU Forward.
// 12 KB shared union -> 2x occupancy + exact FP32 parity with Q4.step()/step_many() (eliminates
// FP16/BF16 MoE truncation drift that caused Top-8 expert flips in deep GRPO forward passes!),
// using coalesced packed_uint2 loads, k0-hoisted scales, and register-cached g_reg.
// Dispatch: gx = ((I + 63) / 64) * 128, gy = E, gw = 128. p = [T, H, I, K]
kernel void fwd_q4_moe_gu_q4(
    device const float  *x      [[buffer(0)]],
    device const uint   *eg_w   [[buffer(1)]],
    device const ushort *eg_s   [[buffer(2)]],
    device const ushort *eg_b   [[buffer(3)]],
    device const uint   *eu_w   [[buffer(4)]],
    device const ushort *eu_s   [[buffer(5)]],
    device const ushort *eu_b   [[buffer(6)]],
    device const uint   *x_off  [[buffer(7)]],
    device const uint   *x_cnt  [[buffer(8)]],
    device const uint   *x_slot [[buffer(9)]],
    device float        *g_out  [[buffer(10)]],
    device float        *u_out  [[buffer(11)]],
    device float        *m_out  [[buffer(12)]],
    constant uint       *p      [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  uint H = p[1], I = p[2], K = p[3];
  uint e = tg.y;
  uint cnt = x_cnt[e];
  if (cnt == 0u) return;
  uint base_slot = x_off[e];
  uint n0 = tg.x * 64u;
  if (n0 >= I) return;
  uint words_per_row = H >> 3;
  uint groups_per_row = H >> 6;

  uint b_row = lid >> 1;
  uint half_k = lid & 1u;
  uint b_i = n0 + b_row;
  bool valid_b = b_i < I;
  ulong b_row_id = valid_b ? (ulong(e) * ulong(I) + ulong(b_i)) : 0ul;
  ulong b_wrow = b_row_id * ulong(words_per_row);
  ulong b_grow = b_row_id * ulong(groups_per_row);

  threadgroup uint tks[32];
  threadgroup uint ts[32];
  threadgroup union {
    struct { float a[32 * 32]; float b[64 * 32]; } ab;
    float c[32 * 64];
  } smem;

  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> A(smem.ab.a, dextents<int32_t, 2>(32, 32));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> B(smem.ab.b, dextents<int32_t, 2>(32, 64));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Ct(smem.c, dextents<int32_t, 2>(64, 32));
  constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  for (uint m0 = 0u; m0 < cnt; m0 += 32u) {
    uint mlen = min(32u, cnt - m0);
    if (lid < mlen) {
      uint tk = x_slot[base_slot + m0 + lid];
      tks[lid] = tk;
      ts[lid] = tk / K;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ct_g = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A)>, metal::remove_addrspace_t<decltype(B)>, float>();
    auto ct_u = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A)>, metal::remove_addrspace_t<decltype(B)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_g.get_capacity(); ++i) {
      if (ct_g.is_valid_element(i)) { ct_g[i] = 0.0f; ct_u[i] = 0.0f; }
    }

    for (uint k0 = 0u; k0 < H; k0 += 64u) {
      float scg = 0.0f, big = 0.0f, scu = 0.0f, biu = 0.0f;
      if (valid_b) {
        ulong goff = b_grow + (k0 >> 6);
        scg = tq_bf(eg_s[goff]); big = tq_bf(eg_b[goff]);
        scu = tq_bf(eu_s[goff]); biu = tq_bf(eu_b[goff]);
      }
      for (uint kk = 0u; kk < 64u && (k0 + kk) < H; kk += 32u) {
        uint kb = k0 + kk;
        for (uint el = lid; el < 256u; el += 128u) {
          uint r = el >> 3, c4 = (el & 7u) << 2;
          threadgroup packed_float4 *da = (threadgroup packed_float4 *)(smem.ab.a + r * 32u + c4);
          if (r < mlen && kb + c4 < H) {
            *da = *(const device packed_float4 *)(x + ulong(ts[r]) * ulong(H) + (kb + c4));
          } else {
            *da = packed_float4(float4(0.0f));
          }
        }
        threadgroup packed_float4 *dst = (threadgroup packed_float4 *)(smem.ab.b + b_row * 32u + half_k * 16u);
        tq_load_moe_q4_b32(eg_w, b_wrow, kb, H, half_k, valid_b, scg, big, dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(A, B, ct_g);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tq_load_moe_q4_b32(eu_w, b_wrow, kb, H, half_k, valid_b, scu, biu, dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(A, B, ct_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    float g_reg[16];
    ct_g.store(Ct);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint el = lid, k = 0u; el < 2048u; el += 128u, k++) {
      uint r = el >> 6, c = el & 63u;
      float gv = smem.c[el];
      g_reg[k] = gv;
      if (r < mlen && n0 + c < I) g_out[ulong(tks[r]) * ulong(I) + (n0 + c)] = gv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ct_u.store(Ct);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint el = lid, k = 0u; el < 2048u; el += 128u, k++) {
      uint r = el >> 6, c = el & 63u;
      if (r < mlen && n0 + c < I) {
        ulong out_idx = ulong(tks[r]) * ulong(I) + (n0 + c);
        float uv = smem.c[el];
        u_out[out_idx] = uv;
        m_out[out_idx] = tq_silu(g_reg[k]) * uv;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Opt-in FP16-staged stacked [G_32 ; U_32] (64x64x64, FP32 accum) Q4 Gate+Up+SwiGLU
// for SFT ONLY (--fast-sft 1): computes BOTH Gate (rows 0..31) and Up (rows 32..63) in ONE
// matmul2d op with 2 barriers per K64 block, zero g_out global readback, and 2x grid concurrency.
// Dispatch: gx = ((I + 31) / 32) * 128, gy = E, gw = 128. p = [T, H, I, K]
static inline void tq_load_moe_q4_b64_h(
    const device uint *w, ulong wrow, uint kb, uint H, uint half_k,
    bool valid_b, float sc, float bi, threadgroup packed_half4 *dst) {
  uint kc = kb + half_k * 32u;
  if (valid_b && kc + 31u < H) {
    uint4 v = *(const device uint4 *)(w + wrow + (kc >> 3));
    dst[0] = packed_half4(half4(tq_nib4(v.x) * sc + bi));
    dst[1] = packed_half4(half4(tq_nib4(v.x >> 16) * sc + bi));
    dst[2] = packed_half4(half4(tq_nib4(v.y) * sc + bi));
    dst[3] = packed_half4(half4(tq_nib4(v.y >> 16) * sc + bi));
    dst[4] = packed_half4(half4(tq_nib4(v.z) * sc + bi));
    dst[5] = packed_half4(half4(tq_nib4(v.z >> 16) * sc + bi));
    dst[6] = packed_half4(half4(tq_nib4(v.w) * sc + bi));
    dst[7] = packed_half4(half4(tq_nib4(v.w >> 16) * sc + bi));
    return;
  }
  for (uint j = 0u; j < 4u; j++) {
    uint kd = kc + j * 8u;
    if (valid_b && kd < H) {
      uint p = w[wrow + (kd >> 3)];
      dst[j * 2u]      = packed_half4(half4(tq_nib4(p) * sc + bi));
      dst[j * 2u + 1u] = packed_half4(half4(tq_nib4(p >> 16) * sc + bi));
    } else {
      dst[j * 2u]      = packed_half4(half4(0.0h));
      dst[j * 2u + 1u] = packed_half4(half4(0.0h));
    }
  }
}

template <uint BM>
struct TqMoeHalfSmem {
  uint tks[BM];
  uint ts[BM];
  union {
    struct { half a[BM * 64]; half b[64 * 64]; } ab;
    float c[BM * 64];
  } u;
};

template <uint BM>
struct TqMoeBwdDnSmem {
  uint tks[BM];
  uint ts[BM];
  float sws[BM];
  union {
    struct { bfloat a[BM * 64]; bfloat b[64 * 64]; } ab;
    float c[BM * 64];
  } u;
};

template <uint BM>
struct TqMoeBwdGuSmem {
  uint tks[BM];
  uint ts[BM];
  union {
    struct { bfloat a[BM * 64]; bfloat b[64 * 64]; } ab;
    float c[BM * 64];
  } u;
};

template <uint BM, bool RP>
static inline void fwd_q4_moe_gu_q4_f16_core(
    device const float  *x,
    device const uint   *eg_w,
    device const ushort *eg_s,
    device const ushort *eg_b,
    device const uint   *eu_w,
    device const ushort *eu_s,
    device const ushort *eu_b,
    device const uint   *x_off,
    device const uint   *x_cnt,
    device const uint   *x_slot,
    device float        *g_out,
    device float        *u_out,
    device float        *m_out,
    threadgroup TqMoeHalfSmem<BM> *shm,
    uint H, uint I, uint K,
    uint2 tg, uint lid) {
  uint e = tg.y;
  uint cnt = x_cnt[e];
  if (cnt == 0u) return;
  uint base_slot = x_off[e];
  uint n0 = tg.x * 32u;
  if (n0 >= I) return;
  uint words_per_row = H >> 3;
  uint groups_per_row = H >> 6;

  uint b_row = lid >> 1;
  uint half_k = lid & 1u;
  bool is_u = (b_row >= 32u);
  uint b_i = n0 + (b_row & 31u);
  bool valid_b = b_i < I;
  ulong b_row_id = valid_b ? (ulong(e) * ulong(I) + ulong(b_i)) : 0ul;
  ulong b_wrow = b_row_id * ulong(words_per_row);
  ulong b_grow = b_row_id * ulong(groups_per_row);
  const device uint   *w_ptr = is_u ? eu_w : eg_w;
  const device ushort *s_ptr = is_u ? eu_s : eg_s;
  const device ushort *b_ptr = is_u ? eu_b : eg_b;

  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> A(shm->u.ab.a, dextents<int32_t, 2>(64, BM));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> B(shm->u.ab.b, dextents<int32_t, 2>(64, 64));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Ct(shm->u.c, dextents<int32_t, 2>(64, BM));
  constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, RP, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  uint n_a4 = BM * 16u;
  uint n_out = BM * 32u;
  for (uint m0 = 0u; m0 < cnt; m0 += BM) {
    uint mlen = min(BM, cnt - m0);
    if (lid < mlen) {
      uint tk = x_slot[base_slot + m0 + lid];
      shm->tks[lid] = tk;
      shm->ts[lid] = tk / K;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A)>, metal::remove_addrspace_t<decltype(B)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
      if (ct.is_valid_element(i)) ct[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < H; k0 += 64u) {
      float sc = 0.0f, bi = 0.0f;
      if (valid_b) {
        ulong goff = b_grow + (k0 >> 6);
        sc = tq_bf(s_ptr[goff]);
        bi = tq_bf(b_ptr[goff]);
      }
      for (uint el = lid; el < n_a4; el += 128u) {
        uint r = el >> 4, c4 = (el & 15u) << 2;
        threadgroup packed_half4 *da = (threadgroup packed_half4 *)(shm->u.ab.a + r * 64u + c4);
        if (r < mlen && k0 + c4 < H) {
          *da = packed_half4(half4(*(const device packed_float4 *)(x + ulong(shm->ts[r]) * ulong(H) + (k0 + c4))));
        } else {
          *da = packed_half4(half4(0.0h));
        }
      }
      threadgroup packed_half4 *dst = (threadgroup packed_half4 *)(shm->u.ab.b + b_row * 64u + half_k * 32u);
      tq_load_moe_q4_b64_h(w_ptr, b_wrow, k0, H, half_k, valid_b, sc, bi, dst);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(A, B, ct);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ct.store(Ct);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint el = lid; el < n_out; el += 128u) {
      uint r = el >> 5, c = el & 31u;
      if (r < mlen && n0 + c < I) {
        ulong out_idx = ulong(shm->tks[r]) * ulong(I) + (n0 + c);
        float gv = shm->u.c[r * 64u + c];
        float uv = shm->u.c[r * 64u + 32u + c];
        g_out[out_idx] = gv;
        u_out[out_idx] = uv;
        m_out[out_idx] = tq_silu(gv) * uv;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void fwd_q4_moe_gu_q4_f16(
    device const float  *x      [[buffer(0)]],
    device const uint   *eg_w   [[buffer(1)]],
    device const ushort *eg_s   [[buffer(2)]],
    device const ushort *eg_b   [[buffer(3)]],
    device const uint   *eu_w   [[buffer(4)]],
    device const ushort *eu_s   [[buffer(5)]],
    device const ushort *eu_b   [[buffer(6)]],
    device const uint   *x_off  [[buffer(7)]],
    device const uint   *x_cnt  [[buffer(8)]],
    device const uint   *x_slot [[buffer(9)]],
    device float        *g_out  [[buffer(10)]],
    device float        *u_out  [[buffer(11)]],
    device float        *m_out  [[buffer(12)]],
    constant uint       *p      [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  threadgroup TqMoeHalfSmem<64u> shm;
  fwd_q4_moe_gu_q4_f16_core<64u, true>(x, eg_w, eg_s, eg_b, eu_w, eu_s, eu_b, x_off, x_cnt, x_slot, g_out, u_out, m_out, &shm, p[1], p[2], p[3], tg, lid);
}

kernel void fwd_q4_moe_gu_q4_f16_m32(
    device const float  *x      [[buffer(0)]],
    device const uint   *eg_w   [[buffer(1)]],
    device const ushort *eg_s   [[buffer(2)]],
    device const ushort *eg_b   [[buffer(3)]],
    device const uint   *eu_w   [[buffer(4)]],
    device const ushort *eu_s   [[buffer(5)]],
    device const ushort *eu_b   [[buffer(6)]],
    device const uint   *x_off  [[buffer(7)]],
    device const uint   *x_cnt  [[buffer(8)]],
    device const uint   *x_slot [[buffer(9)]],
    device float        *g_out  [[buffer(10)]],
    device float        *u_out  [[buffer(11)]],
    device float        *m_out  [[buffer(12)]],
    constant uint       *p      [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  threadgroup TqMoeHalfSmem<32u> shm;
  fwd_q4_moe_gu_q4_f16_core<32u, true>(x, eg_w, eg_s, eg_b, eu_w, eu_s, eu_b, x_off, x_cnt, x_slot, g_out, u_out, m_out, &shm, p[1], p[2], p[3], tg, lid);
}

// Expert-Grouped Apple M5 NAX `matmul2d(BM, 64, 64)` FP16-staged (FP32 accum) Q5 Down Forward (coalesced loads).
// Dispatch: gx = ((H + 63) / 64) * 128, gy = E, gw = 128. p = [T, H, I, K]
template <uint BM, bool RP>
static inline void fwd_q4_moe_down_q5_core(
    device const float  *m_in,
    device const uchar  *ed_w,
    device const ushort *ed_s,
    device const ushort *ed_b,
    device const uint   *x_off,
    device const uint   *x_cnt,
    device const uint   *x_slot,
    device float        *part,
    threadgroup TqMoeHalfSmem<BM> *shm,
    uint H, uint I,
    uint2 tg, uint lid) {
  uint e = tg.y;
  uint cnt = x_cnt[e];
  if (cnt == 0u) return;
  uint base_slot = x_off[e];
  uint n0 = tg.x * 64u;
  if (n0 >= H) return;
  uint row_bytes = (I >> 3) * 5u;
  uint groups_per_row = I >> 6;

  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> A(shm->u.ab.a, dextents<int32_t, 2>(64, BM));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> B(shm->u.ab.b, dextents<int32_t, 2>(64, 64));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Ct(shm->u.c, dextents<int32_t, 2>(64, BM));
  constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, RP, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  uint n_a4 = BM * 16u;
  uint n_out = BM * 64u;
  for (uint m0 = 0u; m0 < cnt; m0 += BM) {
    uint mlen = min(BM, cnt - m0);
    if (lid < mlen) shm->tks[lid] = x_slot[base_slot + m0 + lid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A)>, metal::remove_addrspace_t<decltype(B)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }

    for (uint k0 = 0u; k0 < I; k0 += 64u) {
      for (uint el = lid; el < n_a4; el += 128u) {
        uint r = el >> 4, c4 = (el & 15u) << 2;
        threadgroup packed_half4 *da = (threadgroup packed_half4 *)(shm->u.ab.a + r * 64u + c4);
        if (r < mlen && k0 + c4 < I) {
          *da = packed_half4(half4(*(const device packed_float4 *)(m_in + ulong(shm->tks[r]) * ulong(I) + (k0 + c4))));
        } else {
          *da = packed_half4(half4(0.0h));
        }
      }
      for (uint q = 0u; q < 4u; q++) {
        uint wi = lid + q * 128u;
        uint r = wi >> 3, ch = wi & 7u;
        uint h = n0 + r;
        threadgroup packed_half4 *dst = (threadgroup packed_half4 *)(shm->u.ab.b + r * 64u + ch * 8u);
        if (h < H && k0 + ch * 8u < I) {
          ulong row_id = ulong(e) * ulong(H) + ulong(h);
          ulong goff = row_id * ulong(groups_per_row) + (k0 >> 6);
          float sc = tq_bf(ed_s[goff]), bi = tq_bf(ed_b[goff]);
          const device uchar *bp = ed_w + row_id * ulong(row_bytes) + ulong((k0 >> 3) + ch) * 5ul;
          tq_unpack5_8_h(bp, sc, bi, dst);
        } else {
          dst[0] = packed_half4(half4(0.0h)); dst[1] = packed_half4(half4(0.0h));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(A, B, ct);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ct.store(Ct);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint el = lid; el < n_out; el += 128u) {
      uint r = el >> 6, c = el & 63u;
      if (r < mlen && n0 + c < H) part[ulong(shm->tks[r]) * ulong(H) + (n0 + c)] = shm->u.c[el];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void fwd_q4_moe_down_q5(
    device const float  *m_in   [[buffer(0)]],
    device const uchar  *ed_w   [[buffer(1)]],
    device const ushort *ed_s   [[buffer(2)]],
    device const ushort *ed_b   [[buffer(3)]],
    device const uint   *x_off  [[buffer(4)]],
    device const uint   *x_cnt  [[buffer(5)]],
    device const uint   *x_slot [[buffer(6)]],
    device float        *part   [[buffer(7)]],
    constant uint       *p      [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  threadgroup TqMoeHalfSmem<64u> shm;
  fwd_q4_moe_down_q5_core<64u, false>(m_in, ed_w, ed_s, ed_b, x_off, x_cnt, x_slot, part, &shm, p[1], p[2], tg, lid);
}

kernel void fwd_q4_moe_down_q5_f16(
    device const float  *m_in   [[buffer(0)]],
    device const uchar  *ed_w   [[buffer(1)]],
    device const ushort *ed_s   [[buffer(2)]],
    device const ushort *ed_b   [[buffer(3)]],
    device const uint   *x_off  [[buffer(4)]],
    device const uint   *x_cnt  [[buffer(5)]],
    device const uint   *x_slot [[buffer(6)]],
    device float        *part   [[buffer(7)]],
    constant uint       *p      [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  threadgroup TqMoeHalfSmem<64u> shm;
  fwd_q4_moe_down_q5_core<64u, true>(m_in, ed_w, ed_s, ed_b, x_off, x_cnt, x_slot, part, &shm, p[1], p[2], tg, lid);
}

kernel void fwd_q4_moe_down_q5_f16_m32(
    device const float  *m_in   [[buffer(0)]],
    device const uchar  *ed_w   [[buffer(1)]],
    device const ushort *ed_s   [[buffer(2)]],
    device const ushort *ed_b   [[buffer(3)]],
    device const uint   *x_off  [[buffer(4)]],
    device const uint   *x_cnt  [[buffer(5)]],
    device const uint   *x_slot [[buffer(6)]],
    device float        *part   [[buffer(7)]],
    constant uint       *p      [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  threadgroup TqMoeHalfSmem<32u> shm;
  fwd_q4_moe_down_q5_core<32u, true>(m_in, ed_w, ed_s, ed_b, x_off, x_cnt, x_slot, part, &shm, p[1], p[2], tg, lid);
}

// Expert-Grouped Apple M5 NAX `matmul2d(BM, 64, 64)` BF16-staged Q5 Down Backward + SwiGLU.
// Dispatch: gx = ((I + 63) / 64) * 128, gy = E, gw = 128. p = [T, H, I, K]
template <uint BM>
static inline void bwd_q4_moe_down_q5_core(
    device const float  *dmoe,
    device const uchar  *ed_w,
    device const ushort *ed_s,
    device const ushort *ed_b,
    device const uint   *x_off,
    device const uint   *x_cnt,
    device const uint   *x_slot,
    device const float  *sel_w,
    device const float  *g_in,
    device const float  *u_in,
    device float        *dg,
    device float        *du,
    threadgroup TqMoeBwdDnSmem<BM> *shm,
    uint H, uint I, uint K,
    uint2 tg, uint lid) {
  uint e = tg.y;
  uint cnt = x_cnt[e];
  if (cnt == 0u) return;
  uint base_slot = x_off[e];
  uint n0 = tg.x * 64u;
  if (n0 >= I) return;
  uint row_bytes = (I >> 3) * 5u;
  uint groups_per_row = I >> 6;
  uint gidx = n0 >> 6;

  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> A(shm->u.ab.a, dextents<int32_t, 2>(64, BM));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> B(shm->u.ab.b, dextents<int32_t, 2>(64, 64));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Ct(shm->u.c, dextents<int32_t, 2>(64, BM));
  constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  uint n_a4 = BM * 16u;
  uint n_out = BM * 64u;
  for (uint m0 = 0u; m0 < cnt; m0 += BM) {
    uint mlen = min(BM, cnt - m0);
    if (lid < mlen) {
      uint tk = x_slot[base_slot + m0 + lid];
      shm->tks[lid] = tk;
      shm->ts[lid] = tk / K;
      shm->sws[lid] = sel_w[tk];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A)>, metal::remove_addrspace_t<decltype(B)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }

    for (uint k0 = 0u; k0 < H; k0 += 64u) {
      for (uint el = lid; el < n_a4; el += 128u) {
        uint r = el >> 4, c4 = (el & 15u) << 2;
        threadgroup bfloat4 *da = (threadgroup bfloat4 *)(shm->u.ab.a + r * 64u + c4);
        if (r < mlen && k0 + c4 < H) {
          *da = bfloat4(*(const device packed_float4 *)(dmoe + ulong(shm->ts[r]) * ulong(H) + (k0 + c4)));
        } else {
          *da = bfloat4(bfloat(0.0f));
        }
      }
      for (uint q = 0u; q < 4u; q++) {
        uint wi = lid * 4u + q;
        uint r = wi >> 3, ch = wi & 7u;
        uint h = k0 + r;
        threadgroup bfloat4 *dst = (threadgroup bfloat4 *)(shm->u.ab.b + r * 64u + ch * 8u);
        if (h < H && n0 + ch * 8u < I) {
          ulong row_id = ulong(e) * ulong(H) + ulong(h);
          ulong goff = row_id * ulong(groups_per_row) + gidx;
          float sc = tq_bf(ed_s[goff]), bi = tq_bf(ed_b[goff]);
          const device uchar *bp = ed_w + row_id * ulong(row_bytes) + ulong((n0 >> 3) + ch) * 5ul;
          tq_unpack5_8_bf(bp, sc, bi, dst);
        } else {
          dst[0] = bfloat4(bfloat(0.0f)); dst[1] = bfloat4(bfloat(0.0f));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(A, B, ct);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ct.store(Ct);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint el = lid; el < n_out; el += 128u) {
      uint r = el >> 6, c = el & 63u;
      if (r < mlen && n0 + c < I) {
        ulong out_idx = ulong(shm->tks[r]) * ulong(I) + (n0 + c);
        float dm = shm->u.c[el] * shm->sws[r];
        float gv = g_in[out_idx];
        float uv = u_in[out_idx];
        dg[out_idx] = dm * uv * tq_dsilu(gv);
        du[out_idx] = dm * tq_silu(gv);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void bwd_q4_moe_down_q5(
    device const float  *dmoe   [[buffer(0)]],
    device const uchar  *ed_w   [[buffer(1)]],
    device const ushort *ed_s   [[buffer(2)]],
    device const ushort *ed_b   [[buffer(3)]],
    device const uint   *x_off  [[buffer(4)]],
    device const uint   *x_cnt  [[buffer(5)]],
    device const uint   *x_slot [[buffer(6)]],
    device const float  *sel_w  [[buffer(7)]],
    device const float  *g_in   [[buffer(8)]],
    device const float  *u_in   [[buffer(9)]],
    device float        *dg     [[buffer(10)]],
    device float        *du     [[buffer(11)]],
    constant uint       *p      [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  threadgroup TqMoeBwdDnSmem<64u> shm;
  bwd_q4_moe_down_q5_core<64u>(dmoe, ed_w, ed_s, ed_b, x_off, x_cnt, x_slot, sel_w, g_in, u_in, dg, du, &shm, p[1], p[2], p[3], tg, lid);
}

// Concatenated K=64 = [dg_32 | du_32] & [eg_32 ; eu_32] Q4 Gate+Up Backward -> 1 op.run per 32 I-cols!
// Dispatch: gx = ((H + 63) / 64) * 128, gy = E, gw = 128. p = [T, H, I, K]
template <uint BM>
static inline void bwd_q4_moe_gu_q4_core(
    device const float   *dg,
    device const float   *du,
    device const uint    *eg_w,
    device const ushort  *eg_s,
    device const ushort  *eg_b,
    device const uint    *eu_w,
    device const ushort  *eu_s,
    device const ushort  *eu_b,
    device const uint    *x_off,
    device const uint    *x_cnt,
    device const uint    *x_slot,
    device atomic<float> *dx,
    threadgroup TqMoeBwdGuSmem<BM> *shm,
    uint H, uint I, uint K,
    uint2 tg, uint lid) {
  uint e = tg.y;
  uint cnt = x_cnt[e];
  if (cnt == 0u) return;
  uint base_slot = x_off[e];
  uint n0 = tg.x * 64u;
  if (n0 >= H) return;
  uint words_per_row = H >> 3;
  uint groups_per_row = H >> 6;
  uint gidx = n0 >> 6;

  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> A(shm->u.ab.a, dextents<int32_t, 2>(64, BM));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> B(shm->u.ab.b, dextents<int32_t, 2>(64, 64));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Ct(shm->u.c, dextents<int32_t, 2>(64, BM));
  constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  uint n_a4 = BM * 16u;
  uint n_out = BM * 64u;
  for (uint m0 = 0u; m0 < cnt; m0 += BM) {
    uint mlen = min(BM, cnt - m0);
    if (lid < mlen) {
      uint tk = x_slot[base_slot + m0 + lid];
      shm->tks[lid] = tk;
      shm->ts[lid] = tk / K;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A)>, metal::remove_addrspace_t<decltype(B)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }

    for (uint k0 = 0u; k0 < I; k0 += 32u) {
      for (uint el = lid; el < n_a4; el += 128u) {
        uint r = el >> 4, c4 = (el & 15u) << 2;
        bool is_du = (c4 >= 32u);
        uint k_col = k0 + (c4 & 31u);
        threadgroup bfloat4 *da = (threadgroup bfloat4 *)(shm->u.ab.a + r * 64u + c4);
        const device float *src = is_du ? du : dg;
        if (r < mlen && k_col + 3u < I) {
          *da = bfloat4(*(const device packed_float4 *)(src + ulong(shm->tks[r]) * ulong(I) + k_col));
        } else if (r < mlen && k_col < I) {
          float4 fv = float4(0.0f);
          ulong row_off = ulong(shm->tks[r]) * ulong(I) + k_col;
          uint rem = I - k_col;
          fv.x = src[row_off];
          if (rem > 1u) fv.y = src[row_off + 1u];
          if (rem > 2u) fv.z = src[row_off + 2u];
          *da = bfloat4(fv);
        } else {
          *da = bfloat4(bfloat(0.0f));
        }
      }
      for (uint q = 0u; q < 4u; q++) {
        uint wi = lid * 4u + q;
        uint r = wi >> 3, wc = wi & 7u;
        bool is_u = (r >= 32u);
        uint i = k0 + (r & 31u);
        threadgroup bfloat4 *dst = (threadgroup bfloat4 *)(shm->u.ab.b + r * 64u + wc * 8u);
        if (i < I && n0 + wc * 8u < H) {
          ulong row_id = ulong(e) * ulong(I) + ulong(i);
          ulong goff = row_id * ulong(groups_per_row) + gidx;
          const device uint   *wp = is_u ? eu_w : eg_w;
          const device ushort *sp = is_u ? eu_s : eg_s;
          const device ushort *bp = is_u ? eu_b : eg_b;
          float sc = tq_bf(sp[goff]), bi = tq_bf(bp[goff]);
          uint pw = wp[row_id * ulong(words_per_row) + (n0 >> 3) + wc];
          dst[0] = bfloat4(tq_nib4(pw) * sc + bi);
          dst[1] = bfloat4(tq_nib4(pw >> 16) * sc + bi);
        } else {
          dst[0] = bfloat4(bfloat(0.0f)); dst[1] = bfloat4(bfloat(0.0f));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(A, B, ct);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ct.store(Ct);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint el = lid; el < n_out; el += 128u) {
      uint r = el >> 6, c = el & 63u;
      if (r < mlen && n0 + c < H) {
        atomic_fetch_add_explicit(&dx[ulong(shm->ts[r]) * ulong(H) + (n0 + c)], shm->u.c[el], memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void bwd_q4_moe_gu_q4(
    device const float   *dg     [[buffer(0)]],
    device const float   *du     [[buffer(1)]],
    device const uint    *eg_w   [[buffer(2)]],
    device const ushort  *eg_s   [[buffer(3)]],
    device const ushort  *eg_b   [[buffer(4)]],
    device const uint    *eu_w   [[buffer(5)]],
    device const ushort  *eu_s   [[buffer(6)]],
    device const ushort  *eu_b   [[buffer(7)]],
    device const uint    *x_off  [[buffer(8)]],
    device const uint    *x_cnt  [[buffer(9)]],
    device const uint    *x_slot [[buffer(10)]],
    device atomic<float> *dx     [[buffer(11)]],
    constant uint        *p      [[buffer(30)]],
    uint2 tg                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_index_in_threadgroup]]) {
  threadgroup TqMoeBwdGuSmem<64u> shm;
  bwd_q4_moe_gu_q4_core<64u>(dg, du, eg_w, eg_s, eg_b, eu_w, eu_s, eu_b, x_off, x_cnt, x_slot, dx, &shm, p[1], p[2], p[3], tg, lid);
}

// In-batch zero kernel so atomic/sparse gradient buffers can be cleared without ending xg_begin().
// p = [N]
kernel void vec_zero(
    device float  *buf [[buffer(0)]],
    constant uint *p   [[buffer(30)]],
    uint idx           [[thread_position_in_grid]]) {
  if (idx < p[0]) buf[idx] = 0.0f;
}

// Coalesced float4 zeroing of up to 4 buffers in 1 dispatch. p = [n0, n1, n2, n3]
kernel void vec_zero_4(
    device float  *b0 [[buffer(0)]],
    device float  *b1 [[buffer(1)]],
    device float  *b2 [[buffer(2)]],
    device float  *b3 [[buffer(3)]],
    constant uint *p  [[buffer(30)]],
    uint idx          [[thread_position_in_grid]]) {
  uint i = idx * 4u;
  float4 z = float4(0.0f);
  if (i + 3u < p[0]) *(device packed_float4 *)(b0 + i) = packed_float4(z);
  else for (uint j = i; j < p[0] && j < i + 4u; j++) b0[j] = 0.0f;
  if (i + 3u < p[1]) *(device packed_float4 *)(b1 + i) = packed_float4(z);
  else for (uint j = i; j < p[1] && j < i + 4u; j++) b1[j] = 0.0f;
  if (i + 3u < p[2]) *(device packed_float4 *)(b2 + i) = packed_float4(z);
  else for (uint j = i; j < p[2] && j < i + 4u; j++) b2[j] = 0.0f;
  if (i + 3u < p[3]) *(device packed_float4 *)(b3 + i) = packed_float4(z);
  else for (uint j = i; j < p[3] && j < i + 4u; j++) b3[j] = 0.0f;
}

// Convert BF16 GPU buffer (including page-offset mapped buffers) to F32 on GPU.
// p = [N]
kernel void bf16_to_f32(
    device const ushort *src [[buffer(0)]],
    device float        *dst [[buffer(1)]],
    constant uint       *p   [[buffer(30)]],
    uint idx                 [[thread_position_in_grid]]) {
  if (idx < p[0]) dst[idx] = tq_bf(src[idx]);
}

// Convert F32 GPU buffer to BF16 (round-to-nearest-even) for 2x activation checkpoint savings.
// p = [N]
kernel void f32_to_bf16(
    device const float *src [[buffer(0)]],
    device bfloat      *dst [[buffer(1)]],
    constant uint      *p   [[buffer(30)]],
    uint idx                [[thread_position_in_grid]]) {
  if (idx < p[0]) dst[idx] = bfloat(src[idx]);
}

// Gather M rows from src [T, H] into dst [M, H] using row indices idx [M].
// p = [M, H]
kernel void gather_rows_f32(
    device const float *src [[buffer(0)]],
    device const uint  *idx [[buffer(1)]],
    device float       *dst [[buffer(2)]],
    constant uint      *p   [[buffer(30)]],
    uint g                  [[thread_position_in_grid]]) {
  uint M = p[0], H = p[1];
  if (g >= M * H) return;
  uint i = g / H;
  uint d = g % H;
  dst[g] = src[ulong(idx[i]) * ulong(H) + ulong(d)];
}

// Scatter M rows from src [M, H] into dst [T, H] at row indices idx [M].
// p = [M, H]
kernel void scatter_rows_f32(
    device const float *src [[buffer(0)]],
    device const uint  *idx [[buffer(1)]],
    device float       *dst [[buffer(2)]],
    constant uint      *p   [[buffer(30)]],
    uint g                  [[thread_position_in_grid]]) {
  uint M = p[0], H = p[1];
  if (g >= M * H) return;
  uint i = g / H;
  uint d = g % H;
  dst[ulong(idx[i]) * ulong(H) + ulong(d)] = src[g];
}

// ============================================================================
// MoE-Sieve Sparse Routed-Expert LoRA (`switch_mlp.down_proj`, M hot experts).
// Layouts:
//   moe_a: [M, R, I], moe_b: [M, H, R], lh/dlh: [T*K, R]
//   e_to_slot: int[E] (-1 if cold/frozen, 0..M-1 if hot), slot_to_e: uint[M]
// Zero atomics (100% deterministic) using existing q4_moe_group x_off/x_cnt/x_slot.
// ============================================================================

// Forward step 1: lh[tk, r] = sum_i m_in[tk, i] * moe_a[slot, r, i].
// Dispatch: run_simd1d, groups = T * K * R. p = [TK, I, R]
kernel void fwd_q4_moe_dn_lora_h(
    device const float *m_in      [[buffer(0)]],
    device const float *moe_a     [[buffer(1)]],
    device const uint  *sel_i     [[buffer(2)]],
    device const int   *e_to_slot [[buffer(3)]],
    device float       *lh        [[buffer(4)]],
    constant uint      *p         [[buffer(30)]],
    uint gid                      [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]) {
  uint TK = p[0], I = p[1], R = p[2];
  if (gid >= TK * R) return;
  uint tk = gid / R;
  uint r = gid % R;
  int slot = e_to_slot[sel_i[tk]];
  if (slot < 0) {
    if (lane == 0u) lh[gid] = 0.0f;
    return;
  }
  ulong m_off = ulong(tk) * ulong(I);
  ulong a_off = (ulong(slot) * ulong(R) + ulong(r)) * ulong(I);
  float acc = 0.0f;
  for (uint i = lane; i < I; i += 32u) {
    acc += m_in[m_off + i] * moe_a[a_off + i];
  }
  acc = simd_sum(acc);
  if (lane == 0u) lh[gid] = acc;
}

// Forward step 2: part[tk, h] += scale * sum_r lh[tk, r] * moe_b[slot, h, r].
// Dispatch: run_plain, n = T * K * H. p = [TK, H, R, scale_bits]
kernel void fwd_q4_moe_dn_lora_add(
    device const float *lh        [[buffer(0)]],
    device const float *moe_b     [[buffer(1)]],
    device const uint  *sel_i     [[buffer(2)]],
    device const int   *e_to_slot [[buffer(3)]],
    device float       *part      [[buffer(4)]],
    constant uint      *p         [[buffer(30)]],
    uint g                        [[thread_position_in_grid]]) {
  uint TK = p[0], H = p[1], R = p[2];
  float scale = as_type<float>(p[3]);
  if (g >= TK * H) return;
  uint tk = g / H;
  uint h = g % H;
  int slot = e_to_slot[sel_i[tk]];
  if (slot < 0) return;
  ulong lh_off = ulong(tk) * ulong(R);
  ulong b_off = (ulong(slot) * ulong(H) + ulong(h)) * ulong(R);
  float acc = 0.0f;
  for (uint r = 0u; r < R; r++) {
    acc += lh[lh_off + r] * moe_b[b_off + r];
  }
  part[g] += scale * acc;
}

// Backward step 1: dlh[tk, r] = scale * sel_w[tk] * sum_h dmoe[tk/K, h] * moe_b[slot, h, r].
// Dispatch: run_simd1d, groups = T * K * R. p = [TK, H, R, K, scale_bits]
kernel void bwd_q4_moe_dn_lora_dlh(
    device const float *dmoe      [[buffer(0)]],
    device const float *sel_w     [[buffer(1)]],
    device const float *moe_b     [[buffer(2)]],
    device const uint  *sel_i     [[buffer(3)]],
    device const int   *e_to_slot [[buffer(4)]],
    device float       *dlh       [[buffer(5)]],
    constant uint      *p         [[buffer(30)]],
    uint gid                      [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]) {
  uint TK = p[0], H = p[1], R = p[2], K = p[3];
  float scale = as_type<float>(p[4]);
  if (gid >= TK * R) return;
  uint tk = gid / R;
  uint r = gid % R;
  int slot = e_to_slot[sel_i[tk]];
  if (slot < 0) {
    if (lane == 0u) dlh[gid] = 0.0f;
    return;
  }
  uint t = tk / K;
  ulong dm_off = ulong(t) * ulong(H);
  ulong b_base = ulong(slot) * ulong(H) * ulong(R) + ulong(r);
  float acc = 0.0f;
  for (uint h = lane; h < H; h += 32u) {
    acc += dmoe[dm_off + h] * moe_b[b_base + ulong(h) * ulong(R)];
  }
  acc = simd_sum(acc) * sel_w[tk] * scale;
  if (lane == 0u) dlh[gid] = acc;
}

// Backward step 2: moe_db[slot, h, r] += scale * sum_{tk in expert} dmoe[tk/K, h] * sel_w[tk] * lh[tk, r].
// Dispatch: run_plain, n = M * H * R. p = [M, H, R, K, scale_bits]
kernel void bwd_q4_moe_dn_lora_db(
    device const float *dmoe      [[buffer(0)]],
    device const float *sel_w     [[buffer(1)]],
    device const float *lh        [[buffer(2)]],
    device const uint  *x_off     [[buffer(3)]],
    device const uint  *x_cnt     [[buffer(4)]],
    device const uint  *x_slot    [[buffer(5)]],
    device const uint  *slot_to_e [[buffer(6)]],
    device float       *moe_db    [[buffer(7)]],
    constant uint      *p         [[buffer(30)]],
    uint g                        [[thread_position_in_grid]]) {
  uint M = p[0], H = p[1], R = p[2], K = p[3];
  float scale = as_type<float>(p[4]);
  uint HR = H * R;
  if (g >= M * HR) return;
  uint slot = g / HR;
  uint rem = g % HR;
  uint h = rem / R;
  uint r = rem % R;
  uint e = slot_to_e[slot];
  uint base = x_off[e];
  uint cnt = x_cnt[e];
  if (cnt == 0u) return;
  float acc = 0.0f;
  for (uint j = 0u; j < cnt; j++) {
    uint tk = x_slot[base + j];
    uint t = tk / K;
    acc += dmoe[ulong(t) * ulong(H) + ulong(h)] * sel_w[tk] * lh[ulong(tk) * ulong(R) + ulong(r)];
  }
  moe_db[g] += scale * acc;
}

// Backward step 3: moe_da[slot, r, i] += sum_{tk in expert} dlh[tk, r] * m_in[tk, i].
// Dispatch: run_plain, n = M * R * I. p = [M, R, I]
kernel void bwd_q4_moe_dn_lora_da(
    device const float *dlh       [[buffer(0)]],
    device const float *m_in      [[buffer(1)]],
    device const uint  *x_off     [[buffer(2)]],
    device const uint  *x_cnt     [[buffer(3)]],
    device const uint  *x_slot    [[buffer(4)]],
    device const uint  *slot_to_e [[buffer(5)]],
    device float       *moe_da    [[buffer(6)]],
    constant uint      *p         [[buffer(30)]],
    uint g                        [[thread_position_in_grid]]) {
  uint M = p[0], R = p[1], I = p[2];
  uint RI = R * I;
  if (g >= M * RI) return;
  uint slot = g / RI;
  uint rem = g % RI;
  uint r = rem / I;
  uint i = rem % I;
  uint e = slot_to_e[slot];
  uint base = x_off[e];
  uint cnt = x_cnt[e];
  if (cnt == 0u) return;
  float acc = 0.0f;
  for (uint j = 0u; j < cnt; j++) {
    uint tk = x_slot[base + j];
    acc += dlh[ulong(tk) * ulong(R) + ulong(r)] * m_in[ulong(tk) * ulong(I) + ulong(i)];
  }
  moe_da[g] += acc;
}

// Backward step 4: add dm_in_lora * dswiglu(g_in, u_in) into dg and du.
// Dispatch: run_plain, n = T * K * I. p = [TK, I, R]
kernel void bwd_q4_moe_dn_lora_dgu(
    device const float *dlh       [[buffer(0)]],
    device const float *moe_a     [[buffer(1)]],
    device const uint  *sel_i     [[buffer(2)]],
    device const int   *e_to_slot [[buffer(3)]],
    device const float *g_in      [[buffer(4)]],
    device const float *u_in      [[buffer(5)]],
    device float       *dg        [[buffer(6)]],
    device float       *du        [[buffer(7)]],
    constant uint      *p         [[buffer(30)]],
    uint g                        [[thread_position_in_grid]]) {
  uint TK = p[0], I = p[1], R = p[2];
  if (g >= TK * I) return;
  uint tk = g / I;
  uint i = g % I;
  int slot = e_to_slot[sel_i[tk]];
  if (slot < 0) return;
  ulong dlh_off = ulong(tk) * ulong(R);
  ulong a_base = ulong(slot) * ulong(R) * ulong(I) + ulong(i);
  float dm = 0.0f;
  for (uint r = 0u; r < R; r++) {
    dm += dlh[dlh_off + r] * moe_a[a_base + ulong(r) * ulong(I)];
  }
  float gv = g_in[g];
  float uv = u_in[g];
  float sv = 1.0f / (1.0f + exp(-gv));
  float silu = gv * sv;
  float dsilu = sv * (1.0f + gv * (1.0f - sv));
  dg[g] += dm * dsilu * uv;
  du[g] += dm * silu;
}


