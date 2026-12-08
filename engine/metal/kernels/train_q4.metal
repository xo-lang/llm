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

// Precision invariant (see bench/results/qwen4-35b-train-nax-speedup-2026-12-08.md):
// Keep fwd_linear_q8 in exact FP32 (rp=false): affine u8*sc+bi + 515 dense/DeltaNet/HC/lm_head
// calls per step fail Q8 adjoint tests and violate RL logprob parity if staged in half/bfloat.
kernel void fwd_linear_q8(
    device const float  *x      [[buffer(0)]],
    device const uint   *w_q8   [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant uint       *p      [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  uint M = p[0], N = p[1], K = p[2], accum = p[3];
  uint m0 = tg.y * 64u, n0 = tg.x * 64u;
  if (m0 >= M || n0 >= N) return;
  uint words_per_row = K >> 2;
  uint groups_per_row = K >> 6;
  threadgroup float wt[64 * 64];
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A((device float *)x, dextents<int32_t, 2>(K, M));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> B(wt, dextents<int32_t, 2>(64, 64));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(y, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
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
      threadgroup packed_float4 *dst = (threadgroup packed_float4 *)(wt + r * 64u + wq * 16u);
      if (o < N && col + 15u < K) {
        ulong goff = ulong(o) * ulong(groups_per_row) + (kk >> 6);
        float sc = tq_bf(scales[goff]);
        float bi = tq_bf(biases[goff]);
        uint4 v = ((const device uint4 *)(w_q8 + ulong(o) * ulong(words_per_row) + (kk >> 2)))[wq];
        dst[0] = tq_u8x4(v.x) * sc + bi;
        dst[1] = tq_u8x4(v.y) * sc + bi;
        dst[2] = tq_u8x4(v.z) * sc + bi;
        dst[3] = tq_u8x4(v.w) * sc + bi;
      } else if (o < N && col < K) {
        ulong goff = ulong(o) * ulong(groups_per_row) + (kk >> 6);
        float sc = tq_bf(scales[goff]);
        float bi = tq_bf(biases[goff]);
        for (uint j = 0u; j < 4u; j++) {
          uint wc = wq * 4u + j;
          if (kk + wc * 4u < K) {
            uint v = w_q8[ulong(o) * ulong(words_per_row) + (kk >> 2) + wc];
            dst[j] = tq_u8x4(v) * sc + bi;
          } else {
            dst[j] = float4(0.0f);
          }
        }
      } else {
        dst[0] = float4(0.0f);
        dst[1] = float4(0.0f);
        dst[2] = float4(0.0f);
        dst[3] = float4(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mA = A.slice(kk, m0);
    op.run(mA, B, ct);
  }
  ct.store(mC);
}

// Backward-only (zero RL fwd parity impact): half (10-bit mantissa) preserves all 8 Q8 bits
// and passes FD/audit tests at 2.5x-2.9x speed; do NOT downgrade to bfloat (7-bit fails audit).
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
  uint m0 = tg.y * 64u, n0 = tg.x * 64u;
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

// Top-K renormalized softmax backward for MoE router:
//   Given sel_i [T, K], sel_w [T, K], dsel_w [T, K] -> dlogits [T, E] (zeroed before dispatch)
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

// Expert-Grouped Apple M5 NAX `matmul2d(64, 64, 64)` FP16-staged (FP32 accum) Q5 Down Forward (coalesced loads).
// Dispatch: gx = ((H + 63) / 64) * 128, gy = E, gw = 128. p = [T, H, I, K]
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
  uint H = p[1], I = p[2];
  uint e = tg.y;
  uint cnt = x_cnt[e];
  if (cnt == 0u) return;
  uint base_slot = x_off[e];
  uint n0 = tg.x * 64u;
  if (n0 >= H) return;
  uint row_bytes = (I >> 3) * 5u;
  uint groups_per_row = I >> 6;

  threadgroup uint tks[64];
  threadgroup union {
    struct { half a[64 * 64]; half b[64 * 64]; } ab;
    float c[64 * 64];
  } smem;

  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> A(smem.ab.a, dextents<int32_t, 2>(64, 64));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> B(smem.ab.b, dextents<int32_t, 2>(64, 64));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Ct(smem.c, dextents<int32_t, 2>(64, 64));
  constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  for (uint m0 = 0u; m0 < cnt; m0 += 64u) {
    uint mlen = min(64u, cnt - m0);
    if (lid < mlen) tks[lid] = x_slot[base_slot + m0 + lid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A)>, metal::remove_addrspace_t<decltype(B)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }

    for (uint k0 = 0u; k0 < I; k0 += 64u) {
      for (uint el = lid; el < 1024u; el += 128u) {
        uint r = el >> 4, c4 = (el & 15u) << 2;
        threadgroup packed_half4 *da = (threadgroup packed_half4 *)(smem.ab.a + r * 64u + c4);
        if (r < mlen && k0 + c4 < I) {
          *da = packed_half4(half4(*(const device packed_float4 *)(m_in + ulong(tks[r]) * ulong(I) + (k0 + c4))));
        } else {
          *da = packed_half4(half4(0.0h));
        }
      }
      for (uint q = 0u; q < 4u; q++) {
        uint wi = lid + q * 128u;
        uint r = wi >> 3, ch = wi & 7u;
        uint h = n0 + r;
        threadgroup packed_half4 *dst = (threadgroup packed_half4 *)(smem.ab.b + r * 64u + ch * 8u);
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

    for (uint el = lid; el < 4096u; el += 128u) {
      uint r = el >> 6, c = el & 63u;
      if (r < mlen && n0 + c < H) part[ulong(tks[r]) * ulong(H) + (n0 + c)] = smem.c[el];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Expert-Grouped Apple M5 NAX `matmul2d(64, 64, 64)` BF16-staged Q5 Down Backward + SwiGLU.
// Dispatch: gx = ((I + 63) / 64) * 128, gy = E, gw = 128. p = [T, H, I, K]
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
  uint H = p[1], I = p[2], K = p[3];
  uint e = tg.y;
  uint cnt = x_cnt[e];
  if (cnt == 0u) return;
  uint base_slot = x_off[e];
  uint n0 = tg.x * 64u;
  if (n0 >= I) return;
  uint row_bytes = (I >> 3) * 5u;
  uint groups_per_row = I >> 6;
  uint gidx = n0 >> 6;

  threadgroup uint tks[64];
  threadgroup uint ts[64];
  threadgroup float sws[64];
  threadgroup union {
    struct { bfloat a[64 * 64]; bfloat b[64 * 64]; } ab;
    float c[64 * 64];
  } smem;

  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> A(smem.ab.a, dextents<int32_t, 2>(64, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> B(smem.ab.b, dextents<int32_t, 2>(64, 64));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Ct(smem.c, dextents<int32_t, 2>(64, 64));
  constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  for (uint m0 = 0u; m0 < cnt; m0 += 64u) {
    uint mlen = min(64u, cnt - m0);
    if (lid < mlen) {
      uint tk = x_slot[base_slot + m0 + lid];
      tks[lid] = tk;
      ts[lid] = tk / K;
      sws[lid] = sel_w[tk];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A)>, metal::remove_addrspace_t<decltype(B)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }

    for (uint k0 = 0u; k0 < H; k0 += 64u) {
      for (uint el = lid; el < 1024u; el += 128u) {
        uint r = el >> 4, c4 = (el & 15u) << 2;
        threadgroup bfloat4 *da = (threadgroup bfloat4 *)(smem.ab.a + r * 64u + c4);
        if (r < mlen && k0 + c4 < H) {
          *da = bfloat4(*(const device packed_float4 *)(dmoe + ulong(ts[r]) * ulong(H) + (k0 + c4)));
        } else {
          *da = bfloat4(bfloat(0.0f));
        }
      }
      for (uint q = 0u; q < 4u; q++) {
        uint wi = lid * 4u + q;
        uint r = wi >> 3, ch = wi & 7u;
        uint h = k0 + r;
        threadgroup bfloat4 *dst = (threadgroup bfloat4 *)(smem.ab.b + r * 64u + ch * 8u);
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

    for (uint el = lid; el < 4096u; el += 128u) {
      uint r = el >> 6, c = el & 63u;
      if (r < mlen && n0 + c < I) {
        ulong out_idx = ulong(tks[r]) * ulong(I) + (n0 + c);
        float dm = smem.c[el] * sws[r];
        float gv = g_in[out_idx];
        float uv = u_in[out_idx];
        dg[out_idx] = dm * uv * tq_dsilu(gv);
        du[out_idx] = dm * tq_silu(gv);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Expert-Grouped Apple M5 NAX `matmul2d(64, 64, 64)` BF16-staged Q4 Gate+Up Backward -> atomic_add into dx!
// Dispatch: gx = ((H + 63) / 64) * 128, gy = E, gw = 128. p = [T, H, I, K]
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
  uint H = p[1], I = p[2], K = p[3];
  uint e = tg.y;
  uint cnt = x_cnt[e];
  if (cnt == 0u) return;
  uint base_slot = x_off[e];
  uint n0 = tg.x * 64u;
  if (n0 >= H) return;
  uint words_per_row = H >> 3;
  uint groups_per_row = H >> 6;
  uint gidx = n0 >> 6;

  threadgroup uint tks[64];
  threadgroup uint ts[64];
  threadgroup union {
    struct { bfloat a[64 * 64]; bfloat b[64 * 64]; } ab;
    float c[64 * 64];
  } smem;

  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> A(smem.ab.a, dextents<int32_t, 2>(64, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> B(smem.ab.b, dextents<int32_t, 2>(64, 64));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Ct(smem.c, dextents<int32_t, 2>(64, 64));
  constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  for (uint m0 = 0u; m0 < cnt; m0 += 64u) {
    uint mlen = min(64u, cnt - m0);
    if (lid < mlen) {
      uint tk = x_slot[base_slot + m0 + lid];
      tks[lid] = tk;
      ts[lid] = tk / K;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A)>, metal::remove_addrspace_t<decltype(B)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }

    for (uint k0 = 0u; k0 < I; k0 += 64u) {
      for (uint el = lid; el < 1024u; el += 128u) {
        uint r = el >> 4, c4 = (el & 15u) << 2;
        threadgroup bfloat4 *da = (threadgroup bfloat4 *)(smem.ab.a + r * 64u + c4);
        if (r < mlen && k0 + c4 < I) {
          *da = bfloat4(*(const device packed_float4 *)(dg + ulong(tks[r]) * ulong(I) + (k0 + c4)));
        } else {
          *da = bfloat4(bfloat(0.0f));
        }
      }
      for (uint q = 0u; q < 4u; q++) {
        uint wi = lid * 4u + q;
        uint r = wi >> 3, wc = wi & 7u;
        uint i = k0 + r;
        threadgroup bfloat4 *dst = (threadgroup bfloat4 *)(smem.ab.b + r * 64u + wc * 8u);
        if (i < I && n0 + wc * 8u < H) {
          ulong row_id = ulong(e) * ulong(I) + ulong(i);
          ulong goff = row_id * ulong(groups_per_row) + gidx;
          float scg = tq_bf(eg_s[goff]), big = tq_bf(eg_b[goff]);
          uint pg = eg_w[row_id * ulong(words_per_row) + (n0 >> 3) + wc];
          dst[0] = bfloat4(tq_nib4(pg) * scg + big);
          dst[1] = bfloat4(tq_nib4(pg >> 16) * scg + big);
        } else {
          dst[0] = bfloat4(bfloat(0.0f)); dst[1] = bfloat4(bfloat(0.0f));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(A, B, ct);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint el = lid; el < 1024u; el += 128u) {
        uint r = el >> 4, c4 = (el & 15u) << 2;
        threadgroup bfloat4 *da = (threadgroup bfloat4 *)(smem.ab.a + r * 64u + c4);
        if (r < mlen && k0 + c4 < I) {
          *da = bfloat4(*(const device packed_float4 *)(du + ulong(tks[r]) * ulong(I) + (k0 + c4)));
        } else {
          *da = bfloat4(bfloat(0.0f));
        }
      }
      for (uint q = 0u; q < 4u; q++) {
        uint wi = lid * 4u + q;
        uint r = wi >> 3, wc = wi & 7u;
        uint i = k0 + r;
        threadgroup bfloat4 *dst = (threadgroup bfloat4 *)(smem.ab.b + r * 64u + wc * 8u);
        if (i < I && n0 + wc * 8u < H) {
          ulong row_id = ulong(e) * ulong(I) + ulong(i);
          ulong goff = row_id * ulong(groups_per_row) + gidx;
          float scu = tq_bf(eu_s[goff]), biu = tq_bf(eu_b[goff]);
          uint pu = eu_w[row_id * ulong(words_per_row) + (n0 >> 3) + wc];
          dst[0] = bfloat4(tq_nib4(pu) * scu + biu);
          dst[1] = bfloat4(tq_nib4(pu >> 16) * scu + biu);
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

    for (uint el = lid; el < 4096u; el += 128u) {
      uint r = el >> 6, c = el & 63u;
      if (r < mlen && n0 + c < H) {
        atomic_fetch_add_explicit(&dx[ulong(ts[r]) * ulong(H) + (n0 + c)], smem.c[el], memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// In-batch zero kernel so atomic/sparse gradient buffers can be cleared without ending xg_begin().
// p = [N]
kernel void vec_zero(
    device float  *buf [[buffer(0)]],
    constant uint *p   [[buffer(30)]],
    uint idx           [[thread_position_in_grid]]) {
  if (idx < p[0]) buf[idx] = 0.0f;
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


