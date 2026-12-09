// Universal architecture-agnostic Metal forward & linear-backward kernels for native Xo LoRA/GRPO training.
// Pairs with `train_bwd.metal` to form a complete pure-Xo GPU autograd engine (F32, BF16, and MLX Q4).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

static inline float tf_bf(ushort h) {
  return as_type<float>(uint(h) << 16);
}

static inline float4 tf_nib4(uint v) {
  return float4((uint4(v) >> uint4(0, 4, 8, 12)) & 15u);
}

static inline float tf_silu(float x) {
  return x / (1.0f + exp(-x));
}

// ============================================================================
// 1. Token Embedding Lookup: ids [T] -> out [T, H]
// ============================================================================

// p = [T, H]
kernel void fwd_embed_f32(
    device const uint  *ids [[buffer(0)]],
    device const float *emb [[buffer(1)]],
    device float       *out [[buffer(2)]],
    constant uint      *p   [[buffer(30)]],
    uint idx                [[thread_position_in_grid]]) {
  uint T = p[0], H = p[1];
  if (idx >= T * H) return;
  uint t = idx / H;
  uint d = idx % H;
  out[idx] = emb[ulong(ids[t]) * ulong(H) + d];
}

// p = [T, H]
kernel void fwd_embed_bf16(
    device const uint   *ids [[buffer(0)]],
    device const ushort *emb [[buffer(1)]],
    device float        *out [[buffer(2)]],
    constant uint       *p   [[buffer(30)]],
    uint idx                 [[thread_position_in_grid]]) {
  uint T = p[0], H = p[1];
  if (idx >= T * H) return;
  uint t = idx / H;
  uint d = idx % H;
  out[idx] = tf_bf(emb[ulong(ids[t]) * ulong(H) + d]);
}

// MLX 4-bit affine embedding (group_size = 64): p = [T, H]
kernel void fwd_embed_q4(
    device const uint   *ids    [[buffer(0)]],
    device const uint   *w_q4   [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *out    [[buffer(4)]],
    constant uint       *p      [[buffer(30)]],
    uint idx                    [[thread_position_in_grid]]) {
  uint T = p[0], H = p[1];
  if (idx >= T * H) return;
  uint t = idx / H;
  uint d = idx % H;
  uint tok = ids[t];
  uint words_per_row = H >> 3;
  uint groups_per_row = H >> 6;
  uint word = w_q4[ulong(tok) * ulong(words_per_row) + (d >> 3)];
  float q = float((word >> ((d & 7u) * 4u)) & 0xFu);
  ulong goff = ulong(tok) * ulong(groups_per_row) + (d >> 6);
  out[idx] = q * tf_bf(scales[goff]) + tf_bf(biases[goff]);
}

// ============================================================================
// 2. RMSNorm Forward (compiler-derived from pure Xo via `compiler/autodiff`)
//    Supports standard `w` and Gemma/Qwen `(1 + w)` modes.
//    x: [T, D], w: [D], out: [T, D]
//    p = [T, D, as_type<uint>(eps), plus_one]
// ============================================================================
static inline float wg_sum_fwd_rmsnorm(float v, threadgroup float *s_red, uint lid, uint lane, uint sidx, uint n_sg) {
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
  return s_red[0];
}

kernel void fwd_rmsnorm(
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
  if (row >= T_cnt || D == 0u) return;
  ulong base = ulong(row) * ulong(D);
  if ((D & 3u) == 0u) {
    float4 acc4_5 = float4(0.0f);
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(x + base))[d4];
      float4 v_4 = (v_0 * v_0);
      acc4_5 += v_4;
    }
    float acc_5 = (acc4_5.x + acc4_5.y) + (acc4_5.z + acc4_5.w);
    float s_5 = wg_sum_fwd_rmsnorm(acc_5, s_red, lid, lane, sidx, n_sg);
    float s_7 = (s_5 / float(D));
    float s_8 = (s_7 + as_type<float>(p[2]));
    float s_9 = rsqrt(s_8);
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(x + base))[d4];
      float4 v_1 = ((device const float4 *)w)[d4];
      float4 v_11 = (v_1 + 1.0f);
      float4 v_12 = ((p[3] != 0u) ? float4(v_11) : float4(v_1));
      float4 v_13 = (v_0 * s_9);
      float4 v_14 = (v_13 * v_12);
      ((device float4 *)(out + base))[d4] = float4(v_14);
    }
  } else {
    float acc_5 = 0.0f;
    for (uint d = lid; d < D; d += tg_w) {
      float v_0 = x[base + d];
      float v_4 = (v_0 * v_0);
      acc_5 += v_4;
    }
    float s_5 = wg_sum_fwd_rmsnorm(acc_5, s_red, lid, lane, sidx, n_sg);
    float s_7 = (s_5 / float(D));
    float s_8 = (s_7 + as_type<float>(p[2]));
    float s_9 = rsqrt(s_8);
    for (uint d = lid; d < D; d += tg_w) {
      float v_0 = x[base + d];
      float v_1 = w[d];
      float v_11 = (v_1 + 1.0f);
      float v_12 = ((p[3] != 0u) ? v_11 : v_1);
      float v_13 = (v_0 * s_9);
      float v_14 = (v_13 * v_12);
      out[base + d] = v_14;
    }
  }
}

// ============================================================================
// 3. Apple M5 NAX `matmul2d` Tiled Linear Forward (`y = x @ W^T`) & Backward (`dx += dy @ W`)
//    Supports F32, BF16, and MLX 4-bit affine weights (group_size = 64).
//    x: [T, D_in], W: [D_out, D_in], y: [T, D_out]
//    p = [T, D_out, D_in, accumulate]
//    Dispatch: run_tile64 (gx = ((N + 63) / 64) * 128, gy = (M + 63) / 64, gw = 128)
// ============================================================================

kernel void fwd_linear_f32(
    device const float *x [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device float       *y [[buffer(2)]],
    constant uint      *p [[buffer(30)]],
    uint2 tg              [[threadgroup_position_in_grid]]) {
  uint M = p[0], N = p[1], K = p[2], accum = p[3];
  uint m0 = tg.y * 64u, n0 = tg.x * 64u;
  if (m0 >= M || n0 >= N) return;
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A((device float *)x, dextents<int32_t, 2>(K, M));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> B((device float *)W, dextents<int32_t, 2>(K, N));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(y, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mA = A.slice(0, m0);
  auto mB = B.slice(0, n0);
  auto mC = C.slice(n0, m0);
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(mA)>, metal::remove_addrspace_t<decltype(mB)>, float>();
  if (accum != 0u) {
    ct.load(mC);
  } else {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }
  }
  op.run(mA, mB, ct);
  ct.store(mC);
}

kernel void fwd_linear_bf16(
    device const float  *x [[buffer(0)]],
    device const ushort *W [[buffer(1)]],
    device float        *y [[buffer(2)]],
    constant uint       *p [[buffer(30)]],
    uint2 tg               [[threadgroup_position_in_grid]],
    uint lid               [[thread_index_in_threadgroup]]) {
  uint M = p[0], N = p[1], K = p[2], accum = p[3];
  uint m0 = tg.y * 64u, n0 = tg.x * 64u;
  if (m0 >= M || n0 >= N) return;
  // Exact FP32 matmul2d (staging BF16 weights -> FP32 in threadgroup) so FP32 activations
  // are never truncated to 7-bit BF16 (critical for zero-mismatch MoE router parity!).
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
    for (uint q = 0u; q < 8u; q++) {
      uint wi = lid * 8u + q;
      uint r = wi >> 4;
      uint wc = wi & 15u;
      uint o = n0 + r;
      uint col = kk + wc * 4u;
      threadgroup packed_float4 *dst = (threadgroup packed_float4 *)(wt + r * 64u + wc * 4u);
      if (o < N && col < K) {
        ulong base = ulong(o) * ulong(K) + col;
        dst[0] = packed_float4(float4(
            tf_bf(W[base]),
            (col + 1u < K) ? tf_bf(W[base + 1u]) : 0.0f,
            (col + 2u < K) ? tf_bf(W[base + 2u]) : 0.0f,
            (col + 3u < K) ? tf_bf(W[base + 3u]) : 0.0f));
      } else {
        dst[0] = packed_float4(float4(0.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mA = A.slice(kk, m0);
    op.run(mA, B, ct);
  }
  ct.store(mC);
}

kernel void fwd_linear_q4(
    device const float  *x      [[buffer(0)]],
    device const uint   *w_q4   [[buffer(1)]],
    device const ushort *scales [[buffer(2)]],
    device const ushort *biases [[buffer(3)]],
    device float        *y      [[buffer(4)]],
    constant uint       *p      [[buffer(30)]],
    uint2 tg                    [[threadgroup_position_in_grid]],
    uint lid                    [[thread_index_in_threadgroup]]) {
  uint M = p[0], N = p[1], K = p[2], accum = p[3];
  uint m0 = tg.y * 64u, n0 = tg.x * 64u;
  if (m0 >= M || n0 >= N) return;
  uint words_per_row = K >> 3;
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
      uint wc = wi & 7u;
      uint o = n0 + r;
      threadgroup bfloat4 *dst = (threadgroup bfloat4 *)(wt + r * 64u + wc * 8u);
      if (o < N && kk + wc * 8u < K) {
        uint v = w_q4[ulong(o) * ulong(words_per_row) + (kk >> 3) + wc];
        ulong goff = ulong(o) * ulong(groups_per_row) + (kk >> 6);
        float sc = tf_bf(scales[goff]);
        float bi = tf_bf(biases[goff]);
        dst[0] = bfloat4(tf_nib4(v) * sc + bi);
        dst[1] = bfloat4(tf_nib4(v >> 16) * sc + bi);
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

// Backward dx = dy @ W for F32 & BF16 (Q4 version is `bwd_q4_dx` in train_bwd.metal)
// p = [T, D_out, D_in, accumulate]
// Dispatch: run_tile64 (M = T, N = D_in)
kernel void bwd_linear_f32_dx(
    device const float *dy [[buffer(0)]],
    device const float *W  [[buffer(1)]],
    device float       *dx [[buffer(2)]],
    constant uint      *p  [[buffer(30)]],
    uint2 tg               [[threadgroup_position_in_grid]]) {
  uint M = p[0], K = p[1], N = p[2], accum = p[3];
  uint m0 = tg.y * 64u, n0 = tg.x * 64u;
  if (m0 >= M || n0 >= N) return;
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A((device float *)dy, dextents<int32_t, 2>(K, M));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> B((device float *)W, dextents<int32_t, 2>(N, K));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(dx, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mA = A.slice(0, m0);
  auto mB = B.slice(n0, 0);
  auto mC = C.slice(n0, m0);
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(mA)>, metal::remove_addrspace_t<decltype(mB)>, float>();
  if (accum != 0u) {
    ct.load(mC);
  } else {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }
  }
  op.run(mA, mB, ct);
  ct.store(mC);
}

kernel void bwd_linear_bf16_dx(
    device const float  *dy [[buffer(0)]],
    device const ushort *W  [[buffer(1)]],
    device float        *dx [[buffer(2)]],
    constant uint       *p  [[buffer(30)]],
    uint2 tg                [[threadgroup_position_in_grid]]) {
  uint M = p[0], K = p[1], N = p[2], accum = p[3];
  uint m0 = tg.y * 64u, n0 = tg.x * 64u;
  if (m0 >= M || n0 >= N) return;
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A((device float *)dy, dextents<int32_t, 2>(K, M));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> B((device bfloat *)W, dextents<int32_t, 2>(N, K));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(dx, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mA = A.slice(0, m0);
  auto mB = B.slice(n0, 0);
  auto mC = C.slice(n0, m0);
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(mA)>, metal::remove_addrspace_t<decltype(mB)>, float>();
  if (accum != 0u) {
    ct.load(mC);
  } else {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }
  }
  op.run(mA, mB, ct);
  ct.store(mC);
}

// ============================================================================
// 4. Apple M5 NAX `matmul2d` LoRA Forward Residual Add: y[T, D_out] += scale * (h[T, R] @ B[D_out, R]^T)
//    p = [T, D_out, R, as_type<uint>(scale)]
//    Dispatch: run_tile64 (M = T, N = D_out)
// ============================================================================
kernel void fwd_lora_add(
    device const float *h [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float       *y [[buffer(2)]],
    constant uint      *p [[buffer(30)]],
    uint2 tg              [[threadgroup_position_in_grid]]) {
  uint M = p[0], N = p[1], K = p[2];
  float scale = as_type<float>(p[3]);
  uint m0 = tg.y * 64u, n0 = tg.x * 64u;
  if (m0 >= M || n0 >= N) return;
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A((device float *)h, dextents<int32_t, 2>(K, M));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> W((device float *)B, dextents<int32_t, 2>(K, N));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(y, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mA = A.slice(0, m0);
  auto mB = W.slice(0, n0);
  auto mC = C.slice(n0, m0);
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(mA)>, metal::remove_addrspace_t<decltype(mB)>, float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }
  op.run(mA, mB, ct);
  auto cy = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(mA)>, metal::remove_addrspace_t<decltype(mB)>, float>();
  cy.load(mC);
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
    if (ct.is_valid_element(i)) cy[i] += ct[i] * scale;
  }
  cy.store(mC);
}

// ============================================================================
// 5. Half-Split RoPE Forward (exact inverse of `bwd_rope`, supports rot_dim <= D)
//    x, y layout: [T, H, D]
//    p = [T, H, D, rot_dim, as_type<uint>(theta)]
// ============================================================================
kernel void fwd_rope(
    device const float *x [[buffer(0)]],
    device float       *y [[buffer(1)]],
    constant uint      *p [[buffer(30)]],
    uint idx              [[thread_position_in_grid]]) {
  uint T = p[0], H = p[1], D = p[2], rot = p[3];
  float theta = as_type<float>(p[4]);
  uint half_r = rot >> 1;
  uint total_pairs = T * H * half_r;
  if (idx >= total_pairs) return;

  uint j = idx % half_r;
  uint th = idx / half_r;
  uint h = th % H;
  uint t = th / H;

  float inv_freq = pow(theta, -float(2u * j) / float(rot));
  float ang = float(t) * inv_freq;
  float c = cos(ang);
  float s = sin(ang);

  ulong base = (ulong(t) * ulong(H) + ulong(h)) * ulong(D);
  float x0 = x[base + j];
  float x1 = x[base + j + half_r];
  y[base + j]          = x0 * c - x1 * s;
  y[base + j + half_r] = x0 * s + x1 * c;
  if (j == 0u && rot < D) {
    for (uint d = rot; d < D; d++) {
      y[base + d] = x[base + d];
    }
  }
}

// ============================================================================
// 6. Causal GQA Attention Forward
//    Q: [T, Hq, Hd], K: [T, Hkv, Hd], V: [T, Hkv, Hd] -> O: [T, Hq, Hd]
//    p = [T, Hq, Hkv, Hd, as_type<uint>(scale)]
//    Dispatch: grid = (T * Hq * 32, 1, 1), tg = (32, 1, 1)
// ============================================================================
kernel void fwd_attn(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device float       *O [[buffer(3)]],
    constant uint      *p [[buffer(30)]],
    uint gid              [[threadgroup_position_in_grid]],
    uint lane             [[thread_index_in_simdgroup]]) {
  uint T = p[0], Hq = p[1], Hkv = p[2], Hd = p[3];
  float scale = as_type<float>(p[4]);
  if (gid >= T * Hq) return;

  uint t = gid / Hq;
  uint h = gid % Hq;
  uint kh = h / (Hq / Hkv);
  ulong qbase = (ulong(t) * ulong(Hq) + ulong(h)) * ulong(Hd);

  // Fast 1-pass online FlashAttention in registers for Hd == 256 (exact Qwen4 head_dim)
  if (Hd == 256u) {
    uint off = lane * 8u;
    const device float *qp = Q + qbase + off;
    float4 q0 = float4(qp[0], qp[1], qp[2], qp[3]);
    float4 q1 = float4(qp[4], qp[5], qp[6], qp[7]);
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float mx = 0.0f, sum_e = 0.0f;
    for (uint s = 0u; s <= t; s++) {
      ulong kbase = (ulong(s) * ulong(Hkv) + ulong(kh)) * 256ul + off;
      const device float *kp = K + kbase;
      float4 k0 = float4(kp[0], kp[1], kp[2], kp[3]);
      float4 k1 = float4(kp[4], kp[5], kp[6], kp[7]);
      float sc = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
      const device float *vp = V + kbase;
      float4 v0 = float4(vp[0], vp[1], vp[2], vp[3]);
      float4 v1 = float4(vp[4], vp[5], vp[6], vp[7]);
      if (s == 0u) {
        mx = sc;
        sum_e = 1.0f;
        o0 = v0;
        o1 = v1;
      } else {
        float m_new = max(mx, sc);
        float alpha = exp(mx - m_new);
        float w = exp(sc - m_new);
        sum_e = sum_e * alpha + w;
        mx = m_new;
        o0 = o0 * alpha + w * v0;
        o1 = o1 * alpha + w * v1;
      }
    }
    float inv_sum = 1.0f / sum_e;
    *(device packed_float4 *)(O + qbase + off)      = packed_float4(o0 * inv_sum);
    *(device packed_float4 *)(O + qbase + off + 4u) = packed_float4(o1 * inv_sum);
    return;
  }

  // General 1-pass online FlashAttention in registers for any Hd <= 256
  if (Hd <= 256u) {
    float qr[8];
    float orv[8];
    for (uint j = 0u; j < 8u; j++) {
      uint d = lane + j * 32u;
      qr[j] = (d < Hd) ? Q[qbase + d] : 0.0f;
      orv[j] = 0.0f;
    }
    float mx = 0.0f, sum_e = 0.0f;
    for (uint s = 0u; s <= t; s++) {
      ulong kbase = (ulong(s) * ulong(Hkv) + ulong(kh)) * ulong(Hd);
      float dot_qk = 0.0f;
      for (uint j = 0u; j < 8u; j++) {
        uint d = lane + j * 32u;
        if (d < Hd) dot_qk += qr[j] * K[kbase + d];
      }
      float sc = simd_sum(dot_qk) * scale;
      if (s == 0u) {
        mx = sc;
        sum_e = 1.0f;
        for (uint j = 0u; j < 8u; j++) {
          uint d = lane + j * 32u;
          if (d < Hd) orv[j] = V[kbase + d];
        }
      } else {
        float m_new = max(mx, sc);
        float alpha = exp(mx - m_new);
        float w = exp(sc - m_new);
        sum_e = sum_e * alpha + w;
        mx = m_new;
        for (uint j = 0u; j < 8u; j++) {
          uint d = lane + j * 32u;
          if (d < Hd) orv[j] = orv[j] * alpha + w * V[kbase + d];
        }
      }
    }
    float inv_sum = 1.0f / sum_e;
    for (uint j = 0u; j < 8u; j++) {
      uint d = lane + j * 32u;
      if (d < Hd) O[qbase + d] = orv[j] * inv_sum;
    }
    return;
  }

  // Fallback for Hd > 256
  float mx = -INFINITY;
  for (uint s = 0u; s <= t; s++) {
    ulong kbase = (ulong(s) * ulong(Hkv) + ulong(kh)) * ulong(Hd);
    float dot = 0.0f;
    for (uint d = lane; d < Hd; d += 32u) dot += Q[qbase + d] * K[kbase + d];
    mx = max(mx, simd_sum(dot) * scale);
  }
  float sum_e = 0.0f;
  for (uint d = lane; d < Hd; d += 32u) O[qbase + d] = 0.0f;
  for (uint s = 0u; s <= t; s++) {
    ulong kbase = (ulong(s) * ulong(Hkv) + ulong(kh)) * ulong(Hd);
    float dot = 0.0f;
    for (uint d = lane; d < Hd; d += 32u) dot += Q[qbase + d] * K[kbase + d];
    float w = exp(simd_sum(dot) * scale - mx);
    sum_e += w;
    for (uint d = lane; d < Hd; d += 32u) O[qbase + d] += w * V[kbase + d];
  }
  float inv_sum = 1.0f / sum_e;
  for (uint d = lane; d < Hd; d += 32u) O[qbase + d] *= inv_sum;
}

// ============================================================================
// 7. SwiGLU Forward & Elementwise Utilities
// ============================================================================

// Compiler-derived from pure-Xo `fwd_swiglu` via `compiler/autodiff` (ADR 0794).
// m[i] = silu(g[i]) * u[i], p = [N]
kernel void fwd_swiglu(
    device const float *g [[buffer(0)]],
    device const float *u [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint *p [[buffer(30)]],
    uint idx [[thread_position_in_grid]]) {
  uint N = p[0];
  if (idx >= N) return;
  float v_0 = g[idx];
  float v_1 = u[idx];
  float v_2 = (1.0f / (1.0f + exp(-v_0)));
  float v_3 = (v_0 * v_2);
  float v_4 = (v_3 * v_1);
  out[idx] = v_4;
}

// out[i] = a[i] + b[i], p = [N]
kernel void vec_add(
    device const float *a   [[buffer(0)]],
    device const float *b   [[buffer(1)]],
    device float       *out [[buffer(2)]],
    constant uint      *p   [[buffer(30)]],
    uint idx                [[thread_position_in_grid]]) {
  uint N = p[0];
  if (idx >= N) return;
  out[idx] = a[idx] + b[idx];
}

// dst[i] += src[i], p = [N]
kernel void vec_add_inplace(
    device float       *dst [[buffer(0)]],
    device const float *src [[buffer(1)]],
    constant uint      *p   [[buffer(30)]],
    uint idx                [[thread_position_in_grid]]) {
  uint N = p[0];
  if (idx >= N) return;
  dst[idx] += src[idx];
}

// Extract exact per-token log-probabilities for GRPO old_logp / ref_logp:
//   logits: [T, V], targets: [T], out_lp: [T]
//   p = [T, V]
//   Dispatch: grid = (T * 32, 1, 1), tg = (32, 1, 1)
kernel void fwd_token_logp(
    device const float *logits  [[buffer(0)]],
    device const uint  *targets [[buffer(1)]],
    device float       *out_lp  [[buffer(2)]],
    constant uint      *p       [[buffer(30)]],
    uint gid                    [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]]) {
  uint T = p[0], V = p[1];
  if (gid >= T) return;
  ulong row = ulong(gid) * ulong(V);
  float mx = -INFINITY;
  for (uint v = lane; v < V; v += 32u) {
    mx = max(mx, logits[row + v]);
  }
  mx = simd_max(mx);
  float sum_e = 0.0f;
  for (uint v = lane; v < V; v += 32u) {
    sum_e += exp(logits[row + v] - mx);
  }
  float lse = mx + log(simd_sum(sum_e));
  if (lane == 0u) {
    uint tgt = targets[gid];
    out_lp[gid] = ((tgt < V) ? logits[row + tgt] : 0.0f) - lse;
  }
}
