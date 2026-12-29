// muse.metal: native Apple Silicon Metal kernels for Muse Glimmer 1.5 30B
// (Meta Superintelligence Labs, MLX 8-bit affine gs=64, F16 scales/biases):
//   - Weightless-normed 8-bit affine embedding (plus raw embedding for DFlash-2)
//   - Centered RMSNorm (1 + w) for pre/post layer norms & standard RMSNorm (w) for final norm
//   - 8-bit affine matvec (T=1), register-batched matmul (T=2..15), FP16 dequant for Metal 4 TensorOps
//   - Weightless FP32 QK-norm + qk_scale_factor + optional NeoX RoPE (local) / NoPE (global)
//   - Ring-buffered SWA (window=2048) & linear global GQA (32 Q / 2 KV, hd=128) + 8-split FlashDecoding
//   - Sigmoid attention gate, SwiGLU MLP, logit output_multiplier + tanh softcap, GPU argmax
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

static inline float mu_bf(ushort h) { return as_type<float>(uint(h) << 16); }

static inline float mu_silu(float x) {
  return x / (1.0f + exp(-x));
}

static inline float mu_sigmoid(float x) {
  return 1.0f / (1.0f + exp(-x));
}

// 8-bit affine (F16 scales/biases, gs=64) embedding + weightless RMSNorm (MuseGlimmerTextNormedEmbedding).
// 128 threads per token (gt.y = token index).
// p: D, n_tok, eps_bits, apply_norm (1 = normed, 0 = raw for DFlash-2)
kernel void mu_emb8_f16(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                        device const half *b [[buffer(2)]], device const uint *ids [[buffer(3)]],
                        device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                        uint2 gt [[thread_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh[4];
  uint D = p[0], n_tok = p[1];
  float eps = as_type<float>(p[2]);
  uint apply_norm = p[3];
  uint tok = gt.y;
  if (tok >= n_tok) return;
  uint row = ids[tok];
  uint gs_n = D >> 6;
  const device uchar *wr = w + ulong(row) * D;
  const device half *sr = s + ulong(row) * gs_n;
  const device half *br = b + ulong(row) * gs_n;
  device float *dst = out + ulong(tok) * D;
  float ss = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    uint g = i >> 6;
    float v = float(wr[i]) * float(sr[g]) + float(br[g]);
    dst[i] = v;
    ss += v * v;
  }
  if (apply_norm == 0u) return;
  ss = simd_sum(ss);
  if (li == 0u) sh[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sh[0] + sh[1] + sh[2] + sh[3];
  float inv = rsqrt(tot / float(D) + eps);
  for (uint i = tid; i < D; i += 128u) {
    dst[i] *= inv;
  }
}

// RMSNorm: 128 threads per token (gt.y = token index).
// centered == 1 -> (1.0 + w) [MuseGlimmerTextCenteredRMSNorm]
// centered == 0 -> w         [MuseGlimmerRMSNorm]
// p: D, eps_bits, centered
kernel void mu_rms(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                   device float *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                   uint2 gt [[thread_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh[4];
  uint D = p[0];
  float eps = as_type<float>(p[1]);
  uint centered = p[2];
  uint tok = gt.y;
  const device float *xr = x + ulong(tok) * D;
  device float *yr = out + ulong(tok) * D;
  float ss = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float v = xr[i];
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (li == 0u) sh[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sh[0] + sh[1] + sh[2] + sh[3];
  float inv = rsqrt(tot / float(D) + eps);
  float bias = centered != 0u ? 1.0f : 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    yr[i] = xr[i] * inv * (bias + mu_bf(w[i]));
  }
}

// RMSNorm writing directly to FP16 `out` (fuses mu_rms + mu_f2h4, eliminating 104 dispatches/step).
// p: D, eps_bits, centered
kernel void mu_rms_h(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                     device half *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                     uint2 gt [[thread_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh[4];
  uint D = p[0];
  float eps = as_type<float>(p[1]);
  uint centered = p[2];
  uint tok = gt.y;
  const device float *xr = x + ulong(tok) * D;
  device half *yr = out + ulong(tok) * D;
  float ss = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float v = xr[i];
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (li == 0u) sh[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sh[0] + sh[1] + sh[2] + sh[3];
  float inv = rsqrt(tot / float(D) + eps);
  float bias = centered != 0u ? 1.0f : 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    yr[i] = half(xr[i] * inv * (bias + mu_bf(w[i])));
  }
}

// Fused post-norm residual add + next pre-norm to FP16:
//   res[t, i] += post_norm_centered(o[t], w_post, post_eps)[i]
//   out_h[t, i] = half(pre_norm_centered(res[t], w_pre, pre_eps)[i])
// Eliminates 104 dispatches + 104 global reads of b_x per verify/prefill step!
// 128 threads per token (gt.y = token index). p: D, post_eps_bits, pre_eps_bits, pre_centered
kernel void mu_post_add_rms_h(device float *res [[buffer(0)]], device const float *o [[buffer(1)]],
                              device const ushort *w_post [[buffer(2)]], device const ushort *w_pre [[buffer(3)]],
                              device half *out_h [[buffer(4)]], constant uint *p [[buffer(30)]],
                              uint2 gt [[thread_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh[4];
  uint D = p[0];
  float post_eps = as_type<float>(p[1]);
  float pre_eps = as_type<float>(p[2]);
  float pre_bias = p[3] != 0u ? 1.0f : 0.0f;
  uint tok = gt.y;
  const device float *orow = o + ulong(tok) * D;
  device float *rrow = res + ulong(tok) * D;
  device half *hrow = out_h + ulong(tok) * D;

  float ss1 = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float v = orow[i];
    ss1 += v * v;
  }
  ss1 = simd_sum(ss1);
  if (li == 0u) sh[sg] = ss1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv1 = rsqrt((sh[0] + sh[1] + sh[2] + sh[3]) / float(D) + post_eps);

  float ss2 = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float nr = rrow[i] + orow[i] * inv1 * (1.0f + mu_bf(w_post[i]));
    rrow[i] = nr;
    ss2 += nr * nr;
  }
  ss2 = simd_sum(ss2);
  if (li == 0u) sh[sg] = ss2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv2 = rsqrt((sh[0] + sh[1] + sh[2] + sh[3]) / float(D) + pre_eps);

  for (uint i = tid; i < D; i += 128u) {
    hrow[i] = half(rrow[i] * inv2 * (pre_bias + mu_bf(w_pre[i])));
  }
}

// Fused Centered RMSNorm + residual add: res[t, i] += rms_centered(x[t], w, eps)[i]
// 128 threads per token (gt.y = token index).
// p: D, eps_bits
kernel void mu_post_norm_add(device float *res [[buffer(0)]], device const float *x [[buffer(1)]],
                             device const ushort *w [[buffer(2)]], constant uint *p [[buffer(30)]],
                             uint2 gt [[thread_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh[4];
  uint D = p[0];
  float eps = as_type<float>(p[1]);
  uint tok = gt.y;
  const device float *xr = x + ulong(tok) * D;
  device float *rr = res + ulong(tok) * D;
  float ss = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float v = xr[i];
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (li == 0u) sh[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sh[0] + sh[1] + sh[2] + sh[3];
  float inv = rsqrt(tot / float(D) + eps);
  for (uint i = tid; i < D; i += 128u) {
    rr[i] += xr[i] * inv * (1.0f + mu_bf(w[i]));
  }
}

// 8-bit affine (F16 scales/biases, gs=64) matvec (T=1): 4 rows per 128-thread TG.
// p: K, N
kernel void mu_lin8_f16(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                        device const half *b [[buffer(2)]], device const float *x [[buffer(3)]],
                        device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                        uint2 gt [[thread_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1];
  uint row = gt.y * 4u + sg;
  if (row >= N) return;
  uint ngrp = K >> 6;
  const device uchar4 *wr4 = (const device uchar4 *)(w + ulong(row) * K);
  const device float4 *x4 = (const device float4 *)x;
  const device half *sr = s + ulong(row) * ngrp;
  const device half *br = b + ulong(row) * ngrp;
  uint half_sg = li >> 4;
  uint lane16 = li & 15u;
  float acc = 0.0f;
  for (uint g = half_sg; g < ngrp; g += 2u) {
    uint idx4 = (g << 4) + lane16;
    uchar4 q = wr4[idx4];
    float4 xv = x4[idx4];
    float sc = float(sr[g]);
    float bi = float(br[g]);
    float dq = float(q.x) * xv.x + float(q.y) * xv.y + float(q.z) * xv.z + float(q.w) * xv.w;
    float sx = xv.x + xv.y + xv.z + xv.w;
    acc += dq * sc + sx * bi;
  }
  acc = simd_sum(acc);
  if (li == 0u) out[row] = acc;
}

// Zero-barrier, 16-byte uint4 register-direct Q8 affine (F16 scales/biases, gs=64)
// x FP16 [n_tok, K] -> FP32 [n_tok, N] for verify batches (2 <= n_tok <= 8).
// 4 rows per 128-thread TG, 1 simdgroup (32 threads) per row, 16 weights/thread/iter (512 cols/iter).
// Zero threadgroup memory, zero barriers, L2-resident half4 activations, 16-byte coalesced weight loads.
// gt.y = row_group (0..(N+3)/4 - 1). p: K, N, n_tok
kernel void mu_lin8_f16_r8(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                           device const half *b [[buffer(2)]], device const half *x [[buffer(3)]],
                           device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                           uint2 gt [[thread_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1], n_tok = p[2];
  uint row = gt.y * 4u + sg;
  if (row >= N) return;
  uint ngrp = K >> 6;
  uint quads = K >> 4; // 16 elements per uint4
  uint k4 = K >> 2;
  const device uint4 *w16 = (const device uint4 *)(w + ulong(row) * K);
  const device half *sr = s + ulong(row) * ngrp;
  const device half *br = b + ulong(row) * ngrp;
  const device half4 *x4 = (const device half4 *)x;

  if (n_tok == 8u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint q = li; q < quads; q += 32u) {
      uint grp = q >> 2;
      half sc = sr[grp], bi = br[grp];
      uint4 v = w16[q];
      uint b4 = q << 2;
      half4 h0 = half4(as_type<uchar4>(v.x)) * sc + bi;
      half4 h1 = half4(as_type<uchar4>(v.y)) * sc + bi;
      half4 h2 = half4(as_type<uchar4>(v.z)) * sc + bi;
      half4 h3 = half4(as_type<uchar4>(v.w)) * sc + bi;
      #define MU_ACC(A, T) { \
        const device half4 *xp = x4 + ulong(T) * k4 + b4; \
        half4 s_ = h0 * xp[0] + h1 * xp[1] + h2 * xp[2] + h3 * xp[3]; \
        A += float(s_.x) + float(s_.y) + float(s_.z) + float(s_.w); \
      }
      MU_ACC(a0, 0u); MU_ACC(a1, 1u); MU_ACC(a2, 2u); MU_ACC(a3, 3u);
      MU_ACC(a4, 4u); MU_ACC(a5, 5u); MU_ACC(a6, 6u); MU_ACC(a7, 7u);
      #undef MU_ACC
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
    if (li == 0u) {
      out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; out[3ul * N + row] = a3;
      out[4ul * N + row] = a4; out[5ul * N + row] = a5; out[6ul * N + row] = a6; out[7ul * N + row] = a7;
    }
    return;
  }

  float acc[12];
  for (uint j = 0u; j < 12u; j++) acc[j] = 0.0f;
  for (uint q = li; q < quads; q += 32u) {
    uint grp = q >> 2;
    half sc = sr[grp], bi = br[grp];
    uint4 v = w16[q];
    uint b4 = q << 2;
    half4 h0 = half4(as_type<uchar4>(v.x)) * sc + bi;
    half4 h1 = half4(as_type<uchar4>(v.y)) * sc + bi;
    half4 h2 = half4(as_type<uchar4>(v.z)) * sc + bi;
    half4 h3 = half4(as_type<uchar4>(v.w)) * sc + bi;
    for (uint j = 0u; j < n_tok; j++) {
      const device half4 *xp = x4 + ulong(j) * k4 + b4;
      half4 s_ = h0 * xp[0] + h1 * xp[1] + h2 * xp[2] + h3 * xp[3];
      acc[j] += float(s_.x) + float(s_.y) + float(s_.z) + float(s_.w);
    }
  }
  for (uint j = 0u; j < n_tok; j++) {
    float val = simd_sum(acc[j]);
    if (li == 0u) out[ulong(j) * N + row] = val;
  }
}

// Fused Q+K+V+Gate zero-barrier register-direct Q8 verify kernel (2 <= n_tok <= 8).
// Eliminates 3 dispatches per layer (156 dispatches/verify).
// gt.y = row_group (0..(2*mq + 2*mkv + 3)/4 - 1). p: K, mq, mkv, n_tok
kernel void mu_qkvg_r8(device const half *x [[buffer(0)]],
                       device const uchar *qw [[buffer(1)]], device const half *qs [[buffer(2)]], device const half *qb [[buffer(3)]],
                       device const uchar *kw [[buffer(4)]], device const half *ks [[buffer(5)]], device const half *kb [[buffer(6)]],
                       device const uchar *vw [[buffer(7)]], device const half *vs [[buffer(8)]], device const half *vb [[buffer(9)]],
                       device const uchar *gw [[buffer(10)]], device const half *gs [[buffer(11)]], device const half *gb [[buffer(12)]],
                       device float *yq [[buffer(13)]], device float *yk [[buffer(14)]],
                       device float *yv [[buffer(15)]], device float *yg [[buffer(16)]],
                       constant uint *p [[buffer(30)]],
                       uint2 gt [[thread_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], mq = p[1], mkv = p[2], n_tok = p[3];
  uint tot = 2u * mq + 2u * mkv;
  uint r = gt.y * 4u + sg;
  if (r >= tot) return;

  const device uchar *w;
  const device half *s;
  const device half *b;
  device float *y;
  uint row, N;
  if (r < mq) {
    w = qw; s = qs; b = qb; y = yq; row = r; N = mq;
  } else if (r < mq + mkv) {
    w = kw; s = ks; b = kb; y = yk; row = r - mq; N = mkv;
  } else if (r < mq + 2u * mkv) {
    w = vw; s = vs; b = vb; y = yv; row = r - mq - mkv; N = mkv;
  } else {
    w = gw; s = gs; b = gb; y = yg; row = r - mq - 2u * mkv; N = mq;
  }

  uint ngrp = K >> 6;
  uint quads = K >> 4;
  uint k4 = K >> 2;
  const device uint4 *w16 = (const device uint4 *)(w + ulong(row) * K);
  const device half *sr = s + ulong(row) * ngrp;
  const device half *br = b + ulong(row) * ngrp;
  const device half4 *x4 = (const device half4 *)x;

  if (n_tok == 8u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint q = li; q < quads; q += 32u) {
      uint grp = q >> 2;
      half sc = sr[grp], bi = br[grp];
      uint4 v = w16[q];
      uint b4 = q << 2;
      half4 h0 = half4(as_type<uchar4>(v.x)) * sc + bi;
      half4 h1 = half4(as_type<uchar4>(v.y)) * sc + bi;
      half4 h2 = half4(as_type<uchar4>(v.z)) * sc + bi;
      half4 h3 = half4(as_type<uchar4>(v.w)) * sc + bi;
      #define MU_QACC(A, T) { \
        const device half4 *xp = x4 + ulong(T) * k4 + b4; \
        half4 s_ = h0 * xp[0] + h1 * xp[1] + h2 * xp[2] + h3 * xp[3]; \
        A += float(s_.x) + float(s_.y) + float(s_.z) + float(s_.w); \
      }
      MU_QACC(a0, 0u); MU_QACC(a1, 1u); MU_QACC(a2, 2u); MU_QACC(a3, 3u);
      MU_QACC(a4, 4u); MU_QACC(a5, 5u); MU_QACC(a6, 6u); MU_QACC(a7, 7u);
      #undef MU_QACC
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
    if (li == 0u) {
      y[row] = a0; y[ulong(N) + row] = a1; y[2ul * N + row] = a2; y[3ul * N + row] = a3;
      y[4ul * N + row] = a4; y[5ul * N + row] = a5; y[6ul * N + row] = a6; y[7ul * N + row] = a7;
    }
    return;
  }

  float acc[12];
  for (uint j = 0u; j < 12u; j++) acc[j] = 0.0f;
  for (uint q = li; q < quads; q += 32u) {
    uint grp = q >> 2;
    half sc = sr[grp], bi = br[grp];
    uint4 v = w16[q];
    uint b4 = q << 2;
    half4 h0 = half4(as_type<uchar4>(v.x)) * sc + bi;
    half4 h1 = half4(as_type<uchar4>(v.y)) * sc + bi;
    half4 h2 = half4(as_type<uchar4>(v.z)) * sc + bi;
    half4 h3 = half4(as_type<uchar4>(v.w)) * sc + bi;
    for (uint j = 0u; j < n_tok; j++) {
      const device half4 *xp = x4 + ulong(j) * k4 + b4;
      half4 s_ = h0 * xp[0] + h1 * xp[1] + h2 * xp[2] + h3 * xp[3];
      acc[j] += float(s_.x) + float(s_.y) + float(s_.z) + float(s_.w);
    }
  }
  for (uint j = 0u; j < n_tok; j++) {
    float val = simd_sum(acc[j]);
    if (li == 0u) y[ulong(j) * N + row] = val;
  }
}

// Fused MLP gate_proj + up_proj + SwiGLU zero-barrier register-direct Q8 verify kernel (2 <= n_tok <= 8).
// Writes directly to FP16 `out` (eliminating b_mu, mu_swiglu, AND mu_f2h4 before mlp_down!).
// gt.y = row_group (0..(N+3)/4 - 1). p: K, N, n_tok
kernel void mu_mlp_swiglu_r8(device const half *x [[buffer(0)]],
                             device const uchar *gw [[buffer(1)]], device const half *gs [[buffer(2)]], device const half *gb [[buffer(3)]],
                             device const uchar *uw [[buffer(4)]], device const half *us [[buffer(5)]], device const half *ub [[buffer(6)]],
                             device half *out [[buffer(7)]], constant uint *p [[buffer(30)]],
                             uint2 gt [[thread_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1], n_tok = p[2];
  uint row = gt.y * 4u + sg;
  if (row >= N) return;
  uint ngrp = K >> 6;
  uint quads = K >> 4;
  uint k4 = K >> 2;
  const device uint4 *gw16 = (const device uint4 *)(gw + ulong(row) * K);
  const device half *gsr = gs + ulong(row) * ngrp;
  const device half *gbr = gb + ulong(row) * ngrp;
  const device uint4 *uw16 = (const device uint4 *)(uw + ulong(row) * K);
  const device half *usr = us + ulong(row) * ngrp;
  const device half *ubr = ub + ulong(row) * ngrp;
  const device half4 *x4 = (const device half4 *)x;

  if (n_tok == 8u) {
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
    for (uint q = li; q < quads; q += 32u) {
      uint grp = q >> 2;
      half gsc = gsr[grp], gbi = gbr[grp];
      half usc = usr[grp], ubi = ubr[grp];
      uint4 gv = gw16[q];
      uint4 uv = uw16[q];
      uint b4 = q << 2;
      half4 gf0 = half4(as_type<uchar4>(gv.x)) * gsc + gbi;
      half4 gf1 = half4(as_type<uchar4>(gv.y)) * gsc + gbi;
      half4 gf2 = half4(as_type<uchar4>(gv.z)) * gsc + gbi;
      half4 gf3 = half4(as_type<uchar4>(gv.w)) * gsc + gbi;
      half4 uf0 = half4(as_type<uchar4>(uv.x)) * usc + ubi;
      half4 uf1 = half4(as_type<uchar4>(uv.y)) * usc + ubi;
      half4 uf2 = half4(as_type<uchar4>(uv.z)) * usc + ubi;
      half4 uf3 = half4(as_type<uchar4>(uv.w)) * usc + ubi;
      #define MU_MACC(GA, UA, T) { \
        const device half4 *xp = x4 + ulong(T) * k4 + b4; \
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
        half4 gs_ = gf0 * x0 + gf1 * x1 + gf2 * x2 + gf3 * x3; \
        half4 us_ = uf0 * x0 + uf1 * x1 + uf2 * x2 + uf3 * x3; \
        GA += float(gs_.x) + float(gs_.y) + float(gs_.z) + float(gs_.w); \
        UA += float(us_.x) + float(us_.y) + float(us_.z) + float(us_.w); \
      }
      MU_MACC(g0, u0, 0u); MU_MACC(g1, u1, 1u); MU_MACC(g2, u2, 2u); MU_MACC(g3, u3, 3u);
      MU_MACC(g4, u4, 4u); MU_MACC(g5, u5, 5u); MU_MACC(g6, u6, 6u); MU_MACC(g7, u7, 7u);
      #undef MU_MACC
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
    g2 = simd_sum(g2); u2 = simd_sum(u2); g3 = simd_sum(g3); u3 = simd_sum(u3);
    g4 = simd_sum(g4); u4 = simd_sum(u4); g5 = simd_sum(g5); u5 = simd_sum(u5);
    g6 = simd_sum(g6); u6 = simd_sum(u6); g7 = simd_sum(g7); u7 = simd_sum(u7);
    if (li == 0u) {
      out[row] = half(mu_silu(g0) * u0);
      out[ulong(N) + row] = half(mu_silu(g1) * u1);
      out[2ul * N + row] = half(mu_silu(g2) * u2);
      out[3ul * N + row] = half(mu_silu(g3) * u3);
      out[4ul * N + row] = half(mu_silu(g4) * u4);
      out[5ul * N + row] = half(mu_silu(g5) * u5);
      out[6ul * N + row] = half(mu_silu(g6) * u6);
      out[7ul * N + row] = half(mu_silu(g7) * u7);
    }
    return;
  }

  float ga[12], ua[12];
  for (uint j = 0u; j < 12u; j++) { ga[j] = 0.0f; ua[j] = 0.0f; }
  for (uint q = li; q < quads; q += 32u) {
    uint grp = q >> 2;
    half gsc = gsr[grp], gbi = gbr[grp];
    half usc = usr[grp], ubi = ubr[grp];
    uint4 gv = gw16[q];
    uint4 uv = uw16[q];
    uint b4 = q << 2;
    half4 gf0 = half4(as_type<uchar4>(gv.x)) * gsc + gbi;
    half4 gf1 = half4(as_type<uchar4>(gv.y)) * gsc + gbi;
    half4 gf2 = half4(as_type<uchar4>(gv.z)) * gsc + gbi;
    half4 gf3 = half4(as_type<uchar4>(gv.w)) * gsc + gbi;
    half4 uf0 = half4(as_type<uchar4>(uv.x)) * usc + ubi;
    half4 uf1 = half4(as_type<uchar4>(uv.y)) * usc + ubi;
    half4 uf2 = half4(as_type<uchar4>(uv.z)) * usc + ubi;
    half4 uf3 = half4(as_type<uchar4>(uv.w)) * usc + ubi;
    for (uint j = 0u; j < n_tok; j++) {
      const device half4 *xp = x4 + ulong(j) * k4 + b4;
      half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      half4 gs_ = gf0 * x0 + gf1 * x1 + gf2 * x2 + gf3 * x3;
      half4 us_ = uf0 * x0 + uf1 * x1 + uf2 * x2 + uf3 * x3;
      ga[j] += float(gs_.x) + float(gs_.y) + float(gs_.z) + float(gs_.w);
      ua[j] += float(us_.x) + float(us_.y) + float(us_.z) + float(us_.w);
    }
  }
  for (uint j = 0u; j < n_tok; j++) {
    float g = simd_sum(ga[j]);
    float u = simd_sum(ua[j]);
    if (li == 0u) out[ulong(j) * N + row] = half(mu_silu(g) * u);
  }
}

// Fused Metal 4 NAX (mpp::tensor_ops::matmul2d) Q8 affine (F16 scales/biases, gs=64)
// x FP16 [n_tok, K] -> FP32 [n_tok, N] using single 8 KB threadgroup tile for high occupancy.
// Zero global FP16 weight buffer, 16-byte uint4 weight loads.
// Grid: gx = 128 * ((N + 63) / 64), gy = (n_tok + T0 - 1) / T0, tg = 128.
// p: n_tok, N, K
template <int T0>
kernel void mu_nax_q8(device half *a [[buffer(0)]], device const uchar *w [[buffer(1)]],
                      device const half *s [[buffer(2)]], device const half *b [[buffer(3)]],
                      device float *c [[buffer(4)]], constant uint *p [[buffer(30)]],
                      uint3 tg [[threadgroup_position_in_grid]],
                      uint lid [[thread_index_in_threadgroup]]) {
  uint n_tok = p[0], N = p[1], K = p[2];
  uint row0 = tg.x * 64u;
  if (row0 >= N) return;
  uint ngrp = K >> 6;

  threadgroup half wt[64 * 64];

  tensor<device half, dextents<int32_t, 2>, tensor_inline> A(a, dextents<int32_t, 2>(K, n_tok));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> B(wt, dextents<int32_t, 2>(64, 64));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(c, dextents<int32_t, 2>(N, n_tok));

  constexpr auto desc = matmul2d_descriptor(T0, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  auto mC = C.slice(row0, tg.y * T0);
  auto a0 = A.slice(0, tg.y * T0);
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(B)>, float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < ct.get_capacity(); ++i) {
    if (ct.is_valid_element(i)) ct[i] = 0.0f;
  }

  uint wr = lid >> 1;
  uint wc = (lid & 1u) << 5;
  uint grow = row0 + wr;
  bool row_ok = grow < N;

  for (uint g = 0u; g < ngrp; g++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half4 *wd = (threadgroup half4 *)(wt + wr * 64u + wc);
    if (row_ok) {
      half sc = s[ulong(grow) * ngrp + g];
      half bi = b[ulong(grow) * ngrp + g];
      const device uint4 *w16 = (const device uint4 *)(w + ulong(grow) * K + (g << 6) + wc);
      uint4 v0 = w16[0];
      uint4 v1 = w16[1];
      wd[0] = half4(as_type<uchar4>(v0.x)) * sc + bi;
      wd[1] = half4(as_type<uchar4>(v0.y)) * sc + bi;
      wd[2] = half4(as_type<uchar4>(v0.z)) * sc + bi;
      wd[3] = half4(as_type<uchar4>(v0.w)) * sc + bi;
      wd[4] = half4(as_type<uchar4>(v1.x)) * sc + bi;
      wd[5] = half4(as_type<uchar4>(v1.y)) * sc + bi;
      wd[6] = half4(as_type<uchar4>(v1.z)) * sc + bi;
      wd[7] = half4(as_type<uchar4>(v1.w)) * sc + bi;
    } else {
      for (uint j = 0u; j < 8u; j++) wd[j] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mA = A.slice(g << 6, tg.y * T0);
    op.run(mA, B, ct);
  }
  ct.store(mC);
}

template [[host_name("mu_nax8")]] kernel void mu_nax_q8<8>(device half *a [[buffer(0)]], device const uchar *w [[buffer(1)]],
                      device const half *s [[buffer(2)]], device const half *b [[buffer(3)]],
                      device float *c [[buffer(4)]], constant uint *p [[buffer(30)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]);
template [[host_name("mu_nax16")]] kernel void mu_nax_q8<16>(device half *a [[buffer(0)]], device const uchar *w [[buffer(1)]],
                      device const half *s [[buffer(2)]], device const half *b [[buffer(3)]],
                      device float *c [[buffer(4)]], constant uint *p [[buffer(30)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]);
template [[host_name("mu_nax32")]] kernel void mu_nax_q8<32>(device half *a [[buffer(0)]], device const uchar *w [[buffer(1)]],
                      device const half *s [[buffer(2)]], device const half *b [[buffer(3)]],
                      device float *c [[buffer(4)]], constant uint *p [[buffer(30)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]);
template [[host_name("mu_nax64")]] kernel void mu_nax_q8<64>(device half *a [[buffer(0)]], device const uchar *w [[buffer(1)]],
                      device const half *s [[buffer(2)]], device const half *b [[buffer(3)]],
                      device float *c [[buffer(4)]], constant uint *p [[buffer(30)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]);

// Fused Q8 affine (F16 scales/biases, gs=64) x FP32 [n_tok, K] -> FP32 [n_tok, N]
// for n_tok <= 8 using hardware simdgroup_matrix (8x8x8 FP16 MMA).
// 128 threads (4 simdgroups) per TG -> 64 output rows (2 8x8 tiles/sg), 8 tokens,
// 1 quant group (64 cols) per tile, 16-byte uint4 weight loads, padded stride=72 (bank-conflict free).
// gt.y = row_block (0..(N+63)/64 - 1). p: K, N, n_tok
kernel void mu_lin8_f16_sg8(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                            device const half *b [[buffer(2)]], device const float *x [[buffer(3)]],
                            device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                            uint2 gt [[thread_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  uint K = p[0], N = p[1], n_tok = p[2];
  uint row0 = gt.y * 64u;
  if (row0 >= N) return;
  uint ngrp = K >> 6;

  // Stride 72 halves = 144 bytes (mod 128 = 16) eliminates shared-memory bank conflicts
  threadgroup half Xs[8 * 72];
  threadgroup half Ws[64 * 72];
  threadgroup float Cs[64 * 8];

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  uint xt = tid >> 4;          // 0..7 (token)
  uint xc = (tid & 15u) << 2;  // 0..60 (4 elems)
  // 2 threads per row -> 64 rows x 2 threads = 128 threads; each thread loads 32 uchars (2 x uint4)
  uint wr = tid >> 1;          // 0..63 (row in tile)
  uint wc = (tid & 1u) << 5;   // 0 or 32 (32 elems)
  uint grow = row0 + wr;
  bool row_ok = grow < N;

  for (uint g = 0u; g < ngrp; g++) {
    // Load Xs[8, 64] into padded [8, 72]
    if (xt < n_tok) {
      float4 xv = *(const device float4 *)(x + ulong(xt) * K + (g << 6) + xc);
      *(threadgroup half4 *)(Xs + xt * 72u + xc) = half4(xv);
    } else {
      *(threadgroup half4 *)(Xs + xt * 72u + xc) = half4(0.0h);
    }

    // Load & dequantize Ws[64, 64] into padded [64, 72] using 16-byte uint4 loads
    threadgroup half4 *wd = (threadgroup half4 *)(Ws + wr * 72u + wc);
    if (row_ok) {
      half sc = s[ulong(grow) * ngrp + g];
      half bi = b[ulong(grow) * ngrp + g];
      const device uint4 *w16 = (const device uint4 *)(w + ulong(grow) * K + (g << 6) + wc);
      uint4 v0 = w16[0];
      uint4 v1 = w16[1];
      wd[0] = half4(as_type<uchar4>(v0.x)) * sc + bi;
      wd[1] = half4(as_type<uchar4>(v0.y)) * sc + bi;
      wd[2] = half4(as_type<uchar4>(v0.z)) * sc + bi;
      wd[3] = half4(as_type<uchar4>(v0.w)) * sc + bi;
      wd[4] = half4(as_type<uchar4>(v1.x)) * sc + bi;
      wd[5] = half4(as_type<uchar4>(v1.y)) * sc + bi;
      wd[6] = half4(as_type<uchar4>(v1.z)) * sc + bi;
      wd[7] = half4(as_type<uchar4>(v1.w)) * sc + bi;
    } else {
      for (uint j = 0u; j < 8u; j++) wd[j] = half4(0.0h);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 hardware 8x8x8 MMAs along K=64, reusing `ma` across 2 weight tiles (16 rows/sg)
    const threadgroup half *w_sg0 = Ws + (sg * 16u) * 72u;
    const threadgroup half *w_sg1 = Ws + (sg * 16u + 8u) * 72u;
    for (uint k = 0u; k < 64u; k += 8u) {
      simdgroup_half8x8 ma, mb0, mb1;
      simdgroup_load(ma, Xs + k, 72, ulong2(0, 0), false);
      simdgroup_load(mb0, w_sg0 + k, 72, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
      simdgroup_load(mb1, w_sg1 + k, 72, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, Cs + (sg * 2u) * 64u, 8, ulong2(0, 0), false);
  simdgroup_store(acc1, Cs + (sg * 2u + 1u) * 64u, 8, ulong2(0, 0), false);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Store 512 elements (64 rows x 8 tokens) with 128 threads (4 elements/thread)
  for (uint idx = tid; idx < 512u; idx += 128u) {
    uint tile = idx >> 6;        // 0..7
    uint rem = idx & 63u;
    uint t_i = rem >> 3;         // 0..7
    uint r_i = tile * 8u + (rem & 7u); // 0..63
    if (t_i < n_tok && row0 + r_i < N) {
      out[ulong(t_i) * N + row0 + r_i] = Cs[idx];
    }
  }
}

// Batched 8-bit affine (F16 scales/biases, gs=64) matmul for verify/small batches (2 <= n_tok <= 16).
// Reads each weight row once and reuses across up to 4 tokens in registers per pass.
// 4 rows per TG, gt.y = row_group (0..(N+3)/4 - 1). p: K, N, n_tok
kernel void mu_lin8_f16_b(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                          device const half *b [[buffer(2)]], device const float *x [[buffer(3)]],
                          device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                          uint2 gt [[thread_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1], n_tok = p[2];
  uint row = gt.y * 4u + sg;
  if (row >= N) return;
  uint ngrp = K >> 6;
  uint k4 = K >> 2;
  const device uchar4 *w4 = (const device uchar4 *)(w + ulong(row) * K);
  const device half *sr = s + ulong(row) * ngrp;
  const device half *br = b + ulong(row) * ngrp;
  const device float4 *x4 = (const device float4 *)x;
  uint g_sub = li >> 4;
  uint lane16 = li & 15u;

  if (n_tok <= 8u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint g = g_sub; g < ngrp; g += 2u) {
      uint idx4 = (g << 4) + lane16;
      uchar4 q = w4[idx4];
      float sc = float(sr[g]), bi = float(br[g]);
      float4 wf = float4(q) * sc + bi;
      a0 += dot(wf, x4[idx4]);
      if (n_tok > 1u) a1 += dot(wf, x4[k4 + idx4]);
      if (n_tok > 2u) a2 += dot(wf, x4[2ul * k4 + idx4]);
      if (n_tok > 3u) a3 += dot(wf, x4[3ul * k4 + idx4]);
      if (n_tok > 4u) a4 += dot(wf, x4[4ul * k4 + idx4]);
      if (n_tok > 5u) a5 += dot(wf, x4[5ul * k4 + idx4]);
      if (n_tok > 6u) a6 += dot(wf, x4[6ul * k4 + idx4]);
      if (n_tok > 7u) a7 += dot(wf, x4[7ul * k4 + idx4]);
    }
    a0 = simd_sum(a0);
    if (n_tok > 1u) a1 = simd_sum(a1);
    if (n_tok > 2u) a2 = simd_sum(a2);
    if (n_tok > 3u) a3 = simd_sum(a3);
    if (n_tok > 4u) a4 = simd_sum(a4);
    if (n_tok > 5u) a5 = simd_sum(a5);
    if (n_tok > 6u) a6 = simd_sum(a6);
    if (n_tok > 7u) a7 = simd_sum(a7);
    if (li == 0u) {
      out[row] = a0;
      if (n_tok > 1u) out[ulong(N) + row] = a1;
      if (n_tok > 2u) out[2ul * N + row] = a2;
      if (n_tok > 3u) out[3ul * N + row] = a3;
      if (n_tok > 4u) out[4ul * N + row] = a4;
      if (n_tok > 5u) out[5ul * N + row] = a5;
      if (n_tok > 6u) out[6ul * N + row] = a6;
      if (n_tok > 7u) out[7ul * N + row] = a7;
    }
    return;
  }

  for (uint t0 = 0u; t0 < n_tok; t0 += 4u) {
    uint rem = n_tok - t0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint g = g_sub; g < ngrp; g += 2u) {
      uint idx4 = (g << 4) + lane16;
      uchar4 q = w4[idx4];
      float sc = float(sr[g]), bi = float(br[g]);
      float4 wf = float4(q) * sc + bi;
      a0 += dot(wf, x4[ulong(t0) * k4 + idx4]);
      if (rem > 1u) a1 += dot(wf, x4[ulong(t0 + 1u) * k4 + idx4]);
      if (rem > 2u) a2 += dot(wf, x4[ulong(t0 + 2u) * k4 + idx4]);
      if (rem > 3u) a3 += dot(wf, x4[ulong(t0 + 3u) * k4 + idx4]);
    }
    a0 = simd_sum(a0);
    if (rem > 1u) a1 = simd_sum(a1);
    if (rem > 2u) a2 = simd_sum(a2);
    if (rem > 3u) a3 = simd_sum(a3);
    if (li == 0u) {
      out[ulong(t0) * N + row] = a0;
      if (rem > 1u) out[ulong(t0 + 1u) * N + row] = a1;
      if (rem > 2u) out[ulong(t0 + 2u) * N + row] = a2;
      if (rem > 3u) out[ulong(t0 + 3u) * N + row] = a3;
    }
  }
}

// Dequantize 8-bit affine (F16 scales/biases, gs=64) -> FP16 [N, K] for Metal 4 TensorOps qwmmhh.
// 1 thread processes 4 elements. p: K, N
kernel void mu_deq8_f16_h(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                          device const half *b [[buffer(2)]], device half4 *out [[buffer(3)]],
                          constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint K = p[0], N = p[1];
  uint total4 = (N * K) >> 2;
  if (t >= total4) return;
  uint idx = t << 2;
  uint row = idx / K, col = idx % K;
  uint ngrp = K >> 6;
  uint g = col >> 6;
  float sc = float(s[ulong(row) * ngrp + g]);
  float bi = float(b[ulong(row) * ngrp + g]);
  const device uchar *wp = w + idx;
  out[t] = half4(float(wp[0]) * sc + bi, float(wp[1]) * sc + bi,
                 float(wp[2]) * sc + bi, float(wp[3]) * sc + bi);
}

// Convert float4 -> half4 for Metal 4 TensorOps GEMM. p: n_vec4
kernel void mu_f2h4(device const float4 *src [[buffer(0)]], device half4 *dst [[buffer(1)]],
                    constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  if (t < p[0]) dst[t] = half4(src[t]);
}

// QK weightless RMSNorm + qk_scale_factor (on Q) + optional NeoX RoPE + KV FP16 cache write.
// 1 simdgroup (32 threads) per (tok, head_idx) where head_idx in 0..(n_heads + 2*n_kv - 1):
//   0..n_heads-1            : Q head -> RMSNorm * qk_scale + optional RoPE (in-place on q)
//   n_heads..n_heads+n_kv-1 : K head -> RMSNorm + optional RoPE -> write half to k16[slot]
//   n_heads+n_kv..end       : V head -> write half to v16[slot]
// p: n_heads, n_kv, head_dim, pos0, eps_bits, qk_scale_bits, theta_bits, ring_cap (0 = linear)
kernel void mu_qkv_prep(device float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                        device const float *v [[buffer(2)]], device half *k16 [[buffer(3)]],
                        device half *v16 [[buffer(4)]], constant uint *p [[buffer(30)]],
                        uint2 gt [[thread_position_in_grid]],
                        uint li [[thread_index_in_simdgroup]]) {
  uint n_heads = p[0], n_kv = p[1], hd = p[2], pos0 = p[3];
  float eps = as_type<float>(p[4]);
  float qk_scale = as_type<float>(p[5]);
  float theta = as_type<float>(p[6]);
  uint ring_cap = p[7];
  uint total_h = n_heads + 2u * n_kv;
  uint tok = gt.y / total_h;
  uint h = gt.y % total_h;
  uint pos = pos0 + tok;
  uint slot = ring_cap > 0u ? (pos % ring_cap) : pos;
  uint half_hd = hd >> 1;

  if (h < n_heads) {
    device float *qp = q + (ulong(tok) * n_heads + h) * hd;
    float ss = 0.0f;
    for (uint i = li; i < hd; i += 32u) {
      float val = qp[i];
      ss += val * val;
    }
    ss = simd_sum(ss);
    float sc = rsqrt(ss / float(hd) + eps) * qk_scale;
    if (theta > 0.0f) {
      for (uint i = li; i < half_hd; i += 32u) {
        float x0 = qp[i] * sc;
        float x1 = qp[i + half_hd] * sc;
        float inv_f = pow(theta, -float(2u * i) / float(hd));
        float ang = float(pos) * inv_f;
        float c = cos(ang), s_ = sin(ang);
        qp[i] = x0 * c - x1 * s_;
        qp[i + half_hd] = x1 * c + x0 * s_;
      }
    } else {
      for (uint i = li; i < hd; i += 32u) {
        qp[i] *= sc;
      }
    }
  } else if (h < n_heads + n_kv) {
    uint kh = h - n_heads;
    const device float *kp = k + (ulong(tok) * n_kv + kh) * hd;
    device half *kd = k16 + (ulong(slot) * n_kv + kh) * hd;
    float ss = 0.0f;
    for (uint i = li; i < hd; i += 32u) {
      float val = kp[i];
      ss += val * val;
    }
    ss = simd_sum(ss);
    float sc = rsqrt(ss / float(hd) + eps);
    if (theta > 0.0f) {
      for (uint i = li; i < half_hd; i += 32u) {
        float x0 = kp[i] * sc;
        float x1 = kp[i + half_hd] * sc;
        float inv_f = pow(theta, -float(2u * i) / float(hd));
        float ang = float(pos) * inv_f;
        float c = cos(ang), s_ = sin(ang);
        kd[i] = half(x0 * c - x1 * s_);
        kd[i + half_hd] = half(x1 * c + x0 * s_);
      }
    } else {
      for (uint i = li; i < hd; i += 32u) {
        kd[i] = half(kp[i] * sc);
      }
    }
  } else {
    uint vh = h - n_heads - n_kv;
    const device float *vp = v + (ulong(tok) * n_kv + vh) * hd;
    device half *vd = v16 + (ulong(slot) * n_kv + vh) * hd;
    for (uint i = li; i < hd; i += 32u) {
      vd[i] = half(vp[i]);
    }
  }
}

// Tree-masked QK-norm + qk_scale + optional NeoX RoPE + KV FP16 write for speculative tree verify (n_tok <= 8).
// Uses `tree_pos[tok]` (depth offset 0..7) for RoPE position `pos0 + tree_pos[tok]`,
// and writes KV to temporary tree slot `(pos0 + tok) % ring_cap` (or `pos0 + tok` if linear).
// p: n_heads, n_kv, head_dim, pos0, eps_bits, qk_scale_bits, theta_bits, ring_cap
kernel void mu_qkv_prep_tree(device float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                             device const float *v [[buffer(2)]], device half *k16 [[buffer(3)]],
                             device half *v16 [[buffer(4)]], device const uint *tree_pos [[buffer(5)]],
                             constant uint *p [[buffer(30)]],
                             uint2 gt [[thread_position_in_grid]],
                             uint li [[thread_index_in_simdgroup]]) {
  uint n_heads = p[0], n_kv = p[1], hd = p[2], pos0 = p[3];
  float eps = as_type<float>(p[4]);
  float qk_scale = as_type<float>(p[5]);
  float theta = as_type<float>(p[6]);
  uint ring_cap = p[7];
  uint total_h = n_heads + 2u * n_kv;
  uint tok = gt.y / total_h;
  uint h = gt.y % total_h;
  uint rope_pos = pos0 + tree_pos[tok];
  uint kv_pos = pos0 + tok;
  uint slot = ring_cap > 0u ? (kv_pos % ring_cap) : kv_pos;
  uint half_hd = hd >> 1;

  if (h < n_heads) {
    device float *qp = q + (ulong(tok) * n_heads + h) * hd;
    float ss = 0.0f;
    for (uint i = li; i < hd; i += 32u) { float val = qp[i]; ss += val * val; }
    ss = simd_sum(ss);
    float sc = rsqrt(ss / float(hd) + eps) * qk_scale;
    if (theta > 0.0f) {
      for (uint i = li; i < half_hd; i += 32u) {
        float x0 = qp[i] * sc, x1 = qp[i + half_hd] * sc;
        float ang = float(rope_pos) * pow(theta, -float(2u * i) / float(hd));
        float c = cos(ang), s_ = sin(ang);
        qp[i] = x0 * c - x1 * s_;
        qp[i + half_hd] = x1 * c + x0 * s_;
      }
    } else {
      for (uint i = li; i < hd; i += 32u) qp[i] *= sc;
    }
  } else if (h < n_heads + n_kv) {
    uint kh = h - n_heads;
    const device float *kp = k + (ulong(tok) * n_kv + kh) * hd;
    device half *kd = k16 + (ulong(slot) * n_kv + kh) * hd;
    float ss = 0.0f;
    for (uint i = li; i < hd; i += 32u) { float val = kp[i]; ss += val * val; }
    ss = simd_sum(ss);
    float sc = rsqrt(ss / float(hd) + eps);
    if (theta > 0.0f) {
      for (uint i = li; i < half_hd; i += 32u) {
        float x0 = kp[i] * sc, x1 = kp[i + half_hd] * sc;
        float ang = float(rope_pos) * pow(theta, -float(2u * i) / float(hd));
        float c = cos(ang), s_ = sin(ang);
        kd[i] = half(x0 * c - x1 * s_);
        kd[i + half_hd] = half(x1 * c + x0 * s_);
      }
    } else {
      for (uint i = li; i < hd; i += 32u) kd[i] = half(kp[i] * sc);
    }
  } else {
    uint vh = h - n_heads - n_kv;
    const device float *vp = v + (ulong(tok) * n_kv + vh) * hd;
    device half *vd = v16 + (ulong(slot) * n_kv + vh) * hd;
    for (uint i = li; i < hd; i += 32u) vd[i] = half(vp[i]);
  }
}

// Tree-masked GQA attention for speculative tree verify (n_tok <= 8):
// Attends to history [j0 .. pos0-1] and to tree nodes j in 0..n_tok-1 where (tree_mask[tok] >> j) & 1.
// p: n_heads, n_kv, head_dim, pos0, scale_bits, window, ring_cap, n_tok
kernel void mu_attend_tree(device const float *q [[buffer(0)]], device const half *k16 [[buffer(1)]],
                           device const half *v16 [[buffer(2)]], device float *out [[buffer(3)]],
                           device const uint *tree_pos [[buffer(4)]], device const uint *tree_mask [[buffer(5)]],
                           constant uint *p [[buffer(30)]],
                           uint2 gt [[thread_position_in_grid]],
                           uint li [[thread_index_in_simdgroup]]) {
  uint n_heads = p[0], n_kv = p[1], hd = p[2], pos0 = p[3];
  float scale = as_type<float>(p[4]);
  uint window = p[5], ring_cap = p[6], n_tok = p[7];
  uint tok = gt.y / n_heads;
  uint head = gt.y % n_heads;
  uint kv_h = head / (n_heads / n_kv);
  uint rope_pos = pos0 + tree_pos[tok];
  uint mask = tree_mask[tok];
  uint j0 = (window > 0u && rope_pos + 1u > window) ? (rope_pos + 1u - window) : 0u;
  const device float *qp = q + (ulong(tok) * n_heads + head) * hd;
  device float *op = out + (ulong(tok) * n_heads + head) * hd;

  float q0 = qp[li], q1 = qp[li + 32u], q2 = qp[li + 64u], q3 = qp[li + 96u];
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m = -INFINITY, l = 0.0f;

  // 1. Committed prefix [j0 .. pos0-1]
  for (uint j = j0; j < pos0; j++) {
    uint slot = ring_cap > 0u ? (j % ring_cap) : j;
    const device half *kp = k16 + (ulong(slot) * n_kv + kv_h) * hd;
    const device half *vp = v16 + (ulong(slot) * n_kv + kv_h) * hd;
    float s = q0 * float(kp[li]) + q1 * float(kp[li + 32u]) +
              q2 * float(kp[li + 64u]) + q3 * float(kp[li + 96u]);
    s = simd_sum(s) * scale;
    float mn = max(m, s);
    float ef = exp(m - mn);
    float ew = exp(s - mn);
    o0 = o0 * ef + ew * float(vp[li]);
    o1 = o1 * ef + ew * float(vp[li + 32u]);
    o2 = o2 * ef + ew * float(vp[li + 64u]);
    o3 = o3 * ef + ew * float(vp[li + 96u]);
    l = l * ef + ew;
    m = mn;
  }

  // 2. Active tree ancestors in [0 .. n_tok-1]
  for (uint j = 0u; j < n_tok; j++) {
    if (((mask >> j) & 1u) == 0u) continue;
    uint kv_pos = pos0 + j;
    uint slot = ring_cap > 0u ? (kv_pos % ring_cap) : kv_pos;
    const device half *kp = k16 + (ulong(slot) * n_kv + kv_h) * hd;
    const device half *vp = v16 + (ulong(slot) * n_kv + kv_h) * hd;
    float s = q0 * float(kp[li]) + q1 * float(kp[li + 32u]) +
              q2 * float(kp[li + 64u]) + q3 * float(kp[li + 96u]);
    s = simd_sum(s) * scale;
    float mn = max(m, s);
    float ef = exp(m - mn);
    float ew = exp(s - mn);
    o0 = o0 * ef + ew * float(vp[li]);
    o1 = o1 * ef + ew * float(vp[li + 32u]);
    o2 = o2 * ef + ew * float(vp[li + 64u]);
    o3 = o3 * ef + ew * float(vp[li + 96u]);
    l = l * ef + ew;
    m = mn;
  }

  float inv = l > 0.0f ? (1.0f / l) : 0.0f;
  op[li] = o0 * inv;
  op[li + 32u] = o1 * inv;
  op[li + 64u] = o2 * inv;
  op[li + 96u] = o3 * inv;
}

// Compact winning tree branch KV entries in-place: for i in 0..kept-1 (in ascending order,
// since win_nodes[i] >= i always holds for topological tree order!):
//   k16[slot(pos0 + i)] = k16[slot(pos0 + win_nodes[i])]
//   v16[slot(pos0 + i)] = v16[slot(pos0 + win_nodes[i])]
// 1 thread per element of kv_dim (256 threads). p: kv_dim, pos0, kept, ring_cap
kernel void mu_kv_compact(device half *k16 [[buffer(0)]], device half *v16 [[buffer(1)]],
                          device const uint *win_nodes [[buffer(2)]],
                          constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint kv_dim = p[0], pos0 = p[1], kept = p[2], ring_cap = p[3];
  if (t >= kv_dim) return;
  for (uint i = 0u; i < kept; i++) {
    uint src_n = win_nodes[i];
    if (src_n == i) continue;
    uint dst_slot = ring_cap > 0u ? ((pos0 + i) % ring_cap) : (pos0 + i);
    uint src_slot = ring_cap > 0u ? ((pos0 + src_n) % ring_cap) : (pos0 + src_n);
    k16[ulong(dst_slot) * kv_dim + t] = k16[ulong(src_slot) * kv_dim + t];
    v16[ulong(dst_slot) * kv_dim + t] = v16[ulong(src_slot) * kv_dim + t];
  }
}

// Compact winning tree branch DFlash-2 taps in-place:
//   taps[i * tap_dim + t] = taps[win_nodes[i] * tap_dim + t]
// p: tap_dim, kept
kernel void mu_taps_compact(device float *taps [[buffer(0)]], device const uint *win_nodes [[buffer(1)]],
                            constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint tap_dim = p[0], kept = p[1];
  if (t >= tap_dim) return;
  for (uint i = 0u; i < kept; i++) {
    uint src_n = win_nodes[i];
    if (src_n == i) continue;
    taps[ulong(i) * tap_dim + t] = taps[ulong(src_n) * tap_dim + t];
  }
}

// Causal GQA attention (supports both linear global and ring-buffered SWA).
// 1 simdgroup (32 threads) per (tok, head). gt.y = tok * n_heads + head.
// p: n_heads, n_kv, head_dim, pos0, scale_bits, window (0 = full), ring_cap (0 = linear)
kernel void mu_attend(device const float *q [[buffer(0)]], device const half *k16 [[buffer(1)]],
                      device const half *v16 [[buffer(2)]], device float *out [[buffer(3)]],
                      constant uint *p [[buffer(30)]],
                      uint2 gt [[thread_position_in_grid]],
                      uint li [[thread_index_in_simdgroup]]) {
  uint n_heads = p[0], n_kv = p[1], hd = p[2], pos0 = p[3];
  float scale = as_type<float>(p[4]);
  uint window = p[5], ring_cap = p[6];
  uint tok = gt.y / n_heads;
  uint head = gt.y % n_heads;
  uint kv_h = head / (n_heads / n_kv);
  uint pos = pos0 + tok;
  uint j0 = (window > 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
  const device float *qp = q + (ulong(tok) * n_heads + head) * hd;
  device float *op = out + (ulong(tok) * n_heads + head) * hd;

  // head_dim = 128 -> 4 floats per thread in a 32-thread simdgroup
  float q0 = qp[li], q1 = qp[li + 32u], q2 = qp[li + 64u], q3 = qp[li + 96u];
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m = -INFINITY, l = 0.0f;
  for (uint j = j0; j <= pos; j++) {
    uint slot = ring_cap > 0u ? (j % ring_cap) : j;
    const device half *kp = k16 + (ulong(slot) * n_kv + kv_h) * hd;
    const device half *vp = v16 + (ulong(slot) * n_kv + kv_h) * hd;
    float s = q0 * float(kp[li]) + q1 * float(kp[li + 32u]) +
              q2 * float(kp[li + 64u]) + q3 * float(kp[li + 96u]);
    s = simd_sum(s) * scale;
    float mn = max(m, s);
    float ef = exp(m - mn);
    float ew = exp(s - mn);
    o0 = o0 * ef + ew * float(vp[li]);
    o1 = o1 * ef + ew * float(vp[li + 32u]);
    o2 = o2 * ef + ew * float(vp[li + 64u]);
    o3 = o3 * ef + ew * float(vp[li + 96u]);
    l = l * ef + ew;
    m = mn;
  }
  float inv = l > 0.0f ? (1.0f / l) : 0.0f;
  op[li] = o0 * inv;
  op[li + 32u] = o1 * inv;
  op[li + 64u] = o2 * inv;
  op[li + 96u] = o3 * inv;
}

// 8-split FlashDecoding GQA attention for T=1 decode at long context.
// gt.y = head * n_splits + sp (32 threads per simdgroup).
// p: n_heads, n_kv, head_dim, pos, scale_bits, window, ring_cap, n_splits
kernel void mu_attend_split(device const float *q [[buffer(0)]], device const half *k16 [[buffer(1)]],
                            device const half *v16 [[buffer(2)]], device float *part_o [[buffer(3)]],
                            device float *part_ml [[buffer(4)]], constant uint *p [[buffer(30)]],
                            uint2 gt [[thread_position_in_grid]],
                            uint li [[thread_index_in_simdgroup]]) {
  uint n_heads = p[0], n_kv = p[1], hd = p[2], pos = p[3];
  float scale = as_type<float>(p[4]);
  uint window = p[5], ring_cap = p[6], n_splits = p[7];
  uint head = gt.y / n_splits;
  uint sp = gt.y % n_splits;
  uint kv_h = head / (n_heads / n_kv);
  uint j_start = (window > 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
  uint total = pos + 1u - j_start;
  uint chunk = (total + n_splits - 1u) / n_splits;
  uint j0 = j_start + sp * chunk;
  uint j1 = min(pos + 1u, j0 + chunk);

  const device float *qp = q + ulong(head) * hd;
  float q0 = qp[li], q1 = qp[li + 32u], q2 = qp[li + 64u], q3 = qp[li + 96u];
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m = -INFINITY, l = 0.0f;
  for (uint j = j0; j < j1; j++) {
    uint slot = ring_cap > 0u ? (j % ring_cap) : j;
    const device half *kp = k16 + (ulong(slot) * n_kv + kv_h) * hd;
    const device half *vp = v16 + (ulong(slot) * n_kv + kv_h) * hd;
    float s = q0 * float(kp[li]) + q1 * float(kp[li + 32u]) +
              q2 * float(kp[li + 64u]) + q3 * float(kp[li + 96u]);
    s = simd_sum(s) * scale;
    float mn = max(m, s);
    float ef = exp(m - mn);
    float ew = exp(s - mn);
    o0 = o0 * ef + ew * float(vp[li]);
    o1 = o1 * ef + ew * float(vp[li + 32u]);
    o2 = o2 * ef + ew * float(vp[li + 64u]);
    o3 = o3 * ef + ew * float(vp[li + 96u]);
    l = l * ef + ew;
    m = mn;
  }
  device float *po = part_o + (ulong(head) * n_splits + sp) * hd;
  po[li] = o0; po[li + 32u] = o1; po[li + 64u] = o2; po[li + 96u] = o3;
  if (li == 0u) {
    device float *pml = part_ml + (ulong(head) * n_splits + sp) * 2u;
    pml[0] = m;
    pml[1] = l;
  }
}

// Combine FlashDecoding splits: 1 thread per (head, d). p: n_heads, head_dim, n_splits
kernel void mu_attend_combine(device const float *part_o [[buffer(0)]],
                              device const float *part_ml [[buffer(1)]],
                              device float *out [[buffer(2)]],
                              constant uint *p [[buffer(30)]],
                              uint t [[thread_position_in_grid]]) {
  uint n_heads = p[0], hd = p[1], n_splits = p[2];
  if (t >= n_heads * hd) return;
  uint head = t / hd;
  uint d = t % hd;
  float gm = -INFINITY;
  for (uint sp = 0u; sp < n_splits; sp++) {
    float ms = part_ml[(ulong(head) * n_splits + sp) * 2u];
    gm = max(gm, ms);
  }
  float gl = 0.0f, acc = 0.0f;
  for (uint sp = 0u; sp < n_splits; sp++) {
    float ms = part_ml[(ulong(head) * n_splits + sp) * 2u];
    float ls = part_ml[(ulong(head) * n_splits + sp) * 2u + 1u];
    if (ls > 0.0f) {
      float f = exp(ms - gm);
      gl += ls * f;
      acc += part_o[(ulong(head) * n_splits + sp) * hd + d] * f;
    }
  }
  out[ulong(head) * hd + d] = gl > 0.0f ? (acc / gl) : 0.0f;
}

// Elementwise sigmoid gate writing directly to FP16 `out_h`: out_h[i] = half(att[i] * sigmoid(gate[i])).
kernel void mu_sigmoid_mul_h(device const float *att [[buffer(0)]], device const float *gate [[buffer(1)]],
                             device half *out_h [[buffer(2)]], constant uint *p [[buffer(30)]],
                             uint t [[thread_position_in_grid]]) {
  if (t < p[0]) out_h[t] = half(att[t] * mu_sigmoid(gate[t]));
}

// Elementwise sigmoid gate: out[i] = out[i] * sigmoid(gate[i]). p: total
kernel void mu_sigmoid_mul(device float *out [[buffer(0)]], device const float *gate [[buffer(1)]],
                           constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  if (t < p[0]) out[t] = out[t] * mu_sigmoid(gate[t]);
}

// SwiGLU: out[i] = silu(gate[i]) * up[i]. p: total
kernel void mu_swiglu(device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
                      device float *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                      uint t [[thread_position_in_grid]]) {
  if (t < p[0]) out[t] = mu_silu(gate[t]) * up[t];
}

// Final logit scaling + tanh softcapping: cap * tanh(x * mult / cap). p: total, mult_bits, cap_bits
kernel void mu_softcap(device float *logits [[buffer(0)]], constant uint *p [[buffer(30)]],
                       uint t [[thread_position_in_grid]]) {
  if (t >= p[0]) return;
  float mult = as_type<float>(p[1]);
  float cap = as_type<float>(p[2]);
  logits[t] = cap * tanh((logits[t] * mult) / cap);
}

// GPU argmax pass 1: 64 TGs of 256 threads over row `row_idx` of logits [*, V].
// p: V, row_idx
kernel void mu_argp_row(device const float *logits [[buffer(0)]], device float *part [[buffer(1)]],
                        constant uint *p [[buffer(30)]],
                        uint2 gid2 [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sm[8];
  threadgroup uint si[8];
  uint gid = gid2.y;
  uint V = p[0], row_idx = p[1];
  const device float *row = logits + ulong(row_idx) * V;
  float best = -INFINITY;
  uint best_i = 0u;
  uint stride = 64u * 256u;
  for (uint i = gid * 256u + tid; i < V; i += stride) {
    float v = row[i];
    if (v > best) { best = v; best_i = i; }
  }
  for (uint off = 16u; off > 0u; off >>= 1) {
    float ov = simd_shuffle_down(best, off);
    uint oi = simd_shuffle_down(best_i, off);
    if (ov > best) { best = ov; best_i = oi; }
  }
  if (li == 0u) { sm[sg] = best; si[sg] = best_i; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float bv = li < 8u ? sm[li] : -INFINITY;
    uint bi = li < 8u ? si[li] : 0u;
    for (uint off = 4u; off > 0u; off >>= 1) {
      float ov = simd_shuffle_down(bv, off);
      uint oi = simd_shuffle_down(bi, off);
      if (ov > bv) { bv = ov; bi = oi; }
    }
    if (li == 0u) {
      part[gid * 2u] = bv;
      part[gid * 2u + 1u] = as_type<float>(bi);
    }
  }
}

// GPU argmax pass 2: reduce 64 partials -> out_ids[out_idx]. p: out_idx
kernel void mu_argr_at(device const float *part [[buffer(0)]], device uint *out_ids [[buffer(1)]],
                       constant uint *p [[buffer(30)]], uint li [[thread_index_in_simdgroup]]) {
  float b0 = part[li * 2u];
  uint i0 = as_type<uint>(part[li * 2u + 1u]);
  float b1 = part[(li + 32u) * 2u];
  uint i1 = as_type<uint>(part[(li + 32u) * 2u + 1u]);
  if (b1 > b0) { b0 = b1; i0 = i1; }
  for (uint off = 16u; off > 0u; off >>= 1) {
    float ov = simd_shuffle_down(b0, off);
    uint oi = simd_shuffle_down(i0, off);
    if (ov > b0) { b0 = ov; i0 = oi; }
  }
  if (li == 0u) out_ids[p[0]] = i0;
}

// Copy tapped hidden state [T, D] into taps buffer at slot tap_i of n_taps:
// taps[tok * (n_taps * D) + tap_i * D + d] = src[tok * D + d].
// p: D, n_tok, tap_i, n_taps
kernel void mu_copy_tap(device const float *src [[buffer(0)]], device float *taps [[buffer(1)]],
                        constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint D = p[0], n_tok = p[1], tap_i = p[2], n_taps = p[3];
  if (t >= n_tok * D) return;
  uint tok = t / D, d = t % D;
  taps[ulong(tok) * n_taps * D + ulong(tap_i) * D + d] = src[t];
}

// Shortlist 8-bit affine (F16 scales/biases, gs=64) lm_head matmul + Muse softcap for DFlash-2
// Zero-barrier 16-byte uint4 register-direct kernel (handles d1 = 1..15 in chunks of 8, 4 rows/TG).
// Grid: gx = ((n_rows + 3) / 4) * 128, gy = (d1 + 7) / 8, tg = 128.
// p: d1, n_rows, K, use_list, mult_bits, cap_bits
kernel void mu_head_sl_f16(device const float *x [[buffer(0)]],
                           device const uchar *w [[buffer(1)]],
                           device const half *s [[buffer(2)]],
                           device const half *b [[buffer(3)]],
                           device const uint *shortlist [[buffer(4)]],
                           device float *logits [[buffer(5)]],
                           constant uint *p [[buffer(30)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint li [[thread_index_in_simdgroup]]) {
  uint d1 = p[0], n_rows = p[1], K = p[2], use_list = p[3];
  float mult = as_type<float>(p[4]);
  float cap = as_type<float>(p[5]);
  uint out_row = tg.x * 4u + sg;
  uint t_off = tg.y * 8u;
  if (out_row >= n_rows || t_off >= d1) return;
  uint nt = min(8u, d1 - t_off);
  uint v_row = use_list != 0u ? shortlist[out_row] : out_row;
  uint ngrp = K >> 6;
  uint quads = K >> 4;
  uint k4 = K >> 2;
  const device uint4 *w16 = (const device uint4 *)(w + ulong(v_row) * K);
  const device half *sr = s + ulong(v_row) * ngrp;
  const device half *br = b + ulong(v_row) * ngrp;
  const device float4 *x4 = (const device float4 *)x;

  if (nt == 7u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f;
    for (uint q = li; q < quads; q += 32u) {
      uint grp = q >> 2;
      half sc = sr[grp], bi = br[grp];
      uint4 v = w16[q];
      uint b4 = q << 2;
      half4 h0 = half4(as_type<uchar4>(v.x)) * sc + bi;
      half4 h1 = half4(as_type<uchar4>(v.y)) * sc + bi;
      half4 h2 = half4(as_type<uchar4>(v.z)) * sc + bi;
      half4 h3 = half4(as_type<uchar4>(v.w)) * sc + bi;
      #define MU_SL7(A, T) { \
        const device float4 *xp = x4 + ulong(t_off + T) * k4 + b4; \
        half4 s_ = h0 * half4(xp[0]) + h1 * half4(xp[1]) + h2 * half4(xp[2]) + h3 * half4(xp[3]); \
        A += float(s_.x) + float(s_.y) + float(s_.z) + float(s_.w); \
      }
      MU_SL7(a0, 0u); MU_SL7(a1, 1u); MU_SL7(a2, 2u); MU_SL7(a3, 3u);
      MU_SL7(a4, 4u); MU_SL7(a5, 5u); MU_SL7(a6, 6u);
      #undef MU_SL7
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6);
    if (li == 0u) {
      logits[ulong(t_off + 0u) * n_rows + out_row] = cap * tanh((a0 * mult) / cap);
      logits[ulong(t_off + 1u) * n_rows + out_row] = cap * tanh((a1 * mult) / cap);
      logits[ulong(t_off + 2u) * n_rows + out_row] = cap * tanh((a2 * mult) / cap);
      logits[ulong(t_off + 3u) * n_rows + out_row] = cap * tanh((a3 * mult) / cap);
      logits[ulong(t_off + 4u) * n_rows + out_row] = cap * tanh((a4 * mult) / cap);
      logits[ulong(t_off + 5u) * n_rows + out_row] = cap * tanh((a5 * mult) / cap);
      logits[ulong(t_off + 6u) * n_rows + out_row] = cap * tanh((a6 * mult) / cap);
    }
    return;
  }

  float acc[8];
  for (uint j = 0u; j < 8u; j++) acc[j] = 0.0f;
  for (uint q = li; q < quads; q += 32u) {
    uint grp = q >> 2;
    half sc = sr[grp], bi = br[grp];
    uint4 v = w16[q];
    uint b4 = q << 2;
    half4 h0 = half4(as_type<uchar4>(v.x)) * sc + bi;
    half4 h1 = half4(as_type<uchar4>(v.y)) * sc + bi;
    half4 h2 = half4(as_type<uchar4>(v.z)) * sc + bi;
    half4 h3 = half4(as_type<uchar4>(v.w)) * sc + bi;
    for (uint j = 0u; j < nt; j++) {
      const device float4 *xp = x4 + ulong(t_off + j) * k4 + b4;
      half4 s_ = h0 * half4(xp[0]) + h1 * half4(xp[1]) + h2 * half4(xp[2]) + h3 * half4(xp[3]);
      acc[j] += float(s_.x) + float(s_.y) + float(s_.z) + float(s_.w);
    }
  }
  for (uint j = 0u; j < nt; j++) {
    float val = simd_sum(acc[j]);
    if (li == 0u) logits[ulong(t_off + j) * n_rows + out_row] = cap * tanh((val * mult) / cap);
  }
}

// ---- 2-Row/Simdgroup (8 rows/TG) Q8 & MLX 4-bit Affine (gs=64) Kernels ----

// 8-bit affine (F16 scales/biases, gs=64) matvec (T=1): 2 rows per SG (8 rows/TG),
// halving x reads and TG count across all 52 dense layers.
// gt.y = row_group (0..(N+7)/8 - 1). p: K, N
kernel void mu_lin8_f16_b2(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                           device const half *b [[buffer(2)]], device const float *x [[buffer(3)]],
                           device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                           uint2 gt [[thread_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1];
  uint r0 = gt.y * 8u + sg * 2u;
  if (r0 >= N) return;
  uint r1 = r0 + 1u;
  bool has1 = r1 < N;
  uint ngrp = K >> 6;
  uint quads = K >> 4;
  const device uint4 *w0 = (const device uint4 *)(w + ulong(r0) * K);
  const device uint4 *w1 = has1 ? (const device uint4 *)(w + ulong(r1) * K) : w0;
  const device half *s0 = s + ulong(r0) * ngrp;
  const device half *b0 = b + ulong(r0) * ngrp;
  const device half *s1 = has1 ? (s + ulong(r1) * ngrp) : s0;
  const device half *b1 = has1 ? (b + ulong(r1) * ngrp) : b0;
  const device float4 *x4 = (const device float4 *)x;
  float a0 = 0.0f, a1 = 0.0f;
  for (uint q = li; q < quads; q += 32u) {
    uint grp = q >> 2;
    uint b4 = q << 2;
    float4 x0 = x4[b4], x1 = x4[b4 + 1u], x2 = x4[b4 + 2u], x3 = x4[b4 + 3u];
    float sx = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) +
               (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
    uint4 v0 = w0[q];
    float d0 = dot(float4(as_type<uchar4>(v0.x)), x0) + dot(float4(as_type<uchar4>(v0.y)), x1) +
               dot(float4(as_type<uchar4>(v0.z)), x2) + dot(float4(as_type<uchar4>(v0.w)), x3);
    a0 += d0 * float(s0[grp]) + sx * float(b0[grp]);
    if (has1) {
      uint4 v1 = w1[q];
      float d1 = dot(float4(as_type<uchar4>(v1.x)), x0) + dot(float4(as_type<uchar4>(v1.y)), x1) +
                 dot(float4(as_type<uchar4>(v1.z)), x2) + dot(float4(as_type<uchar4>(v1.w)), x3);
      a1 += d1 * float(s1[grp]) + sx * float(b1[grp]);
    }
  }
  a0 = simd_sum(a0);
  a1 = simd_sum(a1);
  if (li == 0u) {
    out[r0] = a0;
    if (has1) out[r1] = a1;
  }
}

// Helper: unpack 8 MLX 4-bit nibbles from a uint32 into two half4 vectors.
inline void mu_q4_unpack8(uint u, half sc, half bi, thread half4 &lo, thread half4 &hi) {
  lo = half4(float(u & 15u), float((u >> 4) & 15u), float((u >> 8) & 15u), float((u >> 12) & 15u)) * sc + bi;
  hi = half4(float((u >> 16) & 15u), float((u >> 20) & 15u), float((u >> 24) & 15u), float((u >> 28) & 15u)) * sc + bi;
}

// 4-bit affine (F16 scales/biases, gs=64) matvec (T=1): 2 rows per SG (8 rows/TG), uint4 coalesced.
// Each thread loads 1 uint4 = 32 nibbles = 0.5 group per iter (1024 cols/iter per SG).
// gt.y = row_group (0..(N+7)/8 - 1). p: K, N
kernel void mu_lin4_f16_b2(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                           device const half *b [[buffer(2)]], device const float *x [[buffer(3)]],
                           device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                           uint2 gt [[thread_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1];
  uint r0 = gt.y * 8u + sg * 2u;
  if (r0 >= N) return;
  uint r1 = r0 + 1u;
  bool has1 = r1 < N;
  uint ngrp = K >> 6;
  uint quads = K >> 5; // 32 weights per uint4 (16 bytes)
  uint rb = K >> 1;
  const device uint4 *w0 = (const device uint4 *)(w + ulong(r0) * rb);
  const device uint4 *w1 = has1 ? (const device uint4 *)(w + ulong(r1) * rb) : w0;
  const device half *s0 = s + ulong(r0) * ngrp;
  const device half *b0 = b + ulong(r0) * ngrp;
  const device half *s1 = has1 ? (s + ulong(r1) * ngrp) : s0;
  const device half *b1 = has1 ? (b + ulong(r1) * ngrp) : b0;
  const device float4 *x4 = (const device float4 *)x;
  float a0 = 0.0f, a1 = 0.0f;
  for (uint q = li; q < quads; q += 32u) {
    uint grp = q >> 1;
    uint b4 = q << 3; // 8 float4s = 32 floats
    half4 xh[8];
    for (uint j = 0u; j < 8u; j++) xh[j] = half4(x4[b4 + j]);
    half sc0 = s0[grp], bi0 = b0[grp];
    uint4 v0 = w0[q];
    half4 h0, h1, h2, h3, h4, h5, h6, h7;
    mu_q4_unpack8(v0.x, sc0, bi0, h0, h1);
    mu_q4_unpack8(v0.y, sc0, bi0, h2, h3);
    mu_q4_unpack8(v0.z, sc0, bi0, h4, h5);
    mu_q4_unpack8(v0.w, sc0, bi0, h6, h7);
    half4 s_ = h0 * xh[0] + h1 * xh[1] + h2 * xh[2] + h3 * xh[3] +
               h4 * xh[4] + h5 * xh[5] + h6 * xh[6] + h7 * xh[7];
    a0 += float(s_.x) + float(s_.y) + float(s_.z) + float(s_.w);
    if (has1) {
      half sc1 = s1[grp], bi1 = b1[grp];
      uint4 v1 = w1[q];
      mu_q4_unpack8(v1.x, sc1, bi1, h0, h1);
      mu_q4_unpack8(v1.y, sc1, bi1, h2, h3);
      mu_q4_unpack8(v1.z, sc1, bi1, h4, h5);
      mu_q4_unpack8(v1.w, sc1, bi1, h6, h7);
      half4 s1_ = h0 * xh[0] + h1 * xh[1] + h2 * xh[2] + h3 * xh[3] +
                  h4 * xh[4] + h5 * xh[5] + h6 * xh[6] + h7 * xh[7];
      a1 += float(s1_.x) + float(s1_.y) + float(s1_.z) + float(s1_.w);
    }
  }
  a0 = simd_sum(a0);
  a1 = simd_sum(a1);
  if (li == 0u) {
    out[r0] = a0;
    if (has1) out[r1] = a1;
  }
}

// 4-bit affine (F16 scales/biases, gs=64) verify matmul (2 <= n_tok <= 12): 1 row/SG (4 rows/TG), zero-spill.
// x FP16 [n_tok, K] -> out FP32 [n_tok, N].
// gt.y = row_group (0..(N+3)/4 - 1). p: K, N, n_tok
kernel void mu_lin4_f16_r8(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                           device const half *b [[buffer(2)]], device const half *x [[buffer(3)]],
                           device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                           uint2 gt [[thread_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1], n_tok = p[2];
  uint row = gt.y * 4u + sg;
  if (row >= N) return;
  uint ngrp = K >> 6;
  uint quads = K >> 5;
  uint rb = K >> 1;
  uint k4 = K >> 2;
  const device uint4 *w16 = (const device uint4 *)(w + ulong(row) * rb);
  const device half *sr = s + ulong(row) * ngrp;
  const device half *br = b + ulong(row) * ngrp;
  const device half4 *x4 = (const device half4 *)x;

  if (n_tok == 8u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint q = li; q < quads; q += 32u) {
      uint grp = q >> 1;
      uint b4 = q << 3;
      half sc = sr[grp], bi = br[grp];
      uint4 v = w16[q];
      half4 h0, h1, h2, h3, h4, h5, h6, h7;
      mu_q4_unpack8(v.x, sc, bi, h0, h1);
      mu_q4_unpack8(v.y, sc, bi, h2, h3);
      mu_q4_unpack8(v.z, sc, bi, h4, h5);
      mu_q4_unpack8(v.w, sc, bi, h6, h7);
      #define MU_Q4ACC(A, T) { \
        const device half4 *xp = x4 + ulong(T) * k4 + b4; \
        half4 s_ = h0 * xp[0] + h1 * xp[1] + h2 * xp[2] + h3 * xp[3] + h4 * xp[4] + h5 * xp[5] + h6 * xp[6] + h7 * xp[7]; \
        A += float(s_.x) + float(s_.y) + float(s_.z) + float(s_.w); \
      }
      MU_Q4ACC(a0, 0u); MU_Q4ACC(a1, 1u); MU_Q4ACC(a2, 2u); MU_Q4ACC(a3, 3u);
      MU_Q4ACC(a4, 4u); MU_Q4ACC(a5, 5u); MU_Q4ACC(a6, 6u); MU_Q4ACC(a7, 7u);
      #undef MU_Q4ACC
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
    if (li == 0u) {
      out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; out[3ul * N + row] = a3;
      out[4ul * N + row] = a4; out[5ul * N + row] = a5; out[6ul * N + row] = a6; out[7ul * N + row] = a7;
    }
    return;
  }

  float acc[12];
  for (uint j = 0u; j < 12u; j++) acc[j] = 0.0f;
  for (uint q = li; q < quads; q += 32u) {
    uint grp = q >> 1;
    uint b4 = q << 3;
    half sc = sr[grp], bi = br[grp];
    uint4 v = w16[q];
    half4 h0, h1, h2, h3, h4, h5, h6, h7;
    mu_q4_unpack8(v.x, sc, bi, h0, h1);
    mu_q4_unpack8(v.y, sc, bi, h2, h3);
    mu_q4_unpack8(v.z, sc, bi, h4, h5);
    mu_q4_unpack8(v.w, sc, bi, h6, h7);
    for (uint j = 0u; j < n_tok; j++) {
      const device half4 *xp = x4 + ulong(j) * k4 + b4;
      half4 s_ = h0 * xp[0] + h1 * xp[1] + h2 * xp[2] + h3 * xp[3] + h4 * xp[4] + h5 * xp[5] + h6 * xp[6] + h7 * xp[7];
      acc[j] += float(s_.x) + float(s_.y) + float(s_.z) + float(s_.w);
    }
  }
  for (uint j = 0u; j < n_tok; j++) {
    float val = simd_sum(acc[j]);
    if (li == 0u) out[ulong(j) * N + row] = val;
  }
}

// Fused Q+K+V+Gate Q4 verify kernel (2 <= n_tok <= 12): 1 row/SG (4 rows/TG), zero-spill.
// gt.y = row_group (0..(2*mq + 2*mkv + 3)/4 - 1). p: K, mq, mkv, n_tok
kernel void mu_qkvg_q4_r8(device const half *x [[buffer(0)]],
                          device const uchar *qw [[buffer(1)]], device const half *qs [[buffer(2)]], device const half *qb [[buffer(3)]],
                          device const uchar *kw [[buffer(4)]], device const half *ks [[buffer(5)]], device const half *kb [[buffer(6)]],
                          device const uchar *vw [[buffer(7)]], device const half *vs [[buffer(8)]], device const half *vb [[buffer(9)]],
                          device const uchar *gw [[buffer(10)]], device const half *gs [[buffer(11)]], device const half *gb [[buffer(12)]],
                          device float *yq [[buffer(13)]], device float *yk [[buffer(14)]],
                          device float *yv [[buffer(15)]], device float *yg [[buffer(16)]],
                          constant uint *p [[buffer(30)]],
                          uint2 gt [[thread_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], mq = p[1], mkv = p[2], n_tok = p[3];
  uint tot = 2u * mq + 2u * mkv;
  uint r = gt.y * 4u + sg;
  if (r >= tot) return;
  const device uchar *w; const device half *s; const device half *b; device float *y;
  uint row, N;
  if (r < mq) {
    w = qw; s = qs; b = qb; y = yq; row = r; N = mq;
  } else if (r < mq + mkv) {
    w = kw; s = ks; b = kb; y = yk; row = r - mq; N = mkv;
  } else if (r < mq + 2u * mkv) {
    w = vw; s = vs; b = vb; y = yv; row = r - mq - mkv; N = mkv;
  } else {
    w = gw; s = gs; b = gb; y = yg; row = r - mq - 2u * mkv; N = mq;
  }
  uint ngrp = K >> 6;
  uint quads = K >> 5;
  uint rb = K >> 1;
  uint k4 = K >> 2;
  const device uint4 *w16 = (const device uint4 *)(w + ulong(row) * rb);
  const device half *sr = s + ulong(row) * ngrp;
  const device half *br = b + ulong(row) * ngrp;
  const device half4 *x4 = (const device half4 *)x;

  if (n_tok == 8u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint q = li; q < quads; q += 32u) {
      uint grp = q >> 1;
      uint b4 = q << 3;
      half sc = sr[grp], bi = br[grp];
      uint4 v = w16[q];
      half4 h0, h1, h2, h3, h4, h5, h6, h7;
      mu_q4_unpack8(v.x, sc, bi, h0, h1);
      mu_q4_unpack8(v.y, sc, bi, h2, h3);
      mu_q4_unpack8(v.z, sc, bi, h4, h5);
      mu_q4_unpack8(v.w, sc, bi, h6, h7);
      #define MU_Q4QACC(A, T) { \
        const device half4 *xp = x4 + ulong(T) * k4 + b4; \
        half4 s_ = h0 * xp[0] + h1 * xp[1] + h2 * xp[2] + h3 * xp[3] + h4 * xp[4] + h5 * xp[5] + h6 * xp[6] + h7 * xp[7]; \
        A += float(s_.x) + float(s_.y) + float(s_.z) + float(s_.w); \
      }
      MU_Q4QACC(a0, 0u); MU_Q4QACC(a1, 1u); MU_Q4QACC(a2, 2u); MU_Q4QACC(a3, 3u);
      MU_Q4QACC(a4, 4u); MU_Q4QACC(a5, 5u); MU_Q4QACC(a6, 6u); MU_Q4QACC(a7, 7u);
      #undef MU_Q4QACC
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
    if (li == 0u) {
      y[row] = a0; y[ulong(N) + row] = a1; y[2ul * N + row] = a2; y[3ul * N + row] = a3;
      y[4ul * N + row] = a4; y[5ul * N + row] = a5; y[6ul * N + row] = a6; y[7ul * N + row] = a7;
    }
    return;
  }

  float acc[12];
  for (uint j = 0u; j < 12u; j++) acc[j] = 0.0f;
  for (uint q = li; q < quads; q += 32u) {
    uint grp = q >> 1;
    uint b4 = q << 3;
    half sc = sr[grp], bi = br[grp];
    uint4 v = w16[q];
    half4 h0, h1, h2, h3, h4, h5, h6, h7;
    mu_q4_unpack8(v.x, sc, bi, h0, h1);
    mu_q4_unpack8(v.y, sc, bi, h2, h3);
    mu_q4_unpack8(v.z, sc, bi, h4, h5);
    mu_q4_unpack8(v.w, sc, bi, h6, h7);
    for (uint j = 0u; j < n_tok; j++) {
      const device half4 *xp = x4 + ulong(j) * k4 + b4;
      half4 s_ = h0 * xp[0] + h1 * xp[1] + h2 * xp[2] + h3 * xp[3] + h4 * xp[4] + h5 * xp[5] + h6 * xp[6] + h7 * xp[7];
      acc[j] += float(s_.x) + float(s_.y) + float(s_.z) + float(s_.w);
    }
  }
  for (uint j = 0u; j < n_tok; j++) {
    float val = simd_sum(acc[j]);
    if (li == 0u) y[ulong(j) * N + row] = val;
  }
}

// Fused MLP gate+up+SwiGLU Q4 verify kernel (2 <= n_tok <= 12): 1 row/SG (4 rows/TG), zero-spill -> FP16 out.
// gt.y = row_group (0..(N+3)/4 - 1). p: K, N, n_tok
kernel void mu_mlp_swiglu_q4_r8(device const half *x [[buffer(0)]],
                                device const uchar *gw [[buffer(1)]], device const half *gs [[buffer(2)]], device const half *gb [[buffer(3)]],
                                device const uchar *uw [[buffer(4)]], device const half *us [[buffer(5)]], device const half *ub [[buffer(6)]],
                                device half *out [[buffer(7)]], constant uint *p [[buffer(30)]],
                                uint2 gt [[thread_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1], n_tok = p[2];
  uint row = gt.y * 4u + sg;
  if (row >= N) return;
  uint ngrp = K >> 6;
  uint quads = K >> 5;
  uint rb = K >> 1;
  uint k4 = K >> 2;
  const device uint4 *gw16 = (const device uint4 *)(gw + ulong(row) * rb);
  const device half *gsr = gs + ulong(row) * ngrp; const device half *gbr = gb + ulong(row) * ngrp;
  const device uint4 *uw16 = (const device uint4 *)(uw + ulong(row) * rb);
  const device half *usr = us + ulong(row) * ngrp; const device half *ubr = ub + ulong(row) * ngrp;
  const device half4 *x4 = (const device half4 *)x;

  if (n_tok == 8u) {
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
    for (uint q = li; q < quads; q += 32u) {
      uint grp = q >> 1;
      uint b4 = q << 3;
      half gsc = gsr[grp], gbi = gbr[grp], usc = usr[grp], ubi = ubr[grp];
      uint4 gv = gw16[q], uv = uw16[q];
      half4 gh0, gh1, gh2, gh3, gh4, gh5, gh6, gh7;
      half4 uh0, uh1, uh2, uh3, uh4, uh5, uh6, uh7;
      mu_q4_unpack8(gv.x, gsc, gbi, gh0, gh1);
      mu_q4_unpack8(gv.y, gsc, gbi, gh2, gh3);
      mu_q4_unpack8(gv.z, gsc, gbi, gh4, gh5);
      mu_q4_unpack8(gv.w, gsc, gbi, gh6, gh7);
      mu_q4_unpack8(uv.x, usc, ubi, uh0, uh1);
      mu_q4_unpack8(uv.y, usc, ubi, uh2, uh3);
      mu_q4_unpack8(uv.z, usc, ubi, uh4, uh5);
      mu_q4_unpack8(uv.w, usc, ubi, uh6, uh7);
      #define MU_Q4MACC(GA, UA, T) { \
        const device half4 *xp = x4 + ulong(T) * k4 + b4; \
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3], x4v = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7]; \
        half4 sg_ = gh0 * x0 + gh1 * x1 + gh2 * x2 + gh3 * x3 + gh4 * x4v + gh5 * x5 + gh6 * x6 + gh7 * x7; \
        half4 su_ = uh0 * x0 + uh1 * x1 + uh2 * x2 + uh3 * x3 + uh4 * x4v + uh5 * x5 + uh6 * x6 + uh7 * x7; \
        GA += float(sg_.x) + float(sg_.y) + float(sg_.z) + float(sg_.w); \
        UA += float(su_.x) + float(su_.y) + float(su_.z) + float(su_.w); \
      }
      MU_Q4MACC(g0, u0, 0u); MU_Q4MACC(g1, u1, 1u); MU_Q4MACC(g2, u2, 2u); MU_Q4MACC(g3, u3, 3u);
      MU_Q4MACC(g4, u4, 4u); MU_Q4MACC(g5, u5, 5u); MU_Q4MACC(g6, u6, 6u); MU_Q4MACC(g7, u7, 7u);
      #undef MU_Q4MACC
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
    g2 = simd_sum(g2); u2 = simd_sum(u2); g3 = simd_sum(g3); u3 = simd_sum(u3);
    g4 = simd_sum(g4); u4 = simd_sum(u4); g5 = simd_sum(g5); u5 = simd_sum(u5);
    g6 = simd_sum(g6); u6 = simd_sum(u6); g7 = simd_sum(g7); u7 = simd_sum(u7);
    if (li == 0u) {
      out[row] = half(mu_silu(g0) * u0);
      out[ulong(N) + row] = half(mu_silu(g1) * u1);
      out[2ul * N + row] = half(mu_silu(g2) * u2);
      out[3ul * N + row] = half(mu_silu(g3) * u3);
      out[4ul * N + row] = half(mu_silu(g4) * u4);
      out[5ul * N + row] = half(mu_silu(g5) * u5);
      out[6ul * N + row] = half(mu_silu(g6) * u6);
      out[7ul * N + row] = half(mu_silu(g7) * u7);
    }
    return;
  }

  float gacc[12], uacc[12];
  for (uint j = 0u; j < 12u; j++) { gacc[j] = 0.0f; uacc[j] = 0.0f; }
  for (uint q = li; q < quads; q += 32u) {
    uint grp = q >> 1;
    uint b4 = q << 3;
    half gsc = gsr[grp], gbi = gbr[grp], usc = usr[grp], ubi = ubr[grp];
    uint4 gv = gw16[q], uv = uw16[q];
    half4 gh0, gh1, gh2, gh3, gh4, gh5, gh6, gh7;
    half4 uh0, uh1, uh2, uh3, uh4, uh5, uh6, uh7;
    mu_q4_unpack8(gv.x, gsc, gbi, gh0, gh1);
    mu_q4_unpack8(gv.y, gsc, gbi, gh2, gh3);
    mu_q4_unpack8(gv.z, gsc, gbi, gh4, gh5);
    mu_q4_unpack8(gv.w, gsc, gbi, gh6, gh7);
    mu_q4_unpack8(uv.x, usc, ubi, uh0, uh1);
    mu_q4_unpack8(uv.y, usc, ubi, uh2, uh3);
    mu_q4_unpack8(uv.z, usc, ubi, uh4, uh5);
    mu_q4_unpack8(uv.w, usc, ubi, uh6, uh7);
    for (uint j = 0u; j < n_tok; j++) {
      const device half4 *xp = x4 + ulong(j) * k4 + b4;
      half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3], x4v = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
      half4 sg_ = gh0 * x0 + gh1 * x1 + gh2 * x2 + gh3 * x3 + gh4 * x4v + gh5 * x5 + gh6 * x6 + gh7 * x7;
      half4 su_ = uh0 * x0 + uh1 * x1 + uh2 * x2 + uh3 * x3 + uh4 * x4v + uh5 * x5 + uh6 * x6 + uh7 * x7;
      gacc[j] += float(sg_.x) + float(sg_.y) + float(sg_.z) + float(sg_.w);
      uacc[j] += float(su_.x) + float(su_.y) + float(su_.z) + float(su_.w);
    }
  }
  for (uint j = 0u; j < n_tok; j++) {
    float gv = simd_sum(gacc[j]), uv = simd_sum(uacc[j]);
    if (li == 0u) out[ulong(j) * N + row] = half(mu_silu(gv) * uv);
  }
}

// Dequantize MLX 4-bit affine (F16 scales/biases, gs=64) [M, K] -> FP16 [M, K] for qwmmhh prefill.
// 1 thread per 8 elements (uint32). p: total_u32, K
kernel void mu_deq4_f16_h(device const uint *w [[buffer(0)]], device const half *s [[buffer(1)]],
                          device const half *b [[buffer(2)]], device half4 *out [[buffer(3)]],
                          constant uint *p [[buffer(30)]], uint gid [[thread_position_in_grid]]) {
  uint total_u32 = p[0], K = p[1];
  if (gid >= total_u32) return;
  uint grp = gid >> 3; // 8 uint32s = 64 elements per group
  half sc = s[grp], bi = b[grp];
  half4 lo, hi;
  mu_q4_unpack8(w[gid], sc, bi, lo, hi);
  out[gid * 2u] = lo;
  out[gid * 2u + 1u] = hi;
}
