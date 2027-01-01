// train_m5.metal: exact training-forward and backward Metal kernels for
// Mistral 5 Nano (NemoChonk-Nano-95B-A7B):
//   - 8-bit affine (F16 scales/biases, gs=64) transposed FP16 dequant + direct F32 dX
//   - 3-stream WideResidual read_norm_bwd & write_bwd
//   - BF16 linear dX (for w_decay, w_beta)
//   - GDP causal conv1d (k=4) + SiLU backward (register sliding window, zero extra state)
//   - GDP Householder SSM (nh=3, kd=128, vd=64) chunk-checkpointed forward + exact BPTT backward
//   - L2-norm backward (for q_c and k_c)
//   - RMSNormGated (norm_before_gate=False) backward
//   - NoPE DSA MQA (n_kv=1, hd=256) F32 forward (with LSE) + zero-atomic dQ & dK/dV backward
//   - Clamped squared-ReLU backward & BF16 RMSNorm backward
//   - Frozen OCP MXFP4 (gs=32, E8M0) Latent MoE w1_pre, fused w2_bwd+act_bwd, and w1_bwd
#include <metal_stdlib>
using namespace metal;

static inline float tm5_bf(ushort h) { return as_type<float>(uint(h) << 16); }

static inline float tm5_fp4(uint c) {
  uint m = c & 7u;
  float v = m < 4u ? float(m) * 0.5f : (m == 4u ? 2.0f : (m == 5u ? 3.0f : (m == 6u ? 4.0f : 6.0f)));
  return (c & 8u) != 0u ? -v : v;
}

static inline float tm5_e8m0(uchar s) {
  return s == 0u ? as_type<float>(0x00400000u) : as_type<float>(uint(s) << 23);
}

constant float TM5_MX2_LUT[4] = { -1.510418f, -0.452780f, 0.452780f, 1.510418f };

static inline float tm5_silu(float x) {
  return x / (1.0f + exp(-x));
}

static inline float tm5_silu_grad(float x) {
  float s = 1.0f / (1.0f + exp(-x));
  return s * (1.0f + x * (1.0f - s));
}

static inline float tm5_softplus(float x) {
  return x > 20.0f ? x : log(1.0f + exp(x));
}

static inline float tm5_clamped_relu2_val(float x, float clamp_scale) {
  float c = clamp_scale * tanh(x / clamp_scale);
  float r = c > 0.0f ? c : 0.0f;
  return r * r;
}

static inline float tm5_clamped_relu2_grad(float x, float clamp_scale) {
  if (x <= 0.0f) return 0.0f;
  float th = tanh(x / clamp_scale);
  float c = clamp_scale * th;
  return 2.0f * c * (1.0f - th * th);
}

// Dequantize 8-bit affine (F16 scales/biases, gs=64) W[N, K] -> transposed FP16 W_T[K, N]
// for Metal 4 NAX TensorOps GEMM dX[T, K] = dY[T, N] @ W_T[K, N]^T.
// 1 thread per (row, col). p: K, N
kernel void m5_deq8_f16_h_t(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                            device const half *b [[buffer(2)]], device half *out_t [[buffer(3)]],
                            constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint K = p[0], N = p[1];
  if (ulong(t) >= ulong(N) * K) return;
  uint row = t / K, col = t % K;
  uint ngrp = K >> 6;
  uint g = col >> 6;
  float val = float(w[t]) * float(s[ulong(row) * ngrp + g]) + float(b[ulong(row) * ngrp + g]);
  out_t[ulong(col) * N + row] = half(val);
}

// Dequantize row slice [r0 .. r0+nr) of 8-bit affine W[N, K] -> transposed FP16 W_T[K, nr].
// Enables Metal 4 NAX TensorOps dX for large N (e.g. lm_head N=262144) with zero extra RAM.
// p: K, nr, r0
kernel void m5_deq8_f16_h_t_slice(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                                  device const half *b [[buffer(2)]], device half *out_t [[buffer(3)]],
                                  constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint K = p[0], nr = p[1], r0 = p[2];
  if (ulong(t) >= ulong(nr) * K) return;
  uint loc_r = t / K, col = t % K;
  uint row = r0 + loc_r;
  uint ngrp = K >> 6;
  uint g = col >> 6;
  float val = float(w[ulong(row) * K + col]) * float(s[ulong(row) * ngrp + g]) + float(b[ulong(row) * ngrp + g]);
  out_t[ulong(col) * nr + loc_r] = half(val);
}

// Pack F32 row-slice dy[T, N][:, r0..r0+nr) into contiguous FP16 dst[T, nr] for NAX TensorOps dX.
// p: T, N, nr, r0
kernel void m5_f2h_slice(device const float *dy [[buffer(0)]], device half *dst [[buffer(1)]],
                         constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint T = p[0], N = p[1], nr = p[2], r0 = p[3];
  if (ulong(t) >= ulong(T) * nr) return;
  uint tok = t / nr, loc_r = t % nr;
  dst[t] = half(dy[ulong(tok) * N + (r0 + loc_r)]);
}

// Direct streaming F32 backward for 8-bit affine (F16 scales/biases, gs=64):
// dX[T, K] = (accum ? dX : 0) + dY[T, N] @ W[N, K].
// 1 simdgroup (32 threads) per (tok, 32-col tile): coalesced 32-byte weight loads,
// zero extra workspace (ideal for lm_head N=262144 and small T < 16).
// p: K, N, T, accum
kernel void m5_bwd_q8_f16_dx(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                             device const half *b [[buffer(2)]], device const float *dy [[buffer(3)]],
                             device float *dx [[buffer(4)]], constant uint *p [[buffer(30)]],
                             uint2 gt [[thread_position_in_grid]],
                             uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1], T = p[2], accum = p[3];
  uint cgrps = (K + 31u) >> 5;
  uint tok = gt.y / cgrps;
  uint col = (gt.y % cgrps) * 32u + li;
  if (tok >= T || col >= K) return;
  uint ngrp = K >> 6;
  uint g = col >> 6;
  const device float *dyr = dy + ulong(tok) * N;
  float acc = 0.0f;
  for (uint r = 0u; r < N; r++) {
    float dyv = dyr[r];
    if (dyv != 0.0f) {
      float sc = float(s[ulong(r) * ngrp + g]);
      float bi = float(b[ulong(r) * ngrp + g]);
      float wv = float(w[ulong(r) * K + col]) * sc + bi;
      acc += dyv * wv;
    }
  }
  ulong dst = ulong(tok) * K + col;
  dx[dst] = accum != 0u ? (dx[dst] + acc) : acc;
}

// Dequantize 4-bit affine (F16 scales/biases, gs=64) W[N, K] -> transposed FP16 W_T[K, N].
// p: K, N
kernel void m5_deq4_f16_h_t(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                            device const half *b [[buffer(2)]], device half *out_t [[buffer(3)]],
                            constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint K = p[0], N = p[1];
  if (ulong(t) >= ulong(N) * K) return;
  uint row = t / K, col = t % K;
  uint ngrp = K >> 6;
  uint g = col >> 6;
  uchar wb = w[ulong(row) * (K >> 1) + (col >> 1)];
  uint nib = (col & 1u) != 0u ? (wb >> 4) : (wb & 15u);
  float val = float(nib) * float(s[ulong(row) * ngrp + g]) + float(b[ulong(row) * ngrp + g]);
  out_t[ulong(col) * N + row] = half(val);
}

// Dequantize row slice [r0 .. r0+nr) of 4-bit affine W[N, K] -> transposed FP16 W_T[K, nr].
// p: K, nr, r0
kernel void m5_deq4_f16_h_t_slice(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                                  device const half *b [[buffer(2)]], device half *out_t [[buffer(3)]],
                                  constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint K = p[0], nr = p[1], r0 = p[2];
  if (ulong(t) >= ulong(nr) * K) return;
  uint loc_r = t / K, col = t % K;
  uint row = r0 + loc_r;
  uint ngrp = K >> 6;
  uint g = col >> 6;
  uchar wb = w[ulong(row) * (K >> 1) + (col >> 1)];
  uint nib = (col & 1u) != 0u ? (wb >> 4) : (wb & 15u);
  float val = float(nib) * float(s[ulong(row) * ngrp + g]) + float(b[ulong(row) * ngrp + g]);
  out_t[ulong(col) * nr + loc_r] = half(val);
}

// Direct streaming F32 backward for 4-bit affine (F16 scales/biases, gs=64).
// p: K, N, T, accum
kernel void m5_bwd_q4_f16_dx(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                             device const half *b [[buffer(2)]], device const float *dy [[buffer(3)]],
                             device float *dx [[buffer(4)]], constant uint *p [[buffer(30)]],
                             uint2 gt [[thread_position_in_grid]],
                             uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1], T = p[2], accum = p[3];
  uint cgrps = (K + 31u) >> 5;
  uint tok = gt.y / cgrps;
  uint col = (gt.y % cgrps) * 32u + li;
  if (tok >= T || col >= K) return;
  uint ngrp = K >> 6;
  uint g = col >> 6;
  uint row_bytes = K >> 1;
  uint byte_off = col >> 1;
  bool hi_nib = (col & 1u) != 0u;
  const device float *dyr = dy + ulong(tok) * N;
  float acc = 0.0f;
  for (uint r = 0u; r < N; r++) {
    float dyv = dyr[r];
    if (dyv != 0.0f) {
      float sc = float(s[ulong(r) * ngrp + g]);
      float bi = float(b[ulong(r) * ngrp + g]);
      uchar wb = w[ulong(r) * row_bytes + byte_off];
      uint nib = hi_nib ? (wb >> 4) : (wb & 15u);
      acc += dyv * (float(nib) * sc + bi);
    }
  }
  ulong dst = ulong(tok) * K + col;
  dx[dst] = accum != 0u ? (dx[dst] + acc) : acc;
}

// WideResidual read + RMSNorm backward: 128 threads per token (gt.y = tok).
// streams: [T, S, D], read_logit: BF16 [S], norm_w: BF16 [D], dx: [T, D], dstreams: [T, S, D]
// p: D, S, eps_bits, accum
kernel void m5_wide_read_norm_bwd(device const float *streams [[buffer(0)]],
                                  device const ushort *read_logit [[buffer(1)]],
                                  device const ushort *norm_w [[buffer(2)]],
                                  device const float *dx [[buffer(3)]],
                                  device float *dstreams [[buffer(4)]],
                                  constant uint *p [[buffer(30)]],
                                  uint2 gt [[thread_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh_ss[4];
  threadgroup float sh_dv[4];
  uint D = p[0], S = p[1], accum = p[3];
  float eps = as_type<float>(p[2]);
  uint tok = gt.y;
  float f0 = 1.0f / (1.0f + exp(-tm5_bf(read_logit[0])));
  float f1 = S > 1u ? 1.0f / (1.0f + exp(-tm5_bf(read_logit[1]))) : 0.0f;
  float f2 = S > 2u ? 1.0f / (1.0f + exp(-tm5_bf(read_logit[2]))) : 0.0f;
  const device float *base = streams + ulong(tok) * S * D;
  const device float *dxp = dx + ulong(tok) * D;
  device float *dbase = dstreams + ulong(tok) * S * D;

  float ss = 0.0f;
  float dot_wv = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float v = base[i] * f0 + (S > 1u ? base[D + i] * f1 : 0.0f) + (S > 2u ? base[2u * D + i] * f2 : 0.0f);
    ss += v * v;
    dot_wv += dxp[i] * tm5_bf(norm_w[i]) * v;
  }
  ss = simd_sum(ss);
  dot_wv = simd_sum(dot_wv);
  if (li == 0u) {
    sh_ss[sg] = ss;
    sh_dv[sg] = dot_wv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot_ss = sh_ss[0] + sh_ss[1] + sh_ss[2] + sh_ss[3];
  float tot_dv = sh_dv[0] + sh_dv[1] + sh_dv[2] + sh_dv[3];
  float inv = rsqrt(tot_ss / float(D) + eps);
  float coeff = (tot_dv * inv * inv) / float(D);

  for (uint i = tid; i < D; i += 128u) {
    float v = base[i] * f0 + (S > 1u ? base[D + i] * f1 : 0.0f) + (S > 2u ? base[2u * D + i] * f2 : 0.0f);
    float dv = (dxp[i] * tm5_bf(norm_w[i]) - v * coeff) * inv;
    if (accum != 0u) {
      dbase[i] += dv * f0;
      if (S > 1u) dbase[D + i] += dv * f1;
      if (S > 2u) dbase[2u * D + i] += dv * f2;
    } else {
      dbase[i] = dv * f0;
      if (S > 1u) dbase[D + i] = dv * f1;
      if (S > 2u) dbase[2u * D + i] = dv * f2;
    }
  }
}

// WideResidual write backward (in-place on dstreams):
// dupd[t, i] = sum_s dstreams[t, s, i] * w[s]
// dstreams[t, s, i] = dstreams[t, s, i] * ret[s]
// p: D, S, n_tok, max_forget_bits
kernel void m5_wide_write_bwd(device float *dstreams [[buffer(0)]], device float *dupd [[buffer(1)]],
                              device const ushort *write_logit [[buffer(2)]],
                              device const ushort *ret_logit [[buffer(3)]],
                              constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint D = p[0], S = p[1], n_tok = p[2];
  if (t >= n_tok * D) return;
  float max_f = as_type<float>(p[3]);
  uint tok = t / D, col = t % D;
  device float *base = dstreams + ulong(tok) * S * D + col;
  float u_acc = 0.0f;
  for (uint s = 0u; s < S; s++) {
    float w = 2.0f / (1.0f + exp(-tm5_bf(write_logit[s])));
    float ret = 1.0f - max_f / (1.0f + exp(tm5_bf(ret_logit[s])));
    float ds = base[s * D];
    u_acc += ds * w;
    base[s * D] = ds * ret;
  }
  dupd[ulong(tok) * D + col] = u_acc;
}

// BF16 linear backward dX += dY @ W (for small N: w_decay N=16, w_beta N=48).
// p: K, N, T, accum
kernel void m5_bflin_bwd_dx(device const ushort *w [[buffer(0)]], device const float *dy [[buffer(1)]],
                            device float *dx [[buffer(2)]], constant uint *p [[buffer(30)]],
                            uint t [[thread_position_in_grid]]) {
  uint K = p[0], N = p[1], T = p[2], accum = p[3];
  if (t >= T * K) return;
  uint tok = t / K, col = t % K;
  const device float *dyr = dy + ulong(tok) * N;
  float acc = 0.0f;
  for (uint r = 0u; r < N; r++) {
    acc += dyr[r] * tm5_bf(w[ulong(r) * K + col]);
  }
  dx[t] = accum != 0u ? (dx[t] + acc) : acc;
}

// GDP causal depthwise conv1d (K=4, zero initial state) + SiLU backward.
// 1 thread per channel c in 0..C-1. Zero extra state memory!
// p: C, T
kernel void m5_gdp_conv_silu_bwd(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                                 device const float *dout [[buffer(2)]], device float *dx [[buffer(3)]],
                                 constant uint *p [[buffer(30)]], uint c [[thread_position_in_grid]]) {
  uint C = p[0], T = p[1];
  if (c >= C) return;
  float w0 = tm5_bf(w[c * 4u + 0u]);
  float w1 = tm5_bf(w[c * 4u + 1u]);
  float w2 = tm5_bf(w[c * 4u + 2u]);
  float w3 = tm5_bf(w[c * 4u + 3u]);

  // Reverse walk t = T-1 .. 0 maintaining future dpre[t+1], dpre[t+2], dpre[t+3]
  float dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
  for (int t = int(T) - 1; t >= 0; t--) {
    float x0 = t >= 3 ? x[ulong(t - 3) * C + c] : 0.0f;
    float x1 = t >= 2 ? x[ulong(t - 2) * C + c] : 0.0f;
    float x2 = t >= 1 ? x[ulong(t - 1) * C + c] : 0.0f;
    float x3 = x[ulong(t) * C + c];
    float pre = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
    float dp0 = dout[ulong(t) * C + c] * tm5_silu_grad(pre);
    dx[ulong(t) * C + c] = dp0 * w3 + dp1 * w2 + dp2 * w1 + dp3 * w0;
    dp3 = dp2;
    dp2 = dp1;
    dp1 = dp0;
  }
}

// GDP Householder SSM training forward (starts from S = 0, saves chunk-boundary S every C=32 tokens).
// s_chk: [n_chunks, H, vd, kd]. p: H, kd, vd, nh, T, has_lb, lb_bits, chunk_sz
kernel void m5_gdp_ssm_train_fwd(device const float *q_c [[buffer(0)]], device const float *k_c [[buffer(1)]],
                                 device const float *v_c [[buffer(2)]], device const float *decay [[buffer(3)]],
                                 device const float *beta_raw [[buffer(4)]], device const ushort *A_log [[buffer(5)]],
                                 device const ushort *dt_bias [[buffer(6)]], device float *s_chk [[buffer(7)]],
                                 device float *out [[buffer(8)]], constant uint *p [[buffer(30)]],
                                 uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint H = p[0], kd = p[1], vd = p[2], nh = p[3], T = p[4], has_lb = p[5], csz = p[7];
  float lb = as_type<float>(p[6]);
  uint hv = gt.y;
  uint h = hv / vd, v = hv % vd;
  if (h >= H) return;
  uint k_off = li * 4u;
  float4 sv = float4(0.0f);
  float neg_exp_A = -exp(tm5_bf(A_log[h]));
  float dtb = tm5_bf(dt_bias[h]);
  float q_scale = rsqrt(float(kd));

  for (uint t = 0u; t < T; t++) {
    if ((t % csz) == 0u) {
      uint ci = t / csz;
      device float *cp = s_chk + ((ulong(ci) * H + h) * vd + v) * kd + k_off;
      cp[0] = sv.x; cp[1] = sv.y; cp[2] = sv.z; cp[3] = sv.w;
    }
    float g = neg_exp_A * tm5_softplus(decay[ulong(t) * H + h] + dtb);
    if (has_lb != 0u && g < lb) g = lb;
    sv *= exp(g);

    for (uint u = 0u; u < nh; u++) {
      const device float *kp = k_c + ((ulong(t) * H + h) * nh + u) * kd + k_off;
      float4 ku = float4(kp[0], kp[1], kp[2], kp[3]);
      float kn2 = simd_sum(dot(ku, ku));
      ku *= rsqrt(kn2 + 1e-12f);
      float pred = simd_sum(dot(sv, ku));
      float vu = v_c[((ulong(t) * H + h) * nh + u) * vd + v];
      float bu = 1.0f / (1.0f + exp(-beta_raw[(ulong(t) * H + h) * nh + u]));
      sv += ((vu - pred) * bu) * ku;
    }

    const device float *qp = q_c + (ulong(t) * H + h) * kd + k_off;
    float4 qu = float4(qp[0], qp[1], qp[2], qp[3]);
    float qn2 = simd_sum(dot(qu, qu));
    qu *= rsqrt(qn2 + 1e-12f);
    float ot = simd_sum(dot(sv, qu)) * q_scale;
    if (li == 0u) out[(ulong(t) * H + h) * vd + v] = ot;
  }
}

// GDP Householder SSM exact reverse-mode BPTT backward over chunked checkpoints (C <= 32).
// Writes raw normalized gradients into dq_norm, dk_norm, dv_c, ddecay, dbeta (atomic_float across v).
// Caller zeroes dq_norm, dk_norm, ddecay, dbeta before dispatch, then runs m5_l2norm_bwd on q_c & k_c.
// s_hist: [csz, H, vd, kd] scratch buffer holding post-update S per chunk step.
// p: H, kd, vd, nh, T, has_lb, lb_bits, chunk_sz
kernel void m5_gdp_ssm_train_bwd(device const float *q_c [[buffer(0)]], device const float *k_c [[buffer(1)]],
                                 device const float *v_c [[buffer(2)]], device const float *decay [[buffer(3)]],
                                 device const float *beta_raw [[buffer(4)]], device const ushort *A_log [[buffer(5)]],
                                 device const ushort *dt_bias [[buffer(6)]], device const float *s_chk [[buffer(7)]],
                                 device float *s_hist [[buffer(8)]], device const float *dout [[buffer(9)]],
                                 device atomic_float *dq_n [[buffer(10)]], device atomic_float *dk_n [[buffer(11)]],
                                 device float *dv_c [[buffer(12)]], device atomic_float *ddecay [[buffer(13)]],
                                 device atomic_float *dbeta [[buffer(14)]], constant uint *p [[buffer(30)]],
                                 uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint H = p[0], kd = p[1], vd = p[2], nh = p[3], T = p[4], has_lb = p[5], csz = p[7];
  float lb = as_type<float>(p[6]);
  uint hv = gt.y;
  uint h = hv / vd, v = hv % vd;
  if (h >= H) return;
  uint k_off = li * 4u;
  float neg_exp_A = -exp(tm5_bf(A_log[h]));
  float dtb = tm5_bf(dt_bias[h]);
  float q_scale = rsqrt(float(kd));

  float4 dS = float4(0.0f);
  uint n_chunks = (T + csz - 1u) / csz;
  ulong hv_stride = ulong(H) * vd * kd;
  ulong hv_off = (ulong(h) * vd + v) * kd + k_off;

  for (int ci = int(n_chunks) - 1; ci >= 0; ci--) {
    uint t0 = uint(ci) * csz;
    uint t1 = min(T, t0 + csz);
    uint cl = t1 - t0;

    // 1. Replay forward from s_chk[ci] storing S_before_t into s_hist[0..cl-1]
    const device float *cp = s_chk + ulong(ci) * hv_stride + hv_off;
    float4 sv = float4(cp[0], cp[1], cp[2], cp[3]);
    for (uint j = 0u; j < cl; j++) {
      device float *hp = s_hist + ulong(j) * hv_stride + hv_off;
      hp[0] = sv.x; hp[1] = sv.y; hp[2] = sv.z; hp[3] = sv.w;
      uint t = t0 + j;
      float g = neg_exp_A * tm5_softplus(decay[ulong(t) * H + h] + dtb);
      if (has_lb != 0u && g < lb) g = lb;
      sv *= exp(g);
      for (uint u = 0u; u < nh; u++) {
        const device float *kp = k_c + ((ulong(t) * H + h) * nh + u) * kd + k_off;
        float4 ku = float4(kp[0], kp[1], kp[2], kp[3]);
        ku *= rsqrt(simd_sum(dot(ku, ku)) + 1e-12f);
        float pred = simd_sum(dot(sv, ku));
        float vu = v_c[((ulong(t) * H + h) * nh + u) * vd + v];
        float bu = 1.0f / (1.0f + exp(-beta_raw[(ulong(t) * H + h) * nh + u]));
        sv += ((vu - pred) * bu) * ku;
      }
    }

    // 2. Reverse-mode BPTT from j = cl-1 down to 0
    for (int j = int(cl) - 1; j >= 0; j--) {
      uint t = t0 + uint(j);
      const device float *hp = s_hist + ulong(j) * hv_stride + hv_off;
      float4 s_prev = float4(hp[0], hp[1], hp[2], hp[3]);

      // Recompute intermediate states for this step t (nh <= 3 -> tiny registers!)
      float raw_d = decay[ulong(t) * H + h] + dtb;
      float g_unclamped = neg_exp_A * tm5_softplus(raw_d);
      bool clamped = (has_lb != 0u && g_unclamped < lb);
      float g = clamped ? lb : g_unclamped;
      float eg = exp(g);
      float4 s_dec = s_prev * eg;

      float4 s_pre_u[4];
      float4 ku_arr[4];
      float pred_arr[4];
      float bu_arr[4];
      float vu_arr[4];
      float4 s_cur = s_dec;
      for (uint u = 0u; u < nh; u++) {
        s_pre_u[u] = s_cur;
        const device float *kp = k_c + ((ulong(t) * H + h) * nh + u) * kd + k_off;
        float4 ku = float4(kp[0], kp[1], kp[2], kp[3]);
        ku *= rsqrt(simd_sum(dot(ku, ku)) + 1e-12f);
        ku_arr[u] = ku;
        float pred = simd_sum(dot(s_cur, ku));
        pred_arr[u] = pred;
        float vu = v_c[((ulong(t) * H + h) * nh + u) * vd + v];
        vu_arr[u] = vu;
        float bu = 1.0f / (1.0f + exp(-beta_raw[(ulong(t) * H + h) * nh + u]));
        bu_arr[u] = bu;
        s_cur += ((vu - pred) * bu) * ku;
      }
      // s_cur is now S_after[t]

      // Readout backward: out = <S_after, qu> * q_scale
      float do_v = dout[(ulong(t) * H + h) * vd + v] * q_scale;
      const device float *qp = q_c + (ulong(t) * H + h) * kd + k_off;
      float4 qu = float4(qp[0], qp[1], qp[2], qp[3]);
      qu *= rsqrt(simd_sum(dot(qu, qu)) + 1e-12f);

      float4 dqu_v = s_cur * do_v;
      ulong q_idx = (ulong(t) * H + h) * kd + k_off;
      atomic_fetch_add_explicit(&dq_n[q_idx + 0u], dqu_v.x, memory_order_relaxed);
      atomic_fetch_add_explicit(&dq_n[q_idx + 1u], dqu_v.y, memory_order_relaxed);
      atomic_fetch_add_explicit(&dq_n[q_idx + 2u], dqu_v.z, memory_order_relaxed);
      atomic_fetch_add_explicit(&dq_n[q_idx + 3u], dqu_v.w, memory_order_relaxed);
      dS += qu * do_v;

      // Reverse Householder updates u = nh-1 .. 0
      for (int u = int(nh) - 1; u >= 0; u--) {
        float4 ku = ku_arr[u];
        float bu = bu_arr[u];
        float vu = vu_arr[u];
        float pred = pred_arr[u];
        float delta = (vu - pred) * bu;
        float ddelta = simd_sum(dot(dS, ku));
        float dvu = ddelta * bu;
        if (li == 0u) {
          dv_c[((ulong(t) * H + h) * nh + uint(u)) * vd + v] = dvu;
          float dbeta_v = ddelta * (vu - pred) * bu * (1.0f - bu);
          atomic_fetch_add_explicit(&dbeta[(ulong(t) * H + h) * nh + uint(u)], dbeta_v, memory_order_relaxed);
        }
        float dpred = -ddelta * bu;
        float4 dku_v = dS * delta + s_pre_u[u] * dpred;
        ulong k_idx = ((ulong(t) * H + h) * nh + uint(u)) * kd + k_off;
        atomic_fetch_add_explicit(&dk_n[k_idx + 0u], dku_v.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&dk_n[k_idx + 1u], dku_v.y, memory_order_relaxed);
        atomic_fetch_add_explicit(&dk_n[k_idx + 2u], dku_v.z, memory_order_relaxed);
        atomic_fetch_add_explicit(&dk_n[k_idx + 3u], dku_v.w, memory_order_relaxed);
        dS += ku * dpred;
      }

      // Decay backward: s_dec = s_prev * exp(g)
      if (!clamped) {
        float dg = simd_sum(dot(dS, s_dec));
        if (li == 0u) {
          float sig_d = 1.0f / (1.0f + exp(-raw_d));
          atomic_fetch_add_explicit(&ddecay[ulong(t) * H + h], dg * neg_exp_A * sig_d, memory_order_relaxed);
        }
      }
      dS *= eg;
    }
  }
}

// L2-norm backward for vectors of length kd=128 (1 simdgroup per row):
// y = x * rsqrt(||x||^2 + eps) => dx = inv * (dy - y * dot(dy, y))
// p: n_rows, kd, eps_bits
kernel void m5_l2norm_bwd(device const float *x [[buffer(0)]], device const float *dy [[buffer(1)]],
                          device float *dx [[buffer(2)]], constant uint *p [[buffer(30)]],
                          uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint n_rows = p[0], kd = p[1];
  float eps = as_type<float>(p[2]);
  uint row = gt.y;
  if (row >= n_rows) return;
  uint off = li * 4u;
  const device float *xp = x + ulong(row) * kd + off;
  const device float *dyp = dy + ulong(row) * kd + off;
  device float *dxp = dx + ulong(row) * kd + off;
  float4 xv = float4(xp[0], xp[1], xp[2], xp[3]);
  float4 dyv = float4(dyp[0], dyp[1], dyp[2], dyp[3]);
  float inv = rsqrt(simd_sum(dot(xv, xv)) + eps);
  float4 yv = xv * inv;
  float dxy = simd_sum(dot(dyv, yv));
  float4 dxv = (dyv - yv * dxy) * inv;
  dxp[0] = dxv.x; dxp[1] = dxv.y; dxp[2] = dxv.z; dxp[3] = dxv.w;
}

// RMSNormGated (norm_before_gate=False, vd=64) backward:
// 1 simdgroup (32 threads) per (t, h); each thread handles 2 elements.
// p: H, vd, eps_bits
kernel void m5_gnorm_silu_bwd(device const float *o [[buffer(0)]], device const float *gate [[buffer(1)]],
                              device const ushort *w [[buffer(2)]], device const float *dout [[buffer(3)]],
                              device float *do_buf [[buffer(4)]], device float *dgate [[buffer(5)]],
                              constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                              uint li [[thread_index_in_simdgroup]]) {
  uint H = p[0], vd = p[1];
  float eps = as_type<float>(p[2]);
  uint th = gt.y;
  uint tok = th / H, h = th % H;
  ulong base = (ulong(tok) * H + h) * vd;
  uint wbase = h * vd;
  uint i0 = li, i1 = li + 32u;

  float o0 = 0.0f, g0 = 0.0f, sg0 = 0.0f, v0 = 0.0f, dw0 = 0.0f;
  float o1 = 0.0f, g1 = 0.0f, sg1 = 0.0f, v1 = 0.0f, dw1 = 0.0f;
  float ss = 0.0f, dot_v = 0.0f;
  if (i0 < vd) {
    o0 = o[base + i0]; g0 = gate[base + i0]; sg0 = tm5_silu(g0);
    v0 = o0 * sg0;
    dw0 = dout[base + i0] * tm5_bf(w[wbase + i0]);
    ss += v0 * v0;
    dot_v += dw0 * v0;
  }
  if (i1 < vd) {
    o1 = o[base + i1]; g1 = gate[base + i1]; sg1 = tm5_silu(g1);
    v1 = o1 * sg1;
    dw1 = dout[base + i1] * tm5_bf(w[wbase + i1]);
    ss += v1 * v1;
    dot_v += dw1 * v1;
  }
  float inv = rsqrt(simd_sum(ss) / float(vd) + eps);
  float coeff = (simd_sum(dot_v) * inv * inv) / float(vd);
  if (i0 < vd) {
    float dv0 = (dw0 - v0 * coeff) * inv;
    do_buf[base + i0] = dv0 * sg0;
    dgate[base + i0] = dv0 * o0 * tm5_silu_grad(g0);
  }
  if (i1 < vd) {
    float dv1 = (dw1 - v1 * coeff) * inv;
    do_buf[base + i1] = dv1 * sg1;
    dgate[base + i1] = dv1 * o1 * tm5_silu_grad(g1);
  }
}

// Causal NoPE MQA attention training forward (F32 K/V, n_kv=1, n_heads=16, hd=256).
// Saves LSE[tok, head] = m + log(l) for exact backward.
// p: nh, hd, T, scale_bits
kernel void m5_dsa_train_fwd(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                             device const float *v [[buffer(2)]], device float *out [[buffer(3)]],
                             device float *lse [[buffer(4)]], constant uint *p [[buffer(30)]],
                             uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint nh = p[0], hd = p[1], T = p[2];
  float scale = as_type<float>(p[3]);
  uint th = gt.y;
  uint tok = th / nh, head = th % nh;
  if (tok >= T) return;
  uint lim = tok + 1u;
  const device float *qp = q + ulong(th) * hd + li * 8u;
  float4 q0 = float4(qp[0], qp[1], qp[2], qp[3]);
  float4 q1 = float4(qp[4], qp[5], qp[6], qp[7]);
  float4 a0 = float4(0.0f), a1 = float4(0.0f);
  float m = -INFINITY, l = 0.0f;
  for (uint j = 0u; j < lim; j++) {
    const device float *kp = k + ulong(j) * hd + li * 8u;
    float4 k0 = float4(kp[0], kp[1], kp[2], kp[3]);
    float4 k1 = float4(kp[4], kp[5], kp[6], kp[7]);
    float sc = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
    float mn = sc > m ? sc : m;
    float alpha = exp(m - mn);
    float w = exp(sc - mn);
    const device float *vp = v + ulong(j) * hd + li * 8u;
    float4 v0 = float4(vp[0], vp[1], vp[2], vp[3]);
    float4 v1 = float4(vp[4], vp[5], vp[6], vp[7]);
    a0 = a0 * alpha + v0 * w;
    a1 = a1 * alpha + v1 * w;
    l = l * alpha + w;
    m = mn;
  }
  float inv_l = 1.0f / l;
  device float *op = out + ulong(th) * hd + li * 8u;
  a0 *= inv_l; a1 *= inv_l;
  op[0] = a0.x; op[1] = a0.y; op[2] = a0.z; op[3] = a0.w;
  op[4] = a1.x; op[5] = a1.y; op[6] = a1.z; op[7] = a1.w;
  if (li == 0u) lse[th] = m + log(l);
}

// Causal NoPE MQA backward dQ: 1 simdgroup per (tok, head), zero atomics.
// p: nh, hd, T, scale_bits
kernel void m5_dsa_train_bwd_dq(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                                device const float *v [[buffer(2)]], device const float *o [[buffer(3)]],
                                device const float *lse [[buffer(4)]], device const float *do_buf [[buffer(5)]],
                                device float *dq [[buffer(6)]], constant uint *p [[buffer(30)]],
                                uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint nh = p[0], hd = p[1], T = p[2];
  float scale = as_type<float>(p[3]);
  uint th = gt.y;
  uint tok = th / nh;
  if (tok >= T) return;
  uint lim = tok + 1u;
  const device float *qp = q + ulong(th) * hd + li * 8u;
  const device float *op = o + ulong(th) * hd + li * 8u;
  const device float *dop = do_buf + ulong(th) * hd + li * 8u;
  float4 q0 = float4(qp[0], qp[1], qp[2], qp[3]);
  float4 q1 = float4(qp[4], qp[5], qp[6], qp[7]);
  float4 o0 = float4(op[0], op[1], op[2], op[3]);
  float4 o1 = float4(op[4], op[5], op[6], op[7]);
  float4 do0 = float4(dop[0], dop[1], dop[2], dop[3]);
  float4 do1 = float4(dop[4], dop[5], dop[6], dop[7]);
  float D_i = simd_sum(dot(do0, o0) + dot(do1, o1));
  float lse_i = lse[th];

  float4 dq0 = float4(0.0f), dq1 = float4(0.0f);
  for (uint j = 0u; j < lim; j++) {
    const device float *kp = k + ulong(j) * hd + li * 8u;
    const device float *vp = v + ulong(j) * hd + li * 8u;
    float4 k0 = float4(kp[0], kp[1], kp[2], kp[3]);
    float4 k1 = float4(kp[4], kp[5], kp[6], kp[7]);
    float4 v0 = float4(vp[0], vp[1], vp[2], vp[3]);
    float4 v1 = float4(vp[4], vp[5], vp[6], vp[7]);
    float sc = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
    float pij = exp(sc - lse_i);
    float dp = simd_sum(dot(do0, v0) + dot(do1, v1));
    float ds = pij * (dp - D_i) * scale;
    dq0 += k0 * ds;
    dq1 += k1 * ds;
  }
  device float *dqp = dq + ulong(th) * hd + li * 8u;
  dqp[0] = dq0.x; dqp[1] = dq0.y; dqp[2] = dq0.z; dqp[3] = dq0.w;
  dqp[4] = dq1.x; dqp[5] = dq1.y; dqp[6] = dq1.z; dqp[7] = dq1.w;
}

// Causal NoPE MQA backward dK & dV (n_kv=1): 1 simdgroup per key position j,
// summing across all query positions t = j..T-1 and all heads h = 0..nh-1. Zero atomics!
// p: nh, hd, T, scale_bits
kernel void m5_dsa_train_bwd_dkv(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                                 device const float *v [[buffer(2)]], device const float *o [[buffer(3)]],
                                 device const float *lse [[buffer(4)]], device const float *do_buf [[buffer(5)]],
                                 device float *dk [[buffer(6)]], device float *dv [[buffer(7)]],
                                 constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                 uint li [[thread_index_in_simdgroup]]) {
  uint nh = p[0], hd = p[1], T = p[2];
  float scale = as_type<float>(p[3]);
  uint j = gt.y;
  if (j >= T) return;
  const device float *kp = k + ulong(j) * hd + li * 8u;
  const device float *vp = v + ulong(j) * hd + li * 8u;
  float4 k0 = float4(kp[0], kp[1], kp[2], kp[3]);
  float4 k1 = float4(kp[4], kp[5], kp[6], kp[7]);
  float4 v0 = float4(vp[0], vp[1], vp[2], vp[3]);
  float4 v1 = float4(vp[4], vp[5], vp[6], vp[7]);
  float4 dk0 = float4(0.0f), dk1 = float4(0.0f);
  float4 dv0 = float4(0.0f), dv1 = float4(0.0f);

  for (uint t = j; t < T; t++) {
    for (uint h = 0u; h < nh; h++) {
      uint th = t * nh + h;
      const device float *qp = q + ulong(th) * hd + li * 8u;
      const device float *op = o + ulong(th) * hd + li * 8u;
      const device float *dop = do_buf + ulong(th) * hd + li * 8u;
      float4 q0 = float4(qp[0], qp[1], qp[2], qp[3]);
      float4 q1 = float4(qp[4], qp[5], qp[6], qp[7]);
      float4 o0 = float4(op[0], op[1], op[2], op[3]);
      float4 o1 = float4(op[4], op[5], op[6], op[7]);
      float4 do0 = float4(dop[0], dop[1], dop[2], dop[3]);
      float4 do1 = float4(dop[4], dop[5], dop[6], dop[7]);
      float sc = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
      float pij = exp(sc - lse[th]);
      float D_i = simd_sum(dot(do0, o0) + dot(do1, o1));
      float dp = simd_sum(dot(do0, v0) + dot(do1, v1));
      float ds = pij * (dp - D_i) * scale;
      dk0 += q0 * ds;
      dk1 += q1 * ds;
      dv0 += do0 * pij;
      dv1 += do1 * pij;
    }
  }
  device float *dkp = dk + ulong(j) * hd + li * 8u;
  device float *dvp = dv + ulong(j) * hd + li * 8u;
  dkp[0] = dk0.x; dkp[1] = dk0.y; dkp[2] = dk0.z; dkp[3] = dk0.w;
  dkp[4] = dk1.x; dkp[5] = dk1.y; dkp[6] = dk1.z; dkp[7] = dk1.w;
  dvp[0] = dv0.x; dvp[1] = dv0.y; dvp[2] = dv0.z; dvp[3] = dv0.w;
  dvp[4] = dv1.x; dvp[5] = dv1.y; dvp[6] = dv1.z; dvp[7] = dv1.w;
}

// Elementwise clamped squared-ReLU backward: dx = dy * clamped_relu2'(x_pre).
// p: total, clamp_scale_bits
kernel void m5_clamped_relu2_bwd(device const float *x_pre [[buffer(0)]], device const float *dy [[buffer(1)]],
                                 device float *dx [[buffer(2)]], constant uint *p [[buffer(30)]],
                                 uint t [[thread_position_in_grid]]) {
  if (t >= p[0]) return;
  dx[t] = dy[t] * tm5_clamped_relu2_grad(x_pre[t], as_type<float>(p[1]));
}

// BF16-weight RMSNorm backward (128 threads per token, for routed_norm_w on moe_latent=768).
// p: D, eps_bits
kernel void m5_rms_bf16_bwd(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                            device const float *dy [[buffer(2)]], device float *dx [[buffer(3)]],
                            constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh_ss[4];
  threadgroup float sh_dv[4];
  uint D = p[0];
  float eps = as_type<float>(p[1]);
  uint tok = gt.y;
  const device float *xp = x + ulong(tok) * D;
  const device float *dyp = dy + ulong(tok) * D;
  device float *dxp = dx + ulong(tok) * D;
  float ss = 0.0f, dot_v = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float xv = xp[i];
    ss += xv * xv;
    dot_v += dyp[i] * tm5_bf(w[i]) * xv;
  }
  ss = simd_sum(ss);
  dot_v = simd_sum(dot_v);
  if (li == 0u) {
    sh_ss[sg] = ss;
    sh_dv[sg] = dot_v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((sh_ss[0] + sh_ss[1] + sh_ss[2] + sh_ss[3]) / float(D) + eps);
  float coeff = ((sh_dv[0] + sh_dv[1] + sh_dv[2] + sh_dv[3]) * inv * inv) / float(D);
  for (uint i = tid; i < D; i += 128u) {
    dxp[i] = (dyp[i] * tm5_bf(w[i]) - xp[i] * coeff) * inv;
  }
}

// Training forward of OCP MXFP4 MoE w1: writes BOTH pre-activation `pre` and post-activation `act`.
// p: L, Eh, topk, clamp_scale_bits
kernel void m5_moe_mxfp4_w1_pre(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                device const float *z [[buffer(2)]], device const uint *eids [[buffer(3)]],
                                device float *pre_out [[buffer(4)]], device float *act_out [[buffer(5)]],
                                constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint li [[thread_index_in_simdgroup]]) {
  uint L = p[0], Eh = p[1], topk = p[2];
  float clamp_scale = as_type<float>(p[3]);
  uint rgrps = (Eh + 3u) >> 2;
  uint slot = gt.y / rgrps;
  uint row = (gt.y % rgrps) * 4u + sg;
  if (row >= Eh) return;
  uint tok = slot / topk;
  uint eid = eids[slot];
  if (eid == 0xFFFFFFFFu) return;
  uint ngrp = L >> 5;
  const device uchar *wr = w + (ulong(eid) * Eh + row) * (L >> 1);
  const device uchar *sr = s + (ulong(eid) * Eh + row) * ngrp;
  const device float4 *z4 = (const device float4 *)(z + ulong(tok) * L);
  uint g_sub = li >> 3;
  uint lane8 = li & 7u;
  float acc = 0.0f;
  for (uint g = g_sub; g < ngrp; g += 4u) {
    uint bo = (g << 4) + (lane8 << 1);
    uchar b0 = wr[bo], b1 = wr[bo + 1u];
    float4 zv = z4[(g << 3) + lane8];
    float sc = tm5_e8m0(sr[g]);
    float d = tm5_fp4(b0 & 15u) * zv.x + tm5_fp4(b0 >> 4) * zv.y
            + tm5_fp4(b1 & 15u) * zv.z + tm5_fp4(b1 >> 4) * zv.w;
    acc += d * sc;
  }
  acc = simd_sum(acc);
  if (li == 0u) {
    ulong idx = ulong(slot) * Eh + row;
    pre_out[idx] = acc;
    act_out[idx] = tm5_clamped_relu2_val(acc, clamp_scale);
  }
}

// Frozen MXFP4 MoE w2 backward fused with clamped_relu2':
// dmh[slot, col] = (ew[slot] * sum_{r=0..L-1} dylat[tok, r] * W2[eid, r, col]) * clamped_relu2'(pre[slot, col]).
// 1 simdgroup (32 threads) per (slot, 32-col tile): coalesced 16-byte loads, shared E8M0 scale!
// p: Eh, L, topk, clamp_scale_bits
kernel void m5_moe_mxfp4_w2_bwd(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                device const float *dylat [[buffer(2)]], device const uint *eids [[buffer(3)]],
                                device const float *ew [[buffer(4)]], device const float *pre [[buffer(5)]],
                                device float *dmh [[buffer(6)]], constant uint *p [[buffer(30)]],
                                uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint Eh = p[0], L = p[1], topk = p[2];
  float clamp_scale = as_type<float>(p[3]);
  uint cgrps = Eh >> 5;
  uint slot = gt.y / cgrps;
  uint g = gt.y % cgrps;
  uint col = (g << 5) + li;
  uint tok = slot / topk;
  uint eid = eids[slot];
  if (eid == 0xFFFFFFFFu) {
    dmh[ulong(slot) * Eh + col] = 0.0f;
    return;
  }
  float w_route = ew[slot];
  const device float *dyr = dylat + ulong(tok) * L;
  uint row_bytes = Eh >> 1;
  uint byte_off = (g << 4) + (li >> 1);
  bool hi_nib = (li & 1u) != 0u;
  const device uchar *we = w + ulong(eid) * L * row_bytes;
  const device uchar *se = s + ulong(eid) * L * cgrps;

  float acc = 0.0f;
  for (uint r = 0u; r < L; r++) {
    float dyv = dyr[r];
    if (dyv != 0.0f) {
      uchar b = we[ulong(r) * row_bytes + byte_off];
      float qv = tm5_fp4(hi_nib ? (b >> 4) : (b & 15u));
      float sc = tm5_e8m0(se[ulong(r) * cgrps + g]);
      acc += dyv * qv * sc;
    }
  }
  ulong idx = ulong(slot) * Eh + col;
  dmh[idx] = (acc * w_route) * tm5_clamped_relu2_grad(pre[idx], clamp_scale);
}

// Frozen MXFP4 MoE w1 backward:
// dlat[tok, col] = sum_{k=0..topk-1} sum_{r=0..Eh-1} dmh[tok*topk+k, r] * W1[eids[tok*topk+k], r, col].
// 1 simdgroup (32 threads) per (tok, 32-col tile): zero atomics, shared E8M0 scale!
// p: L, Eh, topk, T
kernel void m5_moe_mxfp4_w1_bwd(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                device const float *dmh [[buffer(2)]], device const uint *eids [[buffer(3)]],
                                device float *dlat [[buffer(4)]], constant uint *p [[buffer(30)]],
                                uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint L = p[0], Eh = p[1], topk = p[2], T = p[3];
  uint cgrps = L >> 5;
  uint tok = gt.y / cgrps;
  uint g = gt.y % cgrps;
  if (tok >= T) return;
  uint col = (g << 5) + li;
  uint row_bytes = L >> 1;
  uint byte_off = (g << 4) + (li >> 1);
  bool hi_nib = (li & 1u) != 0u;

  float acc = 0.0f;
  for (uint k = 0u; k < topk; k++) {
    uint slot = tok * topk + k;
    uint eid = eids[slot];
    if (eid == 0xFFFFFFFFu) continue;
    const device float *dmhr = dmh + ulong(slot) * Eh;
    const device uchar *we = w + ulong(eid) * Eh * row_bytes;
    const device uchar *se = s + ulong(eid) * Eh * cgrps;
    for (uint r = 0u; r < Eh; r++) {
      float dv = dmhr[r];
      if (dv != 0.0f) {
        uchar b = we[ulong(r) * row_bytes + byte_off];
        float qv = tm5_fp4(hi_nib ? (b >> 4) : (b & 15u));
        float sc = tm5_e8m0(se[ulong(r) * cgrps + g]);
        acc += dv * qv * sc;
      }
    }
  }
  dlat[ulong(tok) * L + col] = acc;
}

// ===== Mixed Hot MXFP4 / Cold MX2 MoE Training Forward & Backward (for portable Xo-Atlas-95B-A3B-MXFP4-MX2) =====

// p: L, Eh, topk, clamp_scale_bits
kernel void m5_moe_mixed_w1_pre(device const uchar *w_hot [[buffer(0)]], device const uchar *s_hot [[buffer(1)]],
                                device const uchar *w_cold [[buffer(2)]], device const half *s_cold [[buffer(3)]],
                                device const uint *eid_map [[buffer(4)]], device const float *z [[buffer(5)]],
                                device const uint *eids [[buffer(6)]], device float *pre_out [[buffer(7)]],
                                device float *act_out [[buffer(8)]], constant uint *p [[buffer(30)]],
                                uint2 gt [[thread_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint li [[thread_index_in_simdgroup]]) {
  uint L = p[0], Eh = p[1], topk = p[2];
  float clamp_scale = as_type<float>(p[3]);
  uint rgrps = (Eh + 3u) >> 2;
  uint slot = gt.y / rgrps;
  uint row = (gt.y % rgrps) * 4u + sg;
  if (row >= Eh) return;
  uint tok = slot / topk;
  uint eid = eids[slot];
  if (eid == 0xFFFFFFFFu) return;
  uint mp = eid_map[eid];
  uint leid = mp & 0x7FFFFFFFu;
  const device float4 *z4 = (const device float4 *)(z + ulong(tok) * L);
  float acc = 0.0f;
  if ((mp & 0x80000000u) == 0u) {
    uint ngrp = L >> 5;
    const device uchar *wr = w_hot + (ulong(leid) * Eh + row) * (L >> 1);
    const device uchar *sr = s_hot + (ulong(leid) * Eh + row) * ngrp;
    uint g_sub = li >> 3;
    uint lane8 = li & 7u;
    for (uint g = g_sub; g < ngrp; g += 4u) {
      uint bo = (g << 4) + (lane8 << 1);
      uchar b0 = wr[bo], b1 = wr[bo + 1u];
      float4 zv = z4[(g << 3) + lane8];
      float sc = tm5_e8m0(sr[g]);
      float d = tm5_fp4(b0 & 15u) * zv.x + tm5_fp4(b0 >> 4) * zv.y
              + tm5_fp4(b1 & 15u) * zv.z + tm5_fp4(b1 >> 4) * zv.w;
      acc += d * sc;
    }
  } else {
    uint ngrp64 = L >> 6;
    const device uchar *wr = w_cold + (ulong(leid) * Eh + row) * (L >> 2);
    const device half *sr = s_cold + (ulong(leid) * Eh + row) * ngrp64;
    uint g_sub = li >> 4;
    uint lane16 = li & 15u;
    for (uint g = g_sub; g < ngrp64; g += 2u) {
      uchar qb = wr[(g << 4) + lane16];
      float4 zv = z4[(g << 4) + lane16];
      float sc = float(sr[g]);
      float d = TM5_MX2_LUT[qb & 3u] * zv.x + TM5_MX2_LUT[(qb >> 2) & 3u] * zv.y
              + TM5_MX2_LUT[(qb >> 4) & 3u] * zv.z + TM5_MX2_LUT[(qb >> 6) & 3u] * zv.w;
      acc += d * sc;
    }
  }
  acc = simd_sum(acc);
  if (li == 0u) {
    ulong idx = ulong(slot) * Eh + row;
    pre_out[idx] = acc;
    act_out[idx] = tm5_clamped_relu2_val(acc, clamp_scale);
  }
}

// p: Eh, L, topk, clamp_scale_bits
kernel void m5_moe_mixed_w2_bwd(device const uchar *w_hot [[buffer(0)]], device const uchar *s_hot [[buffer(1)]],
                                device const uchar *w_cold [[buffer(2)]], device const half *s_cold [[buffer(3)]],
                                device const uint *eid_map [[buffer(4)]], device const float *dylat [[buffer(5)]],
                                device const uint *eids [[buffer(6)]], device const float *ew [[buffer(7)]],
                                device const float *pre [[buffer(8)]], device float *dmh [[buffer(9)]],
                                constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                uint li [[thread_index_in_simdgroup]]) {
  uint Eh = p[0], L = p[1], topk = p[2];
  float clamp_scale = as_type<float>(p[3]);
  uint cgrps = Eh >> 5;
  uint slot = gt.y / cgrps;
  uint g = gt.y % cgrps;
  uint col = (g << 5) + li;
  uint tok = slot / topk;
  uint eid = eids[slot];
  if (eid == 0xFFFFFFFFu) {
    dmh[ulong(slot) * Eh + col] = 0.0f;
    return;
  }
  float w_route = ew[slot];
  const device float *dyr = dylat + ulong(tok) * L;
  uint mp = eid_map[eid];
  uint leid = mp & 0x7FFFFFFFu;
  float acc = 0.0f;
  if ((mp & 0x80000000u) == 0u) {
    uint row_bytes = Eh >> 1;
    uint byte_off = (g << 4) + (li >> 1);
    bool hi_nib = (li & 1u) != 0u;
    const device uchar *we = w_hot + ulong(leid) * L * row_bytes;
    const device uchar *se = s_hot + ulong(leid) * L * cgrps;
    for (uint r = 0u; r < L; r++) {
      float dyv = dyr[r];
      if (dyv != 0.0f) {
        uchar b = we[ulong(r) * row_bytes + byte_off];
        float qv = tm5_fp4(hi_nib ? (b >> 4) : (b & 15u));
        float sc = tm5_e8m0(se[ulong(r) * cgrps + g]);
        acc += dyv * qv * sc;
      }
    }
  } else {
    uint ngrp64 = Eh >> 6;
    uint g64 = col >> 6;
    uint row_bytes = Eh >> 2;
    uint byte_off = col >> 2;
    uint shift2 = (col & 3u) << 1;
    const device uchar *we = w_cold + ulong(leid) * L * row_bytes;
    const device half *se = s_cold + ulong(leid) * L * ngrp64;
    for (uint r = 0u; r < L; r++) {
      float dyv = dyr[r];
      if (dyv != 0.0f) {
        uchar b = we[ulong(r) * row_bytes + byte_off];
        float qv = TM5_MX2_LUT[(b >> shift2) & 3u];
        float sc = float(se[ulong(r) * ngrp64 + g64]);
        acc += dyv * qv * sc;
      }
    }
  }
  ulong idx = ulong(slot) * Eh + col;
  dmh[idx] = (acc * w_route) * tm5_clamped_relu2_grad(pre[idx], clamp_scale);
}

// p: L, Eh, topk, T
kernel void m5_moe_mixed_w1_bwd(device const uchar *w_hot [[buffer(0)]], device const uchar *s_hot [[buffer(1)]],
                                device const uchar *w_cold [[buffer(2)]], device const half *s_cold [[buffer(3)]],
                                device const uint *eid_map [[buffer(4)]], device const float *dmh [[buffer(5)]],
                                device const uint *eids [[buffer(6)]], device float *dlat [[buffer(7)]],
                                constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                uint li [[thread_index_in_simdgroup]]) {
  uint L = p[0], Eh = p[1], topk = p[2], T = p[3];
  uint cgrps = L >> 5;
  uint tok = gt.y / cgrps;
  uint g = gt.y % cgrps;
  if (tok >= T) return;
  uint col = (g << 5) + li;
  float acc = 0.0f;
  for (uint k = 0u; k < topk; k++) {
    uint slot = tok * topk + k;
    uint eid = eids[slot];
    if (eid == 0xFFFFFFFFu) continue;
    const device float *dmhr = dmh + ulong(slot) * Eh;
    uint mp = eid_map[eid];
    uint leid = mp & 0x7FFFFFFFu;
    if ((mp & 0x80000000u) == 0u) {
      uint row_bytes = L >> 1;
      uint byte_off = (g << 4) + (li >> 1);
      bool hi_nib = (li & 1u) != 0u;
      const device uchar *we = w_hot + ulong(leid) * Eh * row_bytes;
      const device uchar *se = s_hot + ulong(leid) * Eh * cgrps;
      for (uint r = 0u; r < Eh; r++) {
        float dv = dmhr[r];
        if (dv != 0.0f) {
          uchar b = we[ulong(r) * row_bytes + byte_off];
          float qv = tm5_fp4(hi_nib ? (b >> 4) : (b & 15u));
          float sc = tm5_e8m0(se[ulong(r) * cgrps + g]);
          acc += dv * qv * sc;
        }
      }
    } else {
      uint ngrp64 = L >> 6;
      uint g64 = col >> 6;
      uint row_bytes = L >> 2;
      uint byte_off = col >> 2;
      uint shift2 = (col & 3u) << 1;
      const device uchar *we = w_cold + ulong(leid) * Eh * row_bytes;
      const device half *se = s_cold + ulong(leid) * Eh * ngrp64;
      for (uint r = 0u; r < Eh; r++) {
        float dv = dmhr[r];
        if (dv != 0.0f) {
          uchar b = we[ulong(r) * row_bytes + byte_off];
          float qv = TM5_MX2_LUT[(b >> shift2) & 3u];
          float sc = float(se[ulong(r) * ngrp64 + g64]);
          acc += dv * qv * sc;
        }
      }
    }
  }
  dlat[ulong(tok) * L + col] = acc;
}

// Analytical backward through top-k sigmoid-normalized MoE router:
//   ew[t, k] = routed_scale * s_k / sum_j s_j,  s_k = sigmoid(rlog[t, eid_k])
//   ylat[t, :] = sum_k ew[t, k] * w2part[t*topk+k, :]
//   g_k = <dylat[t, :], w2part[t*topk+k, :]>
//   d_sk = (routed_scale * g_k - sum_j ew[t, j] * g_j) / sum_j s_j
//   drlog[t, eid_k] = d_sk * s_k * (1 - s_k)   (0 for inactive experts)
// 1 simdgroup (32 threads) per token.
// p: E, L, topk, T, routed_scale_bits
kernel void m5_router_bwd(device const float *dylat [[buffer(0)]], device const float *w2part [[buffer(1)]],
                          device const float *rlog [[buffer(2)]], device const uint *eids [[buffer(3)]],
                          device const float *ew [[buffer(4)]], device float *drlog [[buffer(5)]],
                          constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                          uint li [[thread_index_in_simdgroup]]) {
  uint E = p[0], L = p[1], topk = p[2], T = p[3];
  float rscale = as_type<float>(p[4]);
  uint tok = gt.y;
  if (tok >= T) return;

  device float *dr = drlog + ulong(tok) * E;
  for (uint e = li; e < E; e += 32u) {
    dr[e] = 0.0f;
  }

  const device float *dy = dylat + ulong(tok) * L;
  const device float *rl = rlog + ulong(tok) * E;
  uint active_e[16];
  float active_s[16];
  float active_g[16];
  uint n_act = 0u;
  float sum_s = 0.0f;
  float dot_ew_g = 0.0f;

  for (uint k = 0u; k < topk && k < 16u; k++) {
    uint slot = tok * topk + k;
    uint eid = eids[slot];
    if (eid >= E) continue;
    const device float *wp = w2part + ulong(slot) * L;
    float part = 0.0f;
    for (uint l = li; l < L; l += 32u) {
      part += dy[l] * wp[l];
    }
    float gk = simd_sum(part);
    if (li == 0u) {
      float sk = 1.0f / (1.0f + exp(-rl[eid]));
      active_e[n_act] = eid;
      active_s[n_act] = sk;
      active_g[n_act] = gk;
      n_act++;
      sum_s += sk;
      dot_ew_g += ew[slot] * gk;
    }
  }

  if (li == 0u && sum_s > 0.0f) {
    float inv_s = 1.0f / sum_s;
    for (uint i = 0u; i < n_act; i++) {
      float d_sk = (rscale * active_g[i] - dot_ew_g) * inv_s;
      float sk = active_s[i];
      dr[active_e[i]] = d_sk * sk * (1.0f - sk);
    }
  }
}
