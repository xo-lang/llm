#include <metal_stdlib>
using namespace metal;

static inline float df2_bf(ushort v) {
  return as_type<float>(uint(v) << 16);
}

static inline float df2_silu(float x) {
  return x / (1.0f + exp(-x));
}

// Copy [n_rows, H] target hidden state into taps[row, tap_idx * H .. (tap_idx + 1) * H].
// p: n_rows, H, n_taps, tap_idx
kernel void m5_df2_copy_tap(device const float *src [[buffer(0)]], device float *taps [[buffer(1)]],
                            constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint n_rows = p[0], H = p[1], n_taps = p[2], tap_idx = p[3];
  if (t >= n_rows * H) return;
  uint row = t / H, col = t % H;
  taps[ulong(row) * (n_taps * H) + ulong(tap_idx) * H + col] = src[t];
}

// Quantize BF16 weight matrix [M, K] -> 8-bit affine (gs=64, F16 scales/biases) on GPU.
// 1 threadgroup (64 threads) per (row, group). p: M, K
kernel void m5_df2_bf16_to_q8(device const ushort *src [[buffer(0)]], device uchar *qw [[buffer(1)]],
                              device half *qs [[buffer(2)]], device half *qb [[buffer(3)]],
                              constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh_min[2];
  threadgroup float sh_max[2];
  uint M = p[0], K = p[1];
  uint ngrp = K >> 6;
  uint rg = gt.y;
  uint row = rg / ngrp, g = rg % ngrp;
  if (row >= M) return;
  ulong idx = ulong(row) * K + (g << 6) + tid;
  float v = df2_bf(src[idx]);
  float mn = simd_min(v);
  float mx = simd_max(v);
  if (li == 0u) { sh_min[sg] = mn; sh_max[sg] = mx; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gmin = min(sh_min[0], sh_min[1]);
  float gmax = max(sh_max[0], sh_max[1]);
  float sc = (gmax - gmin) / 255.0f;
  if (sc < 1e-8f) sc = 1e-8f;
  float inv_sc = 1.0f / sc;
  int q = int(rint((v - gmin) * inv_sc));
  if (q < 0) q = 0;
  if (q > 255) q = 255;
  qw[idx] = uchar(q);
  if (tid == 0u) {
    qs[ulong(row) * ngrp + g] = half(sc);
    qb[ulong(row) * ngrp + g] = half(gmin);
  }
}

// 8-bit affine (gs=64, F16 scales/biases) matmul: Y[T, M] = X[T, K] @ W[M, K]^T.
// 128 threads (4 simdgroups = 4 output rows) per TG; tiles up to 8 tokens per TG.
// grid: (128 * ((T+7)/8), (M+3)/4), tg: 128. p: T, M, K
kernel void m5_df2_q8_mm(device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                         device const half *s [[buffer(2)]], device const half *b [[buffer(3)]],
                         device float *y [[buffer(4)]], constant uint *p [[buffer(30)]],
                         uint2 gt [[thread_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint li [[thread_index_in_simdgroup]]) {
  uint T = p[0], M = p[1], K = p[2];
  uint tb = gt.x >> 7;
  uint t0 = tb * 8u;
  uint row = gt.y * 4u + sg;
  if (row >= M || t0 >= T) return;
  uint nt = min(8u, T - t0);
  uint ngrp = K >> 6;
  const device uchar *wr = w + ulong(row) * K;
  const device half *sr = s + ulong(row) * ngrp;
  const device half *br = b + ulong(row) * ngrp;

  float acc[8];
  for (uint j = 0; j < 8u; j++) acc[j] = 0.0f;

  for (uint g = 0; g < ngrp; g++) {
    float sc = float(sr[g]);
    float bi = float(br[g]);
    uint c0 = (g << 6) + li * 2u;
    float w0 = float(wr[c0]) * sc + bi;
    float w1 = float(wr[c0 + 1u]) * sc + bi;
    for (uint j = 0; j < nt; j++) {
      const device float *xr = x + ulong(t0 + j) * K + c0;
      acc[j] += xr[0] * w0 + xr[1] * w1;
    }
  }
  for (uint j = 0; j < nt; j++) {
    float sum = simd_sum(acc[j]);
    if (li == 0u) y[ulong(t0 + j) * M + row] = sum;
  }
}

// Standard RMSNorm with BF16 weight: out[t, d] = x * rsqrt(mean(x^2) + eps) * bf(w[d]).
// 128 threads per token (gt.y = tok). p: T, H, eps_bits
kernel void m5_df2_rms(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                       device float *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                       uint2 gt [[thread_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh[4];
  uint T = p[0], H = p[1];
  float eps = as_type<float>(p[2]);
  uint tok = gt.y;
  if (tok >= T) return;
  const device float *xr = x + ulong(tok) * H;
  device float *yr = out + ulong(tok) * H;
  float ss = 0.0f;
  for (uint i = tid; i < H; i += 128u) { float v = xr[i]; ss += v * v; }
  ss = simd_sum(ss);
  if (li == 0u) sh[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((sh[0] + sh[1] + sh[2] + sh[3]) / float(H) + eps);
  for (uint i = tid; i < H; i += 128u) {
    yr[i] = xr[i] * inv * df2_bf(w[i]);
  }
}

// Build DFlash 2 block input x[0..B-1, H]:
//   row 0: dequantize target M5 Q8 embed_tokens[anchor_tok]
//   rows 1..B-1: if use_mask_emb != 0 -> mask_emb[d] + pos_emb[(row-1)*H + d]
//                else -> dequantize embed_tokens[mask_id]
// 1 thread per (row, d). p: B, H, anchor_tok, mask_id, use_mask_emb
kernel void m5_df2_embed_block(device const uchar *ew [[buffer(0)]], device const half *es [[buffer(1)]],
                               device const half *eb [[buffer(2)]], device const ushort *mask_emb [[buffer(3)]],
                               device const ushort *pos_emb [[buffer(4)]], device float *out [[buffer(5)]],
                               constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint B = p[0], H = p[1], anchor = p[2], mask_id = p[3], use_me = p[4];
  if (t >= B * H) return;
  uint row = t / H, d = t % H;
  if (row == 0u || use_me == 0u) {
    uint tid = (row == 0u) ? anchor : mask_id;
    uint ngrp = H >> 6;
    uint g = d >> 6;
    float sc = float(es[ulong(tid) * ngrp + g]);
    float bi = float(eb[ulong(tid) * ngrp + g]);
    out[t] = float(ew[ulong(tid) * H + d]) * sc + bi;
  } else {
    out[t] = df2_bf(mask_emb[d]) + df2_bf(pos_emb[ulong(row - 1u) * H + d]);
  }
}

// Per-head Q/K RMSNorm + NeoX RoPE + write K/V into FP16 sliding ring cache.
// 1 simdgroup (32 threads) per head (0..n_head-1 for Q, n_head..n_head+n_kv-1 for K/V), gt.y = tok.
// When n_head == 0, only commits K/V (for context tap commit).
// p: T, n_head, n_kv, hd, pos0, cap, eps_bits, theta_bits
kernel void m5_df2_qk_ring(device float *q_buf [[buffer(0)]], device const float *k_buf [[buffer(1)]],
                           device const float *v_buf [[buffer(2)]], device const ushort *qn [[buffer(3)]],
                           device const ushort *kn [[buffer(4)]], device half *k_ring [[buffer(5)]],
                           device half *v_ring [[buffer(6)]], constant uint *p [[buffer(30)]],
                           uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint T = p[0], nh = p[1], nkv = p[2], hd = p[3], pos0 = p[4], cap = p[5];
  float eps = as_type<float>(p[6]);
  float theta = as_type<float>(p[7]);
  uint tok = gt.y;
  uint hidx = gt.x >> 5;
  if (tok >= T || hidx >= nh + nkv) return;
  uint half_hd = hd >> 1;
  float pos = float(pos0 + tok);

  if (hidx < nh) {
    device float *qp = q_buf + (ulong(tok) * nh + hidx) * hd;
    float ss = 0.0f;
    for (uint i = li; i < hd; i += 32u) { float v = qp[i]; ss += v * v; }
    float inv = rsqrt(simd_sum(ss) / float(hd) + eps);
    for (uint i = li; i < half_hd; i += 32u) {
      float x0 = qp[i] * inv * df2_bf(qn[i]);
      float x1 = qp[i + half_hd] * inv * df2_bf(qn[i + half_hd]);
      float ang = pos / pow(theta, float(2u * i) / float(hd));
      float c = cos(ang), s = sin(ang);
      qp[i] = x0 * c - x1 * s;
      qp[i + half_hd] = x0 * s + x1 * c;
    }
  } else {
    uint kh = hidx - nh;
    const device float *kp = k_buf + (ulong(tok) * nkv + kh) * hd;
    const device float *vp = v_buf + (ulong(tok) * nkv + kh) * hd;
    uint rpos = (pos0 + tok) % cap;
    device half *kd = k_ring + (ulong(rpos) * nkv + kh) * hd;
    device half *vd = v_ring + (ulong(rpos) * nkv + kh) * hd;
    float ss = 0.0f;
    for (uint i = li; i < hd; i += 32u) { float v = kp[i]; ss += v * v; }
    float inv = rsqrt(simd_sum(ss) / float(hd) + eps);
    for (uint i = li; i < half_hd; i += 32u) {
      float x0 = kp[i] * inv * df2_bf(kn[i]);
      float x1 = kp[i + half_hd] * inv * df2_bf(kn[i + half_hd]);
      float ang = pos / pow(theta, float(2u * i) / float(hd));
      float c = cos(ang), s = sin(ang);
      kd[i] = half(x0 * c - x1 * s);
      kd[i + half_hd] = half(x0 * s + x1 * c);
    }
    for (uint i = li; i < hd; i += 32u) {
      vd[i] = half(vp[i]);
    }
  }
}

// Causal GQA attention over FP16 sliding ring KV cache for B block tokens (hd=128 -> 4 floats/lane).
// 1 simdgroup (32 threads) per (tok, head): grid (nh * 32, B), tg 32.
// p: B, nh, nkv, hd, pos, min_pos, window, cap
kernel void m5_df2_gqa(device const float *q [[buffer(0)]], device const half *k_ring [[buffer(1)]],
                       device const half *v_ring [[buffer(2)]], device float *out [[buffer(3)]],
                       constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                       uint li [[thread_index_in_simdgroup]]) {
  uint B = p[0], nh = p[1], nkv = p[2], hd = p[3];
  uint pos = p[4], min_pos = p[5], win = p[6], cap = p[7];
  uint tok = gt.y;
  uint head = gt.x >> 5;
  if (tok >= B || head >= nh) return;
  uint kh = head / (nh / nkv);
  uint qpos = pos + tok;
  uint start = (qpos > win) ? max(min_pos, qpos - win) : min_pos;
  float scale = rsqrt(float(hd));

  const device float *qp = q + (ulong(tok) * nh + head) * hd + li * 4u;
  float4 qv = float4(qp[0], qp[1], qp[2], qp[3]);
  float4 acc = float4(0.0f);
  float m = -INFINITY;
  float l = 0.0f;

  for (uint j = start; j <= qpos; j++) {
    uint rj = j % cap;
    const device half *kp = k_ring + (ulong(rj) * nkv + kh) * hd + li * 4u;
    float4 kv = float4(float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3]));
    float sc = simd_sum(dot(qv, kv)) * scale;
    float mn = sc > m ? sc : m;
    float alpha = exp(m - mn);
    float w = exp(sc - mn);
    const device half *vp = v_ring + (ulong(rj) * nkv + kh) * hd + li * 4u;
    float4 vv = float4(float(vp[0]), float(vp[1]), float(vp[2]), float(vp[3]));
    acc = acc * alpha + vv * w;
    l = l * alpha + w;
    m = mn;
  }
  float inv_l = 1.0f / l;
  device float *op = out + (ulong(tok) * nh + head) * hd + li * 4u;
  acc *= inv_l;
  op[0] = acc.x; op[1] = acc.y; op[2] = acc.z; op[3] = acc.w;
}

// Elementwise SwiGLU: out[i] = silu(gate[i]) * up[i]. p: total
kernel void m5_df2_swiglu(device const float *g [[buffer(0)]], device const float *u [[buffer(1)]],
                          device float *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                          uint t [[thread_position_in_grid]]) {
  if (t >= p[0]) return;
  out[t] = df2_silu(g[t]) * u[t];
}

// Shortlisted M5 Q8 lm_head projection for d1 = B - 1 draft slots (d1 <= 7).
// 128 threads (4 simdgroups = 4 vocab rows) per TG.
// x: [d1, H], w/s/b: M5 Q8 lm_head, sl: [n_rows] uint (or unused if use_sl==0), out: [d1, n_rows].
// p: d1, H, n_rows, use_sl
// Shortlisted F16-scale Q8 lm_head projection for d1 tokens (2-row/simdgroup = 8 rows/TG for d1=2,3).
// Grid: gx = 128 * ceil(d1 / 8), gy = (n_rows + 7) / 8, tg = 128. p: d1, H, n_rows, use_sl
kernel void m5_df2_head_sl_b2(device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                              device const half *s [[buffer(2)]], device const half *b [[buffer(3)]],
                              device const uint *sl [[buffer(4)]], device float *out [[buffer(5)]],
                              constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint li [[thread_index_in_simdgroup]]) {
  uint d1 = p[0], H = p[1], n_rows = p[2], use_sl = p[3];
  uint r0 = gt.y * 8u + sg * 2u;
  if (r0 >= n_rows) return;
  uint r1 = min(r0 + 1u, n_rows - 1u);
  bool has1 = (r0 + 1u) < n_rows;
  uint t0 = (gt.x >> 7) * 8u;
  if (t0 >= d1) return;
  uint tn = min(8u, d1 - t0);
  uint vrow0 = (use_sl != 0u) ? sl[r0] : r0;
  uint vrow1 = (use_sl != 0u) ? sl[r1] : r1;
  uint ngrp = H >> 6;
  const device uint4 *w16_0 = (const device uint4 *)(w + ulong(vrow0) * H);
  const device uint4 *w16_1 = (const device uint4 *)(w + ulong(vrow1) * H);
  const device half *sr0 = s + ulong(vrow0) * ngrp, *br0 = b + ulong(vrow0) * ngrp;
  const device half *sr1 = s + ulong(vrow1) * ngrp, *br1 = b + ulong(vrow1) * ngrp;
  const device float4 *x4 = (const device float4 *)x;
  uint h4 = H >> 2;
  uint g_sub8 = li >> 2;
  uint l4 = li & 3u;

  if (tn == 2u) {
    float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
    for (uint g = g_sub8; g < ngrp; g += 8u) {
      uint idx = (g << 2) + l4;
      uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
      float sc0 = float(sr0[g]), bi0 = float(br0[g]);
      float sc1 = float(sr1[g]), bi1 = float(br1[g]);
      uint base4 = (g << 4) + (l4 << 2);
      ulong o0 = ulong(t0 + 0u) * h4 + base4;
      ulong o1 = ulong(t0 + 1u) * h4 + base4;
      float4 x00 = x4[o0], x01 = x4[o0 + 1u], x02 = x4[o0 + 2u], x03 = x4[o0 + 3u];
      float4 x10 = x4[o1], x11 = x4[o1 + 1u], x12 = x4[o1 + 2u], x13 = x4[o1 + 3u];
      float4 w00 = float4(as_type<uchar4>(qw0.x)) * sc0 + bi0, w01 = float4(as_type<uchar4>(qw0.y)) * sc0 + bi0,
             w02 = float4(as_type<uchar4>(qw0.z)) * sc0 + bi0, w03 = float4(as_type<uchar4>(qw0.w)) * sc0 + bi0;
      a0 += dot(w00, x00) + dot(w01, x01) + dot(w02, x02) + dot(w03, x03);
      a1 += dot(w00, x10) + dot(w01, x11) + dot(w02, x12) + dot(w03, x13);
      float4 w10 = float4(as_type<uchar4>(qw1.x)) * sc1 + bi1, w11 = float4(as_type<uchar4>(qw1.y)) * sc1 + bi1,
             w12 = float4(as_type<uchar4>(qw1.z)) * sc1 + bi1, w13 = float4(as_type<uchar4>(qw1.w)) * sc1 + bi1;
      b0 += dot(w10, x00) + dot(w11, x01) + dot(w12, x02) + dot(w13, x03);
      b1 += dot(w10, x10) + dot(w11, x11) + dot(w12, x12) + dot(w13, x13);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); b0 = simd_sum(b0); b1 = simd_sum(b1);
    if (li == 0u) {
      out[ulong(t0 + 0u) * n_rows + r0] = a0; out[ulong(t0 + 1u) * n_rows + r0] = a1;
      if (has1) { out[ulong(t0 + 0u) * n_rows + r1] = b0; out[ulong(t0 + 1u) * n_rows + r1] = b1; }
    }
    return;
  }
  if (tn == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
    for (uint g = g_sub8; g < ngrp; g += 8u) {
      uint idx = (g << 2) + l4;
      uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
      float sc0 = float(sr0[g]), bi0 = float(br0[g]);
      float sc1 = float(sr1[g]), bi1 = float(br1[g]);
      uint base4 = (g << 4) + (l4 << 2);
      ulong o0 = ulong(t0 + 0u) * h4 + base4;
      ulong o1 = ulong(t0 + 1u) * h4 + base4;
      ulong o2 = ulong(t0 + 2u) * h4 + base4;
      float4 x00 = x4[o0], x01 = x4[o0 + 1u], x02 = x4[o0 + 2u], x03 = x4[o0 + 3u];
      float4 x10 = x4[o1], x11 = x4[o1 + 1u], x12 = x4[o1 + 2u], x13 = x4[o1 + 3u];
      float4 x20 = x4[o2], x21 = x4[o2 + 1u], x22 = x4[o2 + 2u], x23 = x4[o2 + 3u];
      float4 w00 = float4(as_type<uchar4>(qw0.x)) * sc0 + bi0, w01 = float4(as_type<uchar4>(qw0.y)) * sc0 + bi0,
             w02 = float4(as_type<uchar4>(qw0.z)) * sc0 + bi0, w03 = float4(as_type<uchar4>(qw0.w)) * sc0 + bi0;
      a0 += dot(w00, x00) + dot(w01, x01) + dot(w02, x02) + dot(w03, x03);
      a1 += dot(w00, x10) + dot(w01, x11) + dot(w02, x12) + dot(w03, x13);
      a2 += dot(w00, x20) + dot(w01, x21) + dot(w02, x22) + dot(w03, x23);
      float4 w10 = float4(as_type<uchar4>(qw1.x)) * sc1 + bi1, w11 = float4(as_type<uchar4>(qw1.y)) * sc1 + bi1,
             w12 = float4(as_type<uchar4>(qw1.z)) * sc1 + bi1, w13 = float4(as_type<uchar4>(qw1.w)) * sc1 + bi1;
      b0 += dot(w10, x00) + dot(w11, x01) + dot(w12, x02) + dot(w13, x03);
      b1 += dot(w10, x10) + dot(w11, x11) + dot(w12, x12) + dot(w13, x13);
      b2 += dot(w10, x20) + dot(w11, x21) + dot(w12, x22) + dot(w13, x23);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2);
    if (li == 0u) {
      out[ulong(t0 + 0u) * n_rows + r0] = a0; out[ulong(t0 + 1u) * n_rows + r0] = a1; out[ulong(t0 + 2u) * n_rows + r0] = a2;
      if (has1) { out[ulong(t0 + 0u) * n_rows + r1] = b0; out[ulong(t0 + 1u) * n_rows + r1] = b1; out[ulong(t0 + 2u) * n_rows + r1] = b2; }
    }
    return;
  }
  float acc0[8], acc1[8];
  for (uint j = 0u; j < 8u; j++) { acc0[j] = 0.0f; acc1[j] = 0.0f; }
  for (uint g = g_sub8; g < ngrp; g += 8u) {
    uint idx = (g << 2) + l4;
    uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
    float sc0 = float(sr0[g]), bi0 = float(br0[g]);
    float sc1 = float(sr1[g]), bi1 = float(br1[g]);
    uint base4 = (g << 4) + (l4 << 2);
    float4 w00 = float4(as_type<uchar4>(qw0.x)) * sc0 + bi0, w01 = float4(as_type<uchar4>(qw0.y)) * sc0 + bi0,
           w02 = float4(as_type<uchar4>(qw0.z)) * sc0 + bi0, w03 = float4(as_type<uchar4>(qw0.w)) * sc0 + bi0;
    float4 w10 = float4(as_type<uchar4>(qw1.x)) * sc1 + bi1, w11 = float4(as_type<uchar4>(qw1.y)) * sc1 + bi1,
           w12 = float4(as_type<uchar4>(qw1.z)) * sc1 + bi1, w13 = float4(as_type<uchar4>(qw1.w)) * sc1 + bi1;
    for (uint j = 0u; j < tn; j++) {
      ulong oj = ulong(t0 + j) * h4 + base4;
      float4 x0 = x4[oj], x1 = x4[oj + 1u], x2 = x4[oj + 2u], x3 = x4[oj + 3u];
      acc0[j] += dot(w00, x0) + dot(w01, x1) + dot(w02, x2) + dot(w03, x3);
      acc1[j] += dot(w10, x0) + dot(w11, x1) + dot(w12, x2) + dot(w13, x3);
    }
  }
  for (uint j = 0u; j < tn; j++) {
    float va = simd_sum(acc0[j]), vb = simd_sum(acc1[j]);
    if (li == 0u) {
      out[ulong(t0 + j) * n_rows + r0] = va;
      if (has1) out[ulong(t0 + j) * n_rows + r1] = vb;
    }
  }
}

// Shortlisted F16-scale Q8 lm_head projection for d1 tokens (tiled 8 tokens per x-tile).
// Grid: gx = 128 * ceil(d1 / 8), gy = (n_rows + 3) / 4, tg = 128. p: d1, H, n_rows, use_sl
kernel void m5_df2_head_sl(device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                           device const half *s [[buffer(2)]], device const half *b [[buffer(3)]],
                           device const uint *sl [[buffer(4)]], device float *out [[buffer(5)]],
                           constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint li [[thread_index_in_simdgroup]]) {
  uint d1 = p[0], H = p[1], n_rows = p[2], use_sl = p[3];
  uint r = gt.y * 4u + sg;
  if (r >= n_rows) return;
  uint t0 = (gt.x >> 7) * 8u;
  if (t0 >= d1) return;
  uint tn = min(8u, d1 - t0);
  uint vrow = (use_sl != 0u) ? sl[r] : r;
  uint ngrp = H >> 6;
  const device uint4 *w16 = (const device uint4 *)(w + ulong(vrow) * H);
  const device half *sr = s + ulong(vrow) * ngrp;
  const device half *br = b + ulong(vrow) * ngrp;
  const device float4 *x4 = (const device float4 *)x;
  uint h4 = H >> 2;
  uint g_sub8 = li >> 2;
  uint l4 = li & 3u;

  if (tn == 2u) {
    float a0 = 0.0f, a1 = 0.0f;
    for (uint g = g_sub8; g < ngrp; g += 8u) {
      uint4 qw = w16[(g << 2) + l4];
      float sc = float(sr[g]), bi = float(br[g]);
      uint base4 = (g << 4) + (l4 << 2);
      uchar4 b0 = as_type<uchar4>(qw.x), b1 = as_type<uchar4>(qw.y),
             b2 = as_type<uchar4>(qw.z), b3 = as_type<uchar4>(qw.w);
      float4 wf0 = float4(b0) * sc + bi, wf1 = float4(b1) * sc + bi,
             wf2 = float4(b2) * sc + bi, wf3 = float4(b3) * sc + bi;
      ulong o0 = ulong(t0 + 0u) * h4 + base4;
      ulong o1 = ulong(t0 + 1u) * h4 + base4;
      a0 += dot(wf0, x4[o0]) + dot(wf1, x4[o0 + 1u]) + dot(wf2, x4[o0 + 2u]) + dot(wf3, x4[o0 + 3u]);
      a1 += dot(wf0, x4[o1]) + dot(wf1, x4[o1 + 1u]) + dot(wf2, x4[o1 + 2u]) + dot(wf3, x4[o1 + 3u]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (li == 0u) {
      out[ulong(t0 + 0u) * n_rows + r] = a0;
      out[ulong(t0 + 1u) * n_rows + r] = a1;
    }
    return;
  }
  if (tn == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint g = g_sub8; g < ngrp; g += 8u) {
      uint4 qw = w16[(g << 2) + l4];
      float sc = float(sr[g]), bi = float(br[g]);
      uint base4 = (g << 4) + (l4 << 2);
      uchar4 b0 = as_type<uchar4>(qw.x), b1 = as_type<uchar4>(qw.y),
             b2 = as_type<uchar4>(qw.z), b3 = as_type<uchar4>(qw.w);
      float4 wf0 = float4(b0) * sc + bi, wf1 = float4(b1) * sc + bi,
             wf2 = float4(b2) * sc + bi, wf3 = float4(b3) * sc + bi;
      ulong o0 = ulong(t0 + 0u) * h4 + base4;
      ulong o1 = ulong(t0 + 1u) * h4 + base4;
      ulong o2 = ulong(t0 + 2u) * h4 + base4;
      a0 += dot(wf0, x4[o0]) + dot(wf1, x4[o0 + 1u]) + dot(wf2, x4[o0 + 2u]) + dot(wf3, x4[o0 + 3u]);
      a1 += dot(wf0, x4[o1]) + dot(wf1, x4[o1 + 1u]) + dot(wf2, x4[o1 + 2u]) + dot(wf3, x4[o1 + 3u]);
      a2 += dot(wf0, x4[o2]) + dot(wf1, x4[o2 + 1u]) + dot(wf2, x4[o2 + 2u]) + dot(wf3, x4[o2 + 3u]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    if (li == 0u) {
      out[ulong(t0 + 0u) * n_rows + r] = a0;
      out[ulong(t0 + 1u) * n_rows + r] = a1;
      out[ulong(t0 + 2u) * n_rows + r] = a2;
    }
    return;
  }

  float acc[8];
  for (uint j = 0; j < 8u; j++) acc[j] = 0.0f;

  for (uint g = g_sub8; g < ngrp; g += 8u) {
    uint4 qw = w16[(g << 2) + l4];
    float sc = float(sr[g]), bi = float(br[g]);
    uint base4 = (g << 4) + (l4 << 2);
    uchar4 b0 = as_type<uchar4>(qw.x), b1 = as_type<uchar4>(qw.y),
           b2 = as_type<uchar4>(qw.z), b3 = as_type<uchar4>(qw.w);
    float4 wf0 = float4(b0) * sc + bi, wf1 = float4(b1) * sc + bi,
           wf2 = float4(b2) * sc + bi, wf3 = float4(b3) * sc + bi;
    for (uint j = 0; j < tn; j++) {
      ulong off = ulong(t0 + j) * h4 + base4;
      acc[j] += dot(wf0, x4[off]) + dot(wf1, x4[off + 1u]) + dot(wf2, x4[off + 2u]) + dot(wf3, x4[off + 3u]);
    }
  }
  for (uint j = 0; j < tn; j++) {
    float sum = simd_sum(acc[j]);
    if (li == 0u) out[ulong(t0 + j) * n_rows + r] = sum;
  }
}

// Per-row argmax + softmax max-prob confidence over [d1, n_rows], mapped via shortlist.
// 1 TG of 256 threads per row (gt.y = row). p: d1, n_rows, use_sl
kernel void m5_df2_argmax_rows(device const float *logits [[buffer(0)]], device const uint *sl [[buffer(1)]],
                               device uint *out_ids [[buffer(2)]], device float *out_conf [[buffer(3)]],
                               constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh_v[8];
  threadgroup uint sh_i[8];
  threadgroup float sh_s[8];
  uint d1 = p[0], n_rows = p[1], use_sl = p[2];
  uint row = gt.y;
  if (row >= d1) return;
  const device float *lr = logits + ulong(row) * n_rows;

  float bv = -INFINITY;
  uint bi = 0u;
  for (uint i = tid; i < n_rows; i += 256u) {
    float v = lr[i];
    if (v > bv) { bv = v; bi = i; }
  }
  float mv = simd_max(bv);
  uint mi = simd_min(bv == mv ? bi : 0xFFFFFFFFu);
  if (li == 0u) { sh_v[sg] = mv; sh_i[sg] = mi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = li < 8u ? sh_v[li] : -INFINITY;
    uint idx = li < 8u ? sh_i[li] : 0xFFFFFFFFu;
    float gv = simd_max(v);
    uint gi = simd_min(v == gv ? idx : 0xFFFFFFFFu);
    if (li == 0u) { sh_v[0] = gv; sh_i[0] = gi; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gmax = sh_v[0];
  uint gidx = sh_i[0];

  float es = 0.0f;
  for (uint i = tid; i < n_rows; i += 256u) {
    es += exp(lr[i] - gmax);
  }
  es = simd_sum(es);
  if (li == 0u) sh_s[sg] = es;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float s0 = li < 8u ? sh_s[li] : 0.0f;
    float gsum = simd_sum(s0);
    if (li == 0u) {
      out_ids[row] = (use_sl != 0u) ? sl[gidx] : gidx;
      out_conf[row] = 1.0f / gsum;
    }
  }
}
