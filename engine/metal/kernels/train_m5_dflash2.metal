#include <metal_stdlib>
using namespace metal;

static inline float tdf2_silu(float x) {
  return x / (1.0f + exp(-x));
}

// Copy [n_rows, H] target hidden state into full sequence taps[p0 + row, tap_idx * H ..].
// p: n_rows, H, n_taps, tap_idx, p0
kernel void tdf2_copy_tap_at(device const float *src [[buffer(0)]], device float *taps [[buffer(1)]],
                             constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint n_rows = p[0], H = p[1], n_taps = p[2], tap_idx = p[3], p0 = p[4];
  if (t >= n_rows * H) return;
  uint row = t / H, col = t % H;
  taps[ulong(p0 + row) * (n_taps * H) + ulong(tap_idx) * H + col] = src[t];
}

// Transpose float [R, C] -> half [C, R] for Metal 4 NAX TensorOps qwmmhh backward.
// p: R, C
kernel void tdf2_f32_t_f16(device const float *src [[buffer(0)]], device half *dst [[buffer(1)]],
                           constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint R = p[0], C = p[1];
  if (t >= R * C) return;
  uint r = t / C, c = t % C;
  dst[ulong(c) * R + r] = half(src[t]);
}

// Build batched training block inputs X[B_blk, B, H] from target Q8 embed_tokens + FP32 mask_emb + pos_emb.
// anchors: [B_blk] uint token IDs at each block's anchor position.
// p: B_blk, B, H
kernel void tdf2_embed_blocks(device const uchar *ew [[buffer(0)]], device const half *es [[buffer(1)]],
                              device const half *eb [[buffer(2)]], device const uint *anchor_ids [[buffer(3)]],
                              device const float *mask_emb [[buffer(4)]], device const float *pos_emb [[buffer(5)]],
                              device float *out [[buffer(6)]], constant uint *p [[buffer(30)]],
                              uint t [[thread_position_in_grid]]) {
  uint B_blk = p[0], B = p[1], H = p[2];
  if (t >= B_blk * B * H) return;
  uint row = t / H, d = t % H;
  uint b = row / B, s = row % B;
  if (s == 0u) {
    uint tid = anchor_ids[b];
    uint ngrp = H >> 6;
    uint g = d >> 6;
    float sc = float(es[ulong(tid) * ngrp + g]);
    float bi = float(eb[ulong(tid) * ngrp + g]);
    out[t] = float(ew[ulong(tid) * H + d]) * sc + bi;
  } else {
    out[t] = mask_emb[d] + pos_emb[ulong(s - 1u) * H + d];
  }
}

// Backward into mask_emb [H] and pos_emb [B-1, H] from dX [B_blk, B, H].
// 1 thread per d in 0..H-1. p: B_blk, B, H
kernel void tdf2_embed_blocks_bwd(device const float *dx [[buffer(0)]], device float *d_mask [[buffer(1)]],
                                  device float *d_pos [[buffer(2)]], constant uint *p [[buffer(30)]],
                                  uint d [[thread_position_in_grid]]) {
  uint B_blk = p[0], B = p[1], H = p[2];
  if (d >= H) return;
  float dm = 0.0f;
  for (uint s = 1u; s < B; s++) {
    float dp = 0.0f;
    for (uint b = 0u; b < B_blk; b++) {
      dp += dx[(ulong(b) * B + s) * H + d];
    }
    d_pos[ulong(s - 1u) * H + d] += dp;
    dm += dp;
  }
  d_mask[d] += dm;
}

// FP32 RMSNorm forward: out[t, d] = x * inv * w[d]. 128 threads per row (gt.y = tok).
// p: T, H, eps_bits
kernel void tdf2_rms_fwd(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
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
  for (uint i = tid; i < H; i += 128u) yr[i] = xr[i] * inv * w[i];
}

// FP32 RMSNorm backward: computes dx[t, d] and accumulates dw[d] (deterministic: 128 threads per row for dx,
// separate reduction or atomic? Use deterministic 2-step: first dx + per-row dw_part, or atomic float?
// Metal has no native float atomic add before Metal 3.0; use deterministic 1-thread-per-d for dw after dx!).
// Kernel A: compute dx[T, H] and save inv_rms[T]. 128 threads per row (gt.y = tok). p: T, H, eps_bits
kernel void tdf2_rms_bwd_dx(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                            device const float *dy [[buffer(2)]], device float *dx [[buffer(3)]],
                            device float *inv_out [[buffer(4)]], constant uint *p [[buffer(30)]],
                            uint2 gt [[thread_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh[4];
  threadgroup float sh2[4];
  uint T = p[0], H = p[1];
  float eps = as_type<float>(p[2]);
  uint tok = gt.y;
  if (tok >= T) return;
  const device float *xr = x + ulong(tok) * H;
  const device float *dyr = dy + ulong(tok) * H;
  device float *dxr = dx + ulong(tok) * H;

  float ss = 0.0f, dot_dw = 0.0f;
  for (uint i = tid; i < H; i += 128u) {
    float v = xr[i];
    ss += v * v;
    dot_dw += dyr[i] * w[i] * v;
  }
  ss = simd_sum(ss);
  dot_dw = simd_sum(dot_dw);
  if (li == 0u) { sh[sg] = ss; sh2[sg] = dot_dw; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mean_ss = (sh[0] + sh[1] + sh[2] + sh[3]) / float(H);
  float inv = rsqrt(mean_ss + eps);
  float coeff = (sh2[0] + sh2[1] + sh2[2] + sh2[3]) * (inv * inv * inv) / float(H);
  if (tid == 0u) inv_out[tok] = inv;
  for (uint i = tid; i < H; i += 128u) {
    dxr[i] = dyr[i] * w[i] * inv - xr[i] * coeff;
  }
}

// Kernel B: deterministic dw[d] += sum_t dy[t, d] * x[t, d] * inv[t]. 1 thread per d. p: T, H
kernel void tdf2_rms_bwd_dw(device const float *x [[buffer(0)]], device const float *dy [[buffer(1)]],
                            device const float *inv_in [[buffer(2)]], device float *dw [[buffer(3)]],
                            constant uint *p [[buffer(30)]], uint d [[thread_position_in_grid]]) {
  uint T = p[0], H = p[1];
  if (d >= H) return;
  float acc = 0.0f;
  for (uint t = 0u; t < T; t++) {
    acc += dy[ulong(t) * H + d] * x[ulong(t) * H + d] * inv_in[t];
  }
  dw[d] += acc;
}

// Per-head RMSNorm + NeoX RoPE forward for either context sequence (positions 0..T-1, is_blk=0)
// or batched blocks (positions anchor_pos[b] + s, is_blk=1).
// 1 simdgroup (32 threads) per (row, head): grid (n_h * 32, n_rows), tg 32.
// p: n_rows, n_h, hd, B, is_blk, eps_bits, theta_bits
kernel void tdf2_head_norm_rope_fwd(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                                    device const uint *anchor_pos [[buffer(2)]], device float *out [[buffer(3)]],
                                    constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                    uint li [[thread_index_in_simdgroup]]) {
  uint n_rows = p[0], nh = p[1], hd = p[2], B = p[3], is_blk = p[4];
  float eps = as_type<float>(p[5]);
  float theta = as_type<float>(p[6]);
  uint row = gt.y;
  uint head = gt.x >> 5;
  if (row >= n_rows || head >= nh) return;
  uint half_hd = hd >> 1;
  float pos = is_blk != 0u ? float(anchor_pos[row / B] + (row % B)) : float(row);

  const device float *xp = x + (ulong(row) * nh + head) * hd;
  device float *yp = out + (ulong(row) * nh + head) * hd;
  float ss = 0.0f;
  for (uint i = li; i < hd; i += 32u) { float v = xp[i]; ss += v * v; }
  float inv = rsqrt(simd_sum(ss) / float(hd) + eps);
  for (uint i = li; i < half_hd; i += 32u) {
    float x0 = xp[i] * inv * w[i];
    float x1 = xp[i + half_hd] * inv * w[i + half_hd];
    float ang = pos / pow(theta, float(2u * i) / float(hd));
    float c = cos(ang), s = sin(ang);
    yp[i] = x0 * c - x1 * s;
    yp[i + half_hd] = x0 * s + x1 * c;
  }
}

// Per-head inverse NeoX RoPE + RMSNorm backward into dx (and per-row-head dw into scratch, or direct dx).
// 1 simdgroup per (row, head): grid (nh * 32, n_rows), tg 32.
// Computes dx[n_rows, nh, hd] and writes un-reduced dw_tmp[n_rows * nh, hd] (tiny: <= 1024 * 128 floats!).
// p: n_rows, nh, hd, B, is_blk, eps_bits, theta_bits
kernel void tdf2_head_norm_rope_bwd(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                                    device const float *dy [[buffer(2)]], device const uint *anchor_pos [[buffer(3)]],
                                    device float *dx [[buffer(4)]], device float *dw_tmp [[buffer(5)]],
                                    constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                    uint li [[thread_index_in_simdgroup]]) {
  uint n_rows = p[0], nh = p[1], hd = p[2], B = p[3], is_blk = p[4];
  float eps = as_type<float>(p[5]);
  float theta = as_type<float>(p[6]);
  uint row = gt.y;
  uint head = gt.x >> 5;
  if (row >= n_rows || head >= nh) return;
  uint half_hd = hd >> 1;
  float pos = is_blk != 0u ? float(anchor_pos[row / B] + (row % B)) : float(row);
  ulong base = (ulong(row) * nh + head) * hd;
  const device float *xp = x + base;
  const device float *dyp = dy + base;
  device float *dxp = dx + base;
  device float *dwp = dw_tmp + base;

  float ss = 0.0f;
  for (uint i = li; i < hd; i += 32u) { float v = xp[i]; ss += v * v; }
  float inv = rsqrt(simd_sum(ss) / float(hd) + eps);

  // Inverse RoPE on dy -> g0, g1, and accumulate dot(g * w, x)
  float dot_gw = 0.0f;
  for (uint i = li; i < half_hd; i += 32u) {
    float ang = pos / pow(theta, float(2u * i) / float(hd));
    float c = cos(ang), s = sin(ang);
    float dy0 = dyp[i], dy1 = dyp[i + half_hd];
    float g0 = dy0 * c + dy1 * s;
    float g1 = -dy0 * s + dy1 * c;
    dot_gw += g0 * w[i] * xp[i] + g1 * w[i + half_hd] * xp[i + half_hd];
  }
  float coeff = simd_sum(dot_gw) * (inv * inv * inv) / float(hd);

  for (uint i = li; i < half_hd; i += 32u) {
    float ang = pos / pow(theta, float(2u * i) / float(hd));
    float c = cos(ang), s = sin(ang);
    float dy0 = dyp[i], dy1 = dyp[i + half_hd];
    float g0 = dy0 * c + dy1 * s;
    float g1 = -dy0 * s + dy1 * c;
    dxp[i] = g0 * w[i] * inv - xp[i] * coeff;
    dxp[i + half_hd] = g1 * w[i + half_hd] * inv - xp[i + half_hd] * coeff;
    dwp[i] = g0 * xp[i] * inv;
    dwp[i + half_hd] = g1 * xp[i + half_hd] * inv;
  }
}

// Reduce dw_tmp [N_rh, hd] -> dw[hd] += sum. 1 thread per d in 0..hd-1. p: N_rh, hd
kernel void tdf2_reduce_rows(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                             constant uint *p [[buffer(30)]], uint d [[thread_position_in_grid]]) {
  uint N = p[0], D = p[1];
  if (d >= D) return;
  float acc = 0.0f;
  for (uint i = 0u; i < N; i++) acc += src[ulong(i) * D + d];
  dst[d] += acc;
}

// DFlash 2 training GQA forward: block b (0..B_blk-1), slot s (0..B-1), head h (0..nh-1)
// attends to K_ctx[0..a_b-1] + K_blk[b, 0..s], saving out + logsumexp lse[B_blk, B, nh].
// 1 simdgroup per (row = b*B + s, head): grid (nh * 32, B_blk * B), tg 32.
// p: B_blk, B, nh, nkv, hd
kernel void tdf2_gqa_fwd(device const float *q_blk [[buffer(0)]], device const float *k_ctx [[buffer(1)]],
                         device const float *v_ctx [[buffer(2)]], device const float *k_blk [[buffer(3)]],
                         device const float *v_blk [[buffer(4)]], device const uint *anchor_pos [[buffer(5)]],
                         device float *out [[buffer(6)]], device float *lse [[buffer(7)]],
                         constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                         uint li [[thread_index_in_simdgroup]]) {
  uint B_blk = p[0], B = p[1], nh = p[2], nkv = p[3], hd = p[4];
  uint row = gt.y;
  uint head = gt.x >> 5;
  if (row >= B_blk * B || head >= nh) return;
  uint b = row / B, s = row % B;
  uint kh = head / (nh / nkv);
  uint apos = anchor_pos[b];
  float scale = rsqrt(float(hd));

  const device float *qp = q_blk + (ulong(row) * nh + head) * hd + li * 4u;
  float4 qv = float4(qp[0], qp[1], qp[2], qp[3]);
  float4 acc = float4(0.0f);
  float m = -INFINITY;
  float l = 0.0f;

  // 1. Context prefix 0..apos-1
  for (uint j = 0u; j < apos; j++) {
    const device float *kp = k_ctx + (ulong(j) * nkv + kh) * hd + li * 4u;
    float4 kv = float4(kp[0], kp[1], kp[2], kp[3]);
    float sc = simd_sum(dot(qv, kv)) * scale;
    float mn = sc > m ? sc : m;
    float alpha = exp(m - mn);
    float w = exp(sc - mn);
    const device float *vp = v_ctx + (ulong(j) * nkv + kh) * hd + li * 4u;
    float4 vv = float4(vp[0], vp[1], vp[2], vp[3]);
    acc = acc * alpha + vv * w;
    l = l * alpha + w;
    m = mn;
  }
  // 2. Causal block slots 0..s
  for (uint j = 0u; j <= s; j++) {
    uint brow = b * B + j;
    const device float *kp = k_blk + (ulong(brow) * nkv + kh) * hd + li * 4u;
    float4 kv = float4(kp[0], kp[1], kp[2], kp[3]);
    float sc = simd_sum(dot(qv, kv)) * scale;
    float mn = sc > m ? sc : m;
    float alpha = exp(m - mn);
    float w = exp(sc - mn);
    const device float *vp = v_blk + (ulong(brow) * nkv + kh) * hd + li * 4u;
    float4 vv = float4(vp[0], vp[1], vp[2], vp[3]);
    acc = acc * alpha + vv * w;
    l = l * alpha + w;
    m = mn;
  }
  float inv_l = 1.0f / l;
  device float *op = out + (ulong(row) * nh + head) * hd + li * 4u;
  acc *= inv_l;
  op[0] = acc.x; op[1] = acc.y; op[2] = acc.z; op[3] = acc.w;
  if (li == 0u) lse[ulong(row) * nh + head] = m + log(l);
}

// DFlash 2 training GQA backward dQ: 1 simdgroup per (row, head), grid (nh * 32, B_blk * B), tg 32.
// Also writes D_vec[row, head] = dot(dO, O) for dKV kernels!
// p: B_blk, B, nh, nkv, hd
kernel void tdf2_gqa_bwd_dq(device const float *q_blk [[buffer(0)]], device const float *k_ctx [[buffer(1)]],
                            device const float *v_ctx [[buffer(2)]], device const float *k_blk [[buffer(3)]],
                            device const float *v_blk [[buffer(4)]], device const float *o [[buffer(5)]],
                            device const float *dout [[buffer(6)]], device const float *lse [[buffer(7)]],
                            device const uint *anchor_pos [[buffer(8)]], device float *dq [[buffer(9)]],
                            device float *d_vec [[buffer(10)]], constant uint *p [[buffer(30)]],
                            uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint B_blk = p[0], B = p[1], nh = p[2], nkv = p[3], hd = p[4];
  uint row = gt.y;
  uint head = gt.x >> 5;
  if (row >= B_blk * B || head >= nh) return;
  uint b = row / B, s = row % B;
  uint kh = head / (nh / nkv);
  uint apos = anchor_pos[b];
  float scale = rsqrt(float(hd));

  ulong rbase = (ulong(row) * nh + head) * hd + li * 4u;
  float4 qv = float4(q_blk[rbase], q_blk[rbase+1], q_blk[rbase+2], q_blk[rbase+3]);
  float4 ov = float4(o[rbase], o[rbase+1], o[rbase+2], o[rbase+3]);
  float4 dov = float4(dout[rbase], dout[rbase+1], dout[rbase+2], dout[rbase+3]);
  float D = simd_sum(dot(dov, ov));
  if (li == 0u) d_vec[ulong(row) * nh + head] = D;
  float lse_v = lse[ulong(row) * nh + head];

  float4 dqv = float4(0.0f);
  for (uint j = 0u; j < apos; j++) {
    const device float *kp = k_ctx + (ulong(j) * nkv + kh) * hd + li * 4u;
    const device float *vp = v_ctx + (ulong(j) * nkv + kh) * hd + li * 4u;
    float4 kv = float4(kp[0], kp[1], kp[2], kp[3]);
    float4 vv = float4(vp[0], vp[1], vp[2], vp[3]);
    float prob = exp(simd_sum(dot(qv, kv)) * scale - lse_v);
    float dp = simd_sum(dot(dov, vv));
    float ds = prob * (dp - D) * scale;
    dqv += ds * kv;
  }
  for (uint j = 0u; j <= s; j++) {
    uint brow = b * B + j;
    const device float *kp = k_blk + (ulong(brow) * nkv + kh) * hd + li * 4u;
    const device float *vp = v_blk + (ulong(brow) * nkv + kh) * hd + li * 4u;
    float4 kv = float4(kp[0], kp[1], kp[2], kp[3]);
    float4 vv = float4(vp[0], vp[1], vp[2], vp[3]);
    float prob = exp(simd_sum(dot(qv, kv)) * scale - lse_v);
    float dp = simd_sum(dot(dov, vv));
    float ds = prob * (dp - D) * scale;
    dqv += ds * kv;
  }
  dq[rbase] = dqv.x; dq[rbase+1] = dqv.y; dq[rbase+2] = dqv.z; dq[rbase+3] = dqv.w;
}

// DFlash 2 training GQA backward dK_blk, dV_blk: 1 simdgroup per (brow, kh), grid (nkv * 32, B_blk * B), tg 32.
// p: B_blk, B, nh, nkv, hd
kernel void tdf2_gqa_bwd_dkv_blk(device const float *q_blk [[buffer(0)]], device const float *k_blk [[buffer(1)]],
                                 device const float *v_blk [[buffer(2)]], device const float *dout [[buffer(3)]],
                                 device const float *lse [[buffer(4)]], device const float *d_vec [[buffer(5)]],
                                 device float *dk_blk [[buffer(6)]], device float *dv_blk [[buffer(7)]],
                                 constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                 uint li [[thread_index_in_simdgroup]]) {
  uint B_blk = p[0], B = p[1], nh = p[2], nkv = p[3], hd = p[4];
  uint brow = gt.y;
  uint kh = gt.x >> 5;
  if (brow >= B_blk * B || kh >= nkv) return;
  uint b = brow / B, j = brow % B;
  uint gsz = nh / nkv;
  float scale = rsqrt(float(hd));

  ulong kbase = (ulong(brow) * nkv + kh) * hd + li * 4u;
  float4 kv = float4(k_blk[kbase], k_blk[kbase+1], k_blk[kbase+2], k_blk[kbase+3]);
  float4 vv = float4(v_blk[kbase], v_blk[kbase+1], v_blk[kbase+2], v_blk[kbase+3]);
  float4 dkv = float4(0.0f), dvv = float4(0.0f);

  for (uint s = j; s < B; s++) {
    uint qrow = b * B + s;
    for (uint g = 0u; g < gsz; g++) {
      uint head = kh * gsz + g;
      ulong qbase = (ulong(qrow) * nh + head) * hd + li * 4u;
      float4 qv = float4(q_blk[qbase], q_blk[qbase+1], q_blk[qbase+2], q_blk[qbase+3]);
      float4 dov = float4(dout[qbase], dout[qbase+1], dout[qbase+2], dout[qbase+3]);
      float lse_v = lse[ulong(qrow) * nh + head];
      float D = d_vec[ulong(qrow) * nh + head];
      float prob = exp(simd_sum(dot(qv, kv)) * scale - lse_v);
      float dp = simd_sum(dot(dov, vv));
      float ds = prob * (dp - D) * scale;
      dkv += ds * qv;
      dvv += prob * dov;
    }
  }
  dk_blk[kbase] = dkv.x; dk_blk[kbase+1] = dkv.y; dk_blk[kbase+2] = dkv.z; dk_blk[kbase+3] = dkv.w;
  dv_blk[kbase] = dvv.x; dv_blk[kbase+1] = dvv.y; dv_blk[kbase+2] = dvv.z; dv_blk[kbase+3] = dvv.w;
}

// DFlash 2 training GQA backward dK_ctx, dV_ctx: 1 simdgroup per (j, kh), grid (nkv * 32, T), tg 32.
// Deterministic (zero atomics): each context position j sums over all blocks b with anchor_pos[b] > j!
// p: T, B_blk, B, nh, nkv, hd
kernel void tdf2_gqa_bwd_dkv_ctx(device const float *q_blk [[buffer(0)]], device const float *k_ctx [[buffer(1)]],
                                 device const float *v_ctx [[buffer(2)]], device const float *dout [[buffer(3)]],
                                 device const float *lse [[buffer(4)]], device const float *d_vec [[buffer(5)]],
                                 device const uint *anchor_pos [[buffer(6)]], device float *dk_ctx [[buffer(7)]],
                                 device float *dv_ctx [[buffer(8)]], constant uint *p [[buffer(30)]],
                                 uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint T = p[0], B_blk = p[1], B = p[2], nh = p[3], nkv = p[4], hd = p[5];
  uint j = gt.y;
  uint kh = gt.x >> 5;
  if (j >= T || kh >= nkv) return;
  uint gsz = nh / nkv;
  float scale = rsqrt(float(hd));

  ulong kbase = (ulong(j) * nkv + kh) * hd + li * 4u;
  float4 kv = float4(k_ctx[kbase], k_ctx[kbase+1], k_ctx[kbase+2], k_ctx[kbase+3]);
  float4 vv = float4(v_ctx[kbase], v_ctx[kbase+1], v_ctx[kbase+2], v_ctx[kbase+3]);
  float4 dkv = float4(0.0f), dvv = float4(0.0f);

  for (uint b = 0u; b < B_blk; b++) {
    if (j >= anchor_pos[b]) continue;
    for (uint s = 0u; s < B; s++) {
      uint qrow = b * B + s;
      for (uint g = 0u; g < gsz; g++) {
        uint head = kh * gsz + g;
        ulong qbase = (ulong(qrow) * nh + head) * hd + li * 4u;
        float4 qv = float4(q_blk[qbase], q_blk[qbase+1], q_blk[qbase+2], q_blk[qbase+3]);
        float4 dov = float4(dout[qbase], dout[qbase+1], dout[qbase+2], dout[qbase+3]);
        float lse_v = lse[ulong(qrow) * nh + head];
        float D = d_vec[ulong(qrow) * nh + head];
        float prob = exp(simd_sum(dot(qv, kv)) * scale - lse_v);
        float dp = simd_sum(dot(dov, vv));
        float ds = prob * (dp - D) * scale;
        dkv += ds * qv;
        dvv += prob * dov;
      }
    }
  }
  dk_ctx[kbase] = dkv.x; dk_ctx[kbase+1] = dkv.y; dk_ctx[kbase+2] = dkv.z; dk_ctx[kbase+3] = dkv.w;
  dv_ctx[kbase] = dvv.x; dv_ctx[kbase+1] = dvv.y; dv_ctx[kbase+2] = dvv.z; dv_ctx[kbase+3] = dvv.w;
}

// SwiGLU forward: y = silu(g) * u. p: total
kernel void tdf2_swiglu_fwd(device const float *g [[buffer(0)]], device const float *u [[buffer(1)]],
                            device float *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                            uint t [[thread_position_in_grid]]) {
  if (t >= p[0]) return;
  out[t] = tdf2_silu(g[t]) * u[t];
}

// SwiGLU backward: y = silu(g) * u -> dg, du. p: total
kernel void tdf2_swiglu_bwd(device const float *g [[buffer(0)]], device const float *u [[buffer(1)]],
                            device const float *dy [[buffer(2)]], device float *dg [[buffer(3)]],
                            device float *du [[buffer(4)]], constant uint *p [[buffer(30)]],
                            uint t [[thread_position_in_grid]]) {
  if (t >= p[0]) return;
  float gv = g[t], uv = u[t], d = dy[t];
  float sig = 1.0f / (1.0f + exp(-gv));
  float s = gv * sig;
  float ds = sig * (1.0f + gv * (1.0f - sig));
  dg[t] = d * uv * ds;
  du[t] = d * s;
}

// Extract rows s = 1..B-1 of X[B_blk, B, H] into X_sup[B_blk * (B-1), H] (forward)
// and scatter dX_sup back into dX[B_blk, B, H] (backward, zeroing anchor row s=0).
// p: B_blk, B, H
kernel void tdf2_gather_sup(device const float *x [[buffer(0)]], device float *x_sup [[buffer(1)]],
                            constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint B_blk = p[0], B = p[1], H = p[2];
  uint d1 = B - 1u;
  if (t >= B_blk * d1 * H) return;
  uint row = t / H, col = t % H;
  uint b = row / d1, s = (row % d1) + 1u;
  x_sup[t] = x[(ulong(b) * B + s) * H + col];
}

kernel void tdf2_scatter_sup(device const float *dx_sup [[buffer(0)]], device float *dx [[buffer(1)]],
                             constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint B_blk = p[0], B = p[1], H = p[2];
  if (t >= B_blk * B * H) return;
  uint row = t / H, col = t % H;
  uint b = row / B, s = row % B;
  if (s == 0u) {
    dx[t] = 0.0f;
  } else {
    dx[t] = dx_sup[(ulong(b) * (B - 1u) + (s - 1u)) * H + col];
  }
}

// Weighted Cross-Entropy loss + dlogits on N_sup rows:
// logits[N_sup, V], targets[N_sup] uint, weights[N_sup] float -> dlogits[N_sup, V], loss_out[N_sup].
// 1 TG of 256 threads per row (gt.y = row). p: N_sup, V
kernel void tdf2_weighted_ce_bwd(device const float *logits [[buffer(0)]], device const uint *targets [[buffer(1)]],
                                 device const float *weights [[buffer(2)]], device float *dlogits [[buffer(3)]],
                                 device float *loss_out [[buffer(4)]], constant uint *p [[buffer(30)]],
                                 uint2 gt [[thread_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh[8];
  uint N = p[0], V = p[1];
  uint row = gt.y;
  if (row >= N) return;
  const device float *lr = logits + ulong(row) * V;
  device float *dr = dlogits + ulong(row) * V;
  uint tgt = targets[row];
  float wt = weights[row];

  float m = -INFINITY;
  for (uint i = tid; i < V; i += 256u) { float v = lr[i]; if (v > m) m = v; }
  m = simd_max(m);
  if (li == 0u) sh[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = li < 8u ? sh[li] : -INFINITY;
    float gm = simd_max(v);
    if (li == 0u) sh[0] = gm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gmax = sh[0];

  float s = 0.0f;
  for (uint i = tid; i < V; i += 256u) s += exp(lr[i] - gmax);
  s = simd_sum(s);
  if (li == 0u) sh[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = li < 8u ? sh[li] : 0.0f;
    float gs = simd_sum(v);
    if (li == 0u) sh[0] = gs;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum_exp = sh[0];
  float inv_sum = 1.0f / sum_exp;

  if (tid == 0u) {
    loss_out[row] = wt * (log(sum_exp) - (lr[tgt] - gmax));
  }
  for (uint i = tid; i < V; i += 256u) {
    float prob = exp(lr[i] - gmax) * inv_sum;
    dr[i] = wt * (prob - (i == tgt ? 1.0f : 0.0f));
  }
}
