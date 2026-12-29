// train_m5_df2_5l.metal: Pure-Metal kernels for 5-layer DFlash2DraftModel
// end-to-end LoRA alignment (bidirectional GQA, no-RoPE L4, dynamic 4-tap
// group-16 conv bwd, Top-32 Sparse KL loss/bwd, and BF16 LoRA folding).
#include <metal_stdlib>
using namespace metal;

static inline float tdf5_bf(ushort h) { return as_type<float>(uint(h) << 16); }

// Cast BF16 [N] -> FP16 [N] for NAX qwmmhh. Grid: N threads. p: N
kernel void tdf5_bf16_to_f16(device const ushort *src [[buffer(0)]], device half *dst [[buffer(1)]],
                             constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  if (t >= p[0]) return;
  dst[t] = half(tdf5_bf(src[t]));
}

// Transpose BF16 [M, K] -> FP16 [K, M] for NAX qwmmhh dx = dy @ W. Grid: M * K threads. p: M, K
kernel void tdf5_bf16_t_f16(device const ushort *src [[buffer(0)]], device half *dst [[buffer(1)]],
                            constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint M = p[0], K = p[1];
  if (t >= M * K) return;
  uint m = t / K, k = t % K;
  dst[ulong(k) * M + m] = half(tdf5_bf(src[ulong(m) * K + k]));
}

// Convert FP16 [N] -> FP32 [N] (for reading cached FP16 target taps). Grid: N threads. p: N
kernel void tdf5_f16_to_f32(device const half *src [[buffer(0)]], device float *dst [[buffer(1)]],
                            constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  if (t >= p[0]) return;
  dst[t] = float(src[t]);
}

// Exact backward of df2_dyn_conv4_pre w.r.t. x:
//   dx[s, c] = sum_{k=0..min(3, T-1-s)} (base[0, k, c] + dyn[s+k, k*G + g]) * dout[s+k, c]
// Grid: T * H threads. p: T, H, conv_group
kernel void tdf5_dyn_conv4_pre_bwd(device const float *dout [[buffer(0)]],
                                   device const float *dyn [[buffer(1)]],
                                   device const ushort *base_k [[buffer(2)]],
                                   device float *dx [[buffer(3)]],
                                   constant uint *p [[buffer(30)]],
                                   uint gid [[thread_position_in_grid]]) {
  uint T = p[0], H = p[1], grp = p[2];
  if (gid >= T * H) return;
  uint s = gid / H;
  uint c = gid - s * H;
  uint G = H / grp;
  uint g = c / grp;
  uint kmax = min(3u, (T - 1u) - s);
  float acc = 0.0f;
  for (uint k = 0u; k <= kmax; ++k) {
    uint t = s + k;
    float w = tdf5_bf(base_k[k * H + c]) + dyn[ulong(t) * (8u * G) + k * G + g];
    acc += w * dout[ulong(t) * H + c];
  }
  dx[gid] = acc;
}

// Exact backward of df2_dyn_conv4_post_add w.r.t. tmp:
//   dtmp[s, c] = sum_{k=0..min(3, T-1-s)} (base[1, k, c] + dyn[s+k, (4+k)*G + g]) * dy[s+k, c]
// Grid: T * H threads. p: T, H, conv_group
kernel void tdf5_dyn_conv4_post_bwd(device const float *dy [[buffer(0)]],
                                    device const float *dyn [[buffer(1)]],
                                    device const ushort *base_k [[buffer(2)]],
                                    device float *dtmp [[buffer(3)]],
                                    constant uint *p [[buffer(30)]],
                                    uint gid [[thread_position_in_grid]]) {
  uint T = p[0], H = p[1], grp = p[2];
  if (gid >= T * H) return;
  uint s = gid / H;
  uint c = gid - s * H;
  uint G = H / grp;
  uint g = c / grp;
  uint kmax = min(3u, (T - 1u) - s);
  float acc = 0.0f;
  for (uint k = 0u; k <= kmax; ++k) {
    uint t = s + k;
    float w = tdf5_bf(base_k[(4u + k) * H + c]) + dyn[ulong(t) * (8u * G) + (4u + k) * G + g];
    acc += w * dy[ulong(t) * H + c];
  }
  dtmp[gid] = acc;
}

// Exact backward of df2_dyn_conv4_pre + df2_dyn_conv4_post_add w.r.t. dyn[T, 8*G]:
//   slot k in 0..3: ddyn[t, k*G + g] = sum_{c in grp g} dout_pre[t, c] * x_pre[t-k, c]  (if t >= k)
//   slot 4+k:       ddyn[t, (4+k)*G + g] = sum_{c in grp g} dy_post[t, c] * tmp_post[t-k, c] (if t >= k)
// Grid: T * 8 * G threads. p: T, H, conv_group
kernel void tdf5_dyn_conv4_bwd_ddyn(device const float *dout_pre [[buffer(0)]],
                                    device const float *x_pre [[buffer(1)]],
                                    device const float *dy_post [[buffer(2)]],
                                    device const float *tmp_post [[buffer(3)]],
                                    device float *ddyn [[buffer(4)]],
                                    constant uint *p [[buffer(30)]],
                                    uint gid [[thread_position_in_grid]]) {
  uint T = p[0], H = p[1], grp = p[2];
  uint G = H / grp;
  uint cols = 8u * G;
  if (gid >= T * cols) return;
  uint t = gid / cols;
  uint rem = gid - t * cols;
  uint slot = rem / G;
  uint g = rem - slot * G;
  uint k = slot & 3u;
  if (t < k) {
    ddyn[gid] = 0.0f;
    return;
  }
  uint c0 = g * grp;
  float acc = 0.0f;
  if (slot < 4u) {
    const device float *dp = dout_pre + ulong(t) * H + c0;
    const device float *xp = x_pre + ulong(t - k) * H + c0;
    for (uint i = 0u; i < grp; i++) acc += dp[i] * xp[i];
  } else {
    const device float *dp = dy_post + ulong(t) * H + c0;
    const device float *tp = tmp_post + ulong(t - k) * H + c0;
    for (uint i = 0u; i < grp; i++) acc += dp[i] * tp[i];
  }
  ddyn[gid] = acc;
}

// RMSNorm forward with BF16 weight: y[r, i] = x[r, i] * rsqrt(mean(x^2)+eps) * bf(w[i]).
// Grid: gx=128, gy=R, tg=128. p: R, D, eps_bits
kernel void tdf5_rms_bf16_fwd(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                              device float *y [[buffer(2)]], constant uint *p [[buffer(30)]],
                              uint2 gt [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh[4];
  uint R = p[0], D = p[1];
  float eps = as_type<float>(p[2]);
  uint row = gt.y;
  if (row >= R) return;
  const device float *xr = x + ulong(row) * D;
  device float *yr = y + ulong(row) * D;
  float ss = 0.0f;
  for (uint i = tid; i < D; i += 128u) { float v = xr[i]; ss += v * v; }
  ss = simd_sum(ss);
  if (li == 0u) sh[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((sh[0] + sh[1] + sh[2] + sh[3]) / float(D) + eps);
  for (uint i = tid; i < D; i += 128u) yr[i] = xr[i] * inv * tdf5_bf(w[i]);
}

// RMSNorm backward dx with BF16 weight (accumulates or writes dx).
// Grid: gx=128, gy=R, tg=128. p: R, D, eps_bits, accum
kernel void tdf5_rms_bf16_bwd_dx(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                                 device const float *dy [[buffer(2)]], device float *dx [[buffer(3)]],
                                 constant uint *p [[buffer(30)]],
                                 uint2 gt [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh_ss[4], sh_dot[4];
  uint R = p[0], D = p[1], accum = p[3];
  float eps = as_type<float>(p[2]);
  uint row = gt.y;
  if (row >= R) return;
  const device float *xr = x + ulong(row) * D;
  const device float *dyr = dy + ulong(row) * D;
  device float *dxr = dx + ulong(row) * D;
  float ss = 0.0f, dot_wy = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float xv = xr[i], g = dyr[i] * tdf5_bf(w[i]);
    ss += xv * xv;
    dot_wy += xv * g;
  }
  ss = simd_sum(ss); dot_wy = simd_sum(dot_wy);
  if (li == 0u) { sh_ss[sg] = ss; sh_dot[sg] = dot_wy; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mean_ss = (sh_ss[0] + sh_ss[1] + sh_ss[2] + sh_ss[3]) / float(D) + eps;
  float inv = rsqrt(mean_ss);
  float c = (sh_dot[0] + sh_dot[1] + sh_dot[2] + sh_dot[3]) / (float(D) * mean_ss);
  for (uint i = tid; i < D; i += 128u) {
    float v = (dyr[i] * tdf5_bf(w[i]) - xr[i] * c) * inv;
    if (accum != 0u) dxr[i] += v; else dxr[i] = v;
  }
}

// Per-head RMSNorm (BF16 weight) + NeoX half-split RoPE forward (theta==0 skips RoPE for L4!).
// 1 simdgroup (32 threads) per (row, head). Grid: gx=32, gy=R*nh, tg=32.
// p: R, nh, hd, pos0, eps_bits, theta_bits
kernel void tdf5_head_norm_rope_fwd(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                                    device float *y [[buffer(2)]], constant uint *p [[buffer(30)]],
                                    uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint R = p[0], nh = p[1], hd = p[2], pos0 = p[3];
  float eps = as_type<float>(p[4]);
  float theta = as_type<float>(p[5]);
  uint row = gt.y / nh, h = gt.y % nh;
  if (row >= R) return;
  uint half_d = hd >> 1;
  ulong off = (ulong(row) * nh + h) * hd;
  const device float *xr = x + off;
  device float *yr = y + off;
  float ss = 0.0f;
  for (uint i = li; i < hd; i += 32u) { float v = xr[i]; ss += v * v; }
  float inv = rsqrt(simd_sum(ss) / float(hd) + eps);
  if (theta == 0.0f) {
    for (uint i = li; i < hd; i += 32u) yr[i] = xr[i] * inv * tdf5_bf(w[i]);
    return;
  }
  float pos = float(pos0 + row);
  for (uint i = li; i < half_d; i += 32u) {
    float a = xr[i] * inv * tdf5_bf(w[i]);
    float b = xr[i + half_d] * inv * tdf5_bf(w[i + half_d]);
    float ang = pos * pow(theta, -2.0f * float(i) / float(hd));
    float co = cos(ang), si = sin(ang);
    yr[i] = a * co - b * si;
    yr[i + half_d] = a * si + b * co;
  }
}

// Per-head inverse RoPE + RMSNorm backward dx (theta==0 skips inverse RoPE).
// Grid: gx=32, gy=R*nh, tg=32. p: R, nh, hd, pos0, eps_bits, theta_bits
kernel void tdf5_head_norm_rope_bwd(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                                    device const float *dy [[buffer(2)]], device float *dx [[buffer(3)]],
                                    constant uint *p [[buffer(30)]],
                                    uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint R = p[0], nh = p[1], hd = p[2], pos0 = p[3];
  float eps = as_type<float>(p[4]);
  float theta = as_type<float>(p[5]);
  uint row = gt.y / nh, h = gt.y % nh;
  if (row >= R) return;
  uint half_d = hd >> 1;
  ulong off = (ulong(row) * nh + h) * hd;
  const device float *xr = x + off;
  const device float *dyr = dy + off;
  device float *dxr = dx + off;
  float ss = 0.0f, dot_wy = 0.0f;
  float pos = float(pos0 + row);
  if (theta == 0.0f) {
    for (uint i = li; i < hd; i += 32u) {
      float xv = xr[i];
      ss += xv * xv;
      dot_wy += xv * dyr[i] * tdf5_bf(w[i]);
    }
    float mean_ss = simd_sum(ss) / float(hd) + eps;
    float inv = rsqrt(mean_ss);
    float c = simd_sum(dot_wy) / (float(hd) * mean_ss);
    for (uint i = li; i < hd; i += 32u) {
      dxr[i] = (dyr[i] * tdf5_bf(w[i]) - xr[i] * c) * inv;
    }
    return;
  }
  for (uint i = li; i < half_d; i += 32u) {
    float xa = xr[i], xb = xr[i + half_d];
    ss += xa * xa + xb * xb;
    float ang = pos * pow(theta, -2.0f * float(i) / float(hd));
    float co = cos(ang), si = sin(ang);
    float ga = dyr[i] * co + dyr[i + half_d] * si;
    float gb = -dyr[i] * si + dyr[i + half_d] * co;
    dot_wy += xa * ga * tdf5_bf(w[i]) + xb * gb * tdf5_bf(w[i + half_d]);
  }
  float mean_ss = simd_sum(ss) / float(hd) + eps;
  float inv = rsqrt(mean_ss);
  float c = simd_sum(dot_wy) / (float(hd) * mean_ss);
  for (uint i = li; i < half_d; i += 32u) {
    float ang = pos * pow(theta, -2.0f * float(i) / float(hd));
    float co = cos(ang), si = sin(ang);
    float ga = dyr[i] * co + dyr[i + half_d] * si;
    float gb = -dyr[i] * si + dyr[i + half_d] * co;
    dxr[i] = (ga * tdf5_bf(w[i]) - xr[i] * c) * inv;
    dxr[i + half_d] = (gb * tdf5_bf(w[i + half_d]) - xr[i + half_d] * c) * inv;
  }
}

// Bidirectional intra-block GQA forward:
// Query s in 0..B-1 attends to ALL ctx keys [0..ctx_len-1] AND ALL B block keys [0..B-1]!
// Also saves lse[s, h] for exact O(1)-memory backward.
// Grid: gx=32, gy=B*nq, tg=32. p: B, ctx_len, nq, nkv, hd
kernel void tdf5_gqa_bidir_fwd(device const float *q_blk [[buffer(0)]],
                               device const float *k_ctx [[buffer(1)]], device const float *v_ctx [[buffer(2)]],
                               device const float *k_blk [[buffer(3)]], device const float *v_blk [[buffer(4)]],
                               device float *out [[buffer(5)]], device float *lse [[buffer(6)]],
                               constant uint *p [[buffer(30)]],
                               uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint B = p[0], ctx_len = p[1], nq = p[2], nkv = p[3], hd = p[4];
  uint s = gt.y / nq, h = gt.y % nq;
  if (s >= B) return;
  uint kvh = (h * nkv) / nq;
  float sc = rsqrt(float(hd));
  const device float *q = q_blk + (ulong(s) * nq + h) * hd;
  float q0 = q[li], q1 = q[li + 32u], q2 = q[li + 64u], q3 = q[li + 96u];
  float mx = -INFINITY, sum_e = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  uint tot = ctx_len + B;
  for (uint j = 0u; j < tot; j++) {
    const device float *kv = (j < ctx_len) ? (k_ctx + (ulong(j) * nkv + kvh) * hd)
                                           : (k_blk + (ulong(j - ctx_len) * nkv + kvh) * hd);
    const device float *vv = (j < ctx_len) ? (v_ctx + (ulong(j) * nkv + kvh) * hd)
                                           : (v_blk + (ulong(j - ctx_len) * nkv + kvh) * hd);
    float dot_v = q0 * kv[li] + q1 * kv[li + 32u] + q2 * kv[li + 64u] + q3 * kv[li + 96u];
    float score = simd_sum(dot_v) * sc;
    float nm = max(mx, score);
    float alpha = exp(mx - nm);
    float w = exp(score - nm);
    sum_e = sum_e * alpha + w;
    o0 = o0 * alpha + w * vv[li];
    o1 = o1 * alpha + w * vv[li + 32u];
    o2 = o2 * alpha + w * vv[li + 64u];
    o3 = o3 * alpha + w * vv[li + 96u];
    mx = nm;
  }
  float inv = 1.0f / sum_e;
  device float *orow = out + (ulong(s) * nq + h) * hd;
  orow[li] = o0 * inv; orow[li + 32u] = o1 * inv; orow[li + 64u] = o2 * inv; orow[li + 96u] = o3 * inv;
  if (li == 0u) lse[s * nq + h] = mx + log(sum_e);
}

// Bidirectional intra-block GQA backward dQ.
// Grid: gx=32, gy=B*nq, tg=32. p: B, ctx_len, nq, nkv, hd
kernel void tdf5_gqa_bidir_bwd_dq(device const float *q_blk [[buffer(0)]],
                                  device const float *k_ctx [[buffer(1)]], device const float *v_ctx [[buffer(2)]],
                                  device const float *k_blk [[buffer(3)]], device const float *v_blk [[buffer(4)]],
                                  device const float *out [[buffer(5)]], device const float *dout [[buffer(6)]],
                                  device const float *lse [[buffer(7)]], device float *dq [[buffer(8)]],
                                  constant uint *p [[buffer(30)]],
                                  uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint B = p[0], ctx_len = p[1], nq = p[2], nkv = p[3], hd = p[4];
  uint s = gt.y / nq, h = gt.y % nq;
  if (s >= B) return;
  uint kvh = (h * nkv) / nq;
  float sc = rsqrt(float(hd));
  ulong qoff = (ulong(s) * nq + h) * hd;
  const device float *q = q_blk + qoff, *o = out + qoff, *go = dout + qoff;
  float q0 = q[li], q1 = q[li + 32u], q2 = q[li + 64u], q3 = q[li + 96u];
  float g0 = go[li], g1 = go[li + 32u], g2 = go[li + 64u], g3 = go[li + 96u];
  float D_i = simd_sum(o[li] * g0 + o[li + 32u] * g1 + o[li + 64u] * g2 + o[li + 96u] * g3);
  float lse_i = lse[s * nq + h];
  float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
  uint tot = ctx_len + B;
  for (uint j = 0u; j < tot; j++) {
    const device float *kv = (j < ctx_len) ? (k_ctx + (ulong(j) * nkv + kvh) * hd)
                                           : (k_blk + (ulong(j - ctx_len) * nkv + kvh) * hd);
    const device float *vv = (j < ctx_len) ? (v_ctx + (ulong(j) * nkv + kvh) * hd)
                                           : (v_blk + (ulong(j - ctx_len) * nkv + kvh) * hd);
    float score = simd_sum(q0 * kv[li] + q1 * kv[li + 32u] + q2 * kv[li + 64u] + q3 * kv[li + 96u]) * sc;
    float p_ij = exp(score - lse_i);
    float dp_ij = simd_sum(g0 * vv[li] + g1 * vv[li + 32u] + g2 * vv[li + 64u] + g3 * vv[li + 96u]);
    float ds_ij = p_ij * (dp_ij - D_i) * sc;
    dq0 += ds_ij * kv[li]; dq1 += ds_ij * kv[li + 32u];
    dq2 += ds_ij * kv[li + 64u]; dq3 += ds_ij * kv[li + 96u];
  }
  device float *dqr = dq + qoff;
  dqr[li] = dq0; dqr[li + 32u] = dq1; dqr[li + 64u] = dq2; dqr[li + 96u] = dq3;
}

// Bidirectional intra-block GQA backward dK_blk & dV_blk (every s in 0..B-1 attends to every j in 0..B-1!).
// Grid: gx=32, gy=B*nkv, tg=32. p: B, nq, nkv, hd
kernel void tdf5_gqa_bidir_bwd_dkv_blk(device const float *q_blk [[buffer(0)]],
                                       device const float *k_blk [[buffer(1)]], device const float *v_blk [[buffer(2)]],
                                       device const float *out [[buffer(3)]], device const float *dout [[buffer(4)]],
                                       device const float *lse [[buffer(5)]],
                                       device float *dk_blk [[buffer(6)]], device float *dv_blk [[buffer(7)]],
                                       constant uint *p [[buffer(30)]],
                                       uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint B = p[0], nq = p[1], nkv = p[2], hd = p[3];
  uint j = gt.y / nkv, kvh = gt.y % nkv;
  if (j >= B) return;
  uint grp = nq / nkv;
  float sc = rsqrt(float(hd));
  ulong koff = (ulong(j) * nkv + kvh) * hd;
  float k0 = k_blk[koff + li], k1 = k_blk[koff + li + 32u], k2 = k_blk[koff + li + 64u], k3 = k_blk[koff + li + 96u];
  float v0 = v_blk[koff + li], v1 = v_blk[koff + li + 32u], v2 = v_blk[koff + li + 64u], v3 = v_blk[koff + li + 96u];
  float dk0 = 0.0f, dk1 = 0.0f, dk2 = 0.0f, dk3 = 0.0f;
  float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f, dv3 = 0.0f;
  for (uint s = 0u; s < B; s++) {
    for (uint g = 0u; g < grp; g++) {
      uint h = kvh * grp + g;
      ulong qoff = (ulong(s) * nq + h) * hd;
      const device float *q = q_blk + qoff, *o = out + qoff, *go = dout + qoff;
      float q0 = q[li], q1 = q[li + 32u], q2 = q[li + 64u], q3 = q[li + 96u];
      float g0 = go[li], g1 = go[li + 32u], g2 = go[li + 64u], g3 = go[li + 96u];
      float score = simd_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * sc;
      float p_ij = exp(score - lse[s * nq + h]);
      float D_i = simd_sum(o[li] * g0 + o[li + 32u] * g1 + o[li + 64u] * g2 + o[li + 96u] * g3);
      float dp_ij = simd_sum(g0 * v0 + g1 * v1 + g2 * v2 + g3 * v3);
      float ds_ij = p_ij * (dp_ij - D_i) * sc;
      dk0 += ds_ij * q0; dk1 += ds_ij * q1; dk2 += ds_ij * q2; dk3 += ds_ij * q3;
      dv0 += p_ij * g0;  dv1 += p_ij * g1;  dv2 += p_ij * g2;  dv3 += p_ij * g3;
    }
  }
  dk_blk[koff + li] = dk0; dk_blk[koff + li + 32u] = dk1; dk_blk[koff + li + 64u] = dk2; dk_blk[koff + li + 96u] = dk3;
  dv_blk[koff + li] = dv0; dv_blk[koff + li + 32u] = dv1; dv_blk[koff + li + 64u] = dv2; dv_blk[koff + li + 96u] = dv3;
}

// Bidirectional GQA backward dK_ctx & dV_ctx (every s in 0..B-1 attends to every j in 0..ctx_len-1).
// Grid: gx=32, gy=ctx_len*nkv, tg=32. p: B, ctx_len, nq, nkv, hd
kernel void tdf5_gqa_bidir_bwd_dkv_ctx(device const float *q_blk [[buffer(0)]],
                                       device const float *k_ctx [[buffer(1)]], device const float *v_ctx [[buffer(2)]],
                                       device const float *out [[buffer(3)]], device const float *dout [[buffer(4)]],
                                       device const float *lse [[buffer(5)]],
                                       device float *dk_ctx [[buffer(6)]], device float *dv_ctx [[buffer(7)]],
                                       constant uint *p [[buffer(30)]],
                                       uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint B = p[0], ctx_len = p[1], nq = p[2], nkv = p[3], hd = p[4];
  uint j = gt.y / nkv, kvh = gt.y % nkv;
  if (j >= ctx_len) return;
  uint grp = nq / nkv;
  float sc = rsqrt(float(hd));
  ulong koff = (ulong(j) * nkv + kvh) * hd;
  float k0 = k_ctx[koff + li], k1 = k_ctx[koff + li + 32u], k2 = k_ctx[koff + li + 64u], k3 = k_ctx[koff + li + 96u];
  float v0 = v_ctx[koff + li], v1 = v_ctx[koff + li + 32u], v2 = v_ctx[koff + li + 64u], v3 = v_ctx[koff + li + 96u];
  float dk0 = 0.0f, dk1 = 0.0f, dk2 = 0.0f, dk3 = 0.0f;
  float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f, dv3 = 0.0f;
  for (uint s = 0u; s < B; s++) {
    for (uint g = 0u; g < grp; g++) {
      uint h = kvh * grp + g;
      ulong qoff = (ulong(s) * nq + h) * hd;
      const device float *q = q_blk + qoff, *o = out + qoff, *go = dout + qoff;
      float q0 = q[li], q1 = q[li + 32u], q2 = q[li + 64u], q3 = q[li + 96u];
      float g0 = go[li], g1 = go[li + 32u], g2 = go[li + 64u], g3 = go[li + 96u];
      float score = simd_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * sc;
      float p_ij = exp(score - lse[s * nq + h]);
      float D_i = simd_sum(o[li] * g0 + o[li + 32u] * g1 + o[li + 64u] * g2 + o[li + 96u] * g3);
      float dp_ij = simd_sum(g0 * v0 + g1 * v1 + g2 * v2 + g3 * v3);
      float ds_ij = p_ij * (dp_ij - D_i) * sc;
      dk0 += ds_ij * q0; dk1 += ds_ij * q1; dk2 += ds_ij * q2; dk3 += ds_ij * q3;
      dv0 += p_ij * g0;  dv1 += p_ij * g1;  dv2 += p_ij * g2;  dv3 += p_ij * g3;
    }
  }
  dk_ctx[koff + li] = dk0; dk_ctx[koff + li + 32u] = dk1; dk_ctx[koff + li + 64u] = dk2; dk_ctx[koff + li + 96u] = dk3;
  dv_ctx[koff + li] = dv0; dv_ctx[koff + li + 32u] = dv1; dv_ctx[koff + li + 64u] = dv2; dv_ctx[koff + li + 96u] = dv3;
}

// Extract Top-K (K=32) teacher (token_id, log_prob) per row from [R, V] logits on GPU.
// 1 TG of 256 threads per row (gt.y = row). p: R, V, K (K <= 32)
kernel void tdf5_topk_extract(device const float *logits [[buffer(0)]],
                              device uint *out_ids [[buffer(1)]],
                              device half *out_lps [[buffer(2)]],
                              constant uint *p [[buffer(30)]],
                              uint2 gt [[thread_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh_v[8];
  threadgroup uint sh_i[8];
  threadgroup float sh_s[8];
  threadgroup uint picked_ids[32];
  threadgroup float picked_vs[32];
  uint R = p[0], V = p[1], K = min(p[2], 32u);
  uint row = gt.y;
  if (row >= R) return;
  const device float *lr = logits + ulong(row) * V;

  // 1. Compute global max and log-sum-exp for exact log-probabilities
  float mx = -INFINITY;
  for (uint i = tid; i < V; i += 256u) mx = max(mx, lr[i]);
  mx = simd_max(mx);
  if (li == 0u) sh_v[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gmax = -INFINITY;
  for (uint j = 0u; j < 8u; j++) gmax = max(gmax, sh_v[j]);
  float se = 0.0f;
  for (uint i = tid; i < V; i += 256u) se += exp(lr[i] - gmax);
  se = simd_sum(se);
  if (li == 0u) sh_s[sg] = se;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float lse = gmax + log(sh_s[0] + sh_s[1] + sh_s[2] + sh_s[3] + sh_s[4] + sh_s[5] + sh_s[6] + sh_s[7]);

  // 2. Iteratively extract exact Top-K (K <= 32)
  for (uint k = 0u; k < K; k++) {
    float bv = -INFINITY;
    uint bi = 0u;
    for (uint i = tid; i < V; i += 256u) {
      float v = lr[i];
      if (v > bv) {
        bool used = false;
        for (uint u_k = 0u; u_k < k; u_k++) {
          if (picked_ids[u_k] == i) { used = true; break; }
        }
        if (!used) { bv = v; bi = i; }
      }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
      float ov = simd_shuffle_down(bv, off);
      uint oi = simd_shuffle_down(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (li == 0u) { sh_v[sg] = bv; sh_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float fv = sh_v[0]; uint fi = sh_i[0];
      for (uint j = 1u; j < 8u; j++) {
        if (sh_v[j] > fv || (sh_v[j] == fv && sh_i[j] < fi)) { fv = sh_v[j]; fi = sh_i[j]; }
      }
      picked_ids[k] = fi;
      picked_vs[k] = fv;
      out_ids[ulong(row) * K + k] = fi;
      out_lps[ulong(row) * K + k] = half(fv - lse);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Position-weighted Top-K Sparse KL loss + exact dlogits backward:
//   q_k = softmax(teacher_lps[0..K-1])
//   loss_r = -sum_k q_k * log_softmax(logits)[tok_k]
//   dlogits[r, v] = w_r * (softmax(logits)[v] - q(v))
// 1 TG of 256 threads per row (gt.y = row). p: R, V, K
kernel void tdf5_sparse_kl_bwd(device const float *logits [[buffer(0)]],
                               device const uint *tk_ids [[buffer(1)]],
                               device const half *tk_lps [[buffer(2)]],
                               device const float *row_w [[buffer(3)]],
                               device float *dlogits [[buffer(4)]],
                               device float *loss_out [[buffer(5)]],
                               constant uint *p [[buffer(30)]],
                               uint2 gt [[thread_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh_v[8], sh_s[8];
  threadgroup uint s_ids[32];
  threadgroup float s_q[32];
  uint R = p[0], V = p[1], K = min(p[2], 32u);
  uint row = gt.y;
  if (row >= R) return;
  const device float *lr = logits + ulong(row) * V;
  device float *gr = dlogits + ulong(row) * V;
  float rw = row_w[row];

  if (tid < K) {
    s_ids[tid] = tk_ids[ulong(row) * K + tid];
    s_q[tid] = exp(float(tk_lps[ulong(row) * K + tid]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float qsum = 0.0f;
    for (uint k = 0u; k < K; k++) qsum += s_q[k];
    float inv_q = (qsum > 1e-12f) ? (1.0f / qsum) : 0.0f;
    for (uint k = 0u; k < K; k++) s_q[k] *= inv_q;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float mx = -INFINITY;
  for (uint i = tid; i < V; i += 256u) mx = max(mx, lr[i]);
  mx = simd_max(mx);
  if (li == 0u) sh_v[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gmax = -INFINITY;
  for (uint j = 0u; j < 8u; j++) gmax = max(gmax, sh_v[j]);
  float se = 0.0f;
  for (uint i = tid; i < V; i += 256u) se += exp(lr[i] - gmax);
  se = simd_sum(se);
  if (li == 0u) sh_s[sg] = se;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum_e = sh_s[0] + sh_s[1] + sh_s[2] + sh_s[3] + sh_s[4] + sh_s[5] + sh_s[6] + sh_s[7];
  float inv_se = 1.0f / sum_e;
  float lse = gmax + log(sum_e);

  for (uint i = tid; i < V; i += 256u) {
    gr[i] = rw * exp(lr[i] - gmax) * inv_se;
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0u) {
    float loss = 0.0f;
    for (uint k = 0u; k < K; k++) {
      uint id = s_ids[k];
      float q = s_q[k];
      if (id < V) {
        gr[id] -= rw * q;
        loss -= q * (lr[id] - lse);
      }
    }
    loss_out[row] = rw * loss;
  }
}

// Exact FP32 LoRA dB[M, Rk] += dy^T[M, R] @ h[R, Rk] (handles arbitrary R without alignment limits).
// Grid: M * Rk threads. p: R, M, Rk
kernel void tdf5_lora_db_accum(device const float *dy [[buffer(0)]],
                               device const float *h [[buffer(1)]],
                               device float *dB [[buffer(2)]],
                               constant uint *p [[buffer(30)]],
                               uint t [[thread_position_in_grid]]) {
  uint R = p[0], M = p[1], Rk = p[2];
  if (t >= M * Rk) return;
  uint m = t / Rk, rk = t % Rk;
  float acc = 0.0f;
  for (uint r = 0u; r < R; r++) {
    acc += dy[ulong(r) * M + m] * h[ulong(r) * Rk + rk];
  }
  dB[t] += acc;
}

// Exact FP32 LoRA dA[Rk, K] += dh^T[Rk, R] @ x[R, K] (handles arbitrary R without alignment limits).
// Grid: Rk * K threads. p: R, Rk, K
kernel void tdf5_lora_da_accum(device const float *dh [[buffer(0)]],
                               device const float *x [[buffer(1)]],
                               device float *dA [[buffer(2)]],
                               constant uint *p [[buffer(30)]],
                               uint t [[thread_position_in_grid]]) {
  uint R = p[0], Rk = p[1], K = p[2];
  if (t >= Rk * K) return;
  uint rk = t / K, k = t % K;
  float acc = 0.0f;
  for (uint r = 0u; r < R; r++) {
    acc += dh[ulong(r) * Rk + rk] * x[ulong(r) * K + k];
  }
  dA[t] += acc;
}

// Fold LoRA (W_bf16[o, i] += scale * sum_r B[o, r] * A[r, i]) into BF16 weights on GPU.
// Grid: d_out * d_in threads. p: d_out, d_in, rank, scale_bits
kernel void tdf5_lora_fold_bf16(device ushort *w_bf16 [[buffer(0)]],
                                device const float *wa [[buffer(1)]],
                                device const float *wb [[buffer(2)]],
                                constant uint *p [[buffer(30)]],
                                uint t [[thread_position_in_grid]]) {
  uint d_out = p[0], d_in = p[1], rank = p[2];
  if (t >= d_out * d_in) return;
  float sc = as_type<float>(p[3]);
  uint o = t / d_in, i = t % d_in;
  float dot_v = 0.0f;
  for (uint r = 0u; r < rank; r++) {
    dot_v += wb[ulong(o) * rank + r] * wa[ulong(r) * d_in + i];
  }
  float nw = tdf5_bf(w_bf16[t]) + sc * dot_v;
  w_bf16[t] = as_type<ushort>(bfloat(nw));
}
