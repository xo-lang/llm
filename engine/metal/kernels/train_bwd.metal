// Universal architecture-agnostic Metal backward & optimizer kernels for native Xo LoRA/GRPO training.
// Shared across all models in engine/metal/ (Qwen, Gemma, Llama, Inkling, GLM, DeepSeek).
// Compiled standalone (no dependency on model-specific forward files).
#include <metal_stdlib>
using namespace metal;

static inline float tb_bf(ushort h) {
  return as_type<float>(uint(h) << 16);
}

static inline float tb_silu(float x) {
  return x / (1.0f + exp(-x));
}

// ============================================================================
// 1. Fused Masked Cross-Entropy Forward + Backward (SFT)
//    logits:  [T, V] float
//    targets: [T]    uint (token id at position t; ignored when mask[t] == 0)
//    mask:    [T]    float (1.0 supervised, 0.0 masked)
//    dlogits: [T, V] float (written: (softmax - onehot) * mask[t] * inv_sup)
//    losses:  [T]    float (written: -log(softmax[target]) * mask[t])
//    p = [T, V, as_type<uint>(inv_sup)]
//    Dispatch: grid = (T * 32, 1, 1), tg = (32, 1, 1) — 1 SIMD group per token.
// ============================================================================
kernel void bwd_ce_loss(
    device const float *logits   [[buffer(0)]],
    device const uint  *targets  [[buffer(1)]],
    device const float *mask     [[buffer(2)]],
    device float       *dlogits  [[buffer(3)]],
    device float       *losses   [[buffer(4)]],
    constant uint      *p        [[buffer(30)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]) {
  uint T = p[0];
  uint V = p[1];
  float inv_sup = as_type<float>(p[2]);
  if (gid >= T) return;

  ulong row_off = ulong(gid) * ulong(V);
  float m = mask[gid];
  if (m == 0.0f) {
    for (uint v = lane; v < V; v += 32u) {
      dlogits[row_off + v] = 0.0f;
    }
    if (lane == 0u) losses[gid] = 0.0f;
    return;
  }

  float mx = -INFINITY;
  for (uint v = lane; v < V; v += 32u) {
    mx = max(mx, logits[row_off + v]);
  }
  mx = simd_max(mx);

  float sum_e = 0.0f;
  for (uint v = lane; v < V; v += 32u) {
    sum_e += exp(logits[row_off + v] - mx);
  }
  sum_e = simd_sum(sum_e);
  float lse = mx + log(sum_e);
  uint tgt = targets[gid];
  float scale = m * inv_sup;

  for (uint v = lane; v < V; v += 32u) {
    float prob = exp(logits[row_off + v] - lse);
    float g = (v == tgt) ? (prob - 1.0f) : prob;
    dlogits[row_off + v] = g * scale;
  }
  if (lane == 0u) {
    float tgt_logit = (tgt < V) ? logits[row_off + tgt] : 0.0f;
    losses[gid] = (lse - tgt_logit) * m;
  }
}

// ============================================================================
// 2. Fused GRPO Clipped-Ratio + Exact Schulman-K3 KL Forward + Backward
//    Objective per supervised token t (minimized):
//      lp      = log softmax(logits[t])[tgt]
//      ratio   = exp(clamp(lp - old_lp[t], -10, 10))
//      pg_loss = -min(ratio * adv, clamp(ratio, 1-eps, 1+eps) * adv)
//      r_kl    = clamp(ref_lp[t] - lp, -10, 10)
//      kl_loss = exp(r_kl) - r_kl - 1   (exact Schulman K3 >= 0)
//      L_t     = (pg_loss + kl_beta * kl_loss) * mask[t] * inv_sup
//    Exact derivative w.r.t. lp:
//      d(pg_loss)/d(lp) = -ratio * adv  if unclipped, else 0
//      d(kl_loss)/d(lp) = 1 - exp(r_kl)
//      dL/d(logits[t, v]) = dL/d(lp) * (1_{v == tgt} - softmax(logits[t, v]))
//    p = [T, V, as_type<uint>(inv_sup), as_type<uint>(adv), as_type<uint>(clip_eps), as_type<uint>(kl_beta)]
//    metrics_out: [T * 4] -> (pg_loss_t, kl_t, ratio_t, clipped_t)
//    Dispatch: grid = (T * 32, 1, 1), tg = (32, 1, 1).
// ============================================================================
kernel void bwd_grpo_loss(
    device const float *logits      [[buffer(0)]],
    device const uint  *targets     [[buffer(1)]],
    device const float *mask        [[buffer(2)]],
    device const float *old_logp    [[buffer(3)]],
    device const float *ref_logp    [[buffer(4)]],
    device float       *dlogits     [[buffer(5)]],
    device float       *metrics_out [[buffer(6)]],
    constant uint      *p           [[buffer(30)]],
    uint gid                        [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]) {
  uint T = p[0];
  uint V = p[1];
  float inv_sup  = as_type<float>(p[2]);
  float adv      = as_type<float>(p[3]);
  float p4       = as_type<float>(p[4]); // GRPO: clip_lo; SAPO: tau_pos
  float kl_beta  = as_type<float>(p[5]);
  uint rl_mode   = p[6];                 // 0 = GRPO/DAPO, 1 = SAPO (arXiv:2511.20347)
  float p7       = as_type<float>(p[7]); // GRPO: clip_hi; SAPO: tau_neg
  if (gid >= T) return;

  ulong row_off = ulong(gid) * ulong(V);
  float m = mask[gid];
  if (m == 0.0f) {
    for (uint v = lane; v < V; v += 32u) {
      dlogits[row_off + v] = 0.0f;
    }
    if (lane == 0u) {
      metrics_out[gid * 4u + 0u] = 0.0f;
      metrics_out[gid * 4u + 1u] = 0.0f;
      metrics_out[gid * 4u + 2u] = 0.0f;
      metrics_out[gid * 4u + 3u] = 0.0f;
    }
    return;
  }

  float mx = -INFINITY;
  for (uint v = lane; v < V; v += 32u) {
    mx = max(mx, logits[row_off + v]);
  }
  mx = simd_max(mx);

  float sum_e = 0.0f;
  for (uint v = lane; v < V; v += 32u) {
    sum_e += exp(logits[row_off + v] - mx);
  }
  sum_e = simd_sum(sum_e);
  float lse = mx + log(sum_e);

  uint tgt = targets[gid];
  float lp = ((tgt < V) ? logits[row_off + tgt] : 0.0f) - lse;
  float diff_old = clamp(lp - old_logp[gid], -10.0f, 10.0f);
  float ratio = exp(diff_old);
  bool unclipped = true;
  float pg_loss = 0.0f;
  float dpg_dlp = 0.0f;
  if (rl_mode == 1u) {
    // SAPO (Qwen Team, Nov 2025, arXiv:2511.20347): smooth asymmetric sigmoid gate for MoE stability.
    // f(r) = (4 / tau) * sigmoid(tau * (r - 1)), df/d(log pi) = 4 * sig * (1 - sig) * r
    float tau = (adv >= 0.0f) ? p4 : p7;
    float z = clamp(tau * (ratio - 1.0f), -20.0f, 20.0f);
    float sig = 1.0f / (1.0f + exp(-z));
    float gate_grad = 4.0f * sig * (1.0f - sig);
    pg_loss = -(4.0f / tau) * sig * adv;
    dpg_dlp = -gate_grad * ratio * adv;
    unclipped = (gate_grad >= 0.5f);
  } else {
    float lo = 1.0f - p4;
    float hi = 1.0f + p7;
    float ratio_c = clamp(ratio, lo, hi);
    float surr1 = ratio * adv;
    float surr2 = ratio_c * adv;
    unclipped = (surr1 <= surr2);
    pg_loss = -min(surr1, surr2);
    dpg_dlp = unclipped ? (-ratio * adv) : 0.0f;
  }

  float r_kl = clamp(ref_logp[gid] - lp, -10.0f, 10.0f);
  float exp_rkl = exp(r_kl);
  float kl_val = exp_rkl - r_kl - 1.0f;
  float dkl_dlp = (r_kl > -10.0f && r_kl < 10.0f) ? (1.0f - exp_rkl) : 0.0f;

  float dL_dlp = (dpg_dlp + kl_beta * dkl_dlp) * m * inv_sup;
  for (uint v = lane; v < V; v += 32u) {
    float prob = exp(logits[row_off + v] - lse);
    float dlp_dz = (v == tgt) ? (1.0f - prob) : (-prob);
    dlogits[row_off + v] = dL_dlp * dlp_dz;
  }
  if (lane == 0u) {
    metrics_out[gid * 4u + 0u] = pg_loss * m;
    metrics_out[gid * 4u + 1u] = kl_val * m;
    metrics_out[gid * 4u + 2u] = ratio * m;
    metrics_out[gid * 4u + 3u] = (unclipped ? 0.0f : 1.0f) * m;
  }
}

// ============================================================================
// 3. Exact RMSNorm Backward (compiler-derived from pure Xo via `compiler/autodiff`)
//    Supports both `w` and `(1 + w)` norm styles.
//    p = [T, D, as_type<uint>(eps), plus_one]
// ============================================================================
static inline float wg_sum_bwd_rmsnorm(float v, threadgroup float *s_red, uint lid, uint lane, uint sidx, uint n_sg) {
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

kernel void bwd_rmsnorm(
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
  if (row >= T_cnt || D == 0u) return;
  uint base = row * D;
  float acc_5 = 0.0f;
  float acc_17 = 0.0f;
  for (uint d = lid; d < D; d += tg_w) {
    float v_0 = x[base + d];
    float v_1 = w[d];
    float v_4 = (v_0 * v_0);
    float v_11 = (v_1 + 1.0f);
    float v_12 = ((p[3] != 0u) ? v_11 : v_1);
    float v_13 = dy[base + d];
    float v_14 = (v_13 * v_12);
    float v_16 = (v_14 * v_0);
    acc_5 += v_4;
    acc_17 += v_16;
  }
  float s_5 = wg_sum_bwd_rmsnorm(acc_5, s_red, lid, lane, sidx, n_sg);
  float s_17 = wg_sum_bwd_rmsnorm(acc_17, s_red, lid, lane, sidx, n_sg);
  float s_7 = (s_5 / float(D));
  float s_8 = (s_7 + as_type<float>(p[2]));
  float s_9 = rsqrt(s_8);
  float s_19 = (s_9 * s_9);
  float s_20 = (s_19 * s_9);
  float s_21 = (-0.5f * s_20);
  float s_22 = (s_17 * s_21);
  float s_23 = (s_22 / float(D));
  for (uint d = lid; d < D; d += tg_w) {
    float v_0 = x[base + d];
    float v_1 = w[d];
    float v_11 = (v_1 + 1.0f);
    float v_12 = ((p[3] != 0u) ? v_11 : v_1);
    float v_13 = dy[base + d];
    float v_14 = (v_13 * v_12);
    float v_15 = (v_14 * s_9);
    float v_24 = (s_23 * v_0);
    float v_25 = (v_15 + v_24);
    float v_26 = (v_25 + v_24);
    dx[base + d] = v_26;
  }
}

// ============================================================================
// 4. Exact SwiGLU Backward: y = silu(g) * u
//    du = dy * silu(g)
//    dg = dy * u * sig(g) * (1 + g * (1 - sig(g)))
//    p = [N]
// ============================================================================
kernel void bwd_swiglu(
    device const float *g   [[buffer(0)]],
    device const float *u   [[buffer(1)]],
    device const float *dy  [[buffer(2)]],
    device float       *dg  [[buffer(3)]],
    device float       *du  [[buffer(4)]],
    constant uint      *p   [[buffer(30)]],
    uint idx                [[thread_position_in_grid]]) {
  if (idx >= p[0]) return;
  float gv = g[idx];
  float uv = u[idx];
  float dyv = dy[idx];
  float sig = 1.0f / (1.0f + exp(-gv));
  float silu_g = gv * sig;
  float dsilu = sig * (1.0f + gv * (1.0f - sig));
  du[idx] = dyv * silu_g;
  dg[idx] = dyv * uv * dsilu;
}

// ============================================================================
// 5. Exact Half-Split RoPE Backward (inverse rotation: transpose of 2x2 rotation)
//    Forward:  y0 = x0*c - x1*s,  y1 = x0*s + x1*c
//    Backward: dx0 = dy0*c + dy1*s,  dx1 = -dy0*s + dy1*c
//    x layout: [T, H, D], rotates first rot_dim dims in pairs (j, j + rot_dim/2).
//    p = [T, H, D, rot_dim, as_type<uint>(theta)]
// ============================================================================
kernel void bwd_rope(
    device const float *dy  [[buffer(0)]],
    device float       *dx  [[buffer(1)]],
    constant uint      *p   [[buffer(30)]],
    uint idx                [[thread_position_in_grid]]) {
  uint T = p[0];
  uint H = p[1];
  uint D = p[2];
  uint rot = p[3];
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
  float dy0 = dy[base + j];
  float dy1 = dy[base + j + half_r];
  dx[base + j]          =  dy0 * c + dy1 * s;
  dx[base + j + half_r] = -dy0 * s + dy1 * c;
  // Pass-through for unrotated tail dimensions when rot < D
  if (j == 0u && rot < D) {
    for (uint d = rot; d < D; d++) {
      dx[base + d] = dy[base + d];
    }
  }
}

// ============================================================================
// 6. Universal Tiled `simdgroup_float8x8` LoRA Backward Primitives (32x32x32)
//    y = Wx + scale * ((x @ A^T) @ B^T)
//      x:  [T, D_in],  A: [R, D_in],  B: [D_out, R],  dy: [T, D_out]
//    Dispatch: gx = ((N + 31) / 32) * 128, gy = (M + 31) / 32, gw = 128
// ============================================================================

// High-occupancy SIMD-parallel h[t, r] = dot(x[t, :], A[r, :]).
// 1 SIMD group (32 lanes) per (t, r) -> T*R SIMD groups saturating all GPU cores with coalesced loads!
// Dispatch: grid = (T * R * 32, 1, 1), tg = (32, 1, 1). p = [T, D_in, R]
kernel void bwd_lora_h(
    device const float *x [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device float       *h [[buffer(2)]],
    constant uint      *p [[buffer(30)]],
    uint gid              [[threadgroup_position_in_grid]],
    uint lane             [[thread_index_in_simdgroup]]) {
  uint T = p[0], D_in = p[1], R = p[2];
  if (gid >= T * R) return;
  uint t = gid / R;
  uint r = gid % R;
  ulong xoff = ulong(t) * ulong(D_in);
  ulong aoff = ulong(r) * ulong(D_in);
  float acc = 0.0f;
  for (uint k = lane; k < D_in; k += 32u) {
    acc += x[xoff + k] * A[aoff + k];
  }
  acc = simd_sum(acc);
  if (lane == 0u) h[gid] = acc;
}

// High-occupancy coalesced dh[t, r] = scale * sum_o dy[t, o] * B[o, r].
// 128-thread TG (4 o-stripes x 32 r-lanes) per (t, r_tile) -> 100% coalesced 128B reads of B[o, r..r+31]!
// Dispatch: gx = ((R + 31) / 32) * 128, gy = T, gw = 128. p = [T, D_out, R, as_type<uint>(scale)]
kernel void bwd_lora_dh(
    device const float *dy [[buffer(0)]],
    device const float *B  [[buffer(1)]],
    device float       *dh [[buffer(2)]],
    constant uint      *p  [[buffer(30)]],
    uint2 tg               [[threadgroup_position_in_grid]],
    uint lid               [[thread_index_in_threadgroup]]) {
  uint T = p[0], D_out = p[1], R = p[2];
  float scale = as_type<float>(p[3]);
  uint t = tg.y;
  uint r = tg.x * 32u + (lid & 31u);
  uint o_sub = lid >> 5; // 0..3
  ulong dyoff = ulong(t) * ulong(D_out);
  float acc = 0.0f;
  if (t < T && r < R) {
    for (uint o = o_sub; o < D_out; o += 4u) {
      acc += dy[dyoff + o] * B[ulong(o) * ulong(R) + r];
    }
  }
  threadgroup float red[4][32];
  red[o_sub][lid & 31u] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (o_sub == 0u && t < T && r < R) {
    float tot = red[0][lid & 31u] + red[1][lid & 31u] + red[2][lid & 31u] + red[3][lid & 31u];
    dh[ulong(t) * ulong(R) + r] = tot * scale;
  }
}

// dB[D_out, R] += scale * (dy[T, D_out]^T @ h[T, R]). p = [T, D_out, R, as_type<uint>(scale)]
kernel void bwd_lora_db(
    device const float *dy [[buffer(0)]],
    device const float *h  [[buffer(1)]],
    device float       *dB [[buffer(2)]],
    constant uint      *p  [[buffer(30)]],
    uint2 tg               [[threadgroup_position_in_grid]],
    uint lid               [[thread_index_in_threadgroup]],
    uint sg                [[simdgroup_index_in_threadgroup]]) {
  uint K = p[0], M = p[1], N = p[2];
  float scale = as_type<float>(p[3]);
  uint m0 = tg.y * 32u, n0 = tg.x * 32u;
  uint sg_r = (sg >> 1) * 16u, sg_c = (sg & 1u) * 16u;
  threadgroup float As[32][32];
  threadgroup float Bs[32][32];
  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint k0 = 0u; k0 < K; k0 += 32u) {
    for (uint e = lid; e < 1024u; e += 128u) {
      uint r = e >> 5, c = e & 31u;
      // As[m_loc][k_loc] = dy[k0 + k_loc, m0 + m_loc]
      As[r][c] = (k0 + c < K && m0 + r < M) ? dy[ulong(k0 + c) * ulong(M) + (m0 + r)] : 0.0f;
      Bs[r][c] = (k0 + r < K && n0 + c < N) ? h[ulong(k0 + r) * ulong(N) + (n0 + c)] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_float8x8 a0, a1, b0, b1;
      simdgroup_load(a0, &As[sg_r][kk], 32);
      simdgroup_load(a1, &As[sg_r + 8u][kk], 32);
      simdgroup_load(b0, &Bs[kk][sg_c], 32);
      simdgroup_load(b1, &Bs[kk][sg_c + 8u], 32);
      simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
      simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
      simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
      simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  simdgroup_store(acc00, &As[sg_r][sg_c], 32);
  simdgroup_store(acc01, &As[sg_r][sg_c + 8u], 32);
  simdgroup_store(acc10, &As[sg_r + 8u][sg_c], 32);
  simdgroup_store(acc11, &As[sg_r + 8u][sg_c + 8u], 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lid; e < 1024u; e += 128u) {
    uint r = e >> 5, c = e & 31u;
    if (m0 + r < M && n0 + c < N) dB[ulong(m0 + r) * ulong(N) + (n0 + c)] += As[r][c] * scale;
  }
}

// dA[R, D_in] += dh[T, R]^T @ x[T, D_in]. p = [T, D_in, R]
kernel void bwd_lora_da(
    device const float *dh [[buffer(0)]],
    device const float *x  [[buffer(1)]],
    device float       *dA [[buffer(2)]],
    constant uint      *p  [[buffer(30)]],
    uint2 tg               [[threadgroup_position_in_grid]],
    uint lid               [[thread_index_in_threadgroup]],
    uint sg                [[simdgroup_index_in_threadgroup]]) {
  uint K = p[0], N = p[1], M = p[2];
  uint m0 = tg.y * 32u, n0 = tg.x * 32u;
  uint sg_r = (sg >> 1) * 16u, sg_c = (sg & 1u) * 16u;
  threadgroup float As[32][32];
  threadgroup float Bs[32][32];
  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint k0 = 0u; k0 < K; k0 += 32u) {
    for (uint e = lid; e < 1024u; e += 128u) {
      uint r = e >> 5, c = e & 31u;
      As[r][c] = (k0 + c < K && m0 + r < M) ? dh[ulong(k0 + c) * ulong(M) + (m0 + r)] : 0.0f;
      Bs[r][c] = (k0 + r < K && n0 + c < N) ? x[ulong(k0 + r) * ulong(N) + (n0 + c)] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_float8x8 a0, a1, b0, b1;
      simdgroup_load(a0, &As[sg_r][kk], 32);
      simdgroup_load(a1, &As[sg_r + 8u][kk], 32);
      simdgroup_load(b0, &Bs[kk][sg_c], 32);
      simdgroup_load(b1, &Bs[kk][sg_c + 8u], 32);
      simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
      simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
      simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
      simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  simdgroup_store(acc00, &As[sg_r][sg_c], 32);
  simdgroup_store(acc01, &As[sg_r][sg_c + 8u], 32);
  simdgroup_store(acc10, &As[sg_r + 8u][sg_c], 32);
  simdgroup_store(acc11, &As[sg_r + 8u][sg_c + 8u], 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lid; e < 1024u; e += 128u) {
    uint r = e >> 5, c = e & 31u;
    if (m0 + r < M && n0 + c < N) dA[ulong(m0 + r) * ulong(N) + (n0 + c)] += As[r][c];
  }
}

// dx[T, D_in] += dh[T, R] @ A[R, D_in]. p = [T, D_in, R]
kernel void bwd_lora_dx(
    device const float *dh [[buffer(0)]],
    device const float *A  [[buffer(1)]],
    device float       *dx [[buffer(2)]],
    constant uint      *p  [[buffer(30)]],
    uint2 tg               [[threadgroup_position_in_grid]],
    uint lid               [[thread_index_in_threadgroup]],
    uint sg                [[simdgroup_index_in_threadgroup]]) {
  uint M = p[0], N = p[1], K = p[2];
  uint m0 = tg.y * 32u, n0 = tg.x * 32u;
  uint sg_r = (sg >> 1) * 16u, sg_c = (sg & 1u) * 16u;
  threadgroup float As[32][32];
  threadgroup float Bs[32][32];
  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint k0 = 0u; k0 < K; k0 += 32u) {
    for (uint e = lid; e < 1024u; e += 128u) {
      uint r = e >> 5, c = e & 31u;
      As[r][c] = (m0 + r < M && k0 + c < K) ? dh[ulong(m0 + r) * ulong(K) + (k0 + c)] : 0.0f;
      Bs[r][c] = (k0 + r < K && n0 + c < N) ? A[ulong(k0 + r) * ulong(N) + (n0 + c)] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_float8x8 a0, a1, b0, b1;
      simdgroup_load(a0, &As[sg_r][kk], 32);
      simdgroup_load(a1, &As[sg_r + 8u][kk], 32);
      simdgroup_load(b0, &Bs[kk][sg_c], 32);
      simdgroup_load(b1, &Bs[kk][sg_c + 8u], 32);
      simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
      simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
      simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
      simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  simdgroup_store(acc00, &As[sg_r][sg_c], 32);
  simdgroup_store(acc01, &As[sg_r][sg_c + 8u], 32);
  simdgroup_store(acc10, &As[sg_r + 8u][sg_c], 32);
  simdgroup_store(acc11, &As[sg_r + 8u][sg_c + 8u], 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lid; e < 1024u; e += 128u) {
    uint r = e >> 5, c = e & 31u;
    if (m0 + r < M && n0 + c < N) dx[ulong(m0 + r) * ulong(N) + (n0 + c)] += As[r][c];
  }
}

// ============================================================================
// 7. Frozen 4-bit MLX Affine Quantized Linear Backward: dx += dy @ W_q4
//    W_q4 layout (group_size = 64):
//      w: [D_out, D_in / 8]  uint  (8 4-bit nibbles per uint)
//      s: [D_out, D_in / 64] bf16  (per-group scale)
//      b: [D_out, D_in / 64] bf16  (per-group bias)
//    p = [T, D_out, D_in, accumulate_flag]
//    Dispatch: grid = (T * D_in, 1, 1)
// ============================================================================
kernel void bwd_q4_dx(
    device const float  *dy [[buffer(0)]],
    device const uint   *w  [[buffer(1)]],
    device const ushort *s  [[buffer(2)]],
    device const ushort *b  [[buffer(3)]],
    device float        *dx [[buffer(4)]],
    constant uint       *p  [[buffer(30)]],
    uint idx                [[thread_position_in_grid]]) {
  uint T = p[0], D_out = p[1], D_in = p[2], accum = p[3];
  if (idx >= T * D_in) return;
  uint t = idx / D_in;
  uint k = idx % D_in;

  uint words = D_in >> 3;
  uint grps  = D_in >> 6;
  uint w_col = k >> 3;
  uint shift = (k & 7u) << 2;
  uint g_col = k >> 6;

  ulong dy_row = ulong(t) * ulong(D_out);
  float acc = 0.0f;
  for (uint o = 0u; o < D_out; o++) {
    uint packed = w[ulong(o) * ulong(words) + w_col];
    float q = float((packed >> shift) & 15u);
    float sc = tb_bf(s[ulong(o) * ulong(grps) + g_col]);
    float bi = tb_bf(b[ulong(o) * ulong(grps) + g_col]);
    acc += dy[dy_row + o] * (q * sc + bi);
  }
  if (accum != 0u) {
    dx[idx] += acc;
  } else {
    dx[idx] = acc;
  }
}

// ============================================================================
// 8. Exact Causal GQA Attention Backward (dQ, dK, dV)
//    Q, dQ, O, dO: [T, Hq, D]
//    K, V, dK, dV: [T, Hkv, D]
//    Step A (`bwd_attn_dq`): 1 threadgroup (32 lanes) per (t, hq) -> writes dQ[t, hq, :] and D_vec[t, hq] = dot(dO, O)
//    Step B (`bwd_attn_dkv`): 1 threadgroup (32 lanes) per (s, hkv) -> writes dK[s, hkv, :] and dV[s, hkv, :]
//    p = [T, Hq, Hkv, D, as_type<uint>(scale)]
// ============================================================================
kernel void bwd_attn_dq(
    device const float *Q     [[buffer(0)]],
    device const float *K     [[buffer(1)]],
    device const float *V     [[buffer(2)]],
    device const float *O     [[buffer(3)]],
    device const float *dO    [[buffer(4)]],
    device float       *dQ    [[buffer(5)]],
    device float       *D_vec [[buffer(6)]],
    device float       *lse_v [[buffer(7)]],
    constant uint      *p     [[buffer(30)]],
    uint gid                  [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]) {
  uint T = p[0], Hq = p[1], Hkv = p[2], D = p[3];
  float scale = as_type<float>(p[4]);
  if (gid >= T * Hq) return;

  uint t = gid / Hq;
  uint hq = gid % Hq;
  uint hkv = hq / (Hq / Hkv);
  ulong q_off = (ulong(t) * ulong(Hq) + ulong(hq)) * ulong(D);

  // Compute D_i = dot(dO[t, hq], O[t, hq])
  float di = 0.0f;
  for (uint d = lane; d < D; d += 32u) {
    di += dO[q_off + d] * O[q_off + d];
  }
  di = simd_sum(di);
  if (lane == 0u) D_vec[gid] = di;

  // Pass 1: causal log-sum-exp for (t, hq)
  float mx = -INFINITY;
  for (uint s = 0u; s <= t; s++) {
    ulong k_off = (ulong(s) * ulong(Hkv) + ulong(hkv)) * ulong(D);
    float dot_qk = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
      dot_qk += Q[q_off + d] * K[k_off + d];
    }
    float sc = simd_sum(dot_qk) * scale;
    mx = max(mx, sc);
  }
  float sum_e = 0.0f;
  for (uint s = 0u; s <= t; s++) {
    ulong k_off = (ulong(s) * ulong(Hkv) + ulong(hkv)) * ulong(D);
    float dot_qk = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
      dot_qk += Q[q_off + d] * K[k_off + d];
    }
    sum_e += exp(simd_sum(dot_qk) * scale - mx);
  }
  float lse = mx + log(sum_e);
  if (lane == 0u) lse_v[gid] = lse;

  // Pass 2: accumulate dQ[t, hq, d] = sum_{s <= t} dS_{t,s} * scale * K[s, hkv, d]
  for (uint d = lane; d < D; d += 32u) {
    dQ[q_off + d] = 0.0f;
  }
  for (uint s = 0u; s <= t; s++) {
    ulong k_off = (ulong(s) * ulong(Hkv) + ulong(hkv)) * ulong(D);
    float dot_qk = 0.0f;
    float dot_dov = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
      dot_qk  += Q[q_off + d] * K[k_off + d];
      dot_dov += dO[q_off + d] * V[k_off + d];
    }
    float prob = exp(simd_sum(dot_qk) * scale - lse);
    float dp = simd_sum(dot_dov);
    float ds = prob * (dp - di) * scale;
    for (uint d = lane; d < D; d += 32u) {
      dQ[q_off + d] += ds * K[k_off + d];
    }
  }
}

kernel void bwd_attn_dkv(
    device const float *Q     [[buffer(0)]],
    device const float *K     [[buffer(1)]],
    device const float *V     [[buffer(2)]],
    device const float *dO    [[buffer(3)]],
    device const float *D_vec [[buffer(4)]],
    device const float *lse_v [[buffer(5)]],
    device float       *dK    [[buffer(6)]],
    device float       *dV    [[buffer(7)]],
    constant uint      *p     [[buffer(30)]],
    uint gid                  [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]) {
  uint T = p[0], Hq = p[1], Hkv = p[2], D = p[3];
  float scale = as_type<float>(p[4]);
  if (gid >= T * Hkv) return;

  uint s = gid / Hkv;
  uint hkv = gid % Hkv;
  uint g_ratio = Hq / Hkv;
  ulong kv_off = (ulong(s) * ulong(Hkv) + ulong(hkv)) * ulong(D);

  for (uint d = lane; d < D; d += 32u) {
    dK[kv_off + d] = 0.0f;
    dV[kv_off + d] = 0.0f;
  }

  for (uint g = 0u; g < g_ratio; g++) {
    uint hq = hkv * g_ratio + g;
    for (uint t = s; t < T; t++) {
      ulong q_off = (ulong(t) * ulong(Hq) + ulong(hq)) * ulong(D);
      uint q_id = t * Hq + hq;
      float lse = lse_v[q_id];
      float di = D_vec[q_id];

      float dot_qk = 0.0f;
      float dot_dov = 0.0f;
      for (uint d = lane; d < D; d += 32u) {
        dot_qk  += Q[q_off + d] * K[kv_off + d];
        dot_dov += dO[q_off + d] * V[kv_off + d];
      }
      float prob = exp(simd_sum(dot_qk) * scale - lse);
      float dp = simd_sum(dot_dov);
      float ds = prob * (dp - di) * scale;
      for (uint d = lane; d < D; d += 32u) {
        dV[kv_off + d] += prob * dO[q_off + d];
        dK[kv_off + d] += ds * Q[q_off + d];
      }
    }
  }
}

// ============================================================================
// 9. Fused GPU AdamW Optimizer Step (in-place on f32 master weights + moments)
//    p = [N, as_type<uint>(lr), as_type<uint>(beta1), as_type<uint>(beta2),
//         as_type<uint>(eps), as_type<uint>(wd), as_type<uint>(bc1_inv),
//         as_type<uint>(bc2_inv), as_type<uint>(grad_scale)]
// ============================================================================
kernel void adamw_step(
    device float       *w    [[buffer(0)]],
    device const float *grad [[buffer(1)]],
    device float       *m    [[buffer(2)]],
    device float       *v    [[buffer(3)]],
    constant uint      *p    [[buffer(30)]],
    uint idx                 [[thread_position_in_grid]]) {
  if (idx >= p[0]) return;
  float lr         = as_type<float>(p[1]);
  float beta1      = as_type<float>(p[2]);
  float beta2      = as_type<float>(p[3]);
  float eps        = as_type<float>(p[4]);
  float wd         = as_type<float>(p[5]);
  float bc1_inv    = as_type<float>(p[6]);
  float bc2_inv    = as_type<float>(p[7]);
  float grad_scale = as_type<float>(p[8]);

  float g = grad[idx] * grad_scale;
  float mv = beta1 * m[idx] + (1.0f - beta1) * g;
  float vv = beta2 * v[idx] + (1.0f - beta2) * g * g;
  m[idx] = mv;
  v[idx] = vv;

  float m_hat = mv * bc1_inv;
  float v_hat = vv * bc2_inv;
  float wv = w[idx];
  w[idx] = wv * (1.0f - lr * wd) - lr * (m_hat / (sqrt(v_hat) + eps));
}
