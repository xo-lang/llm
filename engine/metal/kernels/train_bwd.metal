// Universal architecture-agnostic Metal backward & optimizer kernels for native Xo LoRA/GRPO training.
// Shared across all models in engine/metal/ (Qwen, Gemma, Llama, Inkling, GLM, DeepSeek).
// Compiled standalone (no dependency on model-specific forward files).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

static inline float tb_bf(ushort h) {
  return as_type<float>(uint(h) << 16);
}

static inline float4 tb_nib4(uint v) {
  return float4((uint4(v) >> uint4(0, 4, 8, 12)) & 15u);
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
// xo:shape logits: [T, V]
// xo:shape targets: [T]
// xo:shape mask: [T]
// xo:shape dlogits: [T, V]
// xo:shape losses: [T]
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
// 1b. Fused Masked Cross-Entropy + Full-Vocabulary Forward-KL Anchor (SFT)
//     Objective per supervised token t (minimized):
//       L_t = CE(p_theta, y_t) + kl_beta * KL(p_ref || p_theta)
//           = -log p_theta(y_t) + kl_beta * sum_v p_ref(v) * (log p_ref(v) - log p_theta(v))
//     Exact derivative w.r.t. student logit z_s[t, v]:
//       dL_t / dz_s[t, v] = ((1 + kl_beta) * p_theta(v) - kl_beta * p_ref(v) - 1_{v == y_t}) * mask[t] * inv_sup
//     Safe for in-place aliasing `dlogits == ref_logits` (each lane reads ref_logits[v]
//     into a register after both reductions complete and before storing dlogits[v]).
//     p = [T, V, as_type<uint>(inv_sup), as_type<uint>(kl_beta)]
//     Dispatch: grid = (T * 32, 1, 1), tg = (32, 1, 1) — 1 SIMD group per token.
// ============================================================================
kernel void bwd_ce_fkl_loss(
    device const float *logits     [[buffer(0)]],
    device const float *ref_logits [[buffer(1)]],
    device const uint  *targets    [[buffer(2)]],
    device const float *mask       [[buffer(3)]],
    device float       *dlogits    [[buffer(4)]],
    device float       *losses     [[buffer(5)]],
    device float       *kl_losses  [[buffer(6)]],
    constant uint      *p          [[buffer(30)]],
    uint gid                       [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]]) {
  uint T = p[0];
  uint V = p[1];
  float inv_sup = as_type<float>(p[2]);
  float kl_beta = as_type<float>(p[3]);
  if (gid >= T) return;

  ulong row_off = ulong(gid) * ulong(V);
  float m = mask[gid];
  if (m == 0.0f) {
    for (uint v = lane; v < V; v += 32u) {
      dlogits[row_off + v] = 0.0f;
    }
    if (lane == 0u) {
      losses[gid] = 0.0f;
      kl_losses[gid] = 0.0f;
    }
    return;
  }

  float mx_s = -INFINITY;
  float mx_r = -INFINITY;
  for (uint v = lane; v < V; v += 32u) {
    mx_s = max(mx_s, logits[row_off + v]);
    mx_r = max(mx_r, ref_logits[row_off + v]);
  }
  mx_s = simd_max(mx_s);
  mx_r = simd_max(mx_r);

  float sum_s = 0.0f;
  float sum_r = 0.0f;
  for (uint v = lane; v < V; v += 32u) {
    sum_s += exp(logits[row_off + v] - mx_s);
    sum_r += exp(ref_logits[row_off + v] - mx_r);
  }
  float lse_s = mx_s + log(simd_sum(sum_s));
  float lse_r = mx_r + log(simd_sum(sum_r));
  uint tgt = targets[gid];
  float scale = m * inv_sup;

  float kl_acc = 0.0f;
  for (uint v = lane; v < V; v += 32u) {
    float ls = logits[row_off + v] - lse_s;
    float lr = ref_logits[row_off + v] - lse_r;
    float ps = exp(ls);
    float pr = exp(lr);
    kl_acc += pr * (lr - ls);
    float g = (1.0f + kl_beta) * ps - kl_beta * pr - ((v == tgt) ? 1.0f : 0.0f);
    dlogits[row_off + v] = g * scale;
  }
  kl_acc = simd_sum(kl_acc);
  if (lane == 0u) {
    float tgt_logit = (tgt < V) ? logits[row_off + tgt] : 0.0f;
    losses[gid] = (lse_s - tgt_logit) * m;
    kl_losses[gid] = max(kl_acc, 0.0f) * m;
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
  float raw_diff = lp - old_logp[gid];
  bool diff_clamped = (raw_diff <= -10.0f || raw_diff >= 10.0f);
  float diff_old = clamp(raw_diff, -10.0f, 10.0f);
  float ratio = exp(diff_old);
  bool unclipped = true;
  float pg_loss = 0.0f;
  float dpg_dlp = 0.0f;
  if (rl_mode == 1u) {
    // SAPO (Qwen Team, Nov 2025, arXiv:2511.20347): smooth asymmetric sigmoid gate for MoE stability.
    // f(r) = (4 / tau) * sigmoid(tau * (r - 1)), df/d(log pi) = 4 * sig * (1 - sig) * r
    float tau = max((adv >= 0.0f) ? p4 : p7, 1e-6f);
    float raw_z = tau * (ratio - 1.0f);
    float z = clamp(raw_z, -20.0f, 20.0f);
    float sig = 1.0f / (1.0f + exp(-z));
    float gate_grad = 4.0f * sig * (1.0f - sig);
    pg_loss = -(4.0f / tau) * sig * adv;
    bool z_clamped = (raw_z <= -20.0f || raw_z >= 20.0f);
    dpg_dlp = (diff_clamped || z_clamped) ? 0.0f : (-gate_grad * ratio * adv);
    unclipped = (!diff_clamped && !z_clamped && gate_grad >= 0.5f);
  } else {
    float lo = 1.0f - p4;
    float hi = 1.0f + p7;
    float ratio_c = clamp(ratio, lo, hi);
    float surr1 = ratio * adv;
    float surr2 = ratio_c * adv;
    unclipped = (surr1 <= surr2) && !diff_clamped;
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
  float res = s_red[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return res;
}

// xo:shape x: [T, D]
// xo:shape w: [D]
// xo:shape dy: [T, D]
// xo:shape dx: [T, D]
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
  ulong base = ulong(row) * ulong(D);
  if ((D & 3u) == 0u) {
    float4 acc4_5 = float4(0.0f);
    float4 acc4_17 = float4(0.0f);
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(x + base))[d4];
      float4 v_1 = ((device const float4 *)w)[d4];
      float4 v_4 = (v_0 * v_0);
      float4 v_11 = (v_1 + 1.0f);
      float4 v_12 = ((p[3] != 0u) ? float4(v_11) : float4(v_1));
      float4 v_13 = ((device const float4 *)(dy + base))[d4];
      float4 v_14 = (v_13 * v_12);
      float4 v_16 = (v_14 * v_0);
      acc4_5 += v_4;
      acc4_17 += v_16;
    }
    float acc_5 = (acc4_5.x + acc4_5.y) + (acc4_5.z + acc4_5.w);
    float acc_17 = (acc4_17.x + acc4_17.y) + (acc4_17.z + acc4_17.w);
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
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(x + base))[d4];
      float4 v_1 = ((device const float4 *)w)[d4];
      float4 v_11 = (v_1 + 1.0f);
      float4 v_12 = ((p[3] != 0u) ? float4(v_11) : float4(v_1));
      float4 v_13 = ((device const float4 *)(dy + base))[d4];
      float4 v_14 = (v_13 * v_12);
      float4 v_15 = (v_14 * s_9);
      float4 v_24 = (s_23 * v_0);
      float4 v_25 = (v_15 + v_24);
      float4 v_26 = (v_25 + v_24);
      ((device float4 *)(dx + base))[d4] = float4(v_26);
    }
  } else {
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
}

// ============================================================================
// 4. Compiler-Derived SwiGLU Backward (`compiler/autodiff`, ADR 0794): y = silu(g) * u
//    Fused multi-output VJP computing both `dg` and `du` in one pass.
//    p = [N]
// ============================================================================
// xo:shape g: [N]
// xo:shape u: [N]
// xo:shape dy: [N]
// xo:shape dg: [N]
// xo:shape du: [N]
kernel void bwd_swiglu(
    device const float *g [[buffer(0)]],
    device const float *u [[buffer(1)]],
    device const float *dy [[buffer(2)]],
    device float *dg [[buffer(3)]],
    device float *du [[buffer(4)]],
    constant uint *p [[buffer(30)]],
    uint idx [[thread_position_in_grid]]) {
  uint N = p[0];
  if (idx >= N) return;
  float v_0 = g[idx];
  float v_1 = u[idx];
  float v_2 = (1.0f / (1.0f + exp(-v_0)));
  float v_3 = (v_0 * v_2);
  float v_4 = dy[idx];
  float v_5 = (v_4 * v_1);
  float v_6 = (v_4 * v_3);
  float v_7 = (v_5 * v_2);
  float v_8 = (v_5 * v_0);
  float v_10 = (1.0f - v_2);
  float v_11 = (v_2 * v_10);
  float v_12 = (v_8 * v_11);
  float v_13 = (v_7 + v_12);
  dg[idx] = v_13;
  du[idx] = v_6;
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

// Apple M5 NAX `matmul2d` h[T, R] = x[T, D_in] @ A[R, D_in]^T.
// Dispatch: run_tile(64, 32) -> M = T, N = R. p = [T, D_in, R]
// xo:shape x: [T, D_in]
// xo:shape A: [R, D_in]
// xo:shape h: [T, R]
kernel void bwd_lora_h(
    device const float *x [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device float       *h [[buffer(2)]],
    constant uint      *p [[buffer(30)]],
    uint2 tg              [[threadgroup_position_in_grid]]) {
  uint M = p[0], K = p[1], N = p[2];
  uint m0 = tg.y * 64u, n0 = tg.x * 32u;
  if (m0 >= M || n0 >= N) return;
  tensor<device float, dextents<int32_t, 2>, tensor_inline> X((device float *)x, dextents<int32_t, 2>(K, M));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> W((device float *)A, dextents<int32_t, 2>(K, N));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(h, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, true, false);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mX = X.slice(0, m0);
  auto mW = W.slice(0, n0);
  auto mC = C.slice(n0, m0);
  op.run(mX, mW, mC);
}

// Apple M5 NAX `matmul2d` dh[T, R] = scale * (dy[T, D_out] @ B[D_out, R]).
// Dispatch: run_tile(64, 32) -> M = T, N = R. p = [T, D_out, R, as_type<uint>(scale)]
// xo:shape dy: [T, D_out]
// xo:shape B: [D_out, R]
// xo:shape dh: [T, R]
kernel void bwd_lora_dh(
    device const float *dy [[buffer(0)]],
    device const float *B  [[buffer(1)]],
    device float       *dh [[buffer(2)]],
    constant uint      *p  [[buffer(30)]],
    uint2 tg               [[threadgroup_position_in_grid]]) {
  uint M = p[0], K = p[1], N = p[2];
  float scale = as_type<float>(p[3]);
  uint m0 = tg.y * 64u, n0 = tg.x * 32u;
  if (m0 >= M || n0 >= N) return;
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A((device float *)dy, dextents<int32_t, 2>(K, M));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> W((device float *)B, dextents<int32_t, 2>(N, K));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(dh, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mA = A.slice(0, m0);
  auto mB = W.slice(n0, 0);
  auto mC = C.slice(n0, m0);
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(mA)>, metal::remove_addrspace_t<decltype(mB)>, float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }
  op.run(mA, mB, ct);
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] *= scale; }
  ct.store(mC);
}

// dB[D_out, R] += scale * (dy[T, D_out]^T @ h[T, R]). p = [T, D_out, R, as_type<uint>(scale)]
// Dispatch: run_tile(32, 32) -> M = D_out, N = R
// xo:shape dy: [T, D_out]
// xo:shape h: [T, R]
// xo:shape dB: [D_out, R]
kernel void bwd_lora_db(
    device const float *dy [[buffer(0)]],
    device const float *h  [[buffer(1)]],
    device float       *dB [[buffer(2)]],
    constant uint      *p  [[buffer(30)]],
    uint2 tg               [[threadgroup_position_in_grid]]) {
  uint K = p[0], M = p[1], N = p[2];
  float scale = as_type<float>(p[3]);
  uint m0 = tg.y * 32u, n0 = tg.x * 32u;
  if (m0 >= M || n0 >= N) return;
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A((device float *)dy, dextents<int32_t, 2>(M, K));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> B((device float *)h, dextents<int32_t, 2>(N, K));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(dB, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(32, 32, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mA = A.slice(m0, 0);
  auto mB = B.slice(n0, 0);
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

// dA[R, D_in] += dh[T, R]^T @ x[T, D_in]. p = [T, D_in, R]
// Dispatch: run_tile(32, 32) -> M = R, N = D_in
// xo:shape dh: [T, R]
// xo:shape x: [T, D_in]
// xo:shape dA: [R, D_in]
kernel void bwd_lora_da(
    device const float *dh [[buffer(0)]],
    device const float *x  [[buffer(1)]],
    device float       *dA [[buffer(2)]],
    constant uint      *p  [[buffer(30)]],
    uint2 tg               [[threadgroup_position_in_grid]]) {
  uint K = p[0], N = p[1], M = p[2];
  uint m0 = tg.y * 32u, n0 = tg.x * 32u;
  if (m0 >= M || n0 >= N) return;
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A((device float *)dh, dextents<int32_t, 2>(M, K));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> B((device float *)x, dextents<int32_t, 2>(N, K));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(dA, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(32, 32, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mA = A.slice(m0, 0);
  auto mB = B.slice(n0, 0);
  auto mC = C.slice(n0, m0);
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(mA)>, metal::remove_addrspace_t<decltype(mB)>, float>();
  ct.load(mC);
  op.run(mA, mB, ct);
  ct.store(mC);
}

// dx[T, D_in] += dh[T, R] @ A[R, D_in]. p = [T, D_in, R]
// Dispatch: run_tile64 -> M = T, N = D_in
// xo:shape dh: [T, R]
// xo:shape A: [R, D_in]
// xo:shape dx: [T, D_in]
kernel void bwd_lora_dx(
    device const float *dh [[buffer(0)]],
    device const float *A  [[buffer(1)]],
    device float       *dx [[buffer(2)]],
    constant uint      *p  [[buffer(30)]],
    uint2 tg               [[threadgroup_position_in_grid]]) {
  uint M = p[0], N = p[1], K = p[2];
  uint m0 = tg.y * 64u, n0 = tg.x * 64u;
  if (m0 >= M || n0 >= N) return;
  tensor<device float, dextents<int32_t, 2>, tensor_inline> Ah((device float *)dh, dextents<int32_t, 2>(K, M));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> W((device float *)A, dextents<int32_t, 2>(N, K));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(dx, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mA = Ah.slice(0, m0);
  auto mB = W.slice(n0, 0);
  auto mC = C.slice(n0, m0);
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(mA)>, metal::remove_addrspace_t<decltype(mB)>, float>();
  ct.load(mC);
  op.run(mA, mB, ct);
  ct.store(mC);
}

// ============================================================================
// 7. Apple M5 NAX `matmul2d` 4-bit MLX Affine Quantized Linear Backward: dx += dy @ W_q4
//    W_q4 layout (group_size = 64):
//      w: [D_out, D_in / 8]  uint  (8 4-bit nibbles per uint)
//      s: [D_out, D_in / 64] bf16  (per-group scale)
//      b: [D_out, D_in / 64] bf16  (per-group bias)
//    p = [T, D_out, D_in, accumulate_flag]
//    Dispatch: run_tile64 (M = T, N = D_in)
// ============================================================================
kernel void bwd_q4_dx(
    device const float  *dy [[buffer(0)]],
    device const uint   *w  [[buffer(1)]],
    device const ushort *s  [[buffer(2)]],
    device const ushort *b  [[buffer(3)]],
    device float        *dx [[buffer(4)]],
    constant uint       *p  [[buffer(30)]],
    uint2 tg                [[threadgroup_position_in_grid]],
    uint lid                [[thread_index_in_threadgroup]]) {
  uint M = p[0], K = p[1], N = p[2], accum = p[3]; // M=T, K=D_out, N=D_in
  uint m0 = tg.y * 64u, n0 = tg.x * 64u;
  if (m0 >= M || n0 >= N) return;
  uint words = N >> 3;
  uint grps  = N >> 6;
  uint g_col = n0 >> 6; // all 64 columns in [n0, n0+64) share one quantization group!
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
      uint wc = wi & 7u;
      uint o = k0 + r;
      threadgroup bfloat4 *dst = (threadgroup bfloat4 *)(wt + r * 64u + wc * 8u);
      if (o < K && n0 + wc * 8u < N) {
        uint v = w[ulong(o) * ulong(words) + (n0 >> 3) + wc];
        ulong goff = ulong(o) * ulong(grps) + g_col;
        float sc = tb_bf(s[goff]);
        float bi = tb_bf(b[goff]);
        dst[0] = bfloat4(tb_nib4(v) * sc + bi);
        dst[1] = bfloat4(tb_nib4(v >> 16) * sc + bi);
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

  // Fast register-cached vectorized path for D == 256 (exact Qwen4 head_dim)
  if (D == 256u) {
    uint off = lane * 8u;
    const device float *qp  = Q  + q_off + off;
    const device float *op  = O  + q_off + off;
    const device float *dop = dO + q_off + off;
    float4 q0  = float4(qp[0],  qp[1],  qp[2],  qp[3]);
    float4 q1  = float4(qp[4],  qp[5],  qp[6],  qp[7]);
    float4 do0 = float4(dop[0], dop[1], dop[2], dop[3]);
    float4 do1 = float4(dop[4], dop[5], dop[6], dop[7]);
    float4 o0  = float4(op[0],  op[1],  op[2],  op[3]);
    float4 o1  = float4(op[4],  op[5],  op[6],  op[7]);
    float di = simd_sum(dot(do0, o0) + dot(do1, o1));
    if (lane == 0u) D_vec[gid] = di;

    // Pass 1: 1-pass online LSE over K (no Q DRAM reads, no -INFINITY fast-math hazards!)
    float mx = 0.0f, sum_e = 0.0f;
    for (uint s = 0u; s <= t; s++) {
      ulong k_off = (ulong(s) * ulong(Hkv) + ulong(hkv)) * 256ul + off;
      const device float *kp = K + k_off;
      float4 k0 = float4(kp[0], kp[1], kp[2], kp[3]);
      float4 k1 = float4(kp[4], kp[5], kp[6], kp[7]);
      float sc = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
      if (s == 0u) {
        mx = sc;
        sum_e = 1.0f;
      } else {
        float m_new = max(mx, sc);
        sum_e = sum_e * exp(mx - m_new) + exp(sc - m_new);
        mx = m_new;
      }
    }
    float lse = mx + log(sum_e);
    if (lane == 0u) lse_v[gid] = lse;

    // Pass 2: accumulate dQ purely in registers (ZERO dQ DRAM read-modify-writes!)
    float4 dq0 = float4(0.0f), dq1 = float4(0.0f);
    for (uint s = 0u; s <= t; s++) {
      ulong k_off = (ulong(s) * ulong(Hkv) + ulong(hkv)) * 256ul + off;
      const device float *kp = K + k_off;
      const device float *vp = V + k_off;
      float4 k0 = float4(kp[0], kp[1], kp[2], kp[3]);
      float4 k1 = float4(kp[4], kp[5], kp[6], kp[7]);
      float4 v0 = float4(vp[0], vp[1], vp[2], vp[3]);
      float4 v1 = float4(vp[4], vp[5], vp[6], vp[7]);
      float prob = exp(simd_sum(dot(q0, k0) + dot(q1, k1)) * scale - lse);
      float dp = simd_sum(dot(do0, v0) + dot(do1, v1));
      float ds = prob * (dp - di) * scale;
      dq0 += ds * k0;
      dq1 += ds * k1;
    }
    *(device packed_float4 *)(dQ + q_off + off)      = packed_float4(dq0);
    *(device packed_float4 *)(dQ + q_off + off + 4u) = packed_float4(dq1);
    return;
  }

  // General register-cached path for any D <= 256
  if (D <= 256u) {
    float qr[8], dor[8], dqr[8];
    float di = 0.0f;
    for (uint j = 0u; j < 8u; j++) {
      uint d = lane + j * 32u;
      if (d < D) {
        qr[j] = Q[q_off + d];
        dor[j] = dO[q_off + d];
        di += dor[j] * O[q_off + d];
      } else {
        qr[j] = 0.0f; dor[j] = 0.0f;
      }
      dqr[j] = 0.0f;
    }
    di = simd_sum(di);
    if (lane == 0u) D_vec[gid] = di;

    float mx = 0.0f, sum_e = 0.0f;
    for (uint s = 0u; s <= t; s++) {
      ulong k_off = (ulong(s) * ulong(Hkv) + ulong(hkv)) * ulong(D);
      float dot_qk = 0.0f;
      for (uint j = 0u; j < 8u; j++) {
        uint d = lane + j * 32u;
        if (d < D) dot_qk += qr[j] * K[k_off + d];
      }
      float sc = simd_sum(dot_qk) * scale;
      if (s == 0u) {
        mx = sc;
        sum_e = 1.0f;
      } else {
        float m_new = max(mx, sc);
        sum_e = sum_e * exp(mx - m_new) + exp(sc - m_new);
        mx = m_new;
      }
    }
    float lse = mx + log(sum_e);
    if (lane == 0u) lse_v[gid] = lse;

    for (uint s = 0u; s <= t; s++) {
      ulong k_off = (ulong(s) * ulong(Hkv) + ulong(hkv)) * ulong(D);
      float dot_qk = 0.0f, dot_dov = 0.0f;
      for (uint j = 0u; j < 8u; j++) {
        uint d = lane + j * 32u;
        if (d < D) {
          dot_qk += qr[j] * K[k_off + d];
          dot_dov += dor[j] * V[k_off + d];
        }
      }
      float prob = exp(simd_sum(dot_qk) * scale - lse);
      float dp = simd_sum(dot_dov);
      float ds = prob * (dp - di) * scale;
      for (uint j = 0u; j < 8u; j++) {
        uint d = lane + j * 32u;
        if (d < D) dqr[j] += ds * K[k_off + d];
      }
    }
    for (uint j = 0u; j < 8u; j++) {
      uint d = lane + j * 32u;
      if (d < D) dQ[q_off + d] = dqr[j];
    }
    return;
  }

  // Fallback for D > 256
  float di = 0.0f;
  for (uint d = lane; d < D; d += 32u) di += dO[q_off + d] * O[q_off + d];
  di = simd_sum(di);
  if (lane == 0u) D_vec[gid] = di;
  float mx = -INFINITY, sum_e = 0.0f;
  for (uint s = 0u; s <= t; s++) {
    ulong k_off = (ulong(s) * ulong(Hkv) + ulong(hkv)) * ulong(D);
    float dot_qk = 0.0f;
    for (uint d = lane; d < D; d += 32u) dot_qk += Q[q_off + d] * K[k_off + d];
    float sc = simd_sum(dot_qk) * scale;
    float m_new = max(mx, sc);
    sum_e = sum_e * exp(mx - m_new) + exp(sc - m_new);
    mx = m_new;
  }
  float lse = mx + log(sum_e);
  if (lane == 0u) lse_v[gid] = lse;
  for (uint d = lane; d < D; d += 32u) dQ[q_off + d] = 0.0f;
  for (uint s = 0u; s <= t; s++) {
    ulong k_off = (ulong(s) * ulong(Hkv) + ulong(hkv)) * ulong(D);
    float dot_qk = 0.0f, dot_dov = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
      dot_qk  += Q[q_off + d] * K[k_off + d];
      dot_dov += dO[q_off + d] * V[k_off + d];
    }
    float prob = exp(simd_sum(dot_qk) * scale - lse);
    float dp = simd_sum(dot_dov);
    float ds = prob * (dp - di) * scale;
    for (uint d = lane; d < D; d += 32u) dQ[q_off + d] += ds * K[k_off + d];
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

  // Fast register-cached vectorized path for D == 256 (ZERO dK/dV DRAM RMWs, ZERO K/V re-reads!)
  if (D == 256u) {
    uint off = lane * 8u;
    const device float *kp = K + kv_off + off;
    const device float *vp = V + kv_off + off;
    float4 k0 = float4(kp[0], kp[1], kp[2], kp[3]);
    float4 k1 = float4(kp[4], kp[5], kp[6], kp[7]);
    float4 v0 = float4(vp[0], vp[1], vp[2], vp[3]);
    float4 v1 = float4(vp[4], vp[5], vp[6], vp[7]);
    float4 dk0 = float4(0.0f), dk1 = float4(0.0f);
    float4 dv0 = float4(0.0f), dv1 = float4(0.0f);

    for (uint g = 0u; g < g_ratio; g++) {
      uint hq = hkv * g_ratio + g;
      for (uint t = s; t < T; t++) {
        ulong q_off = (ulong(t) * ulong(Hq) + ulong(hq)) * 256ul + off;
        uint q_id = t * Hq + hq;
        float lse = lse_v[q_id];
        float di = D_vec[q_id];
        const device float *qp  = Q  + q_off;
        const device float *dop = dO + q_off;
        float4 q0  = float4(qp[0],  qp[1],  qp[2],  qp[3]);
        float4 q1  = float4(qp[4],  qp[5],  qp[6],  qp[7]);
        float4 do0 = float4(dop[0], dop[1], dop[2], dop[3]);
        float4 do1 = float4(dop[4], dop[5], dop[6], dop[7]);
        float prob = exp(simd_sum(dot(q0, k0) + dot(q1, k1)) * scale - lse);
        float dp = simd_sum(dot(do0, v0) + dot(do1, v1));
        float ds = prob * (dp - di) * scale;
        dv0 += prob * do0;
        dv1 += prob * do1;
        dk0 += ds * q0;
        dk1 += ds * q1;
      }
    }
    *(device packed_float4 *)(dK + kv_off + off)      = packed_float4(dk0);
    *(device packed_float4 *)(dK + kv_off + off + 4u) = packed_float4(dk1);
    *(device packed_float4 *)(dV + kv_off + off)      = packed_float4(dv0);
    *(device packed_float4 *)(dV + kv_off + off + 4u) = packed_float4(dv1);
    return;
  }

  // General register-cached path for any D <= 256
  if (D <= 256u) {
    float kr[8], vr[8], dkr[8], dvr[8];
    for (uint j = 0u; j < 8u; j++) {
      uint d = lane + j * 32u;
      kr[j] = (d < D) ? K[kv_off + d] : 0.0f;
      vr[j] = (d < D) ? V[kv_off + d] : 0.0f;
      dkr[j] = 0.0f;
      dvr[j] = 0.0f;
    }
    for (uint g = 0u; g < g_ratio; g++) {
      uint hq = hkv * g_ratio + g;
      for (uint t = s; t < T; t++) {
        ulong q_off = (ulong(t) * ulong(Hq) + ulong(hq)) * ulong(D);
        uint q_id = t * Hq + hq;
        float lse = lse_v[q_id];
        float di = D_vec[q_id];
        float dot_qk = 0.0f, dot_dov = 0.0f;
        for (uint j = 0u; j < 8u; j++) {
          uint d = lane + j * 32u;
          if (d < D) {
            dot_qk += Q[q_off + d] * kr[j];
            dot_dov += dO[q_off + d] * vr[j];
          }
        }
        float prob = exp(simd_sum(dot_qk) * scale - lse);
        float dp = simd_sum(dot_dov);
        float ds = prob * (dp - di) * scale;
        for (uint j = 0u; j < 8u; j++) {
          uint d = lane + j * 32u;
          if (d < D) {
            dvr[j] += prob * dO[q_off + d];
            dkr[j] += ds * Q[q_off + d];
          }
        }
      }
    }
    for (uint j = 0u; j < 8u; j++) {
      uint d = lane + j * 32u;
      if (d < D) {
        dK[kv_off + d] = dkr[j];
        dV[kv_off + d] = dvr[j];
      }
    }
    return;
  }

  // Fallback for D > 256
  for (uint d = lane; d < D; d += 32u) { dK[kv_off + d] = 0.0f; dV[kv_off + d] = 0.0f; }
  for (uint g = 0u; g < g_ratio; g++) {
    uint hq = hkv * g_ratio + g;
    for (uint t = s; t < T; t++) {
      ulong q_off = (ulong(t) * ulong(Hq) + ulong(hq)) * ulong(D);
      uint q_id = t * Hq + hq;
      float lse = lse_v[q_id];
      float di = D_vec[q_id];
      float dot_qk = 0.0f, dot_dov = 0.0f;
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
// 9. Fused GPU AdamW Optimizer Step + GPU Grad-Norm Squared-Sum Accumulator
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

// Fused AdamW + grad zeroing (eliminates separate zero_grads() pass over all LoRA tensors!).
kernel void adamw_step_zero(
    device float  *w    [[buffer(0)]],
    device float  *grad [[buffer(1)]],
    device float  *m    [[buffer(2)]],
    device float  *v    [[buffer(3)]],
    constant uint *p    [[buffer(30)]],
    uint idx            [[thread_position_in_grid]]) {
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
  grad[idx] = 0.0f;
  float mv = beta1 * m[idx] + (1.0f - beta1) * g;
  float vv = beta2 * v[idx] + (1.0f - beta2) * g * g;
  m[idx] = mv;
  v[idx] = vv;

  float m_hat = mv * bc1_inv;
  float v_hat = vv * bc2_inv;
  float wv = w[idx];
  w[idx] = wv * (1.0f - lr * wd) - lr * (m_hat / (sqrt(v_hat) + eps));
}

// GPU L2 squared-norm accumulator: adds sum_{i=0..N-1} x[i]^2 into atomic<float> out[0].
// Eliminates copying 155-200 MB of gradients to CPU in optimizer_step_ext!
// Dispatch: grid = (min(256, (N + 1023) / 1024) * 256, 1, 1), tg = (256, 1, 1). p = [N]
kernel void vec_sq_sum_accum(
    device const float   *x   [[buffer(0)]],
    device atomic<float> *out [[buffer(1)]],
    constant uint        *p   [[buffer(30)]],
    uint gid                  [[thread_position_in_grid]],
    uint gsz                  [[threads_per_grid]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]) {
  uint N = p[0];
  uint N4 = N >> 2;
  float acc = 0.0f;
  for (uint i = gid; i < N4; i += gsz) {
    const device float *xp = x + ulong(i) * 4ul;
    float4 v = float4(xp[0], xp[1], xp[2], xp[3]);
    acc += dot(v, v);
  }
  uint tail = N4 << 2;
  if (tail + gid < N) {
    float v = x[tail + gid];
    acc += v * v;
  }
  float s = simd_sum(acc);
  threadgroup float s_red[8];
  if (lane == 0u) s_red[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = (lane < 8u) ? s_red[lane] : 0.0f;
    float tot = simd_sum(v);
    if (lane == 0u && tot != 0.0f) {
      atomic_fetch_add_explicit(&out[0], tot, memory_order_relaxed);
    }
  }
}
