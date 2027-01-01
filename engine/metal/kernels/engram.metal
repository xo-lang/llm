#include <metal_stdlib>
using namespace metal;

// Dequantize pre-packed DeepSeek-V4.1-Flash NVMe Engram rows directly on GPU:
// Each row is 264 bytes = 256 F8_E4M3 values + 8 F8_E8M0 block-32 scales.
// Input `raw` [T * 24 * 264] bytes (zeroed for masked/incomplete-UTF8 tokens),
// Output `out` [T * 24 * 256] FP32 floats (= [T, 6144]).
// Grid: (T * 24 * 256), 1 thread per output element.
// p: [n_rows] (where n_rows = T * 24)
kernel void engram_dequant_fp8(
  const device uchar *raw [[buffer(0)]],
  device float *out       [[buffer(1)]],
  constant uint *p        [[buffer(30)]],
  uint gid                [[thread_position_in_grid]]
) {
  uint n_rows = p[0];
  uint row = gid >> 8;
  if (row >= n_rows) return;
  uint col = gid & 255u;
  uint blk = col >> 5;
  const device uchar *rp = raw + (ulong)row * 264u;
  uchar eb = rp[256u + blk];
  if (eb == 255u || eb == 0u) {
    out[gid] = 0.0f;
    return;
  }
  float sc = as_type<float>(uint(eb) << 23);
  uchar fb = rp[col];
  uint exp = (fb >> 3) & 15u;
  uint mant = fb & 7u;
  float v = 0.0f;
  if (!(exp == 15u && mant == 7u)) {
    float sign = (fb & 128u) ? -1.0f : 1.0f;
    if (exp == 0u) {
      v = sign * (float(mant) * (1.0f / 512.0f));
    } else {
      v = sign * ldexp(1.0f + float(mant) * 0.125f, int(exp) - 7);
    }
  }
  out[gid] = v * sc;
}

// Context-aware gated Engram residual injection into M5 WideResidual streams [T, S, D].
// Forward:
//   h_in[t, d] = mean_s streams[t, s, d]
//   h_hat = h_in * rsqrt(mean(h_in^2) + eps)
//   k_hat = k    * rsqrt(mean(k^2)    + eps)
//   z     = dot(h_hat, k_hat) / sqrt(D)
//   alpha = sigmoid(z)
//   streams[t, s, d] += alpha * v[t, d]  for all s in 0..S-1
// Grid: (128, T, 1), threadgroup (128, 1, 1)
// p: [T, S, D, eps_bits]
kernel void engram_gate_fwd(
  device float *streams       [[buffer(0)]],
  const device float *k_in    [[buffer(1)]],
  const device float *v_in    [[buffer(2)]],
  device float *h_save        [[buffer(3)]],
  device float *stats_save    [[buffer(4)]], // [T, 3]: (alpha, h_rms, k_rms)
  constant uint *p            [[buffer(30)]],
  uint2 tgid                  [[threadgroup_position_in_grid]],
  uint tid                    [[thread_index_in_threadgroup]],
  uint sg                     [[simdgroup_index_in_threadgroup]],
  uint lane                   [[thread_index_in_simdgroup]]
) {
  uint T = p[0], S = p[1], D = p[2];
  float eps = as_type<float>(p[3]);
  uint t = tgid.y;
  if (t >= T) return;

  device float *st_base = streams + (ulong)t * S * D;
  const device float *kp = k_in + (ulong)t * D;
  const device float *vp = v_in + (ulong)t * D;
  device float *hp = h_save + (ulong)t * D;

  float inv_s = 1.0f / float(S);
  float sh = 0.0f, sk = 0.0f, dot_hk = 0.0f;
  for (uint d = tid; d < D; d += 128u) {
    float h = 0.0f;
    for (uint s = 0u; s < S; s++) h += st_base[(ulong)s * D + d];
    h *= inv_s;
    hp[d] = h;
    float kv = kp[d];
    sh += h * h;
    sk += kv * kv;
    dot_hk += h * kv;
  }

  threadgroup float sm_h[4], sm_k[4], sm_d[4];
  sh = simd_sum(sh); sk = simd_sum(sk); dot_hk = simd_sum(dot_hk);
  if (lane == 0u) { sm_h[sg] = sh; sm_k[sg] = sk; sm_d[sg] = dot_hk; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float vh = (lane < 4u) ? sm_h[lane] : 0.0f;
    float vk = (lane < 4u) ? sm_k[lane] : 0.0f;
    float vd = (lane < 4u) ? sm_d[lane] : 0.0f;
    vh = simd_sum(vh); vk = simd_sum(vk); vd = simd_sum(vd);
    if (lane == 0u) { sm_h[0] = vh; sm_k[0] = vk; sm_d[0] = vd; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float h_rms = rsqrt(sm_h[0] / float(D) + eps);
  float k_rms = rsqrt(sm_k[0] / float(D) + eps);
  float z = (sm_d[0] * h_rms * k_rms) / sqrt(float(D));
  float alpha = 1.0f / (1.0f + exp(-z));

  if (tid == 0u) {
    stats_save[(ulong)t * 3u + 0u] = alpha;
    stats_save[(ulong)t * 3u + 1u] = h_rms;
    stats_save[(ulong)t * 3u + 2u] = k_rms;
  }

  for (uint d = tid; d < D; d += 128u) {
    float add_v = alpha * vp[d];
    for (uint s = 0u; s < S; s++) {
      st_base[(ulong)s * D + d] += add_v;
    }
  }
}

// Backward pass for engram_gate_fwd:
// Given d_streams [T, S, D], computes exact d_v [T, D] and d_k [T, D].
// Grid: (128, T, 1), threadgroup (128, 1, 1)
// p: [T, S, D]
kernel void engram_gate_bwd(
  const device float *d_streams  [[buffer(0)]],
  const device float *k_in       [[buffer(1)]],
  const device float *v_in       [[buffer(2)]],
  const device float *h_save     [[buffer(3)]],
  const device float *stats_save [[buffer(4)]],
  device float *d_k              [[buffer(5)]],
  device float *d_v              [[buffer(6)]],
  constant uint *p               [[buffer(30)]],
  uint2 tgid                     [[threadgroup_position_in_grid]],
  uint tid                       [[thread_index_in_threadgroup]],
  uint sg                        [[simdgroup_index_in_threadgroup]],
  uint lane                      [[thread_index_in_simdgroup]]
) {
  uint T = p[0], S = p[1], D = p[2];
  uint t = tgid.y;
  if (t >= T) return;

  const device float *dst_base = d_streams + (ulong)t * S * D;
  const device float *kp = k_in + (ulong)t * D;
  const device float *vp = v_in + (ulong)t * D;
  const device float *hp = h_save + (ulong)t * D;
  device float *dkp = d_k + (ulong)t * D;
  device float *dvp = d_v + (ulong)t * D;

  float alpha = stats_save[(ulong)t * 3u + 0u];
  float h_rms = stats_save[(ulong)t * 3u + 1u];
  float k_rms = stats_save[(ulong)t * 3u + 2u];

  // 1. d_v = alpha * sum_s d_streams[t, s, d], and d_alpha = sum_d (sum_s d_streams) * v
  float d_alpha = 0.0f;
  float dot_hk = 0.0f;
  for (uint d = tid; d < D; d += 128u) {
    float gv = 0.0f;
    for (uint s = 0u; s < S; s++) gv += dst_base[(ulong)s * D + d];
    dvp[d] = alpha * gv;
    d_alpha += gv * vp[d];
    dot_hk += (hp[d] * h_rms) * (kp[d] * k_rms);
  }

  threadgroup float sm_a[4], sm_hk[4];
  d_alpha = simd_sum(d_alpha);
  dot_hk = simd_sum(dot_hk);
  if (lane == 0u) { sm_a[sg] = d_alpha; sm_hk[sg] = dot_hk; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float va = (lane < 4u) ? sm_a[lane] : 0.0f;
    float vh = (lane < 4u) ? sm_hk[lane] : 0.0f;
    va = simd_sum(va); vh = simd_sum(vh);
    if (lane == 0u) { sm_a[0] = va; sm_hk[0] = vh; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float da = sm_a[0];
  float dz = da * alpha * (1.0f - alpha);
  float scale = dz / sqrt(float(D));
  float mean_hk = sm_hk[0] / float(D);

  // d_k_hat[d] = scale * h_hat[d]
  // dot(d_k_hat, k_hat) / D = scale * mean_hk
  // d_k[d] = k_rms * (scale * h_hat[d] - k_hat[d] * scale * mean_hk)
  for (uint d = tid; d < D; d += 128u) {
    float h_hat = hp[d] * h_rms;
    float k_hat = kp[d] * k_rms;
    dkp[d] = k_rms * scale * (h_hat - k_hat * mean_hk);
  }
}

// ===== Compact 72 B/row 2-bit Lloyd-Max MX2 Engram (DSV1MX20: 189 GiB -> 51.4 GiB) =====
// Layout per row (72 bytes):
//   bytes [0..63] : 256 x 2-bit Lloyd-Max Gaussian codes (8 sub-blocks of 32 weights = 8 bytes/blk)
//   bytes [64..71]: 8 x UE4M4 unsigned scales (bias=14 -> range 6.1e-5..3.875, 0 = exact 0.0)
constant float EG_MX2_LUT[4] = { -1.510418f, -0.452780f, 0.452780f, 1.510418f };

static inline float eg_decode_ue4m4(uchar sb) {
  if (sb == 0u) return 0.0f;
  int e = int(sb >> 4) - 14;
  float m = 1.0f + float(sb & 15u) * 0.0625f;
  return ldexp(m, e);
}

static inline uchar eg_encode_ue4m4(float s) {
  if (s <= 1e-7f) return 0u;
  int e = int(floor(log2(s)));
  if (e < -14) e = -14;
  if (e > 1) e = 1;
  float base = ldexp(1.0f, e);
  int m = int(rint((s / base - 1.0f) * 16.0f));
  if (m < 0) m = 0;
  if (m > 15) {
    if (e < 1) { e += 1; m = 0; } else { m = 15; }
  }
  uint eb = uint(e + 14);
  if (eb == 0u && m == 0) m = 1;
  return uchar((eb << 4) | uint(m));
}

// GPU streaming compressor: N rows of 264B FP8 -> N rows of 72B MX2.
// 1 thread per 32-weight sub-block (8 sub-blocks/row). Grid: (N * 8), p: [N]
kernel void engram_fp8_to_mx2(
  const device uchar *src [[buffer(0)]],
  device uchar *dst       [[buffer(1)]],
  constant uint *p        [[buffer(30)]],
  uint gid                [[thread_position_in_grid]]
) {
  uint n_rows = p[0];
  uint row = gid >> 3;
  if (row >= n_rows) return;
  uint blk = gid & 7u;
  const device uchar *rp = src + (ulong)row * 264ul;
  device uchar *dp = dst + (ulong)row * 72ul;

  uchar eb = rp[256u + blk];
  if (eb == 255u || eb == 0u) {
    for (uint k = 0u; k < 8u; k++) dp[blk * 8u + k] = 0u;
    dp[64u + blk] = 0u;
    return;
  }
  float sc_in = as_type<float>(uint(eb) << 23);
  float v[32];
  float sum2 = 0.0f;
  for (uint i = 0u; i < 32u; i++) {
    uchar fb = rp[blk * 32u + i];
    uint exp = (fb >> 3) & 15u;
    uint mant = fb & 7u;
    float val = 0.0f;
    if (!(exp == 15u && mant == 7u)) {
      float sign = (fb & 128u) ? -1.0f : 1.0f;
      if (exp == 0u) {
        val = sign * (float(mant) * (1.0f / 512.0f));
      } else {
        val = sign * ldexp(1.0f + float(mant) * 0.125f, int(exp) - 7);
      }
    }
    val *= sc_in;
    v[i] = val;
    sum2 += val * val;
  }
  float s = sqrt(sum2 / 32.0f) * 1.0645f;
  if (s <= 1e-7f) {
    for (uint k = 0u; k < 8u; k++) dp[blk * 8u + k] = 0u;
    dp[64u + blk] = 0u;
    return;
  }
  for (uint it = 0u; it < 3u; it++) {
    float thr = 0.981599f * s;
    float num = 0.0f, den = 0.0f;
    for (uint i = 0u; i < 32u; i++) {
      float x = v[i];
      uint q = (x >= 0.0f) ? ((x > thr) ? 3u : 2u) : ((-x > thr) ? 0u : 1u);
      float c = EG_MX2_LUT[q];
      num += x * c;
      den += c * c;
    }
    if (den > 0.0f) s = max(num / den, 1e-7f);
  }
  uchar sb = eg_encode_ue4m4(s);
  float sh = eg_decode_ue4m4(sb);
  float thr = 0.981599f * sh;
  for (uint k = 0u; k < 8u; k++) {
    uchar packed = 0u;
    for (uint j = 0u; j < 4u; j++) {
      float x = v[k * 4u + j];
      uint q = (x >= 0.0f) ? ((x > thr) ? 3u : 2u) : ((-x > thr) ? 0u : 1u);
      packed |= uchar(q << (j * 2u));
    }
    dp[blk * 8u + k] = packed;
  }
  dp[64u + blk] = sb;
}

// Dequantize 72 B/row MX2 Engram rows directly on GPU.
// Grid: (n_rows * 256), 1 thread per output element. p: [n_rows]
kernel void engram_dequant_mx2(
  const device uchar *raw [[buffer(0)]],
  device float *out       [[buffer(1)]],
  constant uint *p        [[buffer(30)]],
  uint gid                [[thread_position_in_grid]]
) {
  uint n_rows = p[0];
  uint row = gid >> 8;
  if (row >= n_rows) return;
  uint col = gid & 255u;
  uint blk = col >> 5;
  const device uchar *rp = raw + (ulong)row * 72ul;
  uchar sb = rp[64u + blk];
  if (sb == 0u) {
    out[gid] = 0.0f;
    return;
  }
  float sc = eg_decode_ue4m4(sb);
  uchar packed = rp[col >> 2];
  uint q = (packed >> ((col & 3u) * 2u)) & 3u;
  out[gid] = EG_MX2_LUT[q] * sc;
}

// ===== Pure-Xo Sparse Domain Cartridge Sculpting & One-Step DSV1MX20 Export =====

// Gather active FP32 N-gram rows [n_active, 256] into b_e [n_rows * 256] (= [T, 6144]).
// Grid: (n_rows * 256), p: [n_rows, knockout]
kernel void engram_sparse_gather(
  const device float *sp_w [[buffer(0)]],
  const device int *rids   [[buffer(1)]],
  device float *out        [[buffer(2)]],
  constant uint *p         [[buffer(30)]],
  uint gid                 [[thread_position_in_grid]]
) {
  uint n_rows = p[0];
  uint knockout = p[1];
  uint row = gid >> 8;
  if (row >= n_rows) return;
  if (knockout != 0u) {
    out[gid] = 0.0f;
    return;
  }
  int rid = rids[row];
  uint col = gid & 255u;
  out[gid] = (rid >= 0) ? sp_w[(ulong)rid * 256ul + col] : 0.0f;
}

// Scatter-accumulate d_b_e [n_rows, 256] into sparse gradient table sp_g [n_active, 256]
// and mark touched rows in sp_touched [n_active].
// Grid: (n_rows * 256), p: [n_rows]
kernel void engram_sparse_scatter_grad(
  const device float *d_be    [[buffer(0)]],
  const device int *rids      [[buffer(1)]],
  device atomic_float *sp_g   [[buffer(2)]],
  device uchar *sp_touched    [[buffer(3)]],
  constant uint *p            [[buffer(30)]],
  uint gid                    [[thread_position_in_grid]]
) {
  uint n_rows = p[0];
  uint row = gid >> 8;
  if (row >= n_rows) return;
  int rid = rids[row];
  if (rid < 0) return;
  uint col = gid & 255u;
  if (col == 0u) {
    sp_touched[rid] = 1u;
  }
  float g = d_be[gid];
  if (g != 0.0f) {
    atomic_fetch_add_explicit(&sp_g[(ulong)rid * 256ul + col], g, memory_order_relaxed);
  }
}

// Sparse LazyAdamW update on touched active N-gram rows (128 threads per active row, or 1 thread per element).
// Increments sp_step[rid] once per touched row, updates sp_w/sp_m/sp_v, and zeroes sp_g & sp_touched.
// Grid: (256, n_active, 1), threadgroup (256, 1, 1)
// p: [n_active, lr_bits, wd_bits, clip_bits]
kernel void engram_sparse_adamw(
  device float *sp_w       [[buffer(0)]],
  device float *sp_g       [[buffer(1)]],
  device float *sp_m       [[buffer(2)]],
  device float *sp_v       [[buffer(3)]],
  device uchar *sp_touched [[buffer(4)]],
  device uint *sp_step     [[buffer(5)]],
  constant uint *p         [[buffer(30)]],
  uint2 tgid               [[threadgroup_position_in_grid]],
  uint tid                 [[thread_index_in_threadgroup]]
) {
  uint n_active = p[0];
  uint rid = tgid.y;
  if (rid >= n_active || tid >= 256u) return;
  if (sp_touched[rid] == 0u) return;

  threadgroup uint sh_step;
  if (tid == 0u) {
    uint s = sp_step[rid] + 1u;
    sp_step[rid] = s;
    sh_step = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint step = sh_step;

  float lr = as_type<float>(p[1]);
  float wd = as_type<float>(p[2]);
  float clip = as_type<float>(p[3]);

  ulong idx = (ulong)rid * 256ul + tid;
  float g = sp_g[idx] * clip;
  sp_g[idx] = 0.0f;

  float m = 0.9f * sp_m[idx] + 0.1f * g;
  float v = 0.999f * sp_v[idx] + 0.001f * g * g;
  sp_m[idx] = m;
  sp_v[idx] = v;

  float bc1 = 1.0f - pow(0.9f, float(min(step, 512u)));
  float bc2 = 1.0f - pow(0.999f, float(min(step, 4096u)));
  float m_hat = m / max(bc1, 1e-8f);
  float v_hat = v / max(bc2, 1e-12f);

  float w = sp_w[idx];
  w = w * (1.0f - lr * wd) - lr * (m_hat / (sqrt(v_hat) + 1e-8f));
  sp_w[idx] = w;

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    sp_touched[rid] = 0u;
  }
}

// One-step GPU quantizer: N rows of 256 FP32 values -> N rows of 72 B/row DSV1MX20.
// 1 thread per 32-weight sub-block (8 sub-blocks/row). Grid: (N * 8), p: [N]
kernel void engram_f32_to_mx2(
  const device float *src [[buffer(0)]],
  device uchar *dst       [[buffer(1)]],
  constant uint *p        [[buffer(30)]],
  uint gid                [[thread_position_in_grid]]
) {
  uint n_rows = p[0];
  uint row = gid >> 3;
  if (row >= n_rows) return;
  uint blk = gid & 7u;
  const device float *rp = src + (ulong)row * 256ul + (ulong)blk * 32ul;
  device uchar *dp = dst + (ulong)row * 72ul;

  float v[32];
  float sum2 = 0.0f;
  for (uint i = 0u; i < 32u; i++) {
    float val = rp[i];
    v[i] = val;
    sum2 += val * val;
  }
  float s = sqrt(sum2 / 32.0f) * 1.0645f;
  if (s <= 1e-7f) {
    for (uint k = 0u; k < 8u; k++) dp[blk * 8u + k] = 0u;
    dp[64u + blk] = 0u;
    return;
  }
  for (uint it = 0u; it < 3u; it++) {
    float thr = 0.981599f * s;
    float num = 0.0f, den = 0.0f;
    for (uint i = 0u; i < 32u; i++) {
      float x = v[i];
      uint q = (x >= 0.0f) ? ((x > thr) ? 3u : 2u) : ((-x > thr) ? 0u : 1u);
      float c = EG_MX2_LUT[q];
      num += x * c;
      den += c * c;
    }
    if (den > 0.0f) s = max(num / den, 1e-7f);
  }
  uchar sb = eg_encode_ue4m4(s);
  float sh = eg_decode_ue4m4(sb);
  float thr = 0.981599f * sh;
  for (uint k = 0u; k < 8u; k++) {
    uchar packed = 0u;
    for (uint j = 0u; j < 4u; j++) {
      float x = v[k * 4u + j];
      uint q = (x >= 0.0f) ? ((x > thr) ? 3u : 2u) : ((-x > thr) ? 0u : 1u);
      packed |= uchar(q << (j * 2u));
    }
    dp[blk * 8u + k] = packed;
  }
  dp[64u + blk] = sb;
}
