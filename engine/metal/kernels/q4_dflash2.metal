// Qwen4-35B-A3B DFlash 2 (RadixArk) Block-Diffusion Speculative Drafter Metal 4 kernels.
// Standalone kernel library compiled with -std=metal4.0 (self-contained helpers).
#include <metal_stdlib>
using namespace metal;

static inline float df2_bf(ushort b) {
  return as_type<float>(uint(b) << 16);
}

static inline float4 df2_bf4(ushort4 b) {
  return float4(df2_bf(b.x), df2_bf(b.y), df2_bf(b.z), df2_bf(b.w));
}

static inline float4 df2_ld4(const device float *p) {
  return *(const device float4 *)p;
}

static inline float4 df2_nib4(uint w) {
  return float4(float(w & 15u), float((w >> 4) & 15u), float((w >> 8) & 15u), float((w >> 12) & 15u));
}

// ---- 1. Batched BF16 GEMM: Y[T, M] = X[T, K] @ W[M, K]^T ----
// Grid: gx = 32 * M, gy = ceil(T / 8), tg = (32, 1, 1) (or 128 x 1).
// Reads each row of W[m, 0..K-1] ONCE across up to 8 tokens in registers!
// params: [T, M, K]
kernel void df2_bf16_mm_f32(
  const device float *x       [[buffer(0)]],
  const device ushort *w      [[buffer(1)]],
  device float *y             [[buffer(2)]],
  constant uint *p            [[buffer(30)]],
  uint2 gid [[thread_position_in_grid]]
) {
  uint T = p[0], M = p[1], K = p[2];
  uint m = gid.x >> 5;
  uint lane = gid.x & 31u;
  uint t0 = gid.y << 3;
  if (m >= M || t0 >= T) return;
  uint nt = min(8u, T - t0);
  uint k4 = K >> 2;
  const device ushort4 *w4 = (const device ushort4 *)(w + (ulong)m * K);
  const device float4 *x4 = (const device float4 *)x;

  if (nt == 2u) {
    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
      float4 wf = df2_bf4(w4[i]);
      a0 += dot(wf, x4[(ulong)(t0 + 0u) * k4 + i]);
      a1 += dot(wf, x4[(ulong)(t0 + 1u) * k4 + i]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M + m] = a0;
      y[(ulong)(t0 + 1u) * M + m] = a1;
    }
    return;
  }
  if (nt == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
      float4 wf = df2_bf4(w4[i]);
      a0 += dot(wf, x4[(ulong)(t0 + 0u) * k4 + i]);
      a1 += dot(wf, x4[(ulong)(t0 + 1u) * k4 + i]);
      a2 += dot(wf, x4[(ulong)(t0 + 2u) * k4 + i]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M + m] = a0;
      y[(ulong)(t0 + 1u) * M + m] = a1;
      y[(ulong)(t0 + 2u) * M + m] = a2;
    }
    return;
  }

  float acc[8];
  for (uint j = 0; j < 8u; j++) acc[j] = 0.0f;

  for (uint i = lane; i < k4; i += 32u) {
    float4 wf = df2_bf4(w4[i]);
    for (uint j = 0; j < nt; j++) {
      acc[j] += dot(wf, x4[(ulong)(t0 + j) * k4 + i]);
    }
  }
  for (uint j = 0; j < nt; j++) {
    float s = simd_sum(acc[j]);
    if (lane == 0u) {
      y[(ulong)(t0 + j) * M + m] = s;
    }
  }
}

// ---- 1b. Load-Time GPU Quantizer: BF16 [M, K] -> 8-bit Affine (gs=64) [w, s, b] ----
// 1 simdgroup (32 threads) per 64-element group, 4 groups per 128-thread TG.
// Grid: gx = 128, gy = (n_groups + 3) / 4, tg = (128, 1, 1). p = [n_groups]
kernel void df2_quantize_bf16_to_q8(
  const device ushort *src    [[buffer(0)]],
  device uchar *dst_w         [[buffer(1)]],
  device ushort *dst_s        [[buffer(2)]],
  device ushort *dst_b        [[buffer(3)]],
  constant uint *p            [[buffer(30)]],
  uint2 gt [[thread_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint n_groups = p[0];
  uint g = gt.y * 4u + sg;
  if (g >= n_groups) return;
  ulong base = (ulong)g * 64ul + (ulong)lane * 2ul;
  float v0 = df2_bf(src[base]);
  float v1 = df2_bf(src[base + 1ul]);
  float mn = simd_min(min(v0, v1));
  float mx = simd_max(max(v0, v1));
  float range = mx - mn;
  float sc_raw = (range > 1e-12f) ? (range / 255.0f) : 0.0f;
  ushort sc_bf = as_type<ushort>(bfloat(sc_raw));
  ushort bi_bf = as_type<ushort>(bfloat(mn));
  float sc = df2_bf(sc_bf);
  float bi = df2_bf(bi_bf);
  float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  dst_w[base]       = uchar(clamp(rint((v0 - bi) * inv_sc), 0.0f, 255.0f));
  dst_w[base + 1ul] = uchar(clamp(rint((v1 - bi) * inv_sc), 0.0f, 255.0f));
  if (lane == 0u) {
    dst_s[g] = sc_bf;
    dst_b[g] = bi_bf;
  }
}

// ---- 1c. High-Bandwidth 4-row/TG Q8 Affine Batched GEMM: Y[T, M] = X[T, K] @ W_q8[M, K]^T ----
// Reads each 16-byte uint4 Q8 weight ONCE across up to 8 tokens (2x less DRAM than BF16!).
// Grid: gx = 128 * ceil(T / 8), gy = (M + 3) / 4, tg = (128, 1, 1). p = [T, M, K]
kernel void df2_q8_mm_f32(
  const device float *x       [[buffer(0)]],
  const device uint *w        [[buffer(1)]],
  const device ushort *s      [[buffer(2)]],
  const device ushort *b      [[buffer(3)]],
  device float *y             [[buffer(4)]],
  constant uint *p            [[buffer(30)]],
  uint2 tgid [[threadgroup_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint T = p[0], M = p[1], K = p[2];
  uint m = tgid.y * 4u + sg;
  uint t0 = tgid.x << 3;
  if (m >= M || t0 >= T) return;
  uint nt = min(8u, T - t0);
  uint words = K >> 2;
  uint quads = words >> 2;
  uint ng = K >> 6;
  const device uint4 *w4 = (const device uint4 *)(w + (ulong)m * words);
  const device ushort *sr = s + (ulong)m * ng;
  const device ushort *br = b + (ulong)m * ng;

  if (nt == 8u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint q = lane; q < quads; q += 32u) {
      uint grp = q >> 2;
      float sc = df2_bf(sr[grp]), bi = df2_bf(br[grp]);
      uint4 v = w4[q];
      uint base = q << 4;
      float4 f0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24)) * sc + bi;
      float4 f1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24)) * sc + bi;
      float4 f2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24)) * sc + bi;
      float4 f3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24)) * sc + bi;
      #define DF2_MM8(A, J) { \
        const device float *xj = x + (ulong)(t0 + J) * K + base; \
        A += dot(f0, df2_ld4(xj)) + dot(f1, df2_ld4(xj + 4u)) + dot(f2, df2_ld4(xj + 8u)) + dot(f3, df2_ld4(xj + 12u)); \
      }
      DF2_MM8(a0, 0u); DF2_MM8(a1, 1u); DF2_MM8(a2, 2u); DF2_MM8(a3, 3u);
      DF2_MM8(a4, 4u); DF2_MM8(a5, 5u); DF2_MM8(a6, 6u); DF2_MM8(a7, 7u);
      #undef DF2_MM8
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M + m] = a0; y[(ulong)(t0 + 1u) * M + m] = a1;
      y[(ulong)(t0 + 2u) * M + m] = a2; y[(ulong)(t0 + 3u) * M + m] = a3;
      y[(ulong)(t0 + 4u) * M + m] = a4; y[(ulong)(t0 + 5u) * M + m] = a5;
      y[(ulong)(t0 + 6u) * M + m] = a6; y[(ulong)(t0 + 7u) * M + m] = a7;
    }
    return;
  }

  if (nt == 1u) {
    float a0 = 0.0f;
    for (uint q = lane; q < quads; q += 32u) {
      uint grp = q >> 2;
      float sc = df2_bf(sr[grp]), bi = df2_bf(br[grp]);
      uint4 v = w4[q];
      uint base = q << 4;
      float4 f0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24)) * sc + bi;
      float4 f1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24)) * sc + bi;
      float4 f2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24)) * sc + bi;
      float4 f3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24)) * sc + bi;
      const device float *x0 = x + (ulong)t0 * K + base;
      a0 += dot(f0, df2_ld4(x0)) + dot(f1, df2_ld4(x0 + 4u)) + dot(f2, df2_ld4(x0 + 8u)) + dot(f3, df2_ld4(x0 + 12u));
    }
    a0 = simd_sum(a0);
    if (lane == 0u) y[(ulong)t0 * M + m] = a0;
    return;
  }

  if (nt == 2u) {
    float a0 = 0.0f, a1 = 0.0f;
    for (uint q = lane; q < quads; q += 32u) {
      uint grp = q >> 2;
      float sc = df2_bf(sr[grp]), bi = df2_bf(br[grp]);
      uint4 v = w4[q];
      uint base = q << 4;
      float4 f0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24)) * sc + bi;
      float4 f1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24)) * sc + bi;
      float4 f2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24)) * sc + bi;
      float4 f3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24)) * sc + bi;
      const device float *x0 = x + (ulong)(t0 + 0u) * K + base;
      const device float *x1 = x + (ulong)(t0 + 1u) * K + base;
      a0 += dot(f0, df2_ld4(x0)) + dot(f1, df2_ld4(x0 + 4u)) + dot(f2, df2_ld4(x0 + 8u)) + dot(f3, df2_ld4(x0 + 12u));
      a1 += dot(f0, df2_ld4(x1)) + dot(f1, df2_ld4(x1 + 4u)) + dot(f2, df2_ld4(x1 + 8u)) + dot(f3, df2_ld4(x1 + 12u));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M + m] = a0; y[(ulong)(t0 + 1u) * M + m] = a1;
    }
    return;
  }

  if (nt == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint q = lane; q < quads; q += 32u) {
      uint grp = q >> 2;
      float sc = df2_bf(sr[grp]), bi = df2_bf(br[grp]);
      uint4 v = w4[q];
      uint base = q << 4;
      float4 f0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24)) * sc + bi;
      float4 f1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24)) * sc + bi;
      float4 f2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24)) * sc + bi;
      float4 f3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24)) * sc + bi;
      const device float *x0 = x + (ulong)(t0 + 0u) * K + base;
      const device float *x1 = x + (ulong)(t0 + 1u) * K + base;
      const device float *x2 = x + (ulong)(t0 + 2u) * K + base;
      a0 += dot(f0, df2_ld4(x0)) + dot(f1, df2_ld4(x0 + 4u)) + dot(f2, df2_ld4(x0 + 8u)) + dot(f3, df2_ld4(x0 + 12u));
      a1 += dot(f0, df2_ld4(x1)) + dot(f1, df2_ld4(x1 + 4u)) + dot(f2, df2_ld4(x1 + 8u)) + dot(f3, df2_ld4(x1 + 12u));
      a2 += dot(f0, df2_ld4(x2)) + dot(f1, df2_ld4(x2 + 4u)) + dot(f2, df2_ld4(x2 + 8u)) + dot(f3, df2_ld4(x2 + 12u));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M + m] = a0; y[(ulong)(t0 + 1u) * M + m] = a1; y[(ulong)(t0 + 2u) * M + m] = a2;
    }
    return;
  }

  float acc[8];
  for (uint j = 0u; j < 8u; j++) acc[j] = 0.0f;

  for (uint q = lane; q < quads; q += 32u) {
    uint grp = q >> 2;
    float sc = df2_bf(sr[grp]), bi = df2_bf(br[grp]);
    uint4 v = w4[q];
    uint base = q << 4;
    float4 f0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24));
    float4 f1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24));
    float4 f2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24));
    float4 f3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24));
    for (uint j = 0u; j < nt; j++) {
      const device float *xj = x + (ulong)(t0 + j) * K + base;
      float4 x0 = df2_ld4(xj), x1 = df2_ld4(xj + 4u), x2 = df2_ld4(xj + 8u), x3 = df2_ld4(xj + 12u);
      float swx = dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3);
      float4 sx4 = x0 + x1 + x2 + x3;
      acc[j] += swx * sc + (sx4.x + sx4.y + sx4.z + sx4.w) * bi;
    }
  }
  for (uint j = 0u; j < nt; j++) {
    float val = simd_sum(acc[j]);
    if (lane == 0u) {
      y[(ulong)(t0 + j) * M + m] = val;
    }
  }
}

// ---- 1d. Load-Time GPU Quantizer: BF16 [M, K] -> 4-bit Affine (gs=64) [w, s, b] ----
// 1 simdgroup (32 threads) per 64-element group, 4 groups per 128-thread TG.
// Each lane packs 2 consecutive elements into 1 byte (32 bytes / 64-elem group, 2x smaller than Q8!).
// Grid: gx = 128, gy = (n_groups + 3) / 4, tg = (128, 1, 1). p = [n_groups]
kernel void df2_quantize_bf16_to_q4(
  const device ushort *src    [[buffer(0)]],
  device uchar *dst_w         [[buffer(1)]],
  device ushort *dst_s        [[buffer(2)]],
  device ushort *dst_b        [[buffer(3)]],
  constant uint *p            [[buffer(30)]],
  uint2 gt [[thread_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint n_groups = p[0];
  uint g = gt.y * 4u + sg;
  if (g >= n_groups) return;
  ulong base = (ulong)g * 64ul + (ulong)lane * 2ul;
  float v0 = df2_bf(src[base]);
  float v1 = df2_bf(src[base + 1ul]);
  float mn = simd_min(min(v0, v1));
  float mx = simd_max(max(v0, v1));
  float mid = 0.5f * (mn + mx);
  float half_r = 0.5f * (mx - mn);
  float best_err = INFINITY;
  ushort best_sc_bf = 0u, best_bi_bf = as_type<ushort>(bfloat(mn));
  const float alphas[7] = {1.0f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f};
  for (int ai = 0; ai < 7; ai++) {
    float a = alphas[ai];
    float lo = mid - half_r * a;
    float hi = mid + half_r * a;
    float range = hi - lo;
    float sc_raw = (range > 1e-12f) ? (range / 15.0f) : 0.0f;
    ushort sc_bf = as_type<ushort>(bfloat(sc_raw));
    ushort bi_bf = as_type<ushort>(bfloat(lo));
    float sc = df2_bf(sc_bf);
    float bi = df2_bf(bi_bf);
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    float q0 = clamp(rint((v0 - bi) * inv_sc), 0.0f, 15.0f);
    float q1 = clamp(rint((v1 - bi) * inv_sc), 0.0f, 15.0f);
    float e0 = (q0 * sc + bi) - v0;
    float e1 = (q1 * sc + bi) - v1;
    float err = simd_sum(e0 * e0 + e1 * e1);
    if (err < best_err) {
      best_err = err;
      best_sc_bf = sc_bf;
      best_bi_bf = bi_bf;
    }
  }
  float sc = df2_bf(best_sc_bf);
  float bi = df2_bf(best_bi_bf);
  float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  uint q0 = uint(clamp(rint((v0 - bi) * inv_sc), 0.0f, 15.0f));
  uint q1 = uint(clamp(rint((v1 - bi) * inv_sc), 0.0f, 15.0f));
  dst_w[(ulong)g * 32ul + (ulong)lane] = uchar((q0 & 15u) | ((q1 & 15u) << 4));
  if (lane == 0u) {
    dst_s[g] = best_sc_bf;
    dst_b[g] = best_bi_bf;
  }
}

// 2-row/simdgroup (8 rows/TG) Q4 Affine Batched GEMM for nt = 2, 3 (reuses x loads across 2 rows!).
// Grid: gx = 128 * ceil(T / 8), gy = (M + 7) / 8, tg = (128, 1, 1). p = [T, M, K]
kernel void df2_q4_mm_f32_b2(
  const device float *x       [[buffer(0)]],
  const device uint *w        [[buffer(1)]],
  const device ushort *s      [[buffer(2)]],
  const device ushort *b      [[buffer(3)]],
  device float *y             [[buffer(4)]],
  constant uint *p            [[buffer(30)]],
  uint2 tgid [[threadgroup_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint T = p[0], M = p[1], K = p[2];
  uint m0 = tgid.y * 8u + sg * 2u;
  uint t0 = tgid.x << 3;
  if (m0 >= M || t0 >= T) return;
  uint m1 = min(m0 + 1u, M - 1u);
  bool has1 = (m0 + 1u) < M;
  uint nt = min(8u, T - t0);
  uint words = K >> 3;
  uint pairs = words >> 1;
  uint ng = K >> 6;
  const device uint2 *w2_0 = (const device uint2 *)(w + (ulong)m0 * words);
  const device uint2 *w2_1 = (const device uint2 *)(w + (ulong)m1 * words);
  const device ushort *sr0 = s + (ulong)m0 * ng, *br0 = b + (ulong)m0 * ng;
  const device ushort *sr1 = s + (ulong)m1 * ng, *br1 = b + (ulong)m1 * ng;

  if (nt == 4u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (uint q = lane; q < pairs; q += 32u) {
      uint grp = q >> 2;
      float sc0 = df2_bf(sr0[grp]), bi0 = df2_bf(br0[grp]);
      float sc1 = df2_bf(sr1[grp]), bi1 = df2_bf(br1[grp]);
      uint2 v0 = w2_0[q], v1 = w2_1[q];
      uint base = q << 4;
      float4 f0 = df2_nib4(v0.x) * sc0 + bi0, f1 = df2_nib4(v0.x >> 16) * sc0 + bi0;
      float4 f2 = df2_nib4(v0.y) * sc0 + bi0, f3 = df2_nib4(v0.y >> 16) * sc0 + bi0;
      float4 g0 = df2_nib4(v1.x) * sc1 + bi1, g1 = df2_nib4(v1.x >> 16) * sc1 + bi1;
      float4 g2 = df2_nib4(v1.y) * sc1 + bi1, g3 = df2_nib4(v1.y >> 16) * sc1 + bi1;
      #define DF2_MMB2_4(A, B, J) { \
        const device float *xj = x + (ulong)(t0 + J) * K + base; \
        float4 x0 = df2_ld4(xj), x1 = df2_ld4(xj + 4u), x2 = df2_ld4(xj + 8u), x3 = df2_ld4(xj + 12u); \
        A += dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3); \
        B += dot(g0, x0) + dot(g1, x1) + dot(g2, x2) + dot(g3, x3); \
      }
      DF2_MMB2_4(a0, b0, 0u); DF2_MMB2_4(a1, b1, 1u); DF2_MMB2_4(a2, b2, 2u); DF2_MMB2_4(a3, b3, 3u);
      #undef DF2_MMB2_4
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2); b3 = simd_sum(b3);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M + m0] = a0; y[(ulong)(t0 + 1u) * M + m0] = a1;
      y[(ulong)(t0 + 2u) * M + m0] = a2; y[(ulong)(t0 + 3u) * M + m0] = a3;
      if (has1) {
        y[(ulong)(t0 + 0u) * M + m1] = b0; y[(ulong)(t0 + 1u) * M + m1] = b1;
        y[(ulong)(t0 + 2u) * M + m1] = b2; y[(ulong)(t0 + 3u) * M + m1] = b3;
      }
    }
    return;
  }
  if (nt == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
    for (uint q = lane; q < pairs; q += 32u) {
      uint grp = q >> 2;
      float sc0 = df2_bf(sr0[grp]), bi0 = df2_bf(br0[grp]);
      float sc1 = df2_bf(sr1[grp]), bi1 = df2_bf(br1[grp]);
      uint2 v0 = w2_0[q], v1 = w2_1[q];
      uint base = q << 4;
      const device float *x0 = x + (ulong)(t0 + 0u) * K + base;
      const device float *x1 = x + (ulong)(t0 + 1u) * K + base;
      const device float *x2 = x + (ulong)(t0 + 2u) * K + base;
      float4 x00 = df2_ld4(x0), x01 = df2_ld4(x0 + 4u), x02 = df2_ld4(x0 + 8u), x03 = df2_ld4(x0 + 12u);
      float4 x10 = df2_ld4(x1), x11 = df2_ld4(x1 + 4u), x12 = df2_ld4(x1 + 8u), x13 = df2_ld4(x1 + 12u);
      float4 x20 = df2_ld4(x2), x21 = df2_ld4(x2 + 4u), x22 = df2_ld4(x2 + 8u), x23 = df2_ld4(x2 + 12u);
      float4 f0 = df2_nib4(v0.x) * sc0 + bi0, f1 = df2_nib4(v0.x >> 16) * sc0 + bi0;
      float4 f2 = df2_nib4(v0.y) * sc0 + bi0, f3 = df2_nib4(v0.y >> 16) * sc0 + bi0;
      a0 += dot(f0, x00) + dot(f1, x01) + dot(f2, x02) + dot(f3, x03);
      a1 += dot(f0, x10) + dot(f1, x11) + dot(f2, x12) + dot(f3, x13);
      a2 += dot(f0, x20) + dot(f1, x21) + dot(f2, x22) + dot(f3, x23);
      float4 g0 = df2_nib4(v1.x) * sc1 + bi1, g1 = df2_nib4(v1.x >> 16) * sc1 + bi1;
      float4 g2 = df2_nib4(v1.y) * sc1 + bi1, g3 = df2_nib4(v1.y >> 16) * sc1 + bi1;
      b0 += dot(g0, x00) + dot(g1, x01) + dot(g2, x02) + dot(g3, x03);
      b1 += dot(g0, x10) + dot(g1, x11) + dot(g2, x12) + dot(g3, x13);
      b2 += dot(g0, x20) + dot(g1, x21) + dot(g2, x22) + dot(g3, x23);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M + m0] = a0; y[(ulong)(t0 + 1u) * M + m0] = a1; y[(ulong)(t0 + 2u) * M + m0] = a2;
      if (has1) { y[(ulong)(t0 + 0u) * M + m1] = b0; y[(ulong)(t0 + 1u) * M + m1] = b1; y[(ulong)(t0 + 2u) * M + m1] = b2; }
    }
    return;
  }
  if (nt == 2u) {
    float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
    for (uint q = lane; q < pairs; q += 32u) {
      uint grp = q >> 2;
      float sc0 = df2_bf(sr0[grp]), bi0 = df2_bf(br0[grp]);
      float sc1 = df2_bf(sr1[grp]), bi1 = df2_bf(br1[grp]);
      uint2 v0 = w2_0[q], v1 = w2_1[q];
      uint base = q << 4;
      const device float *x0 = x + (ulong)(t0 + 0u) * K + base;
      const device float *x1 = x + (ulong)(t0 + 1u) * K + base;
      float4 x00 = df2_ld4(x0), x01 = df2_ld4(x0 + 4u), x02 = df2_ld4(x0 + 8u), x03 = df2_ld4(x0 + 12u);
      float4 x10 = df2_ld4(x1), x11 = df2_ld4(x1 + 4u), x12 = df2_ld4(x1 + 8u), x13 = df2_ld4(x1 + 12u);
      float4 f0 = df2_nib4(v0.x) * sc0 + bi0, f1 = df2_nib4(v0.x >> 16) * sc0 + bi0;
      float4 f2 = df2_nib4(v0.y) * sc0 + bi0, f3 = df2_nib4(v0.y >> 16) * sc0 + bi0;
      a0 += dot(f0, x00) + dot(f1, x01) + dot(f2, x02) + dot(f3, x03);
      a1 += dot(f0, x10) + dot(f1, x11) + dot(f2, x12) + dot(f3, x13);
      float4 g0 = df2_nib4(v1.x) * sc1 + bi1, g1 = df2_nib4(v1.x >> 16) * sc1 + bi1;
      float4 g2 = df2_nib4(v1.y) * sc1 + bi1, g3 = df2_nib4(v1.y >> 16) * sc1 + bi1;
      b0 += dot(g0, x00) + dot(g1, x01) + dot(g2, x02) + dot(g3, x03);
      b1 += dot(g0, x10) + dot(g1, x11) + dot(g2, x12) + dot(g3, x13);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); b0 = simd_sum(b0); b1 = simd_sum(b1);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M + m0] = a0; y[(ulong)(t0 + 1u) * M + m0] = a1;
      if (has1) { y[(ulong)(t0 + 0u) * M + m1] = b0; y[(ulong)(t0 + 1u) * M + m1] = b1; }
    }
    return;
  }
  float acc0[8], acc1[8];
  for (uint j = 0u; j < 8u; j++) { acc0[j] = 0.0f; acc1[j] = 0.0f; }
  for (uint q = lane; q < pairs; q += 32u) {
    uint grp = q >> 2;
    float sc0 = df2_bf(sr0[grp]), bi0 = df2_bf(br0[grp]);
    float sc1 = df2_bf(sr1[grp]), bi1 = df2_bf(br1[grp]);
    uint2 v0 = w2_0[q], v1 = w2_1[q];
    uint base = q << 4;
    float4 f0 = df2_nib4(v0.x) * sc0 + bi0, f1 = df2_nib4(v0.x >> 16) * sc0 + bi0;
    float4 f2 = df2_nib4(v0.y) * sc0 + bi0, f3 = df2_nib4(v0.y >> 16) * sc0 + bi0;
    float4 g0 = df2_nib4(v1.x) * sc1 + bi1, g1 = df2_nib4(v1.x >> 16) * sc1 + bi1;
    float4 g2 = df2_nib4(v1.y) * sc1 + bi1, g3 = df2_nib4(v1.y >> 16) * sc1 + bi1;
    for (uint j = 0u; j < nt; j++) {
      const device float *xj = x + (ulong)(t0 + j) * K + base;
      float4 x0 = df2_ld4(xj), x1 = df2_ld4(xj + 4u), x2 = df2_ld4(xj + 8u), x3 = df2_ld4(xj + 12u);
      acc0[j] += dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3);
      acc1[j] += dot(g0, x0) + dot(g1, x1) + dot(g2, x2) + dot(g3, x3);
    }
  }
  for (uint j = 0u; j < nt; j++) {
    float va = simd_sum(acc0[j]), vb = simd_sum(acc1[j]);
    if (lane == 0u) {
      y[(ulong)(t0 + j) * M + m0] = va;
      if (has1) y[(ulong)(t0 + j) * M + m1] = vb;
    }
  }
}

// ---- 1e. High-Bandwidth 4-row/TG Q4 Affine Batched GEMM: Y[T, M] = X[T, K] @ W_q4[M, K]^T ----
// Reads 8-byte uint2 (16 4-bit weights) ONCE across up to 8 tokens (2x less DRAM than Q8, 4x less than BF16!).
// Grid: gx = 128 * ceil(T / 8), gy = (M + 3) / 4, tg = (128, 1, 1). p = [T, M, K]
kernel void df2_q4_mm_f32(
  const device float *x       [[buffer(0)]],
  const device uint *w        [[buffer(1)]],
  const device ushort *s      [[buffer(2)]],
  const device ushort *b      [[buffer(3)]],
  device float *y             [[buffer(4)]],
  constant uint *p            [[buffer(30)]],
  uint2 tgid [[threadgroup_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint T = p[0], M = p[1], K = p[2];
  uint m = tgid.y * 4u + sg;
  uint t0 = tgid.x << 3;
  if (m >= M || t0 >= T) return;
  uint nt = min(8u, T - t0);
  uint words = K >> 3;
  uint pairs = words >> 1;
  uint ng = K >> 6;
  const device uint2 *w2 = (const device uint2 *)(w + (ulong)m * words);
  const device ushort *sr = s + (ulong)m * ng;
  const device ushort *br = b + (ulong)m * ng;

  if (nt == 1u) {
    float a0 = 0.0f;
    for (uint q = lane; q < pairs; q += 32u) {
      uint grp = q >> 2;
      float sc = df2_bf(sr[grp]), bi = df2_bf(br[grp]);
      uint2 v = w2[q];
      uint base = q << 4;
      float4 f0 = df2_nib4(v.x) * sc + bi;
      float4 f1 = df2_nib4(v.x >> 16) * sc + bi;
      float4 f2 = df2_nib4(v.y) * sc + bi;
      float4 f3 = df2_nib4(v.y >> 16) * sc + bi;
      const device float *x0 = x + (ulong)t0 * K + base;
      a0 += dot(f0, df2_ld4(x0)) + dot(f1, df2_ld4(x0 + 4u)) + dot(f2, df2_ld4(x0 + 8u)) + dot(f3, df2_ld4(x0 + 12u));
    }
    a0 = simd_sum(a0);
    if (lane == 0u) y[(ulong)t0 * M + m] = a0;
    return;
  }

  if (nt == 2u) {
    float a0 = 0.0f, a1 = 0.0f;
    for (uint q = lane; q < pairs; q += 32u) {
      uint grp = q >> 2;
      float sc = df2_bf(sr[grp]), bi = df2_bf(br[grp]);
      uint2 v = w2[q];
      uint base = q << 4;
      float4 f0 = df2_nib4(v.x) * sc + bi;
      float4 f1 = df2_nib4(v.x >> 16) * sc + bi;
      float4 f2 = df2_nib4(v.y) * sc + bi;
      float4 f3 = df2_nib4(v.y >> 16) * sc + bi;
      const device float *x0 = x + (ulong)(t0 + 0u) * K + base;
      const device float *x1 = x + (ulong)(t0 + 1u) * K + base;
      a0 += dot(f0, df2_ld4(x0)) + dot(f1, df2_ld4(x0 + 4u)) + dot(f2, df2_ld4(x0 + 8u)) + dot(f3, df2_ld4(x0 + 12u));
      a1 += dot(f0, df2_ld4(x1)) + dot(f1, df2_ld4(x1 + 4u)) + dot(f2, df2_ld4(x1 + 8u)) + dot(f3, df2_ld4(x1 + 12u));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M + m] = a0; y[(ulong)(t0 + 1u) * M + m] = a1;
    }
    return;
  }

  if (nt == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint q = lane; q < pairs; q += 32u) {
      uint grp = q >> 2;
      float sc = df2_bf(sr[grp]), bi = df2_bf(br[grp]);
      uint2 v = w2[q];
      uint base = q << 4;
      float4 f0 = df2_nib4(v.x) * sc + bi;
      float4 f1 = df2_nib4(v.x >> 16) * sc + bi;
      float4 f2 = df2_nib4(v.y) * sc + bi;
      float4 f3 = df2_nib4(v.y >> 16) * sc + bi;
      const device float *x0 = x + (ulong)(t0 + 0u) * K + base;
      const device float *x1 = x + (ulong)(t0 + 1u) * K + base;
      const device float *x2 = x + (ulong)(t0 + 2u) * K + base;
      a0 += dot(f0, df2_ld4(x0)) + dot(f1, df2_ld4(x0 + 4u)) + dot(f2, df2_ld4(x0 + 8u)) + dot(f3, df2_ld4(x0 + 12u));
      a1 += dot(f0, df2_ld4(x1)) + dot(f1, df2_ld4(x1 + 4u)) + dot(f2, df2_ld4(x1 + 8u)) + dot(f3, df2_ld4(x1 + 12u));
      a2 += dot(f0, df2_ld4(x2)) + dot(f1, df2_ld4(x2 + 4u)) + dot(f2, df2_ld4(x2 + 8u)) + dot(f3, df2_ld4(x2 + 12u));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M + m] = a0; y[(ulong)(t0 + 1u) * M + m] = a1; y[(ulong)(t0 + 2u) * M + m] = a2;
    }
    return;
  }

  float acc[8];
  for (uint j = 0u; j < 8u; j++) acc[j] = 0.0f;

  for (uint q = lane; q < pairs; q += 32u) {
    uint grp = q >> 2;
    float sc = df2_bf(sr[grp]), bi = df2_bf(br[grp]);
    uint2 v = w2[q];
    uint base = q << 4;
    float4 f0 = df2_nib4(v.x);
    float4 f1 = df2_nib4(v.x >> 16);
    float4 f2 = df2_nib4(v.y);
    float4 f3 = df2_nib4(v.y >> 16);
    for (uint j = 0u; j < nt; j++) {
      const device float *xj = x + (ulong)(t0 + j) * K + base;
      float4 x0 = df2_ld4(xj), x1 = df2_ld4(xj + 4u), x2 = df2_ld4(xj + 8u), x3 = df2_ld4(xj + 12u);
      float swx = dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3);
      float4 sx4 = x0 + x1 + x2 + x3;
      acc[j] += swx * sc + (sx4.x + sx4.y + sx4.z + sx4.w) * bi;
    }
  }
  for (uint j = 0u; j < nt; j++) {
    float val = simd_sum(acc[j]);
    if (lane == 0u) {
      y[(ulong)(t0 + j) * M + m] = val;
    }
  }
}

// ---- 1f. Fused Q8 QKV (or KV when mq == 0) Batched GEMM: reads x ONCE across Q+K+V! ----
// Grid: gx = 128 * ceil(T / 8), gy = (mq + 2*mkv + 3) / 4, tg = (128, 1, 1). p = [T, mq, mkv, K]
kernel void df2_q8_qkv_f32(
  const device float *x       [[buffer(0)]],
  const device uint *qw       [[buffer(1)]],
  const device ushort *qs     [[buffer(2)]],
  const device ushort *qb     [[buffer(3)]],
  const device uint *kw       [[buffer(4)]],
  const device ushort *ks     [[buffer(5)]],
  const device ushort *kb     [[buffer(6)]],
  const device uint *vw       [[buffer(7)]],
  const device ushort *vs     [[buffer(8)]],
  const device ushort *vb     [[buffer(9)]],
  device float *yq            [[buffer(10)]],
  device float *yk            [[buffer(11)]],
  device float *yv            [[buffer(12)]],
  constant uint *p            [[buffer(30)]],
  uint2 tgid [[threadgroup_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint T = p[0], mq = p[1], mkv = p[2], K = p[3];
  uint tot = mq + 2u * mkv;
  uint r = tgid.y * 4u + sg;
  uint t0 = tgid.x << 3;
  if (r >= tot || t0 >= T) return;
  uint nt = min(8u, T - t0);
  uint words = K >> 2;
  uint quads = words >> 2;
  uint ng = K >> 6;

  const device uint *w;
  const device ushort *s;
  const device ushort *b;
  device float *y;
  uint m, M_out;
  if (r < mq) {
    w = qw; s = qs; b = qb; y = yq; m = r; M_out = mq;
  } else if (r < mq + mkv) {
    w = kw; s = ks; b = kb; y = yk; m = r - mq; M_out = mkv;
  } else {
    w = vw; s = vs; b = vb; y = yv; m = r - mq - mkv; M_out = mkv;
  }

  const device uint4 *w4 = (const device uint4 *)(w + (ulong)m * words);
  const device ushort *sr = s + (ulong)m * ng;
  const device ushort *br = b + (ulong)m * ng;

  if (nt == 8u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint q = lane; q < quads; q += 32u) {
      uint grp = q >> 2;
      float sc = df2_bf(sr[grp]), bi = df2_bf(br[grp]);
      uint4 v = w4[q];
      uint base = q << 4;
      float4 f0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24)) * sc + bi;
      float4 f1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24)) * sc + bi;
      float4 f2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24)) * sc + bi;
      float4 f3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24)) * sc + bi;
      #define DF2_QKV8(A, J) { \
        const device float *xj = x + (ulong)(t0 + J) * K + base; \
        A += dot(f0, df2_ld4(xj)) + dot(f1, df2_ld4(xj + 4u)) + dot(f2, df2_ld4(xj + 8u)) + dot(f3, df2_ld4(xj + 12u)); \
      }
      DF2_QKV8(a0, 0u); DF2_QKV8(a1, 1u); DF2_QKV8(a2, 2u); DF2_QKV8(a3, 3u);
      DF2_QKV8(a4, 4u); DF2_QKV8(a5, 5u); DF2_QKV8(a6, 6u); DF2_QKV8(a7, 7u);
      #undef DF2_QKV8
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M_out + m] = a0; y[(ulong)(t0 + 1u) * M_out + m] = a1;
      y[(ulong)(t0 + 2u) * M_out + m] = a2; y[(ulong)(t0 + 3u) * M_out + m] = a3;
      y[(ulong)(t0 + 4u) * M_out + m] = a4; y[(ulong)(t0 + 5u) * M_out + m] = a5;
      y[(ulong)(t0 + 6u) * M_out + m] = a6; y[(ulong)(t0 + 7u) * M_out + m] = a7;
    }
    return;
  }

  if (nt == 1u) {
    float a0 = 0.0f;
    for (uint q = lane; q < quads; q += 32u) {
      uint grp = q >> 2;
      float sc = df2_bf(sr[grp]), bi = df2_bf(br[grp]);
      uint4 v = w4[q];
      uint base = q << 4;
      float4 f0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24)) * sc + bi;
      float4 f1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24)) * sc + bi;
      float4 f2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24)) * sc + bi;
      float4 f3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24)) * sc + bi;
      const device float *x0 = x + (ulong)t0 * K + base;
      a0 += dot(f0, df2_ld4(x0)) + dot(f1, df2_ld4(x0 + 4u)) + dot(f2, df2_ld4(x0 + 8u)) + dot(f3, df2_ld4(x0 + 12u));
    }
    a0 = simd_sum(a0);
    if (lane == 0u) y[(ulong)t0 * M_out + m] = a0;
    return;
  }

  if (nt == 2u) {
    float a0 = 0.0f, a1 = 0.0f;
    for (uint q = lane; q < quads; q += 32u) {
      uint grp = q >> 2;
      float sc = df2_bf(sr[grp]), bi = df2_bf(br[grp]);
      uint4 v = w4[q];
      uint base = q << 4;
      float4 f0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24)) * sc + bi;
      float4 f1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24)) * sc + bi;
      float4 f2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24)) * sc + bi;
      float4 f3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24)) * sc + bi;
      const device float *x0 = x + (ulong)(t0 + 0u) * K + base;
      const device float *x1 = x + (ulong)(t0 + 1u) * K + base;
      a0 += dot(f0, df2_ld4(x0)) + dot(f1, df2_ld4(x0 + 4u)) + dot(f2, df2_ld4(x0 + 8u)) + dot(f3, df2_ld4(x0 + 12u));
      a1 += dot(f0, df2_ld4(x1)) + dot(f1, df2_ld4(x1 + 4u)) + dot(f2, df2_ld4(x1 + 8u)) + dot(f3, df2_ld4(x1 + 12u));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M_out + m] = a0; y[(ulong)(t0 + 1u) * M_out + m] = a1;
    }
    return;
  }

  if (nt == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint q = lane; q < quads; q += 32u) {
      uint grp = q >> 2;
      float sc = df2_bf(sr[grp]), bi = df2_bf(br[grp]);
      uint4 v = w4[q];
      uint base = q << 4;
      float4 f0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24)) * sc + bi;
      float4 f1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24)) * sc + bi;
      float4 f2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24)) * sc + bi;
      float4 f3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24)) * sc + bi;
      const device float *x0 = x + (ulong)(t0 + 0u) * K + base;
      const device float *x1 = x + (ulong)(t0 + 1u) * K + base;
      const device float *x2 = x + (ulong)(t0 + 2u) * K + base;
      a0 += dot(f0, df2_ld4(x0)) + dot(f1, df2_ld4(x0 + 4u)) + dot(f2, df2_ld4(x0 + 8u)) + dot(f3, df2_ld4(x0 + 12u));
      a1 += dot(f0, df2_ld4(x1)) + dot(f1, df2_ld4(x1 + 4u)) + dot(f2, df2_ld4(x1 + 8u)) + dot(f3, df2_ld4(x1 + 12u));
      a2 += dot(f0, df2_ld4(x2)) + dot(f1, df2_ld4(x2 + 4u)) + dot(f2, df2_ld4(x2 + 8u)) + dot(f3, df2_ld4(x2 + 12u));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M_out + m] = a0; y[(ulong)(t0 + 1u) * M_out + m] = a1; y[(ulong)(t0 + 2u) * M_out + m] = a2;
    }
    return;
  }

  float acc[8];
  for (uint j = 0u; j < 8u; j++) acc[j] = 0.0f;

  for (uint q = lane; q < quads; q += 32u) {
    uint grp = q >> 2;
    float sc = df2_bf(sr[grp]), bi = df2_bf(br[grp]);
    uint4 v = w4[q];
    uint base = q << 4;
    float4 f0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24));
    float4 f1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24));
    float4 f2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24));
    float4 f3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24));
    for (uint j = 0u; j < nt; j++) {
      const device float *xj = x + (ulong)(t0 + j) * K + base;
      float4 x0 = df2_ld4(xj), x1 = df2_ld4(xj + 4u), x2 = df2_ld4(xj + 8u), x3 = df2_ld4(xj + 12u);
      float swx = dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3);
      float4 sx4 = x0 + x1 + x2 + x3;
      acc[j] += swx * sc + (sx4.x + sx4.y + sx4.z + sx4.w) * bi;
    }
  }
  for (uint j = 0u; j < nt; j++) {
    float val = simd_sum(acc[j]);
    if (lane == 0u) {
      y[(ulong)(t0 + j) * M_out + m] = val;
    }
  }
}

// ---- 1g. Fused Q8 Gate+Up+SwiGLU Batched GEMM: Y[T, M] = silu(X@Wg^T) * (X@Wu^T) ----
// Reads x ONCE, eliminates g_buf/u_buf DRAM traffic and separate df2_swiglu dispatch!
// Grid: gx = 128 * ceil(T / 8), gy = (M + 3) / 4, tg = (128, 1, 1). p = [T, M, K]
kernel void df2_q8_swiglu_f32(
  const device float *x       [[buffer(0)]],
  const device uint *gw       [[buffer(1)]],
  const device ushort *gs     [[buffer(2)]],
  const device ushort *gb     [[buffer(3)]],
  const device uint *uw       [[buffer(4)]],
  const device ushort *us     [[buffer(5)]],
  const device ushort *ub     [[buffer(6)]],
  device float *y             [[buffer(7)]],
  constant uint *p            [[buffer(30)]],
  uint2 tgid [[threadgroup_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint T = p[0], M = p[1], K = p[2];
  uint m = tgid.y * 4u + sg;
  uint t0 = tgid.x << 3;
  if (m >= M || t0 >= T) return;
  uint nt = min(8u, T - t0);
  uint words = K >> 2;
  uint quads = words >> 2;
  uint ng = K >> 6;
  const device uint4 *gw4 = (const device uint4 *)(gw + (ulong)m * words);
  const device ushort *gsr = gs + (ulong)m * ng;
  const device ushort *gbr = gb + (ulong)m * ng;
  const device uint4 *uw4 = (const device uint4 *)(uw + (ulong)m * words);
  const device ushort *usr = us + (ulong)m * ng;
  const device ushort *ubr = ub + (ulong)m * ng;

  if (nt == 8u) {
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
    for (uint q = lane; q < quads; q += 32u) {
      uint grp = q >> 2;
      float gsc = df2_bf(gsr[grp]), gbi = df2_bf(gbr[grp]);
      float usc = df2_bf(usr[grp]), ubi = df2_bf(ubr[grp]);
      uint4 gv = gw4[q], uv = uw4[q];
      uint base = q << 4;
      float4 gf0 = float4(float(gv.x & 255u), float((gv.x >> 8) & 255u), float((gv.x >> 16) & 255u), float(gv.x >> 24)) * gsc + gbi;
      float4 gf1 = float4(float(gv.y & 255u), float((gv.y >> 8) & 255u), float((gv.y >> 16) & 255u), float(gv.y >> 24)) * gsc + gbi;
      float4 gf2 = float4(float(gv.z & 255u), float((gv.z >> 8) & 255u), float((gv.z >> 16) & 255u), float(gv.z >> 24)) * gsc + gbi;
      float4 gf3 = float4(float(gv.w & 255u), float((gv.w >> 8) & 255u), float((gv.w >> 16) & 255u), float(gv.w >> 24)) * gsc + gbi;
      float4 uf0 = float4(float(uv.x & 255u), float((uv.x >> 8) & 255u), float((uv.x >> 16) & 255u), float(uv.x >> 24)) * usc + ubi;
      float4 uf1 = float4(float(uv.y & 255u), float((uv.y >> 8) & 255u), float((uv.y >> 16) & 255u), float(uv.y >> 24)) * usc + ubi;
      float4 uf2 = float4(float(uv.z & 255u), float((uv.z >> 8) & 255u), float((uv.z >> 16) & 255u), float(uv.z >> 24)) * usc + ubi;
      float4 uf3 = float4(float(uv.w & 255u), float((uv.w >> 8) & 255u), float((uv.w >> 16) & 255u), float(uv.w >> 24)) * usc + ubi;
      #define DF2_SW8(GA, UA, J) { \
        const device float *xj = x + (ulong)(t0 + J) * K + base; \
        float4 x0 = df2_ld4(xj), x1 = df2_ld4(xj + 4u), x2 = df2_ld4(xj + 8u), x3 = df2_ld4(xj + 12u); \
        GA += dot(gf0, x0) + dot(gf1, x1) + dot(gf2, x2) + dot(gf3, x3); \
        UA += dot(uf0, x0) + dot(uf1, x1) + dot(uf2, x2) + dot(uf3, x3); \
      }
      DF2_SW8(g0, u0, 0u); DF2_SW8(g1, u1, 1u); DF2_SW8(g2, u2, 2u); DF2_SW8(g3, u3, 3u);
      DF2_SW8(g4, u4, 4u); DF2_SW8(g5, u5, 5u); DF2_SW8(g6, u6, 6u); DF2_SW8(g7, u7, 7u);
      #undef DF2_SW8
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
    g2 = simd_sum(g2); u2 = simd_sum(u2); g3 = simd_sum(g3); u3 = simd_sum(u3);
    g4 = simd_sum(g4); u4 = simd_sum(u4); g5 = simd_sum(g5); u5 = simd_sum(u5);
    g6 = simd_sum(g6); u6 = simd_sum(u6); g7 = simd_sum(g7); u7 = simd_sum(u7);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M + m] = (g0 / (1.0f + exp(-g0))) * u0;
      y[(ulong)(t0 + 1u) * M + m] = (g1 / (1.0f + exp(-g1))) * u1;
      y[(ulong)(t0 + 2u) * M + m] = (g2 / (1.0f + exp(-g2))) * u2;
      y[(ulong)(t0 + 3u) * M + m] = (g3 / (1.0f + exp(-g3))) * u3;
      y[(ulong)(t0 + 4u) * M + m] = (g4 / (1.0f + exp(-g4))) * u4;
      y[(ulong)(t0 + 5u) * M + m] = (g5 / (1.0f + exp(-g5))) * u5;
      y[(ulong)(t0 + 6u) * M + m] = (g6 / (1.0f + exp(-g6))) * u6;
      y[(ulong)(t0 + 7u) * M + m] = (g7 / (1.0f + exp(-g7))) * u7;
    }
    return;
  }

  if (nt == 3u) {
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
    for (uint q = lane; q < quads; q += 32u) {
      uint grp = q >> 2;
      float gsc = df2_bf(gsr[grp]), gbi = df2_bf(gbr[grp]);
      float usc = df2_bf(usr[grp]), ubi = df2_bf(ubr[grp]);
      uint4 gv = gw4[q], uv = uw4[q];
      uint base = q << 4;
      float4 gf0 = float4(float(gv.x & 255u), float((gv.x >> 8) & 255u), float((gv.x >> 16) & 255u), float(gv.x >> 24)) * gsc + gbi;
      float4 gf1 = float4(float(gv.y & 255u), float((gv.y >> 8) & 255u), float((gv.y >> 16) & 255u), float(gv.y >> 24)) * gsc + gbi;
      float4 gf2 = float4(float(gv.z & 255u), float((gv.z >> 8) & 255u), float((gv.z >> 16) & 255u), float(gv.z >> 24)) * gsc + gbi;
      float4 gf3 = float4(float(gv.w & 255u), float((gv.w >> 8) & 255u), float((gv.w >> 16) & 255u), float(gv.w >> 24)) * gsc + gbi;
      float4 uf0 = float4(float(uv.x & 255u), float((uv.x >> 8) & 255u), float((uv.x >> 16) & 255u), float(uv.x >> 24)) * usc + ubi;
      float4 uf1 = float4(float(uv.y & 255u), float((uv.y >> 8) & 255u), float((uv.y >> 16) & 255u), float(uv.y >> 24)) * usc + ubi;
      float4 uf2 = float4(float(uv.z & 255u), float((uv.z >> 8) & 255u), float((uv.z >> 16) & 255u), float(uv.z >> 24)) * usc + ubi;
      float4 uf3 = float4(float(uv.w & 255u), float((uv.w >> 8) & 255u), float((uv.w >> 16) & 255u), float(uv.w >> 24)) * usc + ubi;
      const device float *p0 = x + (ulong)(t0 + 0u) * K + base;
      float4 x0 = df2_ld4(p0), x1 = df2_ld4(p0 + 4u), x2 = df2_ld4(p0 + 8u), x3 = df2_ld4(p0 + 12u);
      g0 += dot(gf0, x0) + dot(gf1, x1) + dot(gf2, x2) + dot(gf3, x3);
      u0 += dot(uf0, x0) + dot(uf1, x1) + dot(uf2, x2) + dot(uf3, x3);
      const device float *p1 = x + (ulong)(t0 + 1u) * K + base;
      x0 = df2_ld4(p1); x1 = df2_ld4(p1 + 4u); x2 = df2_ld4(p1 + 8u); x3 = df2_ld4(p1 + 12u);
      g1 += dot(gf0, x0) + dot(gf1, x1) + dot(gf2, x2) + dot(gf3, x3);
      u1 += dot(uf0, x0) + dot(uf1, x1) + dot(uf2, x2) + dot(uf3, x3);
      const device float *p2 = x + (ulong)(t0 + 2u) * K + base;
      x0 = df2_ld4(p2); x1 = df2_ld4(p2 + 4u); x2 = df2_ld4(p2 + 8u); x3 = df2_ld4(p2 + 12u);
      g2 += dot(gf0, x0) + dot(gf1, x1) + dot(gf2, x2) + dot(gf3, x3);
      u2 += dot(uf0, x0) + dot(uf1, x1) + dot(uf2, x2) + dot(uf3, x3);
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    g2 = simd_sum(g2); u2 = simd_sum(u2);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M + m] = (g0 / (1.0f + exp(-g0))) * u0;
      y[(ulong)(t0 + 1u) * M + m] = (g1 / (1.0f + exp(-g1))) * u1;
      y[(ulong)(t0 + 2u) * M + m] = (g2 / (1.0f + exp(-g2))) * u2;
    }
    return;
  }

  float ga[8], ua[8];
  for (uint j = 0u; j < 8u; j++) { ga[j] = 0.0f; ua[j] = 0.0f; }

  for (uint q = lane; q < quads; q += 32u) {
    uint grp = q >> 2;
    float gsc = df2_bf(gsr[grp]), gbi = df2_bf(gbr[grp]);
    float usc = df2_bf(usr[grp]), ubi = df2_bf(ubr[grp]);
    uint4 gv = gw4[q];
    uint4 uv = uw4[q];
    uint base = q << 4;
    float4 gf0 = float4(float(gv.x & 255u), float((gv.x >> 8) & 255u), float((gv.x >> 16) & 255u), float(gv.x >> 24));
    float4 gf1 = float4(float(gv.y & 255u), float((gv.y >> 8) & 255u), float((gv.y >> 16) & 255u), float(gv.y >> 24));
    float4 gf2 = float4(float(gv.z & 255u), float((gv.z >> 8) & 255u), float((gv.z >> 16) & 255u), float(gv.z >> 24));
    float4 gf3 = float4(float(gv.w & 255u), float((gv.w >> 8) & 255u), float((gv.w >> 16) & 255u), float(gv.w >> 24));
    float4 uf0 = float4(float(uv.x & 255u), float((uv.x >> 8) & 255u), float((uv.x >> 16) & 255u), float(uv.x >> 24));
    float4 uf1 = float4(float(uv.y & 255u), float((uv.y >> 8) & 255u), float((uv.y >> 16) & 255u), float(uv.y >> 24));
    float4 uf2 = float4(float(uv.z & 255u), float((uv.z >> 8) & 255u), float((uv.z >> 16) & 255u), float(uv.z >> 24));
    float4 uf3 = float4(float(uv.w & 255u), float((uv.w >> 8) & 255u), float((uv.w >> 16) & 255u), float(uv.w >> 24));
    for (uint j = 0u; j < nt; j++) {
      const device float *xj = x + (ulong)(t0 + j) * K + base;
      float4 x0 = df2_ld4(xj), x1 = df2_ld4(xj + 4u), x2 = df2_ld4(xj + 8u), x3 = df2_ld4(xj + 12u);
      float4 sx4 = x0 + x1 + x2 + x3;
      float sx = sx4.x + sx4.y + sx4.z + sx4.w;
      float gwx = dot(gf0, x0) + dot(gf1, x1) + dot(gf2, x2) + dot(gf3, x3);
      float uwx = dot(uf0, x0) + dot(uf1, x1) + dot(uf2, x2) + dot(uf3, x3);
      ga[j] += gwx * gsc + sx * gbi;
      ua[j] += uwx * usc + sx * ubi;
    }
  }
  for (uint j = 0u; j < nt; j++) {
    float g = simd_sum(ga[j]);
    float u = simd_sum(ua[j]);
    if (lane == 0u) {
      y[(ulong)(t0 + j) * M + m] = (g / (1.0f + exp(-g))) * u;
    }
  }
}

// ---- 1h. Fused Q4 QKV Batched GEMM (gs=64, 8 nibbles/uint32, 32 weights/uint4) ----
// Grid: gx = 128 * ceil(T / 8), gy = (mq + 2*mkv + 3) / 4, tg = (128, 1, 1). p = [T, mq, mkv, K]
kernel void df2_q4_qkv_f32(
  const device float *x       [[buffer(0)]],
  const device uint *qw       [[buffer(1)]],
  const device ushort *qs     [[buffer(2)]],
  const device ushort *qb     [[buffer(3)]],
  const device uint *kw       [[buffer(4)]],
  const device ushort *ks     [[buffer(5)]],
  const device ushort *kb     [[buffer(6)]],
  const device uint *vw       [[buffer(7)]],
  const device ushort *vs     [[buffer(8)]],
  const device ushort *vb     [[buffer(9)]],
  device float *yq            [[buffer(10)]],
  device float *yk            [[buffer(11)]],
  device float *yv            [[buffer(12)]],
  constant uint *p            [[buffer(30)]],
  uint2 tgid [[threadgroup_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint T = p[0], mq = p[1], mkv = p[2], K = p[3];
  uint tot = mq + 2u * mkv;
  uint r = tgid.y * 4u + sg;
  uint t0 = tgid.x << 3;
  if (r >= tot || t0 >= T) return;
  uint nt = min(8u, T - t0);
  uint words = K >> 3;
  uint quads = words >> 2; // 32 weights per uint4 -> 2 quads per 64-elem group
  uint ng = K >> 6;

  const device uint *w;
  const device ushort *s;
  const device ushort *b;
  device float *y;
  uint m, M_out;
  if (r < mq) {
    w = qw; s = qs; b = qb; y = yq; m = r; M_out = mq;
  } else if (r < mq + mkv) {
    w = kw; s = ks; b = kb; y = yk; m = r - mq; M_out = mkv;
  } else {
    w = vw; s = vs; b = vb; y = yv; m = r - mq - mkv; M_out = mkv;
  }

  const device uint4 *w4 = (const device uint4 *)(w + (ulong)m * words);
  const device ushort *sr = s + (ulong)m * ng;
  const device ushort *br = b + (ulong)m * ng;

  if (nt == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint q = lane; q < quads; q += 32u) {
      uint grp = q >> 1;
      float sc = df2_bf(sr[grp]), bi = df2_bf(br[grp]);
      uint4 v = w4[q];
      uint base = q << 5;
      float4 f0 = df2_nib4(v.x) * sc + bi, f1 = df2_nib4(v.x >> 16) * sc + bi;
      float4 f2 = df2_nib4(v.y) * sc + bi, f3 = df2_nib4(v.y >> 16) * sc + bi;
      float4 f4 = df2_nib4(v.z) * sc + bi, f5 = df2_nib4(v.z >> 16) * sc + bi;
      float4 f6 = df2_nib4(v.w) * sc + bi, f7 = df2_nib4(v.w >> 16) * sc + bi;
      const device float *x0 = x + (ulong)(t0 + 0u) * K + base;
      const device float *x1 = x + (ulong)(t0 + 1u) * K + base;
      const device float *x2 = x + (ulong)(t0 + 2u) * K + base;
      a0 += dot(f0, df2_ld4(x0)) + dot(f1, df2_ld4(x0 + 4u)) + dot(f2, df2_ld4(x0 + 8u)) + dot(f3, df2_ld4(x0 + 12u)) +
            dot(f4, df2_ld4(x0 + 16u)) + dot(f5, df2_ld4(x0 + 20u)) + dot(f6, df2_ld4(x0 + 24u)) + dot(f7, df2_ld4(x0 + 28u));
      a1 += dot(f0, df2_ld4(x1)) + dot(f1, df2_ld4(x1 + 4u)) + dot(f2, df2_ld4(x1 + 8u)) + dot(f3, df2_ld4(x1 + 12u)) +
            dot(f4, df2_ld4(x1 + 16u)) + dot(f5, df2_ld4(x1 + 20u)) + dot(f6, df2_ld4(x1 + 24u)) + dot(f7, df2_ld4(x1 + 28u));
      a2 += dot(f0, df2_ld4(x2)) + dot(f1, df2_ld4(x2 + 4u)) + dot(f2, df2_ld4(x2 + 8u)) + dot(f3, df2_ld4(x2 + 12u)) +
            dot(f4, df2_ld4(x2 + 16u)) + dot(f5, df2_ld4(x2 + 20u)) + dot(f6, df2_ld4(x2 + 24u)) + dot(f7, df2_ld4(x2 + 28u));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M_out + m] = a0; y[(ulong)(t0 + 1u) * M_out + m] = a1; y[(ulong)(t0 + 2u) * M_out + m] = a2;
    }
    return;
  }

  float acc[8];
  for (uint j = 0u; j < 8u; j++) acc[j] = 0.0f;

  for (uint q = lane; q < quads; q += 32u) {
    uint grp = q >> 1;
    float sc = df2_bf(sr[grp]), bi = df2_bf(br[grp]);
    uint4 v = w4[q];
    uint base = q << 5;
    float4 f0 = float4(float(v.x & 15u), float((v.x >> 4) & 15u), float((v.x >> 8) & 15u), float((v.x >> 12) & 15u));
    float4 f1 = float4(float((v.x >> 16) & 15u), float((v.x >> 20) & 15u), float((v.x >> 24) & 15u), float(v.x >> 28));
    float4 f2 = float4(float(v.y & 15u), float((v.y >> 4) & 15u), float((v.y >> 8) & 15u), float((v.y >> 12) & 15u));
    float4 f3 = float4(float((v.y >> 16) & 15u), float((v.y >> 20) & 15u), float((v.y >> 24) & 15u), float(v.y >> 28));
    float4 f4 = float4(float(v.z & 15u), float((v.z >> 4) & 15u), float((v.z >> 8) & 15u), float((v.z >> 12) & 15u));
    float4 f5 = float4(float((v.z >> 16) & 15u), float((v.z >> 20) & 15u), float((v.z >> 24) & 15u), float(v.z >> 28));
    float4 f6 = float4(float(v.w & 15u), float((v.w >> 4) & 15u), float((v.w >> 8) & 15u), float((v.w >> 12) & 15u));
    float4 f7 = float4(float((v.w >> 16) & 15u), float((v.w >> 20) & 15u), float((v.w >> 24) & 15u), float(v.w >> 28));
    for (uint j = 0u; j < nt; j++) {
      const device float *xj = x + (ulong)(t0 + j) * K + base;
      float4 x0 = df2_ld4(xj),       x1 = df2_ld4(xj + 4u),  x2 = df2_ld4(xj + 8u),  x3 = df2_ld4(xj + 12u);
      float4 x4 = df2_ld4(xj + 16u), x5 = df2_ld4(xj + 20u), x6 = df2_ld4(xj + 24u), x7 = df2_ld4(xj + 28u);
      float swx = dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3) +
                  dot(f4, x4) + dot(f5, x5) + dot(f6, x6) + dot(f7, x7);
      float4 sx4 = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
      acc[j] += swx * sc + (sx4.x + sx4.y + sx4.z + sx4.w) * bi;
    }
  }
  for (uint j = 0u; j < nt; j++) {
    float val = simd_sum(acc[j]);
    if (lane == 0u) {
      y[(ulong)(t0 + j) * M_out + m] = val;
    }
  }
}

// 2-row/simdgroup (8 rows/TG) Fused Q4 QKV Batched GEMM (reuses x loads across 2 rows!).
// Grid: gx = 128 * ceil(T / 8), gy = (mq + 2*mkv + 7) / 8, tg = (128, 1, 1). p = [T, mq, mkv, K]
kernel void df2_q4_qkv_f32_b2(
  const device float *x       [[buffer(0)]],
  const device uint *qw       [[buffer(1)]],
  const device ushort *qs     [[buffer(2)]],
  const device ushort *qb     [[buffer(3)]],
  const device uint *kw       [[buffer(4)]],
  const device ushort *ks     [[buffer(5)]],
  const device ushort *kb     [[buffer(6)]],
  const device uint *vw       [[buffer(7)]],
  const device ushort *vs     [[buffer(8)]],
  const device ushort *vb     [[buffer(9)]],
  device float *yq            [[buffer(10)]],
  device float *yk            [[buffer(11)]],
  device float *yv            [[buffer(12)]],
  constant uint *p            [[buffer(30)]],
  uint2 tgid [[threadgroup_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint T = p[0], mq = p[1], mkv = p[2], K = p[3];
  uint tot = mq + 2u * mkv;
  uint r0 = tgid.y * 8u + sg * 2u;
  uint t0 = tgid.x << 3;
  if (r0 >= tot || t0 >= T) return;
  uint nt = min(8u, T - t0);
  uint words = K >> 3;
  uint quads = words >> 2;
  uint ng = K >> 6;

  const device uint *w; const device ushort *s; const device ushort *b; device float *y;
  uint m0, M_out;
  if (r0 < mq) { w = qw; s = qs; b = qb; y = yq; m0 = r0; M_out = mq; }
  else if (r0 < mq + mkv) { w = kw; s = ks; b = kb; y = yk; m0 = r0 - mq; M_out = mkv; }
  else { w = vw; s = vs; b = vb; y = yv; m0 = r0 - mq - mkv; M_out = mkv; }
  uint m1 = min(m0 + 1u, M_out - 1u);
  bool has1 = (m0 + 1u) < M_out;

  const device uint4 *w4_0 = (const device uint4 *)(w + (ulong)m0 * words);
  const device uint4 *w4_1 = (const device uint4 *)(w + (ulong)m1 * words);
  const device ushort *sr0 = s + (ulong)m0 * ng, *br0 = b + (ulong)m0 * ng;
  const device ushort *sr1 = s + (ulong)m1 * ng, *br1 = b + (ulong)m1 * ng;

  if (nt == 4u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (uint q = lane; q < quads; q += 32u) {
      uint grp = q >> 1;
      float sc0 = df2_bf(sr0[grp]), bi0 = df2_bf(br0[grp]);
      float sc1 = df2_bf(sr1[grp]), bi1 = df2_bf(br1[grp]);
      uint4 v0 = w4_0[q], v1 = w4_1[q];
      uint base = q << 5;
      float4 f0 = df2_nib4(v0.x) * sc0 + bi0, f1 = df2_nib4(v0.x >> 16) * sc0 + bi0;
      float4 f2 = df2_nib4(v0.y) * sc0 + bi0, f3 = df2_nib4(v0.y >> 16) * sc0 + bi0;
      float4 f4 = df2_nib4(v0.z) * sc0 + bi0, f5 = df2_nib4(v0.z >> 16) * sc0 + bi0;
      float4 f6 = df2_nib4(v0.w) * sc0 + bi0, f7 = df2_nib4(v0.w >> 16) * sc0 + bi0;
      float4 g0 = df2_nib4(v1.x) * sc1 + bi1, g1 = df2_nib4(v1.x >> 16) * sc1 + bi1;
      float4 g2 = df2_nib4(v1.y) * sc1 + bi1, g3 = df2_nib4(v1.y >> 16) * sc1 + bi1;
      float4 g4 = df2_nib4(v1.z) * sc1 + bi1, g5 = df2_nib4(v1.z >> 16) * sc1 + bi1;
      float4 g6 = df2_nib4(v1.w) * sc1 + bi1, g7 = df2_nib4(v1.w >> 16) * sc1 + bi1;
      #define DF2_QKVB2_4(A, B, J) { \
        const device float *xj = x + (ulong)(t0 + J) * K + base; \
        float4 x0 = df2_ld4(xj), x1 = df2_ld4(xj + 4u), x2 = df2_ld4(xj + 8u), x3 = df2_ld4(xj + 12u); \
        float4 x4 = df2_ld4(xj + 16u), x5 = df2_ld4(xj + 20u), x6 = df2_ld4(xj + 24u), x7 = df2_ld4(xj + 28u); \
        A += dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3) + dot(f4, x4) + dot(f5, x5) + dot(f6, x6) + dot(f7, x7); \
        B += dot(g0, x0) + dot(g1, x1) + dot(g2, x2) + dot(g3, x3) + dot(g4, x4) + dot(g5, x5) + dot(g6, x6) + dot(g7, x7); \
      }
      DF2_QKVB2_4(a0, b0, 0u); DF2_QKVB2_4(a1, b1, 1u); DF2_QKVB2_4(a2, b2, 2u); DF2_QKVB2_4(a3, b3, 3u);
      #undef DF2_QKVB2_4
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2); b3 = simd_sum(b3);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M_out + m0] = a0; y[(ulong)(t0 + 1u) * M_out + m0] = a1;
      y[(ulong)(t0 + 2u) * M_out + m0] = a2; y[(ulong)(t0 + 3u) * M_out + m0] = a3;
      if (has1) {
        y[(ulong)(t0 + 0u) * M_out + m1] = b0; y[(ulong)(t0 + 1u) * M_out + m1] = b1;
        y[(ulong)(t0 + 2u) * M_out + m1] = b2; y[(ulong)(t0 + 3u) * M_out + m1] = b3;
      }
    }
    return;
  }
  if (nt == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
    for (uint q = lane; q < quads; q += 32u) {
      uint grp = q >> 1;
      float sc0 = df2_bf(sr0[grp]), bi0 = df2_bf(br0[grp]);
      float sc1 = df2_bf(sr1[grp]), bi1 = df2_bf(br1[grp]);
      uint4 v0 = w4_0[q], v1 = w4_1[q];
      uint base = q << 5;
      float4 f0 = df2_nib4(v0.x) * sc0 + bi0, f1 = df2_nib4(v0.x >> 16) * sc0 + bi0;
      float4 f2 = df2_nib4(v0.y) * sc0 + bi0, f3 = df2_nib4(v0.y >> 16) * sc0 + bi0;
      float4 f4 = df2_nib4(v0.z) * sc0 + bi0, f5 = df2_nib4(v0.z >> 16) * sc0 + bi0;
      float4 f6 = df2_nib4(v0.w) * sc0 + bi0, f7 = df2_nib4(v0.w >> 16) * sc0 + bi0;
      float4 g0 = df2_nib4(v1.x) * sc1 + bi1, g1 = df2_nib4(v1.x >> 16) * sc1 + bi1;
      float4 g2 = df2_nib4(v1.y) * sc1 + bi1, g3 = df2_nib4(v1.y >> 16) * sc1 + bi1;
      float4 g4 = df2_nib4(v1.z) * sc1 + bi1, g5 = df2_nib4(v1.z >> 16) * sc1 + bi1;
      float4 g6 = df2_nib4(v1.w) * sc1 + bi1, g7 = df2_nib4(v1.w >> 16) * sc1 + bi1;
      #define DF2_QKVB2(A, B, J) { \
        const device float *xj = x + (ulong)(t0 + J) * K + base; \
        float4 x0 = df2_ld4(xj), x1 = df2_ld4(xj + 4u), x2 = df2_ld4(xj + 8u), x3 = df2_ld4(xj + 12u); \
        float4 x4 = df2_ld4(xj + 16u), x5 = df2_ld4(xj + 20u), x6 = df2_ld4(xj + 24u), x7 = df2_ld4(xj + 28u); \
        A += dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3) + dot(f4, x4) + dot(f5, x5) + dot(f6, x6) + dot(f7, x7); \
        B += dot(g0, x0) + dot(g1, x1) + dot(g2, x2) + dot(g3, x3) + dot(g4, x4) + dot(g5, x5) + dot(g6, x6) + dot(g7, x7); \
      }
      DF2_QKVB2(a0, b0, 0u); DF2_QKVB2(a1, b1, 1u); DF2_QKVB2(a2, b2, 2u);
      #undef DF2_QKVB2
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M_out + m0] = a0; y[(ulong)(t0 + 1u) * M_out + m0] = a1; y[(ulong)(t0 + 2u) * M_out + m0] = a2;
      if (has1) { y[(ulong)(t0 + 0u) * M_out + m1] = b0; y[(ulong)(t0 + 1u) * M_out + m1] = b1; y[(ulong)(t0 + 2u) * M_out + m1] = b2; }
    }
    return;
  }
  float acc0[8], acc1[8];
  for (uint j = 0u; j < 8u; j++) { acc0[j] = 0.0f; acc1[j] = 0.0f; }
  for (uint q = lane; q < quads; q += 32u) {
    uint grp = q >> 1;
    float sc0 = df2_bf(sr0[grp]), bi0 = df2_bf(br0[grp]);
    float sc1 = df2_bf(sr1[grp]), bi1 = df2_bf(br1[grp]);
    uint4 v0 = w4_0[q], v1 = w4_1[q];
    uint base = q << 5;
    float4 f0 = df2_nib4(v0.x) * sc0 + bi0, f1 = df2_nib4(v0.x >> 16) * sc0 + bi0;
    float4 f2 = df2_nib4(v0.y) * sc0 + bi0, f3 = df2_nib4(v0.y >> 16) * sc0 + bi0;
    float4 f4 = df2_nib4(v0.z) * sc0 + bi0, f5 = df2_nib4(v0.z >> 16) * sc0 + bi0;
    float4 f6 = df2_nib4(v0.w) * sc0 + bi0, f7 = df2_nib4(v0.w >> 16) * sc0 + bi0;
    float4 g0 = df2_nib4(v1.x) * sc1 + bi1, g1 = df2_nib4(v1.x >> 16) * sc1 + bi1;
    float4 g2 = df2_nib4(v1.y) * sc1 + bi1, g3 = df2_nib4(v1.y >> 16) * sc1 + bi1;
    float4 g4 = df2_nib4(v1.z) * sc1 + bi1, g5 = df2_nib4(v1.z >> 16) * sc1 + bi1;
    float4 g6 = df2_nib4(v1.w) * sc1 + bi1, g7 = df2_nib4(v1.w >> 16) * sc1 + bi1;
    for (uint j = 0u; j < nt; j++) {
      const device float *xj = x + (ulong)(t0 + j) * K + base;
      float4 x0 = df2_ld4(xj), x1 = df2_ld4(xj + 4u), x2 = df2_ld4(xj + 8u), x3 = df2_ld4(xj + 12u);
      float4 x4 = df2_ld4(xj + 16u), x5 = df2_ld4(xj + 20u), x6 = df2_ld4(xj + 24u), x7 = df2_ld4(xj + 28u);
      acc0[j] += dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3) + dot(f4, x4) + dot(f5, x5) + dot(f6, x6) + dot(f7, x7);
      acc1[j] += dot(g0, x0) + dot(g1, x1) + dot(g2, x2) + dot(g3, x3) + dot(g4, x4) + dot(g5, x5) + dot(g6, x6) + dot(g7, x7);
    }
  }
  for (uint j = 0u; j < nt; j++) {
    float va = simd_sum(acc0[j]), vb = simd_sum(acc1[j]);
    if (lane == 0u) {
      y[(ulong)(t0 + j) * M_out + m0] = va;
      if (has1) y[(ulong)(t0 + j) * M_out + m1] = vb;
    }
  }
}

// ---- 1i. Fused Q4 Gate+Up+SwiGLU Batched GEMM (gs=64) ----
// Grid: gx = 128 * ceil(T / 8), gy = (M + 3) / 4, tg = (128, 1, 1). p = [T, M, K]
kernel void df2_q4_swiglu_f32(
  const device float *x       [[buffer(0)]],
  const device uint *gw       [[buffer(1)]],
  const device ushort *gs     [[buffer(2)]],
  const device ushort *gb     [[buffer(3)]],
  const device uint *uw       [[buffer(4)]],
  const device ushort *us     [[buffer(5)]],
  const device ushort *ub     [[buffer(6)]],
  device float *y             [[buffer(7)]],
  constant uint *p            [[buffer(30)]],
  uint2 tgid [[threadgroup_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint T = p[0], M = p[1], K = p[2];
  uint m = tgid.y * 4u + sg;
  uint t0 = tgid.x << 3;
  if (m >= M || t0 >= T) return;
  uint nt = min(8u, T - t0);
  uint words = K >> 3;
  uint quads = words >> 2;
  uint ng = K >> 6;
  const device uint4 *gw4 = (const device uint4 *)(gw + (ulong)m * words);
  const device ushort *gsr = gs + (ulong)m * ng;
  const device ushort *gbr = gb + (ulong)m * ng;
  const device uint4 *uw4 = (const device uint4 *)(uw + (ulong)m * words);
  const device ushort *usr = us + (ulong)m * ng;
  const device ushort *ubr = ub + (ulong)m * ng;

  if (nt == 3u) {
    float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f;
    float ua0 = 0.0f, ua1 = 0.0f, ua2 = 0.0f;
    for (uint q = lane; q < quads; q += 32u) {
      uint grp = q >> 1;
      float gsc = df2_bf(gsr[grp]), gbi = df2_bf(gbr[grp]);
      float usc = df2_bf(usr[grp]), ubi = df2_bf(ubr[grp]);
      uint4 gv = gw4[q], uv = uw4[q];
      uint base = q << 5;
      float4 gf0 = df2_nib4(gv.x) * gsc + gbi, gf1 = df2_nib4(gv.x >> 16) * gsc + gbi;
      float4 gf2 = df2_nib4(gv.y) * gsc + gbi, gf3 = df2_nib4(gv.y >> 16) * gsc + gbi;
      float4 gf4 = df2_nib4(gv.z) * gsc + gbi, gf5 = df2_nib4(gv.z >> 16) * gsc + gbi;
      float4 gf6 = df2_nib4(gv.w) * gsc + gbi, gf7 = df2_nib4(gv.w >> 16) * gsc + gbi;
      float4 uf0 = df2_nib4(uv.x) * usc + ubi, uf1 = df2_nib4(uv.x >> 16) * usc + ubi;
      float4 uf2 = df2_nib4(uv.y) * usc + ubi, uf3 = df2_nib4(uv.y >> 16) * usc + ubi;
      float4 uf4 = df2_nib4(uv.z) * usc + ubi, uf5 = df2_nib4(uv.z >> 16) * usc + ubi;
      float4 uf6 = df2_nib4(uv.w) * usc + ubi, uf7 = df2_nib4(uv.w >> 16) * usc + ubi;
      #define DF2_SW3(GA, UA, J) { \
        const device float *xj = x + (ulong)(t0 + J) * K + base; \
        float4 x0 = df2_ld4(xj), x1 = df2_ld4(xj + 4u), x2 = df2_ld4(xj + 8u), x3 = df2_ld4(xj + 12u); \
        float4 x4 = df2_ld4(xj + 16u), x5 = df2_ld4(xj + 20u), x6 = df2_ld4(xj + 24u), x7 = df2_ld4(xj + 28u); \
        GA += dot(gf0, x0) + dot(gf1, x1) + dot(gf2, x2) + dot(gf3, x3) + dot(gf4, x4) + dot(gf5, x5) + dot(gf6, x6) + dot(gf7, x7); \
        UA += dot(uf0, x0) + dot(uf1, x1) + dot(uf2, x2) + dot(uf3, x3) + dot(uf4, x4) + dot(uf5, x5) + dot(uf6, x6) + dot(uf7, x7); \
      }
      DF2_SW3(ga0, ua0, 0u); DF2_SW3(ga1, ua1, 1u); DF2_SW3(ga2, ua2, 2u);
      #undef DF2_SW3
    }
    ga0 = simd_sum(ga0); ua0 = simd_sum(ua0);
    ga1 = simd_sum(ga1); ua1 = simd_sum(ua1);
    ga2 = simd_sum(ga2); ua2 = simd_sum(ua2);
    if (lane == 0u) {
      y[(ulong)(t0 + 0u) * M + m] = (ga0 / (1.0f + exp(-ga0))) * ua0;
      y[(ulong)(t0 + 1u) * M + m] = (ga1 / (1.0f + exp(-ga1))) * ua1;
      y[(ulong)(t0 + 2u) * M + m] = (ga2 / (1.0f + exp(-ga2))) * ua2;
    }
    return;
  }

  float ga[8], ua[8];
  for (uint j = 0u; j < 8u; j++) { ga[j] = 0.0f; ua[j] = 0.0f; }

  for (uint q = lane; q < quads; q += 32u) {
    uint grp = q >> 1;
    float gsc = df2_bf(gsr[grp]), gbi = df2_bf(gbr[grp]);
    float usc = df2_bf(usr[grp]), ubi = df2_bf(ubr[grp]);
    uint4 gv = gw4[q];
    uint4 uv = uw4[q];
    uint base = q << 5;
    float4 gf0 = float4(float(gv.x & 15u), float((gv.x >> 4) & 15u), float((gv.x >> 8) & 15u), float((gv.x >> 12) & 15u));
    float4 gf1 = float4(float((gv.x >> 16) & 15u), float((gv.x >> 20) & 15u), float((gv.x >> 24) & 15u), float(gv.x >> 28));
    float4 gf2 = float4(float(gv.y & 15u), float((gv.y >> 4) & 15u), float((gv.y >> 8) & 15u), float((gv.y >> 12) & 15u));
    float4 gf3 = float4(float((gv.y >> 16) & 15u), float((gv.y >> 20) & 15u), float((gv.y >> 24) & 15u), float(gv.y >> 28));
    float4 gf4 = float4(float(gv.z & 15u), float((gv.z >> 4) & 15u), float((gv.z >> 8) & 15u), float((gv.z >> 12) & 15u));
    float4 gf5 = float4(float((gv.z >> 16) & 15u), float((gv.z >> 20) & 15u), float((gv.z >> 24) & 15u), float(gv.z >> 28));
    float4 gf6 = float4(float(gv.w & 15u), float((gv.w >> 4) & 15u), float((gv.w >> 8) & 15u), float((gv.w >> 12) & 15u));
    float4 gf7 = float4(float((gv.w >> 16) & 15u), float((gv.w >> 20) & 15u), float((gv.w >> 24) & 15u), float(gv.w >> 28));

    float4 uf0 = float4(float(uv.x & 15u), float((uv.x >> 4) & 15u), float((uv.x >> 8) & 15u), float((uv.x >> 12) & 15u));
    float4 uf1 = float4(float((uv.x >> 16) & 15u), float((uv.x >> 20) & 15u), float((uv.x >> 24) & 15u), float(uv.x >> 28));
    float4 uf2 = float4(float(uv.y & 15u), float((uv.y >> 4) & 15u), float((uv.y >> 8) & 15u), float((uv.y >> 12) & 15u));
    float4 uf3 = float4(float((uv.y >> 16) & 15u), float((uv.y >> 20) & 15u), float((uv.y >> 24) & 15u), float(uv.y >> 28));
    float4 uf4 = float4(float(uv.z & 15u), float((uv.z >> 4) & 15u), float((uv.z >> 8) & 15u), float((uv.z >> 12) & 15u));
    float4 uf5 = float4(float((uv.z >> 16) & 15u), float((uv.z >> 20) & 15u), float((uv.z >> 24) & 15u), float(uv.z >> 28));
    float4 uf6 = float4(float(uv.w & 15u), float((uv.w >> 4) & 15u), float((uv.w >> 8) & 15u), float((uv.w >> 12) & 15u));
    float4 uf7 = float4(float((uv.w >> 16) & 15u), float((uv.w >> 20) & 15u), float((uv.w >> 24) & 15u), float(uv.w >> 28));

    for (uint j = 0u; j < nt; j++) {
      const device float *xj = x + (ulong)(t0 + j) * K + base;
      float4 x0 = df2_ld4(xj),       x1 = df2_ld4(xj + 4u),  x2 = df2_ld4(xj + 8u),  x3 = df2_ld4(xj + 12u);
      float4 x4 = df2_ld4(xj + 16u), x5 = df2_ld4(xj + 20u), x6 = df2_ld4(xj + 24u), x7 = df2_ld4(xj + 28u);
      float4 sx4 = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
      float sx = sx4.x + sx4.y + sx4.z + sx4.w;
      float gwx = dot(gf0, x0) + dot(gf1, x1) + dot(gf2, x2) + dot(gf3, x3) +
                  dot(gf4, x4) + dot(gf5, x5) + dot(gf6, x6) + dot(gf7, x7);
      float uwx = dot(uf0, x0) + dot(uf1, x1) + dot(uf2, x2) + dot(uf3, x3) +
                  dot(uf4, x4) + dot(uf5, x5) + dot(uf6, x6) + dot(uf7, x7);
      ga[j] += gwx * gsc + sx * gbi;
      ua[j] += uwx * usc + sx * ubi;
    }
  }
  for (uint j = 0u; j < nt; j++) {
    float g = simd_sum(ga[j]);
    float u = simd_sum(ua[j]);
    if (lane == 0u) {
      y[(ulong)(t0 + j) * M + m] = (g / (1.0f + exp(-g))) * u;
    }
  }
}

// ---- 1j. 2-row/SG Fused Q4 Gate+Up+SwiGLU Batched GEMM for T=2,3 (gs=64) ----
// Halves x memory reads and TG count (8 rows/TG). Grid: gx = 128, gy = (M + 7) / 8, tg = (128, 1, 1).
kernel void df2_q4_swiglu_f32_b2(
  const device float *x       [[buffer(0)]],
  const device uint *gw       [[buffer(1)]],
  const device ushort *gs     [[buffer(2)]],
  const device ushort *gb     [[buffer(3)]],
  const device uint *uw       [[buffer(4)]],
  const device ushort *us     [[buffer(5)]],
  const device ushort *ub     [[buffer(6)]],
  device float *y             [[buffer(7)]],
  constant uint *p            [[buffer(30)]],
  uint2 tgid [[threadgroup_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint T = p[0], M = p[1], K = p[2];
  uint m0 = tgid.y * 8u + sg * 2u;
  if (m0 >= M) return;
  uint m1 = min(m0 + 1u, M - 1u);
  bool has1 = (m0 + 1u) < M;
  uint words = K >> 3;
  uint quads = words >> 2;
  uint ng = K >> 6;
  const device uint4 *gw0 = (const device uint4 *)(gw + (ulong)m0 * words);
  const device uint4 *gw1 = (const device uint4 *)(gw + (ulong)m1 * words);
  const device ushort *gs0 = gs + (ulong)m0 * ng, *gb0 = gb + (ulong)m0 * ng;
  const device ushort *gs1 = gs + (ulong)m1 * ng, *gb1 = gb + (ulong)m1 * ng;
  const device uint4 *uw0 = (const device uint4 *)(uw + (ulong)m0 * words);
  const device uint4 *uw1 = (const device uint4 *)(uw + (ulong)m1 * words);
  const device ushort *us0 = us + (ulong)m0 * ng, *ub0 = ub + (ulong)m0 * ng;
  const device ushort *us1 = us + (ulong)m1 * ng, *ub1 = ub + (ulong)m1 * ng;

  float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g03 = 0.0f;
  float u00 = 0.0f, u01 = 0.0f, u02 = 0.0f, u03 = 0.0f;
  float g10 = 0.0f, g11 = 0.0f, g12 = 0.0f, g13 = 0.0f;
  float u10 = 0.0f, u11 = 0.0f, u12 = 0.0f, u13 = 0.0f;

  for (uint q = lane; q < quads; q += 32u) {
    uint grp = q >> 1;
    uint base = q << 5;
    float gsc0 = df2_bf(gs0[grp]), gbi0 = df2_bf(gb0[grp]);
    float usc0 = df2_bf(us0[grp]), ubi0 = df2_bf(ub0[grp]);
    float gsc1 = df2_bf(gs1[grp]), gbi1 = df2_bf(gb1[grp]);
    float usc1 = df2_bf(us1[grp]), ubi1 = df2_bf(ub1[grp]);
    uint4 gv0 = gw0[q], uv0 = uw0[q], gv1 = gw1[q], uv1 = uw1[q];

    const device float *xa = x + base;
    const device float *xb = x + K + base;
    const device float *xc = (T > 2u) ? (x + 2ul * K + base) : xa;
    const device float *xd = (T > 3u) ? (x + 3ul * K + base) : xa;

    #define DF2_SWB2_W(COMP, OFF) { \
      float4 xa0 = df2_ld4(xa + OFF), xa1 = df2_ld4(xa + OFF + 4u); \
      float4 xb0 = df2_ld4(xb + OFF), xb1 = df2_ld4(xb + OFF + 4u); \
      float4 g0l = df2_nib4(gv0.COMP) * gsc0 + gbi0, g0h = df2_nib4(gv0.COMP >> 16) * gsc0 + gbi0; \
      float4 u0l = df2_nib4(uv0.COMP) * usc0 + ubi0, u0h = df2_nib4(uv0.COMP >> 16) * usc0 + ubi0; \
      float4 g1l = df2_nib4(gv1.COMP) * gsc1 + gbi1, g1h = df2_nib4(gv1.COMP >> 16) * gsc1 + gbi1; \
      float4 u1l = df2_nib4(uv1.COMP) * usc1 + ubi1, u1h = df2_nib4(uv1.COMP >> 16) * usc1 + ubi1; \
      g00 += dot(g0l, xa0) + dot(g0h, xa1); u00 += dot(u0l, xa0) + dot(u0h, xa1); \
      g10 += dot(g1l, xa0) + dot(g1h, xa1); u10 += dot(u1l, xa0) + dot(u1h, xa1); \
      g01 += dot(g0l, xb0) + dot(g0h, xb1); u01 += dot(u0l, xb0) + dot(u0h, xb1); \
      g11 += dot(g1l, xb0) + dot(g1h, xb1); u11 += dot(u1l, xb0) + dot(u1h, xb1); \
      if (T > 2u) { \
        float4 xc0 = df2_ld4(xc + OFF), xc1 = df2_ld4(xc + OFF + 4u); \
        g02 += dot(g0l, xc0) + dot(g0h, xc1); u02 += dot(u0l, xc0) + dot(u0h, xc1); \
        g12 += dot(g1l, xc0) + dot(g1h, xc1); u12 += dot(u1l, xc0) + dot(u1h, xc1); \
      } \
      if (T > 3u) { \
        float4 xd0 = df2_ld4(xd + OFF), xd1 = df2_ld4(xd + OFF + 4u); \
        g03 += dot(g0l, xd0) + dot(g0h, xd1); u03 += dot(u0l, xd0) + dot(u0h, xd1); \
        g13 += dot(g1l, xd0) + dot(g1h, xd1); u13 += dot(u1l, xd0) + dot(u1h, xd1); \
      } \
    }
    DF2_SWB2_W(x, 0u); DF2_SWB2_W(y, 8u); DF2_SWB2_W(z, 16u); DF2_SWB2_W(w, 24u);
    #undef DF2_SWB2_W
  }
  g00 = simd_sum(g00); u00 = simd_sum(u00); g10 = simd_sum(g10); u10 = simd_sum(u10);
  g01 = simd_sum(g01); u01 = simd_sum(u01); g11 = simd_sum(g11); u11 = simd_sum(u11);
  if (T > 2u) {
    g02 = simd_sum(g02); u02 = simd_sum(u02); g12 = simd_sum(g12); u12 = simd_sum(u12);
  }
  if (T > 3u) {
    g03 = simd_sum(g03); u03 = simd_sum(u03); g13 = simd_sum(g13); u13 = simd_sum(u13);
  }
  if (lane == 0u) {
    y[m0] = (g00 / (1.0f + exp(-g00))) * u00;
    y[(ulong)M + m0] = (g01 / (1.0f + exp(-g01))) * u01;
    if (T > 2u) y[2ul * M + m0] = (g02 / (1.0f + exp(-g02))) * u02;
    if (T > 3u) y[3ul * M + m0] = (g03 / (1.0f + exp(-g03))) * u03;
    if (has1) {
      y[m1] = (g10 / (1.0f + exp(-g10))) * u10;
      y[(ulong)M + m1] = (g11 / (1.0f + exp(-g11))) * u11;
      if (T > 2u) y[2ul * M + m1] = (g12 / (1.0f + exp(-g12))) * u12;
      if (T > 3u) y[3ul * M + m1] = (g13 / (1.0f + exp(-g13))) * u13;
    }
  }
}

// ---- 2. Standard RMSNorm (use_gemma_norm = false: y = x * inv_rms * w) ----
// Grid: gx = 256, gy = T, tg = (256, 1, 1)
// params: [T, H, eps_bits]
kernel void df2_rms_norm(
  const device float *x       [[buffer(0)]],
  const device ushort *w      [[buffer(1)]],
  device float *y             [[buffer(2)]],
  constant uint *p            [[buffer(30)]],
  uint2 tid2 [[thread_position_in_threadgroup]],
  uint2 tgid [[threadgroup_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint T = p[0], H = p[1];
  float eps = as_type<float>(p[2]);
  uint tid = tid2.x;
  uint row = tgid.y;
  if (row >= T) return;
  const device float4 *xr = (const device float4 *)(x + (ulong)row * H);
  const device ushort4 *wr = (const device ushort4 *)w;
  device float4 *yr = (device float4 *)(y + (ulong)row * H);
  uint h4 = H >> 2;

  float ss = 0.0f;
  for (uint i = tid; i < h4; i += 256u) {
    float4 v = xr[i];
    ss += dot(v, v);
  }
  ss = simd_sum(ss);
  threadgroup float sm[8];
  if (lane == 0u) sm[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float tot = (lane < 8u) ? sm[lane] : 0.0f;
    tot = simd_sum(tot);
    if (lane == 0u) sm[0] = rsqrt(tot / float(H) + eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = sm[0];
  for (uint i = tid; i < h4; i += 256u) {
    yr[i] = xr[i] * inv * df2_bf4(wr[i]);
  }
}

// ---- 3. Dynamic 2-tap group-16 causal pre-convolution ----
// out[t, c] = (base[0, c] + dyn[t, g]) * x[t, c] + (t > 0 ? (base[1, c] + dyn[t, G + g]) * x[t-1, c] : 0)
// Grid: gx = T * H, gy = 1
// params: [T, H, conv_group]
kernel void df2_dyn_conv2_pre(
  const device float *x       [[buffer(0)]],
  const device float *dyn     [[buffer(1)]],
  const device ushort *base_k [[buffer(2)]],
  device float *out           [[buffer(3)]],
  constant uint *p            [[buffer(30)]],
  uint gid [[thread_position_in_grid]]
) {
  uint T = p[0], H = p[1], grp = p[2];
  if (gid >= T * H) return;
  uint t = gid / H;
  uint c = gid - t * H;
  uint G = H / grp;
  uint g = c / grp;
  const device float *dr = dyn + (ulong)t * (4u * G);
  float acc = (df2_bf(base_k[c]) + dr[g]) * x[gid];
  if (t > 0u) {
    acc += (df2_bf(base_k[H + c]) + dr[G + g]) * x[gid - H];
  }
  out[gid] = acc;
}

// ---- 4. Dynamic 2-tap group-16 causal post-convolution + residual add ----
// x[t, c] += (base[2, c] + dyn[t, 2G + g]) * tmp[t, c] + (t > 0 ? (base[3, c] + dyn[t, 3G + g]) * tmp[t-1, c] : 0)
// Grid: gx = T * H, gy = 1
// params: [T, H, conv_group]
kernel void df2_dyn_conv2_post_add(
  const device float *tmp     [[buffer(0)]],
  const device float *dyn     [[buffer(1)]],
  const device ushort *base_k [[buffer(2)]],
  device float *x             [[buffer(3)]],
  constant uint *p            [[buffer(30)]],
  uint gid [[thread_position_in_grid]]
) {
  uint T = p[0], H = p[1], grp = p[2];
  if (gid >= T * H) return;
  uint t = gid / H;
  uint c = gid - t * H;
  uint G = H / grp;
  uint g = c / grp;
  const device float *dr = dyn + (ulong)t * (4u * G);
  float acc = (df2_bf(base_k[2u * H + c]) + dr[2u * G + g]) * tmp[gid];
  if (t > 0u) {
    acc += (df2_bf(base_k[3u * H + c]) + dr[3u * G + g]) * tmp[gid - H];
  }
  x[gid] += acc;
}

// ---- 4b. Dynamic 4-tap group-16 causal pre-convolution ----
// out[t, c] = sum_{k=0..min(3,t)} (base[0, k, c] + dyn[t, k*G + g]) * x[t-k, c]
// Grid: gx = T * H, gy = 1
// params: [T, H, conv_group]
kernel void df2_dyn_conv4_pre(
  const device float *x       [[buffer(0)]],
  const device float *dyn     [[buffer(1)]],
  const device ushort *base_k [[buffer(2)]],
  device float *out           [[buffer(3)]],
  constant uint *p            [[buffer(30)]],
  uint gid [[thread_position_in_grid]]
) {
  uint T = p[0], H = p[1], grp = p[2];
  if (gid >= T * H) return;
  uint t = gid / H;
  uint c = gid - t * H;
  uint G = H / grp;
  uint g = c / grp;
  const device float *dr = dyn + (ulong)t * (8u * G);
  float acc = 0.0f;
  uint kmax = min(t, 3u);
  for (uint k = 0u; k <= kmax; ++k) {
    acc += (df2_bf(base_k[k * H + c]) + dr[k * G + g]) * x[gid - k * H];
  }
  out[gid] = acc;
}

// ---- 4c. Dynamic 4-tap group-16 causal post-convolution + residual add ----
// x[t, c] += sum_{k=0..min(3,t)} (base[1, k, c] + dyn[t, (4+k)*G + g]) * tmp[t-k, c]
// Grid: gx = T * H, gy = 1
// params: [T, H, conv_group]
kernel void df2_dyn_conv4_post_add(
  const device float *tmp     [[buffer(0)]],
  const device float *dyn     [[buffer(1)]],
  const device ushort *base_k [[buffer(2)]],
  device float *x             [[buffer(3)]],
  constant uint *p            [[buffer(30)]],
  uint gid [[thread_position_in_grid]]
) {
  uint T = p[0], H = p[1], grp = p[2];
  if (gid >= T * H) return;
  uint t = gid / H;
  uint c = gid - t * H;
  uint G = H / grp;
  uint g = c / grp;
  const device float *dr = dyn + (ulong)t * (8u * G);
  float acc = 0.0f;
  uint kmax = min(t, 3u);
  for (uint k = 0u; k <= kmax; ++k) {
    acc += (df2_bf(base_k[(4u + k) * H + c]) + dr[(4u + k) * G + g]) * tmp[gid - k * H];
  }
  x[gid] += acc;
}

// ---- 4d. Fused dynamic 4-tap post-conv + residual add + RMSNorm ----
// Eliminates 9 dispatches + 9 wave-drain barriers per 5-layer DFlash-2 draft pass!
// Grid: gx = 256, gy = T, tg = (256, 1, 1). params: [T, H, conv_group, eps_bits]
kernel void df2_dyn_conv4_post_add_rms(
  const device float *tmp     [[buffer(0)]],
  const device float *dyn     [[buffer(1)]],
  const device ushort *base_k [[buffer(2)]],
  device float *x             [[buffer(3)]],
  const device ushort *nw     [[buffer(4)]],
  device float *xn            [[buffer(5)]],
  constant uint *p            [[buffer(30)]],
  uint2 tgid [[threadgroup_position_in_grid]],
  uint tid [[thread_index_in_threadgroup]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint T = p[0], H = p[1], grp = p[2];
  float eps = as_type<float>(p[3]);
  uint t = tgid.y;
  if (t >= T) return;
  uint G = H / grp;
  const device float *dr = dyn + (ulong)t * (8u * G);
  uint kmax = min(t, 3u);
  ulong row_off = (ulong)t * H;

  float ss = 0.0f;
  for (uint c = tid; c < H; c += 256u) {
    uint g = c / grp;
    float acc = 0.0f;
    for (uint k = 0u; k <= kmax; ++k) {
      acc += (df2_bf(base_k[(4u + k) * H + c]) + dr[(4u + k) * G + g]) * tmp[row_off - (ulong)k * H + c];
    }
    float v = x[row_off + c] + acc;
    x[row_off + c] = v;
    ss += v * v;
  }
  ss = simd_sum(ss);
  threadgroup float sh[8];
  if (lane == 0u) sh[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = (lane < 8u) ? sh[lane] : 0.0f;
  tot = simd_sum(tot);
  float inv = rsqrt(tot / float(H) + eps);
  for (uint c = tid; c < H; c += 256u) {
    xn[row_off + c] = x[row_off + c] * inv * df2_bf(nw[c]);
  }
}

// ---- 5. Per-head RMSNorm + full-dim NeoX RoPE + FP16 Ring KV Store ----
// When nq > 0: normalizes & RoPEs q[T, nq, hd] in-place AND k[T, nkv, hd] -> k_ring, v -> v_ring.
// When nq == 0 (context commit): only writes k_ring and v_ring (q & q_norm unused, pass dummy).
// Grid: gx = 32 * (nq + nkv), gy = T, tg = (32, 1, 1)
// params: [T, nq, nkv, hd, pos0, cap, eps_bits, theta_bits]
kernel void df2_qk_norm_rope_ring(
  device float *q             [[buffer(0)]],
  const device float *k       [[buffer(1)]],
  const device float *v       [[buffer(2)]],
  const device ushort *q_norm [[buffer(3)]],
  const device ushort *k_norm [[buffer(4)]],
  device half *k_ring         [[buffer(5)]],
  device half *v_ring         [[buffer(6)]],
  constant uint *p            [[buffer(30)]],
  uint2 gid [[thread_position_in_grid]]
) {
  uint T = p[0], nq = p[1], nkv = p[2], hd = p[3];
  uint pos0 = p[4], cap = p[5];
  float eps = as_type<float>(p[6]);
  float theta = as_type<float>(p[7]);
  uint t = gid.y;
  uint h = gid.x >> 5;
  uint lane = gid.x & 31u;
  if (t >= T || h >= nq + nkv) return;

  uint pos = pos0 + t;
  uint half_hd = hd >> 1;

  if (h < nq) {
    // Q head: RMSNorm + NeoX RoPE in-place (hd = 128 => 4 elems/lane, pair = (d, d+64))
    device float *qh = q + ((ulong)t * nq + h) * hd;
    float ss = 0.0f;
    for (uint d = lane; d < hd; d += 32u) {
      float val = qh[d];
      ss += val * val;
    }
    float inv = rsqrt(simd_sum(ss) / float(hd) + eps);
    for (uint d = lane; d < half_hd; d += 32u) {
      float x0 = qh[d] * inv * df2_bf(q_norm[d]);
      float x1 = qh[d + half_hd] * inv * df2_bf(q_norm[d + half_hd]);
      float cs = 1.0f, sn = 0.0f;
      if (theta > 0.0f) {
        float freq = pow(theta, -float(2u * d) / float(hd));
        float ang = float(pos) * freq;
        cs = cos(ang); sn = sin(ang);
      }
      qh[d] = x0 * cs - x1 * sn;
      qh[d + half_hd] = x1 * cs + x0 * sn;
    }
  } else {
    // K & V head -> ring slot (pos % cap)
    uint kh = h - nq;
    uint slot = pos % cap;
    const device float *ks = k + ((ulong)t * nkv + kh) * hd;
    const device float *vs = v + ((ulong)t * nkv + kh) * hd;
    device half *kd = k_ring + ((ulong)slot * nkv + kh) * hd;
    device half *vd = v_ring + ((ulong)slot * nkv + kh) * hd;

    float ss = 0.0f;
    for (uint d = lane; d < hd; d += 32u) {
      float val = ks[d];
      ss += val * val;
    }
    float inv = rsqrt(simd_sum(ss) / float(hd) + eps);
    for (uint d = lane; d < half_hd; d += 32u) {
      float x0 = ks[d] * inv * df2_bf(k_norm[d]);
      float x1 = ks[d + half_hd] * inv * df2_bf(k_norm[d + half_hd]);
      float cs = 1.0f, sn = 0.0f;
      if (theta > 0.0f) {
        float freq = pow(theta, -float(2u * d) / float(hd));
        float ang = float(pos) * freq;
        cs = cos(ang); sn = sin(ang);
      }
      kd[d] = half(x0 * cs - x1 * sn);
      kd[d + half_hd] = half(x1 * cs + x0 * sn);
      vd[d] = half(vs[d]);
      vd[d + half_hd] = half(vs[d + half_hd]);
    }
  }
}

// ---- 6. Sliding-Window Causal GQA Attention over Ring KV Cache ----
// Online FlashAttention in FP32 registers (1 simdgroup per (t, h), hd = 128 => 4 elems/lane).
// Grid: gx = 32 * nq, gy = B, tg = (32, 1, 1)
// params: [B, nq, nkv, hd, pos0, min_pos, window, cap, is_causal]
kernel void df2_gqa_ring_attn(
  const device float *q       [[buffer(0)]],
  const device half *k_ring   [[buffer(1)]],
  const device half *v_ring   [[buffer(2)]],
  device float *out           [[buffer(3)]],
  constant uint *p            [[buffer(30)]],
  uint2 gid [[thread_position_in_grid]]
) {
  uint B = p[0], nq = p[1], nkv = p[2], hd = p[3];
  uint pos0 = p[4], min_pos = p[5], window = p[6], cap = p[7], is_causal = p[8];
  uint t = gid.y;
  uint h = gid.x >> 5;
  uint lane = gid.x & 31u;
  if (t >= B || h >= nq) return;

  uint kvh = h / (nq / nkv);
  uint qpos = pos0 + t;
  uint p_hi = is_causal != 0u ? qpos : (pos0 + B - 1u);
  uint p_lo = (qpos + 1u > window) ? (qpos + 1u - window) : 0u;
  if (p_lo < min_pos) p_lo = min_pos;

  const device float *qh = q + ((ulong)t * nq + h) * hd;
  float scale = rsqrt(float(hd));

  // hd = 128 => 4 elements per lane (lane, lane+32, lane+64, lane+96)
  float q0 = qh[lane] * scale;
  float q1 = qh[lane + 32u] * scale;
  float q2 = qh[lane + 64u] * scale;
  float q3 = qh[lane + 96u] * scale;

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m = -INFINITY;
  float l = 0.0f;

  for (uint kp = p_lo; kp <= p_hi; kp++) {
    uint slot = kp % cap;
    ulong base = ((ulong)slot * nkv + kvh) * hd;
    const device half *kh = k_ring + base;
    const device half *vh = v_ring + base;

    float dot_part = q0 * float(kh[lane])
                   + q1 * float(kh[lane + 32u])
                   + q2 * float(kh[lane + 64u])
                   + q3 * float(kh[lane + 96u]);
    float s = simd_sum(dot_part);
    float m_new = max(m, s);
    float alpha = (m > -INFINITY) ? exp(m - m_new) : 0.0f;
    float w = exp(s - m_new);
    o0 = o0 * alpha + w * float(vh[lane]);
    o1 = o1 * alpha + w * float(vh[lane + 32u]);
    o2 = o2 * alpha + w * float(vh[lane + 64u]);
    o3 = o3 * alpha + w * float(vh[lane + 96u]);
    l = l * alpha + w;
    m = m_new;
  }

  float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  device float *oh = out + ((ulong)t * nq + h) * hd;
  oh[lane] = o0 * inv_l;
  oh[lane + 32u] = o1 * inv_l;
  oh[lane + 64u] = o2 * inv_l;
  oh[lane + 96u] = o3 * inv_l;
}

// ---- 6b. Split-K FlashDecoding Sliding-Window GQA Attention over Ring KV Cache ----
// Splits [p_lo .. p_hi] across S=8 warps per (t, h) so 2048-token sliding windows saturate M5 Ultra!
// part layout per ((t * nq + h) * S + sp): [m, l, o[0..127]] => stride = 130 floats.
// Grid: gx = 32 * nq, gy = B * S, tg = (32, 1, 1)
// params: [B, nq, nkv, hd, pos0, min_pos, window, cap, is_causal, S]
kernel void df2_gqa_ring_split(
  const device float *q       [[buffer(0)]],
  const device half *k_ring   [[buffer(1)]],
  const device half *v_ring   [[buffer(2)]],
  device float *part          [[buffer(3)]],
  constant uint *p            [[buffer(30)]],
  uint2 gid [[thread_position_in_grid]]
) {
  uint B = p[0], nq = p[1], nkv = p[2], hd = p[3];
  uint pos0 = p[4], min_pos = p[5], window = p[6], cap = p[7], is_causal = p[8], S = p[9];
  uint t = gid.y / S;
  uint sp = gid.y - t * S;
  uint h = gid.x >> 5;
  uint lane = gid.x & 31u;
  if (t >= B || h >= nq || sp >= S) return;

  uint kvh = h / (nq / nkv);
  uint qpos = pos0 + t;
  uint p_hi = is_causal != 0u ? qpos : (pos0 + B - 1u);
  uint p_lo = (qpos + 1u > window) ? (qpos + 1u - window) : 0u;
  if (p_lo < min_pos) p_lo = min_pos;

  uint total = (p_hi >= p_lo) ? (p_hi - p_lo + 1u) : 0u;
  uint chunk = (total + S - 1u) / S;
  uint s_lo = p_lo + sp * chunk;
  uint s_hi = min(p_hi + 1u, s_lo + chunk);

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m = -INFINITY;
  float l = 0.0f;

  if (s_lo < s_hi) {
    const device float *qh = q + ((ulong)t * nq + h) * hd;
    float scale = rsqrt(float(hd));
    float q0 = qh[lane] * scale;
    float q1 = qh[lane + 32u] * scale;
    float q2 = qh[lane + 64u] * scale;
    float q3 = qh[lane + 96u] * scale;

    for (uint kp = s_lo; kp < s_hi; kp++) {
      uint slot = kp % cap;
      ulong base = ((ulong)slot * nkv + kvh) * hd;
      const device half *kh = k_ring + base;
      const device half *vh = v_ring + base;

      float dot_part = q0 * float(kh[lane])
                     + q1 * float(kh[lane + 32u])
                     + q2 * float(kh[lane + 64u])
                     + q3 * float(kh[lane + 96u]);
      float s = simd_sum(dot_part);
      float m_new = max(m, s);
      float alpha = (m > -INFINITY) ? exp(m - m_new) : 0.0f;
      float w = exp(s - m_new);
      o0 = o0 * alpha + w * float(vh[lane]);
      o1 = o1 * alpha + w * float(vh[lane + 32u]);
      o2 = o2 * alpha + w * float(vh[lane + 64u]);
      o3 = o3 * alpha + w * float(vh[lane + 96u]);
      l = l * alpha + w;
      m = m_new;
    }
  }

  ulong slot_out = ((ulong)(t * nq + h) * S + sp) * (hd + 2u);
  device float *dst = part + slot_out;
  if (lane == 0u) {
    dst[0] = m;
    dst[1] = l;
  }
  dst[2u + lane] = o0;
  dst[2u + lane + 32u] = o1;
  dst[2u + lane + 64u] = o2;
  dst[2u + lane + 96u] = o3;
}

// Merge S splits with exact online log-sum-exp into out[B, nq, hd].
// Grid: gx = 32 * nq, gy = B, tg = (32, 1, 1). params: [B, nq, hd, S]
kernel void df2_gqa_ring_merge(
  const device float *part    [[buffer(0)]],
  device float *out           [[buffer(1)]],
  constant uint *p            [[buffer(30)]],
  uint2 gid [[thread_position_in_grid]]
) {
  uint B = p[0], nq = p[1], hd = p[2], S = p[3];
  uint t = gid.y;
  uint h = gid.x >> 5;
  uint lane = gid.x & 31u;
  if (t >= B || h >= nq) return;

  ulong base = (ulong)(t * nq + h) * S * (hd + 2u);
  float m_max = -INFINITY;
  for (uint sp = 0u; sp < S; sp++) {
    m_max = max(m_max, part[base + (ulong)sp * (hd + 2u)]);
  }
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float l_tot = 0.0f;
  if (isfinite(m_max)) {
    for (uint sp = 0u; sp < S; sp++) {
      const device float *src = part + base + (ulong)sp * (hd + 2u);
      float ms = src[0];
      float ls = src[1];
      if (isfinite(ms) && ls > 0.0f) {
        float w = exp(ms - m_max);
        l_tot += ls * w;
        o0 += src[2u + lane] * w;
        o1 += src[2u + lane + 32u] * w;
        o2 += src[2u + lane + 64u] * w;
        o3 += src[2u + lane + 96u] * w;
      }
    }
  }
  float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  device float *oh = out + ((ulong)t * nq + h) * hd;
  oh[lane] = o0 * inv_l;
  oh[lane + 32u] = o1 * inv_l;
  oh[lane + 64u] = o2 * inv_l;
  oh[lane + 96u] = o3 * inv_l;
}

// ---- 7. SwiGLU: out[i] = silu(gate[i]) * up[i] ----
// Grid: gx = N, gy = 1
kernel void df2_swiglu(
  const device float *gate    [[buffer(0)]],
  const device float *up      [[buffer(1)]],
  device float *out           [[buffer(2)]],
  constant uint *p            [[buffer(30)]],
  uint gid [[thread_position_in_grid]]
) {
  uint N = p[0];
  if (gid >= N) return;
  float g = gate[gid];
  out[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

// ---- 8. Copy target layer's mixed [T, H] into taps [T, n_taps * H] at tap_idx ----
// Grid: gx = T * H, gy = 1
// params: [T, H, n_taps, tap_idx]
kernel void df2_copy_tap(
  const device float *mixed   [[buffer(0)]],
  device float *taps          [[buffer(1)]],
  constant uint *p            [[buffer(30)]],
  uint gid [[thread_position_in_grid]]
) {
  uint T = p[0], H = p[1], n_taps = p[2], tap_idx = p[3];
  if (gid >= T * H) return;
  uint t = gid / H;
  uint c = gid - t * H;
  taps[((ulong)t * n_taps + tap_idx) * H + c] = mixed[gid];
}

// ---- 9. Gather anchor (row 0) + mask (rows 1..B-1) from target Q8/Q4/BF16 embed_tokens ----
// Grid: gx = H, gy = B
// params: [B, H, anchor_id, mask_id, gs, bits]  (bits: 8, 4, or 16 for BF16)
kernel void df2_embed_block(
  const device uint *w        [[buffer(0)]],
  const device ushort *s      [[buffer(1)]],
  const device ushort *b      [[buffer(2)]],
  device float *out           [[buffer(3)]],
  constant uint *p            [[buffer(30)]],
  uint2 gid [[thread_position_in_grid]]
) {
  uint B = p[0], H = p[1], anchor_id = p[2], mask_id = p[3], gs = p[4], bits = p[5];
  uint c = gid.x;
  uint t = gid.y;
  if (c >= H || t >= B) return;
  uint tok = (t == 0u) ? anchor_id : mask_id;
  float val = 0.0f;
  if (bits == 16u) {
    const device ushort *wb = (const device ushort *)w;
    val = df2_bf(wb[(ulong)tok * H + c]);
  } else if (bits == 8u) {
    const device uchar *wu = (const device uchar *)w;
    uint g = c / gs;
    ulong gidx = (ulong)tok * (H / gs) + g;
    val = float(wu[(ulong)tok * H + c]) * df2_bf(s[gidx]) + df2_bf(b[gidx]);
  } else if (bits == 4u) {
    uint g = c / gs;
    ulong gidx = (ulong)tok * (H / gs) + g;
    uint word = w[(ulong)tok * (H >> 3) + (c >> 3)];
    uint nib = (word >> ((c & 7u) << 2)) & 15u;
    val = float(nib) * df2_bf(s[gidx]) + df2_bf(b[gidx]);
  }
  out[(ulong)t * H + c] = val;
}

// ---- 10a. Batched lm_head (Q8, Q4, or BF16) over shortlisted (or full) rows for D1 <= 7 draft positions ----
// Reads each lm_head weight row ONCE across all D1 draft positions!
// Output: logits[D1, n_rows]
// Grid: gx = 32 * n_rows, gy = 1, tg = (32, 1, 1)
// params: [D1, n_rows, H, gs, bits, use_list]
kernel void df2_head_mm(
  const device float *x         [[buffer(0)]],
  const device uint *w          [[buffer(1)]],
  const device ushort *s        [[buffer(2)]],
  const device ushort *b        [[buffer(3)]],
  const device uint *shortlist  [[buffer(4)]],
  device float *logits          [[buffer(5)]],
  constant uint *p              [[buffer(30)]],
  uint gid [[thread_position_in_grid]]
) {
  uint D1 = p[0], n_rows = p[1], H = p[2], gs = p[3], bits = p[4], use_list = p[5];
  if (D1 > 15u) D1 = 15u;
  uint r = gid >> 5;
  uint lane = gid & 31u;
  if (r >= n_rows) return;
  uint vrow = use_list != 0u ? shortlist[r] : r;

  float acc[15];
  for (uint j = 0; j < 15u; j++) acc[j] = 0.0f;

  if (bits == 8u) {
    uint words = H >> 2;
    uint quads = words >> 2;
    uint ng = H / gs;
    const device uint4 *w4 = (const device uint4 *)(w + (ulong)vrow * words);
    const device ushort *sr = s + (ulong)vrow * ng;
    const device ushort *br = b + (ulong)vrow * ng;
    for (uint q = lane; q < quads; q += 32u) {
      uint grp = (q << 4) / gs;
      float sc = df2_bf(sr[grp]), bi = df2_bf(br[grp]);
      uint4 v = w4[q];
      uint base = q << 4;
      float4 f0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24));
      float4 f1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24));
      float4 f2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24));
      float4 f3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24));
      for (uint j = 0; j < D1; j++) {
        const device float *xj = x + (ulong)j * H + base;
        float4 x0 = df2_ld4(xj), x1 = df2_ld4(xj + 4u), x2 = df2_ld4(xj + 8u), x3 = df2_ld4(xj + 12u);
        float swx = dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3);
        float4 sx4 = x0 + x1 + x2 + x3;
        acc[j] += swx * sc + (sx4.x + sx4.y + sx4.z + sx4.w) * bi;
      }
    }
  } else if (bits == 4u) {
    uint words = H >> 3;
    uint pairs = words >> 1;
    uint ng = H / gs;
    const device uint2 *w2 = (const device uint2 *)(w + (ulong)vrow * words);
    const device ushort *sr = s + (ulong)vrow * ng;
    const device ushort *br = b + (ulong)vrow * ng;
    for (uint q = lane; q < pairs; q += 32u) {
      uint grp = (q << 4) / gs;
      float sc = df2_bf(sr[grp]), bi = df2_bf(br[grp]);
      uint2 v = w2[q];
      uint base = q << 4;
      float4 f0 = df2_nib4(v.x), f1 = df2_nib4(v.x >> 16), f2 = df2_nib4(v.y), f3 = df2_nib4(v.y >> 16);
      for (uint j = 0; j < D1; j++) {
        const device float *xj = x + (ulong)j * H + base;
        float4 x0 = df2_ld4(xj), x1 = df2_ld4(xj + 4u), x2 = df2_ld4(xj + 8u), x3 = df2_ld4(xj + 12u);
        float swx = dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3);
        float4 sx4 = x0 + x1 + x2 + x3;
        acc[j] += swx * sc + (sx4.x + sx4.y + sx4.z + sx4.w) * bi;
      }
    }
  } else {
    // BF16 lm_head
    uint h4 = H >> 2;
    const device ushort4 *w4 = (const device ushort4 *)(((const device ushort *)w) + (ulong)vrow * H);
    for (uint q = lane; q < h4; q += 32u) {
      float4 wf = df2_bf4(w4[q]);
      uint base = q << 2;
      for (uint j = 0; j < D1; j++) {
        acc[j] += dot(wf, df2_ld4(x + (ulong)j * H + base));
      }
    }
  }

  for (uint j = 0; j < D1; j++) {
    float val = simd_sum(acc[j]);
    if (lane == 0u) {
      logits[(ulong)j * n_rows + r] = val;
    }
  }
}

// ---- 10b. Two-stage exact log_softmax + top-K (K <= 16) over logits[D1, n_rows] ----
// Stage 1: single-pass DRAM scan! Computes online (mx, sum_exp) AND per-thread register top-K in ONE read of lr[r],
// then extracts exact chunk top-K from registers (18x less DRAM traffic than multi-pass scanning!).
// Grid: gx = 256 * n_chunks, gy = D1, tg = (256, 1, 1)
// chunk_out layout per (p, chunk): [mx, sum_exp, ids[top_k] (as float bits), vals[top_k]] => stride = 2 + 2*top_k
// params: [D1, n_rows, n_chunks, top_k, use_list]
kernel void df2_topk_chunk(
  const device float *logits    [[buffer(0)]],
  const device uint *shortlist  [[buffer(1)]],
  device float *chunk_out       [[buffer(2)]],
  constant uint *p              [[buffer(30)]],
  uint2 tid2 [[thread_position_in_threadgroup]],
  uint2 tgid [[threadgroup_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint D1 = p[0], n_rows = p[1], n_chunks = p[2], top_k = p[3], use_list = p[4];
  uint tid = tid2.x;
  uint chunk = tgid.x;
  uint row = tgid.y;
  if (chunk >= n_chunks || row >= D1) return;

  uint tk = min(top_k, 16u);
  uint chunk_sz = (n_rows + n_chunks - 1u) / n_chunks;
  uint r0 = chunk * chunk_sz;
  uint r1 = min(r0 + chunk_sz, n_rows);
  const device float *lr = logits + (ulong)row * n_rows;

  threadgroup float s_v[8];
  threadgroup int s_i[8];

  // 1. Single DRAM pass: online (mx, se) + exact per-thread register top-K (<= 16 regs)
  float mx = -INFINITY;
  float se = 0.0f;
  float lv[16];
  int li[16];
  uint cnt = 0u;
  float min_v = INFINITY;
  int min_i = -1;
  uint min_pos = 0u;

  for (uint r = r0 + tid; r < r1; r += 256u) {
    float v = lr[r];
    int rid = int(r);
    if (v > mx) {
      se = (mx > -INFINITY) ? (se * exp(mx - v) + 1.0f) : 1.0f;
      mx = v;
    } else if (isfinite(v)) {
      se += exp(v - mx);
    }
    if (cnt < tk) {
      lv[cnt] = v;
      li[cnt] = rid;
      if (cnt == 0u || v < min_v || (v == min_v && rid > min_i)) {
        min_v = v;
        min_i = rid;
        min_pos = cnt;
      }
      cnt++;
    } else if (tk > 0u && (v > min_v || (v == min_v && rid < min_i))) {
      lv[min_pos] = v;
      li[min_pos] = rid;
      float wv = lv[0];
      int wi = li[0];
      uint wp = 0u;
      for (uint j = 1u; j < tk; j++) {
        if (lv[j] < wv || (lv[j] == wv && li[j] > wi)) {
          wv = lv[j];
          wi = li[j];
          wp = j;
        }
      }
      min_v = wv;
      min_i = wi;
      min_pos = wp;
    }
  }

  // 2. Reduce online (mx, se) across threadgroup (0 extra DRAM reads)
  float w_mx = simd_max(mx);
  if (lane == 0u) s_v[sg] = w_mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = (lane < 8u) ? s_v[lane] : -INFINITY;
    v = simd_max(v);
    if (lane == 0u) s_v[0] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tg_mx = s_v[0];

  float se_scaled = (mx > -INFINITY && isfinite(tg_mx)) ? (se * exp(mx - tg_mx)) : 0.0f;
  se_scaled = simd_sum(se_scaled);
  if (lane == 0u) s_v[sg] = se_scaled;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = (lane < 8u) ? s_v[lane] : 0.0f;
    v = simd_sum(v);
    if (lane == 0u) s_v[0] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint stride = 2u + 2u * top_k;
  device float *dst = chunk_out + ((ulong)row * n_chunks + chunk) * stride;
  if (tid == 0u) {
    dst[0] = tg_mx;
    dst[1] = s_v[0];
  }

  // 3. Exact top_k in chunk from thread-local registers (0 DRAM reads!)
  for (uint k = 0u; k < top_k; k++) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    int bslot = -1;
    for (uint j = 0u; j < cnt; j++) {
      float v = lv[j];
      int rid = li[j];
      if (v > bv || (v == bv && rid < bi)) {
        bv = v;
        bi = rid;
        bslot = int(j);
      }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
      float ov = simd_shuffle_xor(bv, off);
      int oi = simd_shuffle_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { s_v[sg] = bv; s_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float wv = (lane < 8u) ? s_v[lane] : -INFINITY;
      int wi = (lane < 8u) ? s_i[lane] : 0x7fffffff;
      for (uint off = 4u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_xor(wv, off);
        int oi = simd_shuffle_xor(wi, off);
        if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
      }
      if (lane == 0u) {
        s_v[0] = wv;
        s_i[0] = wi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float win_v = s_v[0];
    int win_i = s_i[0];
    if (bslot >= 0 && li[bslot] == win_i) {
      lv[bslot] = -INFINITY;
      li[bslot] = 0x7fffffff;
    }
    if (tid == 0u) {
      int tok_id = (win_i >= 0 && win_i < int(n_rows)) ? (use_list != 0u ? int(shortlist[win_i]) : win_i) : -1;
      dst[2u + k] = as_type<float>(tok_id);
      dst[2u + top_k + k] = win_v;
    }
  }
}

// Stage 2: merge n_chunks into exact top_k (real vocab ids + log_softmax probs) per draft row.
// Grid: gx = 256, gy = D1, tg = (256, 1, 1)
// params: [D1, n_chunks, top_k]
kernel void df2_topk_merge(
  const device float *chunk_out [[buffer(0)]],
  device int *top_ids           [[buffer(1)]],
  device float *top_lps         [[buffer(2)]],
  constant uint *p              [[buffer(30)]],
  uint2 tid2 [[thread_position_in_threadgroup]],
  uint2 tgid [[threadgroup_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint D1 = p[0], n_chunks = p[1], top_k = p[2];
  uint tid = tid2.x;
  uint row = tgid.y;
  if (row >= D1) return;
  uint stride = 2u + 2u * top_k;
  const device float *base = chunk_out + (ulong)row * n_chunks * stride;

  threadgroup float s_v[8];
  threadgroup int s_i[8];

  // Global max
  float mx = -INFINITY;
  for (uint c = tid; c < n_chunks; c += 256u) {
    mx = max(mx, base[(ulong)c * stride]);
  }
  mx = simd_max(mx);
  if (lane == 0u) s_v[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = (lane < 8u) ? s_v[lane] : -INFINITY;
    v = simd_max(v);
    if (lane == 0u) s_v[0] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = s_v[0];

  // Global sum_exp -> lse
  float se = 0.0f;
  if (isfinite(mx)) {
    for (uint c = tid; c < n_chunks; c += 256u) {
      float cmx = base[(ulong)c * stride];
      float cse = base[(ulong)c * stride + 1u];
      if (isfinite(cmx)) se += cse * exp(cmx - mx);
    }
  }
  se = simd_sum(se);
  if (lane == 0u) s_v[sg] = se;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = (lane < 8u) ? s_v[lane] : 0.0f;
    v = simd_sum(v);
    if (lane == 0u) s_v[0] = isfinite(mx) && v > 0.0f ? (mx + log(v)) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float lse = s_v[0];

  uint nk = n_chunks * top_k;
  float prev_v = INFINITY;
  int prev_i = -1;
  for (uint j = 0; j < top_k; j++) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (uint u = tid; u < nk; u += 256u) {
      uint c = u / top_k;
      uint k = u - c * top_k;
      int id = as_type<int>(base[(ulong)c * stride + 2u + k]);
      float v = base[(ulong)c * stride + 2u + top_k + k];
      if (id >= 0) {
        bool after = (v < prev_v) || (v == prev_v && id > prev_i);
        if (after && (v > bv || (v == bv && id < bi))) {
          bv = v;
          bi = id;
        }
      }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
      float ov = simd_shuffle_xor(bv, off);
      int oi = simd_shuffle_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { s_v[sg] = bv; s_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float wv = (lane < 8u) ? s_v[lane] : -INFINITY;
      int wi = (lane < 8u) ? s_i[lane] : 0x7fffffff;
      for (uint off = 4u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(wv, off);
        int oi = simd_shuffle_xor(wi, off);
        if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
      }
      if (lane == 0u) { s_v[0] = wv; s_i[0] = wi; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prev_v = s_v[0];
    prev_i = s_i[0];
    if (tid == 0u) {
      bool valid = prev_i >= 0 && prev_i < 0x7fffffff && isfinite(prev_v);
      top_ids[(ulong)row * top_k + j] = valid ? prev_i : -1;
      top_lps[(ulong)row * top_k + j] = valid ? (prev_v - lse) : -INFINITY;
    }
  }
}

// ---- 11. Exact DFlash 2 Candidate Selector Markov Path Walk ----
// Single threadgroup of 256 threads (8 simdgroups) walks D1 positions sequentially:
//   score[k] = top_lps[p, k] + dot(pred_cb[prev] * sel_h[p], succ_cb[cand])
//   picked[p] = argmax_k score[k]
// Grid: gx = 256, gy = 1, tg = (256, 1, 1)
// params: [D1, top_k, rank, anchor_tok]
kernel void df2_candidate_path(
  const device int *top_ids     [[buffer(0)]],
  const device float *top_lps   [[buffer(1)]],
  const device float *sel_h     [[buffer(2)]],
  const device ushort *pred_cb  [[buffer(3)]],
  const device ushort *succ_cb  [[buffer(4)]],
  device int *out_ids           [[buffer(5)]],
  device float *out_conf        [[buffer(6)]],
  constant uint *p              [[buffer(30)]],
  uint tid [[thread_position_in_threadgroup]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint D1 = p[0], top_k = p[1], rank = p[2];
  int anchor_tok = int(p[3]);

  threadgroup float scores[64];
  threadgroup int prev_tok;

  if (tid == 0u) prev_tok = anchor_tok;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint pos = 0; pos < D1; pos++) {
    int prev = prev_tok;
    const device ushort *pr = (prev >= 0) ? (pred_cb + (ulong)prev * rank) : nullptr;
    const device float *hp = sel_h + (ulong)pos * rank;

    for (uint k = sg; k < top_k; k += 8u) {
      int cand = top_ids[(ulong)pos * top_k + k];
      float v = 0.0f;
      if (cand >= 0 && prev >= 0) {
        const device ushort *sr = succ_cb + (ulong)cand * rank;
        for (uint i = lane; i < rank; i += 32u) {
          float ph = df2_bf(pr[i]) * hp[i];
          v = fma(ph, df2_bf(sr[i]), v);
        }
        v = simd_sum(v);
      }
      if (lane == 0u) {
        scores[k] = (cand >= 0) ? (top_lps[(ulong)pos * top_k + k] + v) : -INFINITY;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      int best = -1;
      float best_s = -INFINITY;
      for (uint k = 0; k < top_k; k++) {
        int cand = top_ids[(ulong)pos * top_k + k];
        if (cand >= 0 && scores[k] > best_s) {
          best_s = scores[k];
          best = int(k);
        }
      }
      int picked = (best >= 0) ? top_ids[(ulong)pos * top_k + best] : 0;
      float conf = 0.0f;
      if (best >= 0 && isfinite(best_s)) {
        float z = 0.0f;
        for (uint k = 0; k < top_k; k++) {
          if (scores[k] > -INFINITY) z += exp(scores[k] - best_s);
        }
        conf = (z > 0.0f) ? (1.0f / z) : 0.0f;
      }
      out_ids[pos] = picked;
      out_conf[pos] = conf;
      prev_tok = picked;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
