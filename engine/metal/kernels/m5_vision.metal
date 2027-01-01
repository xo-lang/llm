// Native Metal kernels for Pixtral / Mistral 5 Vision Encoder (`M5Vision`):
//   1. m5v_patch_embed:      RGB uchar[H, W, 3] -> CLIP norm -> Conv2d(14x14, stride 14, BF16) -> FP32 [N, D]
//   2. m5v_rms_norm:         RMSNorm(FP32 [N, D], BF16 [D]) -> FP32 [N, D]
//   3. m5v_linear_bf16:      FP32 [N, K] @ BF16 [M, K]^T -> FP32 [N, M]
//   4. m5v_rope_2d:          Pixtral 2D RoPE (freqs_h on 0..hd/4, freqs_w on hd/4..hd/2, half-split rotation)
//   5. m5v_bidir_attn:       Full bidirectional scaled dot-product attention with online softmax
//   6. m5v_add_res:          Residual add x[i] += y[i]
//   7. m5v_swiglu:           out[i] = silu(gate[i]) * up[i]
//   8. m5v_patch_merge:      2x2 spatial gather [ph, pw, D] -> [mh*mw, 4*D]
//   9. m5v_gelu_tanh:        tanh-approx GeLU in-place
//  10. m5v_inject_streams:   Overwrite M5 b_streams[(tok_i * S + st) * D + col] at [IMG] positions

#include <metal_stdlib>
using namespace metal;

static inline float m5v_bf16(ushort u) {
  return as_type<float>(uint(u) << 16);
}

// 1. Patch embedding: 1 thread per (patch_idx, out_d).
// rgb: uchar[H * W * 3], w: BF16 [D, 3, P, P], out: float[ph * pw * D]
// p: [H, W, P, D, ph, pw]
kernel void m5v_patch_embed(device const uchar *rgb [[buffer(0)]],
                            device const ushort *w [[buffer(1)]],
                            device float *out [[buffer(2)]],
                            constant uint *p [[buffer(30)]],
                            uint tid [[thread_position_in_grid]]) {
  uint H = p[0], W = p[1], P = p[2], D = p[3], ph = p[4], pw = p[5];
  uint N = ph * pw;
  if (tid >= N * D) return;
  uint n = tid / D;
  uint d = tid % D;
  uint pr = n / pw;
  uint pc = n % pw;
  uint y0 = pr * P;
  uint x0 = pc * P;

  const float mean[3] = { 0.48145466f, 0.4578275f, 0.40821073f };
  const float inv_std[3] = { 1.0f / 0.26862954f, 1.0f / 0.26130258f, 1.0f / 0.27577711f };

  ulong w_base = ulong(d) * 3u * P * P;
  float acc = 0.0f;
  for (uint c = 0; c < 3; c++) {
    ulong wc = w_base + ulong(c) * P * P;
    float m = mean[c];
    float is = inv_std[c];
    for (uint ky = 0; ky < P; ky++) {
      uint py = y0 + ky;
      if (py >= H) continue;
      for (uint kx = 0; kx < P; kx++) {
        uint px = x0 + kx;
        if (px >= W) continue;
        float pix = (float(rgb[(ulong(py) * W + px) * 3u + c]) * (1.0f / 255.0f) - m) * is;
        acc += pix * m5v_bf16(w[wc + ky * P + kx]);
      }
    }
  }
  out[ulong(n) * D + d] = acc;
}

// 2. RMSNorm: 128 threads per row (gt.y = row).
// x: float[N, D], w: BF16 [D], out: float[N, D]
// p: [N, D, eps_bits]
kernel void m5v_rms_norm(device const float *x [[buffer(0)]],
                         device const ushort *w [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         constant uint *p [[buffer(30)]],
                         uint2 gt [[thread_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh[4];
  uint N = p[0], D = p[1];
  float eps = as_type<float>(p[2]);
  uint row = gt.y;
  if (row >= N) return;
  device const float *xr = x + ulong(row) * D;
  device float *yr = out + ulong(row) * D;

  float s = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float v = xr[i];
    s += v * v;
  }
  s = simd_sum(s);
  if (li == 0u) sh[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sh[0] + sh[1] + sh[2] + sh[3];
  float inv = rsqrt(tot / float(D) + eps);
  for (uint i = tid; i < D; i += 128u) {
    yr[i] = xr[i] * inv * m5v_bf16(w[i]);
  }
}

// 3. BF16 Linear (4x row-tiled): y[n, m] = sum_k x[n, k] * w[m, k]
// 1 simdgroup (32 threads) computes 4 patch rows (n0..n0+3) for output col m,
// reading each BF16 weight row ONCE for 4 rows (4x lower weight bandwidth, 0-ULP exact).
// Grid: gx = 128 (4 simdgroups), gy = ((N + 3) / 4) * ((M + 3) / 4), tg = 128.
// p: [N, M, K]
kernel void m5v_linear_bf16(device const float *x [[buffer(0)]],
                            device const ushort *w [[buffer(1)]],
                            device float *y [[buffer(2)]],
                            constant uint *p [[buffer(30)]],
                            uint2 gt [[thread_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint li [[thread_index_in_simdgroup]]) {
  uint N = p[0], M = p[1], K = p[2];
  uint m_blocks = (M + 3u) >> 2;
  uint n0 = (gt.y / m_blocks) * 4u;
  uint m = (gt.y % m_blocks) * 4u + sg;
  if (n0 >= N || m >= M) return;

  uint n1 = min(n0 + 1u, N - 1u);
  uint n2 = min(n0 + 2u, N - 1u);
  uint n3 = min(n0 + 3u, N - 1u);
  device const float *x0 = x + ulong(n0) * K;
  device const float *x1 = x + ulong(n1) * K;
  device const float *x2 = x + ulong(n2) * K;
  device const float *x3 = x + ulong(n3) * K;
  device const ushort *wr = w + ulong(m) * K;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  uint k = li;
  for (; k + 96u < K; k += 128u) {
    float w0 = m5v_bf16(wr[k]);
    float w1 = m5v_bf16(wr[k + 32u]);
    float w2 = m5v_bf16(wr[k + 64u]);
    float w3 = m5v_bf16(wr[k + 96u]);
    a0 += x0[k] * w0 + x0[k + 32u] * w1 + x0[k + 64u] * w2 + x0[k + 96u] * w3;
    a1 += x1[k] * w0 + x1[k + 32u] * w1 + x1[k + 64u] * w2 + x1[k + 96u] * w3;
    a2 += x2[k] * w0 + x2[k + 32u] * w1 + x2[k + 64u] * w2 + x2[k + 96u] * w3;
    a3 += x3[k] * w0 + x3[k + 32u] * w1 + x3[k + 64u] * w2 + x3[k + 96u] * w3;
  }
  for (; k < K; k += 32u) {
    float w0 = m5v_bf16(wr[k]);
    a0 += x0[k] * w0;
    a1 += x1[k] * w0;
    a2 += x2[k] * w0;
    a3 += x3[k] * w0;
  }
  a0 = simd_sum(a0);
  a1 = simd_sum(a1);
  a2 = simd_sum(a2);
  a3 = simd_sum(a3);
  if (li == 0u) {
    y[ulong(n0) * M + m] = a0;
    if (n0 + 1u < N) y[ulong(n0 + 1u) * M + m] = a1;
    if (n0 + 2u < N) y[ulong(n0 + 2u) * M + m] = a2;
    if (n0 + 3u < N) y[ulong(n0 + 3u) * M + m] = a3;
  }
}

// 4. Pixtral 2D RoPE in-place on q and k ([N, H, hd]):
// freqs_h[j] = theta^(-4j / hd) for j in 0..hd/4-1 (rotates (j, j + hd/2))
// freqs_w[j] = theta^(-(4j+2) / hd) for j in 0..hd/4-1 (rotates (hd/4 + j, hd/4 + j + hd/2))
// p: [ph, pw, H, hd, theta_bits]
kernel void m5v_rope_2d(device float *q [[buffer(0)]],
                        device float *k [[buffer(1)]],
                        constant uint *p [[buffer(30)]],
                        uint tid [[thread_position_in_grid]]) {
  uint ph = p[0], pw = p[1], H = p[2], hd = p[3];
  float theta = as_type<float>(p[4]);
  uint half_d = hd >> 1;
  uint N = ph * pw;
  if (tid >= N * H * half_d) return;

  uint j = tid % half_d;
  uint tmp = tid / half_d;
  uint h = tmp % H;
  uint n = tmp / H;
  uint row_y = n / pw;
  uint col_x = n % pw;

  uint qtr = half_d >> 1;
  float angle;
  if (j < qtr) {
    float exp_v = -float(4u * j) / float(hd);
    angle = float(row_y) * pow(theta, exp_v);
  } else {
    uint wj = j - qtr;
    float exp_v = -float(4u * wj + 2u) / float(hd);
    angle = float(col_x) * pow(theta, exp_v);
  }
  float c = cos(angle);
  float s = sin(angle);

  ulong base = (ulong(n) * H + h) * hd;
  uint i0 = 2u * j;
  uint i1 = i0 + 1u;
  float q0 = q[base + i0];
  float q1 = q[base + i1];
  q[base + i0] = q0 * c - q1 * s;
  q[base + i1] = q1 * c + q0 * s;

  float k0 = k[base + i0];
  float k1 = k[base + i1];
  k[base + i0] = k0 * c - k1 * s;
  k[base + i1] = k1 * c + k0 * s;
}

// 5. Full bidirectional attention with online softmax (no N*N score buffer!).
// 1 simdgroup (32 threads) per (query_pos n, head h).
// Grid: gx = 32, gy = N * H, tg = 32.
// q, k, v, out: float[N, H * hd]
// p: [N, H, hd, scale_bits]
kernel void m5v_bidir_attn(device const float *q [[buffer(0)]],
                           device const float *k [[buffer(1)]],
                           device const float *v [[buffer(2)]],
                           device float *out [[buffer(3)]],
                           constant uint *p [[buffer(30)]],
                           uint2 gt [[thread_position_in_grid]],
                           uint li [[thread_index_in_simdgroup]]) {
  uint N = p[0], H = p[1], hd = p[2];
  float scale = as_type<float>(p[3]);
  uint row = gt.y;
  if (row >= N * H) return;
  uint n = row / H;
  uint h = row % H;
  uint D = H * hd;

  device const float *qr = q + ulong(n) * D + h * hd;
  device float *orow = out + ulong(n) * D + h * hd;

  // Support up to hd <= 256 (8 floats per lane in a 32-lane simdgroup)
  float qv[8];
  float acc[8];
  uint elems = (hd + 31u) >> 5;
  for (uint e = 0; e < elems; e++) {
    uint d = li + e * 32u;
    qv[e] = (d < hd) ? qr[d] : 0.0f;
    acc[e] = 0.0f;
  }

  float m_max = -INFINITY;
  float l_sum = 0.0f;
  for (uint m = 0; m < N; m++) {
    device const float *kr = k + ulong(m) * D + h * hd;
    device const float *vr = v + ulong(m) * D + h * hd;
    float dot = 0.0f;
    for (uint e = 0; e < elems; e++) {
      uint d = li + e * 32u;
      if (d < hd) dot += qv[e] * kr[d];
    }
    float score = simd_sum(dot) * scale;
    float new_max = max(m_max, score);
    float alpha = exp(m_max - new_max);
    float w_m = exp(score - new_max);
    l_sum = l_sum * alpha + w_m;
    for (uint e = 0; e < elems; e++) {
      uint d = li + e * 32u;
      float vv = (d < hd) ? vr[d] : 0.0f;
      acc[e] = acc[e] * alpha + w_m * vv;
    }
    m_max = new_max;
  }
  float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  for (uint e = 0; e < elems; e++) {
    uint d = li + e * 32u;
    if (d < hd) orow[d] = acc[e] * inv_l;
  }
}

// 6. Residual add: x[i] += y[i]
// p: [count]
kernel void m5v_add_res(device float *x [[buffer(0)]],
                        device const float *y [[buffer(1)]],
                        constant uint *p [[buffer(30)]],
                        uint tid [[thread_position_in_grid]]) {
  if (tid < p[0]) x[tid] += y[tid];
}

// 7. SwiGLU: out[i] = silu(gate[i]) * up[i]
// p: [count]
kernel void m5v_swiglu(device const float *gate [[buffer(0)]],
                       device const float *up [[buffer(1)]],
                       device float *out [[buffer(2)]],
                       constant uint *p [[buffer(30)]],
                       uint tid [[thread_position_in_grid]]) {
  if (tid >= p[0]) return;
  float g = gate[tid];
  float sg = g / (1.0f + exp(-g));
  out[tid] = sg * up[tid];
}

// 8. 2x2 Spatial Patch Merger gather (Channel-Major `F.unfold` layout matching native Mistral `PatchMerger.permute`):
// x: [ph, pw, D] -> out: [mh * mw, D * 4] where column index is `d * 4 + quad` (d outer, 2x2 spatial quad inner).
// p: [mh, mw, pw, D]
kernel void m5v_patch_merge(device const float *x [[buffer(0)]],
                            device float *out [[buffer(1)]],
                            constant uint *p [[buffer(30)]],
                            uint tid [[thread_position_in_grid]]) {
  uint mh = p[0], mw = p[1], pw = p[2], D = p[3];
  uint total = mh * mw * 4u * D;
  if (tid >= total) return;
  uint quad = tid & 3u;
  uint tmp = tid >> 2;
  uint d = tmp % D;
  uint cell = tmp / D;
  uint mr = cell / mw;
  uint mc = cell % mw;
  uint sr = mr * 2u + (quad >> 1);
  uint sc = mc * 2u + (quad & 1u);
  out[tid] = x[(ulong(sr) * pw + sc) * D + d];
}

// 9. Tanh-approx GeLU in-place: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// p: [count]
kernel void m5v_gelu_tanh(device float *x [[buffer(0)]],
                          constant uint *p [[buffer(30)]],
                          uint tid [[thread_position_in_grid]]) {
  if (tid >= p[0]) return;
  float v = x[tid];
  float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
  x[tid] = 0.5f * v * (1.0f + tanh(inner));
}

// 10. Inject vision soft embeddings into M5 multi-stream buffer `b_streams`:
// vis_embs: float[total_vis, D], vis_pos: uint[n_vis], vis_src: uint[n_vis], streams: float[n_tok, S, D]
// p: [D, S, n_vis]
kernel void m5v_inject_streams(device const float *vis_embs [[buffer(0)]],
                               device const uint *vis_pos [[buffer(1)]],
                               device const uint *vis_src [[buffer(2)]],
                               device float *streams [[buffer(3)]],
                               constant uint *p [[buffer(30)]],
                               uint tid [[thread_position_in_grid]]) {
  uint D = p[0], S = p[1], n_vis = p[2];
  if (tid >= n_vis * D) return;
  uint vi = tid / D;
  uint col = tid % D;
  uint tok_i = vis_pos[vi];
  uint src_i = vis_src[vi];
  float val = vis_embs[ulong(src_i) * D + col];
  for (uint st = 0; st < S; st++) {
    streams[(ulong(tok_i) * S + st) * D + col] = val;
  }
}
