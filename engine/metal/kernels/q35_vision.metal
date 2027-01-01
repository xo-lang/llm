// Shared Metal kernels for Qwen 3.8 / Qwen 4 (`Q35Vision`) AND Muse-Glimmer 1.5 (`MuseVision`)
// native Image + Multi-Frame Video Vision Towers:
//   1. q35v_patch3d_embed:       3D patch Conv (t_patch=2, P x P, RGB) -> FP32 [t_grid * ph * pw, D]
//   2. q35v_pos_embed_2d:        Bilinear 2D interpolation of [S*S, D] pos_embed -> add to [t_grid, ph, pw, D]
//   3. q35v_layernorm:           LayerNorm (FP32 [N, D], BF16 w+b [D]) -> FP32 [N, D]
//   4. q35v_linear_bf16_bias:    FP32 [N, K] @ BF16 [M, K]^T + optional BF16 bias [M] -> FP32 [N, M]
//   5. q35v_split_qkv_rope2d:    Split fused [N, 3*D] QKV -> Q, K, V [N, H, hd] + 2D RoPE
//   6. q35v_rope_2d:             Standalone 2D RoPE on separate Q, K [N, H, hd] (for MuseVision)
//   7. q35v_bidir_attn:          Bidirectional attention with online softmax (full OR spatial window!)
//   8. q35v_gelu_tanh:           gelu_pytorch_tanh in-place
//   9. q35v_gelu_exact:          exact erf GeLU in-place (for MuseVision)
//  10. q35v_patch_merge_spatial: 2x2 spatial gather [t_grid, ph, pw, D] -> [t_grid * mh * mw, 4 * D]
//  11. q35v_add_res:             x[i] += y[i]
//  12. q35v_inject_rows:         Overwrite flat FP32 [n_tok, D] hidden buffer at image/video positions

#include <metal_stdlib>
using namespace metal;

static inline float q35v_bf16(ushort u) {
  return as_type<float>(uint(u) << 16);
}

// 1. 3D Patch Embedding (temporal_patch_size = 2):
// frames: uchar[n_frames * H * W * 3], w: BF16 [D, 3, 2, P, P] (layout=0) or [D, 2, 3, P, P] (layout=1), b: BF16 [D]
// out: float[t_grid * ph * pw, D]
// p: [n_frames, H, W, P, D, ph, pw, has_bias, layout]
kernel void q35v_patch3d_embed(device const uchar *frames [[buffer(0)]],
                               device const ushort *w [[buffer(1)]],
                               device const ushort *b [[buffer(2)]],
                               device float *out [[buffer(3)]],
                               constant uint *p [[buffer(30)]],
                               uint tid [[thread_position_in_grid]]) {
  uint n_frames = p[0], H = p[1], W = p[2], P = p[3], D = p[4], ph = p[5], pw = p[6], has_bias = p[7], layout = p[8];
  uint t_grid = (n_frames + 1u) >> 1;
  uint n_spatial = ph * pw;
  uint N = t_grid * n_spatial;
  if (tid >= N * D) return;

  uint n = tid / D;
  uint d = tid % D;
  uint tg = n / n_spatial;
  uint sp = n % n_spatial;
  uint pr = sp / pw;
  uint pc = sp % pw;
  uint y0 = pr * P;
  uint x0 = pc * P;

  ulong frame_stride = ulong(H) * W * 3u;
  ulong f0 = ulong(min(tg * 2u, n_frames - 1u)) * frame_stride;
  ulong f1 = ulong(min(tg * 2u + 1u, n_frames - 1u)) * frame_stride;
  ulong w_base = ulong(d) * 3u * 2u * P * P;

  float acc = has_bias ? q35v_bf16(b[d]) : 0.0f;
  for (uint c = 0; c < 3u; c++) {
    for (uint dt = 0; dt < 2u; dt++) {
      ulong foff = (dt == 0u) ? f0 : f1;
      ulong wc = w_base + ((layout == 1u) ? (ulong(dt) * 3u + c) : (ulong(c) * 2u + dt)) * P * P;
      for (uint ky = 0; ky < P; ky++) {
        uint py = y0 + ky;
        if (py >= H) continue;
        for (uint kx = 0; kx < P; kx++) {
          uint px = x0 + kx;
          if (px >= W) continue;
          float pix = float(frames[foff + (ulong(py) * W + px) * 3u + c]) * (2.0f / 255.0f) - 1.0f;
          acc += pix * q35v_bf16(w[wc + ky * P + kx]);
        }
      }
    }
  }
  out[ulong(n) * D + d] = acc;
}

// 2. Bilinear 2D interpolation of pos_embed [S*S, D] -> added in-place to x [t_grid * ph * pw, D]
// p: [t_grid, ph, pw, S, D]
kernel void q35v_pos_embed_2d(device float *x [[buffer(0)]],
                              device const ushort *pos_tab [[buffer(1)]],
                              constant uint *p [[buffer(30)]],
                              uint tid [[thread_position_in_grid]]) {
  uint t_grid = p[0], ph = p[1], pw = p[2], S = p[3], D = p[4];
  uint n_spatial = ph * pw;
  uint N = t_grid * n_spatial;
  if (tid >= N * D) return;
  uint n = tid / D;
  uint d = tid % D;
  uint sp = n % n_spatial;
  uint r = sp / pw;
  uint c = sp % pw;

  float fy = (ph > 1u) ? (float(r) * float(S - 1u) / float(ph - 1u)) : 0.0f;
  float fx = (pw > 1u) ? (float(c) * float(S - 1u) / float(pw - 1u)) : 0.0f;
  uint y0 = min(uint(fy), S - 1u);
  uint x0 = min(uint(fx), S - 1u);
  uint y1 = min(y0 + 1u, S - 1u);
  uint x1 = min(x0 + 1u, S - 1u);
  float dy = fy - float(y0);
  float dx = fx - float(x0);

  float v00 = q35v_bf16(pos_tab[(ulong(y0) * S + x0) * D + d]);
  float v01 = q35v_bf16(pos_tab[(ulong(y0) * S + x1) * D + d]);
  float v10 = q35v_bf16(pos_tab[(ulong(y1) * S + x0) * D + d]);
  float v11 = q35v_bf16(pos_tab[(ulong(y1) * S + x1) * D + d]);
  float top = v00 * (1.0f - dx) + v01 * dx;
  float bot = v10 * (1.0f - dx) + v11 * dx;
  x[tid] += top * (1.0f - dy) + bot * dy;
}

// 3. LayerNorm (FP32 [N, D], BF16 weight [D], BF16 bias [D]): 128 threads per row (gt.y = row)
// p: [N, D, eps_bits]
kernel void q35v_layernorm(device const float *x [[buffer(0)]],
                           device const ushort *w [[buffer(1)]],
                           device const ushort *b [[buffer(2)]],
                           device float *out [[buffer(3)]],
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
  for (uint i = tid; i < D; i += 128u) s += xr[i];
  s = simd_sum(s);
  if (li == 0u) sh[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mean = (sh[0] + sh[1] + sh[2] + sh[3]) / float(D);

  float v2 = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float df = xr[i] - mean;
    v2 += df * df;
  }
  v2 = simd_sum(v2);
  if (li == 0u) sh[sg] = v2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((sh[0] + sh[1] + sh[2] + sh[3]) / float(D) + eps);

  for (uint i = tid; i < D; i += 128u) {
    yr[i] = (xr[i] - mean) * inv * q35v_bf16(w[i]) + q35v_bf16(b[i]);
  }
}

// 4. BF16 Linear + optional BF16 bias (4x row-tiled): y[n, m] = sum_k x[n, k] * w[m, k] + (has_bias ? b[m] : 0)
// Grid: gx = 128 (4 simdgroups), gy = ((N + 3) / 4) * ((M + 3) / 4), tg = 128.
// p: [N, M, K, has_bias]
kernel void q35v_linear_bf16_bias(device const float *x [[buffer(0)]],
                                  device const ushort *w [[buffer(1)]],
                                  device const ushort *b [[buffer(2)]],
                                  device float *y [[buffer(3)]],
                                  constant uint *p [[buffer(30)]],
                                  uint2 gt [[thread_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint li [[thread_index_in_simdgroup]]) {
  uint N = p[0], M = p[1], K = p[2], has_bias = p[3];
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
    float w0 = q35v_bf16(wr[k]);
    float w1 = q35v_bf16(wr[k + 32u]);
    float w2 = q35v_bf16(wr[k + 64u]);
    float w3 = q35v_bf16(wr[k + 96u]);
    a0 += x0[k] * w0 + x0[k + 32u] * w1 + x0[k + 64u] * w2 + x0[k + 96u] * w3;
    a1 += x1[k] * w0 + x1[k + 32u] * w1 + x1[k + 64u] * w2 + x1[k + 96u] * w3;
    a2 += x2[k] * w0 + x2[k + 32u] * w1 + x2[k + 64u] * w2 + x2[k + 96u] * w3;
    a3 += x3[k] * w0 + x3[k + 32u] * w1 + x3[k + 64u] * w2 + x3[k + 96u] * w3;
  }
  for (; k < K; k += 32u) {
    float w0 = q35v_bf16(wr[k]);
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
    float bv = has_bias ? q35v_bf16(b[m]) : 0.0f;
    y[ulong(n0) * M + m] = a0 + bv;
    if (n0 + 1u < N) y[ulong(n0 + 1u) * M + m] = a1 + bv;
    if (n0 + 2u < N) y[ulong(n0 + 2u) * M + m] = a2 + bv;
    if (n0 + 3u < N) y[ulong(n0 + 3u) * M + m] = a3 + bv;
  }
}

// 5. Split fused QKV [N, 3*D] -> Q, K, V [N, D] + 2D RoPE on Q, K (half-split per Qwen-VL)
// p: [t_grid, ph, pw, H, hd, theta_bits]
kernel void q35v_split_qkv_rope2d(device const float *qkv [[buffer(0)]],
                                  device float *q [[buffer(1)]],
                                  device float *k [[buffer(2)]],
                                  device float *v [[buffer(3)]],
                                  constant uint *p [[buffer(30)]],
                                  uint tid [[thread_position_in_grid]]) {
  uint t_grid = p[0], ph = p[1], pw = p[2], H = p[3], hd = p[4];
  float theta = as_type<float>(p[5]);
  uint half_d = hd >> 1;
  uint n_spatial = ph * pw;
  uint N = t_grid * n_spatial;
  if (tid >= N * H * half_d) return;

  uint j = tid % half_d;
  uint tmp = tid / half_d;
  uint h = tmp % H;
  uint n = tmp / H;
  uint sp = n % n_spatial;
  uint row_y = sp / pw;
  uint col_x = sp % pw;

  uint D = H * hd;
  ulong src_base = ulong(n) * (3u * D);
  ulong dst_base = (ulong(n) * H + h) * hd;

  // Copy V
  v[dst_base + j]          = qkv[src_base + 2u * D + h * hd + j];
  v[dst_base + j + half_d] = qkv[src_base + 2u * D + h * hd + j + half_d];

  uint qtr = half_d >> 1;
  float angle;
  if (j < qtr) {
    angle = float(row_y) * pow(theta, -float(4u * j) / float(hd));
  } else {
    uint wj = j - qtr;
    angle = float(col_x) * pow(theta, -float(4u * wj) / float(hd));
  }
  float c = cos(angle);
  float s = sin(angle);

  float q0 = qkv[src_base + h * hd + j];
  float q1 = qkv[src_base + h * hd + j + half_d];
  q[dst_base + j]          = q0 * c - q1 * s;
  q[dst_base + j + half_d] = q1 * c + q0 * s;

  float k0 = qkv[src_base + D + h * hd + j];
  float k1 = qkv[src_base + D + h * hd + j + half_d];
  k[dst_base + j]          = k0 * c - k1 * s;
  k[dst_base + j + half_d] = k1 * c + k0 * s;
}

// 6. Standalone 2D RoPE in-place on separate Q, K [N, H, hd] (for MuseVision)
// p: [t_grid, ph, pw, H, hd, theta_bits]
kernel void q35v_rope_2d(device float *q [[buffer(0)]],
                         device float *k [[buffer(1)]],
                         constant uint *p [[buffer(30)]],
                         uint tid [[thread_position_in_grid]]) {
  uint t_grid = p[0], ph = p[1], pw = p[2], H = p[3], hd = p[4];
  float theta = as_type<float>(p[5]);
  uint half_d = hd >> 1;
  uint n_spatial = ph * pw;
  uint N = t_grid * n_spatial;
  if (tid >= N * H * half_d) return;

  uint j = tid % half_d;
  uint tmp = tid / half_d;
  uint h = tmp % H;
  uint n = tmp / H;
  uint sp = n % n_spatial;
  uint row_y = sp / pw;
  uint col_x = sp % pw;

  uint qtr = half_d >> 1;
  float angle = (j < qtr)
    ? (float(row_y) * pow(theta, -float(4u * j) / float(hd)))
    : (float(col_x) * pow(theta, -float(4u * (j - qtr)) / float(hd)));
  float c = cos(angle);
  float s = sin(angle);

  ulong base = (ulong(n) * H + h) * hd;
  float q0 = q[base + j], q1 = q[base + j + half_d];
  q[base + j] = q0 * c - q1 * s;
  q[base + j + half_d] = q1 * c + q0 * s;
  float k0 = k[base + j], k1 = k[base + j + half_d];
  k[base + j] = k0 * c - k1 * s;
  k[base + j + half_d] = k1 * c + k0 * s;
}

// 7. Bidirectional attention with online softmax (win_size == 0 -> full attention; win_size > 0 -> spatial window attention)
// Grid: gx = 32, gy = N * H, tg = 32.
// p: [N, H, hd, scale_bits, ph, pw, win_size]
kernel void q35v_bidir_attn(device const float *q [[buffer(0)]],
                            device const float *k [[buffer(1)]],
                            device const float *v [[buffer(2)]],
                            device float *out [[buffer(3)]],
                            constant uint *p [[buffer(30)]],
                            uint2 gt [[thread_position_in_grid]],
                            uint li [[thread_index_in_simdgroup]]) {
  uint N = p[0], H = p[1], hd = p[2];
  float scale = as_type<float>(p[3]);
  uint ph = p[4], pw = p[5], win = p[6];
  uint row = gt.y;
  if (row >= N * H) return;
  uint n = row / H;
  uint h = row % H;
  uint D = H * hd;
  uint n_sp = ph * pw;
  uint q_tg = n / n_sp;
  uint q_sp = n % n_sp;
  uint q_wr = (win > 0u) ? ((q_sp / pw) / win) : 0u;
  uint q_wc = (win > 0u) ? ((q_sp % pw) / win) : 0u;

  device const float *qr = q + ulong(n) * D + h * hd;
  device float *orow = out + ulong(n) * D + h * hd;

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
  if (win > 0u) {
    uint r0 = q_wr * win;
    uint r1 = min(r0 + win, ph);
    uint c0 = q_wc * win;
    uint c1 = min(c0 + win, pw);
    uint base_t = q_tg * n_sp;
    for (uint mr = r0; mr < r1; mr++) {
      for (uint mc = c0; mc < c1; mc++) {
        uint m = base_t + mr * pw + mc;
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
    }
  } else {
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
  }
  float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  for (uint e = 0; e < elems; e++) {
    uint d = li + e * 32u;
    if (d < hd) orow[d] = acc[e] * inv_l;
  }
}

// 8. gelu_pytorch_tanh in-place
kernel void q35v_gelu_tanh(device float *x [[buffer(0)]],
                           constant uint *p [[buffer(30)]],
                           uint tid [[thread_position_in_grid]]) {
  if (tid >= p[0]) return;
  float v = x[tid];
  float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
  x[tid] = 0.5f * v * (1.0f + tanh(inner));
}

// 9. Exact GeLU in-place (Abramowitz & Stegun erf approximation, max err < 1.5e-7)
kernel void q35v_gelu_exact(device float *x [[buffer(0)]],
                            constant uint *p [[buffer(30)]],
                            uint tid [[thread_position_in_grid]]) {
  if (tid >= p[0]) return;
  float v = x[tid];
  float z = fabs(v) * 0.7071067812f;
  float t = 1.0f / (1.0f + 0.3275911f * z);
  float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
  float erfv = 1.0f - poly * exp(-z * z);
  if (v < 0.0f) erfv = -erfv;
  x[tid] = 0.5f * v * (1.0f + erfv);
}

// 10. 2x2 Spatial Patch Merge: [t_grid, ph, pw, D] -> [t_grid * mh * mw, 4 * D]
// chan_major == 0: spatial-major `quad * D + d` (Qwen 3.8/4)
// chan_major == 1: channel-major `d * 4 + quad` (Muse-Glimmer)
// p: [t_grid, mh, mw, pw, D, chan_major]
kernel void q35v_patch_merge_spatial(device const float *x [[buffer(0)]],
                                     device float *out [[buffer(1)]],
                                     constant uint *p [[buffer(30)]],
                                     uint tid [[thread_position_in_grid]]) {
  uint t_grid = p[0], mh = p[1], mw = p[2], pw = p[3], D = p[4], chan_major = p[5];
  uint ph = mh * 2u;
  uint total = t_grid * mh * mw * 4u * D;
  if (tid >= total) return;
  uint d, quad, cell_all;
  if (chan_major == 1u) {
    quad = tid & 3u;
    uint tmp = tid >> 2;
    d = tmp % D;
    cell_all = tmp / D;
  } else {
    d = tid % D;
    uint tmp = tid / D;
    quad = tmp & 3u;
    cell_all = tmp >> 2;
  }
  uint m_sp = mh * mw;
  uint tg = cell_all / m_sp;
  uint cell = cell_all % m_sp;
  uint mr = cell / mw;
  uint mc = cell % mw;
  uint sr = mr * 2u + (quad >> 1);
  uint sc = mc * 2u + (quad & 1u);
  out[tid] = x[(ulong(tg) * ph * pw + ulong(sr) * pw + sc) * D + d];
}

// 11. Residual add: x[i] += y[i]
kernel void q35v_add_res(device float *x [[buffer(0)]],
                         device const float *y [[buffer(1)]],
                         constant uint *p [[buffer(30)]],
                         uint tid [[thread_position_in_grid]]) {
  if (tid < p[0]) x[tid] += y[tid];
}

// 12. Inject soft vision rows into flat FP32 [n_tok, D] hidden buffer
// p: [D, n_vis]
kernel void q35v_inject_rows(device const float *vis_embs [[buffer(0)]],
                             device const uint *vis_pos [[buffer(1)]],
                             device const uint *vis_src [[buffer(2)]],
                             device float *x [[buffer(3)]],
                             constant uint *p [[buffer(30)]],
                             uint tid [[thread_position_in_grid]]) {
  uint D = p[0], n_vis = p[1];
  if (tid >= n_vis * D) return;
  uint vi = tid / D;
  uint col = tid % D;
  uint tok_i = vis_pos[vi];
  uint src_i = vis_src[vi];
  x[ulong(tok_i) * D + col] = vis_embs[ulong(src_i) * D + col];
}
