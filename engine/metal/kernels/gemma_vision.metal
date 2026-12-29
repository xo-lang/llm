// Gemma 4 vision tower (gemma4_vision: E2B/E4B/26B/31B image encoder) forward on Metal.
// FP32 activations, BF16 weights (the linears go through train_fwd.metal's fwd_linear_bf16,
// the projector through fwd_linear_q4). Rows are padded to Tp (a multiple of 64) so every
// matmul2d tile is whole; padded rows are zero on entry and their keys are masked out.
// Reference: mlx_vlm/models/gemma4/vision.py (see engine/metal/gemma_vision.xo).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

static inline float gv_bf(ushort h) { return as_type<float>(uint(h) << 16); }
static inline float gv_f(uint b) { return as_type<float>(b); }

// pixels [3, H, W] in [0, 1] -> patches [Tp, 768] = 2 * p - 1, element (yy * 16 + xx) * 3 + c.
// p = [N, Tp, H, W, pW]; one thread an element of Tp * 768.
kernel void gv_patchify(device const float *pix [[buffer(0)]], device float *out [[buffer(1)]],
                        constant uint *p [[buffer(30)]], uint g [[thread_position_in_grid]]) {
  uint N = p[0], Tp = p[1], H = p[2], W = p[3], pW = p[4];
  if (g >= Tp * 768u) return;
  uint t = g / 768u, j = g % 768u;
  if (t >= N) { out[g] = 0.0f; return; }
  uint py = t / pW, px = t % pW;
  uint yy = j / 48u, rem = j % 48u, xx = rem / 3u, c = rem % 3u;
  float v = pix[(ulong(c) * H + py * 16u + yy) * W + px * 16u + xx];
  out[g] = 2.0f * v - 1.0f;
}

// x[t] += table[0][px] + table[1][py] (table BF16 [2, S, 768]) for real rows.
// p = [N, pW, S]; one thread an element of N * 768.
kernel void gv_posadd(device float *x [[buffer(0)]], device const ushort *tab [[buffer(1)]],
                      constant uint *p [[buffer(30)]], uint g [[thread_position_in_grid]]) {
  uint N = p[0], pW = p[1], S = p[2];
  if (g >= N * 768u) return;
  uint t = g / 768u, d = g % 768u;
  uint py = t / pW, px = t % pW;
  x[g] += gv_bf(tab[ulong(px) * 768u + d]) + gv_bf(tab[(ulong(S) + py) * 768u + d]);
}

// y = clamp(x, lo, hi). p = [n, lo, hi]
kernel void gv_clip(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                    constant uint *p [[buffer(30)]], uint g [[thread_position_in_grid]]) {
  if (g >= p[0]) return;
  y[g] = clamp(x[g], as_type<float>(p[1]), as_type<float>(p[2]));
}

// RMS norm of each row (one SIMD group a row): out = [r +] norm(x) [* w].
// mode bit 0: BF16 weight w; bit 1: add the residual r (out may alias r).
// p = [rows, D, eps, mode]
kernel void gv_norm(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                    device float *out [[buffer(2)]], device const float *r [[buffer(3)]],
                    constant uint *p [[buffer(30)]], uint row [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
  uint rows = p[0], D = p[1], mode = p[3];
  if (row >= rows) return;
  ulong base = ulong(row) * D;
  float s = 0.0f;
  for (uint d = lane; d < D; d += 32u) { float v = x[base + d]; s += v * v; }
  s = simd_sum(s);
  float inv = rsqrt(s / float(D) + as_type<float>(p[2]));
  for (uint d = lane; d < D; d += 32u) {
    float v = x[base + d] * inv;
    if (mode & 1u) v *= gv_bf(w[d]);
    if (mode & 2u) v += r[base + d];
    out[base + d] = v;
  }
}

// [Tp, Hh * 64] -> head-major [Hh, Tp, 64], with 2D RoPE when mode = 1: the head's first 32
// channels rotate by the patch's x, the last 32 by its y, each half its own rotate_half
// (pairs j, j + 16), timescale theta^(2j / 32). Rows past N are zero.
// p = [N, Tp, Hh, pW, theta, mode]; one thread a (t, h, pair) of Tp * Hh * 32.
template <typename T>
kernel void gv_heads_t(device const float *x [[buffer(0)]], device T *y [[buffer(1)]],
                       constant uint *p [[buffer(30)]], uint g [[thread_position_in_grid]]) {
  uint N = p[0], Tp = p[1], Hh = p[2], pW = p[3], mode = p[5];
  if (g >= Tp * Hh * 32u) return;
  uint i = g % 32u, h = (g / 32u) % Hh, t = g / (32u * Hh);
  uint d = i / 16u, j = i % 16u;
  uint c1 = d * 32u + j, c2 = c1 + 16u;
  ulong src = (ulong(t) * Hh + h) * 64u;
  ulong dst = (ulong(h) * Tp + t) * 64u;
  if (t >= N) { y[dst + c1] = T(0.0f); y[dst + c2] = T(0.0f); return; }
  float a = x[src + c1], b = x[src + c2];
  if (mode == 1u) {
    float pos = float(d == 0u ? (t % pW) : (t / pW));
    float ts = pow(as_type<float>(p[4]), float(2u * j) / 32.0f);
    float ang = pos / ts;
    float cs = cos(ang), sn = sin(ang);
    y[dst + c1] = T(a * cs - b * sn);
    y[dst + c2] = T(b * cs + a * sn);
  } else {
    y[dst + c1] = T(a);
    y[dst + c2] = T(b);
  }
}
#define GV_HEADS_ARGS(T) device const float *x [[buffer(0)]], device T *y [[buffer(1)]], constant uint *p [[buffer(30)]], uint g [[thread_position_in_grid]]
template [[host_name("gv_heads")]] kernel void gv_heads_t<float>(GV_HEADS_ARGS(float));
template [[host_name("gv_heads_h")]] kernel void gv_heads_t<half>(GV_HEADS_ARGS(half));

// S[h] = Q[h] K[h]^T (scale 1), Q, K [Hh, Tp, 64], S [Hh, Tp, Tp].
// Grid: Tp / 64 groups across, Hh * Tp / 64 down, 128 threads a group. p = [Tp]
kernel void gv_qk(device float *q [[buffer(0)]], device float *k [[buffer(1)]], device float *s [[buffer(2)]],
                  constant uint *p [[buffer(30)]], uint2 tg [[threadgroup_position_in_grid]]) {
  uint Tp = p[0];
  uint tiles = Tp / 64u;
  uint h = tg.y / tiles, m0 = (tg.y % tiles) * 64u, n0 = tg.x * 64u;
  ulong qo = ulong(h) * Tp * 64u;
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A(q + qo, dextents<int32_t, 2>(64, Tp));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> B(k + qo, dextents<int32_t, 2>(64, Tp));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(s + ulong(h) * Tp * Tp, dextents<int32_t, 2>(Tp, Tp));
  constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, GV_RELAXED);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mA = A.slice(0, m0);
  auto mB = B.slice(0, n0);
  auto mC = C.slice(n0, m0);
  op.run(mA, mB, mC);
}

// Softmax of each row of S (one threadgroup of 256 a row) over its first N columns; the
// rest are set to 0. p = [rows, Tp, N]
kernel void gv_softmax(device float *s [[buffer(0)]], constant uint *p [[buffer(30)]],
                       uint row [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  uint rows = p[0], Tp = p[1], N = p[2];
  if (row >= rows) return;
  threadgroup float red[8];
  device float *r = s + ulong(row) * Tp;
  float m = -INFINITY;
  for (uint c = lid; c < N; c += 256u) m = max(m, r[c]);
  m = simd_max(m);
  if (lane == 0u) red[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = red[0];
  for (uint i = 1u; i < 8u; i++) m = max(m, red[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0.0f;
  for (uint c = lid; c < N; c += 256u) { float e = exp(r[c] - m); r[c] = e; sum += e; }
  sum = simd_sum(sum);
  if (lane == 0u) red[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = 0.0f;
  for (uint i = 0u; i < 8u; i++) sum += red[i];
  float inv = 1.0f / sum;
  for (uint c = lid; c < Tp; c += 256u) r[c] = c < N ? r[c] * inv : 0.0f;
}

// O[h] = P[h] V[h]: P [Hh, Tp, Tp], V, O [Hh, Tp, 64].
// Grid: 1 group across, Hh * Tp / 64 down, 128 threads a group. p = [Tp]
kernel void gv_pv(device float *pm [[buffer(0)]], device float *v [[buffer(1)]], device float *o [[buffer(2)]],
                  constant uint *p [[buffer(30)]], uint2 tg [[threadgroup_position_in_grid]]) {
  uint Tp = p[0];
  uint tiles = Tp / 64u;
  uint h = tg.y / tiles, m0 = (tg.y % tiles) * 64u;
  ulong vo = ulong(h) * Tp * 64u;
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A(pm + ulong(h) * Tp * Tp, dextents<int32_t, 2>(Tp, Tp));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> B(v + vo, dextents<int32_t, 2>(64, Tp));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(o + vo, dextents<int32_t, 2>(64, Tp));
  constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, GV_RELAXED);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mA = A.slice(0, m0);
  auto mB = B.slice(0, 0);
  auto mC = C.slice(0, m0);
  op.run(mA, mB, mC);
}

// head-major [Hh, Tp, 64] -> [Tp, Hh * 64], clamped to the next linear's input range.
// p = [Tp, Hh, lo, hi]
kernel void gv_merge(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                     constant uint *p [[buffer(30)]], uint g [[thread_position_in_grid]]) {
  uint Tp = p[0], Hh = p[1];
  if (g >= Tp * Hh * 64u) return;
  uint c = g % 64u, h = (g / 64u) % Hh, t = g / (64u * Hh);
  y[g] = clamp(x[(ulong(h) * Tp + t) * 64u + c], as_type<float>(p[2]), as_type<float>(p[3]));
}

// out = clamp(gelu_tanh(clamp(g)) * clamp(u)) with the gate's and up's output ranges and
// the down projection's input range. p = [n, glo, ghi, ulo, uhi, dlo, dhi]
kernel void gv_geglu(device const float *gt [[buffer(0)]], device const float *up [[buffer(1)]],
                     device float *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                     uint g [[thread_position_in_grid]]) {
  if (g >= p[0]) return;
  float a = clamp(gt[g], as_type<float>(p[1]), as_type<float>(p[2]));
  float b = clamp(up[g], as_type<float>(p[3]), as_type<float>(p[4]));
  float ge = 0.5f * a * (1.0f + precise::tanh(0.7978845608028654f * (a + 0.044715f * a * a * a)));
  out[g] = clamp(ge * b, as_type<float>(p[5]), as_type<float>(p[6]));
}

// Average k x k patches into one soft token, times sqrt(768): token (kx, ky) of the
// (pW / k) by (pH / k) grid, rows past the token count zero. p = [ntok, Mp, pW, k, scale]
kernel void gv_pool(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                    constant uint *p [[buffer(30)]], uint g [[thread_position_in_grid]]) {
  uint ntok = p[0], Mp = p[1], pW = p[2], k = p[3];
  if (g >= Mp * 768u) return;
  uint tok = g / 768u, d = g % 768u;
  if (tok >= ntok) { y[g] = 0.0f; return; }
  uint gw = pW / k;
  uint kx = tok % gw, ky = tok / gw;
  float s = 0.0f;
  for (uint dy = 0u; dy < k; dy++) {
    for (uint dx = 0u; dx < k; dx++) {
      uint t = (ky * k + dy) * pW + kx * k + dx;
      s += x[ulong(t) * 768u + d];
    }
  }
  y[g] = s / float(k * k) * as_type<float>(p[4]);
}

// y = x W^T with W BF16 [N, K] read straight from the weights (no staging): x [M, K] FP32,
// y [M, N]; M, N multiples of 64. Relaxed precision (the tile multiplies in reduced
// precision, as MLX's BF16 path does). Grid: N / 64 groups across, M / 64 down, 128 threads.
// p = [M, N, K]
kernel void gv_linear(device float *x [[buffer(0)]], device bfloat *W [[buffer(1)]], device float *y [[buffer(2)]],
                      constant uint *p [[buffer(30)]], uint2 tg [[threadgroup_position_in_grid]]) {
  uint M = p[0], N = p[1], K = p[2];
  tensor<device float, dextents<int32_t, 2>, tensor_inline> A(x, dextents<int32_t, 2>(K, M));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> B(W, dextents<int32_t, 2>(K, N));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(y, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, GV_RELAXED);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mA = A.slice(0, tg.y * 64u);
  auto mB = B.slice(0, tg.x * 64u);
  auto mC = C.slice(tg.x * 64u, tg.y * 64u);
  op.run(mA, mB, mC);
}

// Register fragments for the fused attention: a SIMD group's 16 x 16 tile, 8 values a lane
// (rows fm and fm + 8, columns fn .. fn + 3), the layout the matmul2d cooperative tensors of
// a 16 x 32 x 16 execution_simdgroup product use (as MLX's steel NAX attention does).
typedef vec<float, 8> gv_frag;
typedef vec<half, 8> gv_hfrag;

static inline short2 gv_coord(ushort lane) {
  short qid = lane >> 2;
  short fm = (qid & 4) | ((lane >> 1) & 3);
  short fn = ((qid & 2) | (lane & 1)) * 4;
  return short2(fn, fm);
}

// A 16 x 16 tile of a row-major half matrix (rows of `stride`) at src.
static inline gv_hfrag gv_load(const device half *src, uint stride, short2 sc) {
  gv_hfrag f;
  #pragma clang loop unroll(full)
  for (short i = 0; i < 2; i++) {
    const device half *r = src + uint(sc.y + i * 8) * stride + sc.x;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; j++) f[i * 4 + j] = r[j];
  }
  return f;
}

// c0, c1 (16 x 16 each: the 16 x 32 product's halves) += a (16 x 16) b (16 x 32, as b0 b1;
// with TB each b is a 16 x 16 tile of b's transpose).
template <typename TA, bool TB>
static inline void gv_mma(thread gv_frag &c0, thread gv_frag &c1, thread const vec<TA, 8> &a,
                          thread const gv_hfrag &b0, thread const gv_hfrag &b1) {
  constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, TB, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<TA, half, float>();
  auto cb = op.template get_right_input_cooperative_tensor<TA, half, float>();
  auto cc = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ca)>, remove_addrspace_t<decltype(cb)>, float>();
  #pragma clang loop unroll(full)
  for (short i = 0; i < 8; i++) {
    ca[i] = a[i];
    cb[i] = b0[i];
    cb[8 + i] = b1[i];
    cc[i] = c0[i];
    cc[8 + i] = c1[i];
  }
  op.run(ca, cb, cc);
  #pragma clang loop unroll(full)
  for (short i = 0; i < 8; i++) {
    c0[i] = cc[i];
    c1[i] = cc[8 + i];
  }
}

// Fused bidirectional attention (scale 1), head_dim 64, all in registers: each SIMD group
// owns 16 queries of one head and walks the keys 32 at a time with an online softmax
// (no threadgroup memory, no barriers; the Tp x Tp scores are never written). Q, K, V
// head-major [Hh, Tp, 64] half (gv_heads_h); out [Tp, Hh * 64] clamped to [lo, hi] (o_proj's
// input range: gv_merge fused). Grid: Tp / 64 groups of 4 SIMD groups across, Hh down.
// p = [Tp, Hh, N, lo, hi]
kernel void gv_flash(device half *q [[buffer(0)]], device half *k [[buffer(1)]], device half *v [[buffer(2)]],
                     device float *out [[buffer(3)]], constant uint *p [[buffer(30)]],
                     uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
  uint Tp = p[0], Hh = p[1], N = p[2];
  uint h = tg.y;
  uint q0 = tg.x * 64u + sg * 16u;
  ulong ho = ulong(h) * Tp * 64u;
  short2 sc = gv_coord(lane);
  gv_hfrag qf[4];
  #pragma clang loop unroll(full)
  for (short d = 0; d < 4; d++) qf[d] = gv_load(q + ho + ulong(q0) * 64u + d * 16, 64u, sc);
  gv_frag of[4];
  #pragma clang loop unroll(full)
  for (short d = 0; d < 4; d++) of[d] = gv_frag(0.0f);
  float mrow[2] = {-INFINITY, -INFINITY};
  float lrow[2] = {0.0f, 0.0f};
  uint nk = (N + 31u) / 32u;
  for (uint kb = 0u; kb < nk; kb++) {
    const device half *kp = k + ho + ulong(kb) * 32u * 64u;
    const device half *vp = v + ho + ulong(kb) * 32u * 64u;
    gv_frag s0 = gv_frag(0.0f), s1 = gv_frag(0.0f);
    #pragma clang loop unroll(full)
    for (short d = 0; d < 4; d++) {
      gv_hfrag k0 = gv_load(kp + d * 16, 64u, sc);
      gv_hfrag k1 = gv_load(kp + 16u * 64u + d * 16, 64u, sc);
      gv_mma<half, true>(s0, s1, qf[d], k0, k1);
    }
    // mask keys past N
    if (kb * 32u + 32u > N) {
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; j++) {
        uint c0 = kb * 32u + sc.x + j;
        if (c0 >= N) { s0[j] = -INFINITY; s0[4 + j] = -INFINITY; }
        if (c0 + 16u >= N) { s1[j] = -INFINITY; s1[4 + j] = -INFINITY; }
      }
    }
    float factor[2];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; i++) {
      float m = max(max(max(s0[i * 4], s0[i * 4 + 1]), max(s0[i * 4 + 2], s0[i * 4 + 3])),
                    max(max(s1[i * 4], s1[i * 4 + 1]), max(s1[i * 4 + 2], s1[i * 4 + 3])));
      m = max(m, simd_shuffle_xor(m, ushort(1)));
      m = max(m, simd_shuffle_xor(m, ushort(8)));
      float mn = max(mrow[i], m);
      factor[i] = exp(mrow[i] - mn);
      mrow[i] = mn;
      float sum = 0.0f;
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; j++) {
        float e0 = exp(s0[i * 4 + j] - mn);
        float e1 = exp(s1[i * 4 + j] - mn);
        s0[i * 4 + j] = e0;
        s1[i * 4 + j] = e1;
        sum += e0 + e1;
      }
      sum += simd_shuffle_xor(sum, ushort(1));
      sum += simd_shuffle_xor(sum, ushort(8));
      lrow[i] = lrow[i] * factor[i] + sum;
    }
    #pragma clang loop unroll(full)
    for (short d = 0; d < 4; d++) {
      #pragma clang loop unroll(full)
      for (short i = 0; i < 2; i++) {
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; j++) of[d][i * 4 + j] *= factor[i];
      }
    }
    // O += P V: P's two 16-key halves times V's 16-key rows, 32 dims at a time
    #pragma clang loop unroll(full)
    for (short d = 0; d < 4; d += 2) {
      gv_hfrag v00 = gv_load(vp + d * 16, 64u, sc);
      gv_hfrag v01 = gv_load(vp + (d + 1) * 16, 64u, sc);
      gv_mma<float, false>(of[d], of[d + 1], s0, v00, v01);
      gv_hfrag v10 = gv_load(vp + 16u * 64u + d * 16, 64u, sc);
      gv_hfrag v11 = gv_load(vp + 16u * 64u + (d + 1) * 16, 64u, sc);
      gv_mma<float, false>(of[d], of[d + 1], s1, v10, v11);
    }
  }
  float lo = as_type<float>(p[3]), hi = as_type<float>(p[4]);
  #pragma clang loop unroll(full)
  for (short i = 0; i < 2; i++) {
    float inv = 1.0f / lrow[i];
    ulong ob = ulong(q0 + sc.y + i * 8) * Hh * 64u + h * 64u + sc.x;
    #pragma clang loop unroll(full)
    for (short d = 0; d < 4; d++) {
      #pragma clang loop unroll(full)
      for (short j = 0; j < 4; j++) out[ob + d * 16 + j] = clamp(of[d][i * 4 + j] * inv, lo, hi);
    }
  }
}

// dst rows d0 .. d0 + count = src rows s0 .. s0 + count (rows of h floats): image soft
// tokens into a text model's embeddings. p = [h, d0, s0, count]
kernel void gv_rows_copy(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                         constant uint *p [[buffer(30)]], uint g [[thread_position_in_grid]]) {
  uint h = p[0];
  if (g >= p[3] * h) return;
  uint r = g / h, d = g % h;
  dst[ulong(p[1] + r) * h + d] = src[ulong(p[2] + r) * h + d];
}
