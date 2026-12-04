// Qwen4-35B-A3B MoE (qwen4_moe / qwen4_exp) native Metal kernels (optimized).
// Compiled after K_GEMMA, K_QWEN, K_Q35 so bf(), ld4(), qwbf4(), nib4(),
// q35conv/qk/delta/qkv/agate/flseg/bflin, qwdeq8h/qwmmhh/qwflash/qwargp/qwargr
// are available alongside these Qwen4-specific kernels.

// ---- Vectorized, scale-factored affine dot products (group_size = 64) ----

// 8-bit affine dot: 16 bytes (16 weights = 1/4 of a 64-elem group) per uint4 load,
// algebraic factorization s_wx * sc + s_x * bi cuts scale/bias ops by 16x!
static inline float q4_dot8(const device uint *w, const device ushort *s, const device ushort *b,
                            const device float *x, uint words, uint lane) {
  const device uint4 *w4 = (const device uint4 *)w;
  uint quads = words >> 2;
  float a = 0.0f;
  for (uint q = lane; q < quads; q += 32u) {
    uint grp = q >> 2;
    float sc = bf(s[grp]), bi = bf(b[grp]);
    uint4 v = w4[q];
    uint base = q << 4;
    float4 x0 = ld4(x + base);
    float4 x1 = ld4(x + base + 4u);
    float4 x2 = ld4(x + base + 8u);
    float4 x3 = ld4(x + base + 12u);
    float4 f0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24));
    float4 f1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24));
    float4 f2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24));
    float4 f3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24));
    float swx = dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3);
    float4 sx4 = x0 + x1 + x2 + x3;
    float sx = sx4.x + sx4.y + sx4.z + sx4.w;
    a += swx * sc + sx * bi;
  }
  return simd_sum(a);
}

// 4-bit affine dot: 8 bytes (16 weights = 1/4 of a 64-elem group) per uint2 load,
// factored s_wx * sc + s_x * bi!
static inline float q4_dot4(const device uint *w, const device ushort *s, const device ushort *b,
                            const device float *x, uint words, uint lane) {
  const device uint2 *w2 = (const device uint2 *)w;
  uint pairs = words >> 1;
  float a = 0.0f;
  for (uint q = lane; q < pairs; q += 32u) {
    uint grp = q >> 2;
    float sc = bf(s[grp]), bi = bf(b[grp]);
    uint2 v = w2[q];
    uint base = q << 4;
    float4 x0 = ld4(x + base);
    float4 x1 = ld4(x + base + 4u);
    float4 x2 = ld4(x + base + 8u);
    float4 x3 = ld4(x + base + 12u);
    float swx = dot(nib4(v.x), x0) + dot(nib4(v.x >> 16), x1)
              + dot(nib4(v.y), x2) + dot(nib4(v.y >> 16), x3);
    float4 sx4 = x0 + x1 + x2 + x3;
    float sx = sx4.x + sx4.y + sx4.z + sx4.w;
    a += swx * sc + sx * bi;
  }
  return simd_sum(a);
}

// 5-bit affine dot (group_size=64 -> 10 uint32 = 40 bytes = 8 chunks of 5 bytes = 64 values),
// branchless unpack + scale-factored!
static inline float q4_dot5(const device uchar *wb, const device ushort *s, const device ushort *b,
                            const device float *x, uint chunks, uint lane) {
  float a = 0.0f;
  for (uint ch = lane; ch < chunks; ch += 32u) {
    uint grp = ch >> 3;
    float sc = bf(s[grp]), bi = bf(b[grp]);
    const device uchar *p = wb + ulong(ch) * 5ul;
    uint lo = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
    uint hi = uint(p[4]);
    float4 v0 = float4(float(lo & 31u), float((lo >> 5) & 31u),
                       float((lo >> 10) & 31u), float((lo >> 15) & 31u));
    float4 v1 = float4(float((lo >> 20) & 31u), float((lo >> 25) & 31u),
                       float(((lo >> 30) | (hi << 2)) & 31u), float((hi >> 3) & 31u));
    uint base = ch << 3;
    float4 x0 = ld4(x + base);
    float4 x1 = ld4(x + base + 4u);
    float4 sx4 = x0 + x1;
    a += (dot(v0, x0) + dot(v1, x1)) * sc + (sx4.x + sx4.y + sx4.z + sx4.w) * bi;
  }
  return simd_sum(a);
}

// 16-lane sub-SIMD sum (used for K=256 uint4 dots where 16 lanes cover all 256 elements with 0 idle lanes!)
static inline float simd_sum16(float v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

// ---- Embeddings (8-bit affine, tiled hc times into hyper-connection state) ----

// Single token: p = [H, id, hc]
kernel void q4_emb8(device const uint *w [[buffer(0)]], device const ushort *s [[buffer(1)]],
                    device const ushort *b [[buffer(2)]], device float *out [[buffer(3)]],
                    constant uint *p [[buffer(30)]], uint i [[thread_position_in_grid]]) {
  uint H = p[0], id = p[1], hc = p[2];
  uint words = H >> 2, grp_per = H >> 6;
  uint wi = i >> 2, sub = (i & 3u) << 3;
  uint grp = i >> 6;
  uint v = (w[ulong(id) * words + wi] >> sub) & 255u;
  float val = float(v) * bf(s[ulong(id) * grp_per + grp]) + bf(b[ulong(id) * grp_per + grp]);
  for (uint c = 0; c < hc; c++) out[c * H + i] = val;
}

// Batch of n tokens: p = [H, n, hc]; grid = n * H
kernel void q4_emb8b(device const uint *w [[buffer(0)]], device const ushort *s [[buffer(1)]],
                     device const ushort *b [[buffer(2)]], device const uint *ids [[buffer(3)]],
                     device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                     uint g [[thread_position_in_grid]]) {
  uint H = p[0], hc = p[2];
  uint pp = g / H, i = g % H;
  uint id = ids[pp];
  uint words = H >> 2, grp_per = H >> 6;
  uint wi = i >> 2, sub = (i & 3u) << 3;
  uint grp = i >> 6;
  uint v = (w[ulong(id) * words + wi] >> sub) & 255u;
  float val = float(v) * bf(s[ulong(id) * grp_per + grp]) + bf(b[ulong(id) * grp_per + grp]);
  for (uint c = 0; c < hc; c++) out[(pp * hc + c) * H + i] = val;
}

// ---- Group RMSNorm (n * hc groups of size D) ----
// Grid: gx = 32, gy = n * hc, group_width = 32. p = [D, hc, eps]
kernel void q4_grms(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                    device float *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                    uint2 t [[thread_position_in_grid]]) {
  uint D = p[0], hc = p[1];
  uint row = t.y, c = row % hc;
  const device float *xr = x + ulong(row) * D;
  const device ushort *wr = w + ulong(c) * D;
  device float *orow = out + ulong(row) * D;
  float ss = 0.0f;
  for (uint i = t.x * 4u; i < D; i += 128u) { float4 v = ld4(xr + i); ss += dot(v, v); }
  ss = simd_sum(ss);
  float r = rsqrt(ss / float(D) + as_type<float>(p[2]));
  for (uint i = t.x * 4u; i < D; i += 128u) {
    *(device packed_float4 *)(orow + i) = packed_float4(ld4(xr + i) * r * qwbf4(wr + i));
  }
}

// ---- Hyper-Connection GatedResidual ----

// Down projection + silu(low/hc) + 2*sigmoid(inj/hc)
// Single token: 4 SIMD groups (128 threads) -> 4 rows per TG.
// Grid: gx = 128, gy = (rows + 3) / 4, gw = 128. p = [K(=hc*D), lowrank, rows(=lowrank+hc or lowrank), hc]
kernel void q4_hc_down(device const uint *w [[buffer(0)]], device const ushort *s [[buffer(1)]],
                       device const ushort *b [[buffer(2)]], device const float *normed [[buffer(3)]],
                       device float *low [[buffer(4)]], device float *inj [[buffer(5)]],
                       constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint K = p[0], lowrank = p[1], rows = p[2], hc = p[3];
  uint row = gt.y * 4u + sg;
  if (row >= rows) return;
  uint words = K >> 2, grp = K >> 6;
  float v = q4_dot8(w + ulong(row) * words, s + ulong(row) * grp, b + ulong(row) * grp, normed, words, lane);
  if (lane == 0u) {
    float sc = v / float(hc);
    if (row < lowrank) {
      low[row] = sc / (1.0f + exp(-sc));
    } else {
      inj[row - lowrank] = 2.0f / (1.0f + exp(-sc));
    }
  }
}

// Batched hc_down activation after GEMM raw[n, rows] -> low[n, lowrank], inj[n, hc]
// Grid: gx = n * rows. p = [lowrank, rows, hc]
kernel void q4_hc_down_actb(device const float *raw [[buffer(0)]], device float *low [[buffer(1)]],
                            device float *inj [[buffer(2)]], constant uint *p [[buffer(30)]],
                            uint g [[thread_position_in_grid]]) {
  uint lowrank = p[0], rows = p[1], hc = p[2];
  uint pp = g / rows, row = g % rows;
  float sc = raw[g] / float(hc);
  if (row < lowrank) {
    low[pp * lowrank + row] = sc / (1.0f + exp(-sc));
  } else {
    inj[pp * hc + (row - lowrank)] = 2.0f / (1.0f + exp(-sc));
  }
}

// 2x-occupancy FUSED hc_up + sigmoid + weighted average over hc=4 streams!
// For lowrank=256 (16 uint4s), 16 lanes cover all 256 elements with ZERO idle lanes:
// half 0 (lanes 0..15) computes streams 0 & 2, half 1 (lanes 16..31) computes streams 1 & 3 in parallel!
// Grid: gx = 128, gy = (D + 3) / 4, gw = 128. p = [D, lowrank, hc]
kernel void q4_hc_up_mix(device const uint *w [[buffer(0)]], device const ushort *s [[buffer(1)]],
                         device const ushort *b [[buffer(2)]], device const float *low [[buffer(3)]],
                         device const float *normed [[buffer(4)]], device float *mixed [[buffer(5)]],
                         constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint D = p[0], lowrank = p[1], hc = p[2];
  uint d = gt.y * 4u + sg;
  if (d >= D) return;
  uint words = lowrank >> 2, grp = lowrank >> 6;
  if (lowrank == 256u && hc == 4u) {
    uint half_id = lane >> 4;
    uint sub = lane & 15u;
    uint base = sub << 4;
    float4 x0 = ld4(low + base);
    float4 x1 = ld4(low + base + 4u);
    float4 x2 = ld4(low + base + 8u);
    float4 x3 = ld4(low + base + 12u);
    float4 sx4 = x0 + x1 + x2 + x3;
    float sx = sx4.x + sx4.y + sx4.z + sx4.w;
    uint gidx = sub >> 2;
    // Stream cA = half_id (0 or 1), Stream cB = half_id + 2 (2 or 3)
    uint rA = half_id * D + d;
    uint rB = (half_id + 2u) * D + d;
    uint4 vA = ((const device uint4 *)(w + ulong(rA) * words))[sub];
    float scA = bf(s[ulong(rA) * grp + gidx]), biA = bf(b[ulong(rA) * grp + gidx]);
    float swxA = dot(float4(float(vA.x & 255u), float((vA.x >> 8) & 255u), float((vA.x >> 16) & 255u), float(vA.x >> 24)), x0)
               + dot(float4(float(vA.y & 255u), float((vA.y >> 8) & 255u), float((vA.y >> 16) & 255u), float(vA.y >> 24)), x1)
               + dot(float4(float(vA.z & 255u), float((vA.z >> 8) & 255u), float((vA.z >> 16) & 255u), float(vA.z >> 24)), x2)
               + dot(float4(float(vA.w & 255u), float((vA.w >> 8) & 255u), float((vA.w >> 16) & 255u), float(vA.w >> 24)), x3);
    float uA = simd_sum16(swxA * scA + sx * biA);

    uint4 vB = ((const device uint4 *)(w + ulong(rB) * words))[sub];
    float scB = bf(s[ulong(rB) * grp + gidx]), biB = bf(b[ulong(rB) * grp + gidx]);
    float swxB = dot(float4(float(vB.x & 255u), float((vB.x >> 8) & 255u), float((vB.x >> 16) & 255u), float(vB.x >> 24)), x0)
               + dot(float4(float(vB.y & 255u), float((vB.y >> 8) & 255u), float((vB.y >> 16) & 255u), float(vB.y >> 24)), x1)
               + dot(float4(float(vB.z & 255u), float((vB.z >> 8) & 255u), float((vB.z >> 16) & 255u), float(vB.z >> 24)), x2)
               + dot(float4(float(vB.w & 255u), float((vB.w >> 8) & 255u), float((vB.w >> 16) & 255u), float(vB.w >> 24)), x3);
    float uB = simd_sum16(swxB * scB + sx * biB);

    float part = (1.0f / (1.0f + exp(-uA))) * normed[rA] + (1.0f / (1.0f + exp(-uB))) * normed[rB];
    float other = simd_shuffle_xor(part, 16u);
    if (lane == 0u) mixed[d] = (part + other) * 0.25f;
    return;
  }
  float sum = 0.0f;
  for (uint c = 0u; c < hc; c++) {
    uint row = c * D + d;
    float u = q4_dot8(w + ulong(row) * words, s + ulong(row) * grp, b + ulong(row) * grp, low, words, lane);
    if (lane == 0u) sum += (1.0f / (1.0f + exp(-u))) * normed[row];
  }
  if (lane == 0u) mixed[d] = sum / float(hc);
}

// Batched hc_up_mix after GEMM up_raw[n, hc*D] -> mixed[n, D]
// Grid: gx = n * D. p = [D, hc]
kernel void q4_hc_up_mixb(device const float *up_raw [[buffer(0)]], device const float *normed [[buffer(1)]],
                          device float *mixed [[buffer(2)]], constant uint *p [[buffer(30)]],
                          uint g [[thread_position_in_grid]]) {
  uint D = p[0], hc = p[1];
  uint pp = g / D, d = g % D;
  uint base = pp * hc * D;
  float sum = 0.0f;
  for (uint c = 0u; c < hc; c++) {
    uint idx = base + c * D + d;
    float gate = 1.0f / (1.0f + exp(-up_raw[idx]));
    sum += gate * normed[idx];
  }
  mixed[g] = sum / float(hc);
}

// Batched _inject: H[pp, c, d] += x[pp, d] * inj[pp, c]. Grid: gx = n * D. p = [D, hc]
kernel void q4_injectb(device float *H [[buffer(0)]], device const float *x [[buffer(1)]],
                       device const float *inj [[buffer(2)]], constant uint *p [[buffer(30)]],
                       uint g [[thread_position_in_grid]]) {
  uint D = p[0], hc = p[1];
  uint pp = g / D, d = g % D;
  float xv = x[g];
  for (uint c = 0u; c < hc; c++) {
    H[(pp * hc + c) * D + d] += xv * inj[pp * hc + c];
  }
}

// ---- Fast 4-rows/TG 8-bit Affine MatVec & Fused Multi-Output Projections ----

// General 8-bit matvec: Grid gx = 128, gy = (rows + 3) / 4, gw = 128. p = [K, rows]
kernel void q4_lin8(device const uint *w [[buffer(0)]], device const ushort *s [[buffer(1)]],
                    device const ushort *b [[buffer(2)]], device const float *x [[buffer(3)]],
                    device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                    uint2 gt [[thread_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  uint K = p[0], rows = p[1];
  uint row = gt.y * 4u + sg;
  if (row >= rows) return;
  uint words = K >> 2, grp = K >> 6;
  float v = q4_dot8(w + ulong(row) * words, s + ulong(row) * grp, b + ulong(row) * grp, x, words, lane);
  if (lane == 0u) out[row] = v;
}

// Batched 8-bit matvec for small-N projections during prefill:
// Grid: gx = 32, gy = n * rows, gw = 32. p = [K, rows]
kernel void q4_lin8b(device const uint *w [[buffer(0)]], device const ushort *s [[buffer(1)]],
                     device const ushort *b [[buffer(2)]], device const float *x [[buffer(3)]],
                     device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                     uint2 t [[thread_position_in_grid]]) {
  uint K = p[0], rows = p[1];
  uint pp = t.y / rows, row = t.y % rows;
  uint words = K >> 2, grp = K >> 6;
  float v = q4_dot8(w + ulong(row) * words, s + ulong(row) * grp, b + ulong(row) * grp,
                    x + ulong(pp) * K, words, t.x);
  if (t.x == 0u) out[ulong(pp) * rows + row] = v;
}

// Fused 8-bit matvec + _inject into H[hc, D]:
// Grid: gx = 128, gy = (D + 3) / 4, gw = 128. p = [K, D, hc]
kernel void q4_lin8_inject(device const uint *w [[buffer(0)]], device const ushort *s [[buffer(1)]],
                           device const ushort *b [[buffer(2)]], device const float *x [[buffer(3)]],
                           device const float *inj [[buffer(4)]], device float *H [[buffer(5)]],
                           constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint K = p[0], D = p[1], hc = p[2];
  uint row = gt.y * 4u + sg;
  if (row >= D) return;
  uint words = K >> 2, grp = K >> 6;
  float v = q4_dot8(w + ulong(row) * words, s + ulong(row) * grp, b + ulong(row) * grp, x, words, lane);
  if (lane == 0u) {
    for (uint c = 0u; c < hc; c++) H[c * D + row] += v * inj[c];
  }
}

// Fused 4-output 8-bit linear for Gated DeltaNet (qkv, z, a, b in one dispatch):
// Grid: gx = 128, gy = (tot + 3) / 4, gw = 128. p = [K, n0, n1, n2, tot]
kernel void q4_lin8_4(device const uint *w0 [[buffer(0)]], device const ushort *s0 [[buffer(1)]], device const ushort *b0 [[buffer(2)]],
                      device const uint *w1 [[buffer(3)]], device const ushort *s1 [[buffer(4)]], device const ushort *b1 [[buffer(5)]],
                      device const uint *w2 [[buffer(6)]], device const ushort *s2 [[buffer(7)]], device const ushort *b2 [[buffer(8)]],
                      device const uint *w3 [[buffer(9)]], device const ushort *s3 [[buffer(10)]], device const ushort *b3 [[buffer(11)]],
                      device const float *x [[buffer(12)]], device float *o0 [[buffer(13)]], device float *o1 [[buffer(14)]],
                      device float *o2 [[buffer(15)]], device float *o3 [[buffer(16)]],
                      constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint K = p[0], n0 = p[1], n1 = p[2], n2 = p[3], tot = p[4];
  uint row = gt.y * 4u + sg;
  if (row >= tot) return;
  uint words = K >> 2, grp = K >> 6;
  if (row < n0) {
    float v = q4_dot8(w0 + ulong(row) * words, s0 + ulong(row) * grp, b0 + ulong(row) * grp, x, words, lane);
    if (lane == 0u) o0[row] = v;
  } else if (row < n0 + n1) {
    uint r = row - n0;
    float v = q4_dot8(w1 + ulong(r) * words, s1 + ulong(r) * grp, b1 + ulong(r) * grp, x, words, lane);
    if (lane == 0u) o1[r] = v;
  } else if (row < n0 + n1 + n2) {
    uint r = row - n0 - n1;
    float v = q4_dot8(w2 + ulong(r) * words, s2 + ulong(r) * grp, b2 + ulong(r) * grp, x, words, lane);
    if (lane == 0u) o2[r] = v;
  } else {
    uint r = row - n0 - n1 - n2;
    float v = q4_dot8(w3 + ulong(r) * words, s3 + ulong(r) * grp, b3 + ulong(r) * grp, x, words, lane);
    if (lane == 0u) o3[r] = v;
  }
}

// Fused 3-output 8-bit linear for Attention (q, k, v in one dispatch):
// Grid: gx = 128, gy = (tot + 3) / 4, gw = 128. p = [K, n0, n1, tot]
kernel void q4_lin8_3(device const uint *w0 [[buffer(0)]], device const ushort *s0 [[buffer(1)]], device const ushort *b0 [[buffer(2)]],
                      device const uint *w1 [[buffer(3)]], device const ushort *s1 [[buffer(4)]], device const ushort *b1 [[buffer(5)]],
                      device const uint *w2 [[buffer(6)]], device const ushort *s2 [[buffer(7)]], device const ushort *b2 [[buffer(8)]],
                      device const float *x [[buffer(9)]], device float *o0 [[buffer(10)]],
                      device float *o1 [[buffer(11)]], device float *o2 [[buffer(12)]],
                      constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint K = p[0], n0 = p[1], n1 = p[2], tot = p[3];
  uint row = gt.y * 4u + sg;
  if (row >= tot) return;
  uint words = K >> 2, grp = K >> 6;
  if (row < n0) {
    float v = q4_dot8(w0 + ulong(row) * words, s0 + ulong(row) * grp, b0 + ulong(row) * grp, x, words, lane);
    if (lane == 0u) o0[row] = v;
  } else if (row < n0 + n1) {
    uint r = row - n0;
    float v = q4_dot8(w1 + ulong(r) * words, s1 + ulong(r) * grp, b1 + ulong(r) * grp, x, words, lane);
    if (lane == 0u) o1[r] = v;
  } else {
    uint r = row - n0 - n1;
    float v = q4_dot8(w2 + ulong(r) * words, s2 + ulong(r) * grp, b2 + ulong(r) * grp, x, words, lane);
    if (lane == 0u) o2[r] = v;
  }
}

// ---- Qwen4 Gated DeltaNet RMSNormGated with SIGMOID activation ----
// Works for both single token (gy = Hv) and batch (gy = n * Hv).
// Grid: gx = 32, gy = n * Hv, gw = 32. p = [Dv, eps]
kernel void q4_gnorm_sig(device const float *y [[buffer(0)]], device const float *z [[buffer(1)]],
                         device const ushort *w [[buffer(2)]], device float *out [[buffer(3)]],
                         constant uint *p [[buffer(30)]], uint2 t [[thread_position_in_grid]]) {
  uint Dv = p[0];
  const device float *v = y + ulong(t.y) * Dv;
  const device float *zz = z + ulong(t.y) * Dv;
  device float *oo = out + ulong(t.y) * Dv;
  float ss = 0.0f;
  for (uint i = t.x * 4u; i < Dv; i += 128u) { float4 a = ld4(v + i); ss += dot(a, a); }
  ss = simd_sum(ss);
  float r = rsqrt(ss / float(Dv) + as_type<float>(p[1]));
  for (uint i = t.x * 4u; i < Dv; i += 128u) {
    float4 g = ld4(zz + i);
    g = 1.0f / (1.0f + exp(-g));
    *(device packed_float4 *)(oo + i) = packed_float4(g * ld4(v + i) * r * qwbf4(w + i));
  }
}

// ---- Single-Layer PLE Gate + Dilated Short Conv (k=4, dilation=3, state_len=9) ----

// Step 1: gated[pp, c, d] = sigmoid(sqrt(max(|dot(key,query)/sqrt(D)|, 1e-6))*sign) * val[pp, d]
// Grid: gx = 32, gy = n * hc, gw = 32. p = [D, hc]
kernel void q4_ple_gate(device const float *key [[buffer(0)]], device const float *query [[buffer(1)]],
                        device const float *val [[buffer(2)]], device float *gated [[buffer(3)]],
                        constant uint *p [[buffer(30)]], uint2 t [[thread_position_in_grid]]) {
  uint D = p[0], hc = p[1];
  uint row = t.y, pp = row / hc;
  const device float *kr = key + ulong(row) * D;
  const device float *qr = query + ulong(row) * D;
  const device float *vr = val + ulong(pp) * D;
  device float *gr = gated + ulong(row) * D;
  float acc = 0.0f;
  for (uint i = t.x * 4u; i < D; i += 128u) acc += dot(ld4(kr + i), ld4(qr + i));
  float g = simd_sum(acc) * rsqrt(float(D));
  float sg = (g >= 0.0f ? 1.0f : -1.0f) * sqrt(max(fabs(g), 1e-6f));
  float sig = 1.0f / (1.0f + exp(-sg));
  for (uint i = t.x * 4u; i < D; i += 128u) {
    *(device packed_float4 *)(gr + i) = packed_float4(ld4(vr + i) * sig);
  }
}

// Step 2 (single token): dilated causal depthwise conv1d (k=4, dilation=3) on norm_conv(gated)
// Grid: gx = C (= hc * D). p = [C, pos]
kernel void q4_ple_conv(device const float *gated [[buffer(0)]], device const float *normed [[buffer(1)]],
                        device float *st [[buffer(2)]], device const ushort *cw [[buffer(3)]],
                        device float *H [[buffer(4)]], constant uint *p [[buffer(30)]],
                        uint c [[thread_position_in_grid]]) {
  uint C = p[0], pos = p[1];
  uint s0 = pos % 9u, s1 = (pos + 3u) % 9u, s2 = (pos + 6u) % 9u;
  float x0 = pos >= 9u ? st[ulong(s0) * C + c] : 0.0f;
  float x1 = pos >= 6u ? st[ulong(s1) * C + c] : 0.0f;
  float x2 = pos >= 3u ? st[ulong(s2) * C + c] : 0.0f;
  float x3 = normed[c];
  float v = bf(cw[c * 4u]) * x0 + bf(cw[c * 4u + 1u]) * x1
          + bf(cw[c * 4u + 2u]) * x2 + bf(cw[c * 4u + 3u]) * x3;
  st[ulong(s0) * C + c] = x3;
  H[c] += gated[c] + v / (1.0f + exp(-v));
}

// Step 2 (batch of n tokens starting at p0): Grid gx = C. p = [C, p0, n]
kernel void q4_ple_convb(device const float *gated [[buffer(0)]], device const float *normed [[buffer(1)]],
                         device float *st [[buffer(2)]], device const ushort *cw [[buffer(3)]],
                         device float *H [[buffer(4)]], constant uint *p [[buffer(30)]],
                         uint c [[thread_position_in_grid]]) {
  uint C = p[0], p0 = p[1], n = p[2];
  float w0 = bf(cw[c * 4u]), w1 = bf(cw[c * 4u + 1u]), w2 = bf(cw[c * 4u + 2u]), w3 = bf(cw[c * 4u + 3u]);
  for (uint pp = 0u; pp < n; pp++) {
    uint pos = p0 + pp;
    uint s0 = pos % 9u, s1 = (pos + 3u) % 9u, s2 = (pos + 6u) % 9u;
    float x0 = pos >= 9u ? st[ulong(s0) * C + c] : 0.0f;
    float x1 = pos >= 6u ? st[ulong(s1) * C + c] : 0.0f;
    float x2 = pos >= 3u ? st[ulong(s2) * C + c] : 0.0f;
    uint idx = ulong(pp) * C + c;
    float x3 = normed[idx];
    float v = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
    st[ulong(s0) * C + c] = x3;
    H[idx] += gated[idx] + v / (1.0f + exp(-v));
  }
}

// ---- Sparse MoE (256 experts Top-8 renormalized softmax, 4-bit gate/up, 5-bit down, 8-bit shared) ----

// 32-lane parallel SIMD Top-K selection + renormalized softmax over Top-K logits!
// Each of 32 lanes holds E/32 (8) scores in registers; K=8 rounds of simd_max pick Top-8 in ~1 us!
// Grid: gx = 32, gy = n, gw = 32. p = [experts, top_k]
kernel void q4_top8_soft(device const float *logits [[buffer(0)]], device uint *sel_i [[buffer(1)]],
                         device float *sel_w [[buffer(2)]], constant uint *p [[buffer(30)]],
                         uint2 t [[thread_position_in_grid]]) {
  uint E = p[0], K = p[1], pp = t.y, lane = t.x;
  const device float *sc = logits + ulong(pp) * E;
  device uint *oi = sel_i + ulong(pp) * K;
  device float *ow = sel_w + ulong(pp) * K;
  uint stride = (E + 31u) >> 5;  // 8 for E=256
  float vals[8];
  for (uint j = 0u; j < stride; j++) {
    uint e = lane * stride + j;
    vals[j] = e < E ? sc[e] : -1e30f;
  }
  float best_v[8];
  uint best_i[8];
  for (uint k = 0u; k < K; k++) {
    float lm = -1e30f;
    uint le = 0u;
    for (uint j = 0u; j < stride; j++) {
      if (vals[j] > lm) { lm = vals[j]; le = lane * stride + j; }
    }
    float gm = simd_max(lm);
    // Tie-break deterministically by smallest expert index
    uint cand = (lm == gm) ? le : 0xFFFFFFFFu;
    uint win = simd_min(cand);
    best_v[k] = gm;
    best_i[k] = win;
    if (win >= lane * stride && win < (lane + 1u) * stride) {
      vals[win - lane * stride] = -1e30f;
    }
  }
  if (lane == 0u) {
    float mx = best_v[0], sm = 0.0f;
    for (uint k = 0u; k < K; k++) { best_v[k] = exp(best_v[k] - mx); sm += best_v[k]; }
    float inv = 1.0f / sm;
    for (uint k = 0u; k < K; k++) { oi[k] = best_i[k]; ow[k] = best_v[k] * inv; }
  }
}

// Batched BF16 router for prefill: Grid gx = 128, gy = (n * E + 3) / 4, gw = 128. p = [K, E, n]
kernel void q4_bflinb(device const uint *w [[buffer(0)]], device const float *x [[buffer(1)]],
                      device float *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                      uint2 gt [[thread_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  uint K = p[0], E = p[1], n = p[2];
  uint id = gt.y * 4u + sg;
  if (id >= n * E) return;
  uint pp = id / E, row = id % E;
  uint pairs = K >> 2;
  const device uint2 *wr = (const device uint2 *)(w + ulong(row) * (K >> 1));
  const device float *xr = x + ulong(pp) * K;
  float acc = 0.0f;
  for (uint i = lane; i < pairs; i += 32u) {
    uint2 v = wr[i];
    float4 wf = float4(as_type<float>((v.x & 0xFFFFu) << 16), as_type<float>(v.x & 0xFFFF0000u),
                       as_type<float>((v.y & 0xFFFFu) << 16), as_type<float>(v.y & 0xFFFF0000u));
    acc += dot(wf, ld4(xr + (i << 2)));
  }
  acc = simd_sum(acc);
  if (lane == 0u) out[id] = acc;
}

// FUSED 4-bit switch_mlp.gate_proj + up_proj + SiLU for Top-K experts (decode n=1)!
// Grid: gx = 128, gy = (n * top_k * inter + 3) / 4, gw = 128. p = [H, inter, top_k, n]
kernel void q4_moe_gu4(device const uint *wg [[buffer(0)]], device const ushort *sg [[buffer(1)]], device const ushort *bg [[buffer(2)]],
                       device const uint *wu [[buffer(3)]], device const ushort *su [[buffer(4)]], device const ushort *bu [[buffer(5)]],
                       device const uint *sel_i [[buffer(6)]], device const float *x [[buffer(7)]],
                       device float *ff [[buffer(8)]], constant uint *p [[buffer(30)]],
                       uint2 gt [[thread_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  uint H = p[0], I = p[1], K = p[2], n = p[3];
  uint id = gt.y * 4u + sgid;
  if (id >= n * K * I) return;
  uint slot = id / I, r = id % I;
  uint pp = slot / K;
  uint e = sel_i[slot];
  uint words = H >> 3, grp = H >> 6;
  ulong row_idx = ulong(e) * I + r;
  const device float *xr = x + ulong(pp) * H;
  float g = q4_dot4(wg + row_idx * words, sg + row_idx * grp, bg + row_idx * grp, xr, words, lane);
  float u = q4_dot4(wu + row_idx * words, su + row_idx * grp, bu + row_idx * grp, xr, words, lane);
  if (lane == 0u) ff[id] = (g / (1.0f + exp(-g))) * u;
}

// FUSED 8-bit shared_expert gate + up + SiLU + shared_expert_gate scalar (decode)!
// Grid: gx = 128, gy = (n * (SI + 1) + 3) / 4, gw = 128. p = [H, SI, n]
kernel void q4_shmlp8(device const uint *wg [[buffer(0)]], device const ushort *sg [[buffer(1)]], device const ushort *bg [[buffer(2)]],
                      device const uint *wu [[buffer(3)]], device const ushort *su [[buffer(4)]], device const ushort *bu [[buffer(5)]],
                      device const uint *wsg [[buffer(6)]], device const ushort *ssg [[buffer(7)]], device const ushort *bsg [[buffer(8)]],
                      device const float *x [[buffer(9)]], device float *sff [[buffer(10)]],
                      device float *sg1 [[buffer(11)]], constant uint *p [[buffer(30)]],
                      uint2 gt [[thread_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  uint H = p[0], SI = p[1], n = p[2];
  uint stride = SI + 1u;
  uint id = gt.y * 4u + sgid;
  if (id >= n * stride) return;
  uint pp = id / stride, r = id % stride;
  uint words = H >> 2, grp = H >> 6;
  const device float *xr = x + ulong(pp) * H;
  if (r < SI) {
    float g = q4_dot8(wg + ulong(r) * words, sg + ulong(r) * grp, bg + ulong(r) * grp, xr, words, lane);
    float u = q4_dot8(wu + ulong(r) * words, su + ulong(r) * grp, bu + ulong(r) * grp, xr, words, lane);
    if (lane == 0u) sff[ulong(pp) * SI + r] = (g / (1.0f + exp(-g))) * u;
  } else {
    float v = q4_dot8(wsg, ssg, bsg, xr, words, lane);
    if (lane == 0u) sg1[pp] = 1.0f / (1.0f + exp(-v));
  }
}

// FUSED 5-bit switch_mlp.down_proj (Top-K weighted sum) + 8-bit shared_expert.down_proj * sg1 + _inject into H!
// Works for 1 or n tokens! Grid: gx = 128, gy = (n * H + 3) / 4, gw = 128. p = [H, I, SI, top_k, hc, n]
kernel void q4_moe_down5_sh_inject(device const uchar *wd [[buffer(0)]], device const ushort *sd [[buffer(1)]], device const ushort *bd [[buffer(2)]],
                                   device const uint *wsd [[buffer(3)]], device const ushort *ssd [[buffer(4)]], device const ushort *bsd [[buffer(5)]],
                                   device const uint *sel_i [[buffer(6)]], device const float *sel_w [[buffer(7)]],
                                   device const float *ff [[buffer(8)]], device const float *sff [[buffer(9)]],
                                   device const float *sg1 [[buffer(10)]], device const float *inj [[buffer(11)]],
                                   device float *Hbuf [[buffer(12)]], constant uint *p [[buffer(30)]],
                                   uint2 gt [[thread_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  uint H = p[0], I = p[1], SI = p[2], K = p[3], hc = p[4], n = p[5];
  uint id = gt.y * 4u + sgid;
  if (id >= n * H) return;
  uint pp = id / H, r = id % H;
  uint chunks = I >> 3;
  uint row_bytes = chunks * 5u;
  uint grp_d = I >> 6;
  float acc = 0.0f;
  for (uint k = 0u; k < K; k++) {
    uint slot = pp * K + k;
    uint e = sel_i[slot];
    ulong row_idx = ulong(e) * H + r;
    float d = q4_dot5(wd + row_idx * row_bytes, sd + row_idx * grp_d, bd + row_idx * grp_d,
                      ff + ulong(slot) * I, chunks, lane);
    if (lane == 0u) acc += sel_w[slot] * d;
  }
  uint swords = SI >> 2, sgrp = SI >> 6;
  float sh = q4_dot8(wsd + ulong(r) * swords, ssd + ulong(r) * sgrp, bsd + ulong(r) * sgrp,
                     sff + ulong(pp) * SI, swords, lane);
  if (lane == 0u) {
    float tot = acc + sg1[pp] * sh;
    for (uint c = 0u; c < hc; c++) {
      Hbuf[(pp * hc + c) * H + r] += tot * inj[pp * hc + c];
    }
  }
}

// ---- Grouped Prefill MoE using Apple Metal 4 TensorOps (matmul2d) ----

// Group all n*K expert assignments by expert e in 0..E-1 (1 TG of 256 threads = 1 thread per expert!)
// Produces x_off[E], x_cnt[E], x_slot[n*K] (sorted slot indices), and x_inv[n*K] (slot -> grouped pos).
// Grid: gx = 256, gy = 1, gw = 256. p = [E, total_slots(=n*K)]
kernel void q4_xgroup(device const uint *sel_i [[buffer(0)]], device uint *x_off [[buffer(1)]],
                      device uint *x_cnt [[buffer(2)]], device uint *x_slot [[buffer(3)]],
                      device uint *x_inv [[buffer(4)]], constant uint *p [[buffer(30)]],
                      uint e [[thread_index_in_threadgroup]]) {
  uint E = p[0], tot = p[1];
  threadgroup uint cnts[256];
  threadgroup uint offs[256];
  uint c = 0u;
  if (e < E) {
    for (uint s = 0u; s < tot; s++) {
      if (sel_i[s] == e) c++;
    }
  }
  cnts[e] = c;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (e == 0u) {
    uint run = 0u;
    for (uint i = 0u; i < E; i++) {
      offs[i] = run;
      run += cnts[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (e < E) {
    uint base = offs[e];
    x_off[e] = base;
    x_cnt[e] = c;
    uint w = 0u;
    for (uint s = 0u; s < tot; s++) {
      if (sel_i[s] == e) {
        x_slot[base + w] = s;
        x_inv[s] = base + w;
        w++;
      }
    }
  }
}

// Gather float x[n, H] -> grouped half xgh[n*K, H] (vectorized float4 -> half4).
// Grid: gx = (n * K * H) / 4. p = [H, K]
kernel void q4_xgatherh(device const float *x [[buffer(0)]], device const uint *x_slot [[buffer(1)]],
                        device half *xgh [[buffer(2)]], constant uint *p [[buffer(30)]],
                        uint g [[thread_position_in_grid]]) {
  uint H4 = p[0] >> 2, K = p[1];
  uint gi = g / H4, col4 = g % H4;
  uint tok = x_slot[gi] / K;
  *(device packed_half4 *)(xgh + ulong(g) * 4ul) = packed_half4(half4(ld4(x + (ulong(tok) * H4 + col4) * 4ul)));
}

// Fused 4-bit in-threadgroup dequant + hardware simdgroup_half8x8 grouped GEMM!
// ZERO FP16 DRAM writes! ALL 256 experts in ONE dispatch!
// Each TG (128 threads = 4 SIMD groups) computes BM=16 x BN=32 per BK=64 (= 1 quant group).
// Grid: gx = 128 * (N / 32), gy = E, gw = 128. p = [N, K]
kernel void q4_xmm4_fused(device const half *a [[buffer(0)]], device const uint *w [[buffer(1)]],
                          device const ushort *s [[buffer(2)]], device const ushort *b [[buffer(3)]],
                          device const uint *x_off [[buffer(4)]], device const uint *x_cnt [[buffer(5)]],
                          device float *c [[buffer(6)]], constant uint *p [[buffer(30)]],
                          uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  uint N = p[0], K = p[1];
  uint e = tg.y;
  uint cnt = x_cnt[e];
  if (cnt == 0u) return;
  uint off = x_off[e];
  uint n0 = tg.x * 32u;
  uint words_row = K >> 3;
  uint grp_row = K >> 6;

  threadgroup half sA[16 * 64];
  threadgroup half sB[32 * 64];
  threadgroup float sC[16 * 32];

  for (uint m0 = 0u; m0 < cnt; m0 += 16u) {
    uint m_rem = min(16u, cnt - m0);
    simdgroup_float8x8 acc0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc1 = simdgroup_float8x8(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
      // 1. Load sA[16, 64] (1024 halfs / 128 threads = 8 halfs/thread = 2 half4s)
      uint a_row = lid >> 3;
      uint a_col = (lid & 7u) << 3;
      if (a_row < m_rem) {
        const device packed_half4 *ap = (const device packed_half4 *)(a + ulong(off + m0 + a_row) * K + k0 + a_col);
        *(threadgroup packed_half4 *)(sA + a_row * 64u + a_col) = ap[0];
        *(threadgroup packed_half4 *)(sA + a_row * 64u + a_col + 4u) = ap[1];
      } else {
        *(threadgroup packed_half4 *)(sA + a_row * 64u + a_col) = packed_half4(half4(0.0h));
        *(threadgroup packed_half4 *)(sA + a_row * 64u + a_col + 4u) = packed_half4(half4(0.0h));
      }

      // 2. Dequantize sB[32, 64] directly from 4-bit W (256 uint32s / 128 threads = 2 uint32s/thread!)
      uint gi = k0 >> 6;
      uint w0_col = k0 >> 3;
      for (uint rep = 0u; rep < 2u; rep++) {
        uint idx = lid + rep * 128u;   // 0..255
        uint br = idx >> 3;            // 0..31
        uint bw = idx & 7u;            // 0..7 (each uint32 = 8 nibbles)
        ulong erow = ulong(e) * N + (n0 + br);
        float sc = bf(s[erow * grp_row + gi]), bi = bf(b[erow * grp_row + gi]);
        uint v = w[erow * words_row + w0_col + bw];
        threadgroup packed_half4 *ob = (threadgroup packed_half4 *)(sB + br * 64u + bw * 8u);
        ob[0] = packed_half4(half4(nib4(v) * sc + bi));
        ob[1] = packed_half4(half4(nib4(v >> 16) * sc + bi));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // 3. Hardware simdgroup_half8x8 multiply-accumulate across BK=64 (8 steps of 8)
      for (uint bk = 0u; bk < 64u; bk += 8u) {
        simdgroup_half8x8 ma0, ma1, mb;
        simdgroup_load(ma0, sA + bk, 64, ulong2(0, 0), false);
        simdgroup_load(ma1, sA + 8 * 64 + bk, 64, ulong2(0, 0), false);
        simdgroup_load(mb, sB + (sg * 8u) * 64u + bk, 64, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc0, ma0, mb, acc0);
        simdgroup_multiply_accumulate(acc1, ma1, mb, acc1);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store accumulators to sC[16, 32] then copy valid rows m < m_rem to global C
    simdgroup_store(acc0, sC + sg * 8u, 32, ulong2(0, 0), false);
    simdgroup_store(acc1, sC + 8 * 32 + sg * 8u, 32, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lid; idx < m_rem * 32u; idx += 128u) {
      uint rr = idx >> 5, cc = idx & 31u;
      c[ulong(off + m0 + rr) * N + (n0 + cc)] = sC[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Fused 5-bit in-threadgroup dequant + hardware simdgroup_half8x8 grouped GEMM!
// ZERO FP16 DRAM writes! ALL 256 experts in ONE dispatch!
// Grid: gx = 128 * (N / 32), gy = E, gw = 128. p = [N, K]
kernel void q4_xmm5_fused(device const half *a [[buffer(0)]], device const uchar *wb [[buffer(1)]],
                          device const ushort *s [[buffer(2)]], device const ushort *b [[buffer(3)]],
                          device const uint *x_off [[buffer(4)]], device const uint *x_cnt [[buffer(5)]],
                          device float *c [[buffer(6)]], constant uint *p [[buffer(30)]],
                          uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  uint N = p[0], K = p[1];
  uint e = tg.y;
  uint cnt = x_cnt[e];
  if (cnt == 0u) return;
  uint off = x_off[e];
  uint n0 = tg.x * 32u;
  uint chunks_row = K >> 3;
  uint grp_row = K >> 6;

  threadgroup half sA[16 * 64];
  threadgroup half sB[32 * 64];
  threadgroup float sC[16 * 32];

  for (uint m0 = 0u; m0 < cnt; m0 += 16u) {
    uint m_rem = min(16u, cnt - m0);
    simdgroup_float8x8 acc0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc1 = simdgroup_float8x8(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
      uint a_row = lid >> 3;
      uint a_col = (lid & 7u) << 3;
      if (a_row < m_rem) {
        const device packed_half4 *ap = (const device packed_half4 *)(a + ulong(off + m0 + a_row) * K + k0 + a_col);
        *(threadgroup packed_half4 *)(sA + a_row * 64u + a_col) = ap[0];
        *(threadgroup packed_half4 *)(sA + a_row * 64u + a_col + 4u) = ap[1];
      } else {
        *(threadgroup packed_half4 *)(sA + a_row * 64u + a_col) = packed_half4(half4(0.0h));
        *(threadgroup packed_half4 *)(sA + a_row * 64u + a_col + 4u) = packed_half4(half4(0.0h));
      }

      // Dequantize sB[32, 64] directly from 5-bit W (256 5-byte chunks / 128 threads = 2 chunks/thread!)
      uint gi = k0 >> 6;
      uint ch0 = k0 >> 3;
      for (uint rep = 0u; rep < 2u; rep++) {
        uint idx = lid + rep * 128u;
        uint br = idx >> 3;
        uint bch = idx & 7u;
        ulong erow = ulong(e) * N + (n0 + br);
        float sc = bf(s[erow * grp_row + gi]), bi = bf(b[erow * grp_row + gi]);
        const device uchar *bp = wb + (erow * chunks_row + ch0 + bch) * 5ul;
        uint lo = uint(bp[0]) | (uint(bp[1]) << 8) | (uint(bp[2]) << 16) | (uint(bp[3]) << 24);
        uint hi = uint(bp[4]);
        float4 v0 = float4(float(lo & 31u), float((lo >> 5) & 31u), float((lo >> 10) & 31u), float((lo >> 15) & 31u)) * sc + bi;
        float4 v1 = float4(float((lo >> 20) & 31u), float((lo >> 25) & 31u), float(((lo >> 30) | (hi << 2)) & 31u), float((hi >> 3) & 31u)) * sc + bi;
        threadgroup packed_half4 *ob = (threadgroup packed_half4 *)(sB + br * 64u + bch * 8u);
        ob[0] = packed_half4(half4(v0));
        ob[1] = packed_half4(half4(v1));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint bk = 0u; bk < 64u; bk += 8u) {
        simdgroup_half8x8 ma0, ma1, mb;
        simdgroup_load(ma0, sA + bk, 64, ulong2(0, 0), false);
        simdgroup_load(ma1, sA + 8 * 64 + bk, 64, ulong2(0, 0), false);
        simdgroup_load(mb, sB + (sg * 8u) * 64u + bk, 64, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc0, ma0, mb, acc0);
        simdgroup_multiply_accumulate(acc1, ma1, mb, acc1);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, sC + sg * 8u, 32, ulong2(0, 0), false);
    simdgroup_store(acc1, sC + 8 * 32 + sg * 8u, 32, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lid; idx < m_rem * 32u; idx += 128u) {
      uint rr = idx >> 5, cc = idx & 31u;
      c[ulong(off + m0 + rr) * N + (n0 + cc)] = sC[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Fused SiLU(gate) * up -> FP16 (ready directly for grouped down_proj TensorOps GEMM!)
// Grid: gx = total_elems
kernel void q4_xact_h(device const float *gt [[buffer(0)]], device const float *up [[buffer(1)]],
                      device half *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                      uint i [[thread_position_in_grid]]) {
  float g = gt[i];
  out[i] = half((g / (1.0f + exp(-g))) * up[i]);
}

// Reduce K expert grouped outputs (via x_inv) + sigmoid(sg1) * shared_down + _inject into H[n, hc, H]!
// Grid: gx = n * H. p = [H, K, hc]
kernel void q4_moe_reduce_inject(device const float *part [[buffer(0)]], device const uint *x_inv [[buffer(1)]],
                                 device const float *sel_w [[buffer(2)]], device const float *sh_down [[buffer(3)]],
                                 device const float *sg1 [[buffer(4)]], device const float *inj [[buffer(5)]],
                                 device float *Hbuf [[buffer(6)]], constant uint *p [[buffer(30)]],
                                 uint g [[thread_position_in_grid]]) {
  uint H = p[0], K = p[1], hc = p[2];
  uint pp = g / H, r = g % H;
  float acc = 0.0f;
  for (uint k = 0u; k < K; k++) {
    uint slot = pp * K + k;
    uint gi = x_inv[slot];
    acc += sel_w[slot] * part[ulong(gi) * H + r];
  }
  float sgv = 1.0f / (1.0f + exp(-sg1[pp]));
  float tot = acc + sgv * sh_down[g];
  for (uint c = 0u; c < hc; c++) {
    Hbuf[(pp * hc + c) * H + r] += tot * inj[pp * hc + c];
  }
}

// Fused 8-bit in-threadgroup dequant + hardware simdgroup_half8x8 dense GEMM!
// ZERO FP16 weight DRAM writes! Replaces qwdeq8h + qwmmhh for ALL dense 8-bit projections in prefill.
// Grid: gx = 128 * ((N + 31) / 32), gy = (M + 15) / 16, gw = 128. p = [M, N, K]
kernel void q4_xmm8_fused(device const half *a [[buffer(0)]], device const uint *w [[buffer(1)]],
                          device const ushort *s [[buffer(2)]], device const ushort *b [[buffer(3)]],
                          device float *c [[buffer(4)]], constant uint *p [[buffer(30)]],
                          uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  uint M = p[0], N = p[1], K = p[2];
  uint m0 = tg.y * 16u, n0 = tg.x * 32u;
  uint m_rem = m0 < M ? min(16u, M - m0) : 0u;
  uint n_rem = n0 < N ? min(32u, N - n0) : 0u;
  if (m_rem == 0u || n_rem == 0u) return;
  uint words_row = K >> 2;
  uint grp_row = K >> 6;

  threadgroup half sA[16 * 64];
  threadgroup half sB[32 * 64];
  threadgroup float sC[16 * 32];

  simdgroup_float8x8 acc0 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 acc1 = simdgroup_float8x8(0.0f);

  for (uint k0 = 0u; k0 < K; k0 += 64u) {
    uint a_row = lid >> 3;
    uint a_col = (lid & 7u) << 3;
    if (a_row < m_rem) {
      const device packed_half4 *ap = (const device packed_half4 *)(a + ulong(m0 + a_row) * K + k0 + a_col);
      *(threadgroup packed_half4 *)(sA + a_row * 64u + a_col) = ap[0];
      *(threadgroup packed_half4 *)(sA + a_row * 64u + a_col + 4u) = ap[1];
    } else {
      *(threadgroup packed_half4 *)(sA + a_row * 64u + a_col) = packed_half4(half4(0.0h));
      *(threadgroup packed_half4 *)(sA + a_row * 64u + a_col + 4u) = packed_half4(half4(0.0h));
    }

    // Dequantize sB[32, 64] directly from 8-bit W (512 uint32s / 128 threads = 4 uint32s = 1 uint4/thread!)
    uint gi = k0 >> 6;
    uint q0 = k0 >> 4;   // uint4 column offset (K/16)
    uint br = lid >> 2;  // 0..31
    uint bq = lid & 3u;  // 0..3 (each uint4 = 16 weights)
    if (br < n_rem) {
      ulong row = ulong(n0 + br);
      float sc = bf(s[row * grp_row + gi]), bi = bf(b[row * grp_row + gi]);
      uint4 v = ((const device uint4 *)(w + row * words_row))[q0 + bq];
      threadgroup packed_half4 *ob = (threadgroup packed_half4 *)(sB + br * 64u + bq * 16u);
      ob[0] = packed_half4(half4(float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24)) * sc + bi));
      ob[1] = packed_half4(half4(float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24)) * sc + bi));
      ob[2] = packed_half4(half4(float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24)) * sc + bi));
      ob[3] = packed_half4(half4(float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24)) * sc + bi));
    } else {
      threadgroup packed_half4 *ob = (threadgroup packed_half4 *)(sB + br * 64u + bq * 16u);
      ob[0] = packed_half4(half4(0.0h)); ob[1] = packed_half4(half4(0.0h));
      ob[2] = packed_half4(half4(0.0h)); ob[3] = packed_half4(half4(0.0h));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint bk = 0u; bk < 64u; bk += 8u) {
      simdgroup_half8x8 ma0, ma1, mb;
      simdgroup_load(ma0, sA + bk, 64, ulong2(0, 0), false);
      simdgroup_load(ma1, sA + 8 * 64 + bk, 64, ulong2(0, 0), false);
      simdgroup_load(mb, sB + (sg * 8u) * 64u + bk, 64, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, ma0, mb, acc0);
      simdgroup_multiply_accumulate(acc1, ma1, mb, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, sC + sg * 8u, 32, ulong2(0, 0), false);
  simdgroup_store(acc1, sC + 8 * 32 + sg * 8u, 32, ulong2(0, 0), false);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = lid; idx < m_rem * 32u; idx += 128u) {
    uint rr = idx >> 5, cc = idx & 31u;
    if (cc < n_rem) c[ulong(m0 + rr) * N + (n0 + cc)] = sC[idx];
  }
}

// Multiply shared_expert down_proj LoRA delta by sg1[0] (already sigmoided), inject into H[hc, D], and zero sdd for next layer!
// Grid: gx = D. p = [D, hc]
kernel void q4_sh_lora_inject(device float *sdd [[buffer(0)]], device const float *sg1 [[buffer(1)]],
                              device const float *inj [[buffer(2)]], device float *Hbuf [[buffer(3)]],
                              constant uint *p [[buffer(30)]], uint r [[thread_position_in_grid]]) {
  uint D = p[0], hc = p[1];
  float v = sdd[r] * sg1[0];
  sdd[r] = 0.0f;
  for (uint c = 0u; c < hc; c++) {
    Hbuf[c * D + r] += v * inj[c];
  }
}

// Convert BF16 matrix [M, K] -> FP16 [M, K] for TensorOps router GEMM: Grid gx = (M * K) / 4
kernel void q4_bf2h4(device const ushort *src [[buffer(0)]], device half *dst [[buffer(1)]],
                     constant uint *p [[buffer(30)]], uint i [[thread_position_in_grid]]) {
  *(device packed_half4 *)(dst + ulong(i) * 4ul) = packed_half4(half4(qwbf4(src + ulong(i) * 4ul)));
}

// ---- QSA Sparse Indexer (active when pos >= budget=2048; stores cache on all steps!) ----

kernel void q4_qsa_qk(device const float *qk_raw [[buffer(0)]], device const ushort *qn [[buffer(1)]],
                      device const ushort *kn [[buffer(2)]], device float *q_idx [[buffer(3)]],
                      device half *idx_k [[buffer(4)]], device half *idx_bk [[buffer(5)]],
                      constant uint *p [[buffer(30)]], uint2 t [[thread_position_in_grid]]) {
  uint D = p[0], nq = p[1], p0 = p[2], R = p[4], hf = R >> 1;
  uint stride = nq + 1u;
  uint pp = t.y / stride, h = t.y % stride;
  uint pos = p0 + pp;
  const device float *v = qk_raw + ulong(pp * stride + h) * D;
  if (h < nq) {
    float ss = 0.0f;
    for (uint i = t.x; i < D; i += 32u) ss += v[i] * v[i];
    float r = rsqrt(simd_sum(ss) / float(D) + as_type<float>(p[6]));
    device float *o = q_idx + ulong(pp * nq + h) * D;
    for (uint i = t.x; i < D; i += 32u) {
      float val = v[i] * r * bf(qn[i]);
      if (i < R) {
        uint lo = i < hf ? i : i - hf;
        float a = v[lo] * r * bf(qn[lo]), b = v[lo + hf] * r * bf(qn[lo + hf]);
        float ang = float(pos) * pow(as_type<float>(p[5]), -float(lo) / float(hf));
        float cs = cos(ang), sn = sin(ang);
        val = i < hf ? a * cs - b * sn : a * sn + b * cs;
      }
      o[i] = val;
    }
  } else {
    for (uint i = t.x; i < D; i += 32u) idx_k[ulong(pos) * D + i] = half(v[i]);
  }
}

kernel void q4_qsa_bk(device const half *idx_k [[buffer(0)]], device const ushort *kn [[buffer(1)]],
                      device half *idx_bk [[buffer(2)]], constant uint *p [[buffer(30)]],
                      uint2 t [[thread_position_in_grid]]) {
  uint D = p[0], pos = p[1] + t.y, R = p[2], hf = R >> 1, cr = p[5];
  float pooled[4];
  float ss = 0.0f;
  uint idx_i = 0u;
  for (uint i = t.x; i < D; i += 32u, idx_i++) {
    float s = 0.0f;
    for (uint j = 0u; j < cr; j++) {
      int at = int(pos) - int(cr - 1u) + int(j);
      if (at >= 0) s += float(idx_k[ulong(at) * D + i]);
    }
    float m = s / float(cr);
    pooled[idx_i] = m;
    ss += m * m;
  }
  float r = rsqrt(simd_sum(ss) / float(D) + as_type<float>(p[4]));
  float off = float(int(pos) - int(cr - 1u));
  float a = pooled[0] * r * bf(kn[t.x]);
  float b = pooled[1] * r * bf(kn[t.x + 32u]);
  float ang = off * pow(as_type<float>(p[3]), -float(t.x) / float(hf));
  float cs = cos(ang), sn = sin(ang);
  device half *o = idx_bk + ulong(pos) * D;
  o[t.x] = half(a * cs - b * sn);
  o[t.x + 32u] = half(a * sn + b * cs);
  o[t.x + 64u] = half(pooled[2] * r * bf(kn[t.x + 64u]));
  o[t.x + 96u] = half(pooled[3] * r * bf(kn[t.x + 96u]));
}

kernel void q4_qsa_score(device const float *q_idx [[buffer(0)]], device const half *idx_bk [[buffer(1)]],
                         device float *bscores [[buffer(2)]], constant uint *p [[buffer(30)]],
                         uint2 t [[thread_position_in_grid]]) {
  uint D = p[0], nq = p[1], cr = p[2], blk = t.y;
  const device half *bk = idx_bk + ulong(blk * cr + (cr - 1u)) * D;
  float tot = 0.0f;
  for (uint h = 0u; h < nq; h++) {
    const device float *qh = q_idx + ulong(h) * D;
    float d = 0.0f;
    for (uint i = t.x * 4u; i < D; i += 128u) {
      float4 kv = float4(float(bk[i]), float(bk[i+1]), float(bk[i+2]), float(bk[i+3]));
      d += dot(ld4(qh + i), kv);
    }
    d = simd_sum(d);
    tot += max(d, 0.0f);
  }
  if (t.x == 0u) bscores[blk] = tot;
}

kernel void q4_qsa_top(device const float *bscores [[buffer(0)]], device uint *sel_blk [[buffer(1)]],
                       constant uint *p [[buffer(30)]], uint tid [[thread_position_in_grid]]) {
  uint nb = p[0], K = p[1];
  if (tid != 0u) return;
  float hv[512];
  uint hi[512];
  for (uint i = 0u; i < K; i++) { hv[i] = bscores[i]; hi[i] = i; }
  for (int i = int(K / 2u) - 1; i >= 0; i--) {
    uint cur = uint(i);
    while (true) {
      uint l = 2u * cur + 1u, r = l + 1u, sm = cur;
      if (l < K && hv[l] < hv[sm]) sm = l;
      if (r < K && hv[r] < hv[sm]) sm = r;
      if (sm == cur) break;
      float tv = hv[cur]; hv[cur] = hv[sm]; hv[sm] = tv;
      uint ti = hi[cur]; hi[cur] = hi[sm]; hi[sm] = ti;
      cur = sm;
    }
  }
  for (uint i = K; i < nb; i++) {
    float v = bscores[i];
    if (v > hv[0]) {
      hv[0] = v; hi[0] = i;
      uint cur = 0u;
      while (true) {
        uint l = 2u * cur + 1u, r = l + 1u, sm = cur;
        if (l < K && hv[l] < hv[sm]) sm = l;
        if (r < K && hv[r] < hv[sm]) sm = r;
        if (sm == cur) break;
        float tv = hv[cur]; hv[cur] = hv[sm]; hv[sm] = tv;
        uint ti = hi[cur]; hi[cur] = hi[sm]; hi[sm] = ti;
        cur = sm;
      }
    }
  }
  for (uint i = 0u; i < K; i++) sel_blk[i] = hi[i];
}

kernel void q4_qsa_attend(device const float *q [[buffer(0)]], device const half *k16 [[buffer(1)]],
                          device const half *v16 [[buffer(2)]], device const uint *sel_blk [[buffer(3)]],
                          device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                          uint2 t [[thread_position_in_grid]]) {
  uint hd = p[0], heads = p[1], kvh = p[2], max_pos = p[3], K = p[4], cr = p[5], pos = p[6];
  uint h = t.y, kh = h / (heads / kvh);
  const device float *qh = q + ulong(h) * hd;
  const device half *kbase = k16 + ulong(kh) * max_pos * hd;
  const device half *vbase = v16 + ulong(kh) * max_pos * hd;
  float acc[8];
  for (uint j = 0u; j < 8u; j++) acc[j] = 0.0f;
  float m = -1e30f, l = 0.0f;
  uint n_complete = (pos + 1u) / cr;
  uint tail_start = n_complete * cr;
  uint n_tail = pos + 1u - tail_start;
  uint total = K * cr + n_tail;
  for (uint idx = 0u; idx < total; idx++) {
    uint kp = idx < K * cr ? sel_blk[idx / cr] * cr + (idx % cr) : tail_start + (idx - K * cr);
    const device half *kr = kbase + ulong(kp) * hd;
    float sc = 0.0f;
    for (uint j = 0u; j < 8u; j++) {
      uint i = j * 32u + t.x;
      sc += qh[i] * float(kr[i]);
    }
    sc = simd_sum(sc);
    float m_new = max(m, sc);
    float alpha = exp(m - m_new);
    float beta = exp(sc - m_new);
    l = l * alpha + beta;
    m = m_new;
    const device half *vr = vbase + ulong(kp) * hd;
    for (uint j = 0u; j < 8u; j++) {
      uint i = j * 32u + t.x;
      acc[j] = acc[j] * alpha + beta * float(vr[i]);
    }
  }
  float inv = 1.0f / l;
  device float *oh = out + ulong(h) * hd;
  for (uint j = 0u; j < 8u; j++) oh[j * 32u + t.x] = acc[j] * inv;
}

// Batched QSA sparse prefill past idx_budget (2048 tokens) — keeps all 40 layers' GEMMs/MoE/DeltaNet
// batched at 1,500–2,000+ tok/s instead of falling back to single-token decode!
// Grid: gx = 32 * nb_max, gy = n, gw = 32. p = [D, nq, cr, p0, nb_max]
kernel void q4_qsa_score_b(device const float *q_idx [[buffer(0)]], device const half *idx_bk [[buffer(1)]],
                           device float *bscores [[buffer(2)]], constant uint *p [[buffer(30)]],
                           uint2 t [[thread_position_in_grid]]) {
  uint D = p[0], nq = p[1], cr = p[2], p0 = p[3], nb_max = p[4];
  uint pp = t.y, blk = t.x >> 5, lane = t.x & 31u;
  uint pos = p0 + pp;
  uint nb = (pos + 1u) / cr;
  if (blk >= nb) {
    if (lane == 0u) bscores[ulong(pp) * nb_max + blk] = -1e30f;
    return;
  }
  const device half *bk = idx_bk + ulong(blk * cr + (cr - 1u)) * D;
  const device float *qb = q_idx + ulong(pp) * nq * D;
  float tot = 0.0f;
  for (uint h = 0u; h < nq; h++) {
    const device float *qh = qb + ulong(h) * D;
    float d = 0.0f;
    for (uint i = lane * 4u; i < D; i += 128u) {
      float4 kv = float4(float(bk[i]), float(bk[i+1]), float(bk[i+2]), float(bk[i+3]));
      d += dot(ld4(qh + i), kv);
    }
    d = simd_sum(d);
    tot += max(d, 0.0f);
  }
  if (lane == 0u) bscores[ulong(pp) * nb_max + blk] = tot;
}

// Grid: gx = n. p = [p0, nb_max, K, cr, budget, n]
kernel void q4_qsa_top_b(device const float *bscores [[buffer(0)]], device uint *sel_blk [[buffer(1)]],
                         constant uint *p [[buffer(30)]], uint pp [[thread_position_in_grid]]) {
  uint p0 = p[0], nb_max = p[1], K = p[2], cr = p[3], budget = p[4], n = p[5];
  if (pp >= n) return;
  uint pos = p0 + pp;
  if (pos + 1u <= budget) return;
  uint nb = (pos + 1u) / cr;
  const device float *bs = bscores + ulong(pp) * nb_max;
  device uint *sb = sel_blk + ulong(pp) * K;
  float hv[512];
  uint hi[512];
  for (uint i = 0u; i < K; i++) { hv[i] = bs[i]; hi[i] = i; }
  for (int i = int(K / 2u) - 1; i >= 0; i--) {
    uint cur = uint(i);
    while (true) {
      uint l = 2u * cur + 1u, r = l + 1u, sm = cur;
      if (l < K && hv[l] < hv[sm]) sm = l;
      if (r < K && hv[r] < hv[sm]) sm = r;
      if (sm == cur) break;
      float tv = hv[cur]; hv[cur] = hv[sm]; hv[sm] = tv;
      uint ti = hi[cur]; hi[cur] = hi[sm]; hi[sm] = ti;
      cur = sm;
    }
  }
  for (uint i = K; i < nb; i++) {
    float v = bs[i];
    if (v > hv[0]) {
      hv[0] = v; hi[0] = i;
      uint cur = 0u;
      while (true) {
        uint l = 2u * cur + 1u, r = l + 1u, sm = cur;
        if (l < K && hv[l] < hv[sm]) sm = l;
        if (r < K && hv[r] < hv[sm]) sm = r;
        if (sm == cur) break;
        float tv = hv[cur]; hv[cur] = hv[sm]; hv[sm] = tv;
        uint ti = hi[cur]; hi[cur] = hi[sm]; hi[sm] = ti;
        cur = sm;
      }
    }
  }
  for (uint i = 0u; i < K; i++) sb[i] = hi[i];
}

// Grid: gx = 32, gy = n * heads, gw = 32. p = [hd, heads, kvh, max_pos, K, cr, p0, budget]
kernel void q4_qsa_attend_b(device const float *q [[buffer(0)]], device const half *k16 [[buffer(1)]],
                            device const half *v16 [[buffer(2)]], device const uint *sel_blk [[buffer(3)]],
                            device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                            uint2 t [[thread_position_in_grid]]) {
  uint hd = p[0], heads = p[1], kvh = p[2], max_pos = p[3], K = p[4], cr = p[5], p0 = p[6], budget = p[7];
  uint pp = t.y / heads, h = t.y % heads, kh = h / (heads / kvh);
  uint pos = p0 + pp;
  const device float *qh = q + ulong(pp * heads + h) * hd;
  const device half *kbase = k16 + ulong(kh) * max_pos * hd;
  const device half *vbase = v16 + ulong(kh) * max_pos * hd;
  float acc[8];
  for (uint j = 0u; j < 8u; j++) acc[j] = 0.0f;
  float m = -1e30f, l = 0.0f;
  if (pos + 1u <= budget) {
    for (uint kp = 0u; kp <= pos; kp++) {
      const device half *kr = kbase + ulong(kp) * hd;
      float sc = 0.0f;
      for (uint j = 0u; j < 8u; j++) sc += qh[j * 32u + t.x] * float(kr[j * 32u + t.x]);
      sc = simd_sum(sc);
      float m_new = max(m, sc);
      float alpha = exp(m - m_new);
      float beta = exp(sc - m_new);
      l = l * alpha + beta;
      m = m_new;
      const device half *vr = vbase + ulong(kp) * hd;
      for (uint j = 0u; j < 8u; j++) acc[j] = acc[j] * alpha + beta * float(vr[j * 32u + t.x]);
    }
  } else {
    const device uint *sb = sel_blk + ulong(pp) * K;
    uint n_complete = (pos + 1u) / cr;
    uint tail_start = n_complete * cr;
    uint n_tail = pos + 1u - tail_start;
    uint total = K * cr + n_tail;
    for (uint idx = 0u; idx < total; idx++) {
      uint kp = idx < K * cr ? sb[idx / cr] * cr + (idx % cr) : tail_start + (idx - K * cr);
      const device half *kr = kbase + ulong(kp) * hd;
      float sc = 0.0f;
      for (uint j = 0u; j < 8u; j++) sc += qh[j * 32u + t.x] * float(kr[j * 32u + t.x]);
      sc = simd_sum(sc);
      float m_new = max(m, sc);
      float alpha = exp(m - m_new);
      float beta = exp(sc - m_new);
      l = l * alpha + beta;
      m = m_new;
      const device half *vr = vbase + ulong(kp) * hd;
      for (uint j = 0u; j < 8u; j++) acc[j] = acc[j] * alpha + beta * float(vr[j * 32u + t.x]);
    }
  }
  float inv = 1.0f / l;
  device float *oh = out + ulong(pp * heads + h) * hd;
  for (uint j = 0u; j < 8u; j++) oh[j * 32u + t.x] = acc[j] * inv;
}

// ---- Prefill helpers ----
kernel void q4_f2h4(device const float *src [[buffer(0)]], device half *dst [[buffer(1)]],
                    constant uint *p [[buffer(30)]], uint i [[thread_position_in_grid]]) {
  *(device packed_half4 *)(dst + ulong(i) * 4ul) = packed_half4(half4(ld4(src + ulong(i) * 4ul)));
}
