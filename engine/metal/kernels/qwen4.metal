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
// vectorized 32-bit aligned loads (2 uint loads vs 5 uchar loads) + branchless unpack!
static inline float q4_dot5(const device uchar *wb, const device ushort *s, const device ushort *b,
                            const device float *x, uint chunks, uint lane) {
  float a = 0.0f;
  for (uint ch = lane; ch < chunks; ch += 32u) {
    uint grp = ch >> 3;
    uint sub = ch & 7u;
    float sc = bf(s[grp]), bi = bf(b[grp]);
    const device uint *w32 = (const device uint *)(wb + ulong(grp) * 40ul);
    uint byte_off = sub * 5u;
    uint widx = byte_off >> 2;
    uint sh = (byte_off & 3u) << 3;
    uint w0 = w32[widx];
    uint w1 = w32[widx + 1u];
    uint lo = (sh == 0u) ? w0 : ((w0 >> sh) | (w1 << (32u - sh)));
    uint hi = (w1 >> sh) & 255u;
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
                    uint2 t [[thread_position_in_grid]], uint2 tg_sz [[threads_per_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint D = p[0], hc = p[1];
  uint row = t.y, c = row % hc;
  const device float *xr = x + ulong(row) * D;
  const device ushort *wr = w + ulong(c) * D;
  device float *orow = out + ulong(row) * D;
  if (tg_sz.x == 128u && D == 2048u) {
    // 128 threads/row: each thread caches its 4 float4s in registers -> 1 DRAM read of xr (2x less BW, 4x warps)!
    uint lid = sg * 32u + lane;
    uint i0 = lid * 4u;
    float4 v0 = ld4(xr + i0);
    float4 v1 = ld4(xr + i0 + 512u);
    float4 v2 = ld4(xr + i0 + 1024u);
    float4 v3 = ld4(xr + i0 + 1536u);
    float ss = dot(v0, v0) + dot(v1, v1) + dot(v2, v2) + dot(v3, v3);
    ss = simd_sum(ss);
    threadgroup float sm[4];
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = sm[0] + sm[1] + sm[2] + sm[3];
    float r = rsqrt(tot / 2048.0f + as_type<float>(p[2]));
    *(device packed_float4 *)(orow + i0)         = packed_float4(v0 * r * qwbf4(wr + i0));
    *(device packed_float4 *)(orow + i0 + 512u)  = packed_float4(v1 * r * qwbf4(wr + i0 + 512u));
    *(device packed_float4 *)(orow + i0 + 1024u) = packed_float4(v2 * r * qwbf4(wr + i0 + 1024u));
    *(device packed_float4 *)(orow + i0 + 1536u) = packed_float4(v3 * r * qwbf4(wr + i0 + 1536u));
    return;
  }
  uint lid = sg * 32u + lane;
  uint stride = tg_sz.x * 4u;
  float ss = 0.0f;
  for (uint i = lid * 4u; i < D; i += stride) { float4 v = ld4(xr + i); ss += dot(v, v); }
  ss = simd_sum(ss);
  if (tg_sz.x > 32u) {
    threadgroup float sm[4];
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = (tg_sz.x + 31u) >> 5;
    float tot = 0.0f;
    for (uint s = 0u; s < nsg; s++) tot += sm[s];
    ss = tot;
  }
  float r = rsqrt(ss / float(D) + as_type<float>(p[2]));
  for (uint i = lid * 4u; i < D; i += stride) {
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

// Group all n*K expert assignments by expert e in 0..E-1 (1 TG of 256 threads, O(tot/256) parallel!).
// Produces x_off[E], x_cnt[E], x_slot[n*K] (sorted slot indices), and x_inv[n*K] (slot -> grouped pos).
// Grid: gx = 256, gy = 1, gw = 256. p = [E, total_slots(=n*K)]
kernel void q4_xgroup(device const uint *sel_i [[buffer(0)]], device uint *x_off [[buffer(1)]],
                      device uint *x_cnt [[buffer(2)]], device uint *x_slot [[buffer(3)]],
                      device uint *x_inv [[buffer(4)]], constant uint *p [[buffer(30)]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  uint E = p[0], tot = p[1];
  threadgroup atomic_uint cnts[256];
  threadgroup atomic_uint curs[256];
  threadgroup uint sg_sums[8];
  atomic_store_explicit(&cnts[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tid; s < tot; s += 256u) {
    uint ex = sel_i[s];
    if (ex < E) atomic_fetch_add_explicit(&cnts[ex], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint c = (tid < E) ? atomic_load_explicit(&cnts[tid], memory_order_relaxed) : 0u;
  uint pref = simd_prefix_exclusive_sum(c);
  if (lane == 31u) sg_sums[sg] = pref + c;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 8u) {
    sg_sums[lane] = simd_prefix_exclusive_sum(sg_sums[lane]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint base = pref + sg_sums[sg];
  if (tid < E) {
    x_off[tid] = base;
    x_cnt[tid] = c;
    atomic_store_explicit(&curs[tid], base, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tid; s < tot; s += 256u) {
    uint ex = sel_i[s];
    if (ex < E) {
      uint pos = atomic_fetch_add_explicit(&curs[ex], 1u, memory_order_relaxed);
      x_slot[pos] = s;
      x_inv[s] = pos;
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

// Fused 4-bit in-threadgroup dequant + Apple M5 NAX `matmul2d` (16x64x64) grouped GEMM!
// ZERO FP16 DRAM writes! ALL 256 experts in ONE dispatch!
// Stages sA[16, 64] (zero-padded) so NAX matmul2d hits fast path even when cnt < 16.
// Grid: gx = 128 * (N / 64), gy = E, gw = 128. p = [N, K]
kernel void q4_xmm4_fused(device const half *a [[buffer(0)]], device const uint *w [[buffer(1)]],
                          device const ushort *s [[buffer(2)]], device const ushort *b [[buffer(3)]],
                          device const uint *x_off [[buffer(4)]], device const uint *x_cnt [[buffer(5)]],
                          device float *c [[buffer(6)]], constant uint *p [[buffer(30)]],
                          uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  uint N = p[0], K = p[1];
  uint e = tg.y;
  uint cnt = x_cnt[e];
  if (cnt == 0u) return;
  uint off = x_off[e];
  uint n0 = tg.x * 64u;
  uint words_row = K >> 3;
  uint grp_row = K >> 6;

  threadgroup half sA[16 * 64];
  threadgroup half sB[64 * 64];
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> A(sA, dextents<int32_t, 2>(64, 16));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> B(sB, dextents<int32_t, 2>(64, 64));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(c + ulong(off) * N, dextents<int32_t, 2>(N, cnt));
  constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  for (uint m0 = 0u; m0 < cnt; m0 += 16u) {
    uint m_rem = min(16u, cnt - m0);
    auto mC = C.slice(n0, m0);
    auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A)>, metal::remove_addrspace_t<decltype(B)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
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
      uint gi = k0 >> 6;
      uint w0_col = k0 >> 3;
      for (uint rep = 0u; rep < 4u; rep++) {
        uint idx = lid + rep * 128u;
        uint br = idx >> 3;
        uint bw = idx & 7u;
        ulong erow = ulong(e) * N + (n0 + br);
        float sc = bf(s[erow * grp_row + gi]), bi = bf(b[erow * grp_row + gi]);
        uint v = w[erow * words_row + w0_col + bw];
        threadgroup packed_half4 *ob = (threadgroup packed_half4 *)(sB + br * 64u + bw * 8u);
        ob[0] = packed_half4(half4(nib4(v) * sc + bi));
        ob[1] = packed_half4(half4(nib4(v >> 16) * sc + bi));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(A, B, ct);
    }
    ct.store(mC);
  }
}

// Fused 4-bit Gate + Up + SiLU*Up -> FP16 in ONE Apple M5 NAX `matmul2d` (32x32x64) dispatch!
// Reads x[cnt, K] ONCE for both gate & up, reads weights ONCE for cnt <= 32, ZERO FP32 intermediate DRAM writes!
// Grid: gx = 128 * (N / 32), gy = E, gw = 128. p = [N, K]
kernel void q4_xmm4_gu_fused(device const half *a [[buffer(0)]],
                             device const uint *wg [[buffer(1)]], device const ushort *sg [[buffer(2)]], device const ushort *bg [[buffer(3)]],
                             device const uint *wu [[buffer(4)]], device const ushort *su [[buffer(5)]], device const ushort *bu [[buffer(6)]],
                             device const uint *x_off [[buffer(7)]], device const uint *x_cnt [[buffer(8)]],
                             device half *ffh [[buffer(9)]], constant uint *p [[buffer(30)]],
                             uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  uint N = p[0], K = p[1];
  uint e = tg.y;
  uint cnt = x_cnt[e];
  if (cnt == 0u) return;
  uint off = x_off[e];
  uint n0 = tg.x * 32u;
  uint words_row = K >> 3;
  uint grp_row = K >> 6;

  threadgroup half sA[32 * 64];
  threadgroup half sBg[32 * 64];
  threadgroup half sBu[32 * 64];
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> A(sA, dextents<int32_t, 2>(64, 32));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> Bg(sBg, dextents<int32_t, 2>(64, 32));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> Bu(sBu, dextents<int32_t, 2>(64, 32));
  threadgroup float *sC = (threadgroup float *)sBg;
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> Ctg(sC, dextents<int32_t, 2>(32, 32));
  constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  for (uint m0 = 0u; m0 < cnt; m0 += 32u) {
    uint m_rem = min(32u, cnt - m0);
    auto ctg = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A)>, metal::remove_addrspace_t<decltype(Bg)>, float>();
    auto ctu = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A)>, metal::remove_addrspace_t<decltype(Bu)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ctg.get_capacity(); ++i) {
      if (ctg.is_valid_element(i)) { ctg[i] = 0.0f; ctu[i] = 0.0f; }
    }

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // 1. Load sA[32, 64] (2048 halfs / 128 threads = 16 halfs/thread = 2 rows x 8 halfs)
      uint a_col = (lid & 7u) << 3;
      uint a_r0 = lid >> 3;
      for (uint rep = 0u; rep < 2u; rep++) {
        uint ar = a_r0 + rep * 16u;
        if (ar < m_rem) {
          const device packed_half4 *ap = (const device packed_half4 *)(a + ulong(off + m0 + ar) * K + k0 + a_col);
          *(threadgroup packed_half4 *)(sA + ar * 64u + a_col) = ap[0];
          *(threadgroup packed_half4 *)(sA + ar * 64u + a_col + 4u) = ap[1];
        } else {
          *(threadgroup packed_half4 *)(sA + ar * 64u + a_col) = packed_half4(half4(0.0h));
          *(threadgroup packed_half4 *)(sA + ar * 64u + a_col + 4u) = packed_half4(half4(0.0h));
        }
      }
      // 2. Dequantize BOTH sBg[32, 64] and sBu[32, 64] (256 uint32s each / 128 threads = 2 each)
      uint gi = k0 >> 6;
      uint w0_col = k0 >> 3;
      for (uint rep = 0u; rep < 2u; rep++) {
        uint idx = lid + rep * 128u;
        uint br = idx >> 3;
        uint bw = idx & 7u;
        ulong erow = ulong(e) * N + (n0 + br);
        ulong gidx = erow * grp_row + gi;
        ulong widx = erow * words_row + w0_col + bw;
        float scg = bf(sg[gidx]), big = bf(bg[gidx]);
        uint vg = wg[widx];
        threadgroup packed_half4 *og = (threadgroup packed_half4 *)(sBg + br * 64u + bw * 8u);
        og[0] = packed_half4(half4(nib4(vg) * scg + big));
        og[1] = packed_half4(half4(nib4(vg >> 16) * scg + big));
        float scu = bf(su[gidx]), biu = bf(bu[gidx]);
        uint vu = wu[widx];
        threadgroup packed_half4 *ou = (threadgroup packed_half4 *)(sBu + br * 64u + bw * 8u);
        ou[0] = packed_half4(half4(nib4(vu) * scu + biu));
        ou[1] = packed_half4(half4(nib4(vu >> 16) * scu + biu));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(A, Bg, ctg);
      op.run(A, Bu, ctu);
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ctg.get_capacity(); ++i) {
      if (ctg.is_valid_element(i)) {
        float g = ctg[i];
        ctg[i] = (g / (1.0f + exp(-g))) * ctu[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ctg.store(Ctg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Vectorized half4 store of valid rows [0..m_rem) x [0..32) (256 half4s / 128 threads = 2 half4s/thread!)
    for (uint rep = 0u; rep < 2u; rep++) {
      uint idx4 = lid + rep * 128u;
      uint rr = idx4 >> 3;
      uint cc = (idx4 & 7u) << 2;
      if (rr < m_rem) {
        *(device packed_half4 *)(ffh + ulong(off + m0 + rr) * N + n0 + cc) =
            packed_half4(half4(sC[rr * 32u + cc], sC[rr * 32u + cc + 1u], sC[rr * 32u + cc + 2u], sC[rr * 32u + cc + 3u]));
      }
    }
  }
}

// Fused 5-bit in-threadgroup dequant + Apple M5 NAX `matmul2d` (32x64x64) grouped GEMM!
// ZERO FP16 DRAM writes! ALL 256 experts in ONE dispatch! Reads weights ONCE for cnt <= 32!
// Grid: gx = 128 * (N / 64), gy = E, gw = 128. p = [N, K]
kernel void q4_xmm5_fused(device const half *a [[buffer(0)]], device const uchar *wb [[buffer(1)]],
                          device const ushort *s [[buffer(2)]], device const ushort *b [[buffer(3)]],
                          device const uint *x_off [[buffer(4)]], device const uint *x_cnt [[buffer(5)]],
                          device float *c [[buffer(6)]], constant uint *p [[buffer(30)]],
                          uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  uint N = p[0], K = p[1];
  uint e = tg.y;
  uint cnt = x_cnt[e];
  if (cnt == 0u) return;
  uint off = x_off[e];
  uint n0 = tg.x * 64u;
  uint chunks_row = K >> 3;
  uint grp_row = K >> 6;

  threadgroup half sA[32 * 64];
  threadgroup half sB[64 * 64];
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> A(sA, dextents<int32_t, 2>(64, 32));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> B(sB, dextents<int32_t, 2>(64, 64));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(c + ulong(off) * N, dextents<int32_t, 2>(N, cnt));
  constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;

  for (uint m0 = 0u; m0 < cnt; m0 += 32u) {
    uint m_rem = min(32u, cnt - m0);
    auto mC = C.slice(n0, m0);
    auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(A)>, metal::remove_addrspace_t<decltype(B)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint a_col = (lid & 7u) << 3;
      uint a_r0 = lid >> 3;
      for (uint rep = 0u; rep < 2u; rep++) {
        uint ar = a_r0 + rep * 16u;
        if (ar < m_rem) {
          const device packed_half4 *ap = (const device packed_half4 *)(a + ulong(off + m0 + ar) * K + k0 + a_col);
          *(threadgroup packed_half4 *)(sA + ar * 64u + a_col) = ap[0];
          *(threadgroup packed_half4 *)(sA + ar * 64u + a_col + 4u) = ap[1];
        } else {
          *(threadgroup packed_half4 *)(sA + ar * 64u + a_col) = packed_half4(half4(0.0h));
          *(threadgroup packed_half4 *)(sA + ar * 64u + a_col + 4u) = packed_half4(half4(0.0h));
        }
      }
      uint gi = k0 >> 6;
      uint ch0 = k0 >> 3;
      for (uint rep = 0u; rep < 4u; rep++) {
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
      op.run(A, B, ct);
    }
    ct.store(mC);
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

// Fused 8-bit in-threadgroup dequant + Apple M5 NAX `matmul2d` (32x64x64) dense GEMM!
// ZERO FP16 weight DRAM writes! Replaces simdgroup_half8x8 for ALL dense 8-bit projections in prefill.
// Grid: gx = 128 * ((N + 63) / 64), gy = (M + 31) / 32, gw = 128. p = [M, N, K]
kernel void q4_xmm8_fused(device const half *a [[buffer(0)]], device const uint *w [[buffer(1)]],
                          device const ushort *s [[buffer(2)]], device const ushort *b [[buffer(3)]],
                          device float *c [[buffer(4)]], constant uint *p [[buffer(30)]],
                          uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  uint M = p[0], N = p[1], K = p[2];
  uint m0 = tg.y * 32u, n0 = tg.x * 64u;
  if (m0 >= M || n0 >= N) return;
  uint n_rem = min(64u, N - n0);
  uint words_row = K >> 2;
  uint grp_row = K >> 6;

  threadgroup half sB[64 * 64];
  tensor<device half, dextents<int32_t, 2>, tensor_inline> A(const_cast<device half *>(a), dextents<int32_t, 2>(K, M));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> B(sB, dextents<int32_t, 2>(64, 64));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> C(c, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto a0 = A.slice(0, m0);
  auto mC = C.slice(n0, m0);
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(B)>, float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }

  for (uint k0 = 0u; k0 < K; k0 += 64u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gi = k0 >> 6;
    uint q0 = k0 >> 4;
    // 64 rows x 4 uint4s = 256 uint4s / 128 threads = 2 uint4s/thread
    for (uint rep = 0u; rep < 2u; rep++) {
      uint idx = lid + rep * 128u;
      uint br = idx >> 2;
      uint bq = idx & 3u;
      threadgroup packed_half4 *ob = (threadgroup packed_half4 *)(sB + br * 64u + bq * 16u);
      if (br < n_rem) {
        ulong row = ulong(n0 + br);
        float sc = bf(s[row * grp_row + gi]), bi = bf(b[row * grp_row + gi]);
        uint4 v = ((const device uint4 *)(w + row * words_row))[q0 + bq];
        ob[0] = packed_half4(half4(float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24)) * sc + bi));
        ob[1] = packed_half4(half4(float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24)) * sc + bi));
        ob[2] = packed_half4(half4(float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24)) * sc + bi));
        ob[3] = packed_half4(half4(float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24)) * sc + bi));
      } else {
        ob[0] = packed_half4(half4(0.0h)); ob[1] = packed_half4(half4(0.0h));
        ob[2] = packed_half4(half4(0.0h)); ob[3] = packed_half4(half4(0.0h));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto mA = A.slice(k0, m0);
    op.run(mA, B, ct);
  }
  ct.store(mC);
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

// Batched version of q4_sh_lora_inject for n concurrent decode slots: Grid gx = n * D. p = [D, hc]
kernel void q4_sh_lora_inject_b(device float *sdd [[buffer(0)]], device const float *sg1 [[buffer(1)]],
                                device const float *inj [[buffer(2)]], device float *Hbuf [[buffer(3)]],
                                constant uint *p [[buffer(30)]], uint idx [[thread_position_in_grid]]) {
  uint D = p[0], hc = p[1];
  uint b = idx / D;
  uint r = idx - b * D;
  float v = sdd[idx] * sg1[b];
  sdd[idx] = 0.0f;
  for (uint c = 0u; c < hc; c++) {
    Hbuf[(ulong(b) * hc + c) * D + r] += v * inj[b * hc + c];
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
// Register-cached, vectorized half4, GQA-grouped QSA sparse prefill attention!
// 1 TG per (pp, kh) with hpg (= heads / kvh) simdgroups sharing k16/v16 loads in L1 cache.
// Grid: gx = 32 * hpg, gy = n * kvh, gw = 32 * hpg. p = [hd, heads, kvh, max_pos, K, cr, p0, budget]
kernel void q4_qsa_attend_b(device const float *q [[buffer(0)]], device const half *k16 [[buffer(1)]],
                            device const half *v16 [[buffer(2)]], device const uint *sel_blk [[buffer(3)]],
                            device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                            uint2 tgp [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  uint hd = p[0], heads = p[1], kvh = p[2], max_pos = p[3], K = p[4], cr = p[5], p0 = p[6], budget = p[7];
  uint hpg = heads / kvh;
  uint pp = tgp.y / kvh, kh = tgp.y % kvh;
  uint h = kh * hpg + sg;
  if (sg >= hpg) return;
  uint pos = p0 + pp;
  const device float *qh = q + ulong(pp * heads + h) * hd;
  const device half *kbase = k16 + ulong(kh) * max_pos * hd;
  const device half *vbase = v16 + ulong(kh) * max_pos * hd;
  uint off = lane * 8u;
  float4 q0 = ld4(qh + off);
  float4 q1 = ld4(qh + off + 4u);
  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
  float m = -1e30f, l = 0.0f;
  if (pos + 1u <= budget) {
    for (uint kp = 0u; kp <= pos; kp++) {
      const device half *kr = kbase + ulong(kp) * hd + off;
      float4 k0 = float4(*(const device packed_half4 *)(kr));
      float4 k1 = float4(*(const device packed_half4 *)(kr + 4u));
      float sc = simd_sum(dot(q0, k0) + dot(q1, k1));
      float m_new = max(m, sc);
      float alpha = exp(m - m_new);
      float beta = exp(sc - m_new);
      l = l * alpha + beta;
      m = m_new;
      const device half *vr = vbase + ulong(kp) * hd + off;
      acc0 = acc0 * alpha + beta * float4(*(const device packed_half4 *)(vr));
      acc1 = acc1 * alpha + beta * float4(*(const device packed_half4 *)(vr + 4u));
    }
  } else {
    const device uint *sb = sel_blk + ulong(pp) * K;
    uint n_complete = (pos + 1u) / cr;
    uint tail_start = n_complete * cr;
    uint n_tail = pos + 1u - tail_start;
    uint k_tot = K * cr;
    uint total = k_tot + n_tail;
    for (uint idx = 0u; idx < total; idx++) {
      uint kp = idx < k_tot ? sb[idx / cr] * cr + (idx % cr) : tail_start + (idx - k_tot);
      const device half *kr = kbase + ulong(kp) * hd + off;
      float4 k0 = float4(*(const device packed_half4 *)(kr));
      float4 k1 = float4(*(const device packed_half4 *)(kr + 4u));
      float sc = simd_sum(dot(q0, k0) + dot(q1, k1));
      float m_new = max(m, sc);
      float alpha = exp(m - m_new);
      float beta = exp(sc - m_new);
      l = l * alpha + beta;
      m = m_new;
      const device half *vr = vbase + ulong(kp) * hd + off;
      acc0 = acc0 * alpha + beta * float4(*(const device packed_half4 *)(vr));
      acc1 = acc1 * alpha + beta * float4(*(const device packed_half4 *)(vr + 4u));
    }
  }
  float inv = 1.0f / l;
  device float *oh = out + ulong(pp * heads + h) * hd + off;
  *(device packed_float4 *)(oh) = packed_float4(acc0 * inv);
  *(device packed_float4 *)(oh + 4u) = packed_float4(acc1 * inv);
}

// ---- Prefill helpers ----
kernel void q4_f2h4(device const float *src [[buffer(0)]], device half *dst [[buffer(1)]],
                    constant uint *p [[buffer(30)]], uint i [[thread_position_in_grid]]) {
  *(device packed_half4 *)(dst + ulong(i) * 4ul) = packed_half4(half4(ld4(src + ulong(i) * 4ul)));
}

// ---- Multi-sequence continuous-batched decode helpers (slot-indexed) ----

// Offset-aware q4_ple_conv for sequence b_idx in a multi-sequence decode batch.
// Grid: gx = C (= hc * D). p = [C, pos, b_idx]
kernel void q4_ple_conv_at(device const float *gated [[buffer(0)]], device const float *normed [[buffer(1)]],
                           device float *st [[buffer(2)]], device const ushort *cw [[buffer(3)]],
                           device float *H [[buffer(4)]], constant uint *p [[buffer(30)]],
                           uint c [[thread_position_in_grid]]) {
  uint C = p[0], pos = p[1], b_idx = p[2];
  ulong off = ulong(b_idx) * C;
  uint s0 = pos % 9u, s1 = (pos + 3u) % 9u, s2 = (pos + 6u) % 9u;
  float x0 = pos >= 9u ? st[ulong(s0) * C + c] : 0.0f;
  float x1 = pos >= 6u ? st[ulong(s1) * C + c] : 0.0f;
  float x2 = pos >= 3u ? st[ulong(s2) * C + c] : 0.0f;
  float x3 = normed[off + c];
  float v = bf(cw[c * 4u]) * x0 + bf(cw[c * 4u + 1u]) * x1
          + bf(cw[c * 4u + 2u]) * x2 + bf(cw[c * 4u + 3u]) * x3;
  st[ulong(s0) * C + c] = x3;
  H[off + c] += gated[off + c] + v / (1.0f + exp(-v));
}

// Offset-aware DeltaNet depthwise conv1d for sequence b_idx.
// Grid: gx = C (= cdim). p = [C, b_idx]
kernel void q4_conv_at(device const float *qkv [[buffer(0)]], device float *st [[buffer(1)]],
                       device const ushort *w [[buffer(2)]], device float *out [[buffer(3)]],
                       constant uint *p [[buffer(30)]], uint c [[thread_position_in_grid]]) {
  uint C = p[0], b_idx = p[1];
  ulong off = ulong(b_idx) * C;
  float x0 = st[c], x1 = st[C + c], x2 = st[2u * C + c], x3 = qkv[off + c];
  float v = bf(w[c * 4u]) * x0 + bf(w[c * 4u + 1u]) * x1
          + bf(w[c * 4u + 2u]) * x2 + bf(w[c * 4u + 3u]) * x3;
  out[off + c] = v / (1.0f + exp(-v));
  st[c] = x1;
  st[C + c] = x2;
  st[2u * C + c] = x3;
}

// Offset-aware DeltaNet state update for sequence b_idx.
// Grid: gx = 32, gy = Hv * Dv, gw = 32. p = [Dk, Hk, Hv, Dv, v_off, b_idx, cdim]
kernel void q4_delta_at(device const float *qn [[buffer(0)]], device const float *kn [[buffer(1)]],
                        device const float *c [[buffer(2)]], device const float *a [[buffer(3)]],
                        device const float *b [[buffer(4)]], device const float *alog [[buffer(5)]],
                        device const ushort *dtb [[buffer(6)]], device float *state [[buffer(7)]],
                        device float *y [[buffer(8)]], constant uint *p [[buffer(30)]],
                        uint2 t [[thread_position_in_grid]]) {
  uint Dk = p[0], Hk = p[1], Hv = p[2], Dv = p[3], v_off = p[4], b_idx = p[5], cdim = p[6];
  uint hv = t.y / Dv, dv = t.y % Dv, hk = hv / (Hv / Hk);
  const device float *ab = a + ulong(b_idx) * Hv;
  const device float *bb = b + ulong(b_idx) * Hv;
  const device float *cb = c + ulong(b_idx) * cdim;
  const device float *qnb = qn + ulong(b_idx) * Hk * Dk;
  const device float *knb = kn + ulong(b_idx) * Hk * Dk;
  device float *yb = y + ulong(b_idx) * Hv * Dv;
  float sp = ab[hv] + bf(dtb[hv]);
  sp = sp > 20.0f ? sp : log(1.0f + exp(sp));
  float g = exp(-exp(alog[hv]) * sp);
  float beta = 1.0f / (1.0f + exp(-bb[hv]));
  device float *S = state + ulong(hv * Dv + dv) * Dk;
  const device float *k = knb + ulong(hk) * Dk;
  const device float *q = qnb + ulong(hk) * Dk;
  float mem = 0.0f;
  for (uint i = t.x * 4u; i < Dk; i += 128u) mem += dot(ld4(S + i) * g, ld4(k + i));
  mem = simd_sum(mem);
  float delta = (cb[v_off + hv * Dv + dv] - mem) * beta;
  float o = 0.0f;
  for (uint i = t.x * 4u; i < Dk; i += 128u) {
    float4 s = ld4(S + i) * g + ld4(k + i) * delta;
    *(device packed_float4 *)(S + i) = packed_float4(s);
    o += dot(s, ld4(q + i));
  }
  o = simd_sum(o);
  if (t.x == 0u) yb[t.y] = o;
}

// Offset-aware QKV norm + RoPE + KV cache write for sequence b_idx at pos.
// Grid: gx = 32, gy = heads + 2 * kvh, gw = 32.
// p = [hd, heads, kvh, eps, pos, theta, max_pos, scale, R, b_idx]
kernel void q4_qkv_at(device const float *qraw [[buffer(0)]], device const float *kraw [[buffer(1)]],
                      device const float *vraw [[buffer(2)]], device const ushort *wq [[buffer(3)]],
                      device const ushort *wk [[buffer(4)]], device float *q [[buffer(5)]],
                      device float *gate [[buffer(6)]], device half *k16 [[buffer(7)]],
                      device half *v16 [[buffer(8)]], constant uint *p [[buffer(30)]],
                      uint2 t [[thread_position_in_grid]]) {
  uint hd = p[0], heads = p[1], kvh = p[2], R = p[8], hf = R / 2u, b_idx = p[9];
  const device float *qr = qraw + ulong(b_idx) * 2ul * heads * hd;
  const device float *kr = kraw + ulong(b_idx) * kvh * hd;
  const device float *vr = vraw + ulong(b_idx) * kvh * hd;
  device float *qo = q + ulong(b_idx) * heads * hd;
  device float *go = gate + ulong(b_idx) * heads * hd;
  if (t.y >= heads + kvh) {
    uint vh = t.y - heads - kvh;
    for (uint i = t.x; i < hd; i += 32u) v16[(ulong(vh) * p[6] + p[4]) * hd + i] = half(vr[vh * hd + i]);
    return;
  }
  bool isq = t.y < heads;
  uint hi = isq ? t.y : t.y - heads;
  const device float *v = isq ? qr + ulong(hi) * 2ul * hd : kr + ulong(hi) * hd;
  const device ushort *w = isq ? wq : wk;
  float ss = 0.0f;
  for (uint i = t.x; i < hd; i += 32u) ss += v[i] * v[i];
  ss = simd_sum(ss);
  float r = rsqrt(ss / float(hd) + as_type<float>(p[3]));
  float pos = float(p[4]), scale = isq ? as_type<float>(p[7]) : 1.0f;
  for (uint i = t.x; i < hd; i += 32u) {
    float x = v[i] * r * bf(w[i]);
    if (i < R) {
      uint lo = i < hf ? i : i - hf;
      float a = v[lo] * r * bf(w[lo]), b = v[lo + hf] * r * bf(w[lo + hf]);
      float ang = pos * pow(as_type<float>(p[5]), -float(lo) / float(hf));
      float cs = cos(ang), sn = sin(ang);
      x = i < hf ? a * cs - b * sn : a * sn + b * cs;
    }
    if (isq) qo[hi * hd + i] = x * scale; else k16[(ulong(hi) * p[6] + p[4]) * hd + i] = half(x);
    if (isq) go[hi * hd + i] = v[hd + i];
  }
}

// Convert float32 row b_idx of length D (multiple of 4) to fp16 dst[0..D].
// Grid: gx = D / 4. p = [D, b_idx]
kernel void q4_slice_toh(device const float *src [[buffer(0)]], device half *dst [[buffer(1)]],
                         constant uint *p [[buffer(30)]], uint i [[thread_position_in_grid]]) {
  uint D = p[0], b_idx = p[1];
  *(device packed_half4 *)(dst + ulong(i) * 4ul) = packed_half4(half4(ld4(src + ulong(b_idx) * D + ulong(i) * 4ul)));
}

// Copy float32 src[0..D] into dst row b_idx of length D.
// Grid: gx = D. p = [D, b_idx]
kernel void q4_copy_to(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                       constant uint *p [[buffer(30)]], uint i [[thread_position_in_grid]]) {
  uint D = p[0], b_idx = p[1];
  dst[ulong(b_idx) * D + i] = src[i];
}

// ---- Fused Multi-Vector (2 <= n <= 8) FP32-accumulated decode kernels ----
// Reads each Q8 weight row ONCE into registers and multiplies against all n input vectors
// with ZERO shared memory, ZERO threadgroup barriers, and bit-identical FP32 math to B=1.

static inline void q4_dot8_mv(const device uint *w, const device ushort *s, const device ushort *b,
                              const device float *X, uint K, uint n, uint lane, thread float out[8]) {
  uint words = K >> 2;
  uint nq = words >> 2;
  if (n == 2u) {
    float a0 = 0.0f, a1 = 0.0f;
    const device float *x0p = X;
    const device float *x1p = X + K;
    for (uint q = lane; q < nq; q += 32u) {
      uint4 v = ((const device uint4 *)w)[q];
      uint g = q >> 2;
      float sc = bf(s[g]), bi_v = bf(b[g]);
      float4 u0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24));
      float4 u1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24));
      float4 u2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24));
      float4 u3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24));
      uint base = q << 4;
      float4 p0 = ld4(x0p + base), p1 = ld4(x0p + base + 4u), p2 = ld4(x0p + base + 8u), p3 = ld4(x0p + base + 12u);
      float4 ps0 = p0 + p1 + p2 + p3;
      a0 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
      float4 q0 = ld4(x1p + base), q1 = ld4(x1p + base + 4u), q2 = ld4(x1p + base + 8u), q3 = ld4(x1p + base + 12u);
      float4 qs0 = q0 + q1 + q2 + q3;
      a1 += (dot(u0, q0) + dot(u1, q1) + dot(u2, q2) + dot(u3, q3)) * sc + (qs0.x + qs0.y + qs0.z + qs0.w) * bi_v;
    }
    out[0] = simd_sum(a0);
    out[1] = simd_sum(a1);
    return;
  }
  if (n == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    const device float *x0p = X;
    const device float *x1p = X + K;
    const device float *x2p = X + 2ul * K;
    for (uint q = lane; q < nq; q += 32u) {
      uint4 v = ((const device uint4 *)w)[q];
      uint g = q >> 2;
      float sc = bf(s[g]), bi_v = bf(b[g]);
      float4 u0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24));
      float4 u1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24));
      float4 u2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24));
      float4 u3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24));
      uint base = q << 4;
      float4 p0 = ld4(x0p + base), p1 = ld4(x0p + base + 4u), p2 = ld4(x0p + base + 8u), p3 = ld4(x0p + base + 12u);
      float4 ps0 = p0 + p1 + p2 + p3;
      a0 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
      p0 = ld4(x1p + base); p1 = ld4(x1p + base + 4u); p2 = ld4(x1p + base + 8u); p3 = ld4(x1p + base + 12u);
      ps0 = p0 + p1 + p2 + p3;
      a1 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
      p0 = ld4(x2p + base); p1 = ld4(x2p + base + 4u); p2 = ld4(x2p + base + 8u); p3 = ld4(x2p + base + 12u);
      ps0 = p0 + p1 + p2 + p3;
      a2 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
    }
    out[0] = simd_sum(a0);
    out[1] = simd_sum(a1);
    out[2] = simd_sum(a2);
    return;
  }
  if (n == 4u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const device float *x0p = X;
    const device float *x1p = X + K;
    const device float *x2p = X + 2ul * K;
    const device float *x3p = X + 3ul * K;
    for (uint q = lane; q < nq; q += 32u) {
      uint4 v = ((const device uint4 *)w)[q];
      uint g = q >> 2;
      float sc = bf(s[g]), bi_v = bf(b[g]);
      float4 u0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24));
      float4 u1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24));
      float4 u2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24));
      float4 u3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24));
      uint base = q << 4;
      float4 p0 = ld4(x0p + base), p1 = ld4(x0p + base + 4u), p2 = ld4(x0p + base + 8u), p3 = ld4(x0p + base + 12u);
      float4 ps0 = p0 + p1 + p2 + p3;
      a0 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
      p0 = ld4(x1p + base); p1 = ld4(x1p + base + 4u); p2 = ld4(x1p + base + 8u); p3 = ld4(x1p + base + 12u);
      ps0 = p0 + p1 + p2 + p3;
      a1 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
      p0 = ld4(x2p + base); p1 = ld4(x2p + base + 4u); p2 = ld4(x2p + base + 8u); p3 = ld4(x2p + base + 12u);
      ps0 = p0 + p1 + p2 + p3;
      a2 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
      p0 = ld4(x3p + base); p1 = ld4(x3p + base + 4u); p2 = ld4(x3p + base + 8u); p3 = ld4(x3p + base + 12u);
      ps0 = p0 + p1 + p2 + p3;
      a3 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
    }
    out[0] = simd_sum(a0);
    out[1] = simd_sum(a1);
    out[2] = simd_sum(a2);
    out[3] = simd_sum(a3);
    return;
  }
  // Register-unrolled n = 5..8 path (zero thread-local array stack spilling!)
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  const device float *x0p = X;
  const device float *x1p = X + K;
  const device float *x2p = X + 2ul * K;
  const device float *x3p = X + 3ul * K;
  const device float *x4p = X + 4ul * K;
  const device float *x5p = (n > 5u) ? (X + 5ul * K) : X;
  const device float *x6p = (n > 6u) ? (X + 6ul * K) : X;
  const device float *x7p = (n > 7u) ? (X + 7ul * K) : X;
  for (uint q = lane; q < nq; q += 32u) {
    uint4 v = ((const device uint4 *)w)[q];
    uint g = q >> 2;
    float sc = bf(s[g]), bi_v = bf(b[g]);
    float4 u0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24));
    float4 u1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24));
    float4 u2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24));
    float4 u3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24));
    uint base = q << 4;
    float4 p0 = ld4(x0p + base), p1 = ld4(x0p + base + 4u), p2 = ld4(x0p + base + 8u), p3 = ld4(x0p + base + 12u);
    float4 ps0 = p0 + p1 + p2 + p3;
    a0 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
    p0 = ld4(x1p + base); p1 = ld4(x1p + base + 4u); p2 = ld4(x1p + base + 8u); p3 = ld4(x1p + base + 12u);
    ps0 = p0 + p1 + p2 + p3;
    a1 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
    p0 = ld4(x2p + base); p1 = ld4(x2p + base + 4u); p2 = ld4(x2p + base + 8u); p3 = ld4(x2p + base + 12u);
    ps0 = p0 + p1 + p2 + p3;
    a2 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
    p0 = ld4(x3p + base); p1 = ld4(x3p + base + 4u); p2 = ld4(x3p + base + 8u); p3 = ld4(x3p + base + 12u);
    ps0 = p0 + p1 + p2 + p3;
    a3 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
    p0 = ld4(x4p + base); p1 = ld4(x4p + base + 4u); p2 = ld4(x4p + base + 8u); p3 = ld4(x4p + base + 12u);
    ps0 = p0 + p1 + p2 + p3;
    a4 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
    if (n > 5u) {
      p0 = ld4(x5p + base); p1 = ld4(x5p + base + 4u); p2 = ld4(x5p + base + 8u); p3 = ld4(x5p + base + 12u);
      ps0 = p0 + p1 + p2 + p3;
      a5 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
    }
    if (n > 6u) {
      p0 = ld4(x6p + base); p1 = ld4(x6p + base + 4u); p2 = ld4(x6p + base + 8u); p3 = ld4(x6p + base + 12u);
      ps0 = p0 + p1 + p2 + p3;
      a6 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
    }
    if (n > 7u) {
      p0 = ld4(x7p + base); p1 = ld4(x7p + base + 4u); p2 = ld4(x7p + base + 8u); p3 = ld4(x7p + base + 12u);
      ps0 = p0 + p1 + p2 + p3;
      a7 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
    }
  }
  out[0] = simd_sum(a0);
  out[1] = simd_sum(a1);
  out[2] = simd_sum(a2);
  out[3] = simd_sum(a3);
  out[4] = simd_sum(a4);
  if (n > 5u) out[5] = simd_sum(a5);
  if (n > 6u) out[6] = simd_sum(a6);
  if (n > 7u) out[7] = simd_sum(a7);
}

// Multi-vector 8-bit linear: Out[n, R] = X[n, K] @ W[R, K]^T.
// Grid: gx = 128, gy = (R + 3) / 4, gw = 128. p = [K, R, n]
kernel void q4_lin8_mv(device const uint *w [[buffer(0)]], device const ushort *s [[buffer(1)]],
                       device const ushort *b [[buffer(2)]], device const float *X [[buffer(3)]],
                       device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                       uint2 gt [[thread_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  uint K = p[0], R = p[1], n = p[2];
  uint row = gt.y * 4u + sg;
  if (row >= R) return;
  uint words = K >> 2, grp = K >> 6;
  float acc[8];
  q4_dot8_mv(w + ulong(row) * words, s + ulong(row) * grp, b + ulong(row) * grp, X, K, n, lane, acc);
  if (lane == 0u) {
    for (uint bi = 0u; bi < n; bi++) out[ulong(bi) * R + row] = acc[bi];
  }
}

// Multi-vector 8-bit linear + fused _inject into H[n, hc, R].
// Grid: gx = 128, gy = (R + 3) / 4, gw = 128. p = [K, R, hc, n]
kernel void q4_lin8_inject_mv(device const uint *w [[buffer(0)]], device const ushort *s [[buffer(1)]],
                              device const ushort *b [[buffer(2)]], device const float *X [[buffer(3)]],
                              device const float *inj [[buffer(4)]], device float *H [[buffer(5)]],
                              constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint K = p[0], R = p[1], hc = p[2], n = p[3];
  uint row = gt.y * 4u + sg;
  if (row >= R) return;
  uint words = K >> 2, grp = K >> 6;
  float acc[8];
  q4_dot8_mv(w + ulong(row) * words, s + ulong(row) * grp, b + ulong(row) * grp, X, K, n, lane, acc);
  if (lane == 0u) {
    for (uint bi = 0u; bi < n; bi++) {
      float v = acc[bi];
      for (uint c = 0u; c < hc; c++) H[(ulong(bi) * hc + c) * R + row] += v * inj[bi * hc + c];
    }
  }
}

// Multi-vector fused DeltaNet 4-way projection (qkv, z, a, b) in 1 dispatch!
// Grid: gx = 128, gy = (tot + 3) / 4, gw = 128. p = [K, r0, r1, r2, tot, n]
kernel void q4_lin8_4_mv(device const uint *w0 [[buffer(0)]], device const ushort *s0 [[buffer(1)]], device const ushort *b0 [[buffer(2)]],
                         device const uint *w1 [[buffer(3)]], device const ushort *s1 [[buffer(4)]], device const ushort *b1 [[buffer(5)]],
                         device const uint *w2 [[buffer(6)]], device const ushort *s2 [[buffer(7)]], device const ushort *b2 [[buffer(8)]],
                         device const uint *w3 [[buffer(9)]], device const ushort *s3 [[buffer(10)]], device const ushort *b3 [[buffer(11)]],
                         device const float *X [[buffer(12)]], device float *o0 [[buffer(13)]], device float *o1 [[buffer(14)]],
                         device float *o2 [[buffer(15)]], device float *o3 [[buffer(16)]], constant uint *p [[buffer(30)]],
                         uint2 gt [[thread_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint K = p[0], r0 = p[1], r1 = p[2], r2 = p[3], tot = p[4], n = p[5];
  uint gid = gt.y * 4u + sg;
  if (gid >= tot) return;
  uint words = K >> 2, grp = K >> 6;
  const device uint *w; const device ushort *s; const device ushort *b;
  device float *out; uint row; uint stride;
  if (gid < r0) {
    w = w0; s = s0; b = b0; out = o0; row = gid; stride = r0;
  } else if (gid < r0 + r1) {
    w = w1; s = s1; b = b1; out = o1; row = gid - r0; stride = r1;
  } else if (gid < r0 + r1 + r2) {
    w = w2; s = s2; b = b2; out = o2; row = gid - r0 - r1; stride = r2;
  } else {
    w = w3; s = s3; b = b3; out = o3; row = gid - r0 - r1 - r2; stride = tot - r0 - r1 - r2;
  }
  float acc[8];
  q4_dot8_mv(w + ulong(row) * words, s + ulong(row) * grp, b + ulong(row) * grp, X, K, n, lane, acc);
  if (lane == 0u) {
    for (uint bi = 0u; bi < n; bi++) out[ulong(bi) * stride + row] = acc[bi];
  }
}

// Multi-vector fused Attention 3-way projection (q, k, v) in 1 dispatch!
// Grid: gx = 128, gy = (tot + 3) / 4, gw = 128. p = [K, r0, r1, tot, n]
kernel void q4_lin8_3_mv(device const uint *w0 [[buffer(0)]], device const ushort *s0 [[buffer(1)]], device const ushort *b0 [[buffer(2)]],
                         device const uint *w1 [[buffer(3)]], device const ushort *s1 [[buffer(4)]], device const ushort *b1 [[buffer(5)]],
                         device const uint *w2 [[buffer(6)]], device const ushort *s2 [[buffer(7)]], device const ushort *b2 [[buffer(8)]],
                         device const float *X [[buffer(9)]], device float *o0 [[buffer(10)]], device float *o1 [[buffer(11)]],
                         device float *o2 [[buffer(12)]], constant uint *p [[buffer(30)]],
                         uint2 gt [[thread_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint K = p[0], r0 = p[1], r1 = p[2], tot = p[3], n = p[4];
  uint gid = gt.y * 4u + sg;
  if (gid >= tot) return;
  uint words = K >> 2, grp = K >> 6;
  const device uint *w; const device ushort *s; const device ushort *b;
  device float *out; uint row; uint stride;
  if (gid < r0) {
    w = w0; s = s0; b = b0; out = o0; row = gid; stride = r0;
  } else if (gid < r0 + r1) {
    w = w1; s = s1; b = b1; out = o1; row = gid - r0; stride = r1;
  } else {
    w = w2; s = s2; b = b2; out = o2; row = gid - r0 - r1; stride = tot - r0 - r1;
  }
  float acc[8];
  q4_dot8_mv(w + ulong(row) * words, s + ulong(row) * grp, b + ulong(row) * grp, X, K, n, lane, acc);
  if (lane == 0u) {
    for (uint bi = 0u; bi < n; bi++) out[ulong(bi) * stride + row] = acc[bi];
  }
}

// Multi-vector fused hc_down + silu/2*sigmoid: 1 TG (128 threads = 4 simdgroups) per row
// splitting K=8192 across 4 simdgroups -> 260 TGs across all 80 M5 Ultra cores (4x occupancy!).
// Grid: gx = 128, gy = rows, gw = 128. p = [K(=hc*D), lowrank, rows, hc, n]
kernel void q4_hc_down_mv(device const uint *w [[buffer(0)]], device const ushort *s [[buffer(1)]],
                          device const ushort *b [[buffer(2)]], device const float *normed [[buffer(3)]],
                          device float *low [[buffer(4)]], device float *inj [[buffer(5)]],
                          constant uint *p [[buffer(30)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint K = p[0], lowrank = p[1], rows = p[2], hc = p[3], n = p[4];
  uint row = tg.y;
  if (row >= rows) return;
  uint words = K >> 2, grp = K >> 6, nq = words >> 2;
  const device uint4 *wr = (const device uint4 *)(w + ulong(row) * words);
  const device ushort *sr = s + ulong(row) * grp;
  const device ushort *br = b + ulong(row) * grp;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  const device float *x0p = normed;
  const device float *x1p = (n > 1u) ? (normed + K) : normed;
  const device float *x2p = (n > 2u) ? (normed + 2ul * K) : normed;
  const device float *x3p = (n > 3u) ? (normed + 3ul * K) : normed;
  const device float *x4p = (n > 4u) ? (normed + 4ul * K) : normed;
  const device float *x5p = (n > 5u) ? (normed + 5ul * K) : normed;
  const device float *x6p = (n > 6u) ? (normed + 6ul * K) : normed;
  const device float *x7p = (n > 7u) ? (normed + 7ul * K) : normed;
  for (uint q = sg * 32u + lane; q < nq; q += 128u) {
    uint4 v = wr[q];
    uint g = q >> 2;
    float sc = bf(sr[g]), bi_v = bf(br[g]);
    float4 u0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24));
    float4 u1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24));
    float4 u2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24));
    float4 u3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24));
    uint base = q << 4;
    float4 p0 = ld4(x0p + base), p1 = ld4(x0p + base + 4u), p2 = ld4(x0p + base + 8u), p3 = ld4(x0p + base + 12u);
    float4 ps0 = p0 + p1 + p2 + p3;
    a0 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
    if (n > 1u) {
      p0 = ld4(x1p + base); p1 = ld4(x1p + base + 4u); p2 = ld4(x1p + base + 8u); p3 = ld4(x1p + base + 12u);
      ps0 = p0 + p1 + p2 + p3;
      a1 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
    }
    if (n > 2u) {
      p0 = ld4(x2p + base); p1 = ld4(x2p + base + 4u); p2 = ld4(x2p + base + 8u); p3 = ld4(x2p + base + 12u);
      ps0 = p0 + p1 + p2 + p3;
      a2 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
    }
    if (n > 3u) {
      p0 = ld4(x3p + base); p1 = ld4(x3p + base + 4u); p2 = ld4(x3p + base + 8u); p3 = ld4(x3p + base + 12u);
      ps0 = p0 + p1 + p2 + p3;
      a3 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
    }
    if (n > 4u) {
      p0 = ld4(x4p + base); p1 = ld4(x4p + base + 4u); p2 = ld4(x4p + base + 8u); p3 = ld4(x4p + base + 12u);
      ps0 = p0 + p1 + p2 + p3;
      a4 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
    }
    if (n > 5u) {
      p0 = ld4(x5p + base); p1 = ld4(x5p + base + 4u); p2 = ld4(x5p + base + 8u); p3 = ld4(x5p + base + 12u);
      ps0 = p0 + p1 + p2 + p3;
      a5 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
    }
    if (n > 6u) {
      p0 = ld4(x6p + base); p1 = ld4(x6p + base + 4u); p2 = ld4(x6p + base + 8u); p3 = ld4(x6p + base + 12u);
      ps0 = p0 + p1 + p2 + p3;
      a6 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
    }
    if (n > 7u) {
      p0 = ld4(x7p + base); p1 = ld4(x7p + base + 4u); p2 = ld4(x7p + base + 8u); p3 = ld4(x7p + base + 12u);
      ps0 = p0 + p1 + p2 + p3;
      a7 += (dot(u0, p0) + dot(u1, p1) + dot(u2, p2) + dot(u3, p3)) * sc + (ps0.x + ps0.y + ps0.z + ps0.w) * bi_v;
    }
  }
  a0 = simd_sum(a0);
  if (n > 1u) a1 = simd_sum(a1);
  if (n > 2u) a2 = simd_sum(a2);
  if (n > 3u) a3 = simd_sum(a3);
  if (n > 4u) a4 = simd_sum(a4);
  if (n > 5u) a5 = simd_sum(a5);
  if (n > 6u) a6 = simd_sum(a6);
  if (n > 7u) a7 = simd_sum(a7);
  threadgroup float red[4][8];
  if (lane == 0u) {
    red[sg][0] = a0; red[sg][1] = a1; red[sg][2] = a2; red[sg][3] = a3;
    red[sg][4] = a4; red[sg][5] = a5; red[sg][6] = a6; red[sg][7] = a7;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < n) {
    float v = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
    float sc = v / float(hc);
    if (row < lowrank) {
      low[ulong(lane) * lowrank + row] = sc / (1.0f + exp(-sc));
    } else {
      inj[ulong(lane) * hc + (row - lowrank)] = 2.0f / (1.0f + exp(-sc));
    }
  }
}

// Multi-vector fused hc_up + sigmoid + stream mix.
// For lowrank=256 && hc=4, uses 16-lane sub-SIMD (ZERO idle lanes: lanes 0..15 compute streams 0&2,
// lanes 16..31 compute streams 1&3 in parallel, reading each weight row ONCE for all n!).
// Grid: gx = 128, gy = (D + 3) / 4, gw = 128. p = [D, lowrank, hc, n]
kernel void q4_hc_up_mix_mv(device const uint *w [[buffer(0)]], device const ushort *s [[buffer(1)]],
                            device const ushort *b [[buffer(2)]], device const float *low [[buffer(3)]],
                            device const float *normed [[buffer(4)]], device float *mixed [[buffer(5)]],
                            constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint D = p[0], lowrank = p[1], hc = p[2], n = p[3];
  uint d = gt.y * 4u + sg;
  if (d >= D) return;
  uint words = lowrank >> 2, grp = lowrank >> 6;
  if (lowrank == 256u && hc == 4u) {
    uint half_id = lane >> 4;
    uint sub = lane & 15u;
    uint base = sub << 4;
    uint gidx = sub >> 2;
    uint rA = half_id * D + d;
    uint rB = (half_id + 2u) * D + d;
    uint4 vA = ((const device uint4 *)(w + ulong(rA) * words))[sub];
    float scA = bf(s[ulong(rA) * grp + gidx]), biA = bf(b[ulong(rA) * grp + gidx]);
    float4 wA0 = float4(float(vA.x & 255u), float((vA.x >> 8) & 255u), float((vA.x >> 16) & 255u), float(vA.x >> 24));
    float4 wA1 = float4(float(vA.y & 255u), float((vA.y >> 8) & 255u), float((vA.y >> 16) & 255u), float(vA.y >> 24));
    float4 wA2 = float4(float(vA.z & 255u), float((vA.z >> 8) & 255u), float((vA.z >> 16) & 255u), float(vA.z >> 24));
    float4 wA3 = float4(float(vA.w & 255u), float((vA.w >> 8) & 255u), float((vA.w >> 16) & 255u), float(vA.w >> 24));

    uint4 vB = ((const device uint4 *)(w + ulong(rB) * words))[sub];
    float scB = bf(s[ulong(rB) * grp + gidx]), biB = bf(b[ulong(rB) * grp + gidx]);
    float4 wB0 = float4(float(vB.x & 255u), float((vB.x >> 8) & 255u), float((vB.x >> 16) & 255u), float(vB.x >> 24));
    float4 wB1 = float4(float(vB.y & 255u), float((vB.y >> 8) & 255u), float((vB.y >> 16) & 255u), float(vB.y >> 24));
    float4 wB2 = float4(float(vB.z & 255u), float((vB.z >> 8) & 255u), float((vB.z >> 16) & 255u), float(vB.z >> 24));
    float4 wB3 = float4(float(vB.w & 255u), float((vB.w >> 8) & 255u), float((vB.w >> 16) & 255u), float(vB.w >> 24));

    for (uint bi = 0u; bi < n; bi++) {
      const device float *lb = low + ulong(bi) * 256ul + base;
      float4 x0 = ld4(lb), x1 = ld4(lb + 4u), x2 = ld4(lb + 8u), x3 = ld4(lb + 12u);
      float4 sx4 = x0 + x1 + x2 + x3;
      float sx = sx4.x + sx4.y + sx4.z + sx4.w;
      float uA = simd_sum16((dot(wA0, x0) + dot(wA1, x1) + dot(wA2, x2) + dot(wA3, x3)) * scA + sx * biA);
      float uB = simd_sum16((dot(wB0, x0) + dot(wB1, x1) + dot(wB2, x2) + dot(wB3, x3)) * scB + sx * biB);
      ulong nbase = ulong(bi) * 4ul * D;
      float part = (1.0f / (1.0f + exp(-uA))) * normed[nbase + rA]
                 + (1.0f / (1.0f + exp(-uB))) * normed[nbase + rB];
      float other = simd_shuffle_xor(part, 16u);
      if (lane == 0u) mixed[ulong(bi) * D + d] = (part + other) * 0.25f;
    }
    return;
  }
  float sum[8];
  for (uint bi = 0u; bi < n; bi++) sum[bi] = 0.0f;
  for (uint c = 0u; c < hc; c++) {
    uint row = c * D + d;
    float u[8];
    q4_dot8_mv(w + ulong(row) * words, s + ulong(row) * grp, b + ulong(row) * grp, low, lowrank, n, lane, u);
    if (lane == 0u) {
      for (uint bi = 0u; bi < n; bi++) {
        sum[bi] += (1.0f / (1.0f + exp(-u[bi]))) * normed[(ulong(bi) * hc + c) * D + d];
      }
    }
  }
  if (lane == 0u) {
    float inv_hc = 1.0f / float(hc);
    for (uint bi = 0u; bi < n; bi++) mixed[ulong(bi) * D + d] = sum[bi] * inv_hc;
  }
}

// Multi-vector fused 8-bit shared_expert gate + up + SiLU + sg1 (reads weights ONCE for all n!).
// Grid: gx = 128, gy = (SI + 1 + 3) / 4, gw = 128. p = [H, SI, n]
kernel void q4_shmlp8_mv(device const uint *wg [[buffer(0)]], device const ushort *sg [[buffer(1)]], device const ushort *bg [[buffer(2)]],
                         device const uint *wu [[buffer(3)]], device const ushort *su [[buffer(4)]], device const ushort *bu [[buffer(5)]],
                         device const uint *wsg [[buffer(6)]], device const ushort *ssg [[buffer(7)]], device const ushort *bsg [[buffer(8)]],
                         device const float *X [[buffer(9)]], device float *sff [[buffer(10)]],
                         device float *sg1 [[buffer(11)]], constant uint *p [[buffer(30)]],
                         uint2 gt [[thread_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  uint H = p[0], SI = p[1], n = p[2];
  uint r = gt.y * 4u + sgid;
  if (r >= SI + 1u) return;
  uint words = H >> 2, grp = H >> 6;
  if (r < SI) {
    float g[8], u[8];
    q4_dot8_mv(wg + ulong(r) * words, sg + ulong(r) * grp, bg + ulong(r) * grp, X, H, n, lane, g);
    q4_dot8_mv(wu + ulong(r) * words, su + ulong(r) * grp, bu + ulong(r) * grp, X, H, n, lane, u);
    if (lane == 0u) {
      for (uint bi = 0u; bi < n; bi++) sff[ulong(bi) * SI + r] = (g[bi] / (1.0f + exp(-g[bi]))) * u[bi];
    }
  } else {
    float v[8];
    q4_dot8_mv(wsg, ssg, bsg, X, H, n, lane, v);
    if (lane == 0u) {
      for (uint bi = 0u; bi < n; bi++) sg1[bi] = 1.0f / (1.0f + exp(-v[bi]));
    }
  }
}

// Multi-vector fused 5-bit MoE down + 8-bit shared_expert down (read ONCE for all n!) + _inject into H!
// Grid: gx = 128, gy = (H + 3) / 4, gw = 128. p = [H, I, SI, top_k, hc, n]
kernel void q4_moe_down5_sh_mv(device const uchar *wd [[buffer(0)]], device const ushort *sd [[buffer(1)]], device const ushort *bd [[buffer(2)]],
                               device const uint *wsd [[buffer(3)]], device const ushort *ssd [[buffer(4)]], device const ushort *bsd [[buffer(5)]],
                               device const uint *sel_i [[buffer(6)]], device const float *sel_w [[buffer(7)]],
                               device const float *ff [[buffer(8)]], device const float *sff [[buffer(9)]],
                               device const float *sg1 [[buffer(10)]], device const float *inj [[buffer(11)]],
                               device float *Hbuf [[buffer(12)]], constant uint *p [[buffer(30)]],
                               uint2 gt [[thread_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  uint H = p[0], I = p[1], SI = p[2], K = p[3], hc = p[4], n = p[5];
  uint r = gt.y * 4u + sgid;
  if (r >= H) return;
  uint swords = SI >> 2, sgrp = SI >> 6;
  float sh[8];
  q4_dot8_mv(wsd + ulong(r) * swords, ssd + ulong(r) * sgrp, bsd + ulong(r) * sgrp, sff, SI, n, lane, sh);

  uint chunks = I >> 3;
  uint row_bytes = chunks * 5u;
  uint grp_d = I >> 6;
  for (uint bi = 0u; bi < n; bi++) {
    float acc = 0.0f;
    for (uint k = 0u; k < K; k++) {
      uint slot = bi * K + k;
      uint e = sel_i[slot];
      ulong row_idx = ulong(e) * H + r;
      float d = q4_dot5(wd + row_idx * row_bytes, sd + row_idx * grp_d, bd + row_idx * grp_d,
                        ff + ulong(slot) * I, chunks, lane);
      if (lane == 0u) acc += sel_w[slot] * d;
    }
    if (lane == 0u) {
      float tot = acc + sg1[bi] * sh[bi];
      for (uint c = 0u; c < hc; c++) {
        Hbuf[(ulong(bi) * hc + c) * H + r] += tot * inj[bi * hc + c];
      }
    }
  }
}

// ---- Expert-Deduplicated Batched MoE Decode (B=2..8, reads shared experts ONCE, ZERO stack spills!) ----

// 4-bit affine dot over `cnt` (1..4) indexed token rows in low-register pure registers (high occupancy, ZERO spills!).
static inline void q4_dot4_idx4(const device uint *w, const device ushort *s, const device ushort *b,
                                const device float *X, uint K_dim, uint t0, uint t1, uint t2, uint t3,
                                uint cnt, uint lane, thread float &o0, thread float &o1, thread float &o2, thread float &o3) {
  if (cnt == 1u) {
    o0 = q4_dot4(w, s, b, X + ulong(t0) * K_dim, K_dim >> 3, lane);
    return;
  }
  uint words = K_dim >> 3;
  if (cnt == 2u) {
    float a0 = 0.0f, a1 = 0.0f;
    const device float *x0 = X + ulong(t0) * K_dim;
    const device float *x1 = X + ulong(t1) * K_dim;
    for (uint i = lane; i < words; i += 32u) {
      uint grp = i >> 3;
      float sc = bf(s[grp]), bi = bf(b[grp]);
      uint v = w[i];
      float4 w0 = nib4(v), w1 = nib4(v >> 16);
      uint base = i << 3;
      float4 p0 = ld4(x0 + base), p1 = ld4(x0 + base + 4u); float4 ps = p0 + p1;
      a0 += (dot(w0, p0) + dot(w1, p1)) * sc + (ps.x + ps.y + ps.z + ps.w) * bi;
      p0 = ld4(x1 + base); p1 = ld4(x1 + base + 4u); ps = p0 + p1;
      a1 += (dot(w0, p0) + dot(w1, p1)) * sc + (ps.x + ps.y + ps.z + ps.w) * bi;
    }
    o0 = simd_sum(a0); o1 = simd_sum(a1);
    return;
  }
  if (cnt == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    const device float *x0 = X + ulong(t0) * K_dim;
    const device float *x1 = X + ulong(t1) * K_dim;
    const device float *x2 = X + ulong(t2) * K_dim;
    for (uint i = lane; i < words; i += 32u) {
      uint grp = i >> 3;
      float sc = bf(s[grp]), bi = bf(b[grp]);
      uint v = w[i];
      float4 w0 = nib4(v), w1 = nib4(v >> 16);
      uint base = i << 3;
      float4 p0 = ld4(x0 + base), p1 = ld4(x0 + base + 4u); float4 ps = p0 + p1;
      a0 += (dot(w0, p0) + dot(w1, p1)) * sc + (ps.x + ps.y + ps.z + ps.w) * bi;
      p0 = ld4(x1 + base); p1 = ld4(x1 + base + 4u); ps = p0 + p1;
      a1 += (dot(w0, p0) + dot(w1, p1)) * sc + (ps.x + ps.y + ps.z + ps.w) * bi;
      p0 = ld4(x2 + base); p1 = ld4(x2 + base + 4u); ps = p0 + p1;
      a2 += (dot(w0, p0) + dot(w1, p1)) * sc + (ps.x + ps.y + ps.z + ps.w) * bi;
    }
    o0 = simd_sum(a0); o1 = simd_sum(a1); o2 = simd_sum(a2);
    return;
  }
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  const device float *x0 = X + ulong(t0) * K_dim;
  const device float *x1 = X + ulong(t1) * K_dim;
  const device float *x2 = X + ulong(t2) * K_dim;
  const device float *x3 = X + ulong(t3) * K_dim;
  for (uint i = lane; i < words; i += 32u) {
    uint grp = i >> 3;
    float sc = bf(s[grp]), bi = bf(b[grp]);
    uint v = w[i];
    float4 w0 = nib4(v), w1 = nib4(v >> 16);
    uint base = i << 3;
    float4 p0 = ld4(x0 + base), p1 = ld4(x0 + base + 4u); float4 ps = p0 + p1;
    a0 += (dot(w0, p0) + dot(w1, p1)) * sc + (ps.x + ps.y + ps.z + ps.w) * bi;
    p0 = ld4(x1 + base); p1 = ld4(x1 + base + 4u); ps = p0 + p1;
    a1 += (dot(w0, p0) + dot(w1, p1)) * sc + (ps.x + ps.y + ps.z + ps.w) * bi;
    p0 = ld4(x2 + base); p1 = ld4(x2 + base + 4u); ps = p0 + p1;
    a2 += (dot(w0, p0) + dot(w1, p1)) * sc + (ps.x + ps.y + ps.z + ps.w) * bi;
    p0 = ld4(x3 + base); p1 = ld4(x3 + base + 4u); ps = p0 + p1;
    a3 += (dot(w0, p0) + dot(w1, p1)) * sc + (ps.x + ps.y + ps.z + ps.w) * bi;
  }
  o0 = simd_sum(a0); o1 = simd_sum(a1); o2 = simd_sum(a2); o3 = simd_sum(a3);
}

// 5-bit affine dot over `cnt` (1..4) indexed slot rows in pure registers (ZERO stack spill!).
static inline void q4_dot5_idx4(const device uchar *wb, const device ushort *s, const device ushort *b,
                                const device float *FF, uint I_dim, uint s0, uint s1, uint s2, uint s3,
                                uint cnt, uint lane, thread float &o0, thread float &o1, thread float &o2, thread float &o3) {
  uint chunks = I_dim >> 3;
  if (cnt == 1u) {
    o0 = q4_dot5(wb, s, b, FF + ulong(s0) * I_dim, chunks, lane);
    return;
  }
  if (cnt == 2u) {
    float a0 = 0.0f, a1 = 0.0f;
    const device float *f0 = FF + ulong(s0) * I_dim;
    const device float *f1 = FF + ulong(s1) * I_dim;
    for (uint ch = lane; ch < chunks; ch += 32u) {
      uint grp = ch >> 3;
      float sc = bf(s[grp]), bi = bf(b[grp]);
      const device uchar *p = wb + ulong(ch) * 5ul;
      uint lo = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
      uint hi = uint(p[4]);
      float4 v0 = float4(float(lo & 31u), float((lo >> 5) & 31u), float((lo >> 10) & 31u), float((lo >> 15) & 31u));
      float4 v1 = float4(float((lo >> 20) & 31u), float((lo >> 25) & 31u), float(((lo >> 30) | (hi << 2)) & 31u), float((hi >> 3) & 31u));
      uint base = ch << 3;
      float4 x0 = ld4(f0 + base), x1 = ld4(f0 + base + 4u); float4 sx = x0 + x1;
      a0 += (dot(v0, x0) + dot(v1, x1)) * sc + (sx.x + sx.y + sx.z + sx.w) * bi;
      x0 = ld4(f1 + base); x1 = ld4(f1 + base + 4u); sx = x0 + x1;
      a1 += (dot(v0, x0) + dot(v1, x1)) * sc + (sx.x + sx.y + sx.z + sx.w) * bi;
    }
    o0 = simd_sum(a0); o1 = simd_sum(a1);
    return;
  }
  if (cnt == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    const device float *f0 = FF + ulong(s0) * I_dim;
    const device float *f1 = FF + ulong(s1) * I_dim;
    const device float *f2 = FF + ulong(s2) * I_dim;
    for (uint ch = lane; ch < chunks; ch += 32u) {
      uint grp = ch >> 3;
      float sc = bf(s[grp]), bi = bf(b[grp]);
      const device uchar *p = wb + ulong(ch) * 5ul;
      uint lo = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
      uint hi = uint(p[4]);
      float4 v0 = float4(float(lo & 31u), float((lo >> 5) & 31u), float((lo >> 10) & 31u), float((lo >> 15) & 31u));
      float4 v1 = float4(float((lo >> 20) & 31u), float((lo >> 25) & 31u), float(((lo >> 30) | (hi << 2)) & 31u), float((hi >> 3) & 31u));
      uint base = ch << 3;
      float4 x0 = ld4(f0 + base), x1 = ld4(f0 + base + 4u); float4 sx = x0 + x1;
      a0 += (dot(v0, x0) + dot(v1, x1)) * sc + (sx.x + sx.y + sx.z + sx.w) * bi;
      x0 = ld4(f1 + base); x1 = ld4(f1 + base + 4u); sx = x0 + x1;
      a1 += (dot(v0, x0) + dot(v1, x1)) * sc + (sx.x + sx.y + sx.z + sx.w) * bi;
      x0 = ld4(f2 + base); x1 = ld4(f2 + base + 4u); sx = x0 + x1;
      a2 += (dot(v0, x0) + dot(v1, x1)) * sc + (sx.x + sx.y + sx.z + sx.w) * bi;
    }
    o0 = simd_sum(a0); o1 = simd_sum(a1); o2 = simd_sum(a2);
    return;
  }
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  const device float *f0 = FF + ulong(s0) * I_dim;
  const device float *f1 = FF + ulong(s1) * I_dim;
  const device float *f2 = FF + ulong(s2) * I_dim;
  const device float *f3 = FF + ulong(s3) * I_dim;
  for (uint ch = lane; ch < chunks; ch += 32u) {
    uint grp = ch >> 3;
    float sc = bf(s[grp]), bi = bf(b[grp]);
    const device uchar *p = wb + ulong(ch) * 5ul;
    uint lo = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
    uint hi = uint(p[4]);
    float4 v0 = float4(float(lo & 31u), float((lo >> 5) & 31u), float((lo >> 10) & 31u), float((lo >> 15) & 31u));
    float4 v1 = float4(float((lo >> 20) & 31u), float((lo >> 25) & 31u), float(((lo >> 30) | (hi << 2)) & 31u), float((hi >> 3) & 31u));
    uint base = ch << 3;
    float4 x0 = ld4(f0 + base), x1 = ld4(f0 + base + 4u); float4 sx = x0 + x1;
    a0 += (dot(v0, x0) + dot(v1, x1)) * sc + (sx.x + sx.y + sx.z + sx.w) * bi;
    x0 = ld4(f1 + base); x1 = ld4(f1 + base + 4u); sx = x0 + x1;
    a1 += (dot(v0, x0) + dot(v1, x1)) * sc + (sx.x + sx.y + sx.z + sx.w) * bi;
    x0 = ld4(f2 + base); x1 = ld4(f2 + base + 4u); sx = x0 + x1;
    a2 += (dot(v0, x0) + dot(v1, x1)) * sc + (sx.x + sx.y + sx.z + sx.w) * bi;
    x0 = ld4(f3 + base); x1 = ld4(f3 + base + 4u); sx = x0 + x1;
    a3 += (dot(v0, x0) + dot(v1, x1)) * sc + (sx.x + sx.y + sx.z + sx.w) * bi;
  }
  o0 = simd_sum(a0); o1 = simd_sum(a1); o2 = simd_sum(a2); o3 = simd_sum(a3);
}

// Fused Top-K softmax + expert deduplication in ONE 256-thread (8-simdgroup) dispatch for B=2..8!
// Eliminates separate top8 + dedup barrier and runs entirely in threadgroup memory.
// Grid: gx = 256, gy = 1, gw = 256. p = [E, K, n]
kernel void q4_top8_dedup(device const float *logits [[buffer(0)]], device uint *sel_i [[buffer(1)]],
                          device float *sel_w [[buffer(2)]], device uint *u_exp [[buffer(3)]],
                          device uint *u_cnt_off [[buffer(4)]], device uint *u_slots [[buffer(5)]],
                          device uint *u_meta [[buffer(6)]], constant uint *p [[buffer(30)]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  uint E = p[0], K = p[1], n = p[2];
  uint tot = n * K;
  threadgroup uint s_sel[64];
  threadgroup uint sg_u[8];
  threadgroup uint sg_s[8];

  // Phase 1: simdgroup `sg` (0..n-1) computes exact Top-K + softmax for token `sg`
  if (sg < n) {
    const device float *sc = logits + ulong(sg) * E;
    device uint *oi = sel_i + ulong(sg) * K;
    device float *ow = sel_w + ulong(sg) * K;
    uint stride = (E + 31u) >> 5;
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
      for (uint k = 0u; k < K; k++) {
        oi[k] = best_i[k];
        ow[k] = best_v[k] * inv;
        s_sel[sg * K + k] = best_i[k];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2: all 256 threads count occurrences of expert `tid` from TG `s_sel`, prefix-sum via simd!
  uint c = 0u;
  if (tid < E) {
    for (uint s = 0u; s < tot; s++) {
      if (s_sel[s] == tid) c++;
    }
  }
  uint active = (c > 0u) ? 1u : 0u;
  uint u_pre = simd_prefix_exclusive_sum(active);
  uint s_pre = simd_prefix_exclusive_sum(c);
  if (lane == 31u) {
    sg_u[sg] = u_pre + active;
    sg_s[sg] = s_pre + c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 8u) {
    uint uv = sg_u[lane];
    uint sv = sg_s[lane];
    uint up = simd_prefix_exclusive_sum(uv);
    uint sp = simd_prefix_exclusive_sum(sv);
    sg_u[lane] = up;
    sg_s[lane] = sp;
    if (lane == 7u) u_meta[0] = up + uv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < E && c > 0u) {
    uint u = u_pre + sg_u[sg];
    uint base = s_pre + sg_s[sg];
    u_exp[u] = tid;
    u_cnt_off[u] = (base << 8) | c;
    uint w = 0u;
    for (uint s = 0u; s < tot; s++) {
      if (s_sel[s] == tid) {
        u_slots[base + w] = s;
        w++;
      }
    }
  }
}

// Deduplicated 4-bit MoE gate+up+SiLU for B=2..8 decode (reads each unique expert ONCE, ZERO stack spills!).
// Grid: gx = 128, gy = (n * K * I + 3) / 4, gw = 128. p = [H, inter, top_k, n]
kernel void q4_moe_gu4_dedup(device const uint *wg [[buffer(0)]], device const ushort *sg [[buffer(1)]], device const ushort *bg [[buffer(2)]],
                             device const uint *wu [[buffer(3)]], device const ushort *su [[buffer(4)]], device const ushort *bu [[buffer(5)]],
                             device const uint *u_exp [[buffer(6)]], device const uint *u_cnt_off [[buffer(7)]],
                             device const uint *u_slots [[buffer(8)]], device const uint *u_meta [[buffer(9)]],
                             device const float *x [[buffer(10)]], device float *ff [[buffer(11)]],
                             constant uint *p [[buffer(30)]],
                             uint2 gt [[thread_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  uint H = p[0], I = p[1], K = p[2];
  uint U = u_meta[0];
  uint id = gt.y * 4u + sgid;
  uint u = id / I, r = id % I;
  if (u >= U) return;
  uint e = u_exp[u];
  uint co = u_cnt_off[u];
  uint cnt = co & 255u;
  uint base = co >> 8;
  uint words = H >> 3, grp = H >> 6;
  ulong row_idx = ulong(e) * I + r;
  const device uint *wgp = wg + row_idx * words, *wup = wu + row_idx * words;
  const device ushort *sgp = sg + row_idx * grp, *bgp = bg + row_idx * grp;
  const device ushort *sup = su + row_idx * grp, *bup = bu + row_idx * grp;
  for (uint c0 = 0u; c0 < cnt; c0 += 4u) {
    uint rem = min(4u, cnt - c0);
    uint s0 = u_slots[base + c0];
    uint s1 = (rem > 1u) ? u_slots[base + c0 + 1u] : s0;
    uint s2 = (rem > 2u) ? u_slots[base + c0 + 2u] : s0;
    uint s3 = (rem > 3u) ? u_slots[base + c0 + 3u] : s0;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    q4_dot4_idx4(wgp, sgp, bgp, x, H, s0 / K, s1 / K, s2 / K, s3 / K, rem, lane, g0, g1, g2, g3);
    q4_dot4_idx4(wup, sup, bup, x, H, s0 / K, s1 / K, s2 / K, s3 / K, rem, lane, u0, u1, u2, u3);
    if (lane == 0u) {
      ff[ulong(s0) * I + r] = (g0 / (1.0f + exp(-g0))) * u0;
      if (rem > 1u) ff[ulong(s1) * I + r] = (g1 / (1.0f + exp(-g1))) * u1;
      if (rem > 2u) ff[ulong(s2) * I + r] = (g2 / (1.0f + exp(-g2))) * u2;
      if (rem > 3u) ff[ulong(s3) * I + r] = (g3 / (1.0f + exp(-g3))) * u3;
    }
  }
}

// Phase 1 of deduplicated 5-bit MoE down for B=2..8: 4 rows per simdgroup (16 rows/TG, 4x fewer TGs!).
// Reads each unique expert weight ONCE, multiplies against all slots sharing it, stores sel_w * d into mpart[slot, r].
// Grid: gx = 128, gy = (n * K * (H / 4) + 3) / 4, gw = 128. p = [H, I, top_k, n]
kernel void q4_moe_down5_dedup_part(device const uchar *wd [[buffer(0)]], device const ushort *sd [[buffer(1)]],
                                    device const ushort *bd [[buffer(2)]], device const uint *u_exp [[buffer(3)]],
                                    device const uint *u_cnt_off [[buffer(4)]], device const uint *u_slots [[buffer(5)]],
                                    device const uint *u_meta [[buffer(6)]], device const float *sel_w [[buffer(7)]],
                                    device const float *ff [[buffer(8)]], device float *mpart [[buffer(9)]],
                                    constant uint *p [[buffer(30)]],
                                    uint2 gt [[thread_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  uint H = p[0], I = p[1];
  uint H16 = H >> 4;
  uint U = u_meta[0];
  uint u = gt.y / H16;
  uint r_blk = (gt.y % H16) << 4;
  if (u >= U) return;
  uint e = u_exp[u];
  uint co = u_cnt_off[u];
  uint cnt = co & 255u;
  uint base = co >> 8;
  uint chunks = I >> 3;
  uint row_bytes = chunks * 5u;
  uint grp_d = I >> 6;
  for (uint c0 = 0u; c0 < cnt; c0 += 4u) {
    uint rem = min(4u, cnt - c0);
    uint s0 = u_slots[base + c0];
    uint s1 = (rem > 1u) ? u_slots[base + c0 + 1u] : s0;
    uint s2 = (rem > 2u) ? u_slots[base + c0 + 2u] : s0;
    uint s3 = (rem > 3u) ? u_slots[base + c0 + 3u] : s0;
    float w0 = sel_w[s0];
    float w1 = (rem > 1u) ? sel_w[s1] : 0.0f;
    float w2 = (rem > 2u) ? sel_w[s2] : 0.0f;
    float w3 = (rem > 3u) ? sel_w[s3] : 0.0f;
    for (uint dr = 0u; dr < 4u; dr++) {
      uint r = r_blk + dr * 4u + sgid;
      ulong row_idx = ulong(e) * H + r;
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      q4_dot5_idx4(wd + row_idx * row_bytes, sd + row_idx * grp_d, bd + row_idx * grp_d,
                   ff, I, s0, s1, s2, s3, rem, lane, d0, d1, d2, d3);
      if (lane == 0u) {
        mpart[ulong(s0) * H + r] = w0 * d0;
        if (rem > 1u) mpart[ulong(s1) * H + r] = w1 * d1;
        if (rem > 2u) mpart[ulong(s2) * H + r] = w2 * d2;
        if (rem > 3u) mpart[ulong(s3) * H + r] = w3 * d3;
      }
    }
  }
}

// Phase 2 of deduplicated MoE down: 100% coalesced across all 32 warp lanes!
// Sums K pre-weighted expert outputs from L2-resident mpart + sg1 * sh_o and injects into Hbuf!
// Grid: gx = n * H. p = [H, top_k, hc]
kernel void q4_moe_red_mv(device const float *mpart [[buffer(0)]], device const float *sh_o [[buffer(1)]],
                          device const float *sg1 [[buffer(2)]], device const float *inj [[buffer(3)]],
                          device float *Hbuf [[buffer(4)]], constant uint *p [[buffer(30)]],
                          uint g [[thread_position_in_grid]]) {
  uint H = p[0], K = p[1], hc = p[2];
  uint bi = g / H, r = g % H;
  float acc = 0.0f;
  uint sbase = bi * K;
  for (uint k = 0u; k < K; k++) {
    acc += mpart[ulong(sbase + k) * H + r];
  }
  float tot = acc + sg1[bi] * sh_o[ulong(bi) * H + r];
  for (uint c = 0u; c < hc; c++) {
    Hbuf[(ulong(bi) * hc + c) * H + r] += tot * inj[bi * hc + c];
  }
}

// Fused 5-bit MoE down + precomputed shared_expert down (sh_o, computed ONCE by q4_lin8_mv concurrently!) + _inject into H!
// Eliminates n-way redundant reads of 8-bit shared_expert.down_proj with ZERO extra barriers and max occupancy!
// Grid: gx = 128, gy = (n * H + 3) / 4, gw = 128. p = [H, I, top_k, hc, n]
kernel void q4_moe_down5_add_inject(device const uchar *wd [[buffer(0)]], device const ushort *sd [[buffer(1)]],
                                    device const ushort *bd [[buffer(2)]], device const uint *sel_i [[buffer(3)]],
                                    device const float *sel_w [[buffer(4)]], device const float *ff [[buffer(5)]],
                                    device const float *sh_o [[buffer(6)]], device const float *sg1 [[buffer(7)]],
                                    device const float *inj [[buffer(8)]], device float *Hbuf [[buffer(9)]],
                                    constant uint *p [[buffer(30)]],
                                    uint2 gt [[thread_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  uint H = p[0], I = p[1], K = p[2], hc = p[3], n = p[4];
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
  if (lane == 0u) {
    float tot = acc + sg1[pp] * sh_o[ulong(pp) * H + r];
    for (uint c = 0u; c < hc; c++) {
      Hbuf[(ulong(pp) * hc + c) * H + r] += tot * inj[pp * hc + c];
    }
  }
}

// ---- Multi-vector BF16 router (reads [E, K] ONCE for all n tokens, 1 TG/row across 256 TGs!) ----
// Grid: gx = 128, gy = E, gw = 128. p = [K, E, n]
kernel void q4_bflin_mv(device const uint *w [[buffer(0)]], device const float *X [[buffer(1)]],
                        device float *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  uint K = p[0], E = p[1], n = p[2];
  uint row = tg.y;
  if (row >= E) return;
  uint pairs = K >> 2;
  const device uint2 *wr = (const device uint2 *)(w + ulong(row) * (K >> 1));
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  const device float *x0p = X;
  const device float *x1p = (n > 1u) ? (X + K) : X;
  const device float *x2p = (n > 2u) ? (X + 2ul * K) : X;
  const device float *x3p = (n > 3u) ? (X + 3ul * K) : X;
  const device float *x4p = (n > 4u) ? (X + 4ul * K) : X;
  const device float *x5p = (n > 5u) ? (X + 5ul * K) : X;
  const device float *x6p = (n > 6u) ? (X + 6ul * K) : X;
  const device float *x7p = (n > 7u) ? (X + 7ul * K) : X;
  for (uint i = sg * 32u + lane; i < pairs; i += 128u) {
    uint2 v = wr[i];
    float4 wf = float4(as_type<float>((v.x & 0xFFFFu) << 16), as_type<float>(v.x & 0xFFFF0000u),
                       as_type<float>((v.y & 0xFFFFu) << 16), as_type<float>(v.y & 0xFFFF0000u));
    uint base = i << 2;
    a0 += dot(wf, ld4(x0p + base));
    if (n > 1u) a1 += dot(wf, ld4(x1p + base));
    if (n > 2u) a2 += dot(wf, ld4(x2p + base));
    if (n > 3u) a3 += dot(wf, ld4(x3p + base));
    if (n > 4u) a4 += dot(wf, ld4(x4p + base));
    if (n > 5u) a5 += dot(wf, ld4(x5p + base));
    if (n > 6u) a6 += dot(wf, ld4(x6p + base));
    if (n > 7u) a7 += dot(wf, ld4(x7p + base));
  }
  a0 = simd_sum(a0);
  if (n > 1u) a1 = simd_sum(a1);
  if (n > 2u) a2 = simd_sum(a2);
  if (n > 3u) a3 = simd_sum(a3);
  if (n > 4u) a4 = simd_sum(a4);
  if (n > 5u) a5 = simd_sum(a5);
  if (n > 6u) a6 = simd_sum(a6);
  if (n > 7u) a7 = simd_sum(a7);
  threadgroup float red[4][8];
  if (lane == 0u) {
    red[sg][0] = a0; red[sg][1] = a1; red[sg][2] = a2; red[sg][3] = a3;
    red[sg][4] = a4; red[sg][5] = a5; red[sg][6] = a6; red[sg][7] = a7;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < n) {
    out[ulong(lane) * E + row] = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
  }
}

// ---- Single-dispatch batched per-slot kernels (collapses n serial dispatches into 1!) ----

// Batched PLE dilated conv1d across n slots in 1 dispatch!
// Grid: gx = n * C. p = [C, n, pos0..pos7]
kernel void q4_ple_conv_batch(device const float *gated [[buffer(0)]], device const float *normed [[buffer(1)]],
                              device const ushort *cw [[buffer(2)]], device float *H [[buffer(3)]],
                              device float *st0 [[buffer(4)]], device float *st1 [[buffer(5)]],
                              device float *st2 [[buffer(6)]], device float *st3 [[buffer(7)]],
                              device float *st4 [[buffer(8)]], device float *st5 [[buffer(9)]],
                              device float *st6 [[buffer(10)]], device float *st7 [[buffer(11)]],
                              constant uint *p [[buffer(30)]], uint idx [[thread_position_in_grid]]) {
  uint C = p[0], n = p[1];
  uint b_idx = idx / C;
  uint c = idx - b_idx * C;
  if (b_idx >= n) return;
  uint pos = p[2u + b_idx];
  device float *st = (b_idx == 0u) ? st0 : (b_idx == 1u) ? st1 : (b_idx == 2u) ? st2 : (b_idx == 3u) ? st3
                   : (b_idx == 4u) ? st4 : (b_idx == 5u) ? st5 : (b_idx == 6u) ? st6 : st7;
  uint s0 = pos % 9u, s1 = (pos + 3u) % 9u, s2 = (pos + 6u) % 9u;
  float x0 = pos >= 9u ? st[ulong(s0) * C + c] : 0.0f;
  float x1 = pos >= 6u ? st[ulong(s1) * C + c] : 0.0f;
  float x2 = pos >= 3u ? st[ulong(s2) * C + c] : 0.0f;
  float x3 = normed[idx];
  float v = bf(cw[c * 4u]) * x0 + bf(cw[c * 4u + 1u]) * x1
          + bf(cw[c * 4u + 2u]) * x2 + bf(cw[c * 4u + 3u]) * x3;
  st[ulong(s0) * C + c] = x3;
  H[idx] += gated[idx] + v / (1.0f + exp(-v));
}

// Batched DeltaNet depthwise conv1d across n slots in 1 dispatch!
// Grid: gx = n * C. p = [C, n]
kernel void q4_conv_batch(device const float *qkv [[buffer(0)]], device const ushort *w [[buffer(1)]],
                          device float *out [[buffer(2)]],
                          device float *st0 [[buffer(3)]], device float *st1 [[buffer(4)]],
                          device float *st2 [[buffer(5)]], device float *st3 [[buffer(6)]],
                          device float *st4 [[buffer(7)]], device float *st5 [[buffer(8)]],
                          device float *st6 [[buffer(9)]], device float *st7 [[buffer(10)]],
                          constant uint *p [[buffer(30)]], uint idx [[thread_position_in_grid]]) {
  uint C = p[0], n = p[1];
  uint b_idx = idx / C;
  uint c = idx - b_idx * C;
  if (b_idx >= n) return;
  device float *st = (b_idx == 0u) ? st0 : (b_idx == 1u) ? st1 : (b_idx == 2u) ? st2 : (b_idx == 3u) ? st3
                   : (b_idx == 4u) ? st4 : (b_idx == 5u) ? st5 : (b_idx == 6u) ? st6 : st7;
  float x0 = st[c], x1 = st[C + c], x2 = st[2u * C + c], x3 = qkv[idx];
  float v = bf(w[c * 4u]) * x0 + bf(w[c * 4u + 1u]) * x1
          + bf(w[c * 4u + 2u]) * x2 + bf(w[c * 4u + 3u]) * x3;
  out[idx] = v / (1.0f + exp(-v));
  st[c] = x1;
  st[C + c] = x2;
  st[2u * C + c] = x3;
}

// Batched DeltaNet recurrent state update across n slots in 1 dispatch!
// Grid: gx = 32, gy = n * Hv * Dv, gw = 32. p = [Dk, Hk, Hv, Dv, v_off, n, cdim]
kernel void q4_delta_batch(device const float *qn [[buffer(0)]], device const float *kn [[buffer(1)]],
                           device const float *c [[buffer(2)]], device const float *a [[buffer(3)]],
                           device const float *b [[buffer(4)]], device const float *alog [[buffer(5)]],
                           device const ushort *dtb [[buffer(6)]], device float *y [[buffer(7)]],
                           device float *s0 [[buffer(8)]], device float *s1 [[buffer(9)]],
                           device float *s2 [[buffer(10)]], device float *s3 [[buffer(11)]],
                           device float *s4 [[buffer(12)]], device float *s5 [[buffer(13)]],
                           device float *s6 [[buffer(14)]], device float *s7 [[buffer(15)]],
                           constant uint *p [[buffer(30)]], uint2 t [[thread_position_in_grid]]) {
  uint Dk = p[0], Hk = p[1], Hv = p[2], Dv = p[3], v_off = p[4], n = p[5], cdim = p[6];
  uint rows_per_seq = Hv * Dv;
  uint b_idx = t.y / rows_per_seq;
  uint rem = t.y - b_idx * rows_per_seq;
  if (b_idx >= n) return;
  uint hv = rem / Dv, dv = rem - hv * Dv, hk = hv / (Hv / Hk);
  device float *state = (b_idx == 0u) ? s0 : (b_idx == 1u) ? s1 : (b_idx == 2u) ? s2 : (b_idx == 3u) ? s3
                      : (b_idx == 4u) ? s4 : (b_idx == 5u) ? s5 : (b_idx == 6u) ? s6 : s7;
  const device float *ab = a + ulong(b_idx) * Hv;
  const device float *bb = b + ulong(b_idx) * Hv;
  const device float *cb = c + ulong(b_idx) * cdim;
  const device float *qnb = qn + ulong(b_idx) * Hk * Dk;
  const device float *knb = kn + ulong(b_idx) * Hk * Dk;
  device float *yb = y + ulong(b_idx) * rows_per_seq;
  float sp = ab[hv] + bf(dtb[hv]);
  sp = sp > 20.0f ? sp : log(1.0f + exp(sp));
  float g = exp(-exp(alog[hv]) * sp);
  float beta = 1.0f / (1.0f + exp(-bb[hv]));
  device float *S = state + ulong(rem) * Dk;
  const device float *k = knb + ulong(hk) * Dk;
  const device float *q = qnb + ulong(hk) * Dk;
  float mem = 0.0f;
  for (uint i = t.x * 4u; i < Dk; i += 128u) mem += dot(ld4(S + i) * g, ld4(k + i));
  mem = simd_sum(mem);
  float delta = (cb[v_off + rem] - mem) * beta;
  float o = 0.0f;
  for (uint i = t.x * 4u; i < Dk; i += 128u) {
    float4 kv = ld4(k + i);
    float4 sv = ld4(S + i) * g + kv * delta;
    *(device packed_float4 *)(S + i) = packed_float4(sv);
    o += dot(sv, ld4(q + i));
  }
  o = simd_sum(o);
  if (t.x == 0u) yb[rem] = o;
}

// Batched QKV norm + RoPE + per-slot KV cache write across n slots in 1 dispatch!
// Legacy (`ElasticCap=false`): p = [hd, heads, kvh, eps, theta, max_pos, scale, R, n, pos0..pos7]
// Elastic (`ElasticCap=true`): ... + cap0..cap7
template <bool ElasticCap>
static inline void q4_qkv_batch_core(
    const device float *qraw, const device float *kraw, const device float *vraw,
    const device ushort *wq, const device ushort *wk,
    device half *qh_all, device float *gate,
    device half *k0, device half *k1, device half *k2, device half *k3,
    device half *k4, device half *k5, device half *k6, device half *k7,
    device half *v0, device half *v1, device half *v2, device half *v3,
    device half *v4, device half *v5, device half *v6, device half *v7,
    constant uint *p, uint2 t) {
  uint hd = p[0], heads = p[1], kvh = p[2], R = p[7], hf = R / 2u, n = p[8];
  uint rows_per = heads + 2u * kvh;
  uint b_idx = t.y / rows_per;
  uint ly = t.y - b_idx * rows_per;
  if (b_idx >= n) return;
  uint pos_u = p[9u + b_idx];
  uint slot_cap = ElasticCap ? p[17u + b_idx] : p[5];
  device half *k16 = (b_idx == 0u) ? k0 : (b_idx == 1u) ? k1 : (b_idx == 2u) ? k2 : (b_idx == 3u) ? k3
                   : (b_idx == 4u) ? k4 : (b_idx == 5u) ? k5 : (b_idx == 6u) ? k6 : k7;
  device half *v16 = (b_idx == 0u) ? v0 : (b_idx == 1u) ? v1 : (b_idx == 2u) ? v2 : (b_idx == 3u) ? v3
                   : (b_idx == 4u) ? v4 : (b_idx == 5u) ? v5 : (b_idx == 6u) ? v6 : v7;
  const device float *qr = qraw + ulong(b_idx) * 2ul * heads * hd;
  const device float *kr = kraw + ulong(b_idx) * kvh * hd;
  const device float *vr = vraw + ulong(b_idx) * kvh * hd;
  device half *qh = qh_all + ulong(b_idx) * heads * hd;
  device float *go = gate + ulong(b_idx) * heads * hd;
  if (ly >= heads + kvh) {
    uint vh = ly - heads - kvh;
    for (uint i = t.x; i < hd; i += 32u) v16[(ulong(vh) * slot_cap + pos_u) * hd + i] = half(vr[vh * hd + i]);
    return;
  }
  bool isq = ly < heads;
  uint hi = isq ? ly : ly - heads;
  const device float *v = isq ? qr + ulong(hi) * 2ul * hd : kr + ulong(hi) * hd;
  const device ushort *w = isq ? wq : wk;
  float ss = 0.0f;
  for (uint i = t.x; i < hd; i += 32u) ss += v[i] * v[i];
  ss = simd_sum(ss);
  float r = rsqrt(ss / float(hd) + as_type<float>(p[3]));
  float pos = float(pos_u), scale = isq ? as_type<float>(p[6]) : 1.0f;
  for (uint i = t.x; i < hd; i += 32u) {
    float x = v[i] * r * bf(w[i]);
    if (i < R) {
      uint lo = i < hf ? i : i - hf;
      float a = v[lo] * r * bf(w[lo]), b = v[lo + hf] * r * bf(w[lo + hf]);
      float ang = pos * pow(as_type<float>(p[4]), -float(lo) / float(hf));
      float cs = cos(ang), sn = sin(ang);
      x = i < hf ? a * cs - b * sn : a * sn + b * cs;
    }
    if (isq) qh[hi * hd + i] = half(x * scale); else k16[(ulong(hi) * slot_cap + pos_u) * hd + i] = half(x);
    if (isq) go[hi * hd + i] = v[hd + i];
  }
}

kernel void q4_qkv_batch(device const float *qraw [[buffer(0)]], device const float *kraw [[buffer(1)]],
                         device const float *vraw [[buffer(2)]], device const ushort *wq [[buffer(3)]],
                         device const ushort *wk [[buffer(4)]], device half *qh_all [[buffer(5)]],
                         device float *gate [[buffer(6)]],
                         device half *k0 [[buffer(7)]], device half *k1 [[buffer(8)]],
                         device half *k2 [[buffer(9)]], device half *k3 [[buffer(10)]],
                         device half *k4 [[buffer(11)]], device half *k5 [[buffer(12)]],
                         device half *k6 [[buffer(13)]], device half *k7 [[buffer(14)]],
                         device half *v0 [[buffer(15)]], device half *v1 [[buffer(16)]],
                         device half *v2 [[buffer(17)]], device half *v3 [[buffer(18)]],
                         device half *v4 [[buffer(19)]], device half *v5 [[buffer(20)]],
                         device half *v6 [[buffer(21)]], device half *v7 [[buffer(22)]],
                         constant uint *p [[buffer(30)]], uint2 t [[thread_position_in_grid]]) {
  q4_qkv_batch_core<false>(qraw, kraw, vraw, wq, wk, qh_all, gate, k0, k1, k2, k3, k4, k5, k6, k7, v0, v1, v2, v3, v4, v5, v6, v7, p, t);
}

kernel void q4_qkv_batch_elastic(device const float *qraw [[buffer(0)]], device const float *kraw [[buffer(1)]],
                                 device const float *vraw [[buffer(2)]], device const ushort *wq [[buffer(3)]],
                                 device const ushort *wk [[buffer(4)]], device half *qh_all [[buffer(5)]],
                                 device float *gate [[buffer(6)]],
                                 device half *k0 [[buffer(7)]], device half *k1 [[buffer(8)]],
                                 device half *k2 [[buffer(9)]], device half *k3 [[buffer(10)]],
                                 device half *k4 [[buffer(11)]], device half *k5 [[buffer(12)]],
                                 device half *k6 [[buffer(13)]], device half *k7 [[buffer(14)]],
                                 device half *v0 [[buffer(15)]], device half *v1 [[buffer(16)]],
                                 device half *v2 [[buffer(17)]], device half *v3 [[buffer(18)]],
                                 device half *v4 [[buffer(19)]], device half *v5 [[buffer(20)]],
                                 device half *v6 [[buffer(21)]], device half *v7 [[buffer(22)]],
                                 constant uint *p [[buffer(30)]], uint2 t [[thread_position_in_grid]]) {
  q4_qkv_batch_core<true>(qraw, kraw, vraw, wq, wk, qh_all, gate, k0, k1, k2, k3, k4, k5, k6, k7, v0, v1, v2, v3, v4, v5, v6, v7, p, t);
}

// Batched Metal 4 FlashAttention segment pass across ALL n slots in 1 dispatch!
// Grid: gx = 128 * max_segs, gy = n * kvh, gw = 128.
// Legacy (`ElasticCap=false`): p = [hpg, hd, kvh, KS, max_segs, heads, n, pos0..pos7, sg0..sg7, segs0..segs7]
// Elastic (`ElasticCap=true`): ... + ks0..ks7
template <bool ElasticCap>
static inline void q4_flseg_batch_core(
    device half *qh_all, device float *po_all, device float *pm_all, device float *ps_all,
    device half *k0, device half *k1, device half *k2, device half *k3,
    device half *k4, device half *k5, device half *k6, device half *k7,
    device half *v0, device half *v1, device half *v2, device half *v3,
    device half *v4, device half *v5, device half *v6, device half *v7,
    threadgroup half *st, threadgroup float *pmx, threadgroup float *psm, threadgroup float *fac,
    constant uint *p, uint3 tg, uint lid) {
  uint rows = p[0], hd = p[1], kvh = p[2], max_segs = p[4], heads = p[5], n = p[6];
  uint b_idx = tg.y / kvh;
  uint kh = tg.y - b_idx * kvh;
  uint seg = tg.x;
  if (b_idx >= n) return;
  uint KS_b = ElasticCap ? p[31u + b_idx] : p[3];
  uint pos = p[7u + b_idx];
  uint sg_sz = p[15u + b_idx];
  uint segs = p[23u + b_idx];
  if (seg >= segs) return;
  device half *k = (b_idx == 0u) ? k0 : (b_idx == 1u) ? k1 : (b_idx == 2u) ? k2 : (b_idx == 3u) ? k3
                 : (b_idx == 4u) ? k4 : (b_idx == 5u) ? k5 : (b_idx == 6u) ? k6 : k7;
  device half *v = (b_idx == 0u) ? v0 : (b_idx == 1u) ? v1 : (b_idx == 2u) ? v2 : (b_idx == 3u) ? v3
                 : (b_idx == 4u) ? v4 : (b_idx == 5u) ? v5 : (b_idx == 6u) ? v6 : v7;
  device half *q = qh_all + ulong(b_idx) * heads * hd;
  uint kb = seg * sg_sz;
  uint rounds = kb > pos ? 0u : min(sg_sz / 256u, (pos - kb) / 256u + 1u);
  uint row = lid % 32u, c0 = (lid / 32u) * 64u;
  bool live = row < rows;
  ulong slot = ((ulong(b_idx) * kvh + kh) * max_segs + seg) * rows;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> Q(q + ulong(kh) * rows * hd, dextents<int32_t, 2>(hd, rows));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> Out(po_all + slot * hd, dextents<int32_t, 2>(hd, rows));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> S(st, dextents<int32_t, 2>(256, rows));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> V0(v + ulong(kh) * KS_b, dextents<int32_t, 2>(hd, 256));
  constexpr auto d1 = matmul2d_descriptor(32, 256, 256, false, true, true);
  constexpr auto d2 = matmul2d_descriptor(32, 128, 256, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d1, execution_simdgroups<4>> op1;
  matmul2d<d2, execution_simdgroups<4>> op2;
  auto o0 = op2.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(S)>, metal::remove_addrspace_t<decltype(V0)>, float>();
  auto o1 = op2.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(S)>, metal::remove_addrspace_t<decltype(V0)>, float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
    if (o0.is_valid_element(i)) o0[i] = 0;
    if (o1.is_valid_element(i)) o1[i] = 0;
  }
  float mx = -INFINITY, sm = 0.0f;
  threadgroup half *mine = st + row * 256u + c0;
  const float4 lane = float4(0.0f, 1.0f, 2.0f, 3.0f);
  for (uint kt = 0u; kt < rounds; kt++) {
    uint k0_off = kb + kt * 256u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> K(k + ulong(kh) * KS_b + ulong(k0_off) * hd, dextents<int32_t, 2>(hd, 256));
    op1.run(Q, K, S);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lm = -INFINITY;
    float lim = float(pos) - float(k0_off + c0);
    if (live) {
      float4 m4 = float4(-INFINITY);
      for (uint c = 0u; c < 64u; c += 4u) {
        float4 sv = float4(*(threadgroup packed_half4 *)(mine + c));
        m4 = max(m4, select(float4(-INFINITY), sv, (lane + float(c)) <= lim));
      }
      lm = max(max(m4.x, m4.y), max(m4.z, m4.w));
    }
    pmx[lid] = lm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float nm = max(max(mx, pmx[row]), max(max(pmx[row + 32u], pmx[row + 64u]), pmx[row + 96u]));
    float f = live ? exp(mx - nm) : 1.0f, add = 0.0f;
    if (live) {
      float4 a4 = 0.0f;
      for (uint c = 0u; c < 64u; c += 4u) {
        threadgroup packed_half4 *sp = (threadgroup packed_half4 *)(mine + c);
        half4 e = half4(select(float4(0.0f), exp(float4(*sp) - nm), (lane + float(c)) <= lim));
        *sp = packed_half4(e);
        a4 += float4(e);
      }
      add = (a4.x + a4.y) + (a4.z + a4.w);
    }
    psm[lid] = add;
    if (lid < 32u) fac[lid] = f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sm = sm * f + ((psm[row] + psm[row + 32u]) + (psm[row + 64u] + psm[row + 96u]));
    mx = nm;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
      if (o0.is_valid_element(i)) {
        auto id = o0.get_multidimensional_index(i);
        o0[i] *= fac[id[1]];
      }
      if (o1.is_valid_element(i)) {
        auto id = o1.get_multidimensional_index(i);
        o1[i] *= fac[id[1]];
      }
    }
    tensor<device half, dextents<int32_t, 2>, tensor_inline> V(v + ulong(kh) * KS_b + ulong(k0_off) * hd, dextents<int32_t, 2>(hd, 256));
    op2.run(S, V, o0);
    auto V1 = V.slice(128, 0);
    op2.run(S, V1, o1);
  }
  if (lid < rows) { pm_all[slot + lid] = mx; ps_all[slot + lid] = sm; }
  o0.store(Out);
  auto Out1 = Out.slice(128, 0);
  o1.store(Out1);
}

kernel void q4_flseg_batch(device half *qh_all [[buffer(0)]], device float *po_all [[buffer(1)]],
                           device float *pm_all [[buffer(2)]], device float *ps_all [[buffer(3)]],
                           device half *k0 [[buffer(4)]], device half *k1 [[buffer(5)]],
                           device half *k2 [[buffer(6)]], device half *k3 [[buffer(7)]],
                           device half *k4 [[buffer(8)]], device half *k5 [[buffer(9)]],
                           device half *k6 [[buffer(10)]], device half *k7 [[buffer(11)]],
                           device half *v0 [[buffer(12)]], device half *v1 [[buffer(13)]],
                           device half *v2 [[buffer(14)]], device half *v3 [[buffer(15)]],
                           device half *v4 [[buffer(16)]], device half *v5 [[buffer(17)]],
                           device half *v6 [[buffer(18)]], device half *v7 [[buffer(19)]],
                           constant uint *p [[buffer(30)]], uint3 tg [[threadgroup_position_in_grid]],
                           uint lid [[thread_index_in_threadgroup]]) {
  threadgroup half st[32 * 256];
  threadgroup float pmx[128];
  threadgroup float psm[128];
  threadgroup float fac[32];
  q4_flseg_batch_core<false>(qh_all, po_all, pm_all, ps_all, k0, k1, k2, k3, k4, k5, k6, k7, v0, v1, v2, v3, v4, v5, v6, v7, st, pmx, psm, fac, p, tg, lid);
}

kernel void q4_flseg_batch_elastic(device half *qh_all [[buffer(0)]], device float *po_all [[buffer(1)]],
                                   device float *pm_all [[buffer(2)]], device float *ps_all [[buffer(3)]],
                                   device half *k0 [[buffer(4)]], device half *k1 [[buffer(5)]],
                                   device half *k2 [[buffer(6)]], device half *k3 [[buffer(7)]],
                                   device half *k4 [[buffer(8)]], device half *k5 [[buffer(9)]],
                                   device half *k6 [[buffer(10)]], device half *k7 [[buffer(11)]],
                                   device half *v0 [[buffer(12)]], device half *v1 [[buffer(13)]],
                                   device half *v2 [[buffer(14)]], device half *v3 [[buffer(15)]],
                                   device half *v4 [[buffer(16)]], device half *v5 [[buffer(17)]],
                                   device half *v6 [[buffer(18)]], device half *v7 [[buffer(19)]],
                                   constant uint *p [[buffer(30)]], uint3 tg [[threadgroup_position_in_grid]],
                                   uint lid [[thread_index_in_threadgroup]]) {
  threadgroup half st[32 * 256];
  threadgroup float pmx[128];
  threadgroup float psm[128];
  threadgroup float fac[32];
  q4_flseg_batch_core<true>(qh_all, po_all, pm_all, ps_all, k0, k1, k2, k3, k4, k5, k6, k7, v0, v1, v2, v3, v4, v5, v6, v7, st, pmx, psm, fac, p, tg, lid);
}

// Batched FlashAttention segment merge across ALL n slots in 1 dispatch!
// Grid: gx = (n * heads * hd) / 4. p = [heads, hd, hpg, max_segs, n, segs0..segs7]
kernel void q4_flmerge_batch(device const float *po_all [[buffer(0)]], device const float *pm_all [[buffer(1)]],
                             device const float *ps_all [[buffer(2)]], device float *out [[buffer(3)]],
                             constant uint *p [[buffer(30)]], uint idx [[thread_position_in_grid]]) {
  uint heads = p[0], hd = p[1], hpg = p[2], max_segs = p[3], n = p[4];
  uint qw4 = (heads * hd) >> 2;
  uint b_idx = idx / qw4;
  uint i = idx - b_idx * qw4;
  if (b_idx >= n) return;
  uint segs = p[5u + b_idx];
  uint kvh = heads / hpg;
  uint r = i / (hd >> 2), d = (i % (hd >> 2)) << 2;
  uint kh = r / hpg, j = r - kh * hpg;
  ulong base_slot = (ulong(b_idx) * kvh + kh) * max_segs;
  float M = -INFINITY;
  for (uint s = 0u; s < segs; s++) M = max(M, pm_all[(base_slot + s) * hpg + j]);
  float4 num = 0.0f;
  float den = 0.0f;
  for (uint s = 0u; s < segs; s++) {
    ulong at = (base_slot + s) * hpg + j;
    float w = exp(pm_all[at] - M);
    den += w * ps_all[at];
    num += w * ld4(po_all + at * hd + d);
  }
  *(device packed_float4 *)(out + ulong(b_idx) * heads * hd + ulong(r) * hd + d) = packed_float4(num / den);
}

// ---- Qwen4 Native MTP (Multi-Token Prediction) & Speculative Verification Kernels ----

static inline ushort q4_f32_to_bf16(float f) {
  uint u = as_type<uint>(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16) | 0x0040u);
  uint lsb = (u >> 16) & 1u;
  return ushort((u + 0x7FFFu + lsb) >> 16);
}

// GPU BF16 -> MLX affine Q4/Q5/Q8 quantizer (group_size = 64, BF16 scales/biases, U32 weights).
// One 32-lane SIMD threadgroup per (row o, group g).
// Grid: (total_groups * 32, 1, 1), TG: (32, 1, 1). p = [rows, D_in, bits, gs]
kernel void q4_quant_bf16_affine(device const ushort *src [[buffer(0)]],
                                 device uchar *w_packed [[buffer(1)]],
                                 device ushort *scales [[buffer(2)]],
                                 device ushort *biases [[buffer(3)]],
                                 constant uint *p [[buffer(30)]],
                                 uint gid [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  uint rows = p[0], D_in = p[1], bits = p[2], gs = p[3];
  uint n_groups = D_in / gs;
  if (gid >= rows * n_groups) return;
  uint o = gid / n_groups;
  uint g = gid % n_groups;
  uint k0 = g * gs;
  const device ushort *srow = src + ulong(o) * ulong(D_in) + ulong(k0);
  uint row_bytes = (bits == 8u) ? D_in : (bits == 4u) ? (D_in >> 1) : ((D_in >> 3) * 5u);
  device uchar *wrow = w_packed + ulong(o) * ulong(row_bytes);
  ulong goff = ulong(o) * ulong(n_groups) + ulong(g);

  float vals[8];
  uint n_it = (gs + 31u) >> 5;
  float lmin = INFINITY, lmax = -INFINITY;
  for (uint it = 0u; it < n_it; it++) {
    uint j = it * 32u + lane;
    if (j < gs) {
      float v = bf(srow[j]);
      vals[it] = v;
      lmin = min(lmin, v);
      lmax = max(lmax, v);
    }
  }
  float gmin = simd_min(lmin);
  float gmax = simd_max(lmax);
  float qmax = float((1u << bits) - 1u);
  ushort sb = q4_f32_to_bf16((gmax - gmin) / qmax);
  ushort bb = q4_f32_to_bf16(gmin);
  float sc = bf(sb);
  float bi = bf(bb);
  float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) {
    scales[goff] = sb;
    biases[goff] = bb;
  }

  threadgroup uchar qbuf[256];
  for (uint it = 0u; it < n_it; it++) {
    uint j = it * 32u + lane;
    if (j < gs) {
      float qf = clamp(rint((vals[it] - bi) * inv_s), 0.0f, qmax);
      qbuf[j] = uchar(uint(qf));
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  if (bits == 8u) {
    for (uint it = 0u; it < n_it; it++) {
      uint j = it * 32u + lane;
      if (j < gs) wrow[k0 + j] = qbuf[j];
    }
  } else if (bits == 4u) {
    uint n_bytes = gs >> 1;
    for (uint b = lane; b < n_bytes; b += 32u) {
      uchar lo = qbuf[b * 2u] & 0xFu;
      uchar hi = qbuf[b * 2u + 1u] & 0xFu;
      wrow[(k0 >> 1) + b] = lo | uchar(hi << 4);
    }
  } else {
    uint n_chunks = gs >> 3;
    for (uint c = lane; c < n_chunks; c += 32u) {
      uint base = c * 8u;
      uint q0 = qbuf[base + 0u], q1 = qbuf[base + 1u], q2 = qbuf[base + 2u], q3 = qbuf[base + 3u];
      uint q4 = qbuf[base + 4u], q5 = qbuf[base + 5u], q6 = qbuf[base + 6u], q7 = qbuf[base + 7u];
      uint lo = q0 | (q1 << 5) | (q2 << 10) | (q3 << 15) | (q4 << 20) | (q5 << 25) | ((q6 & 3u) << 30);
      uint hi = (q6 >> 2) | (q7 << 3);
      device uchar *dst = wrow + ulong((k0 >> 3) + c) * 5ul;
      dst[0] = uchar(lo & 0xFFu);
      dst[1] = uchar((lo >> 8) & 0xFFu);
      dst[2] = uchar((lo >> 16) & 0xFFu);
      dst[3] = uchar((lo >> 24) & 0xFFu);
      dst[4] = uchar(hi & 0xFFu);
    }
  }
}

// Full-width RMSNorm over D elements (used for pre_fc_norm_embedding [2048] and pre_fc_norm_hidden [8192]).
// Weights have +1.0 pre-baked (GemmaRMSNorm).
// Grid: gx = 32, gy = n, gw = 32. p = [D, eps]
kernel void q4_rms_full(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                        device float *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                        uint2 t [[thread_position_in_grid]]) {
  uint D = p[0], row = t.y;
  const device float *xr = x + ulong(row) * D;
  device float *orow = out + ulong(row) * D;
  float ss = 0.0f;
  for (uint i = t.x * 4u; i < D; i += 128u) {
    float4 v = ld4(xr + i);
    ss += dot(v, v);
  }
  ss = simd_sum(ss);
  float r = rsqrt(ss / float(D) + as_type<float>(p[1]));
  for (uint i = t.x * 4u; i < D; i += 128u) {
    *(device packed_float4 *)(orow + i) = packed_float4(ld4(xr + i) * r * qwbf4(w + i));
  }
}

// Single-token 8-bit embedding lookup reading token id from GPU buffer `ids[idx]` (zero CPU sync between draft steps!).
// Grid: gx = H. p = [H, idx]
kernel void q4_emb8_from_buf(device const uint *w [[buffer(0)]], device const ushort *s [[buffer(1)]],
                             device const ushort *b [[buffer(2)]], device const uint *ids [[buffer(3)]],
                             device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                             uint i [[thread_position_in_grid]]) {
  uint H = p[0], id = ids[p[1]];
  uint words = H >> 2, grp_per = H >> 6;
  uint wi = i >> 2, sub = (i & 3u) << 3;
  uint grp = i >> 6;
  uint v = (w[ulong(id) * words + wi] >> sub) & 255u;
  out[i] = float(v) * bf(s[ulong(id) * grp_per + grp]) + bf(b[ulong(id) * grp_per + grp]);
}

// Fused shared fc_hidden across all hc=4 streams + unit-weight residual broadcast of fc_emb_out:
// Reads fc_hidden [H, H] ONCE for all 4 streams!
// out[c * H + row] = dot(W_fch[row], h_norm[c * H .. (c+1)*H]) + fc_e[row]
// Grid: gx = 128, gy = (H + 3) / 4, gw = 128. p = [H, hc]
kernel void q4_mtp_fch_add(device const uint *w [[buffer(0)]], device const ushort *s [[buffer(1)]],
                           device const ushort *b [[buffer(2)]], device const float *h_norm [[buffer(3)]],
                           device const float *fc_e [[buffer(4)]], device float *out [[buffer(5)]],
                           constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint H = p[0], hc = p[1];
  uint row = gt.y * 4u + sg;
  if (row >= H) return;
  uint words = H >> 2, grp_per = H >> 6, quads = words >> 2;
  const device uint4 *w4 = (const device uint4 *)(w + ulong(row) * words);
  const device ushort *sr = s + ulong(row) * grp_per;
  const device ushort *br = b + ulong(row) * grp_per;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint q = lane; q < quads; q += 32u) {
    uint grp = q >> 2;
    float sc = bf(sr[grp]), bi = bf(br[grp]);
    uint4 v = w4[q];
    uint base = q << 4;
    float4 f0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24));
    float4 f1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24));
    float4 f2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24));
    float4 f3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24));
    // Stream 0
    {
      const device float *x = h_norm + base;
      float4 x0 = ld4(x), x1 = ld4(x + 4u), x2 = ld4(x + 8u), x3 = ld4(x + 12u);
      float4 sx4 = x0 + x1 + x2 + x3;
      acc0 += (dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3)) * sc + (sx4.x + sx4.y + sx4.z + sx4.w) * bi;
    }
    if (hc > 1u) {
      const device float *x = h_norm + H + base;
      float4 x0 = ld4(x), x1 = ld4(x + 4u), x2 = ld4(x + 8u), x3 = ld4(x + 12u);
      float4 sx4 = x0 + x1 + x2 + x3;
      acc1 += (dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3)) * sc + (sx4.x + sx4.y + sx4.z + sx4.w) * bi;
    }
    if (hc > 2u) {
      const device float *x = h_norm + 2u * H + base;
      float4 x0 = ld4(x), x1 = ld4(x + 4u), x2 = ld4(x + 8u), x3 = ld4(x + 12u);
      float4 sx4 = x0 + x1 + x2 + x3;
      acc2 += (dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3)) * sc + (sx4.x + sx4.y + sx4.z + sx4.w) * bi;
    }
    if (hc > 3u) {
      const device float *x = h_norm + 3u * H + base;
      float4 x0 = ld4(x), x1 = ld4(x + 4u), x2 = ld4(x + 8u), x3 = ld4(x + 12u);
      float4 sx4 = x0 + x1 + x2 + x3;
      acc3 += (dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3)) * sc + (sx4.x + sx4.y + sx4.z + sx4.w) * bi;
    }
  }
  acc0 = simd_sum(acc0);
  acc1 = simd_sum(acc1);
  acc2 = simd_sum(acc2);
  acc3 = simd_sum(acc3);
  if (lane == 0u) {
    float fe = fc_e[row];
    out[row] = acc0 + fe;
    if (hc > 1u) out[H + row] = acc1 + fe;
    if (hc > 2u) out[2u * H + row] = acc2 + fe;
    if (hc > 3u) out[3u * H + row] = acc3 + fe;
  }
}

// GPU argmax reduce writing directly to picks[dst_idx] (for single-commit K-step MTP drafting!).
// Grid: gx = 32, gy = 1, gw = 32. p = [chunks, dst_idx]
kernel void q4_argr_at(device const uint *part [[buffer(0)]], device uint *picks [[buffer(1)]],
                       constant uint *p [[buffer(30)]], uint li [[thread_index_in_simdgroup]]) {
  uint chunks = p[0], dst_idx = p[1];
  float best = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  for (uint c = li; c < chunks; c += 32u) {
    float v = as_type<float>(part[c * 2u]);
    uint idx = part[c * 2u + 1u];
    if (v > best || (v == best && idx < bi)) { best = v; bi = idx; }
  }
  float mv = simd_max(best);
  uint mi = simd_min(best == mv ? bi : 0xFFFFFFFFu);
  if (li == 0u) picks[dst_idx] = mi;
}

// Non-destructive PLE dilated conv1d for speculative verify: reads st_in (const), writes updated
// state after n tokens to st_out, and updates H[0..n-1, c] += gated + silu(conv).
// Grid: gx = C. p = [C, p0, n]
kernel void q4_ple_conv_v(device const float *gated [[buffer(0)]], device const float *normed [[buffer(1)]],
                          device const float *st_in [[buffer(2)]], device float *st_out [[buffer(3)]],
                          device const ushort *cw [[buffer(4)]], device float *H [[buffer(5)]],
                          constant uint *p [[buffer(30)]], uint c [[thread_position_in_grid]]) {
  uint C = p[0], p0 = p[1], n = p[2];
  float ring[9];
  for (uint k = 0u; k < 9u; k++) ring[k] = st_in[ulong(k) * C + c];
  float w0 = bf(cw[c * 4u]), w1 = bf(cw[c * 4u + 1u]), w2 = bf(cw[c * 4u + 2u]), w3 = bf(cw[c * 4u + 3u]);
  for (uint pp = 0u; pp < n; pp++) {
    uint pos = p0 + pp;
    uint s0 = pos % 9u, s1 = (pos + 3u) % 9u, s2 = (pos + 6u) % 9u;
    float x0 = pos >= 9u ? ring[s0] : 0.0f;
    float x1 = pos >= 6u ? ring[s1] : 0.0f;
    float x2 = pos >= 3u ? ring[s2] : 0.0f;
    uint idx = ulong(pp) * C + c;
    float x3 = normed[idx];
    float v = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
    ring[s0] = x3;
    H[idx] += gated[idx] + v / (1.0f + exp(-v));
  }
  for (uint k = 0u; k < 9u; k++) st_out[ulong(k) * C + c] = ring[k];
}

// Lightweight PLE conv1d state-only replay for partial acceptance (kept < nb): updates st in-place.
// Grid: gx = C. p = [C, p0, kept]
kernel void q4_ple_conv_replay(device const float *normed [[buffer(0)]], device float *st [[buffer(1)]],
                               constant uint *p [[buffer(30)]], uint c [[thread_position_in_grid]]) {
  uint C = p[0], p0 = p[1], kept = p[2];
  for (uint pp = 0u; pp < kept; pp++) {
    uint pos = p0 + pp;
    st[ulong(pos % 9u) * C + c] = normed[ulong(pp) * C + c];
  }
}

// QSA sparse attention with shared top-k blocks from MTP step 0 (`index_share_for_mtp_iteration`):
// Attends to step 0's K selected blocks plus the open-group tail from `((sel_pos+1)/cr)*cr .. pos`.
// Grid: gx = 32, gy = heads, gw = 32. p = [hd, heads, kvh, max_pos, K, cr, pos, sel_pos]
kernel void q4_qsa_attend_shared(device const float *q [[buffer(0)]], device const half *k16 [[buffer(1)]],
                                 device const half *v16 [[buffer(2)]], device const uint *sel_blk [[buffer(3)]],
                                 device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                                 uint2 t [[thread_position_in_grid]]) {
  uint hd = p[0], heads = p[1], kvh = p[2], max_pos = p[3], K = p[4], cr = p[5], pos = p[6], sel_pos = p[7];
  uint h = t.y, kh = h / (heads / kvh);
  const device float *qh = q + ulong(h) * hd;
  const device half *kbase = k16 + ulong(kh) * max_pos * hd;
  const device half *vbase = v16 + ulong(kh) * max_pos * hd;
  float acc[8];
  for (uint j = 0u; j < 8u; j++) acc[j] = 0.0f;
  float m = -1e30f, l = 0.0f;
  uint n_complete = (sel_pos + 1u) / cr;
  uint tail_start = n_complete * cr;
  uint n_tail = (pos + 1u > tail_start) ? (pos + 1u - tail_start) : 0u;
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

// ---- Parallel Multi-Threadgroup GPU Top-K / Top-P Sampling (248,320+ Vocab, Batched B >= 1) ----

// Stage 1: Splits vocab V across 64 threadgroups per batch row (256 threads/TG -> <=16 elems/thread for V<=262144).
// Single DRAM pass per row: when top_k_flag==0 computes exact chunk online logsumexp (chunk_m, chunk_s);
// when top_k_flag!=0 skips all exp() calls completely; extracts exact chunk Top-K_eff in registers using
// cached per-thread max (only the single winning thread per round rescans its <=16 register elements!).
// Grid: gx = 256 * 64, gy = B, gw = 256. p = [V, K_eff, cap_bits, inv_temp_bits, top_k_flag]
kernel void q4_sample_topk_s1(device const float *logits [[buffer(0)]],
                              device float *cand_v [[buffer(1)]],
                              device uint *cand_i [[buffer(2)]],
                              device float *chunk_m [[buffer(3)]],
                              device float *chunk_s [[buffer(4)]],
                              constant uint *p [[buffer(30)]],
                              uint3 tg [[threadgroup_position_in_grid]],
                              uint lid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  uint V = p[0], K_eff = p[1], top_k_flag = p[4];
  float cap = as_type<float>(p[2]);
  float inv_temp = as_type<float>(p[3]);
  uint c = tg.x;
  uint b = tg.y;
  uint start = uint((ulong(c) * ulong(V)) / 64ul);
  uint end = uint((ulong(c + 1u) * ulong(V)) / 64ul);
  const device float *row = logits + ulong(b) * ulong(V);

  float vals[16];
  uint idxs[16];
  uint cnt = 0u;
  float lm = -INFINITY, ls = 0.0f;
  float bv = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  uint bslot = 0u;
  for (uint i = start + lid; i < end && cnt < 16u; i += 256u) {
    float raw = row[i];
    float v = (cap > 0.0f) ? (cap * tanh(raw / cap)) : raw;
    vals[cnt] = v;
    idxs[cnt] = i;
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
      bslot = cnt;
    }
    cnt++;
    if (top_k_flag == 0u) {
      float x = v * inv_temp;
      if (x > lm) {
        ls = (lm > -INFINITY ? ls * exp(lm - x) : 0.0f) + 1.0f;
        lm = x;
      } else if (x > -INFINITY) {
        ls += exp(x - lm);
      }
    }
  }

  threadgroup float sg_v[8];
  threadgroup uint sg_i[8];
  threadgroup float sg_s[8];
  threadgroup uint win_idx_tg;

  if (top_k_flag == 0u) {
    float sm = simd_max(lm);
    float ss = simd_sum((lm > -INFINITY && sm > -INFINITY) ? (ls * exp(lm - sm)) : 0.0f);
    if (lane == 0u) {
      sg_v[sg] = sm;
      sg_s[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float m8 = (lane < 8u) ? sg_v[lane] : -INFINITY;
      float s8 = (lane < 8u) ? sg_s[lane] : 0.0f;
      float gm = simd_max(m8);
      float gs = simd_sum((m8 > -INFINITY && gm > -INFINITY) ? (s8 * exp(m8 - gm)) : 0.0f);
      if (lane == 0u) {
        chunk_m[b * 64u + c] = gm;
        chunk_s[b * 64u + c] = gs;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Exact chunk Top-K_eff extraction in registers: only the 1 winning thread rescans per k!
  for (uint k = 0u; k < K_eff; k++) {
    float smv = simd_max(bv);
    uint smi = simd_min(bv == smv ? bi : 0xFFFFFFFFu);
    if (lane == 0u) {
      sg_v[sg] = smv;
      sg_i[sg] = smi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float v8 = (lane < 8u) ? sg_v[lane] : -INFINITY;
      uint i8 = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
      float gmv = simd_max(v8);
      uint gmi = simd_min(v8 == gmv ? i8 : 0xFFFFFFFFu);
      if (lane == 0u) {
        win_idx_tg = gmi;
        ulong dst = (ulong(b) * 64ul + ulong(c)) * ulong(K_eff) + ulong(k);
        cand_v[dst] = gmv;
        cand_i[dst] = gmi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (bi == win_idx_tg && bi != 0xFFFFFFFFu) {
      vals[bslot] = -INFINITY;
      bv = -INFINITY;
      bi = 0xFFFFFFFFu;
      for (uint j = 0u; j < cnt; j++) {
        if (vals[j] > bv || (vals[j] == bv && idxs[j] < bi)) {
          bv = vals[j];
          bi = idxs[j];
          bslot = j;
        }
      }
    }
  }
}

// Stage 2: Merges 64 * K_eff candidates per batch row -> exact global Top-K_eff sorted descending,
// applies exact top_k / top_p nucleus cutoff & samples u_buf[b] into out_picks[b] (and exports
// normalized top-K probs + mass for optional speculative rejection sampling!).
// Grid: gx = 256, gy = B, gw = 256. p = [K_eff, top_k_flag, top_p_bits, inv_temp_bits]
kernel void q4_sample_topk_s2(device const float *cand_v [[buffer(0)]],
                              device const uint *cand_i [[buffer(1)]],
                              device const float *chunk_m [[buffer(2)]],
                              device const float *chunk_s [[buffer(3)]],
                              device const float *u_buf [[buffer(4)]],
                              device uint *out_picks [[buffer(5)]],
                              device uint *out_ids [[buffer(6)]],
                              device float *out_probs [[buffer(7)]],
                              device float *out_mass [[buffer(8)]],
                              constant uint *p [[buffer(30)]],
                              uint3 tg [[threadgroup_position_in_grid]],
                              uint lid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  uint K_eff = p[0], top_k_flag = p[1];
  float top_p = as_type<float>(p[2]);
  float inv_temp = as_type<float>(p[3]);
  uint b = tg.y;
  uint total_cands = 64u * K_eff;
  ulong cbase = ulong(b) * ulong(total_cands);

  threadgroup float sg_v[8];
  threadgroup uint sg_i[8];
  threadgroup float sg_s[8];
  threadgroup float top_v[64];
  threadgroup uint top_i[64];
  threadgroup float g_m_tg;
  threadgroup float g_z_tg;
  threadgroup uint win_idx_tg;

  // 1. Reduce exact full-vocab (global_m, global_Z) across the 64 chunks (only needed for pure top_p)
  if (top_k_flag == 0u) {
    float lm = (lid < 64u) ? chunk_m[b * 64u + lid] : -INFINITY;
    float ls = (lid < 64u) ? chunk_s[b * 64u + lid] : 0.0f;
    float sm = simd_max(lm);
    float ss = simd_sum((lm > -INFINITY && sm > -INFINITY) ? (ls * exp(lm - sm)) : 0.0f);
    if (lane == 0u) {
      sg_v[sg] = sm;
      sg_s[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float m8 = (lane < 8u) ? sg_v[lane] : -INFINITY;
      float s8 = (lane < 8u) ? sg_s[lane] : 0.0f;
      float gm = simd_max(m8);
      float gs = simd_sum((m8 > -INFINITY && gm > -INFINITY) ? (s8 * exp(m8 - gm)) : 0.0f);
      if (lane == 0u) {
        g_m_tg = gm;
        g_z_tg = gs;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 2. Load 64 * K_eff candidates into registers (<=16 per thread for K_eff <= 64) + cache thread max
  float vals[16];
  uint idxs[16];
  uint cnt = 0u;
  float bv = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  uint bslot = 0u;
  for (uint i = lid; i < total_cands && cnt < 16u; i += 256u) {
    float v = cand_v[cbase + i];
    uint id = cand_i[cbase + i];
    vals[cnt] = v;
    idxs[cnt] = id;
    if (v > bv || (v == bv && id < bi)) {
      bv = v;
      bi = id;
      bslot = cnt;
    }
    cnt++;
  }

  // 3. Extract exact global Top-K_eff sorted descending (only 1 winning thread rescans per k!)
  for (uint k = 0u; k < K_eff; k++) {
    float smv = simd_max(bv);
    uint smi = simd_min(bv == smv ? bi : 0xFFFFFFFFu);
    if (lane == 0u) {
      sg_v[sg] = smv;
      sg_i[sg] = smi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float v8 = (lane < 8u) ? sg_v[lane] : -INFINITY;
      uint i8 = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
      float gmv = simd_max(v8);
      uint gmi = simd_min(v8 == gmv ? i8 : 0xFFFFFFFFu);
      if (lane == 0u) {
        top_v[k] = gmv;
        top_i[k] = gmi;
        win_idx_tg = gmi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (bi == win_idx_tg && bi != 0xFFFFFFFFu) {
      vals[bslot] = -INFINITY;
      bv = -INFINITY;
      bi = 0xFFFFFFFFu;
      for (uint j = 0u; j < cnt; j++) {
        if (vals[j] > bv || (vals[j] == bv && idxs[j] < bi)) {
          bv = vals[j];
          bi = idxs[j];
          bslot = j;
        }
      }
    }
  }

  // 4. Softmax, top_p nucleus truncation, and deterministic inverse-CDF draw on thread 0
  if (lid == 0u) {
    float v0 = top_v[0];
    float probs[64];
    float sum_k = 0.0f;
    uint valid_k = 0u;
    for (uint j = 0u; j < K_eff; j++) {
      if (top_i[j] == 0xFFFFFFFFu) break;
      float pj = exp((top_v[j] - v0) * inv_temp);
      probs[j] = pj;
      sum_k += pj;
      valid_k = j + 1u;
    }
    if (valid_k == 0u) {
      out_picks[b] = 0xFFFFFFFFu;
      out_mass[b] = 0.0f;
      return;
    }
    float total = (top_k_flag != 0u) ? sum_k : (g_z_tg * exp(g_m_tg - v0 * inv_temp));
    float want = (top_p <= 0.0f || top_p > 1.0f) ? 1.0f : top_p;
    if (top_k_flag == 0u && sum_k < want * total) {
      // Flat distribution whose top_p nucleus exceeds 64 tokens -> signal exact CPU fallback
      out_picks[b] = 0xFFFFFFFFu;
      out_mass[b] = 0.0f;
      return;
    }
    float mass = 0.0f;
    uint kept = 0u;
    ulong obase = ulong(b) * ulong(K_eff);
    for (uint j = 0u; j < valid_k; j++) {
      out_ids[obase + j] = top_i[j];
      out_probs[obase + j] = probs[j];
      mass += probs[j];
      kept = j + 1u;
      if (mass >= want * total) break;
    }
    for (uint j = kept; j < K_eff; j++) {
      out_ids[obase + j] = 0xFFFFFFFFu;
      out_probs[obase + j] = 0.0f;
    }
    out_mass[b] = mass;
    float r = u_buf[b] * mass;
    uint pick = top_i[kept - 1u];
    for (uint j = 0u; j < kept; j++) {
      r -= probs[j];
      if (r <= 0.0f) {
        pick = top_i[j];
        break;
      }
    }
    out_picks[b] = pick;
  }
}

// ---- NVFP4 (FP4 E2M1 + block-16 FP8 E4M3) KV Cache & FP8 QSA Indexer ----
// NVFP4 row layout per (kh, pos) with Hd=256:
//   bytes [0..127]:  32 x uint32 (8 nibbles/word, even dim in low nibble)
//   bytes [128..143]: 16 x uchar FP8 E4M3 non-negative scales (block size 16)
// Total = 144 bytes/row (16-byte aligned; 3.56x smaller than 512-byte FP16).
// QSA indexer FP8 row layout per pos with idx_hd=128:
//   bytes [0..127]:  128 x uchar signed FP8 E4M3 values
//   bytes [128..131]: 1 x float scale
// Total = 132 bytes/row (4-byte aligned; 1.94x smaller than 256-byte FP16).

#define Q4_NVFP4_ROW 144ul
#define Q4_FP8_IDX_ROW 132ul

static inline half4 q4_u16_to_h4(ushort4 nib) {
  ushort4 raw = ((nib & ushort4(7u)) << ushort4(9u)) | ((nib & ushort4(8u)) << ushort4(12u));
  return as_type<half4>(raw) * 16384.0h;
}

static inline half q4_e4m3_to_h(uchar bits) {
  ushort v = bits & 127u;
  ushort sign_bit = ushort(ushort((bits >> 7) & 1u) << 15);
  ushort u = ushort((v << 7) | (((v + 1u) >> 7) << 14) | sign_bit);
  return as_type<half>(u) * 256.0h;
}

static inline uchar q4_f2e4m3(float x) {
  if (!(x > 0.0f)) return 0u;
  if (x >= 448.0f) return 0x7Eu;
  if (x < 0.015625f) {
    return uchar(min(8u, uint(rint(x * 512.0f))));
  }
  uint bits = as_type<uint>(x);
  uint f = (((bits >> 23) - 120u) << 3) | ((bits >> 20) & 7u);
  uint rem = bits & 0xFFFFFu;
  if (rem > 0x80000u || (rem == 0x80000u && (f & 1u) != 0u)) {
    f += 1u;
  }
  return uchar(min(f, 126u));
}

static inline uchar q4_f2e4m3_signed(float x) {
  uchar mag = q4_f2e4m3(fabs(x));
  return (x < 0.0f && mag != 0u) ? uchar(mag | 0x80u) : mag;
}

static inline uchar q4_f2fp4(float x) {
  float ax = fabs(x);
  if (!(ax > 0.25f)) return 0u;
  uchar c;
  if (ax <= 2.5f) {
    c = (ax <= 1.25f) ? (ax < 0.75f ? 1u : 2u) : (ax < 1.75f ? 3u : 4u);
  } else {
    c = (ax <= 5.0f) ? (ax < 3.5f ? 5u : 6u) : 7u;
  }
  return (x < 0.0f) ? uchar(c | 8u) : c;
}

static inline void q4_deq8_fp4_raw(uint w, thread half4 &out0, thread half4 &out1) {
  ushort4 lo = ushort4(w & 0xFu, (w >> 4u) & 0xFu, (w >> 8u) & 0xFu, (w >> 12u) & 0xFu);
  ushort4 hi = ushort4((w >> 16u) & 0xFu, (w >> 20u) & 0xFu, (w >> 24u) & 0xFu, (w >> 28u) & 0xFu);
  out0 = q4_u16_to_h4(lo);
  out1 = q4_u16_to_h4(hi);
}

static inline void q4_pack8_nvfp4(device uchar *row, uint lane, thread const float vals[8]) {
  float m8 = 0.0f;
  #pragma clang loop unroll(full)
  for (uint k = 0u; k < 8u; k++) m8 = max(m8, fabs(vals[k]));
  float amax = max(m8, simd_shuffle_xor(m8, 1u));
  uchar sb = q4_f2e4m3(amax / 6.0f);
  float sq = float(q4_e4m3_to_h(sb));
  float inv = (sq > 0.0f) ? (1.0f / sq) : 0.0f;
  uint word = 0u;
  #pragma clang loop unroll(full)
  for (uint k = 0u; k < 8u; k++) {
    word |= uint(q4_f2fp4(vals[k] * inv)) << (4u * k);
  }
  ((device uint *)row)[lane] = word;
  if ((lane & 1u) == 0u) {
    row[128u + (lane >> 1u)] = sb;
  }
}

static inline float q4_warp_max(float v) {
  v = max(v, simd_shuffle_xor(v, 16u));
  v = max(v, simd_shuffle_xor(v, 8u));
  v = max(v, simd_shuffle_xor(v, 4u));
  v = max(v, simd_shuffle_xor(v, 2u));
  return max(v, simd_shuffle_xor(v, 1u));
}

static inline void q4_pack4_fp8(device uchar *row, uint lane, float4 v) {
  float m4 = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
  float amax = q4_warp_max(m4);
  float sc = (amax > 0.0f) ? (amax / 448.0f) : 0.0f;
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  row[lane] = q4_f2e4m3_signed(v.x * inv);
  row[lane + 32u] = q4_f2e4m3_signed(v.y * inv);
  row[lane + 64u] = q4_f2e4m3_signed(v.z * inv);
  row[lane + 96u] = q4_f2e4m3_signed(v.w * inv);
  if (lane == 0u) {
    ((device float *)(row + 128u))[0] = sc;
  }
}

template <bool QHalf>
static inline void q4_qkv_one_nvfp4(const device float *qr, const device float *kr, const device float *vr,
                                    const device ushort *wq, const device ushort *wk,
                                    device float *q_f32, device half *q_f16, device float *gate,
                                    device uchar *k4, device uchar *v4,
                                    uint ly, uint lane, uint hd, uint heads, uint kvh,
                                    uint max_pos, uint at_pos, uint slot_pos,
                                    float eps, float theta, float scale, uint R) {
  uint off = lane * 8u;
  if (ly >= heads + kvh) {
    uint vh = ly - heads - kvh;
    if (hd == 256u) {
      const device float *vp = vr + ulong(vh) * hd + off;
      float vals[8];
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 8u; k++) vals[k] = vp[k];
      q4_pack8_nvfp4(v4 + (ulong(vh) * max_pos + slot_pos) * Q4_NVFP4_ROW, lane, vals);
    }
    return;
  }
  bool isq = ly < heads;
  uint hi = isq ? ly : ly - heads;
  const device float *src = isq ? qr + ulong(hi) * 2ul * hd : kr + ulong(hi) * hd;
  const device ushort *w = isq ? wq : wk;
  float ss = 0.0f;
  float vals[8];
  #pragma clang loop unroll(full)
  for (uint k = 0u; k < 8u; k++) {
    float x = src[off + k];
    ss += x * x;
    vals[k] = x;
  }
  ss = simd_sum(ss);
  float r = rsqrt(ss / float(hd) + eps);
  #pragma clang loop unroll(full)
  for (uint k = 0u; k < 8u; k++) {
    vals[k] = vals[k] * r * bf(w[off + k]);
  }
  uint hf = R >> 1u;
  if (R == 64u) {
    float fpos = float(at_pos);
    bool is_lo = (lane < 4u);
    uint lo_base = (lane & 3u) * 8u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; k++) {
      float pval = simd_shuffle_xor(vals[k], 4u);
      if (lane < 8u) {
        uint lo = lo_base + k;
        float a = is_lo ? vals[k] : pval;
        float b = is_lo ? pval : vals[k];
        float ang = fpos * pow(theta, -float(lo) / 32.0f);
        float cs = cos(ang), sn = sin(ang);
        vals[k] = is_lo ? (a * cs - b * sn) : (a * sn + b * cs);
      }
    }
  } else if (R > 0u) {
    float fpos = float(at_pos);
    for (uint k = 0u; k < 8u; k++) {
      uint i = off + k;
      if (i < R) {
        uint lo = (i < hf) ? i : (i - hf);
        float a = src[lo] * r * bf(w[lo]);
        float b = src[lo + hf] * r * bf(w[lo + hf]);
        float ang = fpos * pow(theta, -float(lo) / float(hf));
        float cs = cos(ang), sn = sin(ang);
        vals[k] = (i < hf) ? (a * cs - b * sn) : (a * sn + b * cs);
      }
    }
  }
  if (isq) {
    ulong qoff = ulong(hi) * hd + off;
    if (QHalf) {
      half4 q0 = half4(float4(vals[0], vals[1], vals[2], vals[3]) * scale);
      half4 q1 = half4(float4(vals[4], vals[5], vals[6], vals[7]) * scale);
      *(device packed_half4 *)(q_f16 + qoff) = packed_half4(q0);
      *(device packed_half4 *)(q_f16 + qoff + 4u) = packed_half4(q1);
    } else {
      float4 q0 = float4(vals[0], vals[1], vals[2], vals[3]) * scale;
      float4 q1 = float4(vals[4], vals[5], vals[6], vals[7]) * scale;
      *(device packed_float4 *)(q_f32 + qoff) = packed_float4(q0);
      *(device packed_float4 *)(q_f32 + qoff + 4u) = packed_float4(q1);
    }
    *(device packed_float4 *)(gate + qoff) = *(const device packed_float4 *)(src + hd + off);
    *(device packed_float4 *)(gate + qoff + 4u) = *(const device packed_float4 *)(src + hd + off + 4u);
  } else if (hd == 256u) {
    q4_pack8_nvfp4(k4 + (ulong(hi) * max_pos + slot_pos) * Q4_NVFP4_ROW, lane, vals);
  }
}

static inline void q4_nvfp4_dot_acc(uint lane,
                                    const device uchar *krow,
                                    const device uchar *vrow,
                                    float4 q0, float4 q1,
                                    thread float4 &acc0, thread float4 &acc1,
                                    thread float &mx, thread float &sm) {
  uint kw = ((const device uint *)krow)[lane];
  float ksc = float(q4_e4m3_to_h(krow[128u + (lane >> 1u)]));
  half4 kh0, kh1;
  q4_deq8_fp4_raw(kw, kh0, kh1);
  float part = (dot(q0, float4(kh0)) + dot(q1, float4(kh1))) * ksc;
  float sc = simd_sum(part);
  float nm = max(mx, sc);
  float alpha = isinf(mx) ? 0.0f : exp(mx - nm);
  float beta = exp(sc - nm);
  sm = sm * alpha + beta;
  mx = nm;
  uint vw = ((const device uint *)vrow)[lane];
  float vsc = float(q4_e4m3_to_h(vrow[128u + (lane >> 1u)]));
  half4 vh0, vh1;
  q4_deq8_fp4_raw(vw, vh0, vh1);
  float bv = beta * vsc;
  acc0 = acc0 * alpha + bv * float4(vh0);
  acc1 = acc1 * alpha + bv * float4(vh1);
}

// Single-token QKV norm + RoPE + NVFP4 KV cache write.
// Grid: gx = 32, gy = heads + 2 * kvh, gw = 32. p = [hd, heads, kvh, eps, pos, theta, max_pos, scale, R]
kernel void q4_qkv_nvfp4(device const float *qraw [[buffer(0)]], device const float *kraw [[buffer(1)]],
                         device const float *vraw [[buffer(2)]], device const ushort *wq [[buffer(3)]],
                         device const ushort *wk [[buffer(4)]], device float *q [[buffer(5)]],
                         device float *gate [[buffer(6)]],
                         device uchar *k4 [[buffer(7)]], device uchar *v4 [[buffer(8)]],
                         constant uint *p [[buffer(30)]], uint2 t [[thread_position_in_grid]]) {
  q4_qkv_one_nvfp4<false>(qraw, kraw, vraw, wq, wk, q, nullptr, gate, k4, v4,
                          t.y, t.x, p[0], p[1], p[2], p[6], p[4], p[4],
                          as_type<float>(p[3]), as_type<float>(p[5]), as_type<float>(p[7]), p[8]);
}

// Prefill batched QKV norm + RoPE + NVFP4 KV cache write (`n` tokens starting at p[4]).
// Grid: gx = 32, gy = n * (heads + 2 * kvh), gw = 32. p = [hd, heads, kvh, eps, p0, theta, max_pos, scale, R]
kernel void q4_qkvb_nvfp4(device const float *qraw [[buffer(0)]], device const float *kraw [[buffer(1)]],
                          device const float *vraw [[buffer(2)]], device const ushort *wq [[buffer(3)]],
                          device const ushort *wk [[buffer(4)]], device float *q [[buffer(5)]],
                          device float *gate [[buffer(6)]],
                          device uchar *k4 [[buffer(7)]], device uchar *v4 [[buffer(8)]],
                          constant uint *p [[buffer(30)]], uint2 t [[thread_position_in_grid]]) {
  uint hd = p[0], heads = p[1], kvh = p[2], per = heads + 2u * kvh;
  uint pp = t.y / per, ly = t.y - pp * per;
  uint at_pos = p[4] + pp;
  q4_qkv_one_nvfp4<false>(qraw + ulong(pp) * 2ul * heads * hd,
                          kraw + ulong(pp) * kvh * hd,
                          vraw + ulong(pp) * kvh * hd,
                          wq, wk, q + ulong(pp) * heads * hd, nullptr,
                          gate + ulong(pp) * heads * hd, k4, v4,
                          ly, t.x, hd, heads, kvh, p[6], at_pos, at_pos,
                          as_type<float>(p[3]), as_type<float>(p[5]), as_type<float>(p[7]), p[8]);
}

template <bool QHalf, bool ElasticCap>
static inline void q4_qkv_batch_nvfp4_core(
    const device float *qraw, const device float *kraw, const device float *vraw,
    const device ushort *wq, const device ushort *wk,
    device float *qf_all, device half *qh_all, device float *gate,
    device uchar *k0, device uchar *k1, device uchar *k2, device uchar *k3,
    device uchar *k4, device uchar *k5, device uchar *k6, device uchar *k7,
    device uchar *v0, device uchar *v1, device uchar *v2, device uchar *v3,
    device uchar *v4, device uchar *v5, device uchar *v6, device uchar *v7,
    constant uint *p, uint2 t) {
  uint hd = p[0], heads = p[1], kvh = p[2], n = p[8], per = heads + 2u * kvh;
  uint b_idx = t.y / per, ly = t.y - b_idx * per;
  if (b_idx >= n) return;
  uint pos_u = p[9u + b_idx];
  uint slot_cap = ElasticCap ? p[17u + b_idx] : p[5];
  device uchar *k_buf = (b_idx == 0u) ? k0 : (b_idx == 1u) ? k1 : (b_idx == 2u) ? k2 : (b_idx == 3u) ? k3
                      : (b_idx == 4u) ? k4 : (b_idx == 5u) ? k5 : (b_idx == 6u) ? k6 : k7;
  device uchar *v_buf = (b_idx == 0u) ? v0 : (b_idx == 1u) ? v1 : (b_idx == 2u) ? v2 : (b_idx == 3u) ? v3
                      : (b_idx == 4u) ? v4 : (b_idx == 5u) ? v5 : (b_idx == 6u) ? v6 : v7;
  q4_qkv_one_nvfp4<QHalf>(qraw + ulong(b_idx) * 2ul * heads * hd,
                          kraw + ulong(b_idx) * kvh * hd,
                          vraw + ulong(b_idx) * kvh * hd,
                          wq, wk,
                          QHalf ? nullptr : (qf_all + ulong(b_idx) * heads * hd),
                          QHalf ? (qh_all + ulong(b_idx) * heads * hd) : nullptr,
                          gate + ulong(b_idx) * heads * hd, k_buf, v_buf,
                          ly, t.x, hd, heads, kvh, slot_cap, pos_u, pos_u,
                          as_type<float>(p[3]), as_type<float>(p[4]), as_type<float>(p[6]), p[7]);
}

// Multi-slot batched decode QKV norm + RoPE + NVFP4 KV cache write across n slots (half Q).
// Grid: gx = 32, gy = n * (heads + 2 * kvh), gw = 32. p = [hd, heads, kvh, eps, theta, max_pos, scale, R, n, pos0..pos7]
kernel void q4_qkv_batch_nvfp4(device const float *qraw [[buffer(0)]], device const float *kraw [[buffer(1)]],
                               device const float *vraw [[buffer(2)]], device const ushort *wq [[buffer(3)]],
                               device const ushort *wk [[buffer(4)]], device half *qh_all [[buffer(5)]],
                               device float *gate [[buffer(6)]],
                               device uchar *k0 [[buffer(7)]], device uchar *k1 [[buffer(8)]],
                               device uchar *k2 [[buffer(9)]], device uchar *k3 [[buffer(10)]],
                               device uchar *k4 [[buffer(11)]], device uchar *k5 [[buffer(12)]],
                               device uchar *k6 [[buffer(13)]], device uchar *k7 [[buffer(14)]],
                               device uchar *v0 [[buffer(15)]], device uchar *v1 [[buffer(16)]],
                               device uchar *v2 [[buffer(17)]], device uchar *v3 [[buffer(18)]],
                               device uchar *v4 [[buffer(19)]], device uchar *v5 [[buffer(20)]],
                               device uchar *v6 [[buffer(21)]], device uchar *v7 [[buffer(22)]],
                               constant uint *p [[buffer(30)]], uint2 t [[thread_position_in_grid]]) {
  q4_qkv_batch_nvfp4_core<true, false>(qraw, kraw, vraw, wq, wk, nullptr, qh_all, gate,
                                       k0, k1, k2, k3, k4, k5, k6, k7, v0, v1, v2, v3, v4, v5, v6, v7, p, t);
}

kernel void q4_qkv_batch_nvfp4_elastic(device const float *qraw [[buffer(0)]], device const float *kraw [[buffer(1)]],
                                       device const float *vraw [[buffer(2)]], device const ushort *wq [[buffer(3)]],
                                       device const ushort *wk [[buffer(4)]], device half *qh_all [[buffer(5)]],
                                       device float *gate [[buffer(6)]],
                                       device uchar *k0 [[buffer(7)]], device uchar *k1 [[buffer(8)]],
                                       device uchar *k2 [[buffer(9)]], device uchar *k3 [[buffer(10)]],
                                       device uchar *k4 [[buffer(11)]], device uchar *k5 [[buffer(12)]],
                                       device uchar *k6 [[buffer(13)]], device uchar *k7 [[buffer(14)]],
                                       device uchar *v0 [[buffer(15)]], device uchar *v1 [[buffer(16)]],
                                       device uchar *v2 [[buffer(17)]], device uchar *v3 [[buffer(18)]],
                                       device uchar *v4 [[buffer(19)]], device uchar *v5 [[buffer(20)]],
                                       device uchar *v6 [[buffer(21)]], device uchar *v7 [[buffer(22)]],
                                       constant uint *p [[buffer(30)]], uint2 t [[thread_position_in_grid]]) {
  q4_qkv_batch_nvfp4_core<true, true>(qraw, kraw, vraw, wq, wk, nullptr, qh_all, gate,
                                      k0, k1, k2, k3, k4, k5, k6, k7, v0, v1, v2, v3, v4, v5, v6, v7, p, t);
}

// Batched QKV norm + RoPE + NVFP4 KV cache write keeping float Q (exact parity with single-token q4_qkv_nvfp4).
// Grid: gx = 32, gy = n * (heads + 2 * kvh), gw = 32. p = [hd, heads, kvh, eps, theta, max_pos, scale, R, n, pos0..pos7]
kernel void q4_qkv_batch_f32_nvfp4(device const float *qraw [[buffer(0)]], device const float *kraw [[buffer(1)]],
                                   device const float *vraw [[buffer(2)]], device const ushort *wq [[buffer(3)]],
                                   device const ushort *wk [[buffer(4)]], device float *qf_all [[buffer(5)]],
                                   device float *gate [[buffer(6)]],
                                   device uchar *k0 [[buffer(7)]], device uchar *k1 [[buffer(8)]],
                                   device uchar *k2 [[buffer(9)]], device uchar *k3 [[buffer(10)]],
                                   device uchar *k4 [[buffer(11)]], device uchar *k5 [[buffer(12)]],
                                   device uchar *k6 [[buffer(13)]], device uchar *k7 [[buffer(14)]],
                                   device uchar *v0 [[buffer(15)]], device uchar *v1 [[buffer(16)]],
                                   device uchar *v2 [[buffer(17)]], device uchar *v3 [[buffer(18)]],
                                   device uchar *v4 [[buffer(19)]], device uchar *v5 [[buffer(20)]],
                                   device uchar *v6 [[buffer(21)]], device uchar *v7 [[buffer(22)]],
                                   constant uint *p [[buffer(30)]], uint2 t [[thread_position_in_grid]]) {
  q4_qkv_batch_nvfp4_core<false, false>(qraw, kraw, vraw, wq, wk, qf_all, nullptr, gate,
                                        k0, k1, k2, k3, k4, k5, k6, k7, v0, v1, v2, v3, v4, v5, v6, v7, p, t);
}

kernel void q4_qkv_batch_f32_nvfp4_elastic(device const float *qraw [[buffer(0)]], device const float *kraw [[buffer(1)]],
                                           device const float *vraw [[buffer(2)]], device const ushort *wq [[buffer(3)]],
                                           device const ushort *wk [[buffer(4)]], device float *qf_all [[buffer(5)]],
                                           device float *gate [[buffer(6)]],
                                           device uchar *k0 [[buffer(7)]], device uchar *k1 [[buffer(8)]],
                                           device uchar *k2 [[buffer(9)]], device uchar *k3 [[buffer(10)]],
                                           device uchar *k4 [[buffer(11)]], device uchar *k5 [[buffer(12)]],
                                           device uchar *k6 [[buffer(13)]], device uchar *k7 [[buffer(14)]],
                                           device uchar *v0 [[buffer(15)]], device uchar *v1 [[buffer(16)]],
                                           device uchar *v2 [[buffer(17)]], device uchar *v3 [[buffer(18)]],
                                           device uchar *v4 [[buffer(19)]], device uchar *v5 [[buffer(20)]],
                                           device uchar *v6 [[buffer(21)]], device uchar *v7 [[buffer(22)]],
                                           constant uint *p [[buffer(30)]], uint2 t [[thread_position_in_grid]]) {
  q4_qkv_batch_nvfp4_core<false, true>(qraw, kraw, vraw, wq, wk, qf_all, nullptr, gate,
                                       k0, k1, k2, k3, k4, k5, k6, k7, v0, v1, v2, v3, v4, v5, v6, v7, p, t);
}

// Single-slot decode FlashAttention segment pass over NVFP4 KV cache (reads float q directly).
// Grid: gx = 32 * hpg * segs, gy = kvh, gw = 32 * hpg. p = [hpg, hd, pos, sg, max_pos, segs]
kernel void q4_flseg_nvfp4(device const float *q [[buffer(0)]], device const uchar *k4 [[buffer(1)]],
                           device const uchar *v4 [[buffer(2)]], device float *po [[buffer(3)]],
                           device float *pm [[buffer(4)]], device float *ps [[buffer(5)]],
                           constant uint *p [[buffer(30)]], uint3 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  uint hpg = p[0], hd = p[1], pos = p[2], sg_sz = p[3], max_pos = p[4], segs = p[5];
  uint seg = tg.x, kh = tg.y;
  if (seg >= segs || sg >= hpg) return;
  uint off = lane * 8u;
  const device float *qh = q + (ulong(kh) * hpg + sg) * hd + off;
  float4 q0 = ld4(qh);
  float4 q1 = ld4(qh + 4u);
  const device uchar *kbase = k4 + ulong(kh) * max_pos * Q4_NVFP4_ROW;
  const device uchar *vbase = v4 + ulong(kh) * max_pos * Q4_NVFP4_ROW;
  uint kb = seg * sg_sz;
  uint kp_end = (kb <= pos) ? min(pos, kb + sg_sz - 1u) : 0u;
  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
  float mx = -INFINITY, sm = 0.0f;
  if (kb <= pos) {
    for (uint kp = kb; kp <= kp_end; kp++) {
      q4_nvfp4_dot_acc(lane, kbase + ulong(kp) * Q4_NVFP4_ROW, vbase + ulong(kp) * Q4_NVFP4_ROW,
                       q0, q1, acc0, acc1, mx, sm);
    }
  }
  ulong slot = (ulong(kh) * segs + seg) * hpg + sg;
  *(device packed_float4 *)(po + slot * hd + off) = packed_float4(acc0);
  *(device packed_float4 *)(po + slot * hd + off + 4u) = packed_float4(acc1);
  if (lane == 0u) {
    pm[slot] = mx;
    ps[slot] = sm;
  }
}

template <bool QHalf, bool ElasticCap>
static inline void q4_flseg_batch_nvfp4_core(
    const device half *qh_all, const device float *qf_all,
    device float *po_all, device float *pm_all, device float *ps_all,
    const device uchar *k0, const device uchar *k1, const device uchar *k2, const device uchar *k3,
    const device uchar *k4, const device uchar *k5, const device uchar *k6, const device uchar *k7,
    const device uchar *v0, const device uchar *v1, const device uchar *v2, const device uchar *v3,
    const device uchar *v4, const device uchar *v5, const device uchar *v6, const device uchar *v7,
    constant uint *p, uint3 tg, uint sg, uint lane) {
  uint rows = p[0], hd = p[1], kvh = p[2], max_segs = p[4], heads = p[5], n = p[6];
  uint b_idx = tg.y / kvh;
  uint kh = tg.y - b_idx * kvh;
  uint seg = tg.x;
  if (b_idx >= n || sg >= rows) return;
  uint cap_b = ElasticCap ? p[31u + b_idx] : p[3];
  uint pos = p[7u + b_idx];
  uint sg_sz = p[15u + b_idx];
  uint segs = p[23u + b_idx];
  if (seg >= segs) return;
  const device uchar *k_buf = (b_idx == 0u) ? k0 : (b_idx == 1u) ? k1 : (b_idx == 2u) ? k2 : (b_idx == 3u) ? k3
                            : (b_idx == 4u) ? k4 : (b_idx == 5u) ? k5 : (b_idx == 6u) ? k6 : k7;
  const device uchar *v_buf = (b_idx == 0u) ? v0 : (b_idx == 1u) ? v1 : (b_idx == 2u) ? v2 : (b_idx == 3u) ? v3
                            : (b_idx == 4u) ? v4 : (b_idx == 5u) ? v5 : (b_idx == 6u) ? v6 : v7;
  uint off = lane * 8u;
  float4 q0, q1;
  if (QHalf) {
    const device half *qh = qh_all + ulong(b_idx) * heads * hd + (ulong(kh) * rows + sg) * hd + off;
    q0 = float4(*(const device packed_half4 *)(qh));
    q1 = float4(*(const device packed_half4 *)(qh + 4u));
  } else {
    const device float *qf = qf_all + ulong(b_idx) * heads * hd + (ulong(kh) * rows + sg) * hd + off;
    q0 = ld4(qf);
    q1 = ld4(qf + 4u);
  }
  const device uchar *kbase = k_buf + ulong(kh) * cap_b * Q4_NVFP4_ROW;
  const device uchar *vbase = v_buf + ulong(kh) * cap_b * Q4_NVFP4_ROW;
  uint kb = seg * sg_sz;
  uint kp_end = (kb <= pos) ? min(pos, kb + sg_sz - 1u) : 0u;
  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
  float mx = -INFINITY, sm = 0.0f;
  if (kb <= pos) {
    for (uint kp = kb; kp <= kp_end; kp++) {
      q4_nvfp4_dot_acc(lane, kbase + ulong(kp) * Q4_NVFP4_ROW, vbase + ulong(kp) * Q4_NVFP4_ROW,
                       q0, q1, acc0, acc1, mx, sm);
    }
  }
  ulong slot = ((ulong(b_idx) * kvh + kh) * max_segs + seg) * rows + sg;
  *(device packed_float4 *)(po_all + slot * hd + off) = packed_float4(acc0);
  *(device packed_float4 *)(po_all + slot * hd + off + 4u) = packed_float4(acc1);
  if (lane == 0u) {
    pm_all[slot] = mx;
    ps_all[slot] = sm;
  }
}

// Multi-slot batched decode FlashAttention segment pass over NVFP4 KV caches across n slots (half Q).
// Grid: gx = 32 * hpg * max_segs, gy = n * kvh, gw = 32 * hpg.
// p = [hpg, hd, kvh, max_pos, max_segs, heads, n, pos0..pos7, sg0..sg7, segs0..segs7]
kernel void q4_flseg_batch_nvfp4(device const half *qh_all [[buffer(0)]], device float *po_all [[buffer(1)]],
                                 device float *pm_all [[buffer(2)]], device float *ps_all [[buffer(3)]],
                                 device const uchar *k0 [[buffer(4)]], device const uchar *k1 [[buffer(5)]],
                                 device const uchar *k2 [[buffer(6)]], device const uchar *k3 [[buffer(7)]],
                                 device const uchar *k4 [[buffer(8)]], device const uchar *k5 [[buffer(9)]],
                                 device const uchar *k6 [[buffer(10)]], device const uchar *k7 [[buffer(11)]],
                                 device const uchar *v0 [[buffer(12)]], device const uchar *v1 [[buffer(13)]],
                                 device const uchar *v2 [[buffer(14)]], device const uchar *v3 [[buffer(15)]],
                                 device const uchar *v4 [[buffer(16)]], device const uchar *v5 [[buffer(17)]],
                                 device const uchar *v6 [[buffer(18)]], device const uchar *v7 [[buffer(19)]],
                                 constant uint *p [[buffer(30)]], uint3 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  q4_flseg_batch_nvfp4_core<true, false>(qh_all, nullptr, po_all, pm_all, ps_all,
                                         k0, k1, k2, k3, k4, k5, k6, k7, v0, v1, v2, v3, v4, v5, v6, v7, p, tg, sg, lane);
}

kernel void q4_flseg_batch_nvfp4_elastic(device const half *qh_all [[buffer(0)]], device float *po_all [[buffer(1)]],
                                         device float *pm_all [[buffer(2)]], device float *ps_all [[buffer(3)]],
                                         device const uchar *k0 [[buffer(4)]], device const uchar *k1 [[buffer(5)]],
                                         device const uchar *k2 [[buffer(6)]], device const uchar *k3 [[buffer(7)]],
                                         device const uchar *k4 [[buffer(8)]], device const uchar *k5 [[buffer(9)]],
                                         device const uchar *k6 [[buffer(10)]], device const uchar *k7 [[buffer(11)]],
                                         device const uchar *v0 [[buffer(12)]], device const uchar *v1 [[buffer(13)]],
                                         device const uchar *v2 [[buffer(14)]], device const uchar *v3 [[buffer(15)]],
                                         device const uchar *v4 [[buffer(16)]], device const uchar *v5 [[buffer(17)]],
                                         device const uchar *v6 [[buffer(18)]], device const uchar *v7 [[buffer(19)]],
                                         constant uint *p [[buffer(30)]], uint3 tg [[threadgroup_position_in_grid]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
  q4_flseg_batch_nvfp4_core<true, true>(qh_all, nullptr, po_all, pm_all, ps_all,
                                        k0, k1, k2, k3, k4, k5, k6, k7, v0, v1, v2, v3, v4, v5, v6, v7, p, tg, sg, lane);
}

// Batched FlashAttention segment pass over NVFP4 KV with float Q (exact parity with q4_flseg_nvfp4).
// Grid: gx = 32 * hpg * max_segs, gy = n * kvh, gw = 32 * hpg.
// p = [hpg, hd, kvh, max_pos, max_segs, heads, n, pos0..pos7, sg0..sg7, segs0..segs7]
kernel void q4_flseg_batch_f32_nvfp4(device const float *qf_all [[buffer(0)]], device float *po_all [[buffer(1)]],
                                     device float *pm_all [[buffer(2)]], device float *ps_all [[buffer(3)]],
                                     device const uchar *k0 [[buffer(4)]], device const uchar *k1 [[buffer(5)]],
                                     device const uchar *k2 [[buffer(6)]], device const uchar *k3 [[buffer(7)]],
                                     device const uchar *k4 [[buffer(8)]], device const uchar *k5 [[buffer(9)]],
                                     device const uchar *k6 [[buffer(10)]], device const uchar *k7 [[buffer(11)]],
                                     device const uchar *v0 [[buffer(12)]], device const uchar *v1 [[buffer(13)]],
                                     device const uchar *v2 [[buffer(14)]], device const uchar *v3 [[buffer(15)]],
                                     device const uchar *v4 [[buffer(16)]], device const uchar *v5 [[buffer(17)]],
                                     device const uchar *v6 [[buffer(18)]], device const uchar *v7 [[buffer(19)]],
                                     constant uint *p [[buffer(30)]], uint3 tg [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  q4_flseg_batch_nvfp4_core<false, false>(nullptr, qf_all, po_all, pm_all, ps_all,
                                          k0, k1, k2, k3, k4, k5, k6, k7, v0, v1, v2, v3, v4, v5, v6, v7, p, tg, sg, lane);
}

kernel void q4_flseg_batch_f32_nvfp4_elastic(device const float *qf_all [[buffer(0)]], device float *po_all [[buffer(1)]],
                                             device float *pm_all [[buffer(2)]], device float *ps_all [[buffer(3)]],
                                             device const uchar *k0 [[buffer(4)]], device const uchar *k1 [[buffer(5)]],
                                             device const uchar *k2 [[buffer(6)]], device const uchar *k3 [[buffer(7)]],
                                             device const uchar *k4 [[buffer(8)]], device const uchar *k5 [[buffer(9)]],
                                             device const uchar *k6 [[buffer(10)]], device const uchar *k7 [[buffer(11)]],
                                             device const uchar *v0 [[buffer(12)]], device const uchar *v1 [[buffer(13)]],
                                             device const uchar *v2 [[buffer(14)]], device const uchar *v3 [[buffer(15)]],
                                             device const uchar *v4 [[buffer(16)]], device const uchar *v5 [[buffer(17)]],
                                             device const uchar *v6 [[buffer(18)]], device const uchar *v7 [[buffer(19)]],
                                             constant uint *p [[buffer(30)]], uint3 tg [[threadgroup_position_in_grid]],
                                             uint sg [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
  q4_flseg_batch_nvfp4_core<false, true>(nullptr, qf_all, po_all, pm_all, ps_all,
                                         k0, k1, k2, k3, k4, k5, k6, k7, v0, v1, v2, v3, v4, v5, v6, v7, p, tg, sg, lane);
}

// Prefill causal FlashAttention over NVFP4 KV cache (4-query GQA warp-shared register kernel, zero qpermh/qperm).
// Grid: gx = 32 * hpg, gy = ((n + 3) / 4) * kvh, gw = 32 * hpg. p = [n, hd, heads, kvh, p0, max_pos]
kernel void q4_flash_nvfp4(device const float *q [[buffer(0)]], device const uchar *k4 [[buffer(1)]],
                           device const uchar *v4 [[buffer(2)]], device float *out [[buffer(3)]],
                           constant uint *p [[buffer(30)]], uint2 tgp [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  uint n = p[0], hd = p[1], heads = p[2], kvh = p[3], p0 = p[4], max_pos = p[5];
  uint hpg = heads / kvh;
  uint qblk = tgp.y / kvh, kh = tgp.y - qblk * kvh;
  if (sg >= hpg) return;
  uint h = kh * hpg + sg;
  uint pp0 = qblk * 4u;
  if (pp0 >= n) return;
  uint off = lane * 8u;

  float4 q0[4], q1[4], a0[4], a1[4];
  float mx[4], sm[4];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < 4u; r++) {
    uint pp = pp0 + r;
    if (pp < n) {
      const device float *qh = q + ulong(pp * heads + h) * hd + off;
      q0[r] = ld4(qh);
      q1[r] = ld4(qh + 4u);
    } else {
      q0[r] = float4(0.0f);
      q1[r] = float4(0.0f);
    }
    a0[r] = float4(0.0f);
    a1[r] = float4(0.0f);
    mx[r] = -INFINITY;
    sm[r] = 0.0f;
  }

  const device uchar *kbase = k4 + ulong(kh) * max_pos * Q4_NVFP4_ROW;
  const device uchar *vbase = v4 + ulong(kh) * max_pos * Q4_NVFP4_ROW;
  uint last_pp = min(pp0 + 3u, n - 1u);
  uint p_end = p0 + last_pp;

  for (uint kp = 0u; kp <= p_end; kp++) {
    const device uchar *krow = kbase + ulong(kp) * Q4_NVFP4_ROW;
    uint kw = ((const device uint *)krow)[lane];
    float ksc = float(q4_e4m3_to_h(krow[128u + (lane >> 1u)]));
    half4 kh0, kh1;
    q4_deq8_fp4_raw(kw, kh0, kh1);
    float4 kf0 = float4(kh0);
    float4 kf1 = float4(kh1);

    const device uchar *vrow = vbase + ulong(kp) * Q4_NVFP4_ROW;
    uint vw = ((const device uint *)vrow)[lane];
    float vsc = float(q4_e4m3_to_h(vrow[128u + (lane >> 1u)]));
    half4 vh0, vh1;
    q4_deq8_fp4_raw(vw, vh0, vh1);
    float4 vf0 = float4(vh0) * vsc;
    float4 vf1 = float4(vh1) * vsc;

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; r++) {
      uint pp = pp0 + r;
      if (pp < n && kp <= p0 + pp) {
        float part = (dot(q0[r], kf0) + dot(q1[r], kf1)) * ksc;
        float sc = simd_sum(part);
        float nm = max(mx[r], sc);
        float alpha = isinf(mx[r]) ? 0.0f : exp(mx[r] - nm);
        float beta = exp(sc - nm);
        sm[r] = sm[r] * alpha + beta;
        mx[r] = nm;
        a0[r] = a0[r] * alpha + beta * vf0;
        a1[r] = a1[r] * alpha + beta * vf1;
      }
    }
  }

  #pragma clang loop unroll(full)
  for (uint r = 0u; r < 4u; r++) {
    uint pp = pp0 + r;
    if (pp < n) {
      float inv = 1.0f / sm[r];
      device float *oh = out + ulong(pp * heads + h) * hd + off;
      *(device packed_float4 *)(oh) = packed_float4(a0[r] * inv);
      *(device packed_float4 *)(oh + 4u) = packed_float4(a1[r] * inv);
    }
  }
}

static inline void q4_qsa_attend_nvfp4_core(const device float *q, const device uchar *k4,
                                              const device uchar *v4, const device uint *sel_blk,
                                              device float *out, uint hd, uint heads, uint kvh,
                                              uint max_pos, uint K, uint cr, uint pos, uint sel_pos,
                                              uint2 t) {
  uint h = t.y, kh = h / (heads / kvh), lane = t.x, off = lane * 8u;
  const device float *qh = q + ulong(h) * hd + off;
  float4 q0 = ld4(qh);
  float4 q1 = ld4(qh + 4u);
  const device uchar *kbase = k4 + ulong(kh) * max_pos * Q4_NVFP4_ROW;
  const device uchar *vbase = v4 + ulong(kh) * max_pos * Q4_NVFP4_ROW;
  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
  float mx = -INFINITY, sm = 0.0f;
  uint n_complete = (sel_pos + 1u) / cr;
  uint tail_start = n_complete * cr;
  uint n_tail = (pos + 1u > tail_start) ? (pos + 1u - tail_start) : 0u;
  uint k_tot = K * cr;
  uint total = k_tot + n_tail;
  for (uint idx = 0u; idx < total; idx++) {
    uint kp = idx < k_tot ? sel_blk[idx / cr] * cr + (idx % cr) : tail_start + (idx - k_tot);
    q4_nvfp4_dot_acc(lane, kbase + ulong(kp) * Q4_NVFP4_ROW, vbase + ulong(kp) * Q4_NVFP4_ROW,
                     q0, q1, acc0, acc1, mx, sm);
  }
  float inv = 1.0f / sm;
  device float *oh = out + ulong(h) * hd + off;
  *(device packed_float4 *)(oh) = packed_float4(acc0 * inv);
  *(device packed_float4 *)(oh + 4u) = packed_float4(acc1 * inv);
}

// Single-token QSA sparse attention over NVFP4 KV cache.
// Grid: gx = 32, gy = heads, gw = 32. p = [hd, heads, kvh, max_pos, K, cr, pos]
kernel void q4_qsa_attend_nvfp4(device const float *q [[buffer(0)]], device const uchar *k4 [[buffer(1)]],
                                device const uchar *v4 [[buffer(2)]], device const uint *sel_blk [[buffer(3)]],
                                device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                                uint2 t [[thread_position_in_grid]]) {
  q4_qsa_attend_nvfp4_core(q, k4, v4, sel_blk, out, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[6], t);
}

// QSA sparse attention with shared top-k blocks from MTP step 0 (`index_share_for_mtp_iteration`) over NVFP4 KV.
// Grid: gx = 32, gy = heads, gw = 32. p = [hd, heads, kvh, max_pos, K, cr, pos, sel_pos]
kernel void q4_qsa_attend_shared_nvfp4(device const float *q [[buffer(0)]], device const uchar *k4 [[buffer(1)]],
                                       device const uchar *v4 [[buffer(2)]], device const uint *sel_blk [[buffer(3)]],
                                       device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                                       uint2 t [[thread_position_in_grid]]) {
  q4_qsa_attend_nvfp4_core(q, k4, v4, sel_blk, out, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], t);
}

// Batched QSA sparse prefill attention over NVFP4 KV cache.
// Grid: gx = 32 * hpg, gy = n * kvh, gw = 32 * hpg. p = [hd, heads, kvh, max_pos, K, cr, p0, budget]
kernel void q4_qsa_attend_b_nvfp4(device const float *q [[buffer(0)]], device const uchar *k4 [[buffer(1)]],
                                  device const uchar *v4 [[buffer(2)]], device const uint *sel_blk [[buffer(3)]],
                                  device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                                  uint2 tgp [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  uint hd = p[0], heads = p[1], kvh = p[2], max_pos = p[3], K = p[4], cr = p[5], p0 = p[6], budget = p[7];
  uint hpg = heads / kvh;
  uint pp = tgp.y / kvh, kh = tgp.y % kvh;
  uint h = kh * hpg + sg;
  if (sg >= hpg) return;
  uint pos = p0 + pp, off = lane * 8u;
  const device float *qh = q + ulong(pp * heads + h) * hd + off;
  float4 q0 = ld4(qh);
  float4 q1 = ld4(qh + 4u);
  const device uchar *kbase = k4 + ulong(kh) * max_pos * Q4_NVFP4_ROW;
  const device uchar *vbase = v4 + ulong(kh) * max_pos * Q4_NVFP4_ROW;
  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
  float mx = -INFINITY, sm = 0.0f;
  if (pos + 1u <= budget) {
    for (uint kp = 0u; kp <= pos; kp++) {
      q4_nvfp4_dot_acc(lane, kbase + ulong(kp) * Q4_NVFP4_ROW, vbase + ulong(kp) * Q4_NVFP4_ROW,
                       q0, q1, acc0, acc1, mx, sm);
    }
  } else {
    const device uint *sb = sel_blk + ulong(pp) * K;
    uint n_complete = (pos + 1u) / cr;
    uint tail_start = n_complete * cr;
    uint n_tail = pos + 1u - tail_start;
    uint k_tot = K * cr;
    uint total = k_tot + n_tail;
    for (uint idx = 0u; idx < total; idx++) {
      uint kp = idx < k_tot ? sb[idx / cr] * cr + (idx % cr) : tail_start + (idx - k_tot);
      q4_nvfp4_dot_acc(lane, kbase + ulong(kp) * Q4_NVFP4_ROW, vbase + ulong(kp) * Q4_NVFP4_ROW,
                       q0, q1, acc0, acc1, mx, sm);
    }
  }
  float inv = 1.0f / sm;
  device float *oh = out + ulong(pp * heads + h) * hd + off;
  *(device packed_float4 *)(oh) = packed_float4(acc0 * inv);
  *(device packed_float4 *)(oh + 4u) = packed_float4(acc1 * inv);
}

// QSA sparse indexer with FP8 E4M3 + per-row float scale (132 B/row vs 256 B/row FP16).
kernel void q4_qsa_qk_fp8(device const float *qk_raw [[buffer(0)]], device const ushort *qn [[buffer(1)]],
                          device const ushort *kn [[buffer(2)]], device float *q_idx [[buffer(3)]],
                          device uchar *idx_k [[buffer(4)]], device uchar *idx_bk [[buffer(5)]],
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
  } else if (D == 128u) {
    float4 kv = float4(v[t.x], v[t.x + 32u], v[t.x + 64u], v[t.x + 96u]);
    q4_pack4_fp8(idx_k + ulong(pos) * Q4_FP8_IDX_ROW, t.x, kv);
  }
}

kernel void q4_qsa_bk_fp8(device const uchar *idx_k [[buffer(0)]], device const ushort *kn [[buffer(1)]],
                          device uchar *idx_bk [[buffer(2)]], constant uint *p [[buffer(30)]],
                          uint2 t [[thread_position_in_grid]]) {
  uint D = p[0], pos = p[1] + t.y, R = p[2], hf = R >> 1, cr = p[5], lane = t.x;
  if (D != 128u) return;
  float p0v = 0.0f, p1v = 0.0f, p2v = 0.0f, p3v = 0.0f;
  for (uint j = 0u; j < cr; j++) {
    int at = int(pos) - int(cr - 1u) + int(j);
    if (at >= 0) {
      const device uchar *kr = idx_k + ulong(at) * Q4_FP8_IDX_ROW;
      float sc = ((const device float *)(kr + 128u))[0];
      p0v += float(q4_e4m3_to_h(kr[lane])) * sc;
      p1v += float(q4_e4m3_to_h(kr[lane + 32u])) * sc;
      p2v += float(q4_e4m3_to_h(kr[lane + 64u])) * sc;
      p3v += float(q4_e4m3_to_h(kr[lane + 96u])) * sc;
    }
  }
  float inv_cr = 1.0f / float(cr);
  p0v *= inv_cr; p1v *= inv_cr; p2v *= inv_cr; p3v *= inv_cr;
  float ss = p0v * p0v + p1v * p1v + p2v * p2v + p3v * p3v;
  float r = rsqrt(simd_sum(ss) / float(D) + as_type<float>(p[4]));
  float off = float(int(pos) - int(cr - 1u));
  float a = p0v * r * bf(kn[lane]);
  float b = p1v * r * bf(kn[lane + 32u]);
  float ang = off * pow(as_type<float>(p[3]), -float(lane) / float(hf));
  float cs = cos(ang), sn = sin(ang);
  float4 outv = float4(a * cs - b * sn, a * sn + b * cs,
                       p2v * r * bf(kn[lane + 64u]), p3v * r * bf(kn[lane + 96u]));
  q4_pack4_fp8(idx_bk + ulong(pos) * Q4_FP8_IDX_ROW, lane, outv);
}

kernel void q4_qsa_score_fp8(device const float *q_idx [[buffer(0)]], device const uchar *idx_bk [[buffer(1)]],
                             device float *bscores [[buffer(2)]], constant uint *p [[buffer(30)]],
                             uint2 t [[thread_position_in_grid]]) {
  uint D = p[0], nq = p[1], cr = p[2], blk = t.y, lane = t.x;
  if (D != 128u) return;
  const device uchar *bk = idx_bk + ulong(blk * cr + (cr - 1u)) * Q4_FP8_IDX_ROW;
  float sc = ((const device float *)(bk + 128u))[0];
  float4 bv = float4(float(q4_e4m3_to_h(bk[lane])),
                     float(q4_e4m3_to_h(bk[lane + 32u])),
                     float(q4_e4m3_to_h(bk[lane + 64u])),
                     float(q4_e4m3_to_h(bk[lane + 96u]))) * sc;
  float tot = 0.0f;
  for (uint h = 0u; h < nq; h++) {
    const device float *qh = q_idx + ulong(h) * D;
    float4 qv = float4(qh[lane], qh[lane + 32u], qh[lane + 64u], qh[lane + 96u]);
    float d = simd_sum(dot(qv, bv));
    tot += max(d, 0.0f);
  }
  if (lane == 0u) bscores[blk] = tot;
}

kernel void q4_qsa_score_b_fp8(device const float *q_idx [[buffer(0)]], device const uchar *idx_bk [[buffer(1)]],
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
  if (D != 128u) return;
  const device uchar *bk = idx_bk + ulong(blk * cr + (cr - 1u)) * Q4_FP8_IDX_ROW;
  float sc = ((const device float *)(bk + 128u))[0];
  float4 bv = float4(float(q4_e4m3_to_h(bk[lane])),
                     float(q4_e4m3_to_h(bk[lane + 32u])),
                     float(q4_e4m3_to_h(bk[lane + 64u])),
                     float(q4_e4m3_to_h(bk[lane + 96u]))) * sc;
  const device float *qb = q_idx + ulong(pp) * nq * D;
  float tot = 0.0f;
  for (uint h = 0u; h < nq; h++) {
    const device float *qh = qb + ulong(h) * D;
    float4 qv = float4(qh[lane], qh[lane + 32u], qh[lane + 64u], qh[lane + 96u]);
    float d = simd_sum(dot(qv, bv));
    tot += max(d, 0.0f);
  }
  if (lane == 0u) bscores[ulong(pp) * nb_max + blk] = tot;
}

// ---- Basalt Idea #2: MTP Draft-Vocabulary Shortlisting ----

// Sparse 8-bit lm_head matvec over M shortlisted token rows (`ids[0..M-1]`).
// Grid: gx = 128, gy = (M + 3) / 4, gw = 128. p = [K, M]
kernel void q4_lin8_shortlist(device const uint *w [[buffer(0)]], device const ushort *s [[buffer(1)]],
                              device const ushort *b [[buffer(2)]], device const float *x [[buffer(3)]],
                              device const uint *ids [[buffer(4)]], device float *out [[buffer(5)]],
                              constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  uint K = p[0], M = p[1];
  uint idx = gt.y * 4u + sg;
  if (idx >= M) return;
  uint row = ids[idx];
  uint words = K >> 2, grp = K >> 6;
  float v = q4_dot8(w + ulong(row) * words, s + ulong(row) * grp, b + ulong(row) * grp, x, words, lane);
  if (lane == 0u) out[idx] = v;
}

// GPU argmax reduce mapping shortlisted index through `ids[mi]` -> real vocab token ID in `picks[dst_idx]`.
// Grid: gx = 32, gy = 1, gw = 32. p = [chunks, dst_idx]
kernel void q4_argr_map_at(device const uint *part [[buffer(0)]], device const uint *ids [[buffer(1)]],
                           device uint *picks [[buffer(2)]], constant uint *p [[buffer(30)]],
                           uint li [[thread_index_in_simdgroup]]) {
  uint chunks = p[0], dst_idx = p[1];
  float best = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  for (uint c = li; c < chunks; c += 32u) {
    float v = as_type<float>(part[c * 2u]);
    uint idx = part[c * 2u + 1u];
    if (v > best || (v == best && idx < bi)) { best = v; bi = idx; }
  }
  float mv = simd_max(best);
  uint mi = simd_min(best == mv ? bi : 0xFFFFFFFFu);
  if (li == 0u) picks[dst_idx] = (mi == 0xFFFFFFFFu) ? 0u : ids[mi];
}

// ---- Basalt Idea #4a: Bounded Sliding-Window MTP KV & QSA Indexer ----

// Single-token MTP QKV norm + RoPE (at true `pos`) + FP16 ring-buffer KV write at `pos % kv_cap`.
// Grid: gx = 32, gy = heads + 2 * kvh, gw = 32. p = [hd, heads, kvh, eps, pos, theta, kv_cap, scale, R]
kernel void q4_mtp_qkv(device const float *qraw [[buffer(0)]], device const float *kraw [[buffer(1)]],
                       device const float *vraw [[buffer(2)]], device const ushort *wq [[buffer(3)]],
                       device const ushort *wk [[buffer(4)]], device float *q [[buffer(5)]],
                       device float *gate [[buffer(6)]], device half *k16 [[buffer(7)]],
                       device half *v16 [[buffer(8)]], constant uint *p [[buffer(30)]],
                       uint2 t [[thread_position_in_grid]]) {
  uint hd = p[0], heads = p[1], kvh = p[2], pos_u = p[4], kv_cap = p[6], R = p[8], hf = R >> 1;
  uint slot_pos = pos_u % kv_cap;
  if (t.y >= heads + kvh) {
    uint vh = t.y - heads - kvh;
    for (uint i = t.x; i < hd; i += 32u) v16[(ulong(vh) * kv_cap + slot_pos) * hd + i] = half(vraw[vh * hd + i]);
    return;
  }
  bool isq = t.y < heads;
  uint hi = isq ? t.y : t.y - heads;
  const device float *v = isq ? qraw + ulong(hi) * 2ul * hd : kraw + ulong(hi) * hd;
  const device ushort *w = isq ? wq : wk;
  float ss = 0.0f;
  for (uint i = t.x; i < hd; i += 32u) ss += v[i] * v[i];
  ss = simd_sum(ss);
  float r = rsqrt(ss / float(hd) + as_type<float>(p[3]));
  float pos = float(pos_u), scale = isq ? as_type<float>(p[7]) : 1.0f;
  for (uint i = t.x; i < hd; i += 32u) {
    float x = v[i] * r * bf(w[i]);
    if (i < R) {
      uint lo = i < hf ? i : i - hf;
      float a = v[lo] * r * bf(w[lo]), b = v[lo + hf] * r * bf(w[lo + hf]);
      float ang = pos * pow(as_type<float>(p[5]), -float(lo) / float(hf));
      float cs = cos(ang), sn = sin(ang);
      x = i < hf ? a * cs - b * sn : a * sn + b * cs;
    }
    if (isq) {
      q[hi * hd + i] = x * scale;
      gate[hi * hd + i] = v[hd + i];
    } else {
      k16[(ulong(hi) * kv_cap + slot_pos) * hd + i] = half(x);
    }
  }
}

// Single-token MTP QKV norm + RoPE (at true `pos`) + NVFP4 ring-buffer KV write at `pos % kv_cap`.
// Grid: gx = 32, gy = heads + 2 * kvh, gw = 32. p = [hd, heads, kvh, eps, pos, theta, kv_cap, scale, R]
kernel void q4_mtp_qkv_nvfp4(device const float *qraw [[buffer(0)]], device const float *kraw [[buffer(1)]],
                             device const float *vraw [[buffer(2)]], device const ushort *wq [[buffer(3)]],
                             device const ushort *wk [[buffer(4)]], device float *q [[buffer(5)]],
                             device float *gate [[buffer(6)]],
                             device uchar *k4 [[buffer(7)]], device uchar *v4 [[buffer(8)]],
                             constant uint *p [[buffer(30)]], uint2 t [[thread_position_in_grid]]) {
  uint kv_cap = p[6], pos = p[4], slot_pos = pos % kv_cap;
  q4_qkv_one_nvfp4<false>(qraw, kraw, vraw, wq, wk, q, nullptr, gate, k4, v4,
                          t.y, t.x, p[0], p[1], p[2], kv_cap, pos, slot_pos,
                          as_type<float>(p[3]), as_type<float>(p[5]), as_type<float>(p[7]), p[8]);
}

// Windowed FlashAttention segment pass over FP16 ring-buffer KV (`[win0, pos]`, row = kp % kv_cap).
// Grid: gx = 32 * hpg * segs, gy = kvh, gw = 32 * hpg. p = [hpg, hd, pos, sg_sz, kv_cap, segs, win0]
kernel void q4_mtp_flseg_win(device const float *q [[buffer(0)]], device const half *k16 [[buffer(1)]],
                             device const half *v16 [[buffer(2)]], device float *po [[buffer(3)]],
                             device float *pm [[buffer(4)]], device float *ps [[buffer(5)]],
                             constant uint *p [[buffer(30)]], uint3 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  uint hpg = p[0], hd = p[1], pos = p[2], sg_sz = p[3], kv_cap = p[4], segs = p[5], win0 = p[6];
  uint seg = tg.x, kh = tg.y;
  if (seg >= segs || sg >= hpg) return;
  uint stride_c = hd >> 5;
  const device float *qh = q + (ulong(kh) * hpg + sg) * hd;
  const device half *kbase = k16 + ulong(kh) * kv_cap * hd;
  const device half *vbase = v16 + ulong(kh) * kv_cap * hd;
  uint kb = win0 + seg * sg_sz;
  uint kp_end = (kb <= pos) ? min(pos, kb + sg_sz - 1u) : 0u;
  float acc[8];
  for (uint j = 0u; j < 8u; j++) acc[j] = 0.0f;
  float mx = -INFINITY, sm = 0.0f;
  if (kb <= pos) {
    for (uint kp = kb; kp <= kp_end; kp++) {
      uint r = kp % kv_cap;
      const device half *kr = kbase + ulong(r) * hd;
      float sc = 0.0f;
      for (uint j = 0u; j < stride_c; j++) {
        uint i = j * 32u + lane;
        sc += qh[i] * float(kr[i]);
      }
      sc = simd_sum(sc);
      float m_new = max(mx, sc);
      float alpha = isinf(mx) ? 0.0f : exp(mx - m_new);
      float beta = exp(sc - m_new);
      sm = sm * alpha + beta;
      mx = m_new;
      const device half *vr = vbase + ulong(r) * hd;
      for (uint j = 0u; j < stride_c; j++) {
        uint i = j * 32u + lane;
        acc[j] = acc[j] * alpha + beta * float(vr[i]);
      }
    }
  }
  ulong slot = (ulong(kh) * segs + seg) * hpg + sg;
  device float *oh = po + slot * hd;
  for (uint j = 0u; j < stride_c; j++) oh[j * 32u + lane] = acc[j];
  if (lane == 0u) {
    pm[slot] = mx;
    ps[slot] = sm;
  }
}

// Windowed FlashAttention segment pass over NVFP4 ring-buffer KV (`[win0, pos]`, row = kp % kv_cap).
// Grid: gx = 32 * hpg * segs, gy = kvh, gw = 32 * hpg. p = [hpg, hd, pos, sg_sz, kv_cap, segs, win0]
kernel void q4_mtp_flseg_win_nvfp4(device const float *q [[buffer(0)]], device const uchar *k4 [[buffer(1)]],
                                   device const uchar *v4 [[buffer(2)]], device float *po [[buffer(3)]],
                                   device float *pm [[buffer(4)]], device float *ps [[buffer(5)]],
                                   constant uint *p [[buffer(30)]], uint3 tg [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  uint hpg = p[0], hd = p[1], pos = p[2], sg_sz = p[3], kv_cap = p[4], segs = p[5], win0 = p[6];
  uint seg = tg.x, kh = tg.y;
  if (seg >= segs || sg >= hpg) return;
  uint off = lane * 8u;
  const device float *qh = q + (ulong(kh) * hpg + sg) * hd + off;
  float4 q0 = ld4(qh);
  float4 q1 = ld4(qh + 4u);
  const device uchar *kbase = k4 + ulong(kh) * kv_cap * Q4_NVFP4_ROW;
  const device uchar *vbase = v4 + ulong(kh) * kv_cap * Q4_NVFP4_ROW;
  uint kb = win0 + seg * sg_sz;
  uint kp_end = (kb <= pos) ? min(pos, kb + sg_sz - 1u) : 0u;
  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
  float mx = -INFINITY, sm = 0.0f;
  if (kb <= pos) {
    for (uint kp = kb; kp <= kp_end; kp++) {
      uint r = kp % kv_cap;
      q4_nvfp4_dot_acc(lane, kbase + ulong(r) * Q4_NVFP4_ROW, vbase + ulong(r) * Q4_NVFP4_ROW,
                       q0, q1, acc0, acc1, mx, sm);
    }
  }
  ulong slot = (ulong(kh) * segs + seg) * hpg + sg;
  *(device packed_float4 *)(po + slot * hd + off) = packed_float4(acc0);
  *(device packed_float4 *)(po + slot * hd + off + 4u) = packed_float4(acc1);
  if (lane == 0u) {
    pm[slot] = mx;
    ps[slot] = sm;
  }
}

// Ring-buffer QSA QK norm+RoPE & FP16 key write (`pos % kv_cap`).
// p = [D, nq, p0, kv_cap, R, theta, eps, cr]
kernel void q4_mtp_qsa_qk(device const float *qk_raw [[buffer(0)]], device const ushort *qn [[buffer(1)]],
                          device const ushort *kn [[buffer(2)]], device float *q_idx [[buffer(3)]],
                          device half *idx_k [[buffer(4)]], device half *idx_bk [[buffer(5)]],
                          constant uint *p [[buffer(30)]], uint2 t [[thread_position_in_grid]]) {
  uint D = p[0], nq = p[1], p0 = p[2], kv_cap = p[3], R = p[4], hf = R >> 1;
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
    uint slot_pos = pos % kv_cap;
    for (uint i = t.x; i < D; i += 32u) idx_k[ulong(slot_pos) * D + i] = half(v[i]);
  }
}

// Ring-buffer QSA FP16 block key mean-pool + norm + RoPE (reads `at % kv_cap`, writes `pos % kv_cap`).
// p = [D, pos, R, theta, eps, cr, kv_cap]
kernel void q4_mtp_qsa_bk(device const half *idx_k [[buffer(0)]], device const ushort *kn [[buffer(1)]],
                          device half *idx_bk [[buffer(2)]], constant uint *p [[buffer(30)]],
                          uint2 t [[thread_position_in_grid]]) {
  uint D = p[0], pos = p[1] + t.y, R = p[2], hf = R >> 1, cr = p[5], kv_cap = p[6];
  uint slot_pos = pos % kv_cap;
  float pooled[4];
  float ss = 0.0f;
  uint idx_i = 0u;
  for (uint i = t.x; i < D; i += 32u, idx_i++) {
    float s = 0.0f;
    for (uint j = 0u; j < cr; j++) {
      int at = int(pos) - int(cr - 1u) + int(j);
      if (at >= 0) s += float(idx_k[ulong(uint(at) % kv_cap) * D + i]);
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
  device half *o = idx_bk + ulong(slot_pos) * D;
  o[t.x] = half(a * cs - b * sn);
  o[t.x + 32u] = half(a * sn + b * cs);
  o[t.x + 64u] = half(pooled[2] * r * bf(kn[t.x + 64u]));
  o[t.x + 96u] = half(pooled[3] * r * bf(kn[t.x + 96u]));
}

// Ring-buffer QSA FP16 block scoring over `[win_blk0 .. win_blk0 + nb - 1]`.
// Grid: gx = 32, gy = nb, gw = 32. p = [D, nq, cr, win_blk0, nb_cap]
kernel void q4_mtp_qsa_score(device const float *q_idx [[buffer(0)]], device const half *idx_bk [[buffer(1)]],
                             device float *bscores [[buffer(2)]], constant uint *p [[buffer(30)]],
                             uint2 t [[thread_position_in_grid]]) {
  uint D = p[0], nq = p[1], cr = p[2], win_blk0 = p[3], nb_cap = p[4], blk = t.y;
  uint phys_blk = (win_blk0 + blk) % nb_cap;
  const device half *bk = idx_bk + ulong(phys_blk * cr + (cr - 1u)) * D;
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

// Ring-buffer QSA FP16 sparse attention (supports shared top-k from step 0 with `win0` guard).
// Grid: gx = 32, gy = heads, gw = 32. p = [hd, heads, kvh, kv_cap, K, cr, pos, sel_pos, win_blk0, win0]
kernel void q4_mtp_qsa_attend(device const float *q [[buffer(0)]], device const half *k16 [[buffer(1)]],
                              device const half *v16 [[buffer(2)]], device const uint *sel_blk [[buffer(3)]],
                              device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                              uint2 t [[thread_position_in_grid]]) {
  uint hd = p[0], heads = p[1], kvh = p[2], kv_cap = p[3], K = p[4], cr = p[5];
  uint pos = p[6], sel_pos = p[7], win_blk0 = p[8], win0 = p[9];
  uint h = t.y, kh = h / (heads / kvh), stride_c = hd >> 5;
  const device float *qh = q + ulong(h) * hd;
  const device half *kbase = k16 + ulong(kh) * kv_cap * hd;
  const device half *vbase = v16 + ulong(kh) * kv_cap * hd;
  float acc[8];
  for (uint j = 0u; j < 8u; j++) acc[j] = 0.0f;
  float m = -INFINITY, l = 0.0f;
  uint n_complete = (sel_pos + 1u) / cr;
  uint tail_start = max(win0, n_complete * cr);
  uint n_tail = (pos + 1u > tail_start) ? (pos + 1u - tail_start) : 0u;
  uint k_tot = K * cr;
  uint total = k_tot + n_tail;
  for (uint idx = 0u; idx < total; idx++) {
    uint logical_kp = idx < k_tot ? (win_blk0 + sel_blk[idx / cr]) * cr + (idx % cr) : tail_start + (idx - k_tot);
    if (logical_kp < win0) continue;
    uint kp = logical_kp % kv_cap;
    const device half *kr = kbase + ulong(kp) * hd;
    float sc = 0.0f;
    for (uint j = 0u; j < stride_c; j++) {
      uint i = j * 32u + t.x;
      sc += qh[i] * float(kr[i]);
    }
    sc = simd_sum(sc);
    float m_new = max(m, sc);
    float alpha = isinf(m) ? 0.0f : exp(m - m_new);
    float beta = exp(sc - m_new);
    l = l * alpha + beta;
    m = m_new;
    const device half *vr = vbase + ulong(kp) * hd;
    for (uint j = 0u; j < stride_c; j++) {
      uint i = j * 32u + t.x;
      acc[j] = acc[j] * alpha + beta * float(vr[i]);
    }
  }
  float inv = l > 0.0f ? (1.0f / l) : 0.0f;
  device float *oh = out + ulong(h) * hd;
  for (uint j = 0u; j < stride_c; j++) oh[j * 32u + t.x] = acc[j] * inv;
}

// Ring-buffer QSA QK norm+RoPE & FP8 key write (`pos % kv_cap`).
// p = [D, nq, p0, kv_cap, R, theta, eps, cr]
kernel void q4_mtp_qsa_qk_fp8(device const float *qk_raw [[buffer(0)]], device const ushort *qn [[buffer(1)]],
                              device const ushort *kn [[buffer(2)]], device float *q_idx [[buffer(3)]],
                              device uchar *idx_k [[buffer(4)]], device uchar *idx_bk [[buffer(5)]],
                              constant uint *p [[buffer(30)]], uint2 t [[thread_position_in_grid]]) {
  uint D = p[0], nq = p[1], p0 = p[2], kv_cap = p[3], R = p[4], hf = R >> 1;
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
  } else if (D == 128u) {
    uint slot_pos = pos % kv_cap;
    float4 kv = float4(v[t.x], v[t.x + 32u], v[t.x + 64u], v[t.x + 96u]);
    q4_pack4_fp8(idx_k + ulong(slot_pos) * Q4_FP8_IDX_ROW, t.x, kv);
  }
}

// Ring-buffer QSA FP8 block key mean-pool + norm + RoPE (reads `at % kv_cap`, writes `pos % kv_cap`).
// p = [D, pos, R, theta, eps, cr, kv_cap]
kernel void q4_mtp_qsa_bk_fp8(device const uchar *idx_k [[buffer(0)]], device const ushort *kn [[buffer(1)]],
                              device uchar *idx_bk [[buffer(2)]], constant uint *p [[buffer(30)]],
                              uint2 t [[thread_position_in_grid]]) {
  uint D = p[0], pos = p[1] + t.y, R = p[2], hf = R >> 1, cr = p[5], kv_cap = p[6], lane = t.x;
  if (D != 128u) return;
  uint slot_pos = pos % kv_cap;
  float p0v = 0.0f, p1v = 0.0f, p2v = 0.0f, p3v = 0.0f;
  for (uint j = 0u; j < cr; j++) {
    int at = int(pos) - int(cr - 1u) + int(j);
    if (at >= 0) {
      const device uchar *kr = idx_k + ulong(uint(at) % kv_cap) * Q4_FP8_IDX_ROW;
      float sc = ((const device float *)(kr + 128u))[0];
      p0v += float(q4_e4m3_to_h(kr[lane])) * sc;
      p1v += float(q4_e4m3_to_h(kr[lane + 32u])) * sc;
      p2v += float(q4_e4m3_to_h(kr[lane + 64u])) * sc;
      p3v += float(q4_e4m3_to_h(kr[lane + 96u])) * sc;
    }
  }
  float inv_cr = 1.0f / float(cr);
  p0v *= inv_cr; p1v *= inv_cr; p2v *= inv_cr; p3v *= inv_cr;
  float ss = p0v * p0v + p1v * p1v + p2v * p2v + p3v * p3v;
  float r = rsqrt(simd_sum(ss) / float(D) + as_type<float>(p[4]));
  float off = float(int(pos) - int(cr - 1u));
  float a = p0v * r * bf(kn[lane]);
  float b = p1v * r * bf(kn[lane + 32u]);
  float ang = off * pow(as_type<float>(p[3]), -float(lane) / float(hf));
  float cs = cos(ang), sn = sin(ang);
  float4 outv = float4(a * cs - b * sn, a * sn + b * cs,
                       p2v * r * bf(kn[lane + 64u]), p3v * r * bf(kn[lane + 96u]));
  q4_pack4_fp8(idx_bk + ulong(slot_pos) * Q4_FP8_IDX_ROW, lane, outv);
}

// Ring-buffer QSA FP8 block scoring over `[win_blk0 .. win_blk0 + nb - 1]`.
// Grid: gx = 32, gy = nb, gw = 32. p = [D, nq, cr, win_blk0, nb_cap]
kernel void q4_mtp_qsa_score_fp8(device const float *q_idx [[buffer(0)]], device const uchar *idx_bk [[buffer(1)]],
                                 device float *bscores [[buffer(2)]], constant uint *p [[buffer(30)]],
                                 uint2 t [[thread_position_in_grid]]) {
  uint D = p[0], nq = p[1], cr = p[2], win_blk0 = p[3], nb_cap = p[4], blk = t.y, lane = t.x;
  if (D != 128u) return;
  uint phys_blk = (win_blk0 + blk) % nb_cap;
  const device uchar *bk = idx_bk + ulong(phys_blk * cr + (cr - 1u)) * Q4_FP8_IDX_ROW;
  float sc = ((const device float *)(bk + 128u))[0];
  float4 bv = float4(float(q4_e4m3_to_h(bk[lane])),
                     float(q4_e4m3_to_h(bk[lane + 32u])),
                     float(q4_e4m3_to_h(bk[lane + 64u])),
                     float(q4_e4m3_to_h(bk[lane + 96u]))) * sc;
  float tot = 0.0f;
  for (uint h = 0u; h < nq; h++) {
    const device float *qh = q_idx + ulong(h) * D;
    float4 qv = float4(qh[lane], qh[lane + 32u], qh[lane + 64u], qh[lane + 96u]);
    float d = simd_sum(dot(qv, bv));
    tot += max(d, 0.0f);
  }
  if (lane == 0u) bscores[blk] = tot;
}

// Ring-buffer QSA NVFP4 sparse attention (supports shared top-k from step 0 with `win0` guard).
// Grid: gx = 32, gy = heads, gw = 32. p = [hd, heads, kvh, kv_cap, K, cr, pos, sel_pos, win_blk0, win0]
kernel void q4_mtp_qsa_attend_nvfp4(device const float *q [[buffer(0)]], device const uchar *k4 [[buffer(1)]],
                                    device const uchar *v4 [[buffer(2)]], device const uint *sel_blk [[buffer(3)]],
                                    device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                                    uint2 t [[thread_position_in_grid]]) {
  uint hd = p[0], heads = p[1], kvh = p[2], kv_cap = p[3], K = p[4], cr = p[5];
  uint pos = p[6], sel_pos = p[7], win_blk0 = p[8], win0 = p[9];
  uint h = t.y, kh = h / (heads / kvh), lane = t.x, off = lane * 8u;
  const device float *qh = q + ulong(h) * hd + off;
  float4 q0 = ld4(qh);
  float4 q1 = ld4(qh + 4u);
  const device uchar *kbase = k4 + ulong(kh) * kv_cap * Q4_NVFP4_ROW;
  const device uchar *vbase = v4 + ulong(kh) * kv_cap * Q4_NVFP4_ROW;
  float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
  float mx = -INFINITY, sm = 0.0f;
  uint n_complete = (sel_pos + 1u) / cr;
  uint tail_start = max(win0, n_complete * cr);
  uint n_tail = (pos + 1u > tail_start) ? (pos + 1u - tail_start) : 0u;
  uint k_tot = K * cr;
  uint total = k_tot + n_tail;
  for (uint idx = 0u; idx < total; idx++) {
    uint logical_kp = idx < k_tot ? (win_blk0 + sel_blk[idx / cr]) * cr + (idx % cr) : tail_start + (idx - k_tot);
    if (logical_kp < win0) continue;
    uint kp = logical_kp % kv_cap;
    q4_nvfp4_dot_acc(lane, kbase + ulong(kp) * Q4_NVFP4_ROW, vbase + ulong(kp) * Q4_NVFP4_ROW,
                     q0, q1, acc0, acc1, mx, sm);
  }
  float inv = sm > 0.0f ? (1.0f / sm) : 0.0f;
  device float *oh = out + ulong(h) * hd + off;
  *(device packed_float4 *)(oh) = packed_float4(acc0 * inv);
  *(device packed_float4 *)(oh + 4u) = packed_float4(acc1 * inv);
}
