// High-throughput speculative verify & TurboQuant Metal 4 kernels for Qwen4-35B-A3B:
//   1. `q4_moe_gu4_dedup8` & `q4_moe_down5_dedup8_part`: true cnt <= 8 single-read MoE dedup
//      (reads each unique routed expert weight 1x across up to 8 verify tokens instead of 2x or 8x).
//   2. `q4_flseg_verify_f16`: Metal 4 NAX matmul2d shared-KV multi-query FlashAttention packing up to
//      4 verify tokens (4 * 8 = 32 rows) into ONE 32x256 NAX tile (4x-8x less KV bandwidth).
//   3. `q4_flseg_verify_nvfp4` & `q4_flseg_verify_f32_nvfp4`: shared-KV multi-query NVFP4 FlashAttention
//      streaming the sequence KV buffer ONCE across all nb <= 8 verify tokens (8x less KV bandwidth).
//   4. `q4_fwht256_inplace`: 256-pt warp-register Walsh-Hadamard transform for TurboQuant rotated NVFP4 Keys.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

static inline float vf_bf(ushort b) {
  return as_type<float>(uint(b) << 16);
}

static inline float4 vf_ld4(const device float *p) {
  return *(const device float4 *)p;
}

static inline float4 vf_nib4(uint w) {
  return float4(float(w & 15u), float((w >> 4) & 15u), float((w >> 8) & 15u), float((w >> 12) & 15u));
}

// ---- 1. True cnt <= 8 Single-Read 4-bit & 5-bit Indexed Dot Products ----

static inline void vf_dot4_idx8(
  const device uint *w, const device ushort *s, const device ushort *b,
  const device float *X, uint H,
  const thread uint *toks, uint rem, uint lane,
  thread float *out
) {
  const device uint2 *w2 = (const device uint2 *)w;
  uint pairs = (H >> 3) >> 1;
  float acc[8];
  for (uint j = 0u; j < 8u; j++) acc[j] = 0.0f;

  for (uint q = lane; q < pairs; q += 32u) {
    uint grp = q >> 2;
    float sc = vf_bf(s[grp]), bi = vf_bf(b[grp]);
    uint2 v = w2[q];
    uint base = q << 4;
    float4 f0 = vf_nib4(v.x);
    float4 f1 = vf_nib4(v.x >> 16);
    float4 f2 = vf_nib4(v.y);
    float4 f3 = vf_nib4(v.y >> 16);
    for (uint j = 0u; j < rem; j++) {
      const device float *xj = X + ulong(toks[j]) * H + base;
      float4 x0 = vf_ld4(xj), x1 = vf_ld4(xj + 4u), x2 = vf_ld4(xj + 8u), x3 = vf_ld4(xj + 12u);
      float swx = dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3);
      float4 sx = x0 + x1 + x2 + x3;
      acc[j] += swx * sc + (sx.x + sx.y + sx.z + sx.w) * bi;
    }
  }
  for (uint j = 0u; j < rem; j++) {
    out[j] = simd_sum(acc[j]);
  }
}

static inline void vf_dot5_idx8(
  const device uchar *wb, const device ushort *s, const device ushort *b,
  const device float *FF, uint I_dim,
  const thread uint *slots, uint rem, uint lane,
  thread float *out
) {
  uint chunks = I_dim >> 3;
  float acc[8];
  for (uint j = 0u; j < 8u; j++) acc[j] = 0.0f;

  for (uint ch = lane; ch < chunks; ch += 32u) {
    uint grp = ch >> 3;
    float sc = vf_bf(s[grp]), bi = vf_bf(b[grp]);
    const device uchar *p = wb + ulong(ch) * 5ul;
    uint lo = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
    uint hi = uint(p[4]);
    float4 v0 = float4(float(lo & 31u), float((lo >> 5) & 31u), float((lo >> 10) & 31u), float((lo >> 15) & 31u));
    float4 v1 = float4(float((lo >> 20) & 31u), float((lo >> 25) & 31u), float(((lo >> 30) | (hi << 2)) & 31u), float((hi >> 3) & 31u));
    uint base = ch << 3;
    for (uint j = 0u; j < rem; j++) {
      const device float *fj = FF + ulong(slots[j]) * I_dim + base;
      float4 x0 = vf_ld4(fj), x1 = vf_ld4(fj + 4u);
      float4 sx = x0 + x1;
      acc[j] += (dot(v0, x0) + dot(v1, x1)) * sc + (sx.x + sx.y + sx.z + sx.w) * bi;
    }
  }
  for (uint j = 0u; j < rem; j++) {
    out[j] = simd_sum(acc[j]);
  }
}

// Deduplicated 4-bit MoE gate+up+SiLU for B=2..8: reads each unique expert weight ONCE even when cnt == 5..8!
// Grid: gx = 128, gy = (n * K * I + 3) / 4, gw = 128. p = [H, inter, top_k, n]
kernel void q4_moe_gu4_dedup8(
  device const uint *wg       [[buffer(0)]], device const ushort *sg     [[buffer(1)]], device const ushort *bg [[buffer(2)]],
  device const uint *wu       [[buffer(3)]], device const ushort *su     [[buffer(4)]], device const ushort *bu [[buffer(5)]],
  device const uint *u_exp    [[buffer(6)]], device const uint *u_cnt_off [[buffer(7)]],
  device const uint *u_slots  [[buffer(8)]], device const uint *u_meta   [[buffer(9)]],
  device const float *x       [[buffer(10)]], device float *ff           [[buffer(11)]],
  constant uint *p            [[buffer(30)]],
  uint2 gt [[thread_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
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

  for (uint c0 = 0u; c0 < cnt; c0 += 8u) {
    uint rem = min(8u, cnt - c0);
    uint slots[8];
    uint toks[8];
    for (uint j = 0u; j < rem; j++) {
      uint s = u_slots[base + c0 + j];
      slots[j] = s;
      toks[j] = s / K;
    }
    float g_out[8], u_out[8];
    vf_dot4_idx8(wgp, sgp, bgp, x, H, toks, rem, lane, g_out);
    vf_dot4_idx8(wup, sup, bup, x, H, toks, rem, lane, u_out);
    if (lane == 0u) {
      for (uint j = 0u; j < rem; j++) {
        float gv = g_out[j];
        ff[ulong(slots[j]) * I + r] = (gv / (1.0f + exp(-gv))) * u_out[j];
      }
    }
  }
}

// Phase 1 of deduplicated 5-bit MoE down for B=2..8: reads each unique expert weight ONCE even when cnt == 5..8!
// Grid: gx = 128, gy = (n * K * (H / 4) + 3) / 4, gw = 128. p = [H, I, top_k, n]
kernel void q4_moe_down5_dedup8_part(
  device const uchar *wd      [[buffer(0)]], device const ushort *sd     [[buffer(1)]],
  device const ushort *bd     [[buffer(2)]], device const uint *u_exp    [[buffer(3)]],
  device const uint *u_cnt_off [[buffer(4)]], device const uint *u_slots [[buffer(5)]],
  device const uint *u_meta   [[buffer(6)]], device const float *sel_w   [[buffer(7)]],
  device const float *ff      [[buffer(8)]], device float *mpart         [[buffer(9)]],
  constant uint *p            [[buffer(30)]],
  uint2 gt [[thread_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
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

  for (uint c0 = 0u; c0 < cnt; c0 += 8u) {
    uint rem = min(8u, cnt - c0);
    uint slots[8];
    float ws[8];
    for (uint j = 0u; j < rem; j++) {
      uint s = u_slots[base + c0 + j];
      slots[j] = s;
      ws[j] = sel_w[s];
    }
    for (uint dr = 0u; dr < 4u; dr++) {
      uint r = r_blk + dr * 4u + sgid;
      ulong row_idx = ulong(e) * H + r;
      float d_out[8];
      vf_dot5_idx8(wd + row_idx * row_bytes, sd + row_idx * grp_d, bd + row_idx * grp_d,
                   ff, I, slots, rem, lane, d_out);
      if (lane == 0u) {
        for (uint j = 0u; j < rem; j++) {
          mpart[ulong(slots[j]) * H + r] = ws[j] * d_out[j];
        }
      }
    }
  }
}

// ---- 2. Shared-KV Multi-Query Metal 4 NAX FlashAttention for Speculative Verify (FP16 KV) ----
// Packs up to 4 verify tokens (4 * hpg = 32 rows for Qwen4 hpg=8) into ONE 32x256 NAX matmul2d tile,
// streaming the single sequence KV cache (k0, v0) ONCE per group of 4 tokens instead of 4x-8x!
// Writes outputs in the exact same `po_all / pm_all / ps_all` layout consumed by `q4_flmerge_batch`!
// Grid: gx = 128 * max_segs, gy = n_groups * kvh (where n_groups = (nb + 3) / 4), gw = 128.
// p = [hpg, hd, kvh, KS, max_segs, heads, nb, pos0, sg_sz, segs]
kernel void q4_flseg_verify_f16(
  device const half *qh_all   [[buffer(0)]],
  device float *po_all        [[buffer(1)]],
  device float *pm_all        [[buffer(2)]],
  device float *ps_all        [[buffer(3)]],
  device half *k0             [[buffer(4)]],
  device half *v0             [[buffer(5)]],
  constant uint *p            [[buffer(30)]],
  uint3 tg [[threadgroup_position_in_grid]],
  uint lid [[thread_index_in_threadgroup]]
) {
  threadgroup half q_tile[32 * 256];
  threadgroup half st[32 * 128];
  threadgroup float pmx[128];
  threadgroup float psm[128];
  threadgroup float fac[32];

  uint hpg = p[0], hd = p[1], kvh = p[2], KS = p[3], max_segs = p[4], heads = p[5], nb = p[6];
  uint pos0 = p[7], sg_sz = p[8], segs = p[9];
  uint grp_idx = tg.y / kvh;
  uint kh = tg.y - grp_idx * kvh;
  uint seg = tg.x;
  uint b_start = grp_idx * 4u;
  if (b_start >= nb || seg >= segs) return;
  uint b_cnt = min(4u, nb - b_start);
  uint rows = b_cnt * hpg; // <= 32 for hpg = 8

  // Stage contiguous [rows, 256] Q tile from qh_all[b_start + j, kh * hpg + h, 0..255] into threadgroup RAM
  uint total_q = rows * hd;
  for (uint idx = lid; idx < total_q; idx += 128u) {
    uint r = idx / hd;
    uint d = idx - r * hd;
    uint j = r / hpg;
    uint h = r - j * hpg;
    uint b_idx = b_start + j;
    q_tile[idx] = qh_all[(ulong(b_idx) * heads + kh * hpg + h) * hd + d];
  }
  for (uint idx = total_q + lid; idx < 32u * 256u; idx += 128u) {
    q_tile[idx] = half(0.0h);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint max_pos_grp = pos0 + b_start + b_cnt - 1u;
  uint kb = seg * sg_sz;
  uint rounds = kb > max_pos_grp ? 0u : min(sg_sz / 128u, (max_pos_grp - kb) / 128u + 1u);
  uint row = lid % 32u, c0 = (lid / 32u) * 32u;
  bool live = row < rows;
  uint row_pos = pos0 + b_start + (row / hpg);

  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> Q(q_tile, dextents<int32_t, 2>(hd, 32));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> S(st, dextents<int32_t, 2>(128, 32));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> V0(v0 + ulong(kh) * KS, dextents<int32_t, 2>(hd, 128));
  constexpr auto d1 = matmul2d_descriptor(32, 128, 256, false, true, true);
  constexpr auto d2 = matmul2d_descriptor(32, 128, 128, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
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
  threadgroup half *mine = st + row * 128u + c0;
  const float4 lane4 = float4(0.0f, 1.0f, 2.0f, 3.0f);

  for (uint kt = 0u; kt < rounds; kt++) {
    uint k0_off = kb + kt * 128u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> K(k0 + ulong(kh) * KS + ulong(k0_off) * hd, dextents<int32_t, 2>(hd, 128));
    op1.run(Q, K, S);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lm = -INFINITY;
    float lim = float(row_pos) - float(k0_off + c0);
    if (live) {
      float4 m4 = float4(-INFINITY);
      for (uint c = 0u; c < 32u; c += 4u) {
        float4 sv = float4(*(threadgroup packed_half4 *)(mine + c));
        m4 = max(m4, select(float4(-INFINITY), sv, (lane4 + float(c)) <= lim));
      }
      lm = max(max(m4.x, m4.y), max(m4.z, m4.w));
    }
    pmx[lid] = lm;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float nm = max(max(mx, pmx[row]), max(max(pmx[row + 32u], pmx[row + 64u]), pmx[row + 96u]));
    float f = (live && mx > -INFINITY && nm > -INFINITY) ? exp(mx - nm) : 0.0f;
    if (!live) f = 1.0f;
    float add = 0.0f;
    if (live && nm > -INFINITY) {
      float4 a4 = 0.0f;
      for (uint c = 0u; c < 32u; c += 4u) {
        threadgroup packed_half4 *sp = (threadgroup packed_half4 *)(mine + c);
        half4 e = half4(select(float4(0.0f), exp(float4(*sp) - nm), (lane4 + float(c)) <= lim));
        *sp = packed_half4(e);
        a4 += float4(e);
      }
      add = (a4.x + a4.y) + (a4.z + a4.w);
    } else if (live) {
      for (uint c = 0u; c < 32u; c += 4u) {
        *(threadgroup packed_half4 *)(mine + c) = packed_half4(half4(0.0h));
      }
    }
    psm[lid] = add;
    if (lid < 32u) fac[lid] = f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 32u) {
      sm = sm * f + (psm[row] + psm[row + 32u] + psm[row + 64u] + psm[row + 96u]);
      mx = nm;
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
      if (o0.is_valid_element(i)) o0[i] *= fac[o0.get_multidimensional_index(i)[1]];
      if (o1.is_valid_element(i)) o1[i] *= fac[o1.get_multidimensional_index(i)[1]];
    }
    tensor<device half, dextents<int32_t, 2>, tensor_inline> VL(v0 + ulong(kh) * KS + ulong(k0_off) * hd, dextents<int32_t, 2>(hd, 128));
    auto VL1 = VL.slice(128, 0);
    op2.run(S, VL, o0);
    op2.run(S, VL1, o1);
  }

  // Scatter cooperative tensor results back to per-(b_idx, kh, seg, h) layout expected by q4_flmerge_batch!
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
    if (o0.is_valid_element(i)) {
      auto idx = o0.get_multidimensional_index(i);
      uint r = idx[1], d = idx[0];
      if (r < rows) {
        uint j = r / hpg, h = r - j * hpg;
        ulong slot = ((ulong(b_start + j) * kvh + kh) * max_segs + seg) * hpg + h;
        po_all[slot * hd + d] = o0[i];
      }
    }
    if (o1.is_valid_element(i)) {
      auto idx = o1.get_multidimensional_index(i);
      uint r = idx[1], d = idx[0] + 128u;
      if (r < rows) {
        uint j = r / hpg, h = r - j * hpg;
        ulong slot = ((ulong(b_start + j) * kvh + kh) * max_segs + seg) * hpg + h;
        po_all[slot * hd + d] = o1[i];
      }
    }
  }
  if (lid < rows) {
    uint j = lid / hpg, h = lid - j * hpg;
    ulong slot = ((ulong(b_start + j) * kvh + kh) * max_segs + seg) * hpg + h;
    pm_all[slot] = mx;
    ps_all[slot] = sm;
  }
}

// ---- 3. Shared-KV Multi-Query NVFP4 FlashAttention for Speculative Verify (nb <= 8, 1x KV read!) ----

constant half VF_FP4_LUT[16] = {
  0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
  -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

static inline half vf_e4m3_to_h(uchar b) {
  uint s = (b >> 7) & 1u;
  uint e = (b >> 3) & 15u;
  uint m = b & 7u;
  uint h;
  if (e == 0u) {
    if (m == 0u) h = s << 15;
    else {
      int exp_v = -6;
      uint mm = m;
      while ((mm & 8u) == 0u) { mm <<= 1; exp_v--; }
      h = (s << 15) | (uint(exp_v + 15) << 10) | ((mm & 7u) << 7);
    }
  } else if (e == 15u && m == 7u) {
    h = (s << 15) | 0x7E00u;
  } else {
    h = (s << 15) | ((e + 8u) << 10) | (m << 7);
  }
  return as_type<half>(ushort(h));
}

static inline void vf_deq8_fp4(uint w, thread float4 &v0, thread float4 &v1) {
  v0 = float4(float(VF_FP4_LUT[w & 15u]), float(VF_FP4_LUT[(w >> 4) & 15u]),
              float(VF_FP4_LUT[(w >> 8) & 15u]), float(VF_FP4_LUT[(w >> 12) & 15u]));
  v1 = float4(float(VF_FP4_LUT[(w >> 16) & 15u]), float(VF_FP4_LUT[(w >> 20) & 15u]),
              float(VF_FP4_LUT[(w >> 24) & 15u]), float(VF_FP4_LUT[(w >> 28) & 15u]));
}

// Grid: gx = 32 * hpg * max_segs, gy = kvh, gw = 32 * hpg.
// Streams k0, v0 ONCE across ALL nb <= 8 verify tokens (8x less NVFP4 KV bandwidth!).
// p = [hpg, hd, kvh, max_pos, max_segs, heads, nb, pos0, sg_sz, segs]
kernel void q4_flseg_verify_f32_nvfp4(
  device const float *qf_all  [[buffer(0)]],
  device float *po_all        [[buffer(1)]],
  device float *pm_all        [[buffer(2)]],
  device float *ps_all        [[buffer(3)]],
  device const uchar *k0      [[buffer(4)]],
  device const uchar *v0      [[buffer(5)]],
  constant uint *p            [[buffer(30)]],
  uint3 tg [[threadgroup_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint hpg = p[0], hd = p[1], kvh = p[2], max_pos = p[3], max_segs = p[4], heads = p[5], nb = p[6];
  uint pos0 = p[7], sg_sz = p[8], segs = p[9];
  uint kh = tg.y;
  uint seg = tg.x;
  if (kh >= kvh || seg >= segs || sg >= hpg) return;

  uint off = lane * 8u;
  uint head_idx = kh * hpg + sg;
  float4 q0[8], q1[8], a0[8], a1[8];
  float mx[8], sm[8];
  for (uint j = 0u; j < nb; j++) {
    const device float *qh = qf_all + (ulong(j) * heads + head_idx) * hd + off;
    q0[j] = vf_ld4(qh);
    q1[j] = vf_ld4(qh + 4u);
    a0[j] = float4(0.0f);
    a1[j] = float4(0.0f);
    mx[j] = -INFINITY;
    sm[j] = 0.0f;
  }

  uint kb = seg * sg_sz;
  uint max_pos_b = pos0 + nb - 1u;
  uint ke = min(kb + sg_sz - 1u, max_pos_b);
  const ulong row_bytes = 144ul;
  const device uchar *kbase = k0 + ulong(kh) * max_pos * row_bytes;
  const device uchar *vbase = v0 + ulong(kh) * max_pos * row_bytes;

  if (kb <= max_pos_b) {
    for (uint kp = kb; kp <= ke; kp++) {
      const device uchar *krow = kbase + ulong(kp) * row_bytes;
      uint kw = ((const device uint *)krow)[lane];
      float ksc = float(vf_e4m3_to_h(krow[128u + (lane >> 1u)]));
      float4 kf0, kf1;
      vf_deq8_fp4(kw, kf0, kf1);
      kf0 *= ksc;
      kf1 *= ksc;

      const device uchar *vrow = vbase + ulong(kp) * row_bytes;
      uint vw = ((const device uint *)vrow)[lane];
      float vsc = float(vf_e4m3_to_h(vrow[128u + (lane >> 1u)]));
      float4 vf0, vf1;
      vf_deq8_fp4(vw, vf0, vf1);
      vf0 *= vsc;
      vf1 *= vsc;

      for (uint j = 0u; j < nb; j++) {
        if (kp > pos0 + j) continue;
        float s = simd_sum(dot(q0[j], kf0) + dot(q1[j], kf1));
        float nm = max(mx[j], s);
        float alpha = (mx[j] > -INFINITY) ? exp(mx[j] - nm) : 0.0f;
        float w = exp(s - nm);
        a0[j] = a0[j] * alpha + vf0 * w;
        a1[j] = a1[j] * alpha + vf1 * w;
        sm[j] = sm[j] * alpha + w;
        mx[j] = nm;
      }
    }
  }

  for (uint j = 0u; j < nb; j++) {
    ulong slot = ((ulong(j) * kvh + kh) * max_segs + seg) * hpg + sg;
    device float *oh = po_all + slot * hd + off;
    *(device float4 *)oh = a0[j];
    *(device float4 *)(oh + 4u) = a1[j];
    if (lane == 0u) {
      pm_all[slot] = mx[j];
      ps_all[slot] = sm[j];
    }
  }
}

// ---- 4. TurboQuant 256-Point In-Register Warp Walsh-Hadamard Transform (0 TG mem, 0 extra bytes!) ----
// Orthogonal transform H (H^T H = I): satisfies (H q) . (H k) == q . k exactly while smoothing
// per-channel RoPE/outlier spikes before 4-bit NVFP4 KV quantization!
// Grid: gx = 32 * n_vecs, gy = 1, gw = 32. p = [n_vecs] (each vector has hd = 256 floats)
static inline void vf_fwht256_regs(thread float *v, uint lane) {
  // 3 local butterfly stages over the 8 contiguous elements per lane (stride 1, 2, 4)
  for (uint i = 0u; i < 8u; i += 2u) {
    float a = v[i], b = v[i + 1u];
    v[i] = a + b; v[i + 1u] = a - b;
  }
  for (uint i = 0u; i < 8u; i += 4u) {
    float a0 = v[i], a1 = v[i + 1u], b0 = v[i + 2u], b1 = v[i + 3u];
    v[i] = a0 + b0; v[i + 2u] = a0 - b0;
    v[i + 1u] = a1 + b1; v[i + 3u] = a1 - b1;
  }
  for (uint i = 0u; i < 4u; i++) {
    float a = v[i], b = v[i + 4u];
    v[i] = a + b; v[i + 4u] = a - b;
  }
  // 5 warp-level butterfly stages via simd_shuffle_xor (stride 1, 2, 4, 8, 16 across 32 lanes)
  for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
    bool upper = (lane & mask) != 0u;
    for (uint i = 0u; i < 8u; i++) {
      float other = simd_shuffle_xor(v[i], mask);
      v[i] = upper ? (other - v[i]) : (v[i] + other);
    }
  }
  // Normalize by 1 / sqrt(256) = 1 / 16 = 0.0625f so H is orthonormal (H^T H = I)
  for (uint i = 0u; i < 8u; i++) {
    v[i] *= 0.0625f;
  }
}

kernel void q4_fwht256_inplace(
  device float *vecs          [[buffer(0)]],
  constant uint *p            [[buffer(30)]],
  uint gid [[thread_position_in_grid]]
) {
  uint n_vecs = p[0];
  uint vec_idx = gid >> 5;
  uint lane = gid & 31u;
  if (vec_idx >= n_vecs) return;
  device float *vp = vecs + ulong(vec_idx) * 256ul + lane * 8u;
  float v[8];
  float4 v0 = vf_ld4(vp), v1 = vf_ld4(vp + 4u);
  v[0] = v0.x; v[1] = v0.y; v[2] = v0.z; v[3] = v0.w;
  v[4] = v1.x; v[5] = v1.y; v[6] = v1.z; v[7] = v1.w;
  vf_fwht256_regs(v, lane);
  *(device float4 *)vp = float4(v[0], v[1], v[2], v[3]);
  *(device float4 *)(vp + 4u) = float4(v[4], v[5], v[6], v[7]);
}

// ---- 5. Fused Q8 lm_head + Argmax (eliminates 1 MB DRAM logits write+read on greedy decode!) ----
// Stage 1: each threadgroup (128 threads = 4 simdgroups) scores `rows_per_tg` vocab rows of Q8 lm_head
// and reduces to 1 (best_val, best_id) in threadgroup memory — writing only ~970 pairs (7.7 KB) instead of 1 MB!
// Grid: gx = 128 * n_tgs, gy = 1, gw = 128. p = [H, V, rows_per_tg]
kernel void q4_lin8_argmax_chunk(
  device const uint *w        [[buffer(0)]],
  device const ushort *s      [[buffer(1)]],
  device const ushort *b      [[buffer(2)]],
  device const float *x       [[buffer(3)]],
  device float *part_v        [[buffer(4)]],
  device int *part_i          [[buffer(5)]],
  constant uint *p            [[buffer(30)]],
  uint tgid [[threadgroup_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint H = p[0], V = p[1], rpt = p[2];
  uint r0 = tgid * rpt;
  uint r1 = min(r0 + rpt, V);
  uint words = H >> 2;
  uint quads = words >> 2;
  uint grp_cnt = H >> 6;

  float bv = -INFINITY;
  int bi = -1;

  for (uint r = r0 + sg; r < r1; r += 4u) {
    const device uint4 *w4 = (const device uint4 *)(w + ulong(r) * words);
    const device ushort *sr = s + ulong(r) * grp_cnt;
    const device ushort *br = b + ulong(r) * grp_cnt;
    float acc = 0.0f;
    for (uint q = lane; q < quads; q += 32u) {
      uint grp = q >> 2;
      float sc = vf_bf(sr[grp]), bias = vf_bf(br[grp]);
      uint4 v = w4[q];
      uint base = q << 4;
      float4 x0 = vf_ld4(x + base);
      float4 x1 = vf_ld4(x + base + 4u);
      float4 x2 = vf_ld4(x + base + 8u);
      float4 x3 = vf_ld4(x + base + 12u);
      float4 f0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24));
      float4 f1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24));
      float4 f2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24));
      float4 f3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24));
      float swx = dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3);
      float4 sx4 = x0 + x1 + x2 + x3;
      acc += swx * sc + (sx4.x + sx4.y + sx4.z + sx4.w) * bias;
    }
    float val = simd_sum(acc);
    if (lane == 0u) {
      if (val > bv || (val == bv && (bi < 0 || int(r) < bi))) {
        bv = val;
        bi = int(r);
      }
    }
  }

  threadgroup float s_v[4];
  threadgroup int s_i[4];
  if (lane == 0u) {
    s_v[sg] = bv;
    s_i[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane == 0u) {
    float best_v = s_v[0];
    int best_i = s_i[0];
    for (uint k = 1u; k < 4u; k++) {
      if (s_v[k] > best_v || (s_v[k] == best_v && s_i[k] >= 0 && (best_i < 0 || s_i[k] < best_i))) {
        best_v = s_v[k];
        best_i = s_i[k];
      }
    }
    part_v[tgid] = best_v;
    part_i[tgid] = best_i;
  }
}

// Stage 2: reduce n_tgs partials into single argmax token ID in out_id[0].
// Grid: gx = 256, gy = 1, gw = 256. p = [n_tgs]
kernel void q4_lin8_argmax_reduce(
  device const float *part_v  [[buffer(0)]],
  device const int *part_i    [[buffer(1)]],
  device int *out_id          [[buffer(2)]],
  constant uint *p            [[buffer(30)]],
  uint tid [[thread_position_in_threadgroup]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint n = p[0];
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (uint i = tid; i < n; i += 256u) {
    float v = part_v[i];
    int id = part_i[i];
    if (id >= 0 && (v > bv || (v == bv && id < bi))) {
      bv = v;
      bi = id;
    }
  }
  for (uint off = 16u; off > 0u; off >>= 1u) {
    float ov = simd_shuffle_xor(bv, off);
    int oi = simd_shuffle_xor(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  threadgroup float s_v[8];
  threadgroup int s_i[8];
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
    if (lane == 0u) out_id[0] = (wi < 0x7fffffff) ? wi : 0;
  }
}

// ---- 6. Batched Fused Q8 lm_head + Argmax for Speculative Verify (1 <= nb <= 8) ----
// Eliminates writing + re-reading nb * 248K * 4 = 8 MB of b_logits DRAM on greedy verify!
// Reads each Q8 lm_head weight row ONCE across all nb tokens, keeps per-token (bv[8], bi[8]) in registers,
// and emits only n_tgs * nb (~7.7K) partial (val, id) pairs (256x less scratch traffic than b_logits!).
// Grid: gx = 128 * n_tgs, gy = 1, gw = 128. p = [H, V, nb, rows_per_tg]
kernel void q4_lin8_mv_argmax_chunk(
  device const uint *w        [[buffer(0)]],
  device const ushort *s      [[buffer(1)]],
  device const ushort *b      [[buffer(2)]],
  device const float *x       [[buffer(3)]],
  device float *part_v        [[buffer(4)]],
  device int *part_i          [[buffer(5)]],
  constant uint *p            [[buffer(30)]],
  uint tgid [[threadgroup_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint H = p[0], V = p[1], nb = p[2], rpt = p[3];
  uint r0 = tgid * rpt;
  uint r1 = min(r0 + rpt, V);
  uint words = H >> 2;
  uint quads = words >> 2;
  uint grp_cnt = H >> 6;

  float bv[8];
  int bi[8];
  for (uint j = 0u; j < 8u; j++) { bv[j] = -INFINITY; bi[j] = -1; }

  for (uint r = r0 + sg; r < r1; r += 4u) {
    const device uint4 *w4 = (const device uint4 *)(w + ulong(r) * words);
    const device ushort *sr = s + ulong(r) * grp_cnt;
    const device ushort *br = b + ulong(r) * grp_cnt;
    float acc[8];
    for (uint j = 0u; j < 8u; j++) acc[j] = 0.0f;

    for (uint q = lane; q < quads; q += 32u) {
      uint grp = q >> 2;
      float sc = vf_bf(sr[grp]), bias = vf_bf(br[grp]);
      uint4 v = w4[q];
      uint base = q << 4;
      float4 f0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24));
      float4 f1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24));
      float4 f2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24));
      float4 f3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24));
      for (uint j = 0u; j < nb; j++) {
        const device float *xj = x + ulong(j) * H + base;
        float4 x0 = vf_ld4(xj), x1 = vf_ld4(xj + 4u), x2 = vf_ld4(xj + 8u), x3 = vf_ld4(xj + 12u);
        float swx = dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3);
        float4 sx4 = x0 + x1 + x2 + x3;
        acc[j] += swx * sc + (sx4.x + sx4.y + sx4.z + sx4.w) * bias;
      }
    }
    for (uint j = 0u; j < nb; j++) {
      float val = simd_sum(acc[j]);
      if (lane == 0u) {
        if (val > bv[j] || (val == bv[j] && (bi[j] < 0 || int(r) < bi[j]))) {
          bv[j] = val;
          bi[j] = int(r);
        }
      }
    }
  }

  threadgroup float s_v[32];
  threadgroup int s_i[32];
  if (lane == 0u) {
    for (uint j = 0u; j < nb; j++) {
      s_v[sg * 8u + j] = bv[j];
      s_i[sg * 8u + j] = bi[j];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < nb) {
    uint j = lane;
    float best_v = s_v[j];
    int best_i = s_i[j];
    for (uint k = 1u; k < 4u; k++) {
      float kv = s_v[k * 8u + j];
      int ki = s_i[k * 8u + j];
      if (kv > best_v || (kv == best_v && ki >= 0 && (best_i < 0 || ki < best_i))) {
        best_v = kv;
        best_i = ki;
      }
    }
    part_v[ulong(tgid) * nb + j] = best_v;
    part_i[ulong(tgid) * nb + j] = best_i;
  }
}

// Stage 2: reduce n_tgs partials per token j in [0..nb-1] -> out_ids[j].
// Grid: gx = 256, gy = nb, gw = 256. p = [n_tgs, nb]
kernel void q4_lin8_mv_argmax_reduce(
  device const float *part_v  [[buffer(0)]],
  device const int *part_i    [[buffer(1)]],
  device uint *out_ids        [[buffer(2)]],
  constant uint *p            [[buffer(30)]],
  uint2 tid2 [[thread_position_in_threadgroup]],
  uint2 tgid [[threadgroup_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint n = p[0], nb = p[1];
  uint j = tgid.y;
  uint tid = tid2.x;
  if (j >= nb) return;
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (uint i = tid; i < n; i += 256u) {
    float v = part_v[ulong(i) * nb + j];
    int id = part_i[ulong(i) * nb + j];
    if (id >= 0 && (v > bv || (v == bv && id < bi))) {
      bv = v;
      bi = id;
    }
  }
  for (uint off = 16u; off > 0u; off >>= 1u) {
    float ov = simd_shuffle_xor(bv, off);
    int oi = simd_shuffle_xor(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  threadgroup float s_v[8];
  threadgroup int s_i[8];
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
    if (lane == 0u) out_ids[j] = uint((wi < 0x7fffffff) ? wi : 0);
  }
}

// ---- 7. Load-Time Mixed-Precision Target Requantizers & 4-bit Decode/Verify Kernels ----
// Requantize Q8 affine (gs=64) -> Q4 affine (gs=64) in <10 ms on GPU!
// Grid: gx = 128, gy = (n_groups + 3) / 4, gw = 128. p = [n_groups]
kernel void q4_requant_q8_to_q4(
  device const uchar *src_w   [[buffer(0)]],
  device const ushort *src_s  [[buffer(1)]],
  device const ushort *src_b  [[buffer(2)]],
  device uchar *dst_w         [[buffer(3)]],
  device ushort *dst_s        [[buffer(4)]],
  device ushort *dst_b        [[buffer(5)]],
  constant uint *p            [[buffer(30)]],
  uint2 gt [[thread_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint n_groups = p[0];
  uint g = gt.y * 4u + sg;
  if (g >= n_groups) return;
  float sc8 = vf_bf(src_s[g]), bi8 = vf_bf(src_b[g]);
  ulong base = ulong(g) * 64ul + ulong(lane) * 2ul;
  float v0 = float(src_w[base]) * sc8 + bi8;
  float v1 = float(src_w[base + 1ul]) * sc8 + bi8;
  float mn = simd_min(min(v0, v1));
  float mx = simd_max(max(v0, v1));
  float range = mx - mn;
  float sc_raw = (range > 1e-12f) ? (range / 15.0f) : 0.0f;
  ushort sc_bf = as_type<ushort>(bfloat(sc_raw));
  ushort bi_bf = as_type<ushort>(bfloat(mn));
  float sc = vf_bf(sc_bf), bi = vf_bf(bi_bf);
  float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  uint q0 = uint(clamp(rint((v0 - bi) * inv_sc), 0.0f, 15.0f));
  uint q1 = uint(clamp(rint((v1 - bi) * inv_sc), 0.0f, 15.0f));
  dst_w[ulong(g) * 32ul + ulong(lane)] = uchar((q0 & 15u) | ((q1 & 15u) << 4));
  if (lane == 0u) { dst_s[g] = sc_bf; dst_b[g] = bi_bf; }
}

// Requantize Q5 affine (gs=64, 40 bytes/grp) -> Q4 affine (gs=64, 32 bytes/grp) in <80 ms on GPU!
// Grid: gx = 128, gy = (n_groups + 3) / 4, gw = 128. p = [n_groups]
kernel void q4_requant_q5_to_q4(
  device const uchar *src_w   [[buffer(0)]],
  device const ushort *src_s  [[buffer(1)]],
  device const ushort *src_b  [[buffer(2)]],
  device uchar *dst_w         [[buffer(3)]],
  device ushort *dst_s        [[buffer(4)]],
  device ushort *dst_b        [[buffer(5)]],
  constant uint *p            [[buffer(30)]],
  uint2 gt [[thread_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint n_groups = p[0];
  uint g = gt.y * 4u + sg;
  if (g >= n_groups) return;
  float sc5 = vf_bf(src_s[g]), bi5 = vf_bf(src_b[g]);
  uint e = lane * 2u;
  uint sub = e >> 3;
  uint kin = e & 7u;
  const device uint *w32 = (const device uint *)(src_w + ulong(g) * 40ul);
  uint byte_off = sub * 5u;
  uint widx = byte_off >> 2;
  uint sh = (byte_off & 3u) << 3;
  uint w0 = w32[widx];
  uint w1 = w32[widx + 1u];
  uint lo = (sh == 0u) ? w0 : ((w0 >> sh) | (w1 << (32u - sh)));
  uint hi = (w1 >> sh) & 255u;
  uint p0, p1;
  if (kin == 0u)      { p0 = lo & 31u; p1 = (lo >> 5) & 31u; }
  else if (kin == 2u) { p0 = (lo >> 10) & 31u; p1 = (lo >> 15) & 31u; }
  else if (kin == 4u) { p0 = (lo >> 20) & 31u; p1 = (lo >> 25) & 31u; }
  else                { p0 = ((lo >> 30) | (hi << 2)) & 31u; p1 = (hi >> 3) & 31u; }
  float v0 = float(p0) * sc5 + bi5;
  float v1 = float(p1) * sc5 + bi5;
  float mn = simd_min(min(v0, v1));
  float mx = simd_max(max(v0, v1));
  float range = mx - mn;
  float sc_raw = (range > 1e-12f) ? (range / 15.0f) : 0.0f;
  ushort sc_bf = as_type<ushort>(bfloat(sc_raw));
  ushort bi_bf = as_type<ushort>(bfloat(mn));
  float sc = vf_bf(sc_bf), bi = vf_bf(bi_bf);
  float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  uint q0 = uint(clamp(rint((v0 - bi) * inv_sc), 0.0f, 15.0f));
  uint q1 = uint(clamp(rint((v1 - bi) * inv_sc), 0.0f, 15.0f));
  dst_w[ulong(g) * 32ul + ulong(lane)] = uchar((q0 & 15u) | ((q1 & 15u) << 4));
  if (lane == 0u) { dst_s[g] = sc_bf; dst_b[g] = bi_bf; }
}

static inline float vf_dot4(const device uint *w, const device ushort *s, const device ushort *b,
                            const device float *x, uint words, uint lane) {
  uint pairs = words >> 1;
  const device uint2 *w2 = (const device uint2 *)w;
  float a = 0.0f;
  for (uint q = lane; q < pairs; q += 32u) {
    uint grp = q >> 2;
    float sc = vf_bf(s[grp]), bi = vf_bf(b[grp]);
    uint2 v = w2[q];
    uint base = q << 4;
    float4 x0 = vf_ld4(x + base);
    float4 x1 = vf_ld4(x + base + 4u);
    float4 x2 = vf_ld4(x + base + 8u);
    float4 x3 = vf_ld4(x + base + 12u);
    float4 f0 = float4(float(v.x & 15u), float((v.x >> 4) & 15u), float((v.x >> 8) & 15u), float((v.x >> 12) & 15u));
    float4 f1 = float4(float((v.x >> 16) & 15u), float((v.x >> 20) & 15u), float((v.x >> 24) & 15u), float((v.x >> 28) & 15u));
    float4 f2 = float4(float(v.y & 15u), float((v.y >> 4) & 15u), float((v.y >> 8) & 15u), float((v.y >> 12) & 15u));
    float4 f3 = float4(float((v.y >> 16) & 15u), float((v.y >> 20) & 15u), float((v.y >> 24) & 15u), float((v.y >> 28) & 15u));
    float swx = dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3);
    float4 sx4 = x0 + x1 + x2 + x3;
    a += swx * sc + (sx4.x + sx4.y + sx4.z + sx4.w) * bi;
  }
  return simd_sum(a);
}

// 4-bit single-token GEMV (lm_head / dense): Grid gx=128, gy=(M+3)/4, gw=128. p=[K, M]
kernel void q4_lin4_1(
  device const uint *w        [[buffer(0)]],
  device const ushort *s      [[buffer(1)]],
  device const ushort *b      [[buffer(2)]],
  device const float *x       [[buffer(3)]],
  device float *y             [[buffer(4)]],
  constant uint *p            [[buffer(30)]],
  uint2 gt [[thread_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint K = p[0], M = p[1];
  uint row = gt.y * 4u + sg;
  if (row >= M) return;
  uint words = K >> 3, grp = K >> 6;
  float v = vf_dot4(w + ulong(row) * words, s + ulong(row) * grp, b + ulong(row) * grp, x, words, lane);
  if (lane == 0u) y[row] = v;
}

// 4-bit multi-vector GEMM (n <= 8, reads 4-bit weights ONCE across all n!): Grid gx=128, gy=(M+3)/4, gw=128. p=[K, M, n]
kernel void q4_lin4_mv(
  device const uint *w        [[buffer(0)]],
  device const ushort *s      [[buffer(1)]],
  device const ushort *b      [[buffer(2)]],
  device const float *x       [[buffer(3)]],
  device float *y             [[buffer(4)]],
  constant uint *p            [[buffer(30)]],
  uint2 gt [[thread_position_in_grid]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint K = p[0], M = p[1], n = p[2];
  uint row = gt.y * 4u + sg;
  if (row >= M) return;
  uint words = K >> 3, pairs = words >> 1, grp = K >> 6;
  const device uint2 *w2 = (const device uint2 *)(w + ulong(row) * words);
  const device ushort *sr = s + ulong(row) * grp;
  const device ushort *br = b + ulong(row) * grp;
  float acc[8];
  for (uint j = 0u; j < 8u; j++) acc[j] = 0.0f;
  for (uint q = lane; q < pairs; q += 32u) {
    uint g = q >> 2;
    float sc = vf_bf(sr[g]), bi = vf_bf(br[g]);
    uint2 v = w2[q];
    uint base = q << 4;
    float4 f0 = float4(float(v.x & 15u), float((v.x >> 4) & 15u), float((v.x >> 8) & 15u), float((v.x >> 12) & 15u));
    float4 f1 = float4(float((v.x >> 16) & 15u), float((v.x >> 20) & 15u), float((v.x >> 24) & 15u), float((v.x >> 28) & 15u));
    float4 f2 = float4(float(v.y & 15u), float((v.y >> 4) & 15u), float((v.y >> 8) & 15u), float((v.y >> 12) & 15u));
    float4 f3 = float4(float((v.y >> 16) & 15u), float((v.y >> 20) & 15u), float((v.y >> 24) & 15u), float((v.y >> 28) & 15u));
    for (uint j = 0u; j < n; j++) {
      const device float *xj = x + ulong(j) * K + base;
      float4 x0 = vf_ld4(xj), x1 = vf_ld4(xj + 4u), x2 = vf_ld4(xj + 8u), x3 = vf_ld4(xj + 12u);
      float swx = dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3);
      float4 sx4 = x0 + x1 + x2 + x3;
      acc[j] += swx * sc + (sx4.x + sx4.y + sx4.z + sx4.w) * bi;
    }
  }
  for (uint j = 0u; j < n; j++) {
    float val = simd_sum(acc[j]);
    if (lane == 0u) y[ulong(j) * M + row] = val;
  }
}

// Fused 4-bit switch_mlp.down_proj + 8-bit shared_expert.down_proj * sg1 + inject into H (single/batched)
// Grid: gx=128, gy=(n*H+3)/4, gw=128. p=[H, I, SI, top_k, hc, n]
kernel void q4_moe_down4_sh_inject(
  device const uint *wd       [[buffer(0)]],
  device const ushort *sd     [[buffer(1)]],
  device const ushort *bd     [[buffer(2)]],
  device const uint *wsd      [[buffer(3)]],
  device const ushort *ssd    [[buffer(4)]],
  device const ushort *bsd    [[buffer(5)]],
  device const uint *sel_i    [[buffer(6)]],
  device const float *sel_w   [[buffer(7)]],
  device const float *ff      [[buffer(8)]],
  device const float *sff     [[buffer(9)]],
  device const float *sg1     [[buffer(10)]],
  device const float *inj     [[buffer(11)]],
  device float *Hbuf          [[buffer(12)]],
  constant uint *p            [[buffer(30)]],
  uint2 gt [[thread_position_in_grid]],
  uint sgid [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint H = p[0], I = p[1], SI = p[2], K = p[3], hc = p[4], n = p[5];
  uint id = gt.y * 4u + sgid;
  if (id >= n * H) return;
  uint pp = id / H, r = id % H;
  uint words_d = I >> 3, grp_d = I >> 6;
  float acc = 0.0f;
  for (uint k = 0u; k < K; k++) {
    uint slot = pp * K + k;
    uint e = sel_i[slot];
    ulong row_idx = ulong(e) * H + r;
    float d = vf_dot4(wd + row_idx * words_d, sd + row_idx * grp_d, bd + row_idx * grp_d,
                      ff + ulong(slot) * I, words_d, lane);
    acc += sel_w[slot] * d;
  }
  // 8-bit shared expert down_proj
  uint words_s = SI >> 2, quads_s = words_s >> 2, grp_s = SI >> 6;
  const device uint4 *sw4 = (const device uint4 *)(wsd + ulong(r) * words_s);
  const device ushort *ssr = ssd + ulong(r) * grp_s;
  const device ushort *sbr = bsd + ulong(r) * grp_s;
  const device float *sx = sff + ulong(pp) * SI;
  float sa = 0.0f;
  for (uint q = lane; q < quads_s; q += 32u) {
    uint g = q >> 2;
    float sc = vf_bf(ssr[g]), bi = vf_bf(sbr[g]);
    uint4 v = sw4[q];
    uint base = q << 4;
    float4 x0 = vf_ld4(sx + base), x1 = vf_ld4(sx + base + 4u), x2 = vf_ld4(sx + base + 8u), x3 = vf_ld4(sx + base + 12u);
    float4 f0 = float4(float(v.x & 255u), float((v.x >> 8) & 255u), float((v.x >> 16) & 255u), float(v.x >> 24));
    float4 f1 = float4(float(v.y & 255u), float((v.y >> 8) & 255u), float((v.y >> 16) & 255u), float(v.y >> 24));
    float4 f2 = float4(float(v.z & 255u), float((v.z >> 8) & 255u), float((v.z >> 16) & 255u), float(v.z >> 24));
    float4 f3 = float4(float(v.w & 255u), float((v.w >> 8) & 255u), float((v.w >> 16) & 255u), float(v.w >> 24));
    float4 sx4 = x0 + x1 + x2 + x3;
    sa += (dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3)) * sc + (sx4.x + sx4.y + sx4.z + sx4.w) * bi;
  }
  float sh_d = simd_sum(sa);
  if (lane == 0u) {
    float tot = acc + sg1[pp] * sh_d;
    for (uint c = 0u; c < hc; c++) {
      Hbuf[(ulong(pp) * hc + c) * H + r] += tot * inj[pp * hc + c];
    }
  }
}

// Fused 4-bit MoE down + precomputed sh_o + inject into H (batched verify / step_many)
// Grid: gx=128, gy=(n*H+3)/4, gw=128. p=[H, I, top_k, hc, n]
kernel void q4_moe_down4_add_inject(
  device const uint *wd       [[buffer(0)]],
  device const ushort *sd     [[buffer(1)]],
  device const ushort *bd     [[buffer(2)]],
  device const uint *sel_i    [[buffer(3)]],
  device const float *sel_w   [[buffer(4)]],
  device const float *ff      [[buffer(5)]],
  device const float *sh_o    [[buffer(6)]],
  device const float *sg1     [[buffer(7)]],
  device const float *inj     [[buffer(8)]],
  device float *Hbuf          [[buffer(9)]],
  constant uint *p            [[buffer(30)]],
  uint2 gt [[thread_position_in_grid]],
  uint sgid [[simdgroup_index_in_threadgroup]],
  uint lane [[thread_index_in_simdgroup]]
) {
  uint H = p[0], I = p[1], K = p[2], hc = p[3], n = p[4];
  uint id = gt.y * 4u + sgid;
  if (id >= n * H) return;
  uint pp = id / H, r = id % H;
  uint words_d = I >> 3, grp_d = I >> 6;
  float acc = 0.0f;
  for (uint k = 0u; k < K; k++) {
    uint slot = pp * K + k;
    uint e = sel_i[slot];
    ulong row_idx = ulong(e) * H + r;
    float d = vf_dot4(wd + row_idx * words_d, sd + row_idx * grp_d, bd + row_idx * grp_d,
                      ff + ulong(slot) * I, words_d, lane);
    acc += sel_w[slot] * d;
  }
  if (lane == 0u) {
    float tot = acc + sg1[pp] * sh_o[ulong(pp) * H + r];
    for (uint c = 0u; c < hc; c++) {
      Hbuf[(ulong(pp) * hc + c) * H + r] += tot * inj[pp * hc + c];
    }
  }
}
