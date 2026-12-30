// Metal 4.0 Cooperative-Tensor NAX matmul2d kernels for Mistral 5 Nano (NemoChonk-Nano-95B-A7B):
//   - Register-dequantizing Q8 affine (gs=64, FP16 s/b) matmul2d for T <= 4 verify (`m5_lin8_nax4`)
//   - Fused Q/K/V/Gate register-dequantizing Q8 NAX matmul2d for T <= 4 verify (`m5_qkvg_nax4`)
// Zero b_wh DRAM write, zero FP32->FP16 input conversion!
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Register-dequantizing Q8 affine (gs=64, FP16 s/b) NAX matmul2d for n_tok <= T1.
// Grid: gx = 256 * (N / 32), gy = 1, tg = 256 (8 split-K simdgroups). p: [n_tok, N, K]
template <int T0, int T1>
kernel void m5_lin8_nax_t(device const float *a [[buffer(0)]],
                          device const uchar *w [[buffer(1)]],
                          device const half *s [[buffer(2)]],
                          device const half *b [[buffer(3)]],
                          device float *c [[buffer(4)]],
                          constant uint *p [[buffer(30)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          uint lid [[thread_index_in_threadgroup]],
                          uint part [[simdgroup_index_in_threadgroup]],
                          uint ln [[thread_index_in_simdgroup]]) {
  threadgroup float tp[8 * T0];
  threadgroup float ta[8 * T1 * 32];
  threadgroup float *tA = ta + part * T1 * 32;
  uint n_tok = p[0], N = p[1], K = p[2];
  uint row0 = tg.x * 32u, ty = tg.y;
  uint ngrp = K >> 6;
  uint kper = ((ngrp + 7u) / 8u) * 64u;
  uint k0 = part * kper;
  uint k1 = min(K, k0 + kper);

  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> AT(tA, dextents<int32_t, 2>(32, T1));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> T(tp + part * T0, dextents<int32_t, 2>(32, T1));
  constexpr auto desc = matmul2d_descriptor(T1, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto mT = T.slice(0, 0);
  auto mA = AT.slice(0, 0);
  auto wB = op.template get_right_input_cooperative_tensor<float, float, float>();
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(mA)>, decltype(wB), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }
  auto ct2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(mA)>, decltype(wB), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < ct2.get_capacity(); ++i) { if (ct2.is_valid_element(i)) ct2[i] = 0.0f; }

  uint c0 = uint(wB.get_multidimensional_index(uint16_t(0))[0]);
  uint c1 = uint(wB.get_multidimensional_index(uint16_t(8))[0]);
  uint c2 = uint(wB.get_multidimensional_index(uint16_t(16))[0]);
  uint c3 = uint(wB.get_multidimensional_index(uint16_t(24))[0]);
  uint rw[8];
  #pragma clang loop unroll(full)
  for (uint16_t e = 0; e < 8; ++e) rw[e] = row0 + uint(wB.get_multidimensional_index(e)[1]);

  for (uint kk = k0; kk < k1; kk += 64u) {
    float sc[8], bi[8];
    uint g_off = kk >> 6;
    #pragma clang loop unroll(full)
    for (uint e = 0; e < 8; ++e) {
      ulong grp = ulong(rw[e]) * ngrp + g_off;
      sc[e] = float(s[grp]);
      bi[e] = float(b[grp]);
    }
    #pragma clang loop unroll(full)
    for (uint h = 0; h < 64u; h += 32u) {
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < T1; ++r) {
        uint pos = ty * T1 + r;
        tA[r * 32u + ln] = (pos < n_tok) ? a[ulong(pos) * K + kk + h + ln] : 0.0f;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for (uint e = 0; e < 8; ++e) {
        const device uchar *wr = w + ulong(rw[e]) * K + (kk + h);
        wB[e]      = float(wr[c0]) * sc[e] + bi[e];
        wB[8 + e]  = float(wr[c1]) * sc[e] + bi[e];
        wB[16 + e] = float(wr[c2]) * sc[e] + bi[e];
        wB[24 + e] = float(wr[c3]) * sc[e] + bi[e];
      }
      if (h == 0u) op.run(mA, wB, ct); else op.run(mA, wB, ct2);
    }
  }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] += ct2[i]; }
  ct.store(mT);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint o = lid; o < T0; o += 256u) {
    float acc = 0.0f;
    for (uint q = 0u; q < 8u; ++q) acc += tp[q * T0 + o];
    uint pos = ty * T1 + (o >> 5);
    if (pos < n_tok) c[ulong(pos) * N + row0 + (o & 31u)] = acc;
  }
}

template [[host_name("m5_lin8_nax4")]] kernel void m5_lin8_nax_t<256, 8>(
    device const float *a [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device const half *s [[buffer(2)]], device const half *b [[buffer(3)]],
    device float *c [[buffer(4)]], constant uint *p [[buffer(30)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
    uint part [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]);

// Fused Q/K/V/Gate register-dequantizing Q8 NAX matmul2d for n_tok <= 8 (ReadOnly buffer(0)!).
// Grid: gx = 256 * ((qd + kd + vd + od) / 32), gy = 1, tg = 256. p: [K, qd, kd, vd, od, n_tok]
kernel void m5_qkvg_nax4(device const float *a [[buffer(0)]],
                         device const uchar *wq [[buffer(1)]], device const half *sq [[buffer(2)]], device const half *bq [[buffer(3)]],
                         device const uchar *wk [[buffer(4)]], device const half *sk [[buffer(5)]], device const half *bk [[buffer(6)]],
                         device const uchar *wv [[buffer(7)]], device const half *sv [[buffer(8)]], device const half *bv [[buffer(9)]],
                         device const uchar *wg [[buffer(10)]], device const half *sg_ [[buffer(11)]], device const half *bg [[buffer(12)]],
                         device float *oq [[buffer(13)]], device float *ok [[buffer(14)]],
                         device float *ov [[buffer(15)]], device float *og [[buffer(16)]],
                         constant uint *p [[buffer(30)]],
                         uint3 tg [[threadgroup_position_in_grid]],
                         uint lid [[thread_index_in_threadgroup]],
                         uint part [[simdgroup_index_in_threadgroup]],
                         uint ln [[thread_index_in_simdgroup]]) {
  constexpr int T0 = 256, T1 = 8;
  threadgroup float tp[8 * T0];
  threadgroup float ta[8 * T1 * 32];
  threadgroup float *tA = ta + part * T1 * 32;
  uint K = p[0], qd = p[1], kd = p[2], vd = p[3], od = p[4], n_tok = p[5];
  uint gr0 = tg.x * 32u;
  const device uchar *w; const device half *s; const device half *b; device float *out;
  uint row0, N;
  if (gr0 < qd) { w = wq; s = sq; b = bq; out = oq; row0 = gr0; N = qd; }
  else if (gr0 < qd + kd) { w = wk; s = sk; b = bk; out = ok; row0 = gr0 - qd; N = kd; }
  else if (gr0 < qd + kd + vd) { w = wv; s = sv; b = bv; out = ov; row0 = gr0 - qd - kd; N = vd; }
  else { w = wg; s = sg_; b = bg; out = og; row0 = gr0 - qd - kd - vd; N = od; }

  uint ngrp = K >> 6;
  uint kper = ((ngrp + 7u) / 8u) * 64u;
  uint k0 = part * kper;
  uint k1 = min(K, k0 + kper);

  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> AT(tA, dextents<int32_t, 2>(32, T1));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> T(tp + part * T0, dextents<int32_t, 2>(32, T1));
  constexpr auto desc = matmul2d_descriptor(T1, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto mT = T.slice(0, 0);
  auto mA = AT.slice(0, 0);
  auto wB = op.template get_right_input_cooperative_tensor<float, float, float>();
  auto ct = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(mA)>, decltype(wB), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] = 0.0f; }
  auto ct2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(mA)>, decltype(wB), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < ct2.get_capacity(); ++i) { if (ct2.is_valid_element(i)) ct2[i] = 0.0f; }

  uint c0 = uint(wB.get_multidimensional_index(uint16_t(0))[0]);
  uint c1 = uint(wB.get_multidimensional_index(uint16_t(8))[0]);
  uint c2 = uint(wB.get_multidimensional_index(uint16_t(16))[0]);
  uint c3 = uint(wB.get_multidimensional_index(uint16_t(24))[0]);
  uint rw[8];
  #pragma clang loop unroll(full)
  for (uint16_t e = 0; e < 8; ++e) rw[e] = row0 + uint(wB.get_multidimensional_index(e)[1]);

  for (uint kk = k0; kk < k1; kk += 64u) {
    float sc[8], bi[8];
    uint g_off = kk >> 6;
    #pragma clang loop unroll(full)
    for (uint e = 0; e < 8; ++e) {
      ulong grp = ulong(rw[e]) * ngrp + g_off;
      sc[e] = float(s[grp]);
      bi[e] = float(b[grp]);
    }
    #pragma clang loop unroll(full)
    for (uint h = 0; h < 64u; h += 32u) {
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < T1; ++r) {
        tA[r * 32u + ln] = (r < n_tok) ? a[ulong(r) * K + kk + h + ln] : 0.0f;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for (uint e = 0; e < 8; ++e) {
        const device uchar *wr = w + ulong(rw[e]) * K + (kk + h);
        wB[e]      = float(wr[c0]) * sc[e] + bi[e];
        wB[8 + e]  = float(wr[c1]) * sc[e] + bi[e];
        wB[16 + e] = float(wr[c2]) * sc[e] + bi[e];
        wB[24 + e] = float(wr[c3]) * sc[e] + bi[e];
      }
      if (h == 0u) op.run(mA, wB, ct); else op.run(mA, wB, ct2);
    }
  }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < ct.get_capacity(); ++i) { if (ct.is_valid_element(i)) ct[i] += ct2[i]; }
  ct.store(mT);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint o = lid; o < T0; o += 256u) {
    float acc = 0.0f;
    for (uint q = 0u; q < 8u; ++q) acc += tp[q * T0 + o];
    uint pos = o >> 5;
    if (pos < n_tok) out[ulong(pos) * N + row0 + (o & 31u)] = acc;
  }
}

// Shared-KV Multi-Query (n_kv=1, n_heads=16, hd=256) Metal 4 NAX FlashAttention for verify (n_tok=2..8).
// Packs 2 tokens * 16 heads = 32 query rows per TG, streaming k16/v16 ONCE per 32 heads (16x-32x less KV BW!).
// Grid: gx = 128, gy = (n_tok + 1) / 2, tg = 128 (4 simdgroups). p: [n_tok, p0, scale_bits]
kernel void m5_dsa_nax_verify(device const float *q [[buffer(0)]],
                              device half *k16 [[buffer(1)]],
                              device half *v16 [[buffer(2)]],
                              device float *out [[buffer(3)]],
                              constant uint *p [[buffer(30)]],
                              uint3 tg [[threadgroup_position_in_grid]],
                              uint lid [[thread_index_in_threadgroup]]) {
  constexpr uint NH = 16u;
  constexpr uint HD = 256u;
  uint n_tok = p[0], p0 = p[1];
  float scale = as_type<float>(p[2]);
  uint t_start = tg.y * 2u;
  uint nt = min(2u, n_tok - t_start);
  uint rows = nt * NH;
  uint tot_k = p0 + t_start + nt;
  uint rounds = (tot_k + 127u) >> 7;

  threadgroup half qt[32u * HD];
  threadgroup half st[32u * 128u];
  threadgroup float pmx[128u];
  threadgroup float psm[128u];
  threadgroup float fac[32u];

  // Load up to 32 pre-scaled FP32 Q rows into threadgroup FP16 tile
  for (uint i = lid; i < 32u * HD; i += 128u) {
    uint r = i >> 8;
    uint d = i & 255u;
    if (r < rows) {
      uint tok = t_start + (r >> 4);
      uint h = r & 15u;
      qt[i] = half(q[(ulong(tok) * NH + h) * HD + d] * scale);
    } else {
      qt[i] = half(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> Q(qt, dextents<int32_t, 2>(HD, 32));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> S(st, dextents<int32_t, 2>(128, 32));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> V0(v16, dextents<int32_t, 2>(HD, 128));
  constexpr auto d1 = matmul2d_descriptor(32, 128, HD, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d2 = matmul2d_descriptor(32, 128, 128, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d1, execution_simdgroups<4>> op1;
  matmul2d<d2, execution_simdgroups<4>> op2;
  auto o0 = op2.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(S)>, metal::remove_addrspace_t<decltype(V0)>, float>();
  auto o1 = op2.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(S)>, metal::remove_addrspace_t<decltype(V0)>, float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
    if (o0.is_valid_element(i)) o0[i] = 0.0f;
    if (o1.is_valid_element(i)) o1[i] = 0.0f;
  }

  uint row = lid & 31u;
  uint c0 = (lid >> 5) * 32u;
  bool live = (row < rows);
  uint row_pos = p0 + t_start + (row >> 4);
  float mx = -INFINITY, sm = 0.0f;
  threadgroup half *mine = st + row * 128u + c0;
  const float4 lane4 = float4(0.0f, 1.0f, 2.0f, 3.0f);

  for (uint kt = 0u; kt < rounds; ++kt) {
    uint k0_off = kt * 128u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> K(k16 + ulong(k0_off) * HD, dextents<int32_t, 2>(HD, 128));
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
    }
    mx = nm;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
      if (o0.is_valid_element(i)) o0[i] *= fac[o0.get_multidimensional_index(i)[1]];
      if (o1.is_valid_element(i)) o1[i] *= fac[o1.get_multidimensional_index(i)[1]];
    }
    tensor<device half, dextents<int32_t, 2>, tensor_inline> VL(v16 + ulong(k0_off) * HD, dextents<int32_t, 2>(HD, 128));
    auto VL1 = VL.slice(128, 0);
    op2.run(S, VL, o0);
    op2.run(S, VL1, o1);
  }

  // Store normalized output directly into out[(tok * 16 + h) * 256 + d]
  if (lid < 32u) fac[lid] = (live && sm > 0.0f) ? (1.0f / sm) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
    if (o0.is_valid_element(i)) {
      auto idx = o0.get_multidimensional_index(i);
      uint r = idx[1], d = idx[0];
      if (r < rows) {
        uint tok = t_start + (r >> 4);
        uint h = r & 15u;
        out[(ulong(tok) * NH + h) * HD + d] = o0[i] * fac[r];
      }
    }
    if (o1.is_valid_element(i)) {
      auto idx = o1.get_multidimensional_index(i);
      uint r = idx[1], d = idx[0] + 128u;
      if (r < rows) {
        uint tok = t_start + (r >> 4);
        uint h = r & 15u;
        out[(ulong(tok) * NH + h) * HD + d] = o1[i] * fac[r];
      }
    }
  }
}
