// mistral5.metal: native Apple Silicon Metal kernels for Mistral 5 Nano
// (NemoChonk-Nano-95B-A7B-Preview-MLX-4bit):
//   - 3-stream WideResidual (wide_read_norm, wide_write)
//   - 8-bit affine (group_size=64, FP16 scales/biases) embedding, matvec, and FP16 dequant
//   - GDP linear attention (causal conv1d k=4 + SiLU, register-resident nh=3 Householder SSM, RMSNormGated)
//   - NoPE DSA MQA attention (n_kv=1, hd=256, FP16 KV cache)
//   - Clamped squared-ReLU, top-10 sigmoid router, and OCP MXFP4 (group_size=32, E8M0) Latent MoE
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

static inline float m5_bf(ushort h) { return as_type<float>(uint(h) << 16); }

constant float M5_FP4_LUT[16] = {
  0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
 -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};
static inline float m5_fp4(uint c) {
  return M5_FP4_LUT[c & 15u];
}

// OCP MXFP4 E8M0 scale: unsigned 8-bit exponent with bias 127 -> 2^(s - 127).
static inline float m5_e8m0(uchar s) {
  return s == 0u ? as_type<float>(0x00400000u) : as_type<float>(uint(s) << 23);
}

static inline float m5_silu(float x) {
  return x / (1.0f + exp(-x));
}

static inline float m5_softplus(float x) {
  return x > 20.0f ? x : log(1.0f + exp(x));
}

static inline float m5_clamped_relu2_val(float x, float clamp_scale) {
  float c = clamp_scale * tanh(x / clamp_scale);
  float r = c > 0.0f ? c : 0.0f;
  return r * r;
}

// 8-bit affine (F16 scales/biases, gs=64) embedding -> replicated into S=3 residual streams.
// p: D, n_tok, S
kernel void m5_emb8_f16(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                        device const half *b [[buffer(2)]], device const uint *ids [[buffer(3)]],
                        device float *streams [[buffer(4)]], constant uint *p [[buffer(30)]],
                        uint t [[thread_position_in_grid]]) {
  uint D = p[0], n_tok = p[1], S = p[2];
  if (t >= n_tok * D) return;
  uint tok_i = t / D, col = t % D;
  uint row = ids[tok_i];
  uint gs_n = D >> 6;
  uint g = col >> 6;
  float val = float(w[ulong(row) * D + col]) * float(s[ulong(row) * gs_n + g]) + float(b[ulong(row) * gs_n + g]);
  for (uint st = 0; st < S; st++) {
    streams[(tok_i * S + st) * D + col] = val;
  }
}

// WideResidual read + RMSNorm: 128 threads per token (gt.y = token index).
// streams: [T, S, D], read_logit: BF16 [S], norm_w: BF16 [D], out: [T, D]
// p: D, S, eps_bits
kernel void m5_wide_read_norm(device const float *streams [[buffer(0)]],
                              device const ushort *read_logit [[buffer(1)]],
                              device const ushort *norm_w [[buffer(2)]],
                              device float *out [[buffer(3)]],
                              constant uint *p [[buffer(30)]],
                              uint2 gt [[thread_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh[4];
  uint D = p[0], S = p[1];
  float eps = as_type<float>(p[2]);
  uint tok = gt.y;
  float f0 = 1.0f / (1.0f + exp(-m5_bf(read_logit[0])));
  float f1 = S > 1u ? 1.0f / (1.0f + exp(-m5_bf(read_logit[1]))) : 0.0f;
  float f2 = S > 2u ? 1.0f / (1.0f + exp(-m5_bf(read_logit[2]))) : 0.0f;
  const device float *base = streams + ulong(tok) * S * D;
  device float *dst = out + ulong(tok) * D;
  float ss = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float v = base[i] * f0 + (S > 1u ? base[D + i] * f1 : 0.0f) + (S > 2u ? base[2u * D + i] * f2 : 0.0f);
    dst[i] = v;
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (li == 0u) sh[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = sh[0] + sh[1] + sh[2] + sh[3];
  float inv = rsqrt(tot / float(D) + eps);
  for (uint i = tid; i < D; i += 128u) {
    dst[i] = dst[i] * inv * m5_bf(norm_w[i]);
  }
}

// WideResidual write: streams[t, s, i] = streams[t, s, i] * ret[s] + upd[t, i] * w[s]
// p: D, S, n_tok, max_forget_bits
kernel void m5_wide_write(device float *streams [[buffer(0)]], device const float *upd [[buffer(1)]],
                          device const ushort *write_logit [[buffer(2)]],
                          device const ushort *ret_logit [[buffer(3)]],
                          constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint D = p[0], S = p[1], n_tok = p[2];
  if (t >= n_tok * D) return;
  float max_f = as_type<float>(p[3]);
  uint tok = t / D, col = t % D;
  float u = upd[ulong(tok) * D + col];
  device float *base = streams + ulong(tok) * S * D + col;
  for (uint s = 0; s < S; s++) {
    float w = 2.0f / (1.0f + exp(-m5_bf(write_logit[s])));
    float ret = 1.0f - max_f / (1.0f + exp(m5_bf(ret_logit[s])));
    base[s * D] = base[s * D] * ret + u * w;
  }
}

// Fused WideResidual dual read + RMSNorm for 28 MoE layers (reads streams ONCE for both b_x and b_sc).
// p: D, S, eps_bits
kernel void m5_wide_read_norm2(device const float *streams [[buffer(0)]],
                               device const ushort *rl1 [[buffer(1)]],
                               device const ushort *nw1 [[buffer(2)]],
                               device float *out1 [[buffer(3)]],
                               device const ushort *rl2 [[buffer(4)]],
                               device const ushort *nw2 [[buffer(5)]],
                               device float *out2 [[buffer(6)]],
                               constant uint *p [[buffer(30)]],
                               uint2 gt [[thread_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh1[4];
  threadgroup float sh2[4];
  uint D = p[0], S = p[1];
  float eps = as_type<float>(p[2]);
  uint tok = gt.y;
  float f0 = 1.0f / (1.0f + exp(-m5_bf(rl1[0])));
  float f1 = S > 1u ? 1.0f / (1.0f + exp(-m5_bf(rl1[1]))) : 0.0f;
  float f2 = S > 2u ? 1.0f / (1.0f + exp(-m5_bf(rl1[2]))) : 0.0f;
  float g0 = 1.0f / (1.0f + exp(-m5_bf(rl2[0])));
  float g1 = S > 1u ? 1.0f / (1.0f + exp(-m5_bf(rl2[1]))) : 0.0f;
  float g2 = S > 2u ? 1.0f / (1.0f + exp(-m5_bf(rl2[2]))) : 0.0f;
  const device float *base = streams + ulong(tok) * S * D;
  device float *dst1 = out1 + ulong(tok) * D;
  device float *dst2 = out2 + ulong(tok) * D;
  float ss1 = 0.0f, ss2 = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float s0 = base[i];
    float s1 = S > 1u ? base[D + i] : 0.0f;
    float s2 = S > 2u ? base[2u * D + i] : 0.0f;
    float v1 = s0 * f0 + s1 * f1 + s2 * f2;
    float v2 = s0 * g0 + s1 * g1 + s2 * g2;
    dst1[i] = v1; dst2[i] = v2;
    ss1 += v1 * v1; ss2 += v2 * v2;
  }
  ss1 = simd_sum(ss1); ss2 = simd_sum(ss2);
  if (li == 0u) { sh1[sg] = ss1; sh2[sg] = ss2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv1 = rsqrt((sh1[0] + sh1[1] + sh1[2] + sh1[3]) / float(D) + eps);
  float inv2 = rsqrt((sh2[0] + sh2[1] + sh2[2] + sh2[3]) / float(D) + eps);
  for (uint i = tid; i < D; i += 128u) {
    dst1[i] = dst1[i] * inv1 * m5_bf(nw1[i]);
    dst2[i] = dst2[i] * inv2 * m5_bf(nw2[i]);
  }
}

// Fused WideResidual write + immediate next sublayer read & RMSNorm (eliminates 32 dispatches + 32 stream reads!).
// p: D, S, eps_bits, max_forget_bits
kernel void m5_wide_write_read_norm(device float *streams [[buffer(0)]],
                                    device const float *upd [[buffer(1)]],
                                    device const ushort *write_logit [[buffer(2)]],
                                    device const ushort *ret_logit [[buffer(3)]],
                                    device const ushort *read_logit [[buffer(4)]],
                                    device const ushort *norm_w [[buffer(5)]],
                                    device float *out [[buffer(6)]],
                                    constant uint *p [[buffer(30)]],
                                    uint2 gt [[thread_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh[4];
  uint D = p[0], S = p[1];
  float eps = as_type<float>(p[2]);
  float max_f = as_type<float>(p[3]);
  uint tok = gt.y;
  float w0 = 2.0f / (1.0f + exp(-m5_bf(write_logit[0])));
  float r0 = 1.0f - max_f / (1.0f + exp(m5_bf(ret_logit[0])));
  float f0 = 1.0f / (1.0f + exp(-m5_bf(read_logit[0])));
  float w1 = S > 1u ? 2.0f / (1.0f + exp(-m5_bf(write_logit[1]))) : 0.0f;
  float r1 = S > 1u ? 1.0f - max_f / (1.0f + exp(m5_bf(ret_logit[1]))) : 0.0f;
  float f1 = S > 1u ? 1.0f / (1.0f + exp(-m5_bf(read_logit[1]))) : 0.0f;
  float w2 = S > 2u ? 2.0f / (1.0f + exp(-m5_bf(write_logit[2]))) : 0.0f;
  float r2 = S > 2u ? 1.0f - max_f / (1.0f + exp(m5_bf(ret_logit[2]))) : 0.0f;
  float f2 = S > 2u ? 1.0f / (1.0f + exp(-m5_bf(read_logit[2]))) : 0.0f;
  device float *base = streams + ulong(tok) * S * D;
  const device float *up = upd + ulong(tok) * D;
  device float *dst = out + ulong(tok) * D;
  float ss = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float u = up[i];
    float s0 = base[i] * r0 + u * w0;
    base[i] = s0;
    float v = s0 * f0;
    if (S > 1u) {
      float s1 = base[D + i] * r1 + u * w1;
      base[D + i] = s1;
      v += s1 * f1;
    }
    if (S > 2u) {
      float s2 = base[2u * D + i] * r2 + u * w2;
      base[2u * D + i] = s2;
      v += s2 * f2;
    }
    dst[i] = v;
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (li == 0u) sh[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((sh[0] + sh[1] + sh[2] + sh[3]) / float(D) + eps);
  for (uint i = tid; i < D; i += 128u) {
    dst[i] = dst[i] * inv * m5_bf(norm_w[i]);
  }
}

// Fused (upd + sho) + WideResidual write + immediate next layer single read & RMSNorm.
// p: D, S, eps_bits, max_forget_bits
kernel void m5_wide_write_add_read_norm(device float *streams [[buffer(0)]],
                                        device const float *upd [[buffer(1)]],
                                        device const float *sho [[buffer(2)]],
                                        device const ushort *write_logit [[buffer(3)]],
                                        device const ushort *ret_logit [[buffer(4)]],
                                        device const ushort *read_logit [[buffer(5)]],
                                        device const ushort *norm_w [[buffer(6)]],
                                        device float *out [[buffer(7)]],
                                        constant uint *p [[buffer(30)]],
                                        uint2 gt [[thread_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh[4];
  uint D = p[0], S = p[1];
  float eps = as_type<float>(p[2]);
  float max_f = as_type<float>(p[3]);
  uint tok = gt.y;
  float w0 = 2.0f / (1.0f + exp(-m5_bf(write_logit[0])));
  float r0 = 1.0f - max_f / (1.0f + exp(m5_bf(ret_logit[0])));
  float f0 = 1.0f / (1.0f + exp(-m5_bf(read_logit[0])));
  float w1 = S > 1u ? 2.0f / (1.0f + exp(-m5_bf(write_logit[1]))) : 0.0f;
  float r1 = S > 1u ? 1.0f - max_f / (1.0f + exp(m5_bf(ret_logit[1]))) : 0.0f;
  float f1 = S > 1u ? 1.0f / (1.0f + exp(-m5_bf(read_logit[1]))) : 0.0f;
  float w2 = S > 2u ? 2.0f / (1.0f + exp(-m5_bf(write_logit[2]))) : 0.0f;
  float r2 = S > 2u ? 1.0f - max_f / (1.0f + exp(m5_bf(ret_logit[2]))) : 0.0f;
  float f2 = S > 2u ? 1.0f / (1.0f + exp(-m5_bf(read_logit[2]))) : 0.0f;
  device float *base = streams + ulong(tok) * S * D;
  const device float *up = upd + ulong(tok) * D;
  const device float *sh_in = sho + ulong(tok) * D;
  device float *dst = out + ulong(tok) * D;
  float ss = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float u = up[i] + sh_in[i];
    float s0 = base[i] * r0 + u * w0;
    base[i] = s0;
    float v = s0 * f0;
    if (S > 1u) {
      float s1 = base[D + i] * r1 + u * w1;
      base[D + i] = s1;
      v += s1 * f1;
    }
    if (S > 2u) {
      float s2 = base[2u * D + i] * r2 + u * w2;
      base[2u * D + i] = s2;
      v += s2 * f2;
    }
    dst[i] = v;
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (li == 0u) sh[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((sh[0] + sh[1] + sh[2] + sh[3]) / float(D) + eps);
  for (uint i = tid; i < D; i += 128u) {
    dst[i] = dst[i] * inv * m5_bf(norm_w[i]);
  }
}

// Fused WideResidual write + immediate next MoE layer dual read & RMSNorm (attn + shortcut).
// p: D, S, eps_bits, max_forget_bits
kernel void m5_wide_write_read_norm2(device float *streams [[buffer(0)]],
                                     device const float *upd [[buffer(1)]],
                                     device const ushort *write_logit [[buffer(2)]],
                                     device const ushort *ret_logit [[buffer(3)]],
                                     device const ushort *r1 [[buffer(4)]],
                                     device const ushort *n1 [[buffer(5)]],
                                     device float *o1 [[buffer(6)]],
                                     device const ushort *r2 [[buffer(7)]],
                                     device const ushort *n2 [[buffer(8)]],
                                     device float *o2 [[buffer(9)]],
                                     constant uint *p [[buffer(30)]],
                                     uint2 gt [[thread_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh1[4], sh2[4];
  uint D = p[0], S = p[1];
  float eps = as_type<float>(p[2]);
  float max_f = as_type<float>(p[3]);
  uint tok = gt.y;
  float w0 = 2.0f / (1.0f + exp(-m5_bf(write_logit[0])));
  float rt0 = 1.0f - max_f / (1.0f + exp(m5_bf(ret_logit[0])));
  float a0 = 1.0f / (1.0f + exp(-m5_bf(r1[0])));
  float b0 = 1.0f / (1.0f + exp(-m5_bf(r2[0])));
  float w1 = S > 1u ? 2.0f / (1.0f + exp(-m5_bf(write_logit[1]))) : 0.0f;
  float rt1 = S > 1u ? 1.0f - max_f / (1.0f + exp(m5_bf(ret_logit[1]))) : 0.0f;
  float a1 = S > 1u ? 1.0f / (1.0f + exp(-m5_bf(r1[1]))) : 0.0f;
  float b1 = S > 1u ? 1.0f / (1.0f + exp(-m5_bf(r2[1]))) : 0.0f;
  float w2 = S > 2u ? 2.0f / (1.0f + exp(-m5_bf(write_logit[2]))) : 0.0f;
  float rt2 = S > 2u ? 1.0f - max_f / (1.0f + exp(m5_bf(ret_logit[2]))) : 0.0f;
  float a2 = S > 2u ? 1.0f / (1.0f + exp(-m5_bf(r1[2]))) : 0.0f;
  float b2 = S > 2u ? 1.0f / (1.0f + exp(-m5_bf(r2[2]))) : 0.0f;
  device float *base = streams + ulong(tok) * S * D;
  const device float *up = upd + ulong(tok) * D;
  device float *d1 = o1 + ulong(tok) * D;
  device float *d2 = o2 + ulong(tok) * D;
  float ss1 = 0.0f, ss2 = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float u = up[i];
    float s0 = base[i] * rt0 + u * w0;
    base[i] = s0;
    float s1 = 0.0f;
    if (S > 1u) { s1 = base[D + i] * rt1 + u * w1; base[D + i] = s1; }
    float s2 = 0.0f;
    if (S > 2u) { s2 = base[2u * D + i] * rt2 + u * w2; base[2u * D + i] = s2; }
    float v1 = s0 * a0 + s1 * a1 + s2 * a2;
    float v2 = s0 * b0 + s1 * b1 + s2 * b2;
    d1[i] = v1; d2[i] = v2;
    ss1 += v1 * v1; ss2 += v2 * v2;
  }
  ss1 = simd_sum(ss1); ss2 = simd_sum(ss2);
  if (li == 0u) { sh1[sg] = ss1; sh2[sg] = ss2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv1 = rsqrt((sh1[0] + sh1[1] + sh1[2] + sh1[3]) / float(D) + eps);
  float inv2 = rsqrt((sh2[0] + sh2[1] + sh2[2] + sh2[3]) / float(D) + eps);
  for (uint i = tid; i < D; i += 128u) {
    d1[i] = d1[i] * inv1 * m5_bf(n1[i]);
    d2[i] = d2[i] * inv2 * m5_bf(n2[i]);
  }
}

// Fused (upd + sho) + WideResidual write + immediate next MoE layer dual read & RMSNorm.
// p: D, S, eps_bits, max_forget_bits
kernel void m5_wide_write_add_read_norm2(device float *streams [[buffer(0)]],
                                         device const float *upd [[buffer(1)]],
                                         device const float *sho [[buffer(2)]],
                                         device const ushort *write_logit [[buffer(3)]],
                                         device const ushort *ret_logit [[buffer(4)]],
                                         device const ushort *r1 [[buffer(5)]],
                                         device const ushort *n1 [[buffer(6)]],
                                         device float *o1 [[buffer(7)]],
                                         device const ushort *r2 [[buffer(8)]],
                                         device const ushort *n2 [[buffer(9)]],
                                         device float *o2 [[buffer(10)]],
                                         constant uint *p [[buffer(30)]],
                                         uint2 gt [[thread_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh1[4], sh2[4];
  uint D = p[0], S = p[1];
  float eps = as_type<float>(p[2]);
  float max_f = as_type<float>(p[3]);
  uint tok = gt.y;
  float w0 = 2.0f / (1.0f + exp(-m5_bf(write_logit[0])));
  float rt0 = 1.0f - max_f / (1.0f + exp(m5_bf(ret_logit[0])));
  float a0 = 1.0f / (1.0f + exp(-m5_bf(r1[0])));
  float b0 = 1.0f / (1.0f + exp(-m5_bf(r2[0])));
  float w1 = S > 1u ? 2.0f / (1.0f + exp(-m5_bf(write_logit[1]))) : 0.0f;
  float rt1 = S > 1u ? 1.0f - max_f / (1.0f + exp(m5_bf(ret_logit[1]))) : 0.0f;
  float a1 = S > 1u ? 1.0f / (1.0f + exp(-m5_bf(r1[1]))) : 0.0f;
  float b1 = S > 1u ? 1.0f / (1.0f + exp(-m5_bf(r2[1]))) : 0.0f;
  float w2 = S > 2u ? 2.0f / (1.0f + exp(-m5_bf(write_logit[2]))) : 0.0f;
  float rt2 = S > 2u ? 1.0f - max_f / (1.0f + exp(m5_bf(ret_logit[2]))) : 0.0f;
  float a2 = S > 2u ? 1.0f / (1.0f + exp(-m5_bf(r1[2]))) : 0.0f;
  float b2 = S > 2u ? 1.0f / (1.0f + exp(-m5_bf(r2[2]))) : 0.0f;
  device float *base = streams + ulong(tok) * S * D;
  const device float *up = upd + ulong(tok) * D;
  const device float *sh_in = sho + ulong(tok) * D;
  device float *d1 = o1 + ulong(tok) * D;
  device float *d2 = o2 + ulong(tok) * D;
  float ss1 = 0.0f, ss2 = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float u = up[i] + sh_in[i];
    float s0 = base[i] * rt0 + u * w0;
    base[i] = s0;
    float s1 = 0.0f;
    if (S > 1u) { s1 = base[D + i] * rt1 + u * w1; base[D + i] = s1; }
    float s2 = 0.0f;
    if (S > 2u) { s2 = base[2u * D + i] * rt2 + u * w2; base[2u * D + i] = s2; }
    float v1 = s0 * a0 + s1 * a1 + s2 * a2;
    float v2 = s0 * b0 + s1 * b1 + s2 * b2;
    d1[i] = v1; d2[i] = v2;
    ss1 += v1 * v1; ss2 += v2 * v2;
  }
  ss1 = simd_sum(ss1); ss2 = simd_sum(ss2);
  if (li == 0u) { sh1[sg] = ss1; sh2[sg] = ss2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv1 = rsqrt((sh1[0] + sh1[1] + sh1[2] + sh1[3]) / float(D) + eps);
  float inv2 = rsqrt((sh2[0] + sh2[1] + sh2[2] + sh2[3]) / float(D) + eps);
  for (uint i = tid; i < D; i += 128u) {
    d1[i] = d1[i] * inv1 * m5_bf(n1[i]);
    d2[i] = d2[i] * inv2 * m5_bf(n2[i]);
  }
}

// Fused (upd + sho) + WideResidual write for 28 MoE layers (eliminates 28 k_add dispatches!).
// p: D, S, n_tok, max_forget_bits
kernel void m5_wide_write_add(device float *streams [[buffer(0)]], device const float *upd [[buffer(1)]],
                              device const float *sho [[buffer(2)]],
                              device const ushort *write_logit [[buffer(3)]],
                              device const ushort *ret_logit [[buffer(4)]],
                              constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint D = p[0], S = p[1], n_tok = p[2];
  if (t >= n_tok * D) return;
  float max_f = as_type<float>(p[3]);
  uint tok = t / D, col = t % D;
  ulong idx = ulong(tok) * D + col;
  float u = upd[idx] + sho[idx];
  device float *base = streams + ulong(tok) * S * D + col;
  for (uint s = 0; s < S; s++) {
    float w = 2.0f / (1.0f + exp(-m5_bf(write_logit[s])));
    float ret = 1.0f - max_f / (1.0f + exp(m5_bf(ret_logit[s])));
    base[s * D] = base[s * D] * ret + u * w;
  }
}

// Fused WideResidual readout + RMSNorm directly into DFlash2 taps[tok, tap_idx, :] (eliminates 5 copy_tap dispatches!).
// p: D, S, eps_bits, n_taps, tap_idx
kernel void m5_wide_read_norm_tap(device const float *streams [[buffer(0)]],
                                  device const ushort *read_logit [[buffer(1)]],
                                  device const ushort *norm_w [[buffer(2)]],
                                  device float *taps [[buffer(3)]],
                                  device float *out_x [[buffer(4)]],
                                  constant uint *p [[buffer(30)]],
                                  uint2 gt [[thread_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh[4];
  uint D = p[0], S = p[1];
  float eps = as_type<float>(p[2]);
  uint n_taps = p[3], tap_idx = p[4], write_x = p[5];
  uint tok = gt.y;
  float f0 = 1.0f / (1.0f + exp(-m5_bf(read_logit[0])));
  float f1 = S > 1u ? 1.0f / (1.0f + exp(-m5_bf(read_logit[1]))) : 0.0f;
  float f2 = S > 2u ? 1.0f / (1.0f + exp(-m5_bf(read_logit[2]))) : 0.0f;
  const device float *base = streams + ulong(tok) * S * D;
  device float *dst = taps + (ulong(tok) * n_taps + tap_idx) * D;
  float ss = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float v = base[i] * f0 + (S > 1u ? base[D + i] * f1 : 0.0f) + (S > 2u ? base[2u * D + i] * f2 : 0.0f);
    dst[i] = v;
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (li == 0u) sh[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((sh[0] + sh[1] + sh[2] + sh[3]) / float(D) + eps);
  device float *dx = out_x + ulong(tok) * D;
  for (uint i = tid; i < D; i += 128u) {
    float ov = dst[i] * inv * m5_bf(norm_w[i]);
    dst[i] = ov;
    if (write_x != 0u) dx[i] = ov;
  }
}

// 8-bit affine (F16 scales/biases, gs=64) matvec: 4 rows per 128-thread TG,
// vectorized uchar4/float4 loads (16 threads/group -> 2 groups per iteration).
// p: K, N
kernel void m5_lin8_f16(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                        device const half *b [[buffer(2)]], device const float *x [[buffer(3)]],
                        device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                        uint2 gt [[thread_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1];
  uint row = gt.y * 4u + sg;
  if (row >= N) return;
  uint ngrp = K >> 6;
  const device uint4 *w16 = (const device uint4 *)(w + ulong(row) * K);
  const device float4 *x4 = (const device float4 *)x;
  const device half *sr = s + ulong(row) * ngrp;
  const device half *br = b + ulong(row) * ngrp;
  uint g_sub8 = li >> 2;
  uint l4 = li & 3u;
  float acc = 0.0f;
  for (uint g = g_sub8; g < ngrp; g += 8u) {
    uint4 qw = w16[(g << 2) + l4];
    float sc = float(sr[g]), bi = float(br[g]);
    uint base4 = (g << 4) + (l4 << 2);
    uchar4 b0 = as_type<uchar4>(qw.x), b1 = as_type<uchar4>(qw.y),
           b2 = as_type<uchar4>(qw.z), b3 = as_type<uchar4>(qw.w);
    float4 xv0 = x4[base4], xv1 = x4[base4 + 1u], xv2 = x4[base4 + 2u], xv3 = x4[base4 + 3u];
    float dq = dot(float4(b0), xv0) + dot(float4(b1), xv1) + dot(float4(b2), xv2) + dot(float4(b3), xv3);
    float4 sx4 = xv0 + xv1 + xv2 + xv3;
    float sx = sx4.x + sx4.y + sx4.z + sx4.w;
    acc += dq * sc + sx * bi;
  }
  acc = simd_sum(acc);
  if (li == 0u) out[row] = acc;
}

// Fused Q/K/V/Gate 8-bit affine matmul for linear-attention layers at n_tok = 4 or 5 (MTP verify).
// Eliminates 96 kernel dispatches per verify round across 32 GDP linear layers!
// p: K, q_dim, k_dim, v_dim, o_dim, n_tok
kernel void m5_qkvg_f16_b(device const float *x [[buffer(0)]],
                          device const uchar *wq [[buffer(1)]], device const half *sq [[buffer(2)]], device const half *bq [[buffer(3)]],
                          device const uchar *wk [[buffer(4)]], device const half *sk [[buffer(5)]], device const half *bk [[buffer(6)]],
                          device const uchar *wv [[buffer(7)]], device const half *sv [[buffer(8)]], device const half *bv [[buffer(9)]],
                          device const uchar *wg [[buffer(10)]], device const half *sg_ [[buffer(11)]], device const half *bg [[buffer(12)]],
                          device float *oq [[buffer(13)]], device float *ok [[buffer(14)]],
                          device float *ov [[buffer(15)]], device float *og [[buffer(16)]],
                          constant uint *p [[buffer(30)]],
                          uint2 gt [[thread_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], qd = p[1], kd = p[2], vd = p[3], od = p[4], n_tok = p[5];
  uint tot = qd + kd + vd + od;
  uint gr = gt.y * 4u + sg;
  if (gr >= tot) return;
  const device uchar *w; const device half *s; const device half *b; device float *out;
  uint row, N;
  if (gr < qd) { w = wq; s = sq; b = bq; out = oq; row = gr; N = qd; }
  else if (gr < qd + kd) { w = wk; s = sk; b = bk; out = ok; row = gr - qd; N = kd; }
  else if (gr < qd + kd + vd) { w = wv; s = sv; b = bv; out = ov; row = gr - qd - kd; N = vd; }
  else { w = wg; s = sg_; b = bg; out = og; row = gr - qd - kd - vd; N = od; }

  uint ngrp = K >> 6;
  uint k4 = K >> 2;
  const device uint4 *w16 = (const device uint4 *)(w + ulong(row) * K);
  const device half *sr = s + ulong(row) * ngrp;
  const device half *br = b + ulong(row) * ngrp;
  const device float4 *x4 = (const device float4 *)x;
  uint g_sub8 = li >> 2;
  uint l4 = li & 3u;

  if (n_tok == 1u) {
    float a0 = 0.0f;
    for (uint g = g_sub8; g < ngrp; g += 8u) {
      uint4 qw = w16[(g << 2) + l4];
      float sc = float(sr[g]), bi = float(br[g]);
      uint base4 = (g << 4) + (l4 << 2);
      uchar4 b0 = as_type<uchar4>(qw.x), b1 = as_type<uchar4>(qw.y),
             b2 = as_type<uchar4>(qw.z), b3 = as_type<uchar4>(qw.w);
      float4 xv0 = x4[base4], xv1 = x4[base4 + 1u], xv2 = x4[base4 + 2u], xv3 = x4[base4 + 3u];
      float dq = dot(float4(b0), xv0) + dot(float4(b1), xv1) + dot(float4(b2), xv2) + dot(float4(b3), xv3);
      float4 sx4 = xv0 + xv1 + xv2 + xv3;
      a0 += dq * sc + (sx4.x + sx4.y + sx4.z + sx4.w) * bi;
    }
    a0 = simd_sum(a0);
    if (li == 0u) out[row] = a0;
    return;
  }
  if (n_tok == 8u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint g = g_sub8; g < ngrp; g += 8u) {
      uint4 qw = w16[(g << 2) + l4];
      float sc = float(sr[g]), bi = float(br[g]);
      uint base4 = (g << 4) + (l4 << 2);
      float4 wf0 = float4(as_type<uchar4>(qw.x)) * sc + bi;
      float4 wf1 = float4(as_type<uchar4>(qw.y)) * sc + bi;
      float4 wf2 = float4(as_type<uchar4>(qw.z)) * sc + bi;
      float4 wf3 = float4(as_type<uchar4>(qw.w)) * sc + bi;
      a0 += dot(wf0, x4[base4]) + dot(wf1, x4[base4 + 1u]) + dot(wf2, x4[base4 + 2u]) + dot(wf3, x4[base4 + 3u]);
      a1 += dot(wf0, x4[k4 + base4]) + dot(wf1, x4[k4 + base4 + 1u]) + dot(wf2, x4[k4 + base4 + 2u]) + dot(wf3, x4[k4 + base4 + 3u]);
      a2 += dot(wf0, x4[2ul * k4 + base4]) + dot(wf1, x4[2ul * k4 + base4 + 1u]) + dot(wf2, x4[2ul * k4 + base4 + 2u]) + dot(wf3, x4[2ul * k4 + base4 + 3u]);
      a3 += dot(wf0, x4[3ul * k4 + base4]) + dot(wf1, x4[3ul * k4 + base4 + 1u]) + dot(wf2, x4[3ul * k4 + base4 + 2u]) + dot(wf3, x4[3ul * k4 + base4 + 3u]);
      a4 += dot(wf0, x4[4ul * k4 + base4]) + dot(wf1, x4[4ul * k4 + base4 + 1u]) + dot(wf2, x4[4ul * k4 + base4 + 2u]) + dot(wf3, x4[4ul * k4 + base4 + 3u]);
      a5 += dot(wf0, x4[5ul * k4 + base4]) + dot(wf1, x4[5ul * k4 + base4 + 1u]) + dot(wf2, x4[5ul * k4 + base4 + 2u]) + dot(wf3, x4[5ul * k4 + base4 + 3u]);
      a6 += dot(wf0, x4[6ul * k4 + base4]) + dot(wf1, x4[6ul * k4 + base4 + 1u]) + dot(wf2, x4[6ul * k4 + base4 + 2u]) + dot(wf3, x4[6ul * k4 + base4 + 3u]);
      a7 += dot(wf0, x4[7ul * k4 + base4]) + dot(wf1, x4[7ul * k4 + base4 + 1u]) + dot(wf2, x4[7ul * k4 + base4 + 2u]) + dot(wf3, x4[7ul * k4 + base4 + 3u]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
    if (li == 0u) {
      out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; out[3ul * N + row] = a3;
      out[4ul * N + row] = a4; out[5ul * N + row] = a5; out[6ul * N + row] = a6; out[7ul * N + row] = a7;
    }
    return;
  }
  if (n_tok == 6u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    for (uint g = g_sub8; g < ngrp; g += 8u) {
      uint4 qw = w16[(g << 2) + l4];
      float sc = float(sr[g]), bi = float(br[g]);
      uint base4 = (g << 4) + (l4 << 2);
      float4 wf0 = float4(as_type<uchar4>(qw.x)) * sc + bi;
      float4 wf1 = float4(as_type<uchar4>(qw.y)) * sc + bi;
      float4 wf2 = float4(as_type<uchar4>(qw.z)) * sc + bi;
      float4 wf3 = float4(as_type<uchar4>(qw.w)) * sc + bi;
      a0 += dot(wf0, x4[base4]) + dot(wf1, x4[base4 + 1u]) + dot(wf2, x4[base4 + 2u]) + dot(wf3, x4[base4 + 3u]);
      a1 += dot(wf0, x4[k4 + base4]) + dot(wf1, x4[k4 + base4 + 1u]) + dot(wf2, x4[k4 + base4 + 2u]) + dot(wf3, x4[k4 + base4 + 3u]);
      a2 += dot(wf0, x4[2ul * k4 + base4]) + dot(wf1, x4[2ul * k4 + base4 + 1u]) + dot(wf2, x4[2ul * k4 + base4 + 2u]) + dot(wf3, x4[2ul * k4 + base4 + 3u]);
      a3 += dot(wf0, x4[3ul * k4 + base4]) + dot(wf1, x4[3ul * k4 + base4 + 1u]) + dot(wf2, x4[3ul * k4 + base4 + 2u]) + dot(wf3, x4[3ul * k4 + base4 + 3u]);
      a4 += dot(wf0, x4[4ul * k4 + base4]) + dot(wf1, x4[4ul * k4 + base4 + 1u]) + dot(wf2, x4[4ul * k4 + base4 + 2u]) + dot(wf3, x4[4ul * k4 + base4 + 3u]);
      a5 += dot(wf0, x4[5ul * k4 + base4]) + dot(wf1, x4[5ul * k4 + base4 + 1u]) + dot(wf2, x4[5ul * k4 + base4 + 2u]) + dot(wf3, x4[5ul * k4 + base4 + 3u]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3); a4 = simd_sum(a4); a5 = simd_sum(a5);
    if (li == 0u) {
      out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; out[3ul * N + row] = a3; out[4ul * N + row] = a4; out[5ul * N + row] = a5;
    }
    return;
  }
  if (n_tok == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint g = g_sub8; g < ngrp; g += 8u) {
      uint4 qw = w16[(g << 2) + l4];
      float sc = float(sr[g]), bi = float(br[g]);
      uint base4 = (g << 4) + (l4 << 2);
      float4 wf0 = float4(as_type<uchar4>(qw.x)) * sc + bi;
      float4 wf1 = float4(as_type<uchar4>(qw.y)) * sc + bi;
      float4 wf2 = float4(as_type<uchar4>(qw.z)) * sc + bi;
      float4 wf3 = float4(as_type<uchar4>(qw.w)) * sc + bi;
      a0 += dot(wf0, x4[base4]) + dot(wf1, x4[base4 + 1u]) + dot(wf2, x4[base4 + 2u]) + dot(wf3, x4[base4 + 3u]);
      a1 += dot(wf0, x4[k4 + base4]) + dot(wf1, x4[k4 + base4 + 1u]) + dot(wf2, x4[k4 + base4 + 2u]) + dot(wf3, x4[k4 + base4 + 3u]);
      a2 += dot(wf0, x4[2ul * k4 + base4]) + dot(wf1, x4[2ul * k4 + base4 + 1u]) + dot(wf2, x4[2ul * k4 + base4 + 2u]) + dot(wf3, x4[2ul * k4 + base4 + 3u]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    if (li == 0u) {
      out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2;
    }
    return;
  }
  if (n_tok == 5u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    for (uint g = g_sub8; g < ngrp; g += 8u) {
      uint4 qw = w16[(g << 2) + l4];
      float sc = float(sr[g]), bi = float(br[g]);
      uint base4 = (g << 4) + (l4 << 2);
      float4 wf0 = float4(as_type<uchar4>(qw.x)) * sc + bi;
      float4 wf1 = float4(as_type<uchar4>(qw.y)) * sc + bi;
      float4 wf2 = float4(as_type<uchar4>(qw.z)) * sc + bi;
      float4 wf3 = float4(as_type<uchar4>(qw.w)) * sc + bi;
      a0 += dot(wf0, x4[base4]) + dot(wf1, x4[base4 + 1u]) + dot(wf2, x4[base4 + 2u]) + dot(wf3, x4[base4 + 3u]);
      a1 += dot(wf0, x4[k4 + base4]) + dot(wf1, x4[k4 + base4 + 1u]) + dot(wf2, x4[k4 + base4 + 2u]) + dot(wf3, x4[k4 + base4 + 3u]);
      a2 += dot(wf0, x4[2ul * k4 + base4]) + dot(wf1, x4[2ul * k4 + base4 + 1u]) + dot(wf2, x4[2ul * k4 + base4 + 2u]) + dot(wf3, x4[2ul * k4 + base4 + 3u]);
      a3 += dot(wf0, x4[3ul * k4 + base4]) + dot(wf1, x4[3ul * k4 + base4 + 1u]) + dot(wf2, x4[3ul * k4 + base4 + 2u]) + dot(wf3, x4[3ul * k4 + base4 + 3u]);
      a4 += dot(wf0, x4[4ul * k4 + base4]) + dot(wf1, x4[4ul * k4 + base4 + 1u]) + dot(wf2, x4[4ul * k4 + base4 + 2u]) + dot(wf3, x4[4ul * k4 + base4 + 3u]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3); a4 = simd_sum(a4);
    if (li == 0u) {
      out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; out[3ul * N + row] = a3; out[4ul * N + row] = a4;
    }
    return;
  }
  // n_tok == 4
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint g = g_sub8; g < ngrp; g += 8u) {
    uint4 qw = w16[(g << 2) + l4];
    float sc = float(sr[g]), bi = float(br[g]);
    uint base4 = (g << 4) + (l4 << 2);
    float4 wf0 = float4(as_type<uchar4>(qw.x)) * sc + bi;
    float4 wf1 = float4(as_type<uchar4>(qw.y)) * sc + bi;
    float4 wf2 = float4(as_type<uchar4>(qw.z)) * sc + bi;
    float4 wf3 = float4(as_type<uchar4>(qw.w)) * sc + bi;
    a0 += dot(wf0, x4[base4]) + dot(wf1, x4[base4 + 1u]) + dot(wf2, x4[base4 + 2u]) + dot(wf3, x4[base4 + 3u]);
    a1 += dot(wf0, x4[k4 + base4]) + dot(wf1, x4[k4 + base4 + 1u]) + dot(wf2, x4[k4 + base4 + 2u]) + dot(wf3, x4[k4 + base4 + 3u]);
    a2 += dot(wf0, x4[2ul * k4 + base4]) + dot(wf1, x4[2ul * k4 + base4 + 1u]) + dot(wf2, x4[2ul * k4 + base4 + 2u]) + dot(wf3, x4[2ul * k4 + base4 + 3u]);
    a3 += dot(wf0, x4[3ul * k4 + base4]) + dot(wf1, x4[3ul * k4 + base4 + 1u]) + dot(wf2, x4[3ul * k4 + base4 + 2u]) + dot(wf3, x4[3ul * k4 + base4 + 3u]);
  }
  a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
  if (li == 0u) {
    out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; out[3ul * N + row] = a3;
  }
}

// 2-row-per-simdgroup (8 rows/TG) fused QKVG for n_tok = 3 or 4: halves x4 loads & TG count!
// Grid: gx = 128, gy = (qd + kd + vd + od + 7) / 8, tg = 128. p: K, q_dim, k_dim, v_dim, o_dim, n_tok
kernel void m5_qkvg_f16_b2(device const float *x [[buffer(0)]],
                           device const uchar *wq [[buffer(1)]], device const half *sq [[buffer(2)]], device const half *bq [[buffer(3)]],
                           device const uchar *wk [[buffer(4)]], device const half *sk [[buffer(5)]], device const half *bk [[buffer(6)]],
                           device const uchar *wv [[buffer(7)]], device const half *sv [[buffer(8)]], device const half *bv [[buffer(9)]],
                           device const uchar *wg [[buffer(10)]], device const half *sg_ [[buffer(11)]], device const half *bg [[buffer(12)]],
                           device float *oq [[buffer(13)]], device float *ok [[buffer(14)]],
                           device float *ov [[buffer(15)]], device float *og [[buffer(16)]],
                           constant uint *p [[buffer(30)]],
                           uint2 gt [[thread_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], qd = p[1], kd = p[2], vd = p[3], od = p[4], n_tok = p[5];
  uint tot = qd + kd + vd + od;
  uint gr0 = gt.y * 8u + sg * 2u;
  if (gr0 >= tot) return;
  const device uchar *w; const device half *s; const device half *b; device float *out;
  uint row0, N;
  if (gr0 < qd) { w = wq; s = sq; b = bq; out = oq; row0 = gr0; N = qd; }
  else if (gr0 < qd + kd) { w = wk; s = sk; b = bk; out = ok; row0 = gr0 - qd; N = kd; }
  else if (gr0 < qd + kd + vd) { w = wv; s = sv; b = bv; out = ov; row0 = gr0 - qd - kd; N = vd; }
  else { w = wg; s = sg_; b = bg; out = og; row0 = gr0 - qd - kd - vd; N = od; }
  uint row1 = min(row0 + 1u, N - 1u);
  bool has1 = (row0 + 1u) < N;
  uint ngrp = K >> 6;
  uint k4 = K >> 2;
  const device uint4 *w16_0 = (const device uint4 *)(w + ulong(row0) * K);
  const device uint4 *w16_1 = (const device uint4 *)(w + ulong(row1) * K);
  const device half *sr0 = s + ulong(row0) * ngrp, *br0 = b + ulong(row0) * ngrp;
  const device half *sr1 = s + ulong(row1) * ngrp, *br1 = b + ulong(row1) * ngrp;
  const device float4 *x4 = (const device float4 *)x;
  uint g_sub8 = li >> 2;
  uint l4 = li & 3u;
  if (n_tok == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
    for (uint g = g_sub8; g < ngrp; g += 8u) {
      uint idx = (g << 2) + l4;
      uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
      float sc0 = float(sr0[g]), bi0 = float(br0[g]);
      float sc1 = float(sr1[g]), bi1 = float(br1[g]);
      uint base4 = (g << 4) + (l4 << 2);
      #define M5_2R3(COMP, OFF) { \
        float4 vx0 = x4[base4 + OFF], vx1 = x4[k4 + base4 + OFF], vx2 = x4[2ul * k4 + base4 + OFF]; \
        float4 wf0 = float4(as_type<uchar4>(qw0.COMP)) * sc0 + bi0; \
        a0 += dot(wf0, vx0); a1 += dot(wf0, vx1); a2 += dot(wf0, vx2); \
        float4 wf1 = float4(as_type<uchar4>(qw1.COMP)) * sc1 + bi1; \
        b0 += dot(wf1, vx0); b1 += dot(wf1, vx1); b2 += dot(wf1, vx2); \
      }
      M5_2R3(x, 0u); M5_2R3(y, 1u); M5_2R3(z, 2u); M5_2R3(w, 3u);
      #undef M5_2R3
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2);
    if (li == 0u) {
      out[row0] = a0; out[ulong(N) + row0] = a1; out[2ul * N + row0] = a2;
      if (has1) { out[row1] = b0; out[ulong(N) + row1] = b1; out[2ul * N + row1] = b2; }
    }
    return;
  }
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  for (uint g = g_sub8; g < ngrp; g += 8u) {
    uint idx = (g << 2) + l4;
    uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
    float sc0 = float(sr0[g]), bi0 = float(br0[g]);
    float sc1 = float(sr1[g]), bi1 = float(br1[g]);
    uint base4 = (g << 4) + (l4 << 2);
    #define M5_2R4(COMP, OFF) { \
      float4 vx0 = x4[base4 + OFF], vx1 = x4[k4 + base4 + OFF], vx2 = x4[2ul * k4 + base4 + OFF], vx3 = x4[3ul * k4 + base4 + OFF]; \
      float4 wf0 = float4(as_type<uchar4>(qw0.COMP)) * sc0 + bi0; \
      a0 += dot(wf0, vx0); a1 += dot(wf0, vx1); a2 += dot(wf0, vx2); a3 += dot(wf0, vx3); \
      float4 wf1 = float4(as_type<uchar4>(qw1.COMP)) * sc1 + bi1; \
      b0 += dot(wf1, vx0); b1 += dot(wf1, vx1); b2 += dot(wf1, vx2); b3 += dot(wf1, vx3); \
    }
    M5_2R4(x, 0u); M5_2R4(y, 1u); M5_2R4(z, 2u); M5_2R4(w, 3u);
    #undef M5_2R4
  }
  a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
  b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2); b3 = simd_sum(b3);
  if (li == 0u) {
    out[row0] = a0; out[ulong(N) + row0] = a1; out[2ul * N + row0] = a2; out[3ul * N + row0] = a3;
    if (has1) {
      out[row1] = b0; out[ulong(N) + row1] = b1; out[2ul * N + row1] = b2; out[3ul * N + row1] = b3;
    }
  }
}

// Batched 8-bit affine (F16 scales/biases, gs=64) matmul for small verify batches (n_tok <= 15):
// Reads each weight row ONCE (vectorized uchar4, 2 groups/iter) and reuses across all n_tok
// tokens in PURE REGISTERS (no dynamically indexed local array -> zero stack spill!).
// 4 rows per TG, gt.y = row_group (0..(N+3)/4 - 1). p: K, N, n_tok
kernel void m5_lin8_f16_b(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                          device const half *b [[buffer(2)]], device const float *x [[buffer(3)]],
                          device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                          uint2 gt [[thread_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1], n_tok = p[2];
  uint row = gt.y * 4u + sg;
  if (row >= N) return;
  uint ngrp = K >> 6;
  uint k4 = K >> 2;
  const device uchar4 *w4 = (const device uchar4 *)(w + ulong(row) * K);
  const device half *sr = s + ulong(row) * ngrp;
  const device half *br = b + ulong(row) * ngrp;
  const device float4 *x4 = (const device float4 *)x;
  uint g_sub = li >> 4;
  uint lane16 = li & 15u;

  if (n_tok == 4u) {
    const device uint4 *w16 = (const device uint4 *)(w + ulong(row) * K);
    uint g_sub8 = li >> 2;
    uint l4 = li & 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint g = g_sub8; g < ngrp; g += 8u) {
      uint4 qw = w16[(g << 2) + l4];
      float sc = float(sr[g]), bi = float(br[g]);
      uint base4 = (g << 4) + (l4 << 2);
      uchar4 b0 = as_type<uchar4>(qw.x), b1 = as_type<uchar4>(qw.y),
             b2 = as_type<uchar4>(qw.z), b3 = as_type<uchar4>(qw.w);
      float4 wf0 = float4(b0) * sc + bi, wf1 = float4(b1) * sc + bi,
             wf2 = float4(b2) * sc + bi, wf3 = float4(b3) * sc + bi;
      a0 += dot(wf0, x4[base4]) + dot(wf1, x4[base4 + 1u]) + dot(wf2, x4[base4 + 2u]) + dot(wf3, x4[base4 + 3u]);
      a1 += dot(wf0, x4[k4 + base4]) + dot(wf1, x4[k4 + base4 + 1u]) + dot(wf2, x4[k4 + base4 + 2u]) + dot(wf3, x4[k4 + base4 + 3u]);
      a2 += dot(wf0, x4[2ul * k4 + base4]) + dot(wf1, x4[2ul * k4 + base4 + 1u]) + dot(wf2, x4[2ul * k4 + base4 + 2u]) + dot(wf3, x4[2ul * k4 + base4 + 3u]);
      a3 += dot(wf0, x4[3ul * k4 + base4]) + dot(wf1, x4[3ul * k4 + base4 + 1u]) + dot(wf2, x4[3ul * k4 + base4 + 2u]) + dot(wf3, x4[3ul * k4 + base4 + 3u]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (li == 0u) {
      out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; out[3ul * N + row] = a3;
    }
    return;
  }
  if (n_tok == 5u) {
    const device uint4 *w16 = (const device uint4 *)(w + ulong(row) * K);
    uint g_sub8 = li >> 2;
    uint l4 = li & 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    for (uint g = g_sub8; g < ngrp; g += 8u) {
      uint4 qw = w16[(g << 2) + l4];
      float sc = float(sr[g]), bi = float(br[g]);
      uint base4 = (g << 4) + (l4 << 2);
      uchar4 b0 = as_type<uchar4>(qw.x), b1 = as_type<uchar4>(qw.y),
             b2 = as_type<uchar4>(qw.z), b3 = as_type<uchar4>(qw.w);
      float4 wf0 = float4(b0) * sc + bi, wf1 = float4(b1) * sc + bi,
             wf2 = float4(b2) * sc + bi, wf3 = float4(b3) * sc + bi;
      a0 += dot(wf0, x4[base4]) + dot(wf1, x4[base4 + 1u]) + dot(wf2, x4[base4 + 2u]) + dot(wf3, x4[base4 + 3u]);
      a1 += dot(wf0, x4[k4 + base4]) + dot(wf1, x4[k4 + base4 + 1u]) + dot(wf2, x4[k4 + base4 + 2u]) + dot(wf3, x4[k4 + base4 + 3u]);
      a2 += dot(wf0, x4[2ul * k4 + base4]) + dot(wf1, x4[2ul * k4 + base4 + 1u]) + dot(wf2, x4[2ul * k4 + base4 + 2u]) + dot(wf3, x4[2ul * k4 + base4 + 3u]);
      a3 += dot(wf0, x4[3ul * k4 + base4]) + dot(wf1, x4[3ul * k4 + base4 + 1u]) + dot(wf2, x4[3ul * k4 + base4 + 2u]) + dot(wf3, x4[3ul * k4 + base4 + 3u]);
      a4 += dot(wf0, x4[4ul * k4 + base4]) + dot(wf1, x4[4ul * k4 + base4 + 1u]) + dot(wf2, x4[4ul * k4 + base4 + 2u]) + dot(wf3, x4[4ul * k4 + base4 + 3u]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3); a4 = simd_sum(a4);
    if (li == 0u) {
      out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; out[3ul * N + row] = a3; out[4ul * N + row] = a4;
    }
    return;
  }
  if (n_tok == 6u) {
    const device uint4 *w16 = (const device uint4 *)(w + ulong(row) * K);
    uint g_sub8 = li >> 2;
    uint l4 = li & 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    for (uint g = g_sub8; g < ngrp; g += 8u) {
      uint4 qw = w16[(g << 2) + l4];
      float sc = float(sr[g]), bi = float(br[g]);
      uint base4 = (g << 4) + (l4 << 2);
      uchar4 b0 = as_type<uchar4>(qw.x), b1 = as_type<uchar4>(qw.y),
             b2 = as_type<uchar4>(qw.z), b3 = as_type<uchar4>(qw.w);
      float4 wf0 = float4(b0) * sc + bi, wf1 = float4(b1) * sc + bi,
             wf2 = float4(b2) * sc + bi, wf3 = float4(b3) * sc + bi;
      a0 += dot(wf0, x4[base4]) + dot(wf1, x4[base4 + 1u]) + dot(wf2, x4[base4 + 2u]) + dot(wf3, x4[base4 + 3u]);
      a1 += dot(wf0, x4[k4 + base4]) + dot(wf1, x4[k4 + base4 + 1u]) + dot(wf2, x4[k4 + base4 + 2u]) + dot(wf3, x4[k4 + base4 + 3u]);
      a2 += dot(wf0, x4[2ul * k4 + base4]) + dot(wf1, x4[2ul * k4 + base4 + 1u]) + dot(wf2, x4[2ul * k4 + base4 + 2u]) + dot(wf3, x4[2ul * k4 + base4 + 3u]);
      a3 += dot(wf0, x4[3ul * k4 + base4]) + dot(wf1, x4[3ul * k4 + base4 + 1u]) + dot(wf2, x4[3ul * k4 + base4 + 2u]) + dot(wf3, x4[3ul * k4 + base4 + 3u]);
      a4 += dot(wf0, x4[4ul * k4 + base4]) + dot(wf1, x4[4ul * k4 + base4 + 1u]) + dot(wf2, x4[4ul * k4 + base4 + 2u]) + dot(wf3, x4[4ul * k4 + base4 + 3u]);
      a5 += dot(wf0, x4[5ul * k4 + base4]) + dot(wf1, x4[5ul * k4 + base4 + 1u]) + dot(wf2, x4[5ul * k4 + base4 + 2u]) + dot(wf3, x4[5ul * k4 + base4 + 3u]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3); a4 = simd_sum(a4); a5 = simd_sum(a5);
    if (li == 0u) {
      out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2;
      out[3ul * N + row] = a3; out[4ul * N + row] = a4; out[5ul * N + row] = a5;
    }
    return;
  }
  if (n_tok == 8u) {
    const device uint4 *w16 = (const device uint4 *)(w + ulong(row) * K);
    uint g_sub8 = li >> 2;
    uint l4 = li & 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint g = g_sub8; g < ngrp; g += 8u) {
      uint4 qw = w16[(g << 2) + l4];
      float sc = float(sr[g]), bi = float(br[g]);
      uint base4 = (g << 4) + (l4 << 2);
      uchar4 b0 = as_type<uchar4>(qw.x), b1 = as_type<uchar4>(qw.y),
             b2 = as_type<uchar4>(qw.z), b3 = as_type<uchar4>(qw.w);
      float4 wf0 = float4(b0) * sc + bi, wf1 = float4(b1) * sc + bi,
             wf2 = float4(b2) * sc + bi, wf3 = float4(b3) * sc + bi;
      a0 += dot(wf0, x4[base4]) + dot(wf1, x4[base4 + 1u]) + dot(wf2, x4[base4 + 2u]) + dot(wf3, x4[base4 + 3u]);
      a1 += dot(wf0, x4[k4 + base4]) + dot(wf1, x4[k4 + base4 + 1u]) + dot(wf2, x4[k4 + base4 + 2u]) + dot(wf3, x4[k4 + base4 + 3u]);
      a2 += dot(wf0, x4[2ul * k4 + base4]) + dot(wf1, x4[2ul * k4 + base4 + 1u]) + dot(wf2, x4[2ul * k4 + base4 + 2u]) + dot(wf3, x4[2ul * k4 + base4 + 3u]);
      a3 += dot(wf0, x4[3ul * k4 + base4]) + dot(wf1, x4[3ul * k4 + base4 + 1u]) + dot(wf2, x4[3ul * k4 + base4 + 2u]) + dot(wf3, x4[3ul * k4 + base4 + 3u]);
      a4 += dot(wf0, x4[4ul * k4 + base4]) + dot(wf1, x4[4ul * k4 + base4 + 1u]) + dot(wf2, x4[4ul * k4 + base4 + 2u]) + dot(wf3, x4[4ul * k4 + base4 + 3u]);
      a5 += dot(wf0, x4[5ul * k4 + base4]) + dot(wf1, x4[5ul * k4 + base4 + 1u]) + dot(wf2, x4[5ul * k4 + base4 + 2u]) + dot(wf3, x4[5ul * k4 + base4 + 3u]);
      a6 += dot(wf0, x4[6ul * k4 + base4]) + dot(wf1, x4[6ul * k4 + base4 + 1u]) + dot(wf2, x4[6ul * k4 + base4 + 2u]) + dot(wf3, x4[6ul * k4 + base4 + 3u]);
      a7 += dot(wf0, x4[7ul * k4 + base4]) + dot(wf1, x4[7ul * k4 + base4 + 1u]) + dot(wf2, x4[7ul * k4 + base4 + 2u]) + dot(wf3, x4[7ul * k4 + base4 + 3u]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
    if (li == 0u) {
      out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; out[3ul * N + row] = a3;
      out[4ul * N + row] = a4; out[5ul * N + row] = a5; out[6ul * N + row] = a6; out[7ul * N + row] = a7;
    }
    return;
  }
  if (n_tok == 2u) {
    float a0 = 0.0f, a1 = 0.0f;
    for (uint g = g_sub; g < ngrp; g += 2u) {
      uint idx4 = (g << 4) + lane16;
      uchar4 q = w4[idx4];
      float sc = float(sr[g]), bi = float(br[g]);
      float4 wf = float4(q) * sc + bi;
      a0 += dot(wf, x4[idx4]);
      a1 += dot(wf, x4[k4 + idx4]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (li == 0u) { out[row] = a0; out[ulong(N) + row] = a1; }
    return;
  }
  if (n_tok == 3u) {
    const device uint4 *w16 = (const device uint4 *)(w + ulong(row) * K);
    uint g_sub8 = li >> 2;
    uint l4 = li & 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint g = g_sub8; g < ngrp; g += 8u) {
      uint4 qw = w16[(g << 2) + l4];
      float sc = float(sr[g]), bi = float(br[g]);
      uint base4 = (g << 4) + (l4 << 2);
      uchar4 b0 = as_type<uchar4>(qw.x), b1 = as_type<uchar4>(qw.y),
             b2 = as_type<uchar4>(qw.z), b3 = as_type<uchar4>(qw.w);
      float4 wf0 = float4(b0) * sc + bi, wf1 = float4(b1) * sc + bi,
             wf2 = float4(b2) * sc + bi, wf3 = float4(b3) * sc + bi;
      a0 += dot(wf0, x4[base4]) + dot(wf1, x4[base4 + 1u]) + dot(wf2, x4[base4 + 2u]) + dot(wf3, x4[base4 + 3u]);
      a1 += dot(wf0, x4[k4 + base4]) + dot(wf1, x4[k4 + base4 + 1u]) + dot(wf2, x4[k4 + base4 + 2u]) + dot(wf3, x4[k4 + base4 + 3u]);
      a2 += dot(wf0, x4[2ul * k4 + base4]) + dot(wf1, x4[2ul * k4 + base4 + 1u]) + dot(wf2, x4[2ul * k4 + base4 + 2u]) + dot(wf3, x4[2ul * k4 + base4 + 3u]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    if (li == 0u) { out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; }
    return;
  }
  // General fallback for n_tok == 5..15: process in register chunks of 4
  for (uint t0 = 0u; t0 < n_tok; t0 += 4u) {
    uint rem = n_tok - t0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint g = g_sub; g < ngrp; g += 2u) {
      uint idx4 = (g << 4) + lane16;
      uchar4 q = w4[idx4];
      float sc = float(sr[g]), bi = float(br[g]);
      float4 wf = float4(q) * sc + bi;
      a0 += dot(wf, x4[ulong(t0) * k4 + idx4]);
      if (rem > 1u) a1 += dot(wf, x4[ulong(t0 + 1u) * k4 + idx4]);
      if (rem > 2u) a2 += dot(wf, x4[ulong(t0 + 2u) * k4 + idx4]);
      if (rem > 3u) a3 += dot(wf, x4[ulong(t0 + 3u) * k4 + idx4]);
    }
    a0 = simd_sum(a0);
    if (rem > 1u) a1 = simd_sum(a1);
    if (rem > 2u) a2 = simd_sum(a2);
    if (rem > 3u) a3 = simd_sum(a3);
    if (li == 0u) {
      out[ulong(t0) * N + row] = a0;
      if (rem > 1u) out[ulong(t0 + 1u) * N + row] = a1;
      if (rem > 2u) out[ulong(t0 + 2u) * N + row] = a2;
      if (rem > 3u) out[ulong(t0 + 3u) * N + row] = a3;
    }
  }
}

// 2-row-per-simdgroup (8 rows/TG) Q8 batched matmul for n_tok = 3 or 4: halves x4 loads & TG count!
// Grid: gx = 128, gy = (N + 7) / 8, tg = 128. p: K, N, n_tok, clamp_scale_bits (0 = none)
kernel void m5_lin8_f16_b2(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                           device const half *b [[buffer(2)]], device const float *x [[buffer(3)]],
                           device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                           uint2 gt [[thread_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1], n_tok = p[2];
  float cs = as_type<float>(p[3]);
  bool do_cr2 = (p[3] != 0u);
  uint row0 = gt.y * 8u + sg * 2u;
  if (row0 >= N) return;
  uint row1 = min(row0 + 1u, N - 1u);
  bool has1 = (row0 + 1u) < N;
  uint ngrp = K >> 6;
  uint k4 = K >> 2;
  const device uint4 *w16_0 = (const device uint4 *)(w + ulong(row0) * K);
  const device uint4 *w16_1 = (const device uint4 *)(w + ulong(row1) * K);
  const device half *sr0 = s + ulong(row0) * ngrp, *br0 = b + ulong(row0) * ngrp;
  const device half *sr1 = s + ulong(row1) * ngrp, *br1 = b + ulong(row1) * ngrp;
  const device float4 *x4 = (const device float4 *)x;
  uint g_sub8 = li >> 2;
  uint l4 = li & 3u;
  if (n_tok == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
    for (uint g = g_sub8; g < ngrp; g += 8u) {
      uint idx = (g << 2) + l4;
      uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
      float sc0 = float(sr0[g]), bi0 = float(br0[g]);
      float sc1 = float(sr1[g]), bi1 = float(br1[g]);
      uint base4 = (g << 4) + (l4 << 2);
      #define M5_L2R3(COMP, OFF) { \
        float4 vx0 = x4[base4 + OFF], vx1 = x4[k4 + base4 + OFF], vx2 = x4[2ul * k4 + base4 + OFF]; \
        float4 wf0 = float4(as_type<uchar4>(qw0.COMP)) * sc0 + bi0; \
        a0 += dot(wf0, vx0); a1 += dot(wf0, vx1); a2 += dot(wf0, vx2); \
        float4 wf1 = float4(as_type<uchar4>(qw1.COMP)) * sc1 + bi1; \
        b0 += dot(wf1, vx0); b1 += dot(wf1, vx1); b2 += dot(wf1, vx2); \
      }
      M5_L2R3(x, 0u); M5_L2R3(y, 1u); M5_L2R3(z, 2u); M5_L2R3(w, 3u);
      #undef M5_L2R3
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2);
    if (li == 0u) {
      if (do_cr2) {
        a0 = m5_clamped_relu2_val(a0, cs); a1 = m5_clamped_relu2_val(a1, cs); a2 = m5_clamped_relu2_val(a2, cs);
        b0 = m5_clamped_relu2_val(b0, cs); b1 = m5_clamped_relu2_val(b1, cs); b2 = m5_clamped_relu2_val(b2, cs);
      }
      out[row0] = a0; out[ulong(N) + row0] = a1; out[2ul * N + row0] = a2;
      if (has1) { out[row1] = b0; out[ulong(N) + row1] = b1; out[2ul * N + row1] = b2; }
    }
    return;
  }
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  for (uint g = g_sub8; g < ngrp; g += 8u) {
    uint idx = (g << 2) + l4;
    uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
    float sc0 = float(sr0[g]), bi0 = float(br0[g]);
    float sc1 = float(sr1[g]), bi1 = float(br1[g]);
    uint base4 = (g << 4) + (l4 << 2);
    #define M5_L2R4(COMP, OFF) { \
      float4 vx0 = x4[base4 + OFF], vx1 = x4[k4 + base4 + OFF], vx2 = x4[2ul * k4 + base4 + OFF], vx3 = x4[3ul * k4 + base4 + OFF]; \
      float4 wf0 = float4(as_type<uchar4>(qw0.COMP)) * sc0 + bi0; \
      a0 += dot(wf0, vx0); a1 += dot(wf0, vx1); a2 += dot(wf0, vx2); a3 += dot(wf0, vx3); \
      float4 wf1 = float4(as_type<uchar4>(qw1.COMP)) * sc1 + bi1; \
      b0 += dot(wf1, vx0); b1 += dot(wf1, vx1); b2 += dot(wf1, vx2); b3 += dot(wf1, vx3); \
    }
    M5_L2R4(x, 0u); M5_L2R4(y, 1u); M5_L2R4(z, 2u); M5_L2R4(w, 3u);
    #undef M5_L2R4
  }
  a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
  b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2); b3 = simd_sum(b3);
  if (li == 0u) {
    if (do_cr2) {
      a0 = m5_clamped_relu2_val(a0, cs); a1 = m5_clamped_relu2_val(a1, cs); a2 = m5_clamped_relu2_val(a2, cs); a3 = m5_clamped_relu2_val(a3, cs);
      b0 = m5_clamped_relu2_val(b0, cs); b1 = m5_clamped_relu2_val(b1, cs); b2 = m5_clamped_relu2_val(b2, cs); b3 = m5_clamped_relu2_val(b3, cs);
    }
    out[row0] = a0; out[ulong(N) + row0] = a1; out[2ul * N + row0] = a2; out[3ul * N + row0] = a3;
    if (has1) { out[row1] = b0; out[ulong(N) + row1] = b1; out[2ul * N + row1] = b2; out[3ul * N + row1] = b3; }
  }
}

// ---- 2-Row/Simdgroup Coalesced 4-Bit Affine Spine Kernels (gs=64, FP16 s/b, #2620) ----
// Each uint4 loads 16 bytes = 32 nibbles (half of a 64-elem group), 2 lanes/group, 16 groups/iter!
static inline float4 m5_nib4_lo(uint u) {
  return float4(float(u & 15u), float((u >> 4) & 15u), float((u >> 8) & 15u), float((u >> 12) & 15u));
}
static inline float4 m5_nib4_hi(uint u) {
  return float4(float((u >> 16) & 15u), float((u >> 20) & 15u), float((u >> 24) & 15u), float(u >> 28));
}

// 2-row/simdgroup (8 rows/TG) Q4 batched matmul for n_tok = 1..8 (and general fallback).
// Grid: gx = 128, gy = (N + 7) / 8, tg = 128. p: K, N, n_tok, clamp_scale_bits (0 = none)
kernel void m5_lin4_f16_b2(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                           device const half *b [[buffer(2)]], device const float *x [[buffer(3)]],
                           device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                           uint2 gt [[thread_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1], n_tok = p[2];
  float cs = as_type<float>(p[3]);
  bool do_cr2 = (p[3] != 0u);
  uint row0 = gt.y * 8u + sg * 2u;
  if (row0 >= N) return;
  uint row1 = min(row0 + 1u, N - 1u);
  bool has1 = (row0 + 1u) < N;
  uint ngrp = K >> 6;
  uint k4 = K >> 2;
  ulong row_b = ulong(K >> 1);
  const device uint4 *w16_0 = (const device uint4 *)(w + ulong(row0) * row_b);
  const device uint4 *w16_1 = (const device uint4 *)(w + ulong(row1) * row_b);
  const device half *sr0 = s + ulong(row0) * ngrp, *br0 = b + ulong(row0) * ngrp;
  const device half *sr1 = s + ulong(row1) * ngrp, *br1 = b + ulong(row1) * ngrp;
  const device float4 *x4 = (const device float4 *)x;
  uint g_sub16 = li >> 1;
  uint l2 = li & 1u;

  if (n_tok == 1u) {
    float a0 = 0.0f, b0 = 0.0f;
    for (uint g = g_sub16; g < ngrp; g += 16u) {
      uint idx = (g << 1) + l2;
      uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
      float sc0 = float(sr0[g]), bi0 = float(br0[g]);
      float sc1 = float(sr1[g]), bi1 = float(br1[g]);
      uint base4 = (g << 4) + (l2 << 3);
      #define M5_Q4_1(COMP, OFF) { \
        float4 vx0 = x4[base4 + OFF], vx1 = x4[base4 + OFF + 1u]; \
        a0 += dot(m5_nib4_lo(qw0.COMP) * sc0 + bi0, vx0) + dot(m5_nib4_hi(qw0.COMP) * sc0 + bi0, vx1); \
        b0 += dot(m5_nib4_lo(qw1.COMP) * sc1 + bi1, vx0) + dot(m5_nib4_hi(qw1.COMP) * sc1 + bi1, vx1); \
      }
      M5_Q4_1(x, 0u); M5_Q4_1(y, 2u); M5_Q4_1(z, 4u); M5_Q4_1(w, 6u);
      #undef M5_Q4_1
    }
    a0 = simd_sum(a0); b0 = simd_sum(b0);
    if (li == 0u) {
      if (do_cr2) { a0 = m5_clamped_relu2_val(a0, cs); b0 = m5_clamped_relu2_val(b0, cs); }
      out[row0] = a0; if (has1) out[row1] = b0;
    }
    return;
  }
  if (n_tok == 2u) {
    float a0 = 0.0f, a1 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f;
    for (uint g = g_sub16; g < ngrp; g += 16u) {
      uint idx = (g << 1) + l2;
      uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
      float sc0 = float(sr0[g]), bi0 = float(br0[g]);
      float sc1 = float(sr1[g]), bi1 = float(br1[g]);
      uint base4 = (g << 4) + (l2 << 3);
      #define M5_Q4_2(COMP, OFF) { \
        float4 x00 = x4[base4 + OFF], x01 = x4[base4 + OFF + 1u]; \
        float4 x10 = x4[k4 + base4 + OFF], x11 = x4[k4 + base4 + OFF + 1u]; \
        float4 w0l = m5_nib4_lo(qw0.COMP) * sc0 + bi0, w0h = m5_nib4_hi(qw0.COMP) * sc0 + bi0; \
        float4 w1l = m5_nib4_lo(qw1.COMP) * sc1 + bi1, w1h = m5_nib4_hi(qw1.COMP) * sc1 + bi1; \
        a0 += dot(w0l, x00) + dot(w0h, x01); a1 += dot(w0l, x10) + dot(w0h, x11); \
        b0 += dot(w1l, x00) + dot(w1h, x01); b1 += dot(w1l, x10) + dot(w1h, x11); \
      }
      M5_Q4_2(x, 0u); M5_Q4_2(y, 2u); M5_Q4_2(z, 4u); M5_Q4_2(w, 6u);
      #undef M5_Q4_2
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    b0 = simd_sum(b0); b1 = simd_sum(b1);
    if (li == 0u) {
      if (do_cr2) {
        a0 = m5_clamped_relu2_val(a0, cs); a1 = m5_clamped_relu2_val(a1, cs);
        b0 = m5_clamped_relu2_val(b0, cs); b1 = m5_clamped_relu2_val(b1, cs);
      }
      out[row0] = a0; out[ulong(N) + row0] = a1;
      if (has1) { out[row1] = b0; out[ulong(N) + row1] = b1; }
    }
    return;
  }
  if (n_tok == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
    for (uint g = g_sub16; g < ngrp; g += 16u) {
      uint idx = (g << 1) + l2;
      uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
      float sc0 = float(sr0[g]), bi0 = float(br0[g]);
      float sc1 = float(sr1[g]), bi1 = float(br1[g]);
      uint base4 = (g << 4) + (l2 << 3);
      #define M5_Q4_3(COMP, OFF) { \
        float4 x00 = x4[base4 + OFF], x10 = x4[k4 + base4 + OFF], x20 = x4[2ul * k4 + base4 + OFF]; \
        float4 x01 = x4[base4 + OFF + 1u], x11 = x4[k4 + base4 + OFF + 1u], x21 = x4[2ul * k4 + base4 + OFF + 1u]; \
        float4 w0l = m5_nib4_lo(qw0.COMP) * sc0 + bi0, w0h = m5_nib4_hi(qw0.COMP) * sc0 + bi0; \
        float4 w1l = m5_nib4_lo(qw1.COMP) * sc1 + bi1, w1h = m5_nib4_hi(qw1.COMP) * sc1 + bi1; \
        a0 += dot(w0l, x00) + dot(w0h, x01); a1 += dot(w0l, x10) + dot(w0h, x11); a2 += dot(w0l, x20) + dot(w0h, x21); \
        b0 += dot(w1l, x00) + dot(w1h, x01); b1 += dot(w1l, x10) + dot(w1h, x11); b2 += dot(w1l, x20) + dot(w1h, x21); \
      }
      M5_Q4_3(x, 0u); M5_Q4_3(y, 2u); M5_Q4_3(z, 4u); M5_Q4_3(w, 6u);
      #undef M5_Q4_3
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2);
    if (li == 0u) {
      if (do_cr2) {
        a0 = m5_clamped_relu2_val(a0, cs); a1 = m5_clamped_relu2_val(a1, cs); a2 = m5_clamped_relu2_val(a2, cs);
        b0 = m5_clamped_relu2_val(b0, cs); b1 = m5_clamped_relu2_val(b1, cs); b2 = m5_clamped_relu2_val(b2, cs);
      }
      out[row0] = a0; out[ulong(N) + row0] = a1; out[2ul * N + row0] = a2;
      if (has1) { out[row1] = b0; out[ulong(N) + row1] = b1; out[2ul * N + row1] = b2; }
    }
    return;
  }
  if (n_tok == 4u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (uint g = g_sub16; g < ngrp; g += 16u) {
      uint idx = (g << 1) + l2;
      uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
      float sc0 = float(sr0[g]), bi0 = float(br0[g]);
      float sc1 = float(sr1[g]), bi1 = float(br1[g]);
      uint base4 = (g << 4) + (l2 << 3);
      #define M5_Q4_4(COMP, OFF) { \
        float4 x00 = x4[base4 + OFF], x10 = x4[k4 + base4 + OFF], x20 = x4[2ul * k4 + base4 + OFF], x30 = x4[3ul * k4 + base4 + OFF]; \
        float4 x01 = x4[base4 + OFF + 1u], x11 = x4[k4 + base4 + OFF + 1u], x21 = x4[2ul * k4 + base4 + OFF + 1u], x31 = x4[3ul * k4 + base4 + OFF + 1u]; \
        float4 w0l = m5_nib4_lo(qw0.COMP) * sc0 + bi0, w0h = m5_nib4_hi(qw0.COMP) * sc0 + bi0; \
        float4 w1l = m5_nib4_lo(qw1.COMP) * sc1 + bi1, w1h = m5_nib4_hi(qw1.COMP) * sc1 + bi1; \
        a0 += dot(w0l, x00) + dot(w0h, x01); a1 += dot(w0l, x10) + dot(w0h, x11); a2 += dot(w0l, x20) + dot(w0h, x21); a3 += dot(w0l, x30) + dot(w0h, x31); \
        b0 += dot(w1l, x00) + dot(w1h, x01); b1 += dot(w1l, x10) + dot(w1h, x11); b2 += dot(w1l, x20) + dot(w1h, x21); b3 += dot(w1l, x30) + dot(w1h, x31); \
      }
      M5_Q4_4(x, 0u); M5_Q4_4(y, 2u); M5_Q4_4(z, 4u); M5_Q4_4(w, 6u);
      #undef M5_Q4_4
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2); b3 = simd_sum(b3);
    if (li == 0u) {
      if (do_cr2) {
        a0 = m5_clamped_relu2_val(a0, cs); a1 = m5_clamped_relu2_val(a1, cs); a2 = m5_clamped_relu2_val(a2, cs); a3 = m5_clamped_relu2_val(a3, cs);
        b0 = m5_clamped_relu2_val(b0, cs); b1 = m5_clamped_relu2_val(b1, cs); b2 = m5_clamped_relu2_val(b2, cs); b3 = m5_clamped_relu2_val(b3, cs);
      }
      out[row0] = a0; out[ulong(N) + row0] = a1; out[2ul * N + row0] = a2; out[3ul * N + row0] = a3;
      if (has1) { out[row1] = b0; out[ulong(N) + row1] = b1; out[2ul * N + row1] = b2; out[3ul * N + row1] = b3; }
    }
    return;
  }
  // General fallback for n_tok = 2, 5..15 in chunks of 4
  for (uint t0 = 0u; t0 < n_tok; t0 += 4u) {
    uint rem = n_tok - t0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (uint g = g_sub16; g < ngrp; g += 16u) {
      uint idx = (g << 1) + l2;
      uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
      float sc0 = float(sr0[g]), bi0 = float(br0[g]);
      float sc1 = float(sr1[g]), bi1 = float(br1[g]);
      uint base4 = (g << 4) + (l2 << 3);
      #define M5_Q4_G(COMP, OFF) { \
        float4 w0l = m5_nib4_lo(qw0.COMP) * sc0 + bi0, w0h = m5_nib4_hi(qw0.COMP) * sc0 + bi0; \
        float4 w1l = m5_nib4_lo(qw1.COMP) * sc1 + bi1, w1h = m5_nib4_hi(qw1.COMP) * sc1 + bi1; \
        ulong o0 = ulong(t0) * k4 + base4 + OFF; \
        float4 x0 = x4[o0], x1 = x4[o0 + 1u]; \
        a0 += dot(w0l, x0) + dot(w0h, x1); b0 += dot(w1l, x0) + dot(w1h, x1); \
        if (rem > 1u) { x0 = x4[o0 + k4]; x1 = x4[o0 + k4 + 1u]; a1 += dot(w0l, x0) + dot(w0h, x1); b1 += dot(w1l, x0) + dot(w1h, x1); } \
        if (rem > 2u) { x0 = x4[o0 + 2ul * k4]; x1 = x4[o0 + 2ul * k4 + 1u]; a2 += dot(w0l, x0) + dot(w0h, x1); b2 += dot(w1l, x0) + dot(w1h, x1); } \
        if (rem > 3u) { x0 = x4[o0 + 3ul * k4]; x1 = x4[o0 + 3ul * k4 + 1u]; a3 += dot(w0l, x0) + dot(w0h, x1); b3 += dot(w1l, x0) + dot(w1h, x1); } \
      }
      M5_Q4_G(x, 0u); M5_Q4_G(y, 2u); M5_Q4_G(z, 4u); M5_Q4_G(w, 6u);
      #undef M5_Q4_G
    }
    a0 = simd_sum(a0); b0 = simd_sum(b0);
    if (rem > 1u) { a1 = simd_sum(a1); b1 = simd_sum(b1); }
    if (rem > 2u) { a2 = simd_sum(a2); b2 = simd_sum(b2); }
    if (rem > 3u) { a3 = simd_sum(a3); b3 = simd_sum(b3); }
    if (li == 0u) {
      if (do_cr2) {
        a0 = m5_clamped_relu2_val(a0, cs); b0 = m5_clamped_relu2_val(b0, cs);
        if (rem > 1u) { a1 = m5_clamped_relu2_val(a1, cs); b1 = m5_clamped_relu2_val(b1, cs); }
        if (rem > 2u) { a2 = m5_clamped_relu2_val(a2, cs); b2 = m5_clamped_relu2_val(b2, cs); }
        if (rem > 3u) { a3 = m5_clamped_relu2_val(a3, cs); b3 = m5_clamped_relu2_val(b3, cs); }
      }
      out[ulong(t0) * N + row0] = a0; if (has1) out[ulong(t0) * N + row1] = b0;
      if (rem > 1u) { out[ulong(t0 + 1u) * N + row0] = a1; if (has1) out[ulong(t0 + 1u) * N + row1] = b1; }
      if (rem > 2u) { out[ulong(t0 + 2u) * N + row0] = a2; if (has1) out[ulong(t0 + 2u) * N + row1] = b2; }
      if (rem > 3u) { out[ulong(t0 + 3u) * N + row0] = a3; if (has1) out[ulong(t0 + 3u) * N + row1] = b3; }
    }
  }
}

// 2-row/simdgroup (8 rows/TG) fused Q4 QKVG for n_tok = 1, 3, 4, 5, 6, 8.
// Grid: gx = 128, gy = (qd + kd + vd + od + 7) / 8, tg = 128. p: K, q_dim, k_dim, v_dim, o_dim, n_tok
kernel void m5_qkvg_q4_b2(device const float *x [[buffer(0)]],
                          device const uchar *wq [[buffer(1)]], device const half *sq [[buffer(2)]], device const half *bq [[buffer(3)]],
                          device const uchar *wk [[buffer(4)]], device const half *sk [[buffer(5)]], device const half *bk [[buffer(6)]],
                          device const uchar *wv [[buffer(7)]], device const half *sv [[buffer(8)]], device const half *bv [[buffer(9)]],
                          device const uchar *wg [[buffer(10)]], device const half *sg_ [[buffer(11)]], device const half *bg [[buffer(12)]],
                          device float *oq [[buffer(13)]], device float *ok [[buffer(14)]],
                          device float *ov [[buffer(15)]], device float *og [[buffer(16)]],
                          constant uint *p [[buffer(30)]],
                          uint2 gt [[thread_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], qd = p[1], kd = p[2], vd = p[3], od = p[4], n_tok = p[5];
  uint tot = qd + kd + vd + od;
  uint gr0 = gt.y * 8u + sg * 2u;
  if (gr0 >= tot) return;
  const device uchar *w; const device half *s; const device half *b; device float *out;
  uint row0, N;
  if (gr0 < qd) { w = wq; s = sq; b = bq; out = oq; row0 = gr0; N = qd; }
  else if (gr0 < qd + kd) { w = wk; s = sk; b = bk; out = ok; row0 = gr0 - qd; N = kd; }
  else if (gr0 < qd + kd + vd) { w = wv; s = sv; b = bv; out = ov; row0 = gr0 - qd - kd; N = vd; }
  else { w = wg; s = sg_; b = bg; out = og; row0 = gr0 - qd - kd - vd; N = od; }
  uint row1 = min(row0 + 1u, N - 1u);
  bool has1 = (row0 + 1u) < N;
  uint ngrp = K >> 6;
  uint k4 = K >> 2;
  ulong row_b = ulong(K >> 1);
  const device uint4 *w16_0 = (const device uint4 *)(w + ulong(row0) * row_b);
  const device uint4 *w16_1 = (const device uint4 *)(w + ulong(row1) * row_b);
  const device half *sr0 = s + ulong(row0) * ngrp, *br0 = b + ulong(row0) * ngrp;
  const device half *sr1 = s + ulong(row1) * ngrp, *br1 = b + ulong(row1) * ngrp;
  const device float4 *x4 = (const device float4 *)x;
  uint g_sub16 = li >> 1;
  uint l2 = li & 1u;

  if (n_tok == 1u) {
    float a0 = 0.0f, b0 = 0.0f;
    for (uint g = g_sub16; g < ngrp; g += 16u) {
      uint idx = (g << 1) + l2;
      uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
      float sc0 = float(sr0[g]), bi0 = float(br0[g]);
      float sc1 = float(sr1[g]), bi1 = float(br1[g]);
      uint base4 = (g << 4) + (l2 << 3);
      #define M5_QQ1(COMP, OFF) { \
        float4 vx0 = x4[base4 + OFF], vx1 = x4[base4 + OFF + 1u]; \
        a0 += dot(m5_nib4_lo(qw0.COMP) * sc0 + bi0, vx0) + dot(m5_nib4_hi(qw0.COMP) * sc0 + bi0, vx1); \
        b0 += dot(m5_nib4_lo(qw1.COMP) * sc1 + bi1, vx0) + dot(m5_nib4_hi(qw1.COMP) * sc1 + bi1, vx1); \
      }
      M5_QQ1(x, 0u); M5_QQ1(y, 2u); M5_QQ1(z, 4u); M5_QQ1(w, 6u);
      #undef M5_QQ1
    }
    a0 = simd_sum(a0); b0 = simd_sum(b0);
    if (li == 0u) { out[row0] = a0; if (has1) out[row1] = b0; }
    return;
  }
  if (n_tok == 2u) {
    float a0 = 0.0f, a1 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f;
    for (uint g = g_sub16; g < ngrp; g += 16u) {
      uint idx = (g << 1) + l2;
      uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
      float sc0 = float(sr0[g]), bi0 = float(br0[g]);
      float sc1 = float(sr1[g]), bi1 = float(br1[g]);
      uint base4 = (g << 4) + (l2 << 3);
      #define M5_QQ2(COMP, OFF) { \
        float4 x00 = x4[base4 + OFF], x01 = x4[base4 + OFF + 1u]; \
        float4 x10 = x4[k4 + base4 + OFF], x11 = x4[k4 + base4 + OFF + 1u]; \
        float4 w0l = m5_nib4_lo(qw0.COMP) * sc0 + bi0, w0h = m5_nib4_hi(qw0.COMP) * sc0 + bi0; \
        float4 w1l = m5_nib4_lo(qw1.COMP) * sc1 + bi1, w1h = m5_nib4_hi(qw1.COMP) * sc1 + bi1; \
        a0 += dot(w0l, x00) + dot(w0h, x01); a1 += dot(w0l, x10) + dot(w0h, x11); \
        b0 += dot(w1l, x00) + dot(w1h, x01); b1 += dot(w1l, x10) + dot(w1h, x11); \
      }
      M5_QQ2(x, 0u); M5_QQ2(y, 2u); M5_QQ2(z, 4u); M5_QQ2(w, 6u);
      #undef M5_QQ2
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    b0 = simd_sum(b0); b1 = simd_sum(b1);
    if (li == 0u) {
      out[row0] = a0; out[ulong(N) + row0] = a1;
      if (has1) { out[row1] = b0; out[ulong(N) + row1] = b1; }
    }
    return;
  }
  if (n_tok == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
    for (uint g = g_sub16; g < ngrp; g += 16u) {
      uint idx = (g << 1) + l2;
      uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
      float sc0 = float(sr0[g]), bi0 = float(br0[g]);
      float sc1 = float(sr1[g]), bi1 = float(br1[g]);
      uint base4 = (g << 4) + (l2 << 3);
      #define M5_QQ3(COMP, OFF) { \
        float4 x00 = x4[base4 + OFF], x10 = x4[k4 + base4 + OFF], x20 = x4[2ul * k4 + base4 + OFF]; \
        float4 x01 = x4[base4 + OFF + 1u], x11 = x4[k4 + base4 + OFF + 1u], x21 = x4[2ul * k4 + base4 + OFF + 1u]; \
        float4 w0l = m5_nib4_lo(qw0.COMP) * sc0 + bi0, w0h = m5_nib4_hi(qw0.COMP) * sc0 + bi0; \
        float4 w1l = m5_nib4_lo(qw1.COMP) * sc1 + bi1, w1h = m5_nib4_hi(qw1.COMP) * sc1 + bi1; \
        a0 += dot(w0l, x00) + dot(w0h, x01); a1 += dot(w0l, x10) + dot(w0h, x11); a2 += dot(w0l, x20) + dot(w0h, x21); \
        b0 += dot(w1l, x00) + dot(w1h, x01); b1 += dot(w1l, x10) + dot(w1h, x11); b2 += dot(w1l, x20) + dot(w1h, x21); \
      }
      M5_QQ3(x, 0u); M5_QQ3(y, 2u); M5_QQ3(z, 4u); M5_QQ3(w, 6u);
      #undef M5_QQ3
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2);
    if (li == 0u) {
      out[row0] = a0; out[ulong(N) + row0] = a1; out[2ul * N + row0] = a2;
      if (has1) { out[row1] = b0; out[ulong(N) + row1] = b1; out[2ul * N + row1] = b2; }
    }
    return;
  }
  if (n_tok == 4u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (uint g = g_sub16; g < ngrp; g += 16u) {
      uint idx = (g << 1) + l2;
      uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
      float sc0 = float(sr0[g]), bi0 = float(br0[g]);
      float sc1 = float(sr1[g]), bi1 = float(br1[g]);
      uint base4 = (g << 4) + (l2 << 3);
      #define M5_QQ4(COMP, OFF) { \
        float4 x00 = x4[base4 + OFF], x10 = x4[k4 + base4 + OFF], x20 = x4[2ul * k4 + base4 + OFF], x30 = x4[3ul * k4 + base4 + OFF]; \
        float4 x01 = x4[base4 + OFF + 1u], x11 = x4[k4 + base4 + OFF + 1u], x21 = x4[2ul * k4 + base4 + OFF + 1u], x31 = x4[3ul * k4 + base4 + OFF + 1u]; \
        float4 w0l = m5_nib4_lo(qw0.COMP) * sc0 + bi0, w0h = m5_nib4_hi(qw0.COMP) * sc0 + bi0; \
        float4 w1l = m5_nib4_lo(qw1.COMP) * sc1 + bi1, w1h = m5_nib4_hi(qw1.COMP) * sc1 + bi1; \
        a0 += dot(w0l, x00) + dot(w0h, x01); a1 += dot(w0l, x10) + dot(w0h, x11); a2 += dot(w0l, x20) + dot(w0h, x21); a3 += dot(w0l, x30) + dot(w0h, x31); \
        b0 += dot(w1l, x00) + dot(w1h, x01); b1 += dot(w1l, x10) + dot(w1h, x11); b2 += dot(w1l, x20) + dot(w1h, x21); b3 += dot(w1l, x30) + dot(w1h, x31); \
      }
      M5_QQ4(x, 0u); M5_QQ4(y, 2u); M5_QQ4(z, 4u); M5_QQ4(w, 6u);
      #undef M5_QQ4
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2); b3 = simd_sum(b3);
    if (li == 0u) {
      out[row0] = a0; out[ulong(N) + row0] = a1; out[2ul * N + row0] = a2; out[3ul * N + row0] = a3;
      if (has1) { out[row1] = b0; out[ulong(N) + row1] = b1; out[2ul * N + row1] = b2; out[3ul * N + row1] = b3; }
    }
    return;
  }
  for (uint t0 = 0u; t0 < n_tok; t0 += 4u) {
    uint rem = n_tok - t0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (uint g = g_sub16; g < ngrp; g += 16u) {
      uint idx = (g << 1) + l2;
      uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
      float sc0 = float(sr0[g]), bi0 = float(br0[g]);
      float sc1 = float(sr1[g]), bi1 = float(br1[g]);
      uint base4 = (g << 4) + (l2 << 3);
      #define M5_QQG(COMP, OFF) { \
        float4 w0l = m5_nib4_lo(qw0.COMP) * sc0 + bi0, w0h = m5_nib4_hi(qw0.COMP) * sc0 + bi0; \
        float4 w1l = m5_nib4_lo(qw1.COMP) * sc1 + bi1, w1h = m5_nib4_hi(qw1.COMP) * sc1 + bi1; \
        ulong o0 = ulong(t0) * k4 + base4 + OFF; \
        float4 x0 = x4[o0], x1 = x4[o0 + 1u]; \
        a0 += dot(w0l, x0) + dot(w0h, x1); b0 += dot(w1l, x0) + dot(w1h, x1); \
        if (rem > 1u) { x0 = x4[o0 + k4]; x1 = x4[o0 + k4 + 1u]; a1 += dot(w0l, x0) + dot(w0h, x1); b1 += dot(w1l, x0) + dot(w1h, x1); } \
        if (rem > 2u) { x0 = x4[o0 + 2ul * k4]; x1 = x4[o0 + 2ul * k4 + 1u]; a2 += dot(w0l, x0) + dot(w0h, x1); b2 += dot(w1l, x0) + dot(w1h, x1); } \
        if (rem > 3u) { x0 = x4[o0 + 3ul * k4]; x1 = x4[o0 + 3ul * k4 + 1u]; a3 += dot(w0l, x0) + dot(w0h, x1); b3 += dot(w1l, x0) + dot(w1h, x1); } \
      }
      M5_QQG(x, 0u); M5_QQG(y, 2u); M5_QQG(z, 4u); M5_QQG(w, 6u);
      #undef M5_QQG
    }
    a0 = simd_sum(a0); b0 = simd_sum(b0);
    if (rem > 1u) { a1 = simd_sum(a1); b1 = simd_sum(b1); }
    if (rem > 2u) { a2 = simd_sum(a2); b2 = simd_sum(b2); }
    if (rem > 3u) { a3 = simd_sum(a3); b3 = simd_sum(b3); }
    if (li == 0u) {
      out[ulong(t0) * N + row0] = a0; if (has1) out[ulong(t0) * N + row1] = b0;
      if (rem > 1u) { out[ulong(t0 + 1u) * N + row0] = a1; if (has1) out[ulong(t0 + 1u) * N + row1] = b1; }
      if (rem > 2u) { out[ulong(t0 + 2u) * N + row0] = a2; if (has1) out[ulong(t0 + 2u) * N + row1] = b2; }
      if (rem > 3u) { out[ulong(t0 + 3u) * N + row0] = a3; if (has1) out[ulong(t0 + 3u) * N + row1] = b3; }
    }
  }
}

// Dequantize 4-bit affine (F16 scales/biases, gs=64) -> FP16 [N, K] for prefill qwmmhh.
// 1 thread processes 4 elements (2 packed bytes). p: K, N
kernel void m5_deq4_f16_h(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                          device const half *b [[buffer(2)]], device half4 *out [[buffer(3)]],
                          constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint K = p[0], N = p[1];
  uint k4 = K >> 2;
  if (t >= N * k4) return;
  uint row = t / k4;
  uint col4 = t % k4;
  uint g = col4 >> 4;
  uint ngrp = K >> 6;
  float sc = float(s[ulong(row) * ngrp + g]);
  float bi = float(b[ulong(row) * ngrp + g]);
  ulong bp = ulong(row) * (K >> 1) + (col4 << 1);
  uchar p0 = w[bp], p1 = w[bp + 1u];
  out[t] = half4(float4(float(p0 & 15u), float(p0 >> 4), float(p1 & 15u), float(p1 >> 4)) * sc + bi);
}

// Accumulate per-channel input importance acc[d] += sum_{t=0..n-1} x[t, d]^2 (for imatrix calibration).
// Grid: D threads. p: D, n_tok
kernel void m5_imatrix_accum(device const float *x [[buffer(0)]], device float *acc [[buffer(1)]],
                             constant uint *p [[buffer(30)]], uint d [[thread_position_in_grid]]) {
  uint D = p[0], n_tok = p[1];
  if (d >= D) return;
  float s = 0.0f;
  for (uint t = 0u; t < n_tok; t++) {
    float v = x[ulong(t) * D + d];
    s += v * v;
  }
  acc[d] += s;
}

// GPU imatrix-weighted MSE-clipped Q8 (gs=64, FP16 s/b) -> Q4 (gs=64, FP16 s/b) quantizer.
// 1 simdgroup (32 threads) per 64-elem group, 4 groups/TG. Grid: gx=128, gy=(n_groups+3)/4, tg=128.
// p: n_groups, groups_per_row, use_imp
kernel void m5_q8_to_q4_imatrix(device const uchar *src_w [[buffer(0)]],
                                device const half *src_s [[buffer(1)]],
                                device const half *src_b [[buffer(2)]],
                                device const float *imp [[buffer(3)]],
                                device uchar *dst_w [[buffer(4)]],
                                device half *dst_s [[buffer(5)]],
                                device half *dst_b [[buffer(6)]],
                                constant uint *p [[buffer(30)]],
                                uint2 gt [[thread_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  uint n_groups = p[0], gpr = p[1], use_imp = p[2];
  uint g = gt.y * 4u + sg;
  if (g >= n_groups) return;
  float s8 = float(src_s[g]), b8 = float(src_b[g]);
  ulong base = ulong(g) * 64ul + ulong(lane) * 2ul;
  float v0 = float(src_w[base]) * s8 + b8;
  float v1 = float(src_w[base + 1ul]) * s8 + b8;
  uint col0 = (g % gpr) * 64u + lane * 2u;
  float i0 = (use_imp != 0u) ? max(imp[col0], 1e-8f) : 1.0f;
  float i1 = (use_imp != 0u) ? max(imp[col0 + 1u], 1e-8f) : 1.0f;

  float mn = simd_min(min(v0, v1));
  float mx = simd_max(max(v0, v1));
  float mid = 0.5f * (mn + mx);
  float half_r = 0.5f * (mx - mn);

  float best_err = 1e30f;
  half best_sh = half(0.0f), best_bh = half(mn);
  const float ALPHAS[7] = { 1.0f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.75f };
  for (uint ai = 0u; ai < 7u; ai++) {
    float a = ALPHAS[ai];
    float lo = mid - half_r * a;
    float hi = mid + half_r * a;
    half sh = half((hi - lo) / 15.0f);
    half bh = half(lo);
    float sc = float(sh), bi = float(bh);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    float q0 = clamp(rint((v0 - bi) * inv), 0.0f, 15.0f);
    float q1 = clamp(rint((v1 - bi) * inv), 0.0f, 15.0f);
    float d0 = v0 - (q0 * sc + bi);
    float d1 = v1 - (q1 * sc + bi);
    float err = simd_sum(i0 * d0 * d0 + i1 * d1 * d1);
    if (err < best_err) {
      best_err = err;
      best_sh = sh;
      best_bh = bh;
    }
  }
  float sc = float(best_sh), bi = float(best_bh);
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  uint q0 = uint(clamp(rint((v0 - bi) * inv), 0.0f, 15.0f));
  uint q1 = uint(clamp(rint((v1 - bi) * inv), 0.0f, 15.0f));
  dst_w[ulong(g) * 32ul + ulong(lane)] = uchar((q0 & 15u) | ((q1 & 15u) << 4));
  if (lane == 0u) {
    dst_s[g] = best_sh;
    dst_b[g] = best_bh;
  }
}

// Dequantize 8-bit affine (F16 scales/biases, gs=64) -> FP16 [N, K] for Metal 4 TensorOps qwmmhh.
// 1 thread processes 4 elements. p: K, N
kernel void m5_deq8_f16_h(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                          device const half *b [[buffer(2)]], device half4 *out [[buffer(3)]],
                          constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint K = p[0], N = p[1];
  uint total4 = (N * K) >> 2;
  if (t >= total4) return;
  uint idx = t << 2;
  uint row = idx / K, col = idx % K;
  uint ngrp = K >> 6;
  uint g = col >> 6;
  float sc = float(s[ulong(row) * ngrp + g]);
  float bi = float(b[ulong(row) * ngrp + g]);
  const device uchar *wp = w + idx;
  out[t] = half4(float(wp[0]) * sc + bi, float(wp[1]) * sc + bi,
                 float(wp[2]) * sc + bi, float(wp[3]) * sc + bi);
}

// BF16 matmul (T >= 1): 4 rows per 128-thread TG. p: K, N, n_tok
// Vectorized BF16 matmul (ushort4 = 4 elems/thread, 4x fewer iters). p: K, N, n_tok
kernel void m5_bflin(device const ushort *w [[buffer(0)]], device const float *x [[buffer(1)]],
                     device float *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                     uint2 gt [[thread_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1];
  uint rgrps = (N + 3u) >> 2;
  uint tok = gt.y / rgrps;
  uint row = (gt.y % rgrps) * 4u + sg;
  if (row >= N) return;
  uint k4 = K >> 2;
  const device ushort4 *w4 = (const device ushort4 *)(w + ulong(row) * K);
  const device float4 *x4 = (const device float4 *)(x + ulong(tok) * K);
  float acc = 0.0f;
  for (uint i = li; i < k4; i += 32u) {
    ushort4 bw = w4[i];
    float4 wf = float4(m5_bf(bw.x), m5_bf(bw.y), m5_bf(bw.z), m5_bf(bw.w));
    acc += dot(wf, x4[i]);
  }
  acc = simd_sum(acc);
  if (li == 0u) out[ulong(tok) * N + row] = acc;
}

// Batched BF16 matmul for n_tok = 4 or 5: reads each BF16 weight row ONCE (4x less router/decay traffic!).
// 4 rows/TG, gt.y = (N+3)/4. p: K, N, n_tok
kernel void m5_bflin_b(device const ushort *w [[buffer(0)]], device const float *x [[buffer(1)]],
                       device float *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                       uint2 gt [[thread_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1], n_tok = p[2];
  uint row = gt.y * 4u + sg;
  if (row >= N) return;
  uint k4 = K >> 2;
  const device ushort4 *w4 = (const device ushort4 *)(w + ulong(row) * K);
  const device float4 *x4 = (const device float4 *)x;
  if (n_tok == 8u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint i = li; i < k4; i += 32u) {
      ushort4 bw = w4[i];
      float4 wf = float4(m5_bf(bw.x), m5_bf(bw.y), m5_bf(bw.z), m5_bf(bw.w));
      a0 += dot(wf, x4[i]);
      a1 += dot(wf, x4[k4 + i]);
      a2 += dot(wf, x4[2ul * k4 + i]);
      a3 += dot(wf, x4[3ul * k4 + i]);
      a4 += dot(wf, x4[4ul * k4 + i]);
      a5 += dot(wf, x4[5ul * k4 + i]);
      a6 += dot(wf, x4[6ul * k4 + i]);
      a7 += dot(wf, x4[7ul * k4 + i]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
    if (li == 0u) {
      out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; out[3ul * N + row] = a3;
      out[4ul * N + row] = a4; out[5ul * N + row] = a5; out[6ul * N + row] = a6; out[7ul * N + row] = a7;
    }
    return;
  }
  if (n_tok == 6u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    for (uint i = li; i < k4; i += 32u) {
      ushort4 bw = w4[i];
      float4 wf = float4(m5_bf(bw.x), m5_bf(bw.y), m5_bf(bw.z), m5_bf(bw.w));
      a0 += dot(wf, x4[i]);
      a1 += dot(wf, x4[k4 + i]);
      a2 += dot(wf, x4[2ul * k4 + i]);
      a3 += dot(wf, x4[3ul * k4 + i]);
      a4 += dot(wf, x4[4ul * k4 + i]);
      a5 += dot(wf, x4[5ul * k4 + i]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3); a4 = simd_sum(a4); a5 = simd_sum(a5);
    if (li == 0u) {
      out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2;
      out[3ul * N + row] = a3; out[4ul * N + row] = a4; out[5ul * N + row] = a5;
    }
    return;
  }
  if (n_tok == 1u) {
    float a0 = 0.0f;
    for (uint i = li; i < k4; i += 32u) {
      ushort4 bw = w4[i];
      float4 wf = float4(m5_bf(bw.x), m5_bf(bw.y), m5_bf(bw.z), m5_bf(bw.w));
      a0 += dot(wf, x4[i]);
    }
    a0 = simd_sum(a0);
    if (li == 0u) out[row] = a0;
    return;
  }
  if (n_tok == 2u) {
    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = li; i < k4; i += 32u) {
      ushort4 bw = w4[i];
      float4 wf = float4(m5_bf(bw.x), m5_bf(bw.y), m5_bf(bw.z), m5_bf(bw.w));
      a0 += dot(wf, x4[i]);
      a1 += dot(wf, x4[k4 + i]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (li == 0u) { out[row] = a0; out[ulong(N) + row] = a1; }
    return;
  }
  if (n_tok == 7u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f;
    for (uint i = li; i < k4; i += 32u) {
      ushort4 bw = w4[i];
      float4 wf = float4(m5_bf(bw.x), m5_bf(bw.y), m5_bf(bw.z), m5_bf(bw.w));
      a0 += dot(wf, x4[i]); a1 += dot(wf, x4[k4 + i]); a2 += dot(wf, x4[2ul * k4 + i]); a3 += dot(wf, x4[3ul * k4 + i]);
      a4 += dot(wf, x4[4ul * k4 + i]); a5 += dot(wf, x4[5ul * k4 + i]); a6 += dot(wf, x4[6ul * k4 + i]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6);
    if (li == 0u) {
      out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; out[3ul * N + row] = a3;
      out[4ul * N + row] = a4; out[5ul * N + row] = a5; out[6ul * N + row] = a6;
    }
    return;
  }
  if (n_tok == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint i = li; i < k4; i += 32u) {
      ushort4 bw = w4[i];
      float4 wf = float4(m5_bf(bw.x), m5_bf(bw.y), m5_bf(bw.z), m5_bf(bw.w));
      a0 += dot(wf, x4[i]);
      a1 += dot(wf, x4[k4 + i]);
      a2 += dot(wf, x4[2ul * k4 + i]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    if (li == 0u) { out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; }
    return;
  }
  if (n_tok == 5u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    for (uint i = li; i < k4; i += 32u) {
      ushort4 bw = w4[i];
      float4 wf = float4(m5_bf(bw.x), m5_bf(bw.y), m5_bf(bw.z), m5_bf(bw.w));
      a0 += dot(wf, x4[i]);
      a1 += dot(wf, x4[k4 + i]);
      a2 += dot(wf, x4[2ul * k4 + i]);
      a3 += dot(wf, x4[3ul * k4 + i]);
      a4 += dot(wf, x4[4ul * k4 + i]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3); a4 = simd_sum(a4);
    if (li == 0u) {
      out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; out[3ul * N + row] = a3; out[4ul * N + row] = a4;
    }
    return;
  }
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint i = li; i < k4; i += 32u) {
    ushort4 bw = w4[i];
    float4 wf = float4(m5_bf(bw.x), m5_bf(bw.y), m5_bf(bw.z), m5_bf(bw.w));
    a0 += dot(wf, x4[i]);
    a1 += dot(wf, x4[k4 + i]);
    a2 += dot(wf, x4[2ul * k4 + i]);
    a3 += dot(wf, x4[3ul * k4 + i]);
  }
  a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
  if (li == 0u) {
    out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; out[3ul * N + row] = a3;
  }
}

// Fused 2-matrix BF16 batched matmul (w_decay + w_beta on GDP layers, -32 dispatches/pass!).
// 4 rows/TG, gy = (N1 + N2 + 3) / 4. p: K, N1, N2, n_tok
kernel void m5_bflin2_b(device const ushort *w1 [[buffer(0)]], device const ushort *w2 [[buffer(1)]],
                        device const float *x [[buffer(2)]], device float *out1 [[buffer(3)]],
                        device float *out2 [[buffer(4)]], constant uint *p [[buffer(30)]],
                        uint2 gt [[thread_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N1 = p[1], N2 = p[2], n_tok = p[3];
  uint r = gt.y * 4u + sg;
  if (r >= N1 + N2) return;
  const device ushort *w = (r < N1) ? w1 : w2;
  device float *out = (r < N1) ? out1 : out2;
  uint row = (r < N1) ? r : (r - N1);
  uint N = (r < N1) ? N1 : N2;
  uint k4 = K >> 2;
  const device ushort4 *w4 = (const device ushort4 *)(w + ulong(row) * K);
  const device float4 *x4 = (const device float4 *)x;
  if (n_tok == 1u) {
    float a0 = 0.0f;
    for (uint i = li; i < k4; i += 32u) {
      ushort4 bw = w4[i];
      float4 wf = float4(m5_bf(bw.x), m5_bf(bw.y), m5_bf(bw.z), m5_bf(bw.w));
      a0 += dot(wf, x4[i]);
    }
    a0 = simd_sum(a0);
    if (li == 0u) out[row] = a0;
    return;
  }
  if (n_tok == 2u) {
    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = li; i < k4; i += 32u) {
      ushort4 bw = w4[i];
      float4 wf = float4(m5_bf(bw.x), m5_bf(bw.y), m5_bf(bw.z), m5_bf(bw.w));
      a0 += dot(wf, x4[i]);
      a1 += dot(wf, x4[k4 + i]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (li == 0u) { out[row] = a0; out[ulong(N) + row] = a1; }
    return;
  }
  if (n_tok == 7u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f;
    for (uint i = li; i < k4; i += 32u) {
      ushort4 bw = w4[i];
      float4 wf = float4(m5_bf(bw.x), m5_bf(bw.y), m5_bf(bw.z), m5_bf(bw.w));
      a0 += dot(wf, x4[i]); a1 += dot(wf, x4[k4 + i]); a2 += dot(wf, x4[2ul * k4 + i]); a3 += dot(wf, x4[3ul * k4 + i]);
      a4 += dot(wf, x4[4ul * k4 + i]); a5 += dot(wf, x4[5ul * k4 + i]); a6 += dot(wf, x4[6ul * k4 + i]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6);
    if (li == 0u) {
      out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; out[3ul * N + row] = a3;
      out[4ul * N + row] = a4; out[5ul * N + row] = a5; out[6ul * N + row] = a6;
    }
    return;
  }
  if (n_tok == 3u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint i = li; i < k4; i += 32u) {
      ushort4 bw = w4[i];
      float4 wf = float4(m5_bf(bw.x), m5_bf(bw.y), m5_bf(bw.z), m5_bf(bw.w));
      a0 += dot(wf, x4[i]);
      a1 += dot(wf, x4[k4 + i]);
      a2 += dot(wf, x4[2ul * k4 + i]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    if (li == 0u) { out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; }
    return;
  }
  if (n_tok == 4u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = li; i < k4; i += 32u) {
      ushort4 bw = w4[i];
      float4 wf = float4(m5_bf(bw.x), m5_bf(bw.y), m5_bf(bw.z), m5_bf(bw.w));
      a0 += dot(wf, x4[i]);
      a1 += dot(wf, x4[k4 + i]);
      a2 += dot(wf, x4[2ul * k4 + i]);
      a3 += dot(wf, x4[3ul * k4 + i]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (li == 0u) {
      out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; out[3ul * N + row] = a3;
    }
    return;
  }
  if (n_tok == 5u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    for (uint i = li; i < k4; i += 32u) {
      ushort4 bw = w4[i];
      float4 wf = float4(m5_bf(bw.x), m5_bf(bw.y), m5_bf(bw.z), m5_bf(bw.w));
      a0 += dot(wf, x4[i]);
      a1 += dot(wf, x4[k4 + i]);
      a2 += dot(wf, x4[2ul * k4 + i]);
      a3 += dot(wf, x4[3ul * k4 + i]);
      a4 += dot(wf, x4[4ul * k4 + i]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3); a4 = simd_sum(a4);
    if (li == 0u) {
      out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; out[3ul * N + row] = a3; out[4ul * N + row] = a4;
    }
    return;
  }
  if (n_tok == 6u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    for (uint i = li; i < k4; i += 32u) {
      ushort4 bw = w4[i];
      float4 wf = float4(m5_bf(bw.x), m5_bf(bw.y), m5_bf(bw.z), m5_bf(bw.w));
      a0 += dot(wf, x4[i]);
      a1 += dot(wf, x4[k4 + i]);
      a2 += dot(wf, x4[2ul * k4 + i]);
      a3 += dot(wf, x4[3ul * k4 + i]);
      a4 += dot(wf, x4[4ul * k4 + i]);
      a5 += dot(wf, x4[5ul * k4 + i]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3); a4 = simd_sum(a4); a5 = simd_sum(a5);
    if (li == 0u) {
      out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2;
      out[3ul * N + row] = a3; out[4ul * N + row] = a4; out[5ul * N + row] = a5;
    }
    return;
  }
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (uint i = li; i < k4; i += 32u) {
    ushort4 bw = w4[i];
    float4 wf = float4(m5_bf(bw.x), m5_bf(bw.y), m5_bf(bw.z), m5_bf(bw.w));
    a0 += dot(wf, x4[i]);
    a1 += dot(wf, x4[k4 + i]);
    a2 += dot(wf, x4[2ul * k4 + i]);
    a3 += dot(wf, x4[3ul * k4 + i]);
    a4 += dot(wf, x4[4ul * k4 + i]);
    a5 += dot(wf, x4[5ul * k4 + i]);
    a6 += dot(wf, x4[6ul * k4 + i]);
    a7 += dot(wf, x4[7ul * k4 + i]);
  }
  a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
  a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
  if (li == 0u) {
    out[row] = a0; out[ulong(N) + row] = a1; out[2ul * N + row] = a2; out[3ul * N + row] = a3;
    out[4ul * N + row] = a4; out[5ul * N + row] = a5; out[6ul * N + row] = a6; out[7ul * N + row] = a7;
  }
}

// GDP causal depthwise conv1d (K=4) + SiLU + state update for T >= 1 tokens.
// 1 thread per channel c in 0..C-1. x: [T, C], st: [3, C], w: BF16 [C, 4], out: [T, C].
// p: C, T
kernel void m5_gdp_conv_silu(device const float *x [[buffer(0)]], device float *st [[buffer(1)]],
                             device const ushort *w [[buffer(2)]], device float *out [[buffer(3)]],
                             constant uint *p [[buffer(30)]], uint c [[thread_position_in_grid]]) {
  uint C = p[0], T = p[1];
  if (c >= C) return;
  float s0 = st[c];
  float s1 = st[C + c];
  float s2 = st[2u * C + c];
  float w0 = m5_bf(w[c * 4u + 0u]);
  float w1 = m5_bf(w[c * 4u + 1u]);
  float w2 = m5_bf(w[c * 4u + 2u]);
  float w3 = m5_bf(w[c * 4u + 3u]);
  for (uint t = 0; t < T; t++) {
    float xt = x[ulong(t) * C + c];
    float acc = s0 * w0 + s1 * w1 + s2 * w2 + xt * w3;
    out[ulong(t) * C + c] = m5_silu(acc);
    s0 = s1;
    s1 = s2;
    s2 = xt;
  }
  st[c] = s0;
  st[C + c] = s1;
  st[2u * C + c] = s2;
}

// Fused GDP Householder SSM (nh=3, kd=128, vd=64) for T >= 1 tokens!
// 1 simdgroup (32 threads) per (head h, value row v); each thread holds 4 floats of S[h, v, 0..127]
// in registers across the entire chunk T!
// q_c: [T, H*kd], k_c: [T, H*nh*kd], v_c: [T, H*nh*vd], decay: [T, H], beta_raw: [T, H*nh],
// 4-v-row tiled Gated Delta Product SSM: 1 simdgroup (32 threads) handles (h, v0..v0+3),
// amortizing q_c/k_c DRAM loads and L2-norm simd_sum reductions 4x across all 32 GDP layers!
// A_log: BF16 [H], dt_bias: BF16 [H], S: [H, vd, kd], out: [T, H*vd]
// p: H, kd, vd, nh, T, has_lb, lb_bits
kernel void m5_gdp_ssm(device const float *q_c [[buffer(0)]], device const float *k_c [[buffer(1)]],
                       device const float *v_c [[buffer(2)]], device const float *decay [[buffer(3)]],
                       device const float *beta_raw [[buffer(4)]], device const ushort *A_log [[buffer(5)]],
                       device const ushort *dt_bias [[buffer(6)]], device float *S [[buffer(7)]],
                       device float *out [[buffer(8)]], constant uint *p [[buffer(30)]],
                       uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint H = p[0], kd = p[1], vd = p[2], nh = p[3], T = p[4], has_lb = p[5];
  float lb = as_type<float>(p[6]);
  uint vblocks = (vd + 3u) >> 2;
  uint hv = gt.y;
  uint h = hv / vblocks;
  uint v0 = (hv % vblocks) << 2;
  if (h >= H || v0 >= vd) return;
  uint k_off = li * 4u;
  bool h1 = (v0 + 1u) < vd, h2 = (v0 + 2u) < vd, h3 = (v0 + 3u) < vd;
  device float *sp0 = S + (ulong(h) * vd + v0) * kd + k_off;
  device float *sp1 = h1 ? (sp0 + kd) : sp0;
  device float *sp2 = h2 ? (sp0 + 2ul * kd) : sp0;
  device float *sp3 = h3 ? (sp0 + 3ul * kd) : sp0;
  float4 sv0 = float4(sp0[0], sp0[1], sp0[2], sp0[3]);
  float4 sv1 = h1 ? float4(sp1[0], sp1[1], sp1[2], sp1[3]) : float4(0.0f);
  float4 sv2 = h2 ? float4(sp2[0], sp2[1], sp2[2], sp2[3]) : float4(0.0f);
  float4 sv3 = h3 ? float4(sp3[0], sp3[1], sp3[2], sp3[3]) : float4(0.0f);
  float neg_exp_A = -exp(m5_bf(A_log[h]));
  float dtb = m5_bf(dt_bias[h]);
  float q_scale = rsqrt(float(kd));

  for (uint t = 0; t < T; t++) {
    float g = neg_exp_A * m5_softplus(decay[ulong(t) * H + h] + dtb);
    if (has_lb != 0u && g < lb) g = lb;
    float eg = exp(g);
    sv0 *= eg; sv1 *= eg; sv2 *= eg; sv3 *= eg;

    for (uint u = 0; u < nh; u++) {
      const device float *kp = k_c + ((ulong(t) * H + h) * nh + u) * kd + k_off;
      float4 ku = float4(kp[0], kp[1], kp[2], kp[3]);
      float kn2 = simd_sum(dot(ku, ku));
      ku *= rsqrt(kn2 + 1e-12f);
      float bu = 1.0f / (1.0f + exp(-beta_raw[(ulong(t) * H + h) * nh + u]));
      ulong vbase = ((ulong(t) * H + h) * nh + u) * vd + v0;
      sv0 += (v_c[vbase] - simd_sum(dot(sv0, ku))) * bu * ku;
      if (h1) sv1 += (v_c[vbase + 1u] - simd_sum(dot(sv1, ku))) * bu * ku;
      if (h2) sv2 += (v_c[vbase + 2u] - simd_sum(dot(sv2, ku))) * bu * ku;
      if (h3) sv3 += (v_c[vbase + 3u] - simd_sum(dot(sv3, ku))) * bu * ku;
    }

    const device float *qp = q_c + (ulong(t) * H + h) * kd + k_off;
    float4 qu = float4(qp[0], qp[1], qp[2], qp[3]);
    float qn2 = simd_sum(dot(qu, qu));
    qu *= rsqrt(qn2 + 1e-12f);
    float o0 = simd_sum(dot(sv0, qu)) * q_scale;
    float o1 = h1 ? (simd_sum(dot(sv1, qu)) * q_scale) : 0.0f;
    float o2 = h2 ? (simd_sum(dot(sv2, qu)) * q_scale) : 0.0f;
    float o3 = h3 ? (simd_sum(dot(sv3, qu)) * q_scale) : 0.0f;
    if (li == 0u) {
      ulong obase = (ulong(t) * H + h) * vd + v0;
      out[obase] = o0;
      if (h1) out[obase + 1u] = o1;
      if (h2) out[obase + 2u] = o2;
      if (h3) out[obase + 3u] = o3;
    }
  }

  sp0[0] = sv0.x; sp0[1] = sv0.y; sp0[2] = sv0.z; sp0[3] = sv0.w;
  if (h1) { sp1[0] = sv1.x; sp1[1] = sv1.y; sp1[2] = sv1.z; sp1[3] = sv1.w; }
  if (h2) { sp2[0] = sv2.x; sp2[1] = sv2.y; sp2[2] = sv2.z; sp2[3] = sv2.w; }
  if (h3) { sp3[0] = sv3.x; sp3[1] = sv3.y; sp3[2] = sv3.z; sp3[3] = sv3.w; }
}

// RMSNormGated(norm_before_gate=False, group_size=vd=64):
// 1 simdgroup (32 threads) per (t, h); each thread handles 2 elements of vd=64.
// p: H, vd, eps_bits
kernel void m5_gnorm_silu(device const float *o [[buffer(0)]], device const float *gate [[buffer(1)]],
                          device const ushort *w [[buffer(2)]], device float *out [[buffer(3)]],
                          constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                          uint li [[thread_index_in_simdgroup]]) {
  uint H = p[0], vd = p[1];
  float eps = as_type<float>(p[2]);
  uint th = gt.y;
  uint tok = th / H, h = th % H;
  uint base = (tok * H + h) * vd;
  uint wbase = h * vd;
  float ss = 0.0f;
  float v0 = 0.0f, v1 = 0.0f;
  uint i0 = li, i1 = li + 32u;
  if (i0 < vd) {
    v0 = o[base + i0] * m5_silu(gate[base + i0]);
    ss += v0 * v0;
  }
  if (i1 < vd) {
    v1 = o[base + i1] * m5_silu(gate[base + i1]);
    ss += v1 * v1;
  }
  float inv = rsqrt(simd_sum(ss) / float(vd) + eps);
  if (i0 < vd) out[base + i0] = v0 * inv * m5_bf(w[wbase + i0]);
  if (i1 < vd) out[base + i1] = v1 * inv * m5_bf(w[wbase + i1]);
}

// Write NoPE MQA (n_kv=1, hd=256) K and V into FP16 KV cache at positions p0..p0+T-1.
// p: hd, p0, T
kernel void m5_dsa_kv_write(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                            device half *k16 [[buffer(2)]], device half *v16 [[buffer(3)]],
                            constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint hd = p[0], p0 = p[1], T = p[2];
  if (t >= T * hd) return;
  uint tok = t / hd, d = t % hd;
  ulong dst = ulong(p0 + tok) * hd + d;
  k16[dst] = half(k[t]);
  v16[dst] = half(v[t]);
}

// Causal NoPE MQA attention (n_kv=1, n_heads=16, hd=256) for T >= 1 tokens.
// 1 simdgroup (32 threads) per (t, head); each thread holds 8 elements of Q and Acc in registers.
// p: n_heads, hd, p0, scale_bits
kernel void m5_dsa_attend(device const float *q [[buffer(0)]], device const half *k16 [[buffer(1)]],
                          device const half *v16 [[buffer(2)]], device float *out [[buffer(3)]],
                          constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                          uint li [[thread_index_in_simdgroup]]) {
  uint nh = p[0], hd = p[1], p0 = p[2];
  float scale = as_type<float>(p[3]);
  uint th = gt.y;
  uint tok = th / nh, head = th % nh;
  uint lim = p0 + tok + 1u;
  const device float *qp = q + (ulong(tok) * nh + head) * hd + li * 8u;
  float4 q0 = float4(qp[0], qp[1], qp[2], qp[3]);
  float4 q1 = float4(qp[4], qp[5], qp[6], qp[7]);
  float4 a0 = float4(0.0f), a1 = float4(0.0f);
  float m = -INFINITY;
  float l = 0.0f;
  for (uint j = 0; j < lim; j++) {
    const device half *kp = k16 + ulong(j) * hd + li * 8u;
    float4 k0 = float4(float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3]));
    float4 k1 = float4(float(kp[4]), float(kp[5]), float(kp[6]), float(kp[7]));
    float sc = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
    float mn = sc > m ? sc : m;
    float alpha = exp(m - mn);
    float w = exp(sc - mn);
    const device half *vp = v16 + ulong(j) * hd + li * 8u;
    float4 v0 = float4(float(vp[0]), float(vp[1]), float(vp[2]), float(vp[3]));
    float4 v1 = float4(float(vp[4]), float(vp[5]), float(vp[6]), float(vp[7]));
    a0 = a0 * alpha + v0 * w;
    a1 = a1 * alpha + v1 * w;
    l = l * alpha + w;
    m = mn;
  }
  float inv_l = 1.0f / l;
  device float *op = out + (ulong(tok) * nh + head) * hd + li * 8u;
  a0 *= inv_l; a1 *= inv_l;
  op[0] = a0.x; op[1] = a0.y; op[2] = a0.z; op[3] = a0.w;
  op[4] = a1.x; op[5] = a1.y; op[6] = a1.z; op[7] = a1.w;
}

// Split-K FlashDecoding for T=1..8 NoPE MQA (n_kv=1, n_heads=16, hd=256) across S=8 splits.
// part_o: [T, nh, splits, hd], part_ml: [T, nh, splits, 2]. p: nh, hd, p0, splits, scale_bits
kernel void m5_dsa_attend_split(device const float *q [[buffer(0)]], device const half *k16 [[buffer(1)]],
                                device const half *v16 [[buffer(2)]], device float *part_o [[buffer(3)]],
                                device float *part_ml [[buffer(4)]], constant uint *p [[buffer(30)]],
                                uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint nh = p[0], hd = p[1], p0 = p[2], splits = p[3];
  float scale = as_type<float>(p[4]);
  uint ths = gt.y;
  uint th = ths / splits, sp = ths % splits;
  uint tok = th / nh;
  uint lim = p0 + tok + 1u;
  uint chunk = (lim + splits - 1u) / splits;
  uint j0 = sp * chunk;
  uint j1 = min(lim, j0 + chunk);
  const device float *qp = q + ulong(th) * hd + li * 8u;
  float4 q0 = float4(qp[0], qp[1], qp[2], qp[3]);
  float4 q1 = float4(qp[4], qp[5], qp[6], qp[7]);
  float4 a0 = float4(0.0f), a1 = float4(0.0f);
  float m = -INFINITY;
  float l = 0.0f;
  for (uint j = j0; j < j1; j++) {
    const device half *kp = k16 + ulong(j) * hd + li * 8u;
    float4 k0 = float4(float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3]));
    float4 k1 = float4(float(kp[4]), float(kp[5]), float(kp[6]), float(kp[7]));
    float sc = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
    float mn = sc > m ? sc : m;
    float alpha = exp(m - mn);
    float w = exp(sc - mn);
    const device half *vp = v16 + ulong(j) * hd + li * 8u;
    float4 v0 = float4(float(vp[0]), float(vp[1]), float(vp[2]), float(vp[3]));
    float4 v1 = float4(float(vp[4]), float(vp[5]), float(vp[6]), float(vp[7]));
    a0 = a0 * alpha + v0 * w;
    a1 = a1 * alpha + v1 * w;
    l = l * alpha + w;
    m = mn;
  }
  device float *op = part_o + ulong(ths) * hd + li * 8u;
  op[0] = a0.x; op[1] = a0.y; op[2] = a0.z; op[3] = a0.w;
  op[4] = a1.x; op[5] = a1.y; op[6] = a1.z; op[7] = a1.w;
  if (li == 0u) {
    part_ml[ths * 2u] = m;
    part_ml[ths * 2u + 1u] = l;
  }
}

// Combine S splits for NoPE MQA decode (T=1..8): 1 thread per (tok, head, d). p: nh, hd, splits, n_tok
kernel void m5_dsa_combine(device const float *part_o [[buffer(0)]], device const float *part_ml [[buffer(1)]],
                           device float *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                           uint t [[thread_position_in_grid]]) {
  uint nh = p[0], hd = p[1], splits = p[2], n_tok = p[3];
  if (t >= n_tok * nh * hd) return;
  uint th = t / hd, d = t % hd;
  float mmax = -INFINITY;
  for (uint s = 0; s < splits; s++) {
    float ms = part_ml[(th * splits + s) * 2u];
    if (ms > mmax) mmax = ms;
  }
  float lsum = 0.0f;
  float acc = 0.0f;
  for (uint s = 0; s < splits; s++) {
    uint ths = th * splits + s;
    float ms = part_ml[ths * 2u];
    float ls = part_ml[ths * 2u + 1u];
    if (ls > 0.0f) {
      float scale = exp(ms - mmax);
      lsum += ls * scale;
      acc += part_o[ulong(ths) * hd + d] * scale;
    }
  }
  out[t] = acc / lsum;
}

// Elementwise clamped squared-ReLU: p: total, clamp_scale_bits
kernel void m5_clamped_relu2(device float *x [[buffer(0)]], constant uint *p [[buffer(30)]],
                             uint t [[thread_position_in_grid]]) {
  if (t >= p[0]) return;
  x[t] = m5_clamped_relu2_val(x[t], as_type<float>(p[1]));
}

// Top-k sigmoid router (E=512, topk=10): 1 simdgroup (32 threads) per token.
// logits: [T, E], bias: F32 [E], eids: [T, topk], ew: [T, topk]
// p: E, topk, bias_in_score, scale_bits, min_k (0=static), top_p_bits (0=static)
kernel void m5_router_topk(device const float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
                           device uint *eids [[buffer(2)]], device float *ew [[buffer(3)]],
                           constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                           uint li [[thread_index_in_simdgroup]]) {
  uint E = p[0], topk = p[1], bias_score = p[2];
  float rscale = as_type<float>(p[3]);
  uint min_k = p[4];
  float top_p = as_type<float>(p[5]);
  uint tok = gt.y;
  const device float *lg = logits + ulong(tok) * E;
  // Each thread handles E/32 = 16 experts (up to 16 experts/thread -> E <= 512).
  float keys[16];
  float scs[16];
  uint nloc = (E + 31u) >> 5;
  for (uint j = 0; j < nloc; j++) {
    uint e = j * 32u + li;
    if (e < E) {
      float lv = lg[e];
      float sv = 1.0f / (1.0f + exp(-lv));
      scs[j] = sv;
      keys[j] = (bias_score != 0u ? sv : lv) + bias[e];
    } else {
      scs[j] = 0.0f;
      keys[j] = -INFINITY;
    }
  }
  float sum_w = 0.0f;
  uint picked_e[16];
  float picked_s[16];
  for (uint k = 0; k < topk; k++) {
    float best_k = -INFINITY;
    uint best_e = 0xFFFFFFFFu;
    float best_s = 0.0f;
    for (uint j = 0; j < nloc; j++) {
      uint e = j * 32u + li;
      if (keys[j] > best_k) {
        best_k = keys[j];
        best_e = e;
        best_s = scs[j];
      }
    }
    float mk = simd_max(best_k);
    uint me = simd_min(best_k == mk ? best_e : 0xFFFFFFFFu);
    float ms = simd_max(best_e == me ? best_s : -INFINITY);
    picked_e[k] = me;
    picked_s[k] = ms;
    sum_w += ms;
    // Mask out winning expert
    for (uint j = 0; j < nloc; j++) {
      if (j * 32u + li == me) keys[j] = -INFINITY;
    }
  }
  if (li == 0u) {
    uint keep_k = topk;
    float keep_sum = sum_w;
    if (top_p > 0.0f && top_p < 1.0f && sum_w > 0.0f) {
      uint mk_eff = (min_k > 0u && min_k < topk) ? min_k : 1u;
      float cum = 0.0f;
      float target = top_p * sum_w;
      for (uint k = 0; k < topk; k++) {
        cum += picked_s[k];
        if (k + 1u >= mk_eff && cum >= target) {
          keep_k = k + 1u;
          keep_sum = cum;
          break;
        }
      }
    }
    float inv = (keep_sum > 0.0f) ? (rscale / keep_sum) : 0.0f;
    for (uint k = 0; k < topk; k++) {
      if (k < keep_k) {
        eids[ulong(tok) * topk + k] = picked_e[k];
        ew[ulong(tok) * topk + k] = picked_s[k] * inv;
      } else {
        eids[ulong(tok) * topk + k] = 0xFFFFFFFFu;
        ew[ulong(tok) * topk + k] = 0.0f;
      }
    }
  }
}

// Fused OCP MXFP4 (gs=32, E8M0) MoE w1 + clamped_relu2:
// Vectorized: 4 threads per group of 32 (8 nibbles = 1 uint load per thread), 8 groups/iter -> 3 iters for L=768!
// p: L, Eh, topk, clamp_scale_bits
kernel void m5_moe_mxfp4_w1(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                            device const float *z [[buffer(2)]], device const uint *eids [[buffer(3)]],
                            device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                            uint2 gt [[thread_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint li [[thread_index_in_simdgroup]]) {
  uint L = p[0], Eh = p[1], topk = p[2];
  float clamp_scale = as_type<float>(p[3]);
  uint rgrps = (Eh + 3u) >> 2;
  uint slot = gt.y / rgrps;
  uint row = (gt.y % rgrps) * 4u + sg;
  if (row >= Eh) return;
  uint tok = slot / topk;
  uint eid = eids[slot];
  if (eid == 0xFFFFFFFFu) return;
  uint ngrp = L >> 5;
  const device uint4 *wr16 = (const device uint4 *)(w + (ulong(eid) * Eh + row) * (L >> 1));
  const device uchar *sr = s + (ulong(eid) * Eh + row) * ngrp;
  const device float4 *z4 = (const device float4 *)(z + ulong(tok) * L);
  float acc = 0.0f;
  for (uint g = li; g < ngrp; g += 32u) {
    uint4 qw = wr16[g];
    uint z_idx = g << 3;
    float sc = m5_e8m0(sr[g]);
    float4 zv0 = z4[z_idx],      zv1 = z4[z_idx + 1u];
    float4 zv2 = z4[z_idx + 2u], zv3 = z4[z_idx + 3u];
    float4 zv4 = z4[z_idx + 4u], zv5 = z4[z_idx + 5u];
    float4 zv6 = z4[z_idx + 6u], zv7 = z4[z_idx + 7u];
    uint w0 = qw.x, w1 = qw.y, w2 = qw.z, w3 = qw.w;
    float d = M5_FP4_LUT[w0 & 15u] * zv0.x + M5_FP4_LUT[(w0 >> 4) & 15u] * zv0.y
            + M5_FP4_LUT[(w0 >> 8) & 15u] * zv0.z + M5_FP4_LUT[(w0 >> 12) & 15u] * zv0.w
            + M5_FP4_LUT[(w0 >> 16) & 15u] * zv1.x + M5_FP4_LUT[(w0 >> 20) & 15u] * zv1.y
            + M5_FP4_LUT[(w0 >> 24) & 15u] * zv1.z + M5_FP4_LUT[w0 >> 28] * zv1.w
            + M5_FP4_LUT[w1 & 15u] * zv2.x + M5_FP4_LUT[(w1 >> 4) & 15u] * zv2.y
            + M5_FP4_LUT[(w1 >> 8) & 15u] * zv2.z + M5_FP4_LUT[(w1 >> 12) & 15u] * zv2.w
            + M5_FP4_LUT[(w1 >> 16) & 15u] * zv3.x + M5_FP4_LUT[(w1 >> 20) & 15u] * zv3.y
            + M5_FP4_LUT[(w1 >> 24) & 15u] * zv3.z + M5_FP4_LUT[w1 >> 28] * zv3.w
            + M5_FP4_LUT[w2 & 15u] * zv4.x + M5_FP4_LUT[(w2 >> 4) & 15u] * zv4.y
            + M5_FP4_LUT[(w2 >> 8) & 15u] * zv4.z + M5_FP4_LUT[(w2 >> 12) & 15u] * zv4.w
            + M5_FP4_LUT[(w2 >> 16) & 15u] * zv5.x + M5_FP4_LUT[(w2 >> 20) & 15u] * zv5.y
            + M5_FP4_LUT[(w2 >> 24) & 15u] * zv5.z + M5_FP4_LUT[w2 >> 28] * zv5.w
            + M5_FP4_LUT[w3 & 15u] * zv6.x + M5_FP4_LUT[(w3 >> 4) & 15u] * zv6.y
            + M5_FP4_LUT[(w3 >> 8) & 15u] * zv6.z + M5_FP4_LUT[(w3 >> 12) & 15u] * zv6.w
            + M5_FP4_LUT[(w3 >> 16) & 15u] * zv7.x + M5_FP4_LUT[(w3 >> 20) & 15u] * zv7.y
            + M5_FP4_LUT[(w3 >> 24) & 15u] * zv7.z + M5_FP4_LUT[w3 >> 28] * zv7.w;
    acc += d * sc;
  }
  acc = simd_sum(acc);
  if (li == 0u) out[ulong(slot) * Eh + row] = m5_clamped_relu2_val(acc, clamp_scale);
}

// Parallel OCP MXFP4 (gs=32, E8M0) MoE w2 per-expert partial: 10x more threadgroups for full GPU occupancy!
// Vectorized: 4 threads/group (8 nibbles = 1 uint load), 8 groups/iter -> 16 iters for Eh=4096!
// out_part: [T, topk, L]. p: Eh, L, topk
kernel void m5_moe_mxfp4_w2_part(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                 device const float *h [[buffer(2)]], device const uint *eids [[buffer(3)]],
                                 device float *out_part [[buffer(4)]],
                                 constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint li [[thread_index_in_simdgroup]]) {
  uint Eh = p[0], L = p[1], topk = p[2];
  uint rgrps = (L + 3u) >> 2;
  uint slot = gt.y / rgrps;
  uint row = (gt.y % rgrps) * 4u + sg;
  if (row >= L) return;
  uint eid = eids[slot];
  if (eid == 0xFFFFFFFFu) return;
  uint ngrp = Eh >> 5;
  const device uint4 *wr16 = (const device uint4 *)(w + (ulong(eid) * L + row) * (Eh >> 1));
  const device uchar *sr = s + (ulong(eid) * L + row) * ngrp;
  const device float4 *h4 = (const device float4 *)(h + ulong(slot) * Eh);
  float acc = 0.0f;
  for (uint g = li; g < ngrp; g += 32u) {
    uint4 qw = wr16[g];
    uint h_idx = g << 3;
    float sc = m5_e8m0(sr[g]);
    float4 hv0 = h4[h_idx],      hv1 = h4[h_idx + 1u];
    float4 hv2 = h4[h_idx + 2u], hv3 = h4[h_idx + 3u];
    float4 hv4 = h4[h_idx + 4u], hv5 = h4[h_idx + 5u];
    float4 hv6 = h4[h_idx + 6u], hv7 = h4[h_idx + 7u];
    uint w0 = qw.x, w1 = qw.y, w2 = qw.z, w3 = qw.w;
    float d = M5_FP4_LUT[w0 & 15u] * hv0.x + M5_FP4_LUT[(w0 >> 4) & 15u] * hv0.y
            + M5_FP4_LUT[(w0 >> 8) & 15u] * hv0.z + M5_FP4_LUT[(w0 >> 12) & 15u] * hv0.w
            + M5_FP4_LUT[(w0 >> 16) & 15u] * hv1.x + M5_FP4_LUT[(w0 >> 20) & 15u] * hv1.y
            + M5_FP4_LUT[(w0 >> 24) & 15u] * hv1.z + M5_FP4_LUT[w0 >> 28] * hv1.w
            + M5_FP4_LUT[w1 & 15u] * hv2.x + M5_FP4_LUT[(w1 >> 4) & 15u] * hv2.y
            + M5_FP4_LUT[(w1 >> 8) & 15u] * hv2.z + M5_FP4_LUT[(w1 >> 12) & 15u] * hv2.w
            + M5_FP4_LUT[(w1 >> 16) & 15u] * hv3.x + M5_FP4_LUT[(w1 >> 20) & 15u] * hv3.y
            + M5_FP4_LUT[(w1 >> 24) & 15u] * hv3.z + M5_FP4_LUT[w1 >> 28] * hv3.w
            + M5_FP4_LUT[w2 & 15u] * hv4.x + M5_FP4_LUT[(w2 >> 4) & 15u] * hv4.y
            + M5_FP4_LUT[(w2 >> 8) & 15u] * hv4.z + M5_FP4_LUT[(w2 >> 12) & 15u] * hv4.w
            + M5_FP4_LUT[(w2 >> 16) & 15u] * hv5.x + M5_FP4_LUT[(w2 >> 20) & 15u] * hv5.y
            + M5_FP4_LUT[(w2 >> 24) & 15u] * hv5.z + M5_FP4_LUT[w2 >> 28] * hv5.w
            + M5_FP4_LUT[w3 & 15u] * hv6.x + M5_FP4_LUT[(w3 >> 4) & 15u] * hv6.y
            + M5_FP4_LUT[(w3 >> 8) & 15u] * hv6.z + M5_FP4_LUT[(w3 >> 12) & 15u] * hv6.w
            + M5_FP4_LUT[(w3 >> 16) & 15u] * hv7.x + M5_FP4_LUT[(w3 >> 20) & 15u] * hv7.y
            + M5_FP4_LUT[(w3 >> 24) & 15u] * hv7.z + M5_FP4_LUT[w3 >> 28] * hv7.w;
    acc += d * sc;
  }
  acc = simd_sum(acc);
  if (li == 0u) out_part[ulong(slot) * L + row] = acc;
}

// 2-row/simdgroup (8 rows/TG) OCP MXFP4 MoE w1 + clamped_relu2:
// Reuses zv0..zv7 activation vector loads in registers across 2 rows of the same (tok, expert_slot)!
// Grid: gx = 128, gy = (T * topk) * ((Eh + 7) / 8), tg = 128. p: L, Eh, topk, clamp_scale_bits
kernel void m5_moe_mxfp4_w1_b2(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                               device const float *z [[buffer(2)]], device const uint *eids [[buffer(3)]],
                               device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                               uint2 gt [[thread_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint li [[thread_index_in_simdgroup]]) {
  uint L = p[0], Eh = p[1], topk = p[2];
  float clamp_scale = as_type<float>(p[3]);
  uint rgrps = (Eh + 7u) >> 3;
  uint slot = gt.y / rgrps;
  uint row0 = (gt.y % rgrps) * 8u + sg * 2u;
  if (row0 >= Eh) return;
  uint eid = eids[slot];
  if (eid == 0xFFFFFFFFu) return;
  uint row1 = min(row0 + 1u, Eh - 1u);
  bool has1 = (row0 + 1u) < Eh;
  uint tok = slot / topk;
  uint ngrp = L >> 5;
  ulong rbytes = ulong(L >> 1);
  const device uint4 *wr0 = (const device uint4 *)(w + (ulong(eid) * Eh + row0) * rbytes);
  const device uint4 *wr1 = (const device uint4 *)(w + (ulong(eid) * Eh + row1) * rbytes);
  const device uchar *sr0 = s + (ulong(eid) * Eh + row0) * ngrp;
  const device uchar *sr1 = s + (ulong(eid) * Eh + row1) * ngrp;
  const device float4 *z4 = (const device float4 *)(z + ulong(tok) * L);
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint g = li; g < ngrp; g += 32u) {
    uint4 qw0 = wr0[g], qw1 = wr1[g];
    float sc0 = m5_e8m0(sr0[g]), sc1 = m5_e8m0(sr1[g]);
    uint z_idx = g << 3;
    float4 zv0 = z4[z_idx],      zv1 = z4[z_idx + 1u];
    float4 zv2 = z4[z_idx + 2u], zv3 = z4[z_idx + 3u];
    float4 zv4 = z4[z_idx + 4u], zv5 = z4[z_idx + 5u];
    float4 zv6 = z4[z_idx + 6u], zv7 = z4[z_idx + 7u];
    #define M5_FP4_DOT8(QW, ACC, SC) { \
      uint w0 = QW.x, w1 = QW.y, w2 = QW.z, w3 = QW.w; \
      float d = M5_FP4_LUT[w0 & 15u] * zv0.x + M5_FP4_LUT[(w0 >> 4) & 15u] * zv0.y \
              + M5_FP4_LUT[(w0 >> 8) & 15u] * zv0.z + M5_FP4_LUT[(w0 >> 12) & 15u] * zv0.w \
              + M5_FP4_LUT[(w0 >> 16) & 15u] * zv1.x + M5_FP4_LUT[(w0 >> 20) & 15u] * zv1.y \
              + M5_FP4_LUT[(w0 >> 24) & 15u] * zv1.z + M5_FP4_LUT[w0 >> 28] * zv1.w \
              + M5_FP4_LUT[w1 & 15u] * zv2.x + M5_FP4_LUT[(w1 >> 4) & 15u] * zv2.y \
              + M5_FP4_LUT[(w1 >> 8) & 15u] * zv2.z + M5_FP4_LUT[(w1 >> 12) & 15u] * zv2.w \
              + M5_FP4_LUT[(w1 >> 16) & 15u] * zv3.x + M5_FP4_LUT[(w1 >> 20) & 15u] * zv3.y \
              + M5_FP4_LUT[(w1 >> 24) & 15u] * zv3.z + M5_FP4_LUT[w1 >> 28] * zv3.w \
              + M5_FP4_LUT[w2 & 15u] * zv4.x + M5_FP4_LUT[(w2 >> 4) & 15u] * zv4.y \
              + M5_FP4_LUT[(w2 >> 8) & 15u] * zv4.z + M5_FP4_LUT[(w2 >> 12) & 15u] * zv4.w \
              + M5_FP4_LUT[(w2 >> 16) & 15u] * zv5.x + M5_FP4_LUT[(w2 >> 20) & 15u] * zv5.y \
              + M5_FP4_LUT[(w2 >> 24) & 15u] * zv5.z + M5_FP4_LUT[w2 >> 28] * zv5.w \
              + M5_FP4_LUT[w3 & 15u] * zv6.x + M5_FP4_LUT[(w3 >> 4) & 15u] * zv6.y \
              + M5_FP4_LUT[(w3 >> 8) & 15u] * zv6.z + M5_FP4_LUT[(w3 >> 12) & 15u] * zv6.w \
              + M5_FP4_LUT[(w3 >> 16) & 15u] * zv7.x + M5_FP4_LUT[(w3 >> 20) & 15u] * zv7.y \
              + M5_FP4_LUT[(w3 >> 24) & 15u] * zv7.z + M5_FP4_LUT[w3 >> 28] * zv7.w; \
      ACC += d * SC; \
    }
    M5_FP4_DOT8(qw0, acc0, sc0);
    M5_FP4_DOT8(qw1, acc1, sc1);
    #undef M5_FP4_DOT8
  }
  acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
  if (li == 0u) {
    out[ulong(slot) * Eh + row0] = m5_clamped_relu2_val(acc0, clamp_scale);
    if (has1) out[ulong(slot) * Eh + row1] = m5_clamped_relu2_val(acc1, clamp_scale);
  }
}

// Compact active DTop-p MoE slots (`eids[s] != 0xFFFFFFFFu`) into `active_slots[0..active_n-1]`
// and write two MTLDispatchThreadgroupsIndirectArguments structs into `ind_buf`:
//   offset 0  (uint[0..2]): {1, active_n * rgrps_w1, 1}
//   offset 16 (uint[4..6]): {1, active_n * rgrps_w2, 1}
// Grid: gx = 32, gy = 1, tg = 32. p: [n_slots, rgrps_w1, rgrps_w2]
kernel void m5_moe_compact_slots(device const uint *eids [[buffer(0)]],
                                 device uint *active_slots [[buffer(1)]],
                                 device uint *ind_buf [[buffer(2)]],
                                 constant uint *p [[buffer(30)]],
                                 uint li [[thread_index_in_simdgroup]]) {
  if (li != 0u) return;
  uint n_slots = p[0], rgrps_w1 = p[1], rgrps_w2 = p[2];
  uint cnt = 0u;
  for (uint s = 0u; s < n_slots; s++) {
    if (eids[s] != 0xFFFFFFFFu) {
      active_slots[cnt++] = s;
    }
  }
  ind_buf[0] = (cnt > 0u) ? 1u : 0u;
  ind_buf[1] = cnt * rgrps_w1;
  ind_buf[2] = 1u;
  ind_buf[3] = cnt;
  ind_buf[4] = (cnt > 0u) ? 1u : 0u;
  ind_buf[5] = cnt * rgrps_w2;
  ind_buf[6] = 1u;
  ind_buf[7] = cnt;
}

// Indirect-dispatch 2-row/SG MXFP4 MoE w1: launches ONLY active DTop-p slots (zero sentinel TGs!).
kernel void m5_moe_mxfp4_w1_b2_ind(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                   device const float *z [[buffer(2)]], device const uint *eids [[buffer(3)]],
                                   device float *out [[buffer(4)]], device const uint *active_slots [[buffer(5)]],
                                   constant uint *p [[buffer(30)]],
                                   uint2 gt [[thread_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint li [[thread_index_in_simdgroup]]) {
  uint L = p[0], Eh = p[1], topk = p[2];
  float clamp_scale = as_type<float>(p[3]);
  uint rgrps = (Eh + 7u) >> 3;
  uint slot = active_slots[gt.y / rgrps];
  uint row0 = (gt.y % rgrps) * 8u + sg * 2u;
  if (row0 >= Eh) return;
  uint eid = eids[slot];
  if (eid == 0xFFFFFFFFu) return;
  uint row1 = min(row0 + 1u, Eh - 1u);
  bool has1 = (row0 + 1u) < Eh;
  uint tok = slot / topk;
  uint ngrp = L >> 5;
  ulong rbytes = ulong(L >> 1);
  const device uint4 *wr0 = (const device uint4 *)(w + (ulong(eid) * Eh + row0) * rbytes);
  const device uint4 *wr1 = (const device uint4 *)(w + (ulong(eid) * Eh + row1) * rbytes);
  const device uchar *sr0 = s + (ulong(eid) * Eh + row0) * ngrp;
  const device uchar *sr1 = s + (ulong(eid) * Eh + row1) * ngrp;
  const device float4 *z4 = (const device float4 *)(z + ulong(tok) * L);
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint g = li; g < ngrp; g += 32u) {
    uint4 qw0 = wr0[g], qw1 = wr1[g];
    float sc0 = m5_e8m0(sr0[g]), sc1 = m5_e8m0(sr1[g]);
    uint z_idx = g << 3;
    float4 zv0 = z4[z_idx],      zv1 = z4[z_idx + 1u];
    float4 zv2 = z4[z_idx + 2u], zv3 = z4[z_idx + 3u];
    float4 zv4 = z4[z_idx + 4u], zv5 = z4[z_idx + 5u];
    float4 zv6 = z4[z_idx + 6u], zv7 = z4[z_idx + 7u];
    #define M5_FP4_DOT8I(QW, ACC, SC) { \
      uint w0 = QW.x, w1 = QW.y, w2 = QW.z, w3 = QW.w; \
      float d = M5_FP4_LUT[w0 & 15u] * zv0.x + M5_FP4_LUT[(w0 >> 4) & 15u] * zv0.y \
              + M5_FP4_LUT[(w0 >> 8) & 15u] * zv0.z + M5_FP4_LUT[(w0 >> 12) & 15u] * zv0.w \
              + M5_FP4_LUT[(w0 >> 16) & 15u] * zv1.x + M5_FP4_LUT[(w0 >> 20) & 15u] * zv1.y \
              + M5_FP4_LUT[(w0 >> 24) & 15u] * zv1.z + M5_FP4_LUT[w0 >> 28] * zv1.w \
              + M5_FP4_LUT[w1 & 15u] * zv2.x + M5_FP4_LUT[(w1 >> 4) & 15u] * zv2.y \
              + M5_FP4_LUT[(w1 >> 8) & 15u] * zv2.z + M5_FP4_LUT[(w1 >> 12) & 15u] * zv2.w \
              + M5_FP4_LUT[(w1 >> 16) & 15u] * zv3.x + M5_FP4_LUT[(w1 >> 20) & 15u] * zv3.y \
              + M5_FP4_LUT[(w1 >> 24) & 15u] * zv3.z + M5_FP4_LUT[w1 >> 28] * zv3.w \
              + M5_FP4_LUT[w2 & 15u] * zv4.x + M5_FP4_LUT[(w2 >> 4) & 15u] * zv4.y \
              + M5_FP4_LUT[(w2 >> 8) & 15u] * zv4.z + M5_FP4_LUT[(w2 >> 12) & 15u] * zv4.w \
              + M5_FP4_LUT[(w2 >> 16) & 15u] * zv5.x + M5_FP4_LUT[(w2 >> 20) & 15u] * zv5.y \
              + M5_FP4_LUT[(w2 >> 24) & 15u] * zv5.z + M5_FP4_LUT[w2 >> 28] * zv5.w \
              + M5_FP4_LUT[w3 & 15u] * zv6.x + M5_FP4_LUT[(w3 >> 4) & 15u] * zv6.y \
              + M5_FP4_LUT[(w3 >> 8) & 15u] * zv6.z + M5_FP4_LUT[(w3 >> 12) & 15u] * zv6.w \
              + M5_FP4_LUT[(w3 >> 16) & 15u] * zv7.x + M5_FP4_LUT[(w3 >> 20) & 15u] * zv7.y \
              + M5_FP4_LUT[(w3 >> 24) & 15u] * zv7.z + M5_FP4_LUT[w3 >> 28] * zv7.w; \
      ACC += d * SC; \
    }
    M5_FP4_DOT8I(qw0, acc0, sc0);
    M5_FP4_DOT8I(qw1, acc1, sc1);
    #undef M5_FP4_DOT8I
  }
  acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
  if (li == 0u) {
    out[ulong(slot) * Eh + row0] = m5_clamped_relu2_val(acc0, clamp_scale);
    if (has1) out[ulong(slot) * Eh + row1] = m5_clamped_relu2_val(acc1, clamp_scale);
  }
}

// Indirect-dispatch 2-row/SG MXFP4 MoE w2_part: launches ONLY active DTop-p slots (zero sentinel TGs!).
kernel void m5_moe_mxfp4_w2_part_b2_ind(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                        device const float *h [[buffer(2)]], device const uint *eids [[buffer(3)]],
                                        device float *out_part [[buffer(4)]], device const uint *active_slots [[buffer(5)]],
                                        constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint li [[thread_index_in_simdgroup]]) {
  uint Eh = p[0], L = p[1], topk = p[2];
  (void)topk;
  uint rgrps = (L + 7u) >> 3;
  uint slot = active_slots[gt.y / rgrps];
  uint row0 = (gt.y % rgrps) * 8u + sg * 2u;
  if (row0 >= L) return;
  uint eid = eids[slot];
  if (eid == 0xFFFFFFFFu) return;
  uint row1 = min(row0 + 1u, L - 1u);
  bool has1 = (row0 + 1u) < L;
  uint ngrp = Eh >> 5;
  ulong rbytes = ulong(Eh >> 1);
  const device uint4 *wr0 = (const device uint4 *)(w + (ulong(eid) * L + row0) * rbytes);
  const device uint4 *wr1 = (const device uint4 *)(w + (ulong(eid) * L + row1) * rbytes);
  const device uchar *sr0 = s + (ulong(eid) * L + row0) * ngrp;
  const device uchar *sr1 = s + (ulong(eid) * L + row1) * ngrp;
  const device float4 *h4 = (const device float4 *)(h + ulong(slot) * Eh);
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint g = li; g < ngrp; g += 32u) {
    uint4 qw0 = wr0[g], qw1 = wr1[g];
    float sc0 = m5_e8m0(sr0[g]), sc1 = m5_e8m0(sr1[g]);
    uint h_idx = g << 3;
    float4 hv0 = h4[h_idx],      hv1 = h4[h_idx + 1u];
    float4 hv2 = h4[h_idx + 2u], hv3 = h4[h_idx + 3u];
    float4 hv4 = h4[h_idx + 4u], hv5 = h4[h_idx + 5u];
    float4 hv6 = h4[h_idx + 6u], hv7 = h4[h_idx + 7u];
    #define M5_FP4_HDOT8I(QW, ACC, SC) { \
      uint w0 = QW.x, w1 = QW.y, w2 = QW.z, w3 = QW.w; \
      float d = M5_FP4_LUT[w0 & 15u] * hv0.x + M5_FP4_LUT[(w0 >> 4) & 15u] * hv0.y \
              + M5_FP4_LUT[(w0 >> 8) & 15u] * hv0.z + M5_FP4_LUT[(w0 >> 12) & 15u] * hv0.w \
              + M5_FP4_LUT[(w0 >> 16) & 15u] * hv1.x + M5_FP4_LUT[(w0 >> 20) & 15u] * hv1.y \
              + M5_FP4_LUT[(w0 >> 24) & 15u] * hv1.z + M5_FP4_LUT[w0 >> 28] * hv1.w \
              + M5_FP4_LUT[w1 & 15u] * hv2.x + M5_FP4_LUT[(w1 >> 4) & 15u] * hv2.y \
              + M5_FP4_LUT[(w1 >> 8) & 15u] * hv2.z + M5_FP4_LUT[(w1 >> 12) & 15u] * hv2.w \
              + M5_FP4_LUT[(w1 >> 16) & 15u] * hv3.x + M5_FP4_LUT[(w1 >> 20) & 15u] * hv3.y \
              + M5_FP4_LUT[(w1 >> 24) & 15u] * hv3.z + M5_FP4_LUT[w1 >> 28] * hv3.w \
              + M5_FP4_LUT[w2 & 15u] * hv4.x + M5_FP4_LUT[(w2 >> 4) & 15u] * hv4.y \
              + M5_FP4_LUT[(w2 >> 8) & 15u] * hv4.z + M5_FP4_LUT[(w2 >> 12) & 15u] * hv4.w \
              + M5_FP4_LUT[(w2 >> 16) & 15u] * hv5.x + M5_FP4_LUT[(w2 >> 20) & 15u] * hv5.y \
              + M5_FP4_LUT[(w2 >> 24) & 15u] * hv5.z + M5_FP4_LUT[w2 >> 28] * hv5.w \
              + M5_FP4_LUT[w3 & 15u] * hv6.x + M5_FP4_LUT[(w3 >> 4) & 15u] * hv6.y \
              + M5_FP4_LUT[(w3 >> 8) & 15u] * hv6.z + M5_FP4_LUT[(w3 >> 12) & 15u] * hv6.w \
              + M5_FP4_LUT[(w3 >> 16) & 15u] * hv7.x + M5_FP4_LUT[(w3 >> 20) & 15u] * hv7.y \
              + M5_FP4_LUT[(w3 >> 24) & 15u] * hv7.z + M5_FP4_LUT[w3 >> 28] * hv7.w; \
      ACC += d * SC; \
    }
    M5_FP4_HDOT8I(qw0, acc0, sc0);
    M5_FP4_HDOT8I(qw1, acc1, sc1);
    #undef M5_FP4_HDOT8I
  }
  acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
  if (li == 0u) {
    out_part[ulong(slot) * L + row0] = acc0;
    if (has1) out_part[ulong(slot) * L + row1] = acc1;
  }
}

// 2-row/simdgroup (8 rows/TG) OCP MXFP4 MoE w2 per-expert partial:
// Reuses hv0..hv7 activation vector loads in registers across 2 output rows!
// Grid: gx = 128, gy = (T * topk) * ((L + 7) / 8), tg = 128. p: Eh, L, topk
kernel void m5_moe_mxfp4_w2_part_b2(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                    device const float *h [[buffer(2)]], device const uint *eids [[buffer(3)]],
                                    device float *out_part [[buffer(4)]],
                                    constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint li [[thread_index_in_simdgroup]]) {
  uint Eh = p[0], L = p[1], topk = p[2];
  uint rgrps = (L + 7u) >> 3;
  uint slot = gt.y / rgrps;
  uint row0 = (gt.y % rgrps) * 8u + sg * 2u;
  if (row0 >= L) return;
  uint eid = eids[slot];
  if (eid == 0xFFFFFFFFu) return;
  uint row1 = min(row0 + 1u, L - 1u);
  bool has1 = (row0 + 1u) < L;
  uint ngrp = Eh >> 5;
  ulong rbytes = ulong(Eh >> 1);
  const device uint4 *wr0 = (const device uint4 *)(w + (ulong(eid) * L + row0) * rbytes);
  const device uint4 *wr1 = (const device uint4 *)(w + (ulong(eid) * L + row1) * rbytes);
  const device uchar *sr0 = s + (ulong(eid) * L + row0) * ngrp;
  const device uchar *sr1 = s + (ulong(eid) * L + row1) * ngrp;
  const device float4 *h4 = (const device float4 *)(h + ulong(slot) * Eh);
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint g = li; g < ngrp; g += 32u) {
    uint4 qw0 = wr0[g], qw1 = wr1[g];
    float sc0 = m5_e8m0(sr0[g]), sc1 = m5_e8m0(sr1[g]);
    uint h_idx = g << 3;
    float4 hv0 = h4[h_idx],      hv1 = h4[h_idx + 1u];
    float4 hv2 = h4[h_idx + 2u], hv3 = h4[h_idx + 3u];
    float4 hv4 = h4[h_idx + 4u], hv5 = h4[h_idx + 5u];
    float4 hv6 = h4[h_idx + 6u], hv7 = h4[h_idx + 7u];
    #define M5_FP4_HDOT8(QW, ACC, SC) { \
      uint w0 = QW.x, w1 = QW.y, w2 = QW.z, w3 = QW.w; \
      float d = M5_FP4_LUT[w0 & 15u] * hv0.x + M5_FP4_LUT[(w0 >> 4) & 15u] * hv0.y \
              + M5_FP4_LUT[(w0 >> 8) & 15u] * hv0.z + M5_FP4_LUT[(w0 >> 12) & 15u] * hv0.w \
              + M5_FP4_LUT[(w0 >> 16) & 15u] * hv1.x + M5_FP4_LUT[(w0 >> 20) & 15u] * hv1.y \
              + M5_FP4_LUT[(w0 >> 24) & 15u] * hv1.z + M5_FP4_LUT[w0 >> 28] * hv1.w \
              + M5_FP4_LUT[w1 & 15u] * hv2.x + M5_FP4_LUT[(w1 >> 4) & 15u] * hv2.y \
              + M5_FP4_LUT[(w1 >> 8) & 15u] * hv2.z + M5_FP4_LUT[(w1 >> 12) & 15u] * hv2.w \
              + M5_FP4_LUT[(w1 >> 16) & 15u] * hv3.x + M5_FP4_LUT[(w1 >> 20) & 15u] * hv3.y \
              + M5_FP4_LUT[(w1 >> 24) & 15u] * hv3.z + M5_FP4_LUT[w1 >> 28] * hv3.w \
              + M5_FP4_LUT[w2 & 15u] * hv4.x + M5_FP4_LUT[(w2 >> 4) & 15u] * hv4.y \
              + M5_FP4_LUT[(w2 >> 8) & 15u] * hv4.z + M5_FP4_LUT[(w2 >> 12) & 15u] * hv4.w \
              + M5_FP4_LUT[(w2 >> 16) & 15u] * hv5.x + M5_FP4_LUT[(w2 >> 20) & 15u] * hv5.y \
              + M5_FP4_LUT[(w2 >> 24) & 15u] * hv5.z + M5_FP4_LUT[w2 >> 28] * hv5.w \
              + M5_FP4_LUT[w3 & 15u] * hv6.x + M5_FP4_LUT[(w3 >> 4) & 15u] * hv6.y \
              + M5_FP4_LUT[(w3 >> 8) & 15u] * hv6.z + M5_FP4_LUT[(w3 >> 12) & 15u] * hv6.w \
              + M5_FP4_LUT[(w3 >> 16) & 15u] * hv7.x + M5_FP4_LUT[(w3 >> 20) & 15u] * hv7.y \
              + M5_FP4_LUT[(w3 >> 24) & 15u] * hv7.z + M5_FP4_LUT[w3 >> 28] * hv7.w; \
      ACC += d * SC; \
    }
    M5_FP4_HDOT8(qw0, acc0, sc0);
    M5_FP4_HDOT8(qw1, acc1, sc1);
    #undef M5_FP4_HDOT8
  }
  acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
  if (li == 0u) {
    out_part[ulong(slot) * L + row0] = acc0;
    if (has1) out_part[ulong(slot) * L + row1] = acc1;
  }
}

// Fused MoE w2 weighted sum + RMSNorm (routed_norm_w): eliminates 36 dispatches/pass!
// Grid: gx = 128, gy = n_tok, tg = 128. p: L, topk, eps_bits
kernel void m5_moe_w2_sum_rms(device const float *part [[buffer(0)]], device const float *ew [[buffer(1)]],
                              device const ushort *nw [[buffer(2)]], device float *out [[buffer(3)]],
                              constant uint *p [[buffer(30)]],
                              uint2 gt [[thread_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh[4];
  uint L = p[0], topk = p[1];
  float eps = as_type<float>(p[2]);
  uint tok = gt.y;
  const device float *ewr = ew + ulong(tok) * topk;
  float ss = 0.0f;
  for (uint d = tid; d < L; d += 128u) {
    float acc = 0.0f;
    for (uint k = 0u; k < topk; k++) {
      float wv = ewr[k];
      if (wv != 0.0f) acc += wv * part[(ulong(tok) * topk + k) * L + d];
    }
    out[ulong(tok) * L + d] = acc;
    ss += acc * acc;
  }
  ss = simd_sum(ss);
  if (li == 0u) sh[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((sh[0] + sh[1] + sh[2] + sh[3]) / float(L) + eps);
  for (uint d = tid; d < L; d += 128u) {
    out[ulong(tok) * L + d] *= inv * m5_bf(nw[d]);
  }
}

// Weighted sum across topk experts: out[tok, row] = sum_k ew[tok, k] * part[tok, k, row]. p: L, topk, n_tok

// ---- GPU Token-Grouped MXFP4 MoE Prefill (#2625, xg_add_indirect) ----
// Counting-sort (token, slot, weight) by expert_id (skipping 0xFFFFFFFFu DTop-p pruned slots),
// emit active 16-row tile metadata and TWO indirect dispatch args:
//   ind_args[0..2] = (n_out_tiles_w1, active_tiles, 1)  (offset 0)
//   ind_args[4..6] = (n_out_tiles_w2, active_tiles, 1)  (offset 16 bytes)
// Grid: (256, 1, 1), tg: (256, 1, 1). p: T, K, E, tile_m, n_out_tiles_w1, n_out_tiles_w2
kernel void m5_moe_sort_bin(device const uint *top_ids [[buffer(0)]],
                            device const float *top_w [[buffer(1)]],
                            device uint *sorted_tok [[buffer(2)]],
                            device float *sorted_w [[buffer(3)]],
                            device uint *tile_meta [[buffer(4)]],
                            device uint *ind_args [[buffer(5)]],
                            constant uint *p [[buffer(30)]],
                            uint lid [[thread_index_in_threadgroup]]) {
  uint T = p[0], K = p[1], E = p[2], tile_m = p[3], nt_w1 = p[4], nt_w2 = p[5];
  uint total = T * K;
  threadgroup atomic_uint counts[512];
  threadgroup atomic_uint cursors[512];
  for (uint e = lid; e < E; e += 256u) {
    atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = lid; i < total; i += 256u) {
    uint e = top_ids[i];
    if (e < E) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0u) {
    uint acc = 0u, tile_idx = 0u;
    for (uint e = 0u; e < E; e++) {
      uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
      atomic_store_explicit(&cursors[e], acc, memory_order_relaxed);
      for (uint b = 0u; b < c; b += tile_m) {
        uint blen = min(tile_m, c - b);
        tile_meta[tile_idx * 3u + 0u] = e;
        tile_meta[tile_idx * 3u + 1u] = acc + b;
        tile_meta[tile_idx * 3u + 2u] = blen;
        tile_idx++;
      }
      acc += c;
    }
    ind_args[0] = nt_w1; ind_args[1] = tile_idx; ind_args[2] = 1u; ind_args[3] = acc;
    ind_args[4] = nt_w2; ind_args[5] = tile_idx; ind_args[6] = 1u; ind_args[7] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = lid; i < total; i += 256u) {
    uint e = top_ids[i];
    if (e < E) {
      uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
      sorted_tok[pos] = i / K;
      sorted_w[pos] = top_w[i];
    }
  }
}

// Grouped MXFP4 (gs=32, E8M0) MoE W1 + fused clamped ReLU^2 via simdgroup_float8x8.
// Indirect grid: (ceil(Eh/16), active_m_tiles, 1), tg: (128, 1, 1). p: Eh, L, clamp_scale_bits
kernel void m5_moe_grouped_mxfp4_w1(device const float *x_sorted [[buffer(0)]],
                                    device const uchar *w [[buffer(1)]],
                                    device const uchar *s [[buffer(2)]],
                                    device const uint *tile_meta [[buffer(3)]],
                                    device float *y_sorted [[buffer(4)]],
                                    constant uint *p [[buffer(30)]],
                                    uint2 tgp [[threadgroup_position_in_grid]],
                                    uint lid [[thread_index_in_threadgroup]],
                                    uint sidx [[simdgroup_index_in_threadgroup]]) {
  uint Eh = p[0], L = p[1];
  float clamp_scale = as_type<float>(p[2]);
  uint meta_off = tgp.y * 3u;
  uint e = tile_meta[meta_off + 0u];
  uint bin_start = tile_meta[meta_off + 1u];
  uint bin_len = tile_meta[meta_off + 2u];
  uint n0 = tgp.x * 16u;
  if (n0 >= Eh) return;
  threadgroup float As[16][16];
  threadgroup float Bs[16][16];
  threadgroup float Cs[16][16];
  uint sg_m = (sidx >> 1) * 8u;
  uint sg_n = (sidx & 1u) * 8u;
  simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint ngrp = L >> 5;
  ulong w_row_b = ulong(L >> 1);
  ulong w_base = ulong(e) * ulong(Eh) * w_row_b;
  ulong s_base = ulong(e) * ulong(Eh) * ulong(ngrp);
  for (uint k0 = 0u; k0 < L; k0 += 16u) {
    for (uint idx = lid; idx < 256u; idx += 128u) {
      uint r = idx >> 4;
      uint c = idx & 15u;
      As[r][c] = (r < bin_len && k0 + c < L)
               ? x_sorted[ulong(bin_start + r) * ulong(L) + ulong(k0 + c)]
               : 0.0f;
      uint kk = k0 + r;
      uint nn = n0 + c;
      if (kk < L && nn < Eh) {
        uchar bv = w[w_base + ulong(nn) * w_row_b + ulong(kk >> 1)];
        uint q = (kk & 1u) ? uint(bv >> 4) : uint(bv & 15u);
        float sc = m5_e8m0(s[s_base + ulong(nn) * ulong(ngrp) + ulong(kk >> 5)]);
        Bs[r][c] = M5_FP4_LUT[q] * sc;
      } else {
        Bs[r][c] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0u; kk < 16u; kk += 8u) {
      simdgroup_float8x8 ma, mb;
      simdgroup_load(ma, &As[sg_m][kk], 16);
      simdgroup_load(mb, &Bs[kk][sg_n], 16);
      simdgroup_multiply_accumulate(acc, ma, mb, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  simdgroup_store(acc, &Cs[sg_m][sg_n], 16);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = lid; idx < 256u; idx += 128u) {
    uint r = idx >> 4;
    uint c = idx & 15u;
    if (r < bin_len && n0 + c < Eh) {
      y_sorted[ulong(bin_start + r) * ulong(Eh) + ulong(n0 + c)] = m5_clamped_relu2_val(Cs[r][c], clamp_scale);
    }
  }
}

// Grouped MXFP4 (gs=32, E8M0) MoE W2 via simdgroup_float8x8.
// Indirect grid: (ceil(L/16), active_m_tiles, 1), tg: (128, 1, 1). p: L, Eh
kernel void m5_moe_grouped_mxfp4_w2(device const float *h_sorted [[buffer(0)]],
                                    device const uchar *w [[buffer(1)]],
                                    device const uchar *s [[buffer(2)]],
                                    device const uint *tile_meta [[buffer(3)]],
                                    device float *y_sorted [[buffer(4)]],
                                    constant uint *p [[buffer(30)]],
                                    uint2 tgp [[threadgroup_position_in_grid]],
                                    uint lid [[thread_index_in_threadgroup]],
                                    uint sidx [[simdgroup_index_in_threadgroup]]) {
  uint L = p[0], Eh = p[1];
  uint meta_off = tgp.y * 3u;
  uint e = tile_meta[meta_off + 0u];
  uint bin_start = tile_meta[meta_off + 1u];
  uint bin_len = tile_meta[meta_off + 2u];
  uint n0 = tgp.x * 16u;
  if (n0 >= L) return;
  threadgroup float As[16][16];
  threadgroup float Bs[16][16];
  threadgroup float Cs[16][16];
  uint sg_m = (sidx >> 1) * 8u;
  uint sg_n = (sidx & 1u) * 8u;
  simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint ngrp = Eh >> 5;
  ulong w_row_b = ulong(Eh >> 1);
  ulong w_base = ulong(e) * ulong(L) * w_row_b;
  ulong s_base = ulong(e) * ulong(L) * ulong(ngrp);
  for (uint k0 = 0u; k0 < Eh; k0 += 16u) {
    for (uint idx = lid; idx < 256u; idx += 128u) {
      uint r = idx >> 4;
      uint c = idx & 15u;
      As[r][c] = (r < bin_len && k0 + c < Eh)
               ? h_sorted[ulong(bin_start + r) * ulong(Eh) + ulong(k0 + c)]
               : 0.0f;
      uint kk = k0 + r;
      uint nn = n0 + c;
      if (kk < Eh && nn < L) {
        uchar bv = w[w_base + ulong(nn) * w_row_b + ulong(kk >> 1)];
        uint q = (kk & 1u) ? uint(bv >> 4) : uint(bv & 15u);
        float sc = m5_e8m0(s[s_base + ulong(nn) * ulong(ngrp) + ulong(kk >> 5)]);
        Bs[r][c] = M5_FP4_LUT[q] * sc;
      } else {
        Bs[r][c] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0u; kk < 16u; kk += 8u) {
      simdgroup_float8x8 ma, mb;
      simdgroup_load(ma, &As[sg_m][kk], 16);
      simdgroup_load(mb, &Bs[kk][sg_n], 16);
      simdgroup_multiply_accumulate(acc, ma, mb, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  simdgroup_store(acc, &Cs[sg_m][sg_n], 16);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = lid; idx < 256u; idx += 128u) {
    uint r = idx >> 4;
    uint c = idx & 15u;
    if (r < bin_len && n0 + c < L) {
      y_sorted[ulong(bin_start + r) * ulong(L) + ulong(n0 + c)] = Cs[r][c];
    }
  }
}

// Weighted scatter-add back to Y[t, n] using active_total from ind_args[3].
// Grid: (L, T, 1). p: T, L
kernel void m5_moe_scatter_add(device const float *y_sorted [[buffer(0)]],
                               device const uint *sorted_tok [[buffer(1)]],
                               device const float *sorted_w [[buffer(2)]],
                               device const uint *ind_args [[buffer(3)]],
                               device float *y [[buffer(4)]],
                               constant uint *p [[buffer(30)]],
                               uint2 gid [[thread_position_in_grid]]) {
  uint T = p[0], L = p[1];
  uint n = gid.x, t = gid.y;
  if (t >= T || n >= L) return;
  uint active = ind_args[3];
  float acc = 0.0f;
  for (uint i = 0u; i < active; i++) {
    if (sorted_tok[i] == t) {
      acc += sorted_w[i] * y_sorted[ulong(i) * ulong(L) + ulong(n)];
    }
  }
  y[ulong(t) * ulong(L) + ulong(n)] = acc;
}

// Gather X[sorted_tok[row], d] -> X_sorted[row, d] using active_total from ind_args[3].
// Grid: (L, T * topk, 1). p: L
kernel void m5_moe_gather_x(device const float *x [[buffer(0)]],
                            device const uint *sorted_tok [[buffer(1)]],
                            device const uint *ind_args [[buffer(2)]],
                            device float *x_sorted [[buffer(3)]],
                            constant uint *p [[buffer(30)]],
                            uint2 gid [[thread_position_in_grid]]) {
  uint L = p[0];
  uint d = gid.x, row = gid.y;
  if (d >= L || row >= ind_args[3]) return;
  uint t = sorted_tok[row];
  x_sorted[ulong(row) * ulong(L) + ulong(d)] = x[ulong(t) * ulong(L) + ulong(d)];
}
kernel void m5_moe_w2_sum(device const float *part [[buffer(0)]], device const float *ew [[buffer(1)]],
                          device float *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                          uint t [[thread_position_in_grid]]) {
  uint L = p[0], topk = p[1], n_tok = p[2];
  if (t >= n_tok * L) return;
  uint tok = t / L, row = t % L;
  float sum = 0.0f;
  for (uint k = 0; k < topk; k++) {
    float w = ew[ulong(tok) * topk + k];
    if (w != 0.0f) sum += w * part[(ulong(tok) * topk + k) * L + row];
  }
  out[t] = sum;
}

// Fused OCP MXFP4 (gs=32, E8M0) MoE w2 + weighted sum (kept for reference).
kernel void m5_moe_mxfp4_w2_red(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                device const float *h [[buffer(2)]], device const uint *eids [[buffer(3)]],
                                device const float *ew [[buffer(4)]], device float *out [[buffer(5)]],
                                constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint li [[thread_index_in_simdgroup]]) {
  uint Eh = p[0], L = p[1], topk = p[2];
  uint rgrps = (L + 3u) >> 2;
  uint tok = gt.y / rgrps;
  uint row = (gt.y % rgrps) * 4u + sg;
  if (row >= L) return;
  uint ngrp = Eh >> 5;
  uint g_sub = li >> 3;
  uint lane8 = li & 7u;
  float total = 0.0f;
  for (uint k = 0; k < topk; k++) {
    uint slot = tok * topk + k;
    uint eid = eids[slot];
    float wt = ew[slot];
    const device uchar *wr = w + (ulong(eid) * L + row) * (Eh >> 1);
    const device uchar *sr = s + (ulong(eid) * L + row) * ngrp;
    const device float4 *h4 = (const device float4 *)(h + ulong(slot) * Eh);
    float acc = 0.0f;
    for (uint g = g_sub; g < ngrp; g += 4u) {
      uint bo = (g << 4) + (lane8 << 1);
      uchar b0 = wr[bo], b1 = wr[bo + 1u];
      float4 hv = h4[(g << 3) + lane8];
      float sc = m5_e8m0(sr[g]);
      float d = m5_fp4(b0 & 15u) * hv.x + m5_fp4(b0 >> 4) * hv.y
              + m5_fp4(b1 & 15u) * hv.z + m5_fp4(b1 >> 4) * hv.w;
      acc += d * sc;
    }
    total += simd_sum(acc) * wt;
  }
  if (li == 0u) out[ulong(tok) * L + row] = total;
}

// Plain RMSNorm (for routed_norm_weight [L=768]): 128 threads per token.
// p: D, eps_bits
kernel void m5_rms(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                   device float *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                   uint2 gt [[thread_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh[4];
  uint D = p[0];
  float eps = as_type<float>(p[1]);
  uint tok = gt.y;
  const device float *xr = x + ulong(tok) * D;
  device float *dst = out + ulong(tok) * D;
  float ss = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float v = xr[i];
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (li == 0u) sh[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((sh[0] + sh[1] + sh[2] + sh[3]) / float(D) + eps);
  for (uint i = tid; i < D; i += 128u) {
    dst[i] = xr[i] * inv * m5_bf(w[i]);
  }
}

// ---- Mistral 5 Nano Native MTP + Draft Shortlist Kernels (#2528) ----

// WideResidual readout WITHOUT final RMSNorm: saves un-normed single-stream hidden state for MTP.
// streams: [T, S, D], read_logit: BF16 [S], out: [T, D]. p: D, S, n_tok
kernel void m5_wide_read_raw(device const float *streams [[buffer(0)]],
                             device const ushort *read_logit [[buffer(1)]],
                             device float *out [[buffer(2)]],
                             constant uint *p [[buffer(30)]],
                             uint t [[thread_position_in_grid]]) {
  uint D = p[0], S = p[1], n_tok = p[2];
  if (t >= n_tok * D) return;
  uint tok = t / D, col = t % D;
  float f0 = 1.0f / (1.0f + exp(-m5_bf(read_logit[0])));
  float f1 = S > 1u ? 1.0f / (1.0f + exp(-m5_bf(read_logit[1]))) : 0.0f;
  float f2 = S > 2u ? 1.0f / (1.0f + exp(-m5_bf(read_logit[2]))) : 0.0f;
  const device float *base = streams + ulong(tok) * S * D + col;
  out[t] = base[0] * f0 + (S > 1u ? base[D] * f1 : 0.0f) + (S > 2u ? base[2u * D] * f2 : 0.0f);
}

// GPU-indirect 8-bit affine F16-scale embedding lookup for MTP draft step:
// reads token id from `ids_buf[id_idx]` on GPU (zero CPU sync between draft steps).
// p: D, id_idx
kernel void m5_emb8_f16_buf(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                            device const half *b [[buffer(2)]], device const uint *ids_buf [[buffer(3)]],
                            device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                            uint col [[thread_position_in_grid]]) {
  uint D = p[0], id_idx = p[1];
  if (col >= D) return;
  uint row = ids_buf[id_idx];
  uint gs_n = D >> 6;
  uint g = col >> 6;
  out[col] = float(w[ulong(row) * D + col]) * float(s[ulong(row) * gs_n + g]) + float(b[ulong(row) * gs_n + g]);
}

// Plain RMSNorm with F32 weights (for GGUF MTP norms): 128 threads per token (gt.y = tok).
// p: D, eps_bits
kernel void m5_rms_f32(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                       device float *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                       uint2 gt [[thread_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh[4];
  uint D = p[0];
  float eps = as_type<float>(p[1]);
  uint tok = gt.y;
  const device float *xr = x + ulong(tok) * D;
  device float *dst = out + ulong(tok) * D;
  float ss = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float v = xr[i];
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (li == 0u) sh[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((sh[0] + sh[1] + sh[2] + sh[3]) / float(D) + eps);
  for (uint i = tid; i < D; i += 128u) {
    dst[i] = xr[i] * inv * w[i];
  }
}

// Concatenate two [T, D] buffers into [T, 2*D]: out[t, 0..D] = a[t], out[t, D..2D] = b[t].
// p: D, n_tok
kernel void m5_concat_f32(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                          device float *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                          uint t [[thread_position_in_grid]]) {
  uint D = p[0], n_tok = p[1];
  if (t >= n_tok * D) return;
  uint tok = t / D, col = t % D;
  out[ulong(tok) * (2u * D) + col] = a[t];
  out[ulong(tok) * (2u * D) + D + col] = b[t];
}

// GGUF Q8_0 matvec: 34 bytes per 32-element block (half d, char qs[32]).
// Vectorized: 4 blocks/iter per simdgroup (8 threads/block, 4 elems/thread), 4x fewer loop iters & scale reads.
// p: K, N, n_tok
kernel void m5_lin_q8_0(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]], constant uint *p [[buffer(30)]],
                        uint2 gt [[thread_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1];
  uint rgrps = (N + 3u) >> 2;
  uint tok = gt.y / rgrps;
  uint row = (gt.y % rgrps) * 4u + sg;
  if (row >= N) return;
  uint nblk = K >> 5;
  const device uchar *wr = w + ulong(row) * ulong(nblk) * 34ul;
  const device float4 *x4 = (const device float4 *)(x + ulong(tok) * K);
  uint b_sub = li >> 3;   // 0..3 -> 4 blocks/iter
  uint lane8 = li & 7u;   // 0..7 -> 4 elems each
  float acc = 0.0f;
  for (uint b = b_sub; b < nblk; b += 4u) {
    const device uchar *bp = wr + ulong(b) * 34ul;
    ushort dh = ushort(bp[0]) | (ushort(bp[1]) << 8);
    float d = float(as_type<half>(dh));
    uint qoff = 2u + (lane8 << 2);
    float4 qf = float4(float(char(bp[qoff])), float(char(bp[qoff + 1u])),
                       float(char(bp[qoff + 2u])), float(char(bp[qoff + 3u])));
    acc += dot(qf, x4[(b << 3) + lane8]) * d;
  }
  acc = simd_sum(acc);
  if (li == 0u) y[ulong(tok) * N + row] = acc;
}

// Plain F32 matvec (for GGUF F32 router gate_inp [N=512, K=3072]):
// 4 simdgroups (128 threads) = 4 output rows per threadgroup.
// p: K, N, n_tok
kernel void m5_f32_lin(device const float *w [[buffer(0)]], device const float *x [[buffer(1)]],
                       device float *y [[buffer(2)]], constant uint *p [[buffer(30)]],
                       uint2 gt [[thread_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1];
  uint rgrps = (N + 3u) >> 2;
  uint tok = gt.y / rgrps;
  uint row = (gt.y % rgrps) * 4u + sg;
  if (row >= N) return;
  const device float4 *w4 = (const device float4 *)(w + ulong(row) * K);
  const device float4 *x4 = (const device float4 *)(x + ulong(tok) * K);
  uint k4 = K >> 2;
  float acc = 0.0f;
  for (uint i = li; i < k4; i += 32u) {
    acc += dot(w4[i], x4[i]);
  }
  acc = simd_sum(acc);
  if (li == 0u) y[ulong(tok) * N + row] = acc;
}

// GGUF block_mxfp4 (type 39: 17 bytes per 32 elements = {uchar e, uchar qs[16]},
// where qs[j]&15 is elem j (0..15) and qs[j]>>4 is elem j+16 (16..31)).
// MoE w1 + clamped_relu2: 16 threads per block (2 elems each), 2 blocks/iter per simdgroup.
// p: L, Eh, topk, clamp_scale_bits
kernel void m5_moe_gguf_mxfp4_w1(device const uchar *w [[buffer(0)]],
                                 device const float *z [[buffer(1)]],
                                 device const uint *eids [[buffer(2)]],
                                 device float *out [[buffer(3)]],
                                 constant uint *p [[buffer(30)]],
                                 uint2 gt [[thread_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint li [[thread_index_in_simdgroup]]) {
  uint L = p[0], Eh = p[1], topk = p[2];
  float clamp_scale = as_type<float>(p[3]);
  uint rgrps = (Eh + 3u) >> 2;
  uint slot = gt.y / rgrps;
  uint row = (gt.y % rgrps) * 4u + sg;
  if (row >= Eh) return;
  uint tok = slot / topk;
  uint eid = eids[slot];
  uint nblk = L >> 5;
  const device uchar *wr = w + (ulong(eid) * Eh + row) * ulong(nblk) * 17ul;
  const device float *zr = z + ulong(tok) * L;
  uint b_sub = li >> 4;     // 0..1 -> 2 blocks in parallel per simdgroup
  uint lane16 = li & 15u;   // 0..15 -> elems lane16 and lane16+16
  float acc = 0.0f;
  for (uint b = b_sub; b < nblk; b += 2u) {
    const device uchar *bp = wr + ulong(b) * 17ul;
    float sc = m5_e8m0(bp[0]);
    uchar q = bp[1u + lane16];
    float v0 = m5_fp4(q & 15u) * zr[(b << 5) + lane16];
    float v1 = m5_fp4(q >> 4)  * zr[(b << 5) + lane16 + 16u];
    acc += (v0 + v1) * sc;
  }
  acc = simd_sum(acc);
  if (li == 0u) out[ulong(slot) * Eh + row] = m5_clamped_relu2_val(acc, clamp_scale);
}

// GGUF block_mxfp4 MoE w2 per-expert partial: out_part [T, topk, L]. p: Eh, L, topk
kernel void m5_moe_gguf_mxfp4_w2_part(device const uchar *w [[buffer(0)]],
                                      device const float *h [[buffer(1)]],
                                      device const uint *eids [[buffer(2)]],
                                      device float *out_part [[buffer(3)]],
                                      constant uint *p [[buffer(30)]],
                                      uint2 gt [[thread_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint li [[thread_index_in_simdgroup]]) {
  uint Eh = p[0], L = p[1], topk = p[2];
  uint rgrps = (L + 3u) >> 2;
  uint slot = gt.y / rgrps;
  uint row = (gt.y % rgrps) * 4u + sg;
  if (row >= L) return;
  uint eid = eids[slot];
  uint nblk = Eh >> 5;
  const device uchar *wr = w + (ulong(eid) * L + row) * ulong(nblk) * 17ul;
  const device float *hr = h + ulong(slot) * Eh;
  uint b_sub = li >> 4;
  uint lane16 = li & 15u;
  float acc = 0.0f;
  for (uint b = b_sub; b < nblk; b += 2u) {
    const device uchar *bp = wr + ulong(b) * 17ul;
    float sc = m5_e8m0(bp[0]);
    uchar q = bp[1u + lane16];
    float v0 = m5_fp4(q & 15u) * hr[(b << 5) + lane16];
    float v1 = m5_fp4(q >> 4)  * hr[(b << 5) + lane16 + 16u];
    acc += (v0 + v1) * sc;
  }
  acc = simd_sum(acc);
  if (li == 0u) out_part[ulong(slot) * L + row] = acc;
}

// Shortlisted 8-bit affine (F16 scales/biases, gs=64) lm_head matvec for MTP drafting:
// Coalesced 16-byte uint4 loads (8 groups/iter, 4 threads/group). p: K, sl_n
kernel void m5_lin8_f16_shortlist(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                                  device const half *b [[buffer(2)]], device const float *x [[buffer(3)]],
                                  device const uint *short_ids [[buffer(4)]], device float *y [[buffer(5)]],
                                  constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], sl_n = p[1];
  uint out_idx = gt.y * 4u + sg;
  if (out_idx >= sl_n) return;
  uint row = short_ids[out_idx];
  uint ngrp = K >> 6;
  const device uint4 *w16 = (const device uint4 *)(w + ulong(row) * K);
  const device half *sr = s + ulong(row) * ngrp;
  const device half *br = b + ulong(row) * ngrp;
  const device float4 *x4 = (const device float4 *)x;
  uint g_sub8 = li >> 2;
  uint l4 = li & 3u;
  float acc = 0.0f;
  for (uint g = g_sub8; g < ngrp; g += 8u) {
    uint4 qw = w16[(g << 2) + l4];
    float sc = float(sr[g]), bi = float(br[g]);
    uint base4 = (g << 4) + (l4 << 2);
    float4 wf0 = float4(as_type<uchar4>(qw.x)) * sc + bi;
    float4 wf1 = float4(as_type<uchar4>(qw.y)) * sc + bi;
    float4 wf2 = float4(as_type<uchar4>(qw.z)) * sc + bi;
    float4 wf3 = float4(as_type<uchar4>(qw.w)) * sc + bi;
    acc += dot(wf0, x4[base4]) + dot(wf1, x4[base4 + 1u])
         + dot(wf2, x4[base4 + 2u]) + dot(wf3, x4[base4 + 3u]);
  }
  acc = simd_sum(acc);
  if (li == 0u) y[out_idx] = acc;
}

// Argmax reduction writing directly into `out_ids[out_idx]` (for full-vocab MTP draft).
// p: n_parts, out_idx
kernel void m5_argr_at(device const float *part [[buffer(0)]], device uint *out_ids [[buffer(1)]],
                       constant uint *p [[buffer(30)]], uint li [[thread_index_in_simdgroup]]) {
  uint n = p[0], out_idx = p[1];
  float best_v = -INFINITY;
  uint best_i = 0xFFFFFFFFu;
  for (uint k = li; k < n; k += 32u) {
    float v = part[k * 2u];
    uint idx = as_type<uint>(part[k * 2u + 1u]);
    if (v > best_v || (v == best_v && idx < best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
  float mv = simd_max(best_v);
  uint mi = simd_min(best_v == mv ? best_i : 0xFFFFFFFFu);
  if (li == 0u) out_ids[out_idx] = mi;
}

// Argmax reduction mapping winning shortlist index through `short_ids` into `out_ids[out_idx]`.
// p: n_parts, out_idx
kernel void m5_argr_map_at(device const float *part [[buffer(0)]], device const uint *short_ids [[buffer(1)]],
                           device uint *out_ids [[buffer(2)]], constant uint *p [[buffer(30)]],
                           uint li [[thread_index_in_simdgroup]]) {
  uint n = p[0], out_idx = p[1];
  float best_v = -INFINITY;
  uint best_i = 0xFFFFFFFFu;
  for (uint k = li; k < n; k += 32u) {
    float v = part[k * 2u];
    uint idx = as_type<uint>(part[k * 2u + 1u]);
    if (v > best_v || (v == best_v && idx < best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
  float mv = simd_max(best_v);
  uint mi = simd_min(best_v == mv ? best_i : 0xFFFFFFFFu);
  if (li == 0u) out_ids[out_idx] = (mi == 0xFFFFFFFFu) ? 0xFFFFFFFFu : short_ids[mi];
}

// Snapshot-recording GDP conv1d+SiLU for zero-replay speculative verify (T <= 8):
// saves post-step conv state `snap[t, 0..3, c]` for each t in 0..T-1.
// p: C, T
kernel void m5_gdp_conv_silu_snap(device const float *x [[buffer(0)]], device float *st [[buffer(1)]],
                                  device const ushort *w [[buffer(2)]], device float *out [[buffer(3)]],
                                  device float *snap [[buffer(4)]],
                                  constant uint *p [[buffer(30)]], uint c [[thread_position_in_grid]]) {
  uint C = p[0], T = p[1];
  if (c >= C) return;
  float s0 = st[c];
  float s1 = st[C + c];
  float s2 = st[2u * C + c];
  float w0 = m5_bf(w[c * 4u + 0u]);
  float w1 = m5_bf(w[c * 4u + 1u]);
  float w2 = m5_bf(w[c * 4u + 2u]);
  float w3 = m5_bf(w[c * 4u + 3u]);
  for (uint t = 0; t < T; t++) {
    float xt = x[ulong(t) * C + c];
    float acc = s0 * w0 + s1 * w1 + s2 * w2 + xt * w3;
    out[ulong(t) * C + c] = m5_silu(acc);
    s0 = s1;
    s1 = s2;
    s2 = xt;
    device float *sn = snap + ulong(t) * 3ul * C;
    sn[c] = s0;
    sn[C + c] = s1;
    sn[2u * C + c] = s2;
  }
  st[c] = s0;
  st[C + c] = s1;
  st[2u * C + c] = s2;
}

// Fused Q+K+V causal conv1d + SiLU into contiguous GDP state slab (`-64` dispatches/pass!).
// Grid: gx = qC + kC + vC. p: [qC, kC, vC, T, st_off]
kernel void m5_gdp_conv3(device const float *xq [[buffer(0)]], device const float *xk [[buffer(1)]],
                         device const float *xv [[buffer(2)]], device float *state [[buffer(3)]],
                         device const ushort *wq [[buffer(4)]], device const ushort *wk [[buffer(5)]],
                         device const ushort *wv [[buffer(6)]], device float *oq [[buffer(7)]],
                         device float *ok [[buffer(8)]], device float *ov [[buffer(9)]],
                         constant uint *p [[buffer(30)]], uint g [[thread_position_in_grid]]) {
  uint qC = p[0], kC = p[1], vC = p[2], T = p[3], st_off = p[4];
  if (g >= qC + kC + vC) return;
  const device float *x; device float *st; const device ushort *w; device float *out;
  uint C, c;
  if (g < qC) {
    x = xq; st = state + st_off; w = wq; out = oq; C = qC; c = g;
  } else if (g < qC + kC) {
    x = xk; st = state + st_off + 3u * qC; w = wk; out = ok; C = kC; c = g - qC;
  } else {
    x = xv; st = state + st_off + 3u * (qC + kC); w = wv; out = ov; C = vC; c = g - qC - kC;
  }
  float s0 = st[c], s1 = st[C + c], s2 = st[2u * C + c];
  float w0 = m5_bf(w[c * 4u + 0u]), w1 = m5_bf(w[c * 4u + 1u]),
        w2 = m5_bf(w[c * 4u + 2u]), w3 = m5_bf(w[c * 4u + 3u]);
  for (uint t = 0u; t < T; ++t) {
    float xt = x[ulong(t) * C + c];
    out[ulong(t) * C + c] = m5_silu(s0 * w0 + s1 * w1 + s2 * w2 + xt * w3);
    s0 = s1; s1 = s2; s2 = xt;
  }
  st[c] = s0; st[C + c] = s1; st[2u * C + c] = s2;
}

// Fused Q+K+V causal conv1d + SiLU + snapshot into single contiguous vsnap slab (`[slot, total_gdp_floats]`)!
// Grid: gx = qC + kC + vC. p: [qC, kC, vC, T, st_off, slot_stride]
kernel void m5_gdp_conv3_snap(device const float *xq [[buffer(0)]], device const float *xk [[buffer(1)]],
                              device const float *xv [[buffer(2)]], device float *state [[buffer(3)]],
                              device const ushort *wq [[buffer(4)]], device const ushort *wk [[buffer(5)]],
                              device const ushort *wv [[buffer(6)]], device float *oq [[buffer(7)]],
                              device float *ok [[buffer(8)]], device float *ov [[buffer(9)]],
                              device float *vsnap [[buffer(10)]],
                              constant uint *p [[buffer(30)]], uint g [[thread_position_in_grid]]) {
  uint qC = p[0], kC = p[1], vC = p[2], T = p[3], st_off = p[4], slot_stride = p[5];
  if (g >= qC + kC + vC) return;
  const device float *x; const device ushort *w; device float *out;
  uint C, c, sub_off;
  if (g < qC) {
    x = xq; w = wq; out = oq; C = qC; c = g; sub_off = 0u;
  } else if (g < qC + kC) {
    x = xk; w = wk; out = ok; C = kC; c = g - qC; sub_off = 3u * qC;
  } else {
    x = xv; w = wv; out = ov; C = vC; c = g - qC - kC; sub_off = 3u * (qC + kC);
  }
  ulong base_off = ulong(st_off) + sub_off;
  device float *st = state + base_off;
  float s0 = st[c], s1 = st[C + c], s2 = st[2u * C + c];
  float w0 = m5_bf(w[c * 4u + 0u]), w1 = m5_bf(w[c * 4u + 1u]),
        w2 = m5_bf(w[c * 4u + 2u]), w3 = m5_bf(w[c * 4u + 3u]);
  for (uint t = 0u; t < T; ++t) {
    float xt = x[ulong(t) * C + c];
    out[ulong(t) * C + c] = m5_silu(s0 * w0 + s1 * w1 + s2 * w2 + xt * w3);
    s0 = s1; s1 = s2; s2 = xt;
    if (t + 1u < T) {
      device float *sn = vsnap + ulong(t) * slot_stride + base_off;
      sn[c] = s0; sn[C + c] = s1; sn[2u * C + c] = s2;
    }
  }
  st[c] = s0; st[C + c] = s1; st[2u * C + c] = s2;
}

// Snapshot-recording GDP Householder SSM for zero-replay speculative verify (T <= 8):
// 4-v-row tiled GDP SSM with per-token snapshot saving into `snap[t, H, vd, kd]` for t in 0..T-2.
// p: H, kd, vd, nh, T, has_lb, lb_bits, slot_stride, snap_off
kernel void m5_gdp_ssm_snap(device const float *q_c [[buffer(0)]], device const float *k_c [[buffer(1)]],
                            device const float *v_c [[buffer(2)]], device const float *decay [[buffer(3)]],
                            device const float *beta_raw [[buffer(4)]], device const ushort *A_log [[buffer(5)]],
                            device const ushort *dt_bias [[buffer(6)]], device float *S [[buffer(7)]],
                            device float *out [[buffer(8)]], device float *snap [[buffer(9)]],
                            constant uint *p [[buffer(30)]],
                            uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint H = p[0], kd = p[1], vd = p[2], nh = p[3], T = p[4], has_lb = p[5];
  float lb = as_type<float>(p[6]);
  uint slot_stride = p[7], snap_off = p[8];
  uint vblocks = (vd + 3u) >> 2;
  uint hv = gt.y;
  uint h = hv / vblocks;
  uint v0 = (hv % vblocks) << 2;
  if (h >= H || v0 >= vd) return;
  uint k_off = li * 4u;
  bool h1 = (v0 + 1u) < vd, h2 = (v0 + 2u) < vd, h3 = (v0 + 3u) < vd;
  ulong elem_off = (ulong(h) * vd + v0) * kd + k_off;
  ulong stride = (slot_stride != 0u) ? ulong(slot_stride) : (ulong(H) * vd * kd);
  device float *sp0 = S + elem_off;
  device float *sp1 = h1 ? (sp0 + kd) : sp0;
  device float *sp2 = h2 ? (sp0 + 2ul * kd) : sp0;
  device float *sp3 = h3 ? (sp0 + 3ul * kd) : sp0;
  float4 sv0 = float4(sp0[0], sp0[1], sp0[2], sp0[3]);
  float4 sv1 = h1 ? float4(sp1[0], sp1[1], sp1[2], sp1[3]) : float4(0.0f);
  float4 sv2 = h2 ? float4(sp2[0], sp2[1], sp2[2], sp2[3]) : float4(0.0f);
  float4 sv3 = h3 ? float4(sp3[0], sp3[1], sp3[2], sp3[3]) : float4(0.0f);
  float neg_exp_A = -exp(m5_bf(A_log[h]));
  float dtb = m5_bf(dt_bias[h]);
  float q_scale = rsqrt(float(kd));

  for (uint t = 0; t < T; t++) {
    float g = neg_exp_A * m5_softplus(decay[ulong(t) * H + h] + dtb);
    if (has_lb != 0u && g < lb) g = lb;
    float eg = exp(g);
    sv0 *= eg; sv1 *= eg; sv2 *= eg; sv3 *= eg;

    for (uint u = 0; u < nh; u++) {
      const device float *kp = k_c + ((ulong(t) * H + h) * nh + u) * kd + k_off;
      float4 ku = float4(kp[0], kp[1], kp[2], kp[3]);
      float kn2 = simd_sum(dot(ku, ku));
      ku *= rsqrt(kn2 + 1e-12f);
      float bu = 1.0f / (1.0f + exp(-beta_raw[(ulong(t) * H + h) * nh + u]));
      ulong vbase = ((ulong(t) * H + h) * nh + u) * vd + v0;
      sv0 += (v_c[vbase] - simd_sum(dot(sv0, ku))) * bu * ku;
      if (h1) sv1 += (v_c[vbase + 1u] - simd_sum(dot(sv1, ku))) * bu * ku;
      if (h2) sv2 += (v_c[vbase + 2u] - simd_sum(dot(sv2, ku))) * bu * ku;
      if (h3) sv3 += (v_c[vbase + 3u] - simd_sum(dot(sv3, ku))) * bu * ku;
    }

    const device float *qp = q_c + (ulong(t) * H + h) * kd + k_off;
    float4 qu = float4(qp[0], qp[1], qp[2], qp[3]);
    float qn2 = simd_sum(dot(qu, qu));
    qu *= rsqrt(qn2 + 1e-12f);
    float o0 = simd_sum(dot(sv0, qu)) * q_scale;
    float o1 = h1 ? (simd_sum(dot(sv1, qu)) * q_scale) : 0.0f;
    float o2 = h2 ? (simd_sum(dot(sv2, qu)) * q_scale) : 0.0f;
    float o3 = h3 ? (simd_sum(dot(sv3, qu)) * q_scale) : 0.0f;
    if (li == 0u) {
      ulong obase = (ulong(t) * H + h) * vd + v0;
      out[obase] = o0;
      if (h1) out[obase + 1u] = o1;
      if (h2) out[obase + 2u] = o2;
      if (h3) out[obase + 3u] = o3;
    }

    if (t + 1u < T) {
      device float *snp0 = snap + ulong(t) * stride + ulong(snap_off) + elem_off;
      snp0[0] = sv0.x; snp0[1] = sv0.y; snp0[2] = sv0.z; snp0[3] = sv0.w;
      if (h1) { device float *snp1 = snp0 + kd; snp1[0] = sv1.x; snp1[1] = sv1.y; snp1[2] = sv1.z; snp1[3] = sv1.w; }
      if (h2) { device float *snp2 = snp0 + 2ul * kd; snp2[0] = sv2.x; snp2[1] = sv2.y; snp2[2] = sv2.z; snp2[3] = sv2.w; }
      if (h3) { device float *snp3 = snp0 + 3ul * kd; snp3[0] = sv3.x; snp3[1] = sv3.y; snp3[2] = sv3.z; snp3[3] = sv3.w; }
    }
  }

  sp0[0] = sv0.x; sp0[1] = sv0.y; sp0[2] = sv0.z; sp0[3] = sv0.w;
  if (h1) { sp1[0] = sv1.x; sp1[1] = sv1.y; sp1[2] = sv1.z; sp1[3] = sv1.w; }
  if (h2) { sp2[0] = sv2.x; sp2[1] = sv2.y; sp2[2] = sv2.z; sp2[3] = sv2.w; }
  if (h3) { sp3[0] = sv3.x; sp3[1] = sv3.y; sp3[2] = sv3.z; sp3[3] = sv3.w; }
}

// Partial argmax for row `row` of a batched logits buffer [T, vocab]:
// 256 threads per block, 64 blocks -> writes (val, as_float(idx)) into part[block*2..block*2+1].
// p: vocab, n_parts, row
kernel void m5_argp_row(device const float *logits [[buffer(0)]], device float *part [[buffer(1)]],
                        constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh_v[8];
  threadgroup uint sh_i[8];
  uint vocab = p[0], n_parts = p[1], row = p[2];
  uint blk = gt.y;
  const device float *lr = logits + ulong(row) * vocab;
  uint stride = n_parts * 256u;
  float best_v = -INFINITY;
  uint best_i = 0xFFFFFFFFu;
  for (uint i = blk * 256u + tid; i < vocab; i += stride) {
    float v = lr[i];
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
  float mv = simd_max(best_v);
  uint mi = simd_min(best_v == mv ? best_i : 0xFFFFFFFFu);
  if (li == 0u) {
    sh_v[sg] = mv;
    sh_i[sg] = mi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = li < 8u ? sh_v[li] : -INFINITY;
    uint idx = li < 8u ? sh_i[li] : 0xFFFFFFFFu;
    float gv = simd_max(v);
    uint gi = simd_min(v == gv ? idx : 0xFFFFFFFFu);
    if (li == 0u) {
      part[blk * 2u] = gv;
      part[blk * 2u + 1u] = as_type<float>(gi);
    }
  }
}

// Batched multi-row argmax partial (all n rows in 1 dispatch, zero inter-row barriers!).
// Grid: gx=256, gy=n * n_parts, tg=256. p: [vocab, n_parts]
kernel void m5_argp_rows(device const float *logits [[buffer(0)]], device float *part [[buffer(1)]],
                         constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh_v[8];
  threadgroup uint sh_i[8];
  uint vocab = p[0], n_parts = p[1];
  uint row = gt.y / n_parts;
  uint blk = gt.y % n_parts;
  const device float *lr = logits + ulong(row) * vocab;
  uint stride = n_parts * 256u;
  float best_v = -INFINITY;
  uint best_i = 0xFFFFFFFFu;
  for (uint i = blk * 256u + tid; i < vocab; i += stride) {
    float v = lr[i];
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
  float mv = simd_max(best_v);
  uint mi = simd_min(best_v == mv ? best_i : 0xFFFFFFFFu);
  if (li == 0u) { sh_v[sg] = mv; sh_i[sg] = mi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = li < 8u ? sh_v[li] : -INFINITY;
    uint idx = li < 8u ? sh_i[li] : 0xFFFFFFFFu;
    float gv = simd_max(v);
    uint gi = simd_min(v == gv ? idx : 0xFFFFFFFFu);
    if (li == 0u) {
      ulong out_off = (ulong(row) * n_parts + blk) * 2ul;
      part[out_off] = gv;
      part[out_off + 1ul] = as_type<float>(gi);
    }
  }
}

// Batched multi-row argmax final reduce (all n rows in 1 dispatch!).
// Grid: gx=32, gy=n, tg=32. p: [n_parts]
kernel void m5_argr_rows(device const float *part [[buffer(0)]], device uint *out [[buffer(1)]],
                         constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                         uint li [[thread_index_in_simdgroup]]) {
  uint n_parts = p[0];
  uint row = gt.y;
  const device float *pr = part + ulong(row) * n_parts * 2ul;
  float best_v = -INFINITY;
  uint best_i = 0xFFFFFFFFu;
  for (uint i = li; i < n_parts; i += 32u) {
    float v = pr[i * 2u];
    uint idx = as_type<uint>(pr[i * 2u + 1u]);
    if (v > best_v || (v == best_v && idx < best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
  float mv = simd_max(best_v);
  uint mi = simd_min(best_v == mv ? best_i : 0xFFFFFFFFu);
  if (li == 0u) out[row] = mi;
}

// Fast GPU float4 copy from `src + src_off4` to `dst` (for zero-CPU-stall GDP snapshot restore).
// p: n4, src_off4
kernel void m5_copy_f4(device float4 *dst [[buffer(0)]], device const float4 *src [[buffer(1)]],
                       constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint n4 = p[0], src_off4 = p[1];
  if (t >= n4) return;
  dst[t] = src[ulong(src_off4) + t];
}

// Copy [n_rows, H] hidden state into taps[p0 + row, tap_idx * H ..] for DFlash 2 training.
// p: n_rows, H, n_taps, tap_idx, p0
kernel void m5_copy_tap_at(device const float *src [[buffer(0)]], device float *taps [[buffer(1)]],
                           constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint n_rows = p[0], H = p[1], n_taps = p[2], tap_idx = p[3], p0 = p[4];
  if (t >= n_rows * H) return;
  uint row = t / H, col = t % H;
  taps[ulong(p0 + row) * (n_taps * H) + ulong(tap_idx) * H + col] = src[t];
}

// Elementwise add: dst[i] += src[i]. p: total
kernel void m5_add_inplace(device float *dst [[buffer(0)]], device const float *src [[buffer(1)]],
                           constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  if (t >= p[0]) return;
  dst[t] += src[t];
}

// Convert float4 -> half4 for Metal 4 TensorOps qwmmhh.
kernel void m5_f2h4(device const float4 *src [[buffer(0)]], device half4 *dst [[buffer(1)]],
                    uint t [[thread_position_in_grid]]) {
  dst[t] = half4(src[t]);
}

// ---------------------------------------------------------------------------
// Native DSA Sparse Attention Indexer + Top-K Selection + Sparse MQA Attend
// ---------------------------------------------------------------------------

static inline ushort m5_float_to_ord16(float x) {
  if (isnan(x)) return ushort(1);
  uint bits = as_type<uint>(x);
  uint ord = ((bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u)) >> 16;
  return ord == 0u ? ushort(1) : ushort(ord);
}

// Standard LayerNorm with BF16 weight + bias: out[t, d] = (x - mean) * rsqrt(var + eps) * w + b.
// 128 threads (4 simdgroups) per token (gt.y = tok). p: D, eps_bits
kernel void m5_layernorm_bf16(device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                              device const ushort *b [[buffer(2)]], device float *out [[buffer(3)]],
                              constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint li [[thread_index_in_simdgroup]]) {
  threadgroup float sh_s[4];
  threadgroup float sh_v[4];
  uint D = p[0];
  float eps = as_type<float>(p[1]);
  uint tok = gt.y;
  const device float *xr = x + ulong(tok) * D;
  device float *yr = out + ulong(tok) * D;

  float s = 0.0f;
  for (uint i = tid; i < D; i += 128u) s += xr[i];
  s = simd_sum(s);
  if (li == 0u) sh_s[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mean = (sh_s[0] + sh_s[1] + sh_s[2] + sh_s[3]) / float(D);

  float v = 0.0f;
  for (uint i = tid; i < D; i += 128u) {
    float df = xr[i] - mean;
    v += df * df;
  }
  v = simd_sum(v);
  if (li == 0u) sh_v[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt((sh_v[0] + sh_v[1] + sh_v[2] + sh_v[3]) / float(D) + eps);

  for (uint i = tid; i < D; i += 128u) {
    yr[i] = (xr[i] - mean) * inv * m5_bf(w[i]) + m5_bf(b[i]);
  }
}

// Fused DSA indexer k_norm (LayerNorm on di=128) + FP16 write to ik16[p0 + tok, 0..di-1].
// 1 simdgroup (32 threads) per token (gt.y = tok); supports di multiple of 32 (up to 256).
// p: di, p0, eps_bits
kernel void m5_dsa_idx_k_write(device const float *k [[buffer(0)]], device const ushort *w [[buffer(1)]],
                               device const ushort *b [[buffer(2)]], device half *ik16 [[buffer(3)]],
                               constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                               uint li [[thread_index_in_simdgroup]]) {
  uint di = p[0], p0 = p[1];
  float eps = as_type<float>(p[2]);
  uint tok = gt.y;
  const device float *kr = k + ulong(tok) * di;
  device half *dst = ik16 + ulong(p0 + tok) * di;

  float s = 0.0f;
  for (uint i = li; i < di; i += 32u) s += kr[i];
  float mean = simd_sum(s) / float(di);

  float v = 0.0f;
  for (uint i = li; i < di; i += 32u) {
    float df = kr[i] - mean;
    v += df * df;
  }
  float inv = rsqrt(simd_sum(v) / float(di) + eps);

  for (uint i = li; i < di; i += 32u) {
    dst[i] = half((kr[i] - mean) * inv * m5_bf(w[i]) + m5_bf(b[i]));
  }
}

// DSA indexer scoring for a batch of Q queries (q0..q0+Q-1) against keys j in 0..lim_max-1.
// 4 simdgroups (128 threads) per TG = 4 keys per TG; each simdgroup holds ik16[j] in float4
// registers (di=128 -> 4 floats/thread) and scores all Q queries in one DRAM pass over ik16!
// iq: [n_tok, Hi, di], iw: [n_tok, Hi], ik16: [max_pos, di], scores: [Q, stride] ushort (ord16).
// p: Hi, di, p0, q0, Q, lim_max, stride
kernel void m5_dsa_idx_score(device const float *iq [[buffer(0)]], device const float *iw [[buffer(1)]],
                             device const half *ik16 [[buffer(2)]], device ushort *scores [[buffer(3)]],
                             constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint li [[thread_index_in_simdgroup]]) {
  uint Hi = p[0], di = p[1], p0 = p[2], q0 = p[3], Q = p[4], lim_max = p[5], stride = p[6];
  uint j = gt.y * 4u + sg;
  if (j >= lim_max) return;

  // Hold key row ik16[j, 0..127] in registers (4 floats per lane for di=128)
  const device half *kp = ik16 + ulong(j) * di + li * 4u;
  float4 kreg = float4(float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3]));

  for (uint q = 0; q < Q; q++) {
    uint tok = q0 + q;
    uint lim = p0 + tok + 1u;
    if (j >= lim) {
      if (li == 0u) scores[ulong(q) * stride + j] = ushort(0);
      continue;
    }
    const device float *qbase = iq + ulong(tok) * (Hi * di);
    const device float *wbase = iw + ulong(tok) * Hi;
    float acc = 0.0f;
    for (uint h = 0; h < Hi; h++) {
      const device float *qp = qbase + ulong(h) * di + li * 4u;
      float4 qv = float4(qp[0], qp[1], qp[2], qp[3]);
      float d = simd_sum(dot(qv, kreg));
      acc += (d > 0.0f ? d : 0.0f) * wbase[h];
    }
    if (li == 0u) {
      scores[ulong(q) * stride + j] = m5_float_to_ord16(acc);
    }
  }
}

// 2-pass 8-bit Radix Histogram Top-K selection: 1 TG of 256 threads per query q (gt.y = q).
// Linear O(lim) time, 1 KB threadgroup memory, exact top-K over ord16 scores up to 1M context!
// scores: [Q, stride] ushort, sel: [n_tok, topk] uint.
// p: p0, q0, topk, stride
kernel void m5_dsa_idx_topk(device const ushort *scores [[buffer(0)]], device uint *sel [[buffer(1)]],
                            constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint li [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint hist[256];
  threadgroup uint tg_thresh16;
  threadgroup uint tg_above_hi;
  threadgroup uint tg_thresh_hi;
  threadgroup uint tg_above_all;
  threadgroup uint sh_gt[8];
  threadgroup uint sh_eq[8];

  uint p0 = p[0], q0 = p[1], topk = p[2], stride = p[3];
  uint q = gt.y;
  uint tok = q0 + q;
  uint lim = p0 + tok + 1u;
  device uint *out = sel + ulong(tok) * topk;

  if (lim <= topk) {
    for (uint j = tid; j < lim; j += 256u) out[j] = j;
    return;
  }

  const device ushort *sc = scores + ulong(q) * stride;

  // Pass 1: high byte histogram (256 buckets)
  atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = tid; j < lim; j += 256u) {
    uint hi = uint(sc[j]) >> 8;
    atomic_fetch_add_explicit(&hist[hi], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint cum = 0u;
    uint thi = 0u;
    for (int b = 255; b >= 0; b--) {
      uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
      if (cum + c >= topk) {
        thi = uint(b);
        break;
      }
      cum += c;
    }
    tg_thresh_hi = thi;
    tg_above_hi = cum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 2: low byte histogram for entries matching thresh_hi
  uint thi = tg_thresh_hi;
  atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = tid; j < lim; j += 256u) {
    uint v = uint(sc[j]);
    if ((v >> 8) == thi) {
      atomic_fetch_add_explicit(&hist[v & 0xFFu], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint cum = tg_above_hi;
    uint tlo = 0u;
    for (int b = 255; b >= 0; b--) {
      uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
      if (cum + c >= topk) {
        tlo = uint(b);
        break;
      }
      cum += c;
    }
    tg_thresh16 = (thi << 8) | tlo;
    tg_above_all = cum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 3: deterministic ascending scatter over 256-key tiles (zero atomics, lowest-index tie-break!)
  uint th16 = tg_thresh16;
  uint strict_base = 0u;
  uint eq_base = tg_above_all;
  for (uint base = 0u; base < lim; base += 256u) {
    uint j = base + tid;
    uint is_gt = 0u, is_eq = 0u;
    if (j < lim) {
      uint v = uint(sc[j]);
      if (v > th16) is_gt = 1u;
      else if (v == th16) is_eq = 1u;
    }
    uint gt_pre = simd_prefix_exclusive_sum(is_gt);
    uint eq_pre = simd_prefix_exclusive_sum(is_eq);
    uint gt_sg = simd_sum(is_gt);
    uint eq_sg = simd_sum(is_eq);
    if (li == 0u) {
      sh_gt[sg] = gt_sg;
      sh_eq[sg] = eq_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off_gt = 0u, off_eq = 0u;
    for (uint s = 0u; s < sg; s++) {
      off_gt += sh_gt[s];
      off_eq += sh_eq[s];
    }
    uint tot_gt = off_gt + gt_sg;
    uint tot_eq = off_eq + eq_sg;
    for (uint s = sg + 1u; s < 8u; s++) {
      tot_gt += sh_gt[s];
      tot_eq += sh_eq[s];
    }
    if (is_gt != 0u) {
      uint pos = strict_base + off_gt + gt_pre;
      if (pos < topk) out[pos] = j;
    } else if (is_eq != 0u) {
      uint pos = eq_base + off_eq + eq_pre;
      if (pos < topk) out[pos] = j;
    }
    strict_base += tot_gt;
    eq_base += tot_eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Sparse Causal NoPE MQA attention (n_kv=1, n_heads=16, hd=256) using top-K indices `sel`.
// Automatically falls back to exact dense `0..lim-1` for any token with `lim <= topk`.
// p: n_heads, hd, p0, topk, scale_bits
kernel void m5_dsa_attend_sparse(device const float *q [[buffer(0)]], device const half *k16 [[buffer(1)]],
                                 device const half *v16 [[buffer(2)]], device const uint *sel [[buffer(3)]],
                                 device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                                 uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint nh = p[0], hd = p[1], p0 = p[2], topk = p[3];
  float scale = as_type<float>(p[4]);
  uint th = gt.y;
  uint tok = th / nh, head = th % nh;
  uint lim = p0 + tok + 1u;
  bool sparse = lim > topk;
  uint cnt = sparse ? topk : lim;
  const device uint *srow = sel + ulong(tok) * topk;
  const device float *qp = q + (ulong(tok) * nh + head) * hd + li * 8u;
  float4 q0 = float4(qp[0], qp[1], qp[2], qp[3]);
  float4 q1 = float4(qp[4], qp[5], qp[6], qp[7]);
  float4 a0 = float4(0.0f), a1 = float4(0.0f);
  float m = -INFINITY;
  float l = 0.0f;
  for (uint si = 0; si < cnt; si++) {
    uint j = sparse ? srow[si] : si;
    const device half *kp = k16 + ulong(j) * hd + li * 8u;
    float4 k0 = float4(float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3]));
    float4 k1 = float4(float(kp[4]), float(kp[5]), float(kp[6]), float(kp[7]));
    float sc = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
    float mn = sc > m ? sc : m;
    float alpha = exp(m - mn);
    float w = exp(sc - mn);
    const device half *vp = v16 + ulong(j) * hd + li * 8u;
    float4 v0 = float4(float(vp[0]), float(vp[1]), float(vp[2]), float(vp[3]));
    float4 v1 = float4(float(vp[4]), float(vp[5]), float(vp[6]), float(vp[7]));
    a0 = a0 * alpha + v0 * w;
    a1 = a1 * alpha + v1 * w;
    l = l * alpha + w;
    m = mn;
  }
  float inv_l = 1.0f / l;
  device float *op = out + (ulong(tok) * nh + head) * hd + li * 8u;
  a0 *= inv_l; a1 *= inv_l;
  op[0] = a0.x; op[1] = a0.y; op[2] = a0.z; op[3] = a0.w;
  op[4] = a1.x; op[5] = a1.y; op[6] = a1.z; op[7] = a1.w;
}

// Split-K FlashDecoding for Sparse NoPE MQA (T=1..8) across S=8 splits over top-K indices `sel`.
// p: nh, hd, p0, topk, splits, scale_bits
kernel void m5_dsa_attend_sparse_split(device const float *q [[buffer(0)]], device const half *k16 [[buffer(1)]],
                                       device const half *v16 [[buffer(2)]], device const uint *sel [[buffer(3)]],
                                       device float *part_o [[buffer(4)]], device float *part_ml [[buffer(5)]],
                                       constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                       uint li [[thread_index_in_simdgroup]]) {
  uint nh = p[0], hd = p[1], p0 = p[2], topk = p[3], splits = p[4];
  float scale = as_type<float>(p[5]);
  uint ths = gt.y;
  uint th = ths / splits, sp = ths % splits;
  uint tok = th / nh;
  uint lim = p0 + tok + 1u;
  bool sparse = lim > topk;
  uint cnt = sparse ? topk : lim;
  uint chunk = (cnt + splits - 1u) / splits;
  uint s0 = sp * chunk;
  uint s1 = min(cnt, s0 + chunk);
  const device uint *srow = sel + ulong(tok) * topk;
  const device float *qp = q + ulong(th) * hd + li * 8u;
  float4 q0 = float4(qp[0], qp[1], qp[2], qp[3]);
  float4 q1 = float4(qp[4], qp[5], qp[6], qp[7]);
  float4 a0 = float4(0.0f), a1 = float4(0.0f);
  float m = -INFINITY;
  float l = 0.0f;
  for (uint si = s0; si < s1; si++) {
    uint j = sparse ? srow[si] : si;
    const device half *kp = k16 + ulong(j) * hd + li * 8u;
    float4 k0 = float4(float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3]));
    float4 k1 = float4(float(kp[4]), float(kp[5]), float(kp[6]), float(kp[7]));
    float sc = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
    float mn = sc > m ? sc : m;
    float alpha = exp(m - mn);
    float w = exp(sc - mn);
    const device half *vp = v16 + ulong(j) * hd + li * 8u;
    float4 v0 = float4(float(vp[0]), float(vp[1]), float(vp[2]), float(vp[3]));
    float4 v1 = float4(float(vp[4]), float(vp[5]), float(vp[6]), float(vp[7]));
    a0 = a0 * alpha + v0 * w;
    a1 = a1 * alpha + v1 * w;
    l = l * alpha + w;
    m = mn;
  }
  device float *op = part_o + ulong(ths) * hd + li * 8u;
  op[0] = a0.x; op[1] = a0.y; op[2] = a0.z; op[3] = a0.w;
  op[4] = a1.x; op[5] = a1.y; op[6] = a1.z; op[7] = a1.w;
  if (li == 0u) {
    part_ml[ths * 2u] = m;
    part_ml[ths * 2u + 1u] = l;
  }
}

// ===== Track #4 ("Atlus-To-Go"): Sensitivity-Tiered Mixed MXFP4 (Hot) + 2-bit MX2 (Cold) MoE =====
// MX2 format: gs=64 weights packed as 16 bytes (uint4, 2 bits/weight) + 1 FP16 scale (2 bytes) = 2.25 bpw.
// Optimal 4-level symmetric Lloyd-Max Gaussian centroids: {-1.510418, -0.452780, +0.452780, +1.510418}.
constant float M5_MX2_LUT[4] = { -1.510418f, -0.452780f, 0.452780f, 1.510418f };

// GPU quantizer: MXFP4 [512, rows, cols/2] (gs=32 E8M0) -> MX2 [K_cold, rows, cols/4] (gs=64 FP16).
// 1 thread per 64-weight group. Grid: gx = 128, gy = (K_cold * rows * (cols/64) + 127) / 128, tg = 128.
// p: [K_cold, rows, cols]
kernel void m5_mxfp4_to_mx2(device const uchar *w_src [[buffer(0)]], device const uchar *s_src [[buffer(1)]],
                            device const uint *cold_eids [[buffer(2)]],
                            device uchar *w_dst [[buffer(3)]], device half *s_dst [[buffer(4)]],
                            constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]]) {
  uint K_cold = p[0], rows = p[1], cols = p[2];
  uint ngrp64 = cols >> 6;
  ulong total = ulong(K_cold) * rows * ngrp64;
  ulong idx = ulong(gt.y) * 128u + gt.x;
  if (idx >= total) return;
  uint g64 = uint(idx % ngrp64);
  ulong row_all = idx / ngrp64;
  uint row = uint(row_all % rows);
  uint c_idx = uint(row_all / rows);
  uint eid = cold_eids[c_idx];

  // Dequantize 2 consecutive MXFP4 blocks (64 weights)
  uint g32 = g64 << 1;
  uint ngrp32 = cols >> 5;
  ulong src_rbytes = ulong(cols >> 1);
  const device uint4 *wr = (const device uint4 *)(w_src + (ulong(eid) * rows + row) * src_rbytes);
  const device uchar *sr = s_src + (ulong(eid) * rows + row) * ngrp32;

  float v[64];
  float sum2 = 0.0f;
  for (uint b = 0u; b < 2u; b++) {
    uint4 qw = wr[g32 + b];
    float sc = m5_e8m0(sr[g32 + b]);
    uint words[4] = { qw.x, qw.y, qw.z, qw.w };
    for (uint wi = 0u; wi < 4u; wi++) {
      uint ww = words[wi];
      for (uint ni = 0u; ni < 8u; ni++) {
        float val = M5_FP4_LUT[(ww >> (ni * 4u)) & 15u] * sc;
        v[b * 32u + wi * 8u + ni] = val;
        sum2 += val * val;
      }
    }
  }
  float s = sqrt(sum2 / 64.0f) * 1.0645f; // initial RMS -> Lloyd-Max scale
  if (s < 1e-8f) {
    device uint4 *wd = (device uint4 *)(w_dst + idx * 16u);
    *wd = uint4(0u);
    s_dst[idx] = half(0.0f);
    return;
  }
  // 3 iterations of closed-form MSE-optimal Lloyd-Max scale & code refinement
  for (uint it = 0u; it < 3u; it++) {
    float thr = 0.981599f * s;
    float num = 0.0f, den = 0.0f;
    for (uint i = 0u; i < 64u; i++) {
      float x = v[i];
      uint q = (x >= 0.0f) ? ((x > thr) ? 3u : 2u) : ((-x > thr) ? 0u : 1u);
      float c = M5_MX2_LUT[q];
      num += x * c;
      den += c * c;
    }
    if (den > 0.0f) s = max(num / den, 1e-8f);
  }
  float sh = float(half(s));
  float thr = 0.981599f * sh;
  uint packed[4] = { 0u, 0u, 0u, 0u };
  for (uint wi = 0u; wi < 4u; wi++) {
    uint pw = 0u;
    for (uint k = 0u; k < 16u; k++) {
      float x = v[wi * 16u + k];
      uint q = (x >= 0.0f) ? ((x > thr) ? 3u : 2u) : ((-x > thr) ? 0u : 1u);
      pw |= (q << (k * 2u));
    }
    packed[wi] = pw;
  }
  device uint4 *wd = (device uint4 *)(w_dst + idx * 16u);
  *wd = uint4(packed[0], packed[1], packed[2], packed[3]);
  s_dst[idx] = half(s);
}

// Helper macro: dot product of 64 MX2 weights (uint4) against 16 float4 activations (x4[base16..base16+15]).
#define M5_MX2_DOT16(QW, X4, BASE16, ACC, SC) { \
  uint w0 = QW.x, w1 = QW.y, w2 = QW.z, w3 = QW.w; \
  float4 a0 = X4[(BASE16)],       a1 = X4[(BASE16) + 1u]; \
  float4 a2 = X4[(BASE16) + 2u],  a3 = X4[(BASE16) + 3u]; \
  float d = M5_MX2_LUT[w0 & 3u] * a0.x + M5_MX2_LUT[(w0 >> 2) & 3u] * a0.y \
          + M5_MX2_LUT[(w0 >> 4) & 3u] * a0.z + M5_MX2_LUT[(w0 >> 6) & 3u] * a0.w \
          + M5_MX2_LUT[(w0 >> 8) & 3u] * a1.x + M5_MX2_LUT[(w0 >> 10) & 3u] * a1.y \
          + M5_MX2_LUT[(w0 >> 12) & 3u] * a1.z + M5_MX2_LUT[(w0 >> 14) & 3u] * a1.w \
          + M5_MX2_LUT[(w0 >> 16) & 3u] * a2.x + M5_MX2_LUT[(w0 >> 18) & 3u] * a2.y \
          + M5_MX2_LUT[(w0 >> 20) & 3u] * a2.z + M5_MX2_LUT[(w0 >> 22) & 3u] * a2.w \
          + M5_MX2_LUT[(w0 >> 24) & 3u] * a3.x + M5_MX2_LUT[(w0 >> 26) & 3u] * a3.y \
          + M5_MX2_LUT[(w0 >> 28) & 3u] * a3.z + M5_MX2_LUT[w0 >> 30] * a3.w; \
  float4 b0 = X4[(BASE16) + 4u],  b1 = X4[(BASE16) + 5u]; \
  float4 b2 = X4[(BASE16) + 6u],  b3 = X4[(BASE16) + 7u]; \
  d += M5_MX2_LUT[w1 & 3u] * b0.x + M5_MX2_LUT[(w1 >> 2) & 3u] * b0.y \
     + M5_MX2_LUT[(w1 >> 4) & 3u] * b0.z + M5_MX2_LUT[(w1 >> 6) & 3u] * b0.w \
     + M5_MX2_LUT[(w1 >> 8) & 3u] * b1.x + M5_MX2_LUT[(w1 >> 10) & 3u] * b1.y \
     + M5_MX2_LUT[(w1 >> 12) & 3u] * b1.z + M5_MX2_LUT[(w1 >> 14) & 3u] * b1.w \
     + M5_MX2_LUT[(w1 >> 16) & 3u] * b2.x + M5_MX2_LUT[(w1 >> 18) & 3u] * b2.y \
     + M5_MX2_LUT[(w1 >> 20) & 3u] * b2.z + M5_MX2_LUT[(w1 >> 22) & 3u] * b2.w \
     + M5_MX2_LUT[(w1 >> 24) & 3u] * b3.x + M5_MX2_LUT[(w1 >> 26) & 3u] * b3.y \
     + M5_MX2_LUT[(w1 >> 28) & 3u] * b3.z + M5_MX2_LUT[w1 >> 30] * b3.w; \
  float4 c0 = X4[(BASE16) + 8u],  c1 = X4[(BASE16) + 9u]; \
  float4 c2 = X4[(BASE16) + 10u], c3 = X4[(BASE16) + 11u]; \
  d += M5_MX2_LUT[w2 & 3u] * c0.x + M5_MX2_LUT[(w2 >> 2) & 3u] * c0.y \
     + M5_MX2_LUT[(w2 >> 4) & 3u] * c0.z + M5_MX2_LUT[(w2 >> 6) & 3u] * c0.w \
     + M5_MX2_LUT[(w2 >> 8) & 3u] * c1.x + M5_MX2_LUT[(w2 >> 10) & 3u] * c1.y \
     + M5_MX2_LUT[(w2 >> 12) & 3u] * c1.z + M5_MX2_LUT[(w2 >> 14) & 3u] * c1.w \
     + M5_MX2_LUT[(w2 >> 16) & 3u] * c2.x + M5_MX2_LUT[(w2 >> 18) & 3u] * c2.y \
     + M5_MX2_LUT[(w2 >> 20) & 3u] * c2.z + M5_MX2_LUT[(w2 >> 22) & 3u] * c2.w \
     + M5_MX2_LUT[(w2 >> 24) & 3u] * c3.x + M5_MX2_LUT[(w2 >> 26) & 3u] * c3.y \
     + M5_MX2_LUT[(w2 >> 28) & 3u] * c3.z + M5_MX2_LUT[w2 >> 30] * c3.w; \
  float4 e0 = X4[(BASE16) + 12u], e1 = X4[(BASE16) + 13u]; \
  float4 e2 = X4[(BASE16) + 14u], e3 = X4[(BASE16) + 15u]; \
  d += M5_MX2_LUT[w3 & 3u] * e0.x + M5_MX2_LUT[(w3 >> 2) & 3u] * e0.y \
     + M5_MX2_LUT[(w3 >> 4) & 3u] * e0.z + M5_MX2_LUT[(w3 >> 6) & 3u] * e0.w \
     + M5_MX2_LUT[(w3 >> 8) & 3u] * e1.x + M5_MX2_LUT[(w3 >> 10) & 3u] * e1.y \
     + M5_MX2_LUT[(w3 >> 12) & 3u] * e1.z + M5_MX2_LUT[(w3 >> 14) & 3u] * e1.w \
     + M5_MX2_LUT[(w3 >> 16) & 3u] * e2.x + M5_MX2_LUT[(w3 >> 18) & 3u] * e2.y \
     + M5_MX2_LUT[(w3 >> 20) & 3u] * e2.z + M5_MX2_LUT[(w3 >> 22) & 3u] * e2.w \
     + M5_MX2_LUT[(w3 >> 24) & 3u] * e3.x + M5_MX2_LUT[(w3 >> 26) & 3u] * e3.y \
     + M5_MX2_LUT[(w3 >> 28) & 3u] * e3.z + M5_MX2_LUT[w3 >> 30] * e3.w; \
  ACC += d * SC; \
}

// Helper macro: 2-row mixed MXFP4/MX2 dot product body (shared by direct & indirect w1/w2 kernels).
#define M5_MIXED_DOT_BODY(W_HOT, S_HOT, W_COLD, S_COLD, EID_MAP, X4, EID, OUT_ROWS, IN_COLS, ROW0, ROW1, LI, ACC0, ACC1) { \
  uint mp = EID_MAP[EID]; \
  uint leid = mp & 0x7FFFFFFFu; \
  if ((mp & 0x80000000u) == 0u) { \
    uint ngrp = (IN_COLS) >> 5; \
    ulong rbytes = ulong((IN_COLS) >> 1); \
    const device uint4 *wr0 = (const device uint4 *)((W_HOT) + (ulong(leid) * (OUT_ROWS) + (ROW0)) * rbytes); \
    const device uint4 *wr1 = (const device uint4 *)((W_HOT) + (ulong(leid) * (OUT_ROWS) + (ROW1)) * rbytes); \
    const device uchar *sr0 = (S_HOT) + (ulong(leid) * (OUT_ROWS) + (ROW0)) * ngrp; \
    const device uchar *sr1 = (S_HOT) + (ulong(leid) * (OUT_ROWS) + (ROW1)) * ngrp; \
    for (uint g = (LI); g < ngrp; g += 32u) { \
      uint4 qw0 = wr0[g], qw1 = wr1[g]; \
      float sc0 = m5_e8m0(sr0[g]), sc1 = m5_e8m0(sr1[g]); \
      uint b8 = g << 3; \
      float4 zv0 = (X4)[b8],      zv1 = (X4)[b8 + 1u]; \
      float4 zv2 = (X4)[b8 + 2u], zv3 = (X4)[b8 + 3u]; \
      float4 zv4 = (X4)[b8 + 4u], zv5 = (X4)[b8 + 5u]; \
      float4 zv6 = (X4)[b8 + 6u], zv7 = (X4)[b8 + 7u]; \
      for (uint r = 0u; r < 2u; r++) { \
        uint4 qw = (r == 0u) ? qw0 : qw1; \
        float sc = (r == 0u) ? sc0 : sc1; \
        uint w0 = qw.x, w1 = qw.y, w2 = qw.z, w3 = qw.w; \
        float d = M5_FP4_LUT[w0 & 15u] * zv0.x + M5_FP4_LUT[(w0 >> 4) & 15u] * zv0.y \
                + M5_FP4_LUT[(w0 >> 8) & 15u] * zv0.z + M5_FP4_LUT[(w0 >> 12) & 15u] * zv0.w \
                + M5_FP4_LUT[(w0 >> 16) & 15u] * zv1.x + M5_FP4_LUT[(w0 >> 20) & 15u] * zv1.y \
                + M5_FP4_LUT[(w0 >> 24) & 15u] * zv1.z + M5_FP4_LUT[w0 >> 28] * zv1.w \
                + M5_FP4_LUT[w1 & 15u] * zv2.x + M5_FP4_LUT[(w1 >> 4) & 15u] * zv2.y \
                + M5_FP4_LUT[(w1 >> 8) & 15u] * zv2.z + M5_FP4_LUT[(w1 >> 12) & 15u] * zv2.w \
                + M5_FP4_LUT[(w1 >> 16) & 15u] * zv3.x + M5_FP4_LUT[(w1 >> 20) & 15u] * zv3.y \
                + M5_FP4_LUT[(w1 >> 24) & 15u] * zv3.z + M5_FP4_LUT[w1 >> 28] * zv3.w \
                + M5_FP4_LUT[w2 & 15u] * zv4.x + M5_FP4_LUT[(w2 >> 4) & 15u] * zv4.y \
                + M5_FP4_LUT[(w2 >> 8) & 15u] * zv4.z + M5_FP4_LUT[(w2 >> 12) & 15u] * zv4.w \
                + M5_FP4_LUT[(w2 >> 16) & 15u] * zv5.x + M5_FP4_LUT[(w2 >> 20) & 15u] * zv5.y \
                + M5_FP4_LUT[(w2 >> 24) & 15u] * zv5.z + M5_FP4_LUT[w2 >> 28] * zv5.w \
                + M5_FP4_LUT[w3 & 15u] * zv6.x + M5_FP4_LUT[(w3 >> 4) & 15u] * zv6.y \
                + M5_FP4_LUT[(w3 >> 8) & 15u] * zv6.z + M5_FP4_LUT[(w3 >> 12) & 15u] * zv6.w \
                + M5_FP4_LUT[(w3 >> 16) & 15u] * zv7.x + M5_FP4_LUT[(w3 >> 20) & 15u] * zv7.y \
                + M5_FP4_LUT[(w3 >> 24) & 15u] * zv7.z + M5_FP4_LUT[w3 >> 28] * zv7.w; \
        if (r == 0u) ACC0 += d * sc; else ACC1 += d * sc; \
      } \
    } \
  } else { \
    uint ngrp64 = (IN_COLS) >> 6; \
    ulong rbytes = ulong((IN_COLS) >> 2); \
    const device uint4 *wr0 = (const device uint4 *)((W_COLD) + (ulong(leid) * (OUT_ROWS) + (ROW0)) * rbytes); \
    const device uint4 *wr1 = (const device uint4 *)((W_COLD) + (ulong(leid) * (OUT_ROWS) + (ROW1)) * rbytes); \
    const device half *sr0 = (S_COLD) + (ulong(leid) * (OUT_ROWS) + (ROW0)) * ngrp64; \
    const device half *sr1 = (S_COLD) + (ulong(leid) * (OUT_ROWS) + (ROW1)) * ngrp64; \
    for (uint g = (LI); g < ngrp64; g += 32u) { \
      uint4 qw0 = wr0[g], qw1 = wr1[g]; \
      float sc0 = float(sr0[g]), sc1 = float(sr1[g]); \
      uint b16 = g << 4; \
      M5_MX2_DOT16(qw0, (X4), b16, ACC0, sc0); \
      M5_MX2_DOT16(qw1, (X4), b16, ACC1, sc1); \
    } \
  } \
}

// Mixed MXFP4/MX2 MoE w1 (direct, 2 rows/SG). p: L, Eh, topk, clamp_scale_bits
kernel void m5_moe_mixed_w1_b2(device const uchar *w_hot [[buffer(0)]], device const uchar *s_hot [[buffer(1)]],
                               device const uchar *w_cold [[buffer(2)]], device const half *s_cold [[buffer(3)]],
                               device const uint *eid_map [[buffer(4)]], device const float *z [[buffer(5)]],
                               device const uint *eids [[buffer(6)]], device float *out [[buffer(7)]],
                               constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
  uint L = p[0], Eh = p[1], topk = p[2];
  float clamp_scale = as_type<float>(p[3]);
  uint rgrps = (Eh + 7u) >> 3;
  uint slot = gt.y / rgrps;
  uint row0 = (gt.y % rgrps) * 8u + sg * 2u;
  if (row0 >= Eh) return;
  uint eid = eids[slot];
  if (eid == 0xFFFFFFFFu) return;
  uint row1 = min(row0 + 1u, Eh - 1u);
  bool has1 = (row0 + 1u) < Eh;
  uint tok = slot / topk;
  const device float4 *z4 = (const device float4 *)(z + ulong(tok) * L);
  float acc0 = 0.0f, acc1 = 0.0f;
  M5_MIXED_DOT_BODY(w_hot, s_hot, w_cold, s_cold, eid_map, z4, eid, Eh, L, row0, row1, li, acc0, acc1);
  acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
  if (li == 0u) {
    out[ulong(slot) * Eh + row0] = m5_clamped_relu2_val(acc0, clamp_scale);
    if (has1) out[ulong(slot) * Eh + row1] = m5_clamped_relu2_val(acc1, clamp_scale);
  }
}

// Mixed MXFP4/MX2 MoE w1 (indirect DTop-p, 2 rows/SG). p: L, Eh, topk, clamp_scale_bits
kernel void m5_moe_mixed_w1_b2_ind(device const uchar *w_hot [[buffer(0)]], device const uchar *s_hot [[buffer(1)]],
                                   device const uchar *w_cold [[buffer(2)]], device const half *s_cold [[buffer(3)]],
                                   device const uint *eid_map [[buffer(4)]], device const float *z [[buffer(5)]],
                                   device const uint *eids [[buffer(6)]], device float *out [[buffer(7)]],
                                   device const uint *active_slots [[buffer(8)]],
                                   constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
  uint L = p[0], Eh = p[1], topk = p[2];
  float clamp_scale = as_type<float>(p[3]);
  uint rgrps = (Eh + 7u) >> 3;
  uint slot = active_slots[gt.y / rgrps];
  uint row0 = (gt.y % rgrps) * 8u + sg * 2u;
  if (row0 >= Eh) return;
  uint eid = eids[slot];
  if (eid == 0xFFFFFFFFu) return;
  uint row1 = min(row0 + 1u, Eh - 1u);
  bool has1 = (row0 + 1u) < Eh;
  uint tok = slot / topk;
  const device float4 *z4 = (const device float4 *)(z + ulong(tok) * L);
  float acc0 = 0.0f, acc1 = 0.0f;
  M5_MIXED_DOT_BODY(w_hot, s_hot, w_cold, s_cold, eid_map, z4, eid, Eh, L, row0, row1, li, acc0, acc1);
  acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
  if (li == 0u) {
    out[ulong(slot) * Eh + row0] = m5_clamped_relu2_val(acc0, clamp_scale);
    if (has1) out[ulong(slot) * Eh + row1] = m5_clamped_relu2_val(acc1, clamp_scale);
  }
}

// Mixed MXFP4/MX2 MoE w2_part (direct, 2 rows/SG). p: Eh, L, topk
kernel void m5_moe_mixed_w2_part_b2(device const uchar *w_hot [[buffer(0)]], device const uchar *s_hot [[buffer(1)]],
                                    device const uchar *w_cold [[buffer(2)]], device const half *s_cold [[buffer(3)]],
                                    device const uint *eid_map [[buffer(4)]], device const float *h [[buffer(5)]],
                                    device const uint *eids [[buffer(6)]], device float *out_part [[buffer(7)]],
                                    constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
  uint Eh = p[0], L = p[1], topk = p[2];
  (void)topk;
  uint rgrps = (L + 7u) >> 3;
  uint slot = gt.y / rgrps;
  uint row0 = (gt.y % rgrps) * 8u + sg * 2u;
  if (row0 >= L) return;
  uint eid = eids[slot];
  if (eid == 0xFFFFFFFFu) return;
  uint row1 = min(row0 + 1u, L - 1u);
  bool has1 = (row0 + 1u) < L;
  const device float4 *h4 = (const device float4 *)(h + ulong(slot) * Eh);
  float acc0 = 0.0f, acc1 = 0.0f;
  M5_MIXED_DOT_BODY(w_hot, s_hot, w_cold, s_cold, eid_map, h4, eid, L, Eh, row0, row1, li, acc0, acc1);
  acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
  if (li == 0u) {
    out_part[ulong(slot) * L + row0] = acc0;
    if (has1) out_part[ulong(slot) * L + row1] = acc1;
  }
}

// Mixed MXFP4/MX2 MoE w2_part (indirect DTop-p, 2 rows/SG). p: Eh, L, topk
kernel void m5_moe_mixed_w2_part_b2_ind(device const uchar *w_hot [[buffer(0)]], device const uchar *s_hot [[buffer(1)]],
                                        device const uchar *w_cold [[buffer(2)]], device const half *s_cold [[buffer(3)]],
                                        device const uint *eid_map [[buffer(4)]], device const float *h [[buffer(5)]],
                                        device const uint *eids [[buffer(6)]], device float *out_part [[buffer(7)]],
                                        device const uint *active_slots [[buffer(8)]],
                                        constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                        uint sg [[simdgroup_index_in_threadgroup]], uint li [[thread_index_in_simdgroup]]) {
  uint Eh = p[0], L = p[1], topk = p[2];
  (void)topk;
  uint rgrps = (L + 7u) >> 3;
  uint slot = active_slots[gt.y / rgrps];
  uint row0 = (gt.y % rgrps) * 8u + sg * 2u;
  if (row0 >= L) return;
  uint eid = eids[slot];
  if (eid == 0xFFFFFFFFu) return;
  uint row1 = min(row0 + 1u, L - 1u);
  bool has1 = (row0 + 1u) < L;
  const device float4 *h4 = (const device float4 *)(h + ulong(slot) * Eh);
  float acc0 = 0.0f, acc1 = 0.0f;
  M5_MIXED_DOT_BODY(w_hot, s_hot, w_cold, s_cold, eid_map, h4, eid, L, Eh, row0, row1, li, acc0, acc1);
  acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
  if (li == 0u) {
    out_part[ulong(slot) * L + row0] = acc0;
    if (has1) out_part[ulong(slot) * L + row1] = acc1;
  }
}

#undef M5_MIXED_DOT_BODY
#undef M5_MX2_DOT16

// Q4 affine (gs=64, FP16 s/b) shortlisted lm_head projection for MTP drafting with Q4 lm_head.
// Grid: gx = 128, gy = (sl_n + 3) / 4, tg = 128. p: [K, sl_n]
kernel void m5_lin4_f16_shortlist(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                                  device const half *b [[buffer(2)]], device const float *x [[buffer(3)]],
                                  device const uint *short_ids [[buffer(4)]], device float *y [[buffer(5)]],
                                  constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], sl_n = p[1];
  uint out_idx = gt.y * 4u + sg;
  if (out_idx >= sl_n) return;
  uint row = short_ids[out_idx];
  uint ngrp = K >> 6;
  const device uint4 *w16 = (const device uint4 *)(w + ulong(row) * (K >> 1));
  const device half *sr = s + ulong(row) * ngrp;
  const device half *br = b + ulong(row) * ngrp;
  const device float4 *x4 = (const device float4 *)x;
  uint g_sub16 = li >> 1;
  uint l2 = li & 1u;
  float acc = 0.0f;
  for (uint g = g_sub16; g < ngrp; g += 16u) {
    uint4 qw = w16[(g << 1) + l2];
    float sc = float(sr[g]), bi = float(br[g]);
    uint base4 = (g << 4) + (l2 << 3);
    uint words[4] = { qw.x, qw.y, qw.z, qw.w };
    for (uint wi = 0u; wi < 4u; wi++) {
      uint ww = words[wi];
      float4 lo = float4(float(ww & 15u), float((ww >> 4) & 15u), float((ww >> 8) & 15u), float((ww >> 12) & 15u)) * sc + bi;
      float4 hi = float4(float((ww >> 16) & 15u), float((ww >> 20) & 15u), float((ww >> 24) & 15u), float(ww >> 28)) * sc + bi;
      acc += dot(lo, x4[base4 + wi * 2u]) + dot(hi, x4[base4 + wi * 2u + 1u]);
    }
  }
  acc = simd_sum(acc);
  if (li == 0u) y[out_idx] = acc;
}

// ===== Native MLX MTP Converter Kernels (GGUF blk.40 -> 16B-aligned MLX safetensors) =====
// Bit-for-bit lossless GGUF block_mxfp4 (17B: 1B e8m0 + 16B split-half qs[0..15])
// -> MLX OCP MXFP4 (separate 16B sequential-nibble w[0..15] + 1B e8m0 s).
// 1 thread per 32-weight block. Grid: gx = 128, gy = (n_blocks + 127) / 128, tg = 128. p: [n_blocks]
kernel void m5_gguf_mxfp4_to_mlx(device const uchar *src [[buffer(0)]],
                                 device uchar *w_dst [[buffer(1)]],
                                 device uchar *s_dst [[buffer(2)]],
                                 constant uint *p [[buffer(30)]],
                                 uint2 gt [[thread_position_in_grid]]) {
  uint n_blocks = p[0];
  ulong b = ulong(gt.y) * 128ul + gt.x;
  if (b >= n_blocks) return;
  const device uchar *bp = src + b * 17ul;
  s_dst[b] = bp[0];
  device uchar *wp = w_dst + b * 16ul;
  for (uint k = 0u; k < 8u; k++) {
    uchar q0 = bp[1u + 2u * k];
    uchar q1 = bp[1u + 2u * k + 1u];
    wp[k]      = (q0 & 15u) | ((q1 & 15u) << 4);
    wp[8u + k] = (q0 >> 4)  | ((q1 >> 4) << 4);
  }
}

// GGUF Q8_0 (2 consecutive 34B blocks = 64 weights) -> MLX affine Q8 (gs=64, U8 w + F16 s + F16 b).
// 1 thread per 64-weight group. Grid: gx = 128, gy = (n_groups64 + 127) / 128, tg = 128. p: [n_groups64]
kernel void m5_gguf_q8_0_to_mlx_q8(device const uchar *src [[buffer(0)]],
                                   device uchar *w_dst [[buffer(1)]],
                                   device half *s_dst [[buffer(2)]],
                                   device half *b_dst [[buffer(3)]],
                                   constant uint *p [[buffer(30)]],
                                   uint2 gt [[thread_position_in_grid]]) {
  uint n_groups64 = p[0];
  ulong g = ulong(gt.y) * 128ul + gt.x;
  if (g >= n_groups64) return;
  float v[64];
  float mn = INFINITY, mx = -INFINITY;
  for (uint blk = 0u; blk < 2u; blk++) {
    const device uchar *bp = src + (g * 2ul + blk) * 34ul;
    ushort dbits = ushort(bp[0]) | (ushort(bp[1]) << 8);
    float d = float(as_type<half>(dbits));
    const device char *qs = (const device char *)(bp + 2u);
    for (uint i = 0u; i < 32u; i++) {
      float val = float(qs[i]) * d;
      v[blk * 32u + i] = val;
      if (val < mn) mn = val;
      if (val > mx) mx = val;
    }
  }
  float span = mx - mn;
  float sc = (span > 1e-12f) ? (span / 255.0f) : 0.0f;
  float inv_sc = (sc > 0.0f) ? (1.0f / float(half(sc))) : 0.0f;
  float bh = float(half(mn));
  device uchar *wp = w_dst + g * 64ul;
  for (uint i = 0u; i < 64u; i++) {
    float qf = (sc > 0.0f) ? rint((v[i] - bh) * inv_sc) : 0.0f;
    qf = clamp(qf, 0.0f, 255.0f);
    wp[i] = uchar(uint(qf));
  }
  s_dst[g] = half(sc);
  b_dst[g] = half(mn);
}

// ===== Multi-Slot Concurrent Batched Decode Kernels (B = 1..8, 0-ULP Bit-Exact vs B=1) =====

// Bit-exact 2-row/simdgroup (8 rows/TG) Q8 batched matmul for n_tok = 1..8:
// Uses the exact factored `dq * sc + sx * bi` formula and `g_sub8 = li >> 2, l4 = li & 3`
// reduction order of `m5_lin8_f16` so B=2..8 matches B=1 to 0 ULPs while reading weights ONCE!
// Grid: gx = 128, gy = (N + 7) / 8, tg = 128. p: [K, N, n_tok, clamp_scale_bits]
kernel void m5_lin8_f16_mv(device const uchar *w [[buffer(0)]], device const half *s [[buffer(1)]],
                           device const half *b [[buffer(2)]], device const float *x [[buffer(3)]],
                           device float *out [[buffer(4)]], constant uint *p [[buffer(30)]],
                           uint2 gt [[thread_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], N = p[1], n_tok = p[2];
  float cs = as_type<float>(p[3]);
  bool do_cr2 = (p[3] != 0u);
  uint row0 = gt.y * 8u + sg * 2u;
  if (row0 >= N) return;
  uint row1 = min(row0 + 1u, N - 1u);
  bool has1 = (row0 + 1u) < N;
  uint ngrp = K >> 6;
  uint k4 = K >> 2;
  const device uint4 *w16_0 = (const device uint4 *)(w + ulong(row0) * K);
  const device uint4 *w16_1 = (const device uint4 *)(w + ulong(row1) * K);
  const device half *sr0 = s + ulong(row0) * ngrp, *br0 = b + ulong(row0) * ngrp;
  const device half *sr1 = s + ulong(row1) * ngrp, *br1 = b + ulong(row1) * ngrp;
  const device float4 *x4 = (const device float4 *)x;
  uint g_sub8 = li >> 2;
  uint l4 = li & 3u;

  for (uint t0 = 0u; t0 < n_tok; t0 += 4u) {
    uint rem = n_tok - t0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (uint g = g_sub8; g < ngrp; g += 8u) {
      uint idx = (g << 2) + l4;
      uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
      float sc0 = float(sr0[g]), bi0 = float(br0[g]);
      float sc1 = float(sr1[g]), bi1 = float(br1[g]);
      float4 f00 = float4(as_type<uchar4>(qw0.x)), f01 = float4(as_type<uchar4>(qw0.y)),
             f02 = float4(as_type<uchar4>(qw0.z)), f03 = float4(as_type<uchar4>(qw0.w));
      float4 f10 = float4(as_type<uchar4>(qw1.x)), f11 = float4(as_type<uchar4>(qw1.y)),
             f12 = float4(as_type<uchar4>(qw1.z)), f13 = float4(as_type<uchar4>(qw1.w));
      ulong base4 = ulong(t0) * k4 + (g << 4) + (l4 << 2);
      {
        float4 xv0 = x4[base4], xv1 = x4[base4 + 1u], xv2 = x4[base4 + 2u], xv3 = x4[base4 + 3u];
        float4 sx4 = xv0 + xv1 + xv2 + xv3;
        float sx = sx4.x + sx4.y + sx4.z + sx4.w;
        a0 += (dot(f00, xv0) + dot(f01, xv1) + dot(f02, xv2) + dot(f03, xv3)) * sc0 + sx * bi0;
        b0 += (dot(f10, xv0) + dot(f11, xv1) + dot(f12, xv2) + dot(f13, xv3)) * sc1 + sx * bi1;
      }
      if (rem > 1u) {
        ulong o1 = base4 + k4;
        float4 xv0 = x4[o1], xv1 = x4[o1 + 1u], xv2 = x4[o1 + 2u], xv3 = x4[o1 + 3u];
        float4 sx4 = xv0 + xv1 + xv2 + xv3;
        float sx = sx4.x + sx4.y + sx4.z + sx4.w;
        a1 += (dot(f00, xv0) + dot(f01, xv1) + dot(f02, xv2) + dot(f03, xv3)) * sc0 + sx * bi0;
        b1 += (dot(f10, xv0) + dot(f11, xv1) + dot(f12, xv2) + dot(f13, xv3)) * sc1 + sx * bi1;
      }
      if (rem > 2u) {
        ulong o2 = base4 + 2ul * k4;
        float4 xv0 = x4[o2], xv1 = x4[o2 + 1u], xv2 = x4[o2 + 2u], xv3 = x4[o2 + 3u];
        float4 sx4 = xv0 + xv1 + xv2 + xv3;
        float sx = sx4.x + sx4.y + sx4.z + sx4.w;
        a2 += (dot(f00, xv0) + dot(f01, xv1) + dot(f02, xv2) + dot(f03, xv3)) * sc0 + sx * bi0;
        b2 += (dot(f10, xv0) + dot(f11, xv1) + dot(f12, xv2) + dot(f13, xv3)) * sc1 + sx * bi1;
      }
      if (rem > 3u) {
        ulong o3 = base4 + 3ul * k4;
        float4 xv0 = x4[o3], xv1 = x4[o3 + 1u], xv2 = x4[o3 + 2u], xv3 = x4[o3 + 3u];
        float4 sx4 = xv0 + xv1 + xv2 + xv3;
        float sx = sx4.x + sx4.y + sx4.z + sx4.w;
        a3 += (dot(f00, xv0) + dot(f01, xv1) + dot(f02, xv2) + dot(f03, xv3)) * sc0 + sx * bi0;
        b3 += (dot(f10, xv0) + dot(f11, xv1) + dot(f12, xv2) + dot(f13, xv3)) * sc1 + sx * bi1;
      }
    }
    a0 = simd_sum(a0); b0 = simd_sum(b0);
    if (rem > 1u) { a1 = simd_sum(a1); b1 = simd_sum(b1); }
    if (rem > 2u) { a2 = simd_sum(a2); b2 = simd_sum(b2); }
    if (rem > 3u) { a3 = simd_sum(a3); b3 = simd_sum(b3); }
    if (li == 0u) {
      if (do_cr2) {
        a0 = m5_clamped_relu2_val(a0, cs); b0 = m5_clamped_relu2_val(b0, cs);
        if (rem > 1u) { a1 = m5_clamped_relu2_val(a1, cs); b1 = m5_clamped_relu2_val(b1, cs); }
        if (rem > 2u) { a2 = m5_clamped_relu2_val(a2, cs); b2 = m5_clamped_relu2_val(b2, cs); }
        if (rem > 3u) { a3 = m5_clamped_relu2_val(a3, cs); b3 = m5_clamped_relu2_val(b3, cs); }
      }
      out[ulong(t0) * N + row0] = a0; if (has1) out[ulong(t0) * N + row1] = b0;
      if (rem > 1u) { out[ulong(t0 + 1u) * N + row0] = a1; if (has1) out[ulong(t0 + 1u) * N + row1] = b1; }
      if (rem > 2u) { out[ulong(t0 + 2u) * N + row0] = a2; if (has1) out[ulong(t0 + 2u) * N + row1] = b2; }
      if (rem > 3u) { out[ulong(t0 + 3u) * N + row0] = a3; if (has1) out[ulong(t0 + 3u) * N + row1] = b3; }
    }
  }
}

// Bit-exact 2-row/simdgroup (8 rows/TG) fused Q8 QKVG for n_tok = 1..8 (factored `dq * sc + sx * bi`).
// Grid: gx = 128, gy = (qd + kd + vd + od + 7) / 8, tg = 128. p: [K, q_dim, k_dim, v_dim, o_dim, n_tok]
kernel void m5_qkvg_f16_mv(device const float *x [[buffer(0)]],
                           device const uchar *wq [[buffer(1)]], device const half *sq [[buffer(2)]], device const half *bq [[buffer(3)]],
                           device const uchar *wk [[buffer(4)]], device const half *sk [[buffer(5)]], device const half *bk [[buffer(6)]],
                           device const uchar *wv [[buffer(7)]], device const half *sv [[buffer(8)]], device const half *bv [[buffer(9)]],
                           device const uchar *wg [[buffer(10)]], device const half *sg_ [[buffer(11)]], device const half *bg [[buffer(12)]],
                           device float *oq [[buffer(13)]], device float *ok [[buffer(14)]],
                           device float *ov [[buffer(15)]], device float *og [[buffer(16)]],
                           constant uint *p [[buffer(30)]],
                           uint2 gt [[thread_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint li [[thread_index_in_simdgroup]]) {
  uint K = p[0], qd = p[1], kd = p[2], vd = p[3], od = p[4], n_tok = p[5];
  uint tot = qd + kd + vd + od;
  uint gr0 = gt.y * 8u + sg * 2u;
  if (gr0 >= tot) return;
  const device uchar *w; const device half *s; const device half *b; device float *out;
  uint row0, N;
  if (gr0 < qd) { w = wq; s = sq; b = bq; out = oq; row0 = gr0; N = qd; }
  else if (gr0 < qd + kd) { w = wk; s = sk; b = bk; out = ok; row0 = gr0 - qd; N = kd; }
  else if (gr0 < qd + kd + vd) { w = wv; s = sv; b = bv; out = ov; row0 = gr0 - qd - kd; N = vd; }
  else { w = wg; s = sg_; b = bg; out = og; row0 = gr0 - qd - kd - vd; N = od; }
  uint row1 = min(row0 + 1u, N - 1u);
  bool has1 = (row0 + 1u) < N;
  uint ngrp = K >> 6;
  uint k4 = K >> 2;
  const device uint4 *w16_0 = (const device uint4 *)(w + ulong(row0) * K);
  const device uint4 *w16_1 = (const device uint4 *)(w + ulong(row1) * K);
  const device half *sr0 = s + ulong(row0) * ngrp, *br0 = b + ulong(row0) * ngrp;
  const device half *sr1 = s + ulong(row1) * ngrp, *br1 = b + ulong(row1) * ngrp;
  const device float4 *x4 = (const device float4 *)x;
  uint g_sub8 = li >> 2;
  uint l4 = li & 3u;

  for (uint t0 = 0u; t0 < n_tok; t0 += 4u) {
    uint rem = n_tok - t0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (uint g = g_sub8; g < ngrp; g += 8u) {
      uint idx = (g << 2) + l4;
      uint4 qw0 = w16_0[idx], qw1 = w16_1[idx];
      float sc0 = float(sr0[g]), bi0 = float(br0[g]);
      float sc1 = float(sr1[g]), bi1 = float(br1[g]);
      float4 f00 = float4(as_type<uchar4>(qw0.x)), f01 = float4(as_type<uchar4>(qw0.y)),
             f02 = float4(as_type<uchar4>(qw0.z)), f03 = float4(as_type<uchar4>(qw0.w));
      float4 f10 = float4(as_type<uchar4>(qw1.x)), f11 = float4(as_type<uchar4>(qw1.y)),
             f12 = float4(as_type<uchar4>(qw1.z)), f13 = float4(as_type<uchar4>(qw1.w));
      ulong base4 = ulong(t0) * k4 + (g << 4) + (l4 << 2);
      {
        float4 xv0 = x4[base4], xv1 = x4[base4 + 1u], xv2 = x4[base4 + 2u], xv3 = x4[base4 + 3u];
        float4 sx4 = xv0 + xv1 + xv2 + xv3;
        float sx = sx4.x + sx4.y + sx4.z + sx4.w;
        a0 += (dot(f00, xv0) + dot(f01, xv1) + dot(f02, xv2) + dot(f03, xv3)) * sc0 + sx * bi0;
        b0 += (dot(f10, xv0) + dot(f11, xv1) + dot(f12, xv2) + dot(f13, xv3)) * sc1 + sx * bi1;
      }
      if (rem > 1u) {
        ulong o1 = base4 + k4;
        float4 xv0 = x4[o1], xv1 = x4[o1 + 1u], xv2 = x4[o1 + 2u], xv3 = x4[o1 + 3u];
        float4 sx4 = xv0 + xv1 + xv2 + xv3;
        float sx = sx4.x + sx4.y + sx4.z + sx4.w;
        a1 += (dot(f00, xv0) + dot(f01, xv1) + dot(f02, xv2) + dot(f03, xv3)) * sc0 + sx * bi0;
        b1 += (dot(f10, xv0) + dot(f11, xv1) + dot(f12, xv2) + dot(f13, xv3)) * sc1 + sx * bi1;
      }
      if (rem > 2u) {
        ulong o2 = base4 + 2ul * k4;
        float4 xv0 = x4[o2], xv1 = x4[o2 + 1u], xv2 = x4[o2 + 2u], xv3 = x4[o2 + 3u];
        float4 sx4 = xv0 + xv1 + xv2 + xv3;
        float sx = sx4.x + sx4.y + sx4.z + sx4.w;
        a2 += (dot(f00, xv0) + dot(f01, xv1) + dot(f02, xv2) + dot(f03, xv3)) * sc0 + sx * bi0;
        b2 += (dot(f10, xv0) + dot(f11, xv1) + dot(f12, xv2) + dot(f13, xv3)) * sc1 + sx * bi1;
      }
      if (rem > 3u) {
        ulong o3 = base4 + 3ul * k4;
        float4 xv0 = x4[o3], xv1 = x4[o3 + 1u], xv2 = x4[o3 + 2u], xv3 = x4[o3 + 3u];
        float4 sx4 = xv0 + xv1 + xv2 + xv3;
        float sx = sx4.x + sx4.y + sx4.z + sx4.w;
        a3 += (dot(f00, xv0) + dot(f01, xv1) + dot(f02, xv2) + dot(f03, xv3)) * sc0 + sx * bi0;
        b3 += (dot(f10, xv0) + dot(f11, xv1) + dot(f12, xv2) + dot(f13, xv3)) * sc1 + sx * bi1;
      }
    }
    a0 = simd_sum(a0); b0 = simd_sum(b0);
    if (rem > 1u) { a1 = simd_sum(a1); b1 = simd_sum(b1); }
    if (rem > 2u) { a2 = simd_sum(a2); b2 = simd_sum(b2); }
    if (rem > 3u) { a3 = simd_sum(a3); b3 = simd_sum(b3); }
    if (li == 0u) {
      out[ulong(t0) * N + row0] = a0; if (has1) out[ulong(t0) * N + row1] = b0;
      if (rem > 1u) { out[ulong(t0 + 1u) * N + row0] = a1; if (has1) out[ulong(t0 + 1u) * N + row1] = b1; }
      if (rem > 2u) { out[ulong(t0 + 2u) * N + row0] = a2; if (has1) out[ulong(t0 + 2u) * N + row1] = b2; }
      if (rem > 3u) { out[ulong(t0 + 3u) * N + row0] = a3; if (has1) out[ulong(t0 + 3u) * N + row1] = b3; }
    }
  }
}

// Multi-slot fused Q+K+V causal conv1d (K=4) + SiLU across B = 1..8 independent GPU slot slabs.
// Grid: 1D B * (qC + kC + vC). p: [qC, kC, vC, B, st_off]
kernel void m5_gdp_conv3_multi(device const float *xq [[buffer(0)]], device const float *xk [[buffer(1)]],
                               device const float *xv [[buffer(2)]], device const ushort *wq [[buffer(3)]],
                               device const ushort *wk [[buffer(4)]], device const ushort *wv [[buffer(5)]],
                               device float *oq [[buffer(6)]], device float *ok [[buffer(7)]],
                               device float *ov [[buffer(8)]],
                               device float *g0 [[buffer(9)]], device float *g1 [[buffer(10)]],
                               device float *g2 [[buffer(11)]], device float *g3 [[buffer(12)]],
                               device float *g4 [[buffer(13)]], device float *g5 [[buffer(14)]],
                               device float *g6 [[buffer(15)]], device float *g7 [[buffer(16)]],
                               constant uint *p [[buffer(30)]], uint tid [[thread_position_in_grid]]) {
  uint qC = p[0], kC = p[1], vC = p[2], B = p[3], st_off = p[4];
  uint tot = qC + kC + vC;
  if (tid >= B * tot) return;
  uint b = tid / tot;
  uint g = tid % tot;
  device float *state = (b == 0u) ? g0 : (b == 1u) ? g1 : (b == 2u) ? g2 : (b == 3u) ? g3
                      : (b == 4u) ? g4 : (b == 5u) ? g5 : (b == 6u) ? g6 : g7;
  const device float *x; device float *st; const device ushort *w; device float *out;
  uint C, c;
  if (g < qC) {
    x = xq; st = state + st_off; w = wq; out = oq; C = qC; c = g;
  } else if (g < qC + kC) {
    x = xk; st = state + st_off + 3u * qC; w = wk; out = ok; C = kC; c = g - qC;
  } else {
    x = xv; st = state + st_off + 3u * (qC + kC); w = wv; out = ov; C = vC; c = g - qC - kC;
  }
  float s0 = st[c], s1 = st[C + c], s2 = st[2u * C + c];
  float w0 = m5_bf(w[c * 4u + 0u]), w1 = m5_bf(w[c * 4u + 1u]),
        w2 = m5_bf(w[c * 4u + 2u]), w3 = m5_bf(w[c * 4u + 3u]);
  float xt = x[ulong(b) * C + c];
  out[ulong(b) * C + c] = m5_silu(s0 * w0 + s1 * w1 + s2 * w2 + xt * w3);
  st[c] = s1;
  st[C + c] = s2;
  st[2u * C + c] = xt;
}

// Multi-slot 4-v-row tiled GDP Householder SSM across B = 1..8 independent GPU slot slabs.
// Grid: gx = 32, gy = B * H * ((vd + 3) / 4), tg = 32. p: [H, kd, vd, nh, B, has_lb, lb_bits, ssm_off]
kernel void m5_gdp_ssm_multi(device const float *q_c [[buffer(0)]], device const float *k_c [[buffer(1)]],
                             device const float *v_c [[buffer(2)]], device const float *decay [[buffer(3)]],
                             device const float *beta_raw [[buffer(4)]], device const ushort *A_log [[buffer(5)]],
                             device const ushort *dt_bias [[buffer(6)]], device float *out [[buffer(7)]],
                             device float *g0 [[buffer(8)]], device float *g1 [[buffer(9)]],
                             device float *g2 [[buffer(10)]], device float *g3 [[buffer(11)]],
                             device float *g4 [[buffer(12)]], device float *g5 [[buffer(13)]],
                             device float *g6 [[buffer(14)]], device float *g7 [[buffer(15)]],
                             constant uint *p [[buffer(30)]],
                             uint2 gt [[thread_position_in_grid]], uint li [[thread_index_in_simdgroup]]) {
  uint H = p[0], kd = p[1], vd = p[2], nh = p[3], B = p[4], has_lb = p[5];
  float lb = as_type<float>(p[6]);
  uint ssm_off = p[7];
  uint vblocks = (vd + 3u) >> 2;
  uint hv_tot = H * vblocks;
  uint b = gt.y / hv_tot;
  uint hv = gt.y % hv_tot;
  uint h = hv / vblocks;
  uint v0 = (hv % vblocks) << 2;
  if (b >= B || h >= H || v0 >= vd) return;
  device float *state = (b == 0u) ? g0 : (b == 1u) ? g1 : (b == 2u) ? g2 : (b == 3u) ? g3
                      : (b == 4u) ? g4 : (b == 5u) ? g5 : (b == 6u) ? g6 : g7;
  device float *S = state + ssm_off;
  uint k_off = li * 4u;
  bool h1 = (v0 + 1u) < vd, h2 = (v0 + 2u) < vd, h3 = (v0 + 3u) < vd;
  device float *sp0 = S + (ulong(h) * vd + v0) * kd + k_off;
  device float *sp1 = h1 ? (sp0 + kd) : sp0;
  device float *sp2 = h2 ? (sp0 + 2ul * kd) : sp0;
  device float *sp3 = h3 ? (sp0 + 3ul * kd) : sp0;
  float4 sv0 = float4(sp0[0], sp0[1], sp0[2], sp0[3]);
  float4 sv1 = h1 ? float4(sp1[0], sp1[1], sp1[2], sp1[3]) : float4(0.0f);
  float4 sv2 = h2 ? float4(sp2[0], sp2[1], sp2[2], sp2[3]) : float4(0.0f);
  float4 sv3 = h3 ? float4(sp3[0], sp3[1], sp3[2], sp3[3]) : float4(0.0f);
  float neg_exp_A = -exp(m5_bf(A_log[h]));
  float dtb = m5_bf(dt_bias[h]);
  float q_scale = rsqrt(float(kd));

  float g = neg_exp_A * m5_softplus(decay[ulong(b) * H + h] + dtb);
  if (has_lb != 0u && g < lb) g = lb;
  float eg = exp(g);
  sv0 *= eg; sv1 *= eg; sv2 *= eg; sv3 *= eg;

  for (uint u = 0; u < nh; u++) {
    const device float *kp = k_c + ((ulong(b) * H + h) * nh + u) * kd + k_off;
    float4 ku = float4(kp[0], kp[1], kp[2], kp[3]);
    float kn2 = simd_sum(dot(ku, ku));
    ku *= rsqrt(kn2 + 1e-12f);
    float bu = 1.0f / (1.0f + exp(-beta_raw[(ulong(b) * H + h) * nh + u]));
    ulong vbase = ((ulong(b) * H + h) * nh + u) * vd + v0;
    sv0 += (v_c[vbase] - simd_sum(dot(sv0, ku))) * bu * ku;
    if (h1) sv1 += (v_c[vbase + 1u] - simd_sum(dot(sv1, ku))) * bu * ku;
    if (h2) sv2 += (v_c[vbase + 2u] - simd_sum(dot(sv2, ku))) * bu * ku;
    if (h3) sv3 += (v_c[vbase + 3u] - simd_sum(dot(sv3, ku))) * bu * ku;
  }

  const device float *qp = q_c + (ulong(b) * H + h) * kd + k_off;
  float4 qu = float4(qp[0], qp[1], qp[2], qp[3]);
  float qn2 = simd_sum(dot(qu, qu));
  qu *= rsqrt(qn2 + 1e-12f);
  float o0 = simd_sum(dot(sv0, qu)) * q_scale;
  float o1 = h1 ? (simd_sum(dot(sv1, qu)) * q_scale) : 0.0f;
  float o2 = h2 ? (simd_sum(dot(sv2, qu)) * q_scale) : 0.0f;
  float o3 = h3 ? (simd_sum(dot(sv3, qu)) * q_scale) : 0.0f;
  if (li == 0u) {
    ulong obase = (ulong(b) * H + h) * vd + v0;
    out[obase] = o0;
    if (h1) out[obase + 1u] = o1;
    if (h2) out[obase + 2u] = o2;
    if (h3) out[obase + 3u] = o3;
  }

  sp0[0] = sv0.x; sp0[1] = sv0.y; sp0[2] = sv0.z; sp0[3] = sv0.w;
  if (h1) { sp1[0] = sv1.x; sp1[1] = sv1.y; sp1[2] = sv1.z; sp1[3] = sv1.w; }
  if (h2) { sp2[0] = sv2.x; sp2[1] = sv2.y; sp2[2] = sv2.z; sp2[3] = sv2.w; }
  if (h3) { sp3[0] = sv3.x; sp3[1] = sv3.y; sp3[2] = sv3.z; sp3[3] = sv3.w; }
}

// Multi-slot NoPE MQA KV cache write across B = 1..8 slots at per-slot positions pos0..pos7.
// Grid: 1D B * hd. p: [hd, B, pos0..pos7]
kernel void m5_dsa_kv_write_multi(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                                  device half *k0 [[buffer(2)]], device half *k1 [[buffer(3)]],
                                  device half *k2 [[buffer(4)]], device half *k3 [[buffer(5)]],
                                  device half *k4 [[buffer(6)]], device half *k5 [[buffer(7)]],
                                  device half *k6 [[buffer(8)]], device half *k7 [[buffer(9)]],
                                  device half *v0 [[buffer(10)]], device half *v1 [[buffer(11)]],
                                  device half *v2 [[buffer(12)]], device half *v3 [[buffer(13)]],
                                  device half *v4 [[buffer(14)]], device half *v5 [[buffer(15)]],
                                  device half *v6 [[buffer(16)]], device half *v7 [[buffer(17)]],
                                  constant uint *p [[buffer(30)]], uint t [[thread_position_in_grid]]) {
  uint hd = p[0], B = p[1];
  if (t >= B * hd) return;
  uint b = t / hd, d = t % hd;
  uint pos = p[2u + b];
  device half *k16 = (b == 0u) ? k0 : (b == 1u) ? k1 : (b == 2u) ? k2 : (b == 3u) ? k3
                   : (b == 4u) ? k4 : (b == 5u) ? k5 : (b == 6u) ? k6 : k7;
  device half *v16 = (b == 0u) ? v0 : (b == 1u) ? v1 : (b == 2u) ? v2 : (b == 3u) ? v3
                   : (b == 4u) ? v4 : (b == 5u) ? v5 : (b == 6u) ? v6 : v7;
  ulong dst = ulong(pos) * hd + d;
  k16[dst] = half(k[t]);
  v16[dst] = half(v[t]);
}

// Multi-slot DSA indexer k_norm + FP16 ik16 write across B = 1..8 slots at pos0..pos7.
// Grid: gx = 32, gy = B, tg = 32. p: [di, B, eps_bits, pos0..pos7]
kernel void m5_dsa_idx_k_write_multi(device const float *k [[buffer(0)]], device const ushort *w [[buffer(1)]],
                                     device const ushort *b_bias [[buffer(2)]],
                                     device half *ik0 [[buffer(3)]], device half *ik1 [[buffer(4)]],
                                     device half *ik2 [[buffer(5)]], device half *ik3 [[buffer(6)]],
                                     device half *ik4 [[buffer(7)]], device half *ik5 [[buffer(8)]],
                                     device half *ik6 [[buffer(9)]], device half *ik7 [[buffer(10)]],
                                     constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                     uint li [[thread_index_in_simdgroup]]) {
  uint di = p[0], B = p[1];
  float eps = as_type<float>(p[2]);
  uint b = gt.y;
  if (b >= B) return;
  uint pos = p[3u + b];
  device half *ik16 = (b == 0u) ? ik0 : (b == 1u) ? ik1 : (b == 2u) ? ik2 : (b == 3u) ? ik3
                    : (b == 4u) ? ik4 : (b == 5u) ? ik5 : (b == 6u) ? ik6 : ik7;
  const device float *kr = k + ulong(b) * di;
  device half *dst = ik16 + ulong(pos) * di;
  float s = 0.0f;
  for (uint i = li; i < di; i += 32u) s += kr[i];
  float mean = simd_sum(s) / float(di);
  float v = 0.0f;
  for (uint i = li; i < di; i += 32u) {
    float df = kr[i] - mean;
    v += df * df;
  }
  float inv = rsqrt(simd_sum(v) / float(di) + eps);
  for (uint i = li; i < di; i += 32u) {
    dst[i] = half((kr[i] - mean) * inv * m5_bf(w[i]) + m5_bf(b_bias[i]));
  }
}

// Multi-slot NoPE MQA attention across B = 1..8 slots, matching all 3 single-slot regimes to 0 ULPs:
//   - `!sparse && pos < 256`: sp == 0 runs full sequential 0..lim-1 + `* (1.0f / l)` (matches m5_dsa_attend)
//   - `!sparse && pos >= 256`: 8-split FlashDecoding over 0..lim-1 (matches m5_dsa_attend_split)
//   - `sparse` (`topk > 0 && lim > topk`): 8-split FlashDecoding over sel[b, 0..topk-1] (matches m5_dsa_attend_sparse_split)
// Grid: gx = 32, gy = B * nh * splits, tg = 32. p: [nh, hd, topk, splits, scale_bits, B, pos0..pos7]
kernel void m5_dsa_attend_multi(device const float *q [[buffer(0)]], device const uint *sel [[buffer(1)]],
                                device float *part_o [[buffer(2)]], device float *part_ml [[buffer(3)]],
                                device const half *k0 [[buffer(4)]], device const half *k1 [[buffer(5)]],
                                device const half *k2 [[buffer(6)]], device const half *k3 [[buffer(7)]],
                                device const half *k4 [[buffer(8)]], device const half *k5 [[buffer(9)]],
                                device const half *k6 [[buffer(10)]], device const half *k7 [[buffer(11)]],
                                device const half *v0 [[buffer(12)]], device const half *v1 [[buffer(13)]],
                                device const half *v2 [[buffer(14)]], device const half *v3 [[buffer(15)]],
                                device const half *v4 [[buffer(16)]], device const half *v5 [[buffer(17)]],
                                device const half *v6 [[buffer(18)]], device const half *v7 [[buffer(19)]],
                                constant uint *p [[buffer(30)]], uint2 gt [[thread_position_in_grid]],
                                uint li [[thread_index_in_simdgroup]]) {
  uint nh = p[0], hd = p[1], topk = p[2], splits = p[3];
  float scale = as_type<float>(p[4]);
  uint B = p[5];
  uint ths = gt.y;
  uint th = ths / splits, sp = ths % splits;
  uint b = th / nh;
  if (b >= B) return;
  uint pos = p[6u + b];
  uint lim = pos + 1u;
  bool sparse = (topk > 0u) && (lim > topk);
  const device half *k16 = (b == 0u) ? k0 : (b == 1u) ? k1 : (b == 2u) ? k2 : (b == 3u) ? k3
                         : (b == 4u) ? k4 : (b == 5u) ? k5 : (b == 6u) ? k6 : k7;
  const device half *v16 = (b == 0u) ? v0 : (b == 1u) ? v1 : (b == 2u) ? v2 : (b == 3u) ? v3
                         : (b == 4u) ? v4 : (b == 5u) ? v5 : (b == 6u) ? v6 : v7;
  if (!sparse && pos < 256u) {
    if (sp > 0u) {
      if (li == 0u) { part_ml[ths * 2u] = -INFINITY; part_ml[ths * 2u + 1u] = 0.0f; }
      return;
    }
    const device float *qp = q + ulong(th) * hd + li * 8u;
    float4 qv0 = float4(qp[0], qp[1], qp[2], qp[3]);
    float4 qv1 = float4(qp[4], qp[5], qp[6], qp[7]);
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    float m = -INFINITY, l = 0.0f;
    for (uint j = 0u; j < lim; j++) {
      const device half *kp = k16 + ulong(j) * hd + li * 8u;
      float4 kv0 = float4(float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3]));
      float4 kv1 = float4(float(kp[4]), float(kp[5]), float(kp[6]), float(kp[7]));
      float sc = simd_sum(dot(qv0, kv0) + dot(qv1, kv1)) * scale;
      float mn = sc > m ? sc : m;
      float alpha = exp(m - mn);
      float w = exp(sc - mn);
      const device half *vp = v16 + ulong(j) * hd + li * 8u;
      float4 vv0 = float4(float(vp[0]), float(vp[1]), float(vp[2]), float(vp[3]));
      float4 vv1 = float4(float(vp[4]), float(vp[5]), float(vp[6]), float(vp[7]));
      a0 = a0 * alpha + vv0 * w;
      a1 = a1 * alpha + vv1 * w;
      l = l * alpha + w;
      m = mn;
    }
    float inv_l = 1.0f / l;
    a0 *= inv_l; a1 *= inv_l;
    device float *op = part_o + ulong(ths) * hd + li * 8u;
    op[0] = a0.x; op[1] = a0.y; op[2] = a0.z; op[3] = a0.w;
    op[4] = a1.x; op[5] = a1.y; op[6] = a1.z; op[7] = a1.w;
    if (li == 0u) { part_ml[ths * 2u] = 0.0f; part_ml[ths * 2u + 1u] = 1.0f; }
    return;
  }

  uint cnt = sparse ? topk : lim;
  uint chunk = (cnt + splits - 1u) / splits;
  uint s0 = sp * chunk;
  uint s1 = min(cnt, s0 + chunk);
  const device uint *srow = sel + ulong(b) * topk;
  const device float *qp = q + ulong(th) * hd + li * 8u;
  float4 qv0 = float4(qp[0], qp[1], qp[2], qp[3]);
  float4 qv1 = float4(qp[4], qp[5], qp[6], qp[7]);
  float4 a0 = float4(0.0f), a1 = float4(0.0f);
  float m = -INFINITY, l = 0.0f;
  for (uint si = s0; si < s1; si++) {
    uint j = sparse ? srow[si] : si;
    const device half *kp = k16 + ulong(j) * hd + li * 8u;
    float4 kv0 = float4(float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3]));
    float4 kv1 = float4(float(kp[4]), float(kp[5]), float(kp[6]), float(kp[7]));
    float sc = simd_sum(dot(qv0, kv0) + dot(qv1, kv1)) * scale;
    float mn = sc > m ? sc : m;
    float alpha = exp(m - mn);
    float w = exp(sc - mn);
    const device half *vp = v16 + ulong(j) * hd + li * 8u;
    float4 vv0 = float4(float(vp[0]), float(vp[1]), float(vp[2]), float(vp[3]));
    float4 vv1 = float4(float(vp[4]), float(vp[5]), float(vp[6]), float(vp[7]));
    a0 = a0 * alpha + vv0 * w;
    a1 = a1 * alpha + vv1 * w;
    l = l * alpha + w;
    m = mn;
  }
  device float *op = part_o + ulong(ths) * hd + li * 8u;
  op[0] = a0.x; op[1] = a0.y; op[2] = a0.z; op[3] = a0.w;
  op[4] = a1.x; op[5] = a1.y; op[6] = a1.z; op[7] = a1.w;
  if (li == 0u) {
    part_ml[ths * 2u] = m;
    part_ml[ths * 2u + 1u] = l;
  }
}

// Multi-slot NoPE MQA split combiner across B = 1..8 slots (copies sp=0 verbatim when !sparse && pos < 256).
// Grid: 1D B * nh * hd. p: [nh, hd, splits, B, topk, pos0..pos7]
kernel void m5_dsa_combine_multi(device const float *part_o [[buffer(0)]], device const float *part_ml [[buffer(1)]],
                                 device float *out [[buffer(2)]], constant uint *p [[buffer(30)]],
                                 uint t [[thread_position_in_grid]]) {
  uint nh = p[0], hd = p[1], splits = p[2], B = p[3], topk = p[4];
  if (t >= B * nh * hd) return;
  uint th = t / hd, d = t % hd;
  uint b = th / nh;
  uint pos = p[5u + b];
  uint lim = pos + 1u;
  bool sparse = (topk > 0u) && (lim > topk);
  if (!sparse && pos < 256u) {
    out[t] = part_o[ulong(th * splits) * hd + d];
    return;
  }
  float mmax = -INFINITY;
  for (uint s = 0; s < splits; s++) {
    float ms = part_ml[(th * splits + s) * 2u];
    if (ms > mmax) mmax = ms;
  }
  float lsum = 0.0f, acc = 0.0f;
  for (uint s = 0; s < splits; s++) {
    uint ths = th * splits + s;
    float ms = part_ml[ths * 2u];
    float ls = part_ml[ths * 2u + 1u];
    if (ls > 0.0f) {
      float scale = exp(ms - mmax);
      lsum += ls * scale;
      acc += part_o[ulong(ths) * hd + d] * scale;
    }
  }
  out[t] = acc / lsum;
}
