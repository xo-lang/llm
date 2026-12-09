#include <metal_stdlib>
using namespace metal;

static inline float fl_bf16_to_f32(ushort b) {
  return as_type<float>(uint(b) << 16);
}

static inline ushort fl_f32_to_bf16(float f) {
  uint u = as_type<uint>(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16) | 0x0040u); // NaN
  uint lsb = (u >> 16) & 1u;
  return ushort((u + 0x7FFFu + lsb) >> 16);
}

static inline float fl_read_sb(const device uchar *buf, ulong idx, uint sb_dtype) {
  if (sb_dtype == 0u) {
    return fl_bf16_to_f32(((const device ushort *)buf)[idx]);
  } else if (sb_dtype == 1u) {
    return float(((const device half *)buf)[idx]);
  }
  return ((const device float *)buf)[idx];
}

static inline void fl_write_sb(device uchar *buf, ulong idx, uint sb_dtype, float val) {
  if (sb_dtype == 0u) {
    ((device ushort *)buf)[idx] = fl_f32_to_bf16(val);
  } else if (sb_dtype == 1u) {
    ((device half *)buf)[idx] = half(val);
  } else {
    ((device float *)buf)[idx] = val;
  }
}

static inline float fl_round_sb(float val, uint sb_dtype) {
  if (sb_dtype == 0u) return fl_bf16_to_f32(fl_f32_to_bf16(val));
  if (sb_dtype == 1u) return float(half(val));
  return val;
}

static inline uint fl_unpack_q(const device uchar *wrow, uint k, uint bits) {
  if (bits == 8u) {
    return uint(wrow[k]);
  } else if (bits == 4u) {
    uchar b = wrow[k >> 1];
    return (k & 1u) ? uint(b >> 4) : uint(b & 0xFu);
  } else {
    // 5-bit MLX affine: 8 values in 5 bytes
    uint ch = k >> 3;
    uint rem = k & 7u;
    const device uchar *p = wrow + ulong(ch) * 5ul;
    uint lo = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
    uint hi = uint(p[4]);
    return (rem < 6u) ? ((lo >> (rem * 5u)) & 31u)
         : (rem == 6u) ? (((lo >> 30) | (hi << 2)) & 31u)
         : ((hi >> 3) & 31u);
  }
}

// One 32-lane SIMD threadgroup per (row o, group g).
// Grid: ((D_out * n_groups) * 32, 1, 1), threadgroup: (32, 1, 1).
// lora_a is [D_in, R] F32 (file layout), lora_b is [R, D_out] F32 (file layout).
// Updates w_packed, scales, biases in place:
//   W_new[o, k] = W_old[o, k] + scale * sum_{r=0..R-1} lora_b[r, o] * lora_a[k, r]
kernel void fuse_affine_q(
    device uchar       *w_packed [[buffer(0)]],
    device uchar       *scales   [[buffer(1)]],
    device uchar       *biases   [[buffer(2)]],
    device const float *lora_a   [[buffer(3)]],
    device const float *lora_b   [[buffer(4)]],
    constant uint      *p        [[buffer(30)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]) {
  uint D_out    = p[0];
  uint D_in     = p[1];
  uint R        = p[2];
  uint bits     = p[3];
  uint gs       = p[4];
  uint sb_dtype = p[5]; // 0=BF16, 1=F16, 2=F32
  float lscale  = as_type<float>(p[6]);

  uint n_groups = D_in / gs;
  if (gid >= D_out * n_groups) return;
  uint o = gid / n_groups;
  uint g = gid % n_groups;

  uint row_bytes = (bits == 8u) ? D_in
                 : (bits == 4u) ? (D_in >> 1)
                 : ((D_in >> 3) * 5u);
  device uchar *wrow = w_packed + ulong(o) * ulong(row_bytes);
  ulong goff = ulong(o) * ulong(n_groups) + ulong(g);

  float old_s = fl_read_sb(scales, goff, sb_dtype);
  float old_b = fl_read_sb(biases, goff, sb_dtype);

  // Cache lora_b[:, o] once per SIMD group (shared across all gs elements in row o).
  threadgroup float b_row[256];
  bool use_shared_b = (R <= 256u);
  if (use_shared_b) {
    for (uint r = lane; r < R; r += 32u) {
      b_row[r] = lora_b[ulong(r) * ulong(D_out) + ulong(o)];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Supports gs up to 256 (max 8 elements per SIMD lane).
  float vals[8];
  uint n_it = (gs + 31u) >> 5;
  float lmin = INFINITY;
  float lmax = -INFINITY;

  uint k0 = g * gs;
  for (uint it = 0u; it < n_it; it++) {
    uint j = it * 32u + lane;
    if (j < gs) {
      uint k = k0 + j;
      float w_old = float(fl_unpack_q(wrow, k, bits)) * old_s + old_b;
      float dot = 0.0f;
      ulong a_off = ulong(k) * ulong(R);
      if (use_shared_b) {
        for (uint r = 0u; r < R; r++) {
          dot += b_row[r] * lora_a[a_off + ulong(r)];
        }
      } else {
        for (uint r = 0u; r < R; r++) {
          dot += lora_b[ulong(r) * ulong(D_out) + ulong(o)] * lora_a[a_off + ulong(r)];
        }
      }
      float w_new = w_old + lscale * dot;
      vals[it] = w_new;
      lmin = min(lmin, w_new);
      lmax = max(lmax, w_new);
    }
  }

  float gmin = simd_min(lmin);
  float gmax = simd_max(lmax);
  float qmax = float((1u << bits) - 1u);
  float s_raw = (gmax - gmin) / qmax;
  float new_s = fl_round_sb(s_raw, sb_dtype);
  float new_b = fl_round_sb(gmin, sb_dtype);
  float inv_s = (new_s > 0.0f) ? (1.0f / new_s) : 0.0f;

  if (lane == 0u) {
    fl_write_sb(scales, goff, sb_dtype, new_s);
    fl_write_sb(biases, goff, sb_dtype, new_b);
  }

  threadgroup uchar qbuf[256];
  for (uint it = 0u; it < n_it; it++) {
    uint j = it * 32u + lane;
    if (j < gs) {
      float qf = rint((vals[it] - new_b) * inv_s);
      qf = clamp(qf, 0.0f, qmax);
      qbuf[j] = uchar(uint(qf));
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  if (bits == 8u) {
    for (uint it = 0u; it < n_it; it++) {
      uint j = it * 32u + lane;
      if (j < gs) {
        wrow[k0 + j] = qbuf[j];
      }
    }
  } else if (bits == 4u) {
    uint n_bytes = gs >> 1;
    for (uint b = lane; b < n_bytes; b += 32u) {
      uchar lo = qbuf[b * 2u] & 0xFu;
      uchar hi = qbuf[b * 2u + 1u] & 0xFu;
      wrow[(k0 >> 1) + b] = lo | uchar(hi << 4);
    }
  } else {
    // 5-bit: 8 values -> 5 bytes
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

// Dense BF16 / F16 / F32 LoRA fusion in place.
// Grid: (D_out * D_in, 1, 1), threadgroup: (256, 1, 1).
kernel void fuse_dense_w(
    device uchar       *w      [[buffer(0)]],
    device const float *lora_a [[buffer(1)]],
    device const float *lora_b [[buffer(2)]],
    constant uint      *p      [[buffer(30)]],
    uint idx                   [[thread_position_in_grid]]) {
  uint D_out    = p[0];
  uint D_in     = p[1];
  uint R        = p[2];
  uint w_dtype  = p[3]; // 0=BF16, 1=F16, 2=F32
  float lscale  = as_type<float>(p[4]);

  ulong total = ulong(D_out) * ulong(D_in);
  if (ulong(idx) >= total) return;
  uint o = idx / D_in;
  uint k = idx % D_in;

  float w_old = fl_read_sb(w, ulong(idx), w_dtype);
  float dot = 0.0f;
  ulong a_off = ulong(k) * ulong(R);
  for (uint r = 0u; r < R; r++) {
    dot += lora_b[ulong(r) * ulong(D_out) + ulong(o)] * lora_a[a_off + ulong(r)];
  }
  fl_write_sb(w, ulong(idx), w_dtype, w_old + lscale * dot);
}

// Sparse 3D MoE-Sieve affine quantized LoRA fusion in place for `[E, D_out, D_in]` weights.
// One 32-lane SIMD threadgroup per (active_slot s, row o, group g).
// Grid: ((M * D_out * n_groups) * 32, 1, 1), threadgroup: (32, 1, 1).
// lora_a is [M, D_in, R] F32, lora_b is [M, R, D_out] F32, expert_ids is uint[M].
kernel void fuse_affine_q_3d(
    device uchar       *w_packed   [[buffer(0)]],
    device uchar       *scales     [[buffer(1)]],
    device uchar       *biases     [[buffer(2)]],
    device const float *lora_a     [[buffer(3)]],
    device const float *lora_b     [[buffer(4)]],
    device const uint  *expert_ids [[buffer(5)]],
    constant uint      *p          [[buffer(30)]],
    uint gid                       [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]]) {
  uint M        = p[0];
  uint D_out    = p[1];
  uint D_in     = p[2];
  uint R        = p[3];
  uint bits     = p[4];
  uint gs       = p[5];
  uint sb_dtype = p[6];
  float lscale  = as_type<float>(p[7]);

  uint n_groups = D_in / gs;
  uint per_e = D_out * n_groups;
  if (gid >= M * per_e) return;
  uint s = gid / per_e;
  uint rem = gid % per_e;
  uint o = rem / n_groups;
  uint g = rem % n_groups;
  uint e = expert_ids[s];

  uint row_bytes = (bits == 8u) ? D_in
                 : (bits == 4u) ? (D_in >> 1)
                 : ((D_in >> 3) * 5u);
  ulong row_id = ulong(e) * ulong(D_out) + ulong(o);
  device uchar *wrow = w_packed + row_id * ulong(row_bytes);
  ulong goff = row_id * ulong(n_groups) + ulong(g);

  float old_s = fl_read_sb(scales, goff, sb_dtype);
  float old_b = fl_read_sb(biases, goff, sb_dtype);

  ulong a_slot_off = ulong(s) * ulong(D_in) * ulong(R);
  ulong b_slot_off = ulong(s) * ulong(R) * ulong(D_out);

  threadgroup float b_row[256];
  bool use_shared_b = (R <= 256u);
  if (use_shared_b) {
    for (uint r = lane; r < R; r += 32u) {
      b_row[r] = lora_b[b_slot_off + ulong(r) * ulong(D_out) + ulong(o)];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  float vals[8];
  uint n_it = (gs + 31u) >> 5;
  float lmin = INFINITY;
  float lmax = -INFINITY;

  uint k0 = g * gs;
  for (uint it = 0u; it < n_it; it++) {
    uint j = it * 32u + lane;
    if (j < gs) {
      uint k = k0 + j;
      float w_old = float(fl_unpack_q(wrow, k, bits)) * old_s + old_b;
      float dot = 0.0f;
      ulong a_off = a_slot_off + ulong(k) * ulong(R);
      if (use_shared_b) {
        for (uint r = 0u; r < R; r++) {
          dot += b_row[r] * lora_a[a_off + ulong(r)];
        }
      } else {
        for (uint r = 0u; r < R; r++) {
          dot += lora_b[b_slot_off + ulong(r) * ulong(D_out) + ulong(o)] * lora_a[a_off + ulong(r)];
        }
      }
      float w_new = w_old + lscale * dot;
      vals[it] = w_new;
      lmin = min(lmin, w_new);
      lmax = max(lmax, w_new);
    }
  }

  float gmin = simd_min(lmin);
  float gmax = simd_max(lmax);
  float qmax = float((1u << bits) - 1u);
  float s_raw = (gmax - gmin) / qmax;
  float new_s = fl_round_sb(s_raw, sb_dtype);
  float new_b = fl_round_sb(gmin, sb_dtype);
  float inv_s = (new_s > 0.0f) ? (1.0f / new_s) : 0.0f;

  if (lane == 0u) {
    fl_write_sb(scales, goff, sb_dtype, new_s);
    fl_write_sb(biases, goff, sb_dtype, new_b);
  }

  threadgroup uchar qbuf[256];
  for (uint it = 0u; it < n_it; it++) {
    uint j = it * 32u + lane;
    if (j < gs) {
      float qf = rint((vals[it] - new_b) * inv_s);
      qf = clamp(qf, 0.0f, qmax);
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

