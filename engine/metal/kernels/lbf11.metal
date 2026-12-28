// LBF11 / DFloat11 lossless ~11-bit BF16 exponent codec & Metal SRAM-LUT
// on-the-fly decode + GEMV/GEMM kernels (task #2624).
//
// Format:
//   - sign_mant[N]: 1 byte/weight: (sign << 7) | mantissa (7 bits), verbatim
//   - exp_bits: MSB-first packed bitstream of canonical Huffman exponent codes (len 1..8)
//               with 0xFF (8 bits) escape followed by literal 8-bit exponent
//   - lut[256]: uint16 table: (nbits << 8) | exp for fast-path entries; 0 for escape 0xFF
//   - block_bit_offs[n_blocks]: uint32 starting bit offset in exp_bits for each block
//                               of `block_size` consecutive weights.

#include <metal_stdlib>
using namespace metal;

static inline float lbf11_bf16_to_f32(ushort b) {
  return as_type<float>(uint(b) << 16);
}

// Peek 8 MSB-first bits at `bit_pos` from `exp_bits` (caller pads exp_bits with >= 4 zero bytes).
static inline uint lbf11_peek8(device const uchar *exp_bits, uint bit_pos) {
  uint byte_idx = bit_pos >> 3;
  uint shift = bit_pos & 7u;
  uint w = (uint(exp_bits[byte_idx]) << 8) | uint(exp_bits[byte_idx + 1u]);
  return (w >> (8u - shift)) & 0xFFu;
}

static inline uchar lbf11_decode_exp(device const uchar *exp_bits, thread uint &bit_pos, threadgroup const ushort *s_lut) {
  uint peek = lbf11_peek8(exp_bits, bit_pos);
  ushort entry = s_lut[peek];
  if (entry != 0u) {
    bit_pos += uint(entry >> 8);
    return uchar(entry & 0xFFu);
  }
  // Escape 0xFF: skip 8-bit escape prefix and read literal 8-bit exponent
  bit_pos += 8u;
  uint lit = lbf11_peek8(exp_bits, bit_pos);
  bit_pos += 8u;
  return uchar(lit);
}

// Bit-exact on-the-fly LBF11 -> BF16 (ushort) decode kernel.
// One thread per block of `block_size` elements; 256-entry LUT cached in threadgroup SRAM.
// Grid: (n_blocks, 1, 1), threadgroup: (min(256, n_blocks), 1, 1).
kernel void lbf11_decode_bf16(
    device const uchar  *sign_mant      [[buffer(0)]],
    device const uchar  *exp_bits       [[buffer(1)]],
    device const ushort *lut            [[buffer(2)]],
    device const uint   *block_bit_offs [[buffer(3)]],
    device ushort       *out_bf16       [[buffer(4)]],
    constant uint       *p              [[buffer(30)]],
    uint gid                            [[thread_position_in_grid]],
    uint lid                            [[thread_index_in_threadgroup]],
    uint tg_w                           [[threads_per_threadgroup]]) {
  uint n_total    = p[0];
  uint block_size = p[1];
  uint n_blocks   = p[2];

  threadgroup ushort s_lut[256];
  for (uint i = lid; i < 256u; i += tg_w) {
    s_lut[i] = lut[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (gid >= n_blocks) return;
  uint start = gid * block_size;
  uint end = min(start + block_size, n_total);
  uint bit_pos = block_bit_offs[gid];

  for (uint idx = start; idx < end; idx++) {
    uchar exp = lbf11_decode_exp(exp_bits, bit_pos, s_lut);
    uchar sm = sign_mant[idx];
    ushort bf = (ushort(sm & 0x80u) << 8) | (ushort(exp) << 7) | ushort(sm & 0x7Fu);
    out_bf16[idx] = bf;
  }
}

// Fused LBF11 SRAM-LUT GEMV / batched GEMM:
//   Y[t, o] = sum_{k=0..D_in-1} X[t, k] * dequant_bf16(W[o, k])
// One 32-lane SIMD group per (token t, output row o).
// `block_size` divides `D_in`, so each row has `blocks_per_row = D_in / block_size`
// independent Huffman blocks that the 32 lanes decode in parallel!
// Grid: (D_out * 32, T, 1), threadgroup: (32, 1, 1).
kernel void lbf11_gemm_f32(
    device const float  *x              [[buffer(0)]],
    device const uchar  *sign_mant      [[buffer(1)]],
    device const uchar  *exp_bits       [[buffer(2)]],
    device const ushort *lut            [[buffer(3)]],
    device const uint   *block_bit_offs [[buffer(4)]],
    device float        *out            [[buffer(5)]],
    constant uint       *p              [[buffer(30)]],
    uint2 tgp                           [[threadgroup_position_in_grid]],
    uint lane                           [[thread_index_in_simdgroup]]) {
  uint T          = p[0];
  uint D_out      = p[1];
  uint D_in       = p[2];
  uint block_size = p[3];

  threadgroup ushort s_lut[256];
  for (uint i = lane; i < 256u; i += 32u) {
    s_lut[i] = lut[i];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  uint o = tgp.x;
  uint t = tgp.y;
  if (o >= D_out || t >= T) return;

  uint blocks_per_row = D_in / block_size;
  uint row_block_base = o * blocks_per_row;
  ulong row_elem_base = ulong(o) * ulong(D_in);
  device const float *xrow = x + ulong(t) * ulong(D_in);

  float acc = 0.0f;
  for (uint b = lane; b < blocks_per_row; b += 32u) {
    uint bit_pos = block_bit_offs[row_block_base + b];
    uint k0 = b * block_size;
    ulong w0 = row_elem_base + ulong(k0);
    for (uint j = 0u; j < block_size; j++) {
      uchar exp = lbf11_decode_exp(exp_bits, bit_pos, s_lut);
      uchar sm = sign_mant[w0 + j];
      ushort bf = (ushort(sm & 0x80u) << 8) | (ushort(exp) << 7) | ushort(sm & 0x7Fu);
      acc += xrow[k0 + j] * lbf11_bf16_to_f32(bf);
    }
  }
  float sum = simd_sum(acc);
  if (lane == 0u) {
    out[ulong(t) * ulong(D_out) + ulong(o)] = sum;
  }
}
