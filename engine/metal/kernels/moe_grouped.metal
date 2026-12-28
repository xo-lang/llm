// GPU Token-Grouped / Expert-Sorted MoE Prefill using indirect dispatch (#2619, #2625).
//
// Pipeline (zero CPU sync, zero dead threadgroups for empty experts):
//   1. moe_sort_bin:     GPU counting sort of (token, slot, weight) by expert_id
//                        + emits tile_meta[] and MTLDispatchThreadgroupsIndirectArguments.
//   2. moe_gather_x:     Gathers X[sorted_tok[i], :] into contiguous expert bins.
//   3. moe_grouped_gemm: Indirectly dispatched via xg_add_indirect; runs tiled
//                        simdgroup_matrix GEMM over active (expert, m_tile, n_tile) only.
//   4. moe_scatter_add:  Accumulates weighted expert outputs back to Y[t, :].

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

static inline float mg_bf16_to_f32(ushort b) {
  return as_type<float>(uint(b) << 16);
}

// Single-threadgroup counting sort + active M-tile metadata + indirect dispatch args.
// Supports up to E <= 512 experts.
// Grid: (256, 1, 1), threadgroup: (256, 1, 1).
kernel void moe_sort_bin(
    device const uint  *top_ids     [[buffer(0)]],
    device const float *top_w       [[buffer(1)]],
    device uint        *exp_off     [[buffer(2)]],
    device uint        *exp_cnt     [[buffer(3)]],
    device uint        *sorted_tok  [[buffer(4)]],
    device uint        *sorted_slot [[buffer(5)]],
    device float       *sorted_w    [[buffer(6)]],
    device uint        *tile_meta   [[buffer(7)]], // 3 uints/tile: (expert, bin_start, bin_len)
    device uint        *ind_args    [[buffer(8)]], // MTLDispatchThreadgroupsIndirectArguments
    constant uint      *p           [[buffer(30)]],
    uint lid                        [[thread_index_in_threadgroup]]) {
  uint T           = p[0];
  uint K           = p[1];
  uint E           = p[2];
  uint tile_m      = p[3]; // e.g. 16
  uint n_out_tiles = p[4];
  uint total       = T * K;

  threadgroup atomic_uint counts[512];
  threadgroup uint offsets[512];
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
    uint acc = 0u;
    uint tile_idx = 0u;
    for (uint e = 0u; e < E; e++) {
      uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
      offsets[e] = acc;
      exp_off[e] = acc;
      exp_cnt[e] = c;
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
    ind_args[0] = n_out_tiles;
    ind_args[1] = tile_idx;
    ind_args[2] = 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = lid; i < total; i += 256u) {
    uint e = top_ids[i];
    if (e < E) {
      uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
      sorted_tok[pos] = i / K;
      sorted_slot[pos] = i % K;
      sorted_w[pos] = top_w[i];
    }
  }
}

// Gathers X[sorted_tok[row], d] -> X_sorted[row, d].
// Grid: (D, T * K, 1).
kernel void moe_gather_x(
    device const float *x          [[buffer(0)]],
    device const uint  *sorted_tok [[buffer(1)]],
    device float       *x_sorted   [[buffer(2)]],
    constant uint      *p          [[buffer(30)]],
    uint2 gid                      [[thread_position_in_grid]]) {
  uint total = p[0];
  uint D     = p[1];
  uint d = gid.x;
  uint row = gid.y;
  if (row >= total || d >= D) return;
  uint t = sorted_tok[row];
  x_sorted[ulong(row) * ulong(D) + ulong(d)] = x[ulong(t) * ulong(D) + ulong(d)];
}

// Grouped tiled simdgroup_matrix GEMM for dense F32 expert weights:
//   Y_sorted[bin_start + m, n] = sum_k X_sorted[bin_start + m, k] * W[e, n, k]
// Dispatched indirectly via xg_add_indirect with grid (ceil(N/16), active_m_tiles, 1),
// threadgroup (128, 1, 1) = 4 SIMD groups covering a 16x16 output tile (2x2 of 8x8).
kernel void moe_grouped_gemm_f32(
    device const float *x_sorted  [[buffer(0)]],
    device const float *w_experts [[buffer(1)]], // [E, N, K]
    device const uint  *tile_meta [[buffer(2)]],
    device float       *y_sorted  [[buffer(3)]], // [T*K, N]
    constant uint      *p         [[buffer(30)]],
    uint2 tgp                     [[threadgroup_position_in_grid]],
    uint lid                      [[thread_index_in_threadgroup]],
    uint sidx                     [[simdgroup_index_in_threadgroup]]) {
  uint N = p[0];
  uint K = p[1];

  uint meta_off  = tgp.y * 3u;
  uint e         = tile_meta[meta_off + 0u];
  uint bin_start = tile_meta[meta_off + 1u];
  uint bin_len   = tile_meta[meta_off + 2u];
  uint n0        = tgp.x * 16u;
  if (n0 >= N) return;

  threadgroup float As[16][16];
  threadgroup float Bs[16][16];
  threadgroup float Cs[16][16];

  uint sg_m = (sidx >> 1) * 8u; // 0 or 8
  uint sg_n = (sidx & 1u) * 8u; // 0 or 8

  simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  ulong w_base = ulong(e) * ulong(N) * ulong(K);

  for (uint k0 = 0u; k0 < K; k0 += 16u) {
    // Cooperative load of As[16][16] (X_sorted) and Bs[16][16] (W^T: [k, n])
    for (uint idx = lid; idx < 256u; idx += 128u) {
      uint r = idx >> 4;
      uint c = idx & 15u;
      As[r][c] = (r < bin_len && k0 + c < K)
               ? x_sorted[ulong(bin_start + r) * ulong(K) + ulong(k0 + c)]
               : 0.0f;
      Bs[r][c] = (k0 + r < K && n0 + c < N)
               ? w_experts[w_base + ulong(n0 + c) * ulong(K) + ulong(k0 + r)]
               : 0.0f;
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
    if (r < bin_len && n0 + c < N) {
      y_sorted[ulong(bin_start + r) * ulong(N) + ulong(n0 + c)] = Cs[r][c];
    }
  }
}

// Grouped tiled simdgroup_matrix GEMM for affine Q4 expert weights (BF16 scales/biases, gs divides K):
//   w_packed: [E, N, K/2] uchar, scales/biases: [E, N, K/gs] ushort (BF16).
// Dispatched indirectly via xg_add_indirect with grid (ceil(N/16), active_m_tiles, 1), tg (128, 1, 1).
kernel void moe_grouped_gemm_q4(
    device const float  *x_sorted  [[buffer(0)]],
    device const uchar  *w_packed  [[buffer(1)]],
    device const ushort *scales    [[buffer(2)]],
    device const ushort *biases    [[buffer(3)]],
    device const uint   *tile_meta [[buffer(4)]],
    device float        *y_sorted  [[buffer(5)]],
    constant uint       *p         [[buffer(30)]],
    uint2 tgp                      [[threadgroup_position_in_grid]],
    uint lid                       [[thread_index_in_threadgroup]],
    uint sidx                      [[simdgroup_index_in_threadgroup]]) {
  uint N  = p[0];
  uint K  = p[1];
  uint gs = p[2];

  uint meta_off  = tgp.y * 3u;
  uint e         = tile_meta[meta_off + 0u];
  uint bin_start = tile_meta[meta_off + 1u];
  uint bin_len   = tile_meta[meta_off + 2u];
  uint n0        = tgp.x * 16u;
  if (n0 >= N) return;

  threadgroup float As[16][16];
  threadgroup float Bs[16][16];
  threadgroup float Cs[16][16];

  uint sg_m = (sidx >> 1) * 8u;
  uint sg_n = (sidx & 1u) * 8u;

  simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint n_groups = K / gs;
  ulong w_row_b = ulong(K >> 1);
  ulong w_base  = ulong(e) * ulong(N) * w_row_b;
  ulong sb_base = ulong(e) * ulong(N) * ulong(n_groups);

  for (uint k0 = 0u; k0 < K; k0 += 16u) {
    for (uint idx = lid; idx < 256u; idx += 128u) {
      uint r = idx >> 4;
      uint c = idx & 15u;
      As[r][c] = (r < bin_len && k0 + c < K)
               ? x_sorted[ulong(bin_start + r) * ulong(K) + ulong(k0 + c)]
               : 0.0f;
      uint kk = k0 + r;
      uint nn = n0 + c;
      if (kk < K && nn < N) {
        uchar byte_v = w_packed[w_base + ulong(nn) * w_row_b + ulong(kk >> 1)];
        uint q = (kk & 1u) ? uint(byte_v >> 4) : uint(byte_v & 0xFu);
        ulong g_idx = sb_base + ulong(nn) * ulong(n_groups) + ulong(kk / gs);
        Bs[r][c] = float(q) * mg_bf16_to_f32(scales[g_idx]) + mg_bf16_to_f32(biases[g_idx]);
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
    if (r < bin_len && n0 + c < N) {
      y_sorted[ulong(bin_start + r) * ulong(N) + ulong(n0 + c)] = Cs[r][c];
    }
  }
}

// Scatters weighted expert outputs back to Y[t, n]:
//   Y[t, n] = sum_{i: sorted_tok[i] == t} sorted_w[i] * Y_sorted[i, n]
// Grid: (N, T, 1).
kernel void moe_scatter_add(
    device const float *y_sorted   [[buffer(0)]],
    device const uint  *sorted_tok [[buffer(1)]],
    device const float *sorted_w   [[buffer(2)]],
    device float       *y_out      [[buffer(3)]],
    constant uint      *p          [[buffer(30)]],
    uint2 gid                      [[thread_position_in_grid]]) {
  uint T     = p[0];
  uint total = p[1]; // T * K
  uint N     = p[2];
  uint n = gid.x;
  uint t = gid.y;
  if (t >= T || n >= N) return;
  float acc = 0.0f;
  for (uint i = 0u; i < total; i++) {
    if (sorted_tok[i] == t) {
      acc += sorted_w[i] * y_sorted[ulong(i) * ulong(N) + ulong(n)];
    }
  }
  y_out[ulong(t) * ulong(N) + ulong(n)] = acc;
}
