// Compiler-derived Metal 4 kernels generated from pure-Xo `@kernel_fn`
// definitions via `xo run compiler/autodiff/cmd` (decisions 0770 & 0794):
// - Subgroup max+sum `fwd_softmax` / `bwd_softmax` (with trailing barriers)
// - Metal 4 NAX `mpp::tensor_ops::matmul2d` `fwd_matmul` / `bwd_matmul_a`
// Every kernel carries auto-emitted `// xo:shape` contracts checked by `xo check`.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

static inline float wg_sum_fwd_softmax(float v, threadgroup float *s_red, uint lid, uint lane, uint sidx, uint n_sg) {
  float s = simd_sum(v);
  if (n_sg == 1u) return s;
  if (lane == 0u) s_red[sidx] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sidx == 0u) {
    float t = (lane < n_sg) ? s_red[lane] : 0.0f;
    t = simd_sum(t);
    if (lane == 0u) s_red[0] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float res = s_red[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return res;
}

static inline float wg_max_fwd_softmax(float v, threadgroup float *s_red, uint lid, uint lane, uint sidx, uint n_sg) {
  float s = simd_max(v);
  if (n_sg == 1u) return s;
  if (lane == 0u) s_red[sidx] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sidx == 0u) {
    float t = (lane < n_sg) ? s_red[lane] : -INFINITY;
    t = simd_max(t);
    if (lane == 0u) s_red[0] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float res = s_red[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return res;
}

// xo:shape x: [T, V]
// xo:shape out: [T, V]
kernel void fwd_softmax(
    device const float *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant uint *p [[buffer(30)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint2 tg_sz [[threads_per_threadgroup]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]) {
  threadgroup float s_red[8];
  uint row = tgp.y * ntg.x + tgp.x;
  uint tg_w = tg_sz.x;
  uint T_cnt = p[0];
  uint D = p[1];
  if (row >= T_cnt || D == 0u) return;
  ulong base = ulong(row) * ulong(D);
  if ((D & 3u) == 0u) {
    float4 acc4_1 = float4(-INFINITY);
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(x + base))[d4];
      acc4_1 = max(acc4_1, float4(v_0));
    }
    float acc_1 = max(max(acc4_1.x, acc4_1.y), max(acc4_1.z, acc4_1.w));
    float s_1 = wg_max_fwd_softmax(acc_1, s_red, lid, lane, sidx, n_sg);
    float4 acc4_4 = float4(0.0f);
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(x + base))[d4];
      float4 v_2 = (v_0 - s_1);
      float4 v_3 = exp(v_2);
      acc4_4 += v_3;
    }
    float acc_4 = (acc4_4.x + acc4_4.y) + (acc4_4.z + acc4_4.w);
    float s_4 = wg_sum_fwd_softmax(acc_4, s_red, lid, lane, sidx, n_sg);
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(x + base))[d4];
      float4 v_2 = (v_0 - s_1);
      float4 v_3 = exp(v_2);
      float4 v_5 = (v_3 / s_4);
      ((device float4 *)(out + base))[d4] = float4(v_5);
    }
  } else {
    float acc_1 = -INFINITY;
    for (uint d = lid; d < D; d += tg_w) {
      float v_0 = x[base + d];
      acc_1 = max(acc_1, v_0);
    }
    float s_1 = wg_max_fwd_softmax(acc_1, s_red, lid, lane, sidx, n_sg);
    float acc_4 = 0.0f;
    for (uint d = lid; d < D; d += tg_w) {
      float v_0 = x[base + d];
      float v_2 = (v_0 - s_1);
      float v_3 = exp(v_2);
      acc_4 += v_3;
    }
    float s_4 = wg_sum_fwd_softmax(acc_4, s_red, lid, lane, sidx, n_sg);
    for (uint d = lid; d < D; d += tg_w) {
      float v_0 = x[base + d];
      float v_2 = (v_0 - s_1);
      float v_3 = exp(v_2);
      float v_5 = (v_3 / s_4);
      out[base + d] = v_5;
    }
  }
}

// xo:shape x: [T, V]
// xo:shape dy: [T, V]
// xo:shape dx: [T, V]
kernel void bwd_softmax(
    device const float *x [[buffer(0)]],
    device const float *dy [[buffer(1)]],
    device float *dx [[buffer(2)]],
    constant uint *p [[buffer(30)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint2 tg_sz [[threads_per_threadgroup]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]) {
  threadgroup float s_red[8];
  uint row = tgp.y * ntg.x + tgp.x;
  uint tg_w = tg_sz.x;
  uint T_cnt = p[0];
  uint D = p[1];
  if (row >= T_cnt || D == 0u) return;
  ulong base = ulong(row) * ulong(D);
  if ((D & 3u) == 0u) {
    float4 acc4_1 = float4(-INFINITY);
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(x + base))[d4];
      acc4_1 = max(acc4_1, float4(v_0));
    }
    float acc_1 = max(max(acc4_1.x, acc4_1.y), max(acc4_1.z, acc4_1.w));
    float s_1 = wg_max_fwd_softmax(acc_1, s_red, lid, lane, sidx, n_sg);
    float4 acc4_4 = float4(0.0f);
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(x + base))[d4];
      float4 v_2 = (v_0 - s_1);
      float4 v_3 = exp(v_2);
      acc4_4 += v_3;
    }
    float acc_4 = (acc4_4.x + acc4_4.y) + (acc4_4.z + acc4_4.w);
    float s_4 = wg_sum_fwd_softmax(acc_4, s_red, lid, lane, sidx, n_sg);
    float4 acc4_11 = float4(0.0f);
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(x + base))[d4];
      float4 v_2 = (v_0 - s_1);
      float4 v_3 = exp(v_2);
      float4 v_5 = (v_3 / s_4);
      float4 v_6 = ((device const float4 *)(dy + base))[d4];
      float4 v_8 = (v_6 * v_5);
      float4 v_9 = (v_8 / s_4);
      float4 v_10 = (-v_9);
      acc4_11 += v_10;
    }
    float acc_11 = (acc4_11.x + acc4_11.y) + (acc4_11.z + acc4_11.w);
    float s_11 = wg_sum_fwd_softmax(acc_11, s_red, lid, lane, sidx, n_sg);
    for (uint d4 = lid; d4 < (D >> 2); d4 += tg_w) {
      float4 v_0 = ((device const float4 *)(x + base))[d4];
      float4 v_2 = (v_0 - s_1);
      float4 v_3 = exp(v_2);
      float4 v_6 = ((device const float4 *)(dy + base))[d4];
      float4 v_7 = (v_6 / s_4);
      float4 v_12 = (v_7 + s_11);
      float4 v_13 = (v_12 * v_3);
      ((device float4 *)(dx + base))[d4] = float4(v_13);
    }
  } else {
    float acc_1 = -INFINITY;
    for (uint d = lid; d < D; d += tg_w) {
      float v_0 = x[base + d];
      acc_1 = max(acc_1, v_0);
    }
    float s_1 = wg_max_fwd_softmax(acc_1, s_red, lid, lane, sidx, n_sg);
    float acc_4 = 0.0f;
    for (uint d = lid; d < D; d += tg_w) {
      float v_0 = x[base + d];
      float v_2 = (v_0 - s_1);
      float v_3 = exp(v_2);
      acc_4 += v_3;
    }
    float s_4 = wg_sum_fwd_softmax(acc_4, s_red, lid, lane, sidx, n_sg);
    float acc_11 = 0.0f;
    for (uint d = lid; d < D; d += tg_w) {
      float v_0 = x[base + d];
      float v_2 = (v_0 - s_1);
      float v_3 = exp(v_2);
      float v_5 = (v_3 / s_4);
      float v_6 = dy[base + d];
      float v_8 = (v_6 * v_5);
      float v_9 = (v_8 / s_4);
      float v_10 = (-v_9);
      acc_11 += v_10;
    }
    float s_11 = wg_sum_fwd_softmax(acc_11, s_red, lid, lane, sidx, n_sg);
    for (uint d = lid; d < D; d += tg_w) {
      float v_0 = x[base + d];
      float v_2 = (v_0 - s_1);
      float v_3 = exp(v_2);
      float v_6 = dy[base + d];
      float v_7 = (v_6 / s_4);
      float v_12 = (v_7 + s_11);
      float v_13 = (v_12 * v_3);
      dx[base + d] = v_13;
    }
  }
}

// xo:shape a: [M, K]
// xo:shape b: [K, N]
// xo:shape out: [M, N]
kernel void fwd_matmul(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint *p [[buffer(30)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  int M = int(p[0]);
  int N = int(p[1]);
  int K = int(p[2]);
  int row0 = int(tgp.y) * 32;
  int col0 = int(tgp.x) * 64;
  if (row0 >= M || col0 >= N) return;
  constexpr auto desc = matmul2d_descriptor(
      32, 64, static_cast<int>(dynamic_extent), false, false, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device float *>(a), dextents<int32_t, 2>(K, M));
  auto mA = tA.slice(0, row0);
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tB(const_cast<device float *>(b), dextents<int32_t, 2>(N, K));
  auto mB = tB.slice(col0, 0);
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(out, dextents<int32_t, 2>(N, M));
  auto mC = tC.slice(col0, row0);
  op.run(mA, mB, mC);
}

// xo:shape dc: [M, N]
// xo:shape b: [K, N]
// xo:shape da: [M, K]
kernel void bwd_matmul_a(
    device const float *dc [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *da [[buffer(2)]],
    constant uint *p [[buffer(30)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  int M = int(p[0]);
  int N = int(p[1]);
  int K = int(p[2]);
  int row0 = int(tgp.y) * 32;
  int col0 = int(tgp.x) * 64;
  if (row0 >= M || col0 >= N) return;
  constexpr auto desc = matmul2d_descriptor(
      32, 64, static_cast<int>(dynamic_extent), false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device float *>(dc), dextents<int32_t, 2>(K, M));
  auto mA = tA.slice(0, row0);
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tB(const_cast<device float *>(b), dextents<int32_t, 2>(K, N));
  auto mB = tB.slice(0, col0);
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(da, dextents<int32_t, 2>(N, M));
  auto mC = tC.slice(col0, row0);
  op.run(mA, mB, mC);
}
