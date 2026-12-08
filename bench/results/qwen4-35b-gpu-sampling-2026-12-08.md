# Qwen4-35B-A3B GPU Parallel `top_k` / `top_p` Sampling (`248,320` Vocab)

- **Date:** 2026-12-08
- **Hardware:** Apple M5 Ultra (Metal 4)
- **Model:** `Qwen4-35B-A3B-MLX-4bit` (`vocab = 248,320`)
- **Benchmark CLI:** `bin/metal q4-sample-bench <MODEL_DIR>`
- **Unit Tests:** `xo test -run GpuSampler ./engine/metal` (`ok: 2 passed, 0 failed, 0 skipped`)

## 1. Bottleneck Analysis

Previously, sampling from Qwen4-35B-A3B's `248,320`-vocabulary FP32 logit buffer copied **`993 KB` per sequence** (`7.95 MB` at `B=8`, `3.97 MB` for 4-token MTP verification) from GPU to CPU and executed scalar CPU selection/sorting loops (`sample_buf_at` in `engine/metal/lm.xo` and `q35_row_dist` in `engine/metal/qwen35.xo`):

- **`B=1` legacy `sample_buf`:** `1,005–1,174 us` (`>1.0 ms` per decode step!)
- **`B=4` legacy `sample_buf`:** `3,364–3,498 us` (`~3.4 ms` per batched step!)
- **`B=8` legacy `sample_buf`:** `6,997–7,229 us` (`~7.1 ms` per batched step — nearly half a full decode step!)
- **`MTP-verify-4` (`q35_row_dist`):** `3,089–3,298 us` (`~3.2 ms` per speculative verification round!)

## 2. Two-Stage Parallel Multi-Threadgroup Metal Kernel Design

Implemented in `engine/metal/kernels/qwen4.metal` (`q4_sample_topk_s1`, `q4_sample_topk_s2`) and wrapped in `engine/metal/gpu_sample.xo` (`GpuSampler`), wired into `Q4Lm.sample_last` and `Q4Lm.multi_sample` (`engine/metal/q4lm.xo`):

- **Stage 1 (`q4_sample_topk_s1`):** Dispatches **64 threadgroups × 256 threads per batch row** (`16,384` threads/row across all `248,320` logits; only `~16` logits/thread).
  - Applies optional soft-cap (`tanh(v/cap)*cap`) and temperature scaling (`1/temp`) on load.
  - **v2 register-cached max optimization:** Each thread caches its local `(best_v, best_idx)` across its 16 elements once, so in each of the `K` selection rounds (`K <= 64`), **only the 1 winning thread out of 256** rescans its 16 elements while the other 255 threads reuse their cached register max (cutting inner-loop reads by ~250×).
  - **Conditional online logsumexp:** Skips all `248,320` `exp()` calls when `top_k > 0` (`top_k_flag != 0`), computing exact chunk `(max, sum_exp)` only for pure `top_p` (`top_k == 0`).
  - Emits exact deterministic tie-breaking (lowest token ID wins on equal logit) and compact per-chunk top-`K` `(val, idx)` pairs.
- **Stage 2 (`q4_sample_topk_s2`):** Dispatches **1 threadgroup × 256 threads per batch row** to merge the `64 × K` candidates into the exact global top-`K`, compute exact `softmax` over the `top_k` (or exact global `Z` for pure `top_p`), apply `top_p` nucleus cutoff, and either:
  - Draw the exact sampled token ID using `u01` (`mode = 0`, returning only **`4 * B` bytes** to CPU — a **`248,320×`** readback reduction!), or
  - Output the exact `(ids, probs, mass)` candidate table for GPU-accelerated MTP rejection sampling (`mode = 1`, `dist_batch`).
- **Exact Pure-`top_p` Overflow Sentinel:** When `top_k == 0` (pure `top_p` nucleus) and the true nucleus exceeds `K_MAX = 64` tokens, Stage 2 writes `-1` so `Q4Lm` cleanly falls back to CPU `sample_buf_at` with zero approximation.

## 3. Verified Before / After Benchmarks (Real Qwen4-35B-A3B `248,320`-Vocab Logits)

All GPU numbers verified **100% exact token-for-token parity** against `cpu_sample_topk_topp` on 8 real `Qwen4-35B-A3B-MLX-4bit` logit rows (`top_k=20, top_p=0.95, temp=1.0`, `V=248,320`).

### Run A: Dedicated Benchmark (`q4-sample-bench`, v1 vs v2 Optimized Kernel)

| Workload (`V=248,320`) | Parity | CPU `sample_buf` / `row_dist` (legacy) | CPU `topk_topp` (scalar ref) | GPU v1 Wall (Dev) | GPU v2 Wall (Dev) | v2 Speedup vs `CPU_topk` | v2 Speedup vs Legacy |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=1` (`top_k=20, top_p=0.95`) | `1/1` | `1,005 us` | `288 us` | `325 us` (`212 us`) | **`159 us` (`48 us`)** | **`1.81×`** | **`6.32×`** |
| `B=4` (`top_k=20, top_p=0.95`) | `4/4` | `3,364 us` | `1,178 us` | `354 us` (`224 us`) | **`139 us` (`51 us`)** | **`8.47×`** | **`24.20×`** |
| `B=8` (`top_k=20, top_p=0.95`) | `8/8` | `6,997 us` | `2,396 us` | `413 us` (`281 us`) | **`163 us` (`85 us`)** | **`14.70×`** | **`42.93×`** |
| `MTP-verify-4` (`dist_batch`, `nb=4`) | exact | `3,089 us` | — | `270 us` (`163 us`) | **`148 us` (`53 us`)** | — | **`20.87×`** |
| Pure `top_p=0.95` (`top_k=0`, `B=8`) | `8/8` | — | — | `4/8` GPU + `4/8` exact fallback | `4/8` GPU + `4/8` exact fallback | — | exact |

### Run B: Confirmation Run Under Contention (Post-Final-Edit Gate)

| Workload (`V=248,320`) | Parity | CPU `sample_buf` / `row_dist` (legacy) | CPU `topk_topp` (scalar ref) | GPU v2 Wall (Dev) | v2 Speedup vs `CPU_topk` | v2 Speedup vs Legacy |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `B=1` (`top_k=20, top_p=0.95`) | `1/1` | `1,174 us` | `316 us` | `209 us` (`81 us`) | `1.51×` | `5.62×` |
| `B=4` (`top_k=20, top_p=0.95`) | `4/4` | `3,498 us` | `1,263 us` | `217 us` (`58 us`) | `5.82×` | `16.12×` |
| `B=8` (`top_k=20, top_p=0.95`) | `8/8` | `7,229 us` | `2,546 us` | `216 us` (`81 us`) | `11.79×` | `33.47×` |
| `MTP-verify-4` (`dist_batch`, `nb=4`) | exact | `3,298 us` | — | `179 us` (`54 us`) | — | `18.42×` |
| Pure `top_p=0.95` (`top_k=0`, `B=8`) | `8/8` | — | — | `4/8` GPU + `4/8` exact fallback | — | exact |

## 4. Reproduce

```bash
xo build -o ./bin/metal ./engine/metal
(cd engine/metal && xo test -run GpuSampler .)
./bin/metal q4-sample-bench <MODEL_DIR>
```
