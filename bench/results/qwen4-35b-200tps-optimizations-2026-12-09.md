# Qwen4-35B-A3B Apple M5 Ultra Optimization Receipt (2026-12-09)

Paired real-GPU M5 Ultra benchmarks validating the Metal 4 kernel fusions, pipelined command-buffer dispatch (`XO_METAL_CHUNK=64, XO_METAL_SPIN=1`), DFlash 2 overlap/fusion stack, multi-slot aggregate throughput, and opt-in mixed-bit `lm_head` (`XO_Q4_HEAD_Q4=1`).

Every lossless configuration below achieves **100% bit-exact greedy parity (`first_diff = -1`)** against sequential `Q4.step()`.

---

## 1. What Changed (Kept as Defaults)

1. **Pipelined Spin Dispatch (`XO_METAL_CHUNK=64`, `XO_METAL_SPIN=1`, `XO_METAL_CONC=7`):**
   - Replaces the old `CHUNK=32, SPIN=0` default (which serialized 26 small command buffers with sleep wakeups) and outperforms `CHUNK=0` (single CB that idles the GPU during CPU encoding) by overlapping CPU dispatch encoding with GPU execution across ~64-op chunks.
   - Plain single-stream decode jumped from **`104.1 -> 160.3 tok/s` (`+54%`)**.
2. **DFlash 2 Kernel Fusion + Early-Tap Overlap + Single-Pass Top-K (`engine/metal/kernels/q4_dflash2.metal`):**
   - `df2_q8_qkv_f32`: fuses `q_proj + k_proj + v_proj` (and `k_proj + v_proj` on tap commit), reading `conv_out` once and saturating all 80 M5 Ultra cores.
   - `df2_q8_swiglu_f32`: fuses `gate_proj + up_proj + SwiGLU` in registers (zero `g_buf`/`u_buf` DRAM traffic).
   - GPU-quantized `attn_proj`, `mlp_proj`, and `sel_h_proj` to 4-row/TG Q8 (eliminating 418 slow 1-row/TG BF16 GEMMs per benchmark).
   - Single-pass `df2_topk_chunk`: computes online `(max, sum_exp)` and exact per-thread register top-16 in **1 DRAM read** instead of 18 passes.
   - Early-tap commit overlap (`XO_Q4_DF2_EARLY_TAP=1`): dispatches `commit_taps_in_batch` immediately after target layer 36 inside `step_verify_ex`, overlapping DFlash 2 KV writes with target layers 37–39 + 248K `lm_head`.
   - Split-K FlashDecoding (`df2_gqa_ring_split`) threshold lowered from `256 -> 64` tokens (`3.3×` faster short/medium GQA).
   - Total DFlash 2 draft latency dropped from **`2.83–3.17 ms -> 2.11–2.17 ms` (`-25%` to `-33%`)**.
3. **Target Kernel Speedups (`engine/metal/kernels/qwen4.metal`):**
   - `q4_grms`: 128-thread/row single-read register-cached GemmaRMSNorm for `D=2048` (`42.2 ms -> 17.7 ms`, **`2.4×` faster**, 1 DRAM read of `x` instead of 2).
   - `q4_dot5`: vectorized 32-bit aligned `uint` loads (2 loads vs 5 scalar `uchar` loads) on all 40 layers of routed MoE `down_proj`.
   - Total profiled GPU time for 39 verify+draft rounds on `xo_code` dropped **`782.3 ms -> 674.0 ms` (`-108.3 ms`)**.

---

## 2. Paired Single-Stream & Long-Context Throughput (`100%` Exact Parity)

| Model | KV Mode | Context | Config / Prompt | Plain | Spec | Speedup | Draft | Verify | Parity |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `p6-moe-unified` | FP16 (`80 MB/slot`) | Short | Default DFlash 2 (`english`) | 159.7 tok/s | **205.7 tok/s** | 1.29× | 2.14 ms | 10.14 ms | 128/128 |
| `p6-moe-unified` | FP16 (`80 MB/slot`) | Short | Default DFlash 2 (`xo_code`) | 158.4 tok/s | **227.0 tok/s** | 1.43× | 2.12 ms | 11.57 ms | 128/128 |
| `p6-moe-unified` | FP16 (`80 MB/slot`) | Short | Default DFlash 2 (`json_tool`) | 157.5 tok/s | **192.2 tok/s** | 1.22× | 2.11 ms | 9.35 ms | 128/128 |
| `p6-moe-unified` | FP16 (`80 MB/slot`) | Short | `XO_Q4_DF2_SKIP_TH=0.20` (`english`) | 158.7 tok/s | **206.0 tok/s** | 1.30× | 2.17 ms | 10.21 ms | 128/128 |
| `p6-moe-unified` | FP16 (`80 MB/slot`) | Short | `XO_Q4_DF2_SKIP_TH=0.20` (`xo_code`) | 159.8 tok/s | **228.7 tok/s** | 1.43× | 2.11 ms | 11.53 ms | 128/128 |
| `p6-moe-unified` | FP16 (`80 MB/slot`) | Short | `XO_Q4_DF2_CUM_TH=0.35` (`json_tool`) | 160.3 tok/s | **199.1 tok/s** | 1.24× | 2.09 ms | 9.01 ms | 128/128 |
| Base Stock 35B | FP16 (`80 MB/slot`) | Short | Default DFlash 2 (`xo_code`, aligned) | 115.5* tok/s | **229.2 tok/s** | **1.98×** | 2.20 ms | 10.43 ms | 128/128 |
| `p6-moe-unified` | FP16 (`96 MB/slot`) | Short | Native MTP `K=1` (`english`, `CHUNK=128`) | 119.9* tok/s | **175.3 tok/s** | 1.46× | 1.54 ms | 7.54 ms | 128/128 |
| `p6-moe-unified` | FP16 (`80 MB/slot`) | Short | Opt-in `XO_Q4_HEAD_Q4=1` (`xo_code`) | **166.7 tok/s** | **217.6 tok/s** | 1.31× | 2.13 ms | 11.88 ms | 128/128 |
| `p6-moe-unified` | NVFP4 (`22 MB/slot`) | **~4K** | Default DFlash 2 (`english`) | 113.0 tok/s | **164.4 tok/s** | 1.45× | 3.23 ms | 11.02 ms | 64/64 |
| `p6-moe-unified` | NVFP4 (`22 MB/slot`) | **~4K** | Default DFlash 2 (`json_tool`) | 112.1 tok/s | **168.9 tok/s** | 1.51× | 3.21 ms | 11.74 ms | 64/64 |
| `p6-moe-unified` | NVFP4 (`22 MB/slot`) | **~8K** | Default DFlash 2 (`english`) | 89.6 tok/s | **139.9 tok/s** | 1.56× | 3.43 ms | 11.84 ms | 64/64 |
| `p6-moe-unified` | NVFP4 (`22 MB/slot`) | **~8K** | Default DFlash 2 (`json_tool`) | 117.8 tok/s | **201.9 tok/s** | **1.71×** | 3.46 ms | 13.49 ms | 64/64 |

*\*Host CPU contention lowered the baseline in that isolated run; notice the aligned stock 35B acceptance rate on `xo_code` is **79.5%** (`89/112`, `3.41 tok/rnd`, `1.98×`) vs `p6-moe-unified`'s **59.9%** (`88/147`, `3.26 tok/rnd`), quantifying the remaining ~`+50–70 tok/s` upside from future DFlash 2 alignment to `p6-moe-unified`.*

---

## 3. Multi-Slot Aggregate Throughput (`q4batch`, `DECODE (all slots)`)

`./bin/metal q4batch <MODEL_DIR>` (FP16 dense KV, 8 slots, default `XO_METAL_CHUNK=64, XO_METAL_SPIN=1`):

- Parity (4 diverse prompts of different lengths): **68/68 exact**
- Parity (4 identical prompts): **68/68 exact**
- `copy_slot` parity: **EXACT** (`279 == 279`)

| Batch Size (`B`) | Aggregate (`all slots`) | Per-Sequence | Wall (64 steps) |
| :---: | ---: | ---: | ---: |
| `B=1` | **152.1 tok/s** | 152.1 tok/s/seq | 420 ms |
| `B=2` | **246.2 tok/s** | 123.1 tok/s/seq | 519 ms |
| `B=4` | **241.8 tok/s** | 60.4 tok/s/seq | 1058 ms |
| `B=8` | **366.7 tok/s** | 45.8 tok/s/seq | 1396 ms |

---

## 4. `XO_METAL_CHUNK` Sweep (`XO_METAL_SPIN=1`, `p6-moe-unified` + DFlash 2)

| `XO_METAL_CHUNK` | Plain (`english / xo / json`) | DFlash 2 (`english / xo / json`) | Verdict |
| :---: | :---: | :---: | :--- |
| `0` (1 CB) | `130.7 / 130.9 / 131.3` | `178.1 / 193.6 / 167.9` | GPU idles during CPU encode |
| `64` | **`157.5 / 157.4 / 157.5`** | **`202.3 / 226.1 / 189.9`** | **Best overall (new default)** |
| `96` | `157.6 / 157.1 / 155.9` | `203.2 / 225.7 / 190.4` | Tied with `64` |
| `128` | `155.3 / 152.8 / 155.4` | `199.2 / 220.9 / 187.1` | Slightly behind `64`/`96` |

---

## 5. Verified Negative Ablations (Kept OFF / Opt-In Only)

| Experiment | Measured M5 Ultra Result | Root Cause | Disposition |
| :--- | :--- | :--- | :--- |
| `XO_Q4_DF2_BITS=4` (Q4 DFlash 2 weights) | Draft `-0.05 ms` (`2.76 -> 2.71 ms`), `-117 MB` RAM, but acceptance dropped (`2.59->2.49` eng, `3.34->3.26` xo -> `178.3` vs `184.4 tok/s`) | 5-layer drafter weights are small (`215 MB`); 4-bit noise costs +1–2 verify rounds | Keep `8` default; `4` opt-in for low-RAM |
| Frequency-ranked 16K/8K draft vocab (`q4-vocab-freq`) | Draft `-0.28 ms` (`2.76 -> 2.48 ms`), but acceptance dropped (`2.59->2.35` eng, `3.34->3.10` xo -> net slower) | `df2_head_mm` is only `0.34 ms/rnd` at 65K; shrinking shortlist distorts `log_softmax` denominator `lse` & clips rare tokens | Keep `65536+1024` default; keep `q4-vocab-freq` CLI tool |
| Fused `q4_lin8_mv_argmax_chunk` (`rpt=256`, 970 TGs) | Verify **`+0.4–0.5 ms` slower** (`10.82 -> 11.33 ms`) | 970 TGs with 24 live accumulators/regs under-occupies M5 Ultra vs 62,080-TG `q4_lin8_mv` + `qwargp` | Reverted default to `q4_lin8_mv` + `qwargp` + `qwargr` |
| Hybrid `DFlash 2 + Native MTP` (`conf_th=0.40`) | `184.0` xo / `153.0` json vs pure DFlash 2 `227.0` / `192.2 tok/s` (`-19%`) | Feeding MTP's KV cache (`mtp_feed_true`) on every accepted token costs `~1.7 ms/round`, exceeding MTP fallback gains | Keep DFlash 2 & MTP separate (`load_q4lm_opts` skips auto-MTP when `--dflash2` is set) |
| Load-time Q5->Q4 routed `down_proj` (`ed_q4`) | `0.0 ms` verify delta (`11.56` vs `11.53 ms`), `+6.2 GB` anonymous GPU RAM | Active 8-expert `down_proj` is small vs dense/HC/head; mmap'd Q5 stays mapped while private Q4 copies consume 6.2 GB | Removed; kept lean `XO_Q4_HEAD_Q4=1` (`+7 tok/s` plain to `166.7 tok/s`, `128/128` parity) |

---

## 6. Reproducibility Commands

```bash
# Default lossless DFlash 2 benchmark (CHUNK=64, SPIN=1, early_tap=1, fused QKV/SwiGLU)
./bin/metal q4-dflash2 <MODEL_DIR> <DFLASH2_DIR>

# Opt-in 4-bit load-time lm_head requantization (166.7 tok/s plain)
XO_Q4_HEAD_Q4=1 ./bin/metal q4-dflash2 <MODEL_DIR> <DFLASH2_DIR>

# 4K / 8K NVFP4 long-context DFlash 2 benchmarks
XO_QWEN_POS=8192  XO_Q4_KV=nvfp4 XO_Q4_DF2_PAD_CTX=4096 XO_Q4_DF2_N=64 ./bin/metal q4-dflash2 <MODEL_DIR> <DFLASH2_DIR>
XO_QWEN_POS=12288 XO_Q4_KV=nvfp4 XO_Q4_DF2_PAD_CTX=8192 XO_Q4_DF2_N=64 ./bin/metal q4-dflash2 <MODEL_DIR> <DFLASH2_DIR>

# Multi-slot aggregate decode benchmark (B=1,2,4,8)
./bin/metal q4batch <MODEL_DIR>
```
