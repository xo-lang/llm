# Qwen4-35B-A3B Metal 4 Serving & Performance Tuning Guide

This reference documents the optimal configuration flags, environment variables, speculative decoding hierarchy, KV-cache tradeoffs, and verified Apple M5 Ultra benchmarks for `bin/metal` serving `Qwen4-35B-A3B` (`Qwen4-35B-A3B-MLX-4bit` and fine-tuned `qwen4-35b-a3b-xo-p6-moe-unified-4bit`).

All lossless throughput figures below come from paired real-GPU runs on Apple M5 Ultra with **100% bit-exact greedy parity (`first_diff = -1`)** against plain sequential `Q4.step()`. Full dated receipts live in [qwen4-35b-200tps-optimizations-2026-12-09.md](../bench/results/qwen4-35b-200tps-optimizations-2026-12-09.md) and [qwen4-35b-dflash2-basalt-2026-12-09.md](../bench/results/qwen4-35b-dflash2-basalt-2026-12-09.md).

---

## 1. Quick-Start Optimal Recipes

All winning optimizations (`XO_METAL_CONC=7`, `XO_METAL_CHUNK=64`, `XO_METAL_SPIN=1`, fused DFlash 2 QKV/SwiGLU, early-tap overlap, single-pass top-16, 128-thread `q4_grms`, vectorized `q4_dot5`) are **enabled by default** in `engine/metal/q4lm.xo` and `engine/metal/q4_dflash2.xo`. Pick the launch profile that matches your workload:

### A. Single-Stream Peak Speed (`205–229 tok/s` Lossless)
Uses the **3-tier lossless speculative hierarchy** (`SuffixIndex` 0 ms n-gram hits -> RadixArk DFlash 2 Q8 fused block-diffusion -> fallback) with FP16 KV (`80 MB/slot`).
- Measured (`128/128` bit-exact parity):
  - Plain baseline (no speculation): **`158–160 tok/s`**
  - `p6-moe-unified` + DFlash 2: **`205.7 tok/s` English**, **`227.0 tok/s` Xo code** (`228.7` with `XO_Q4_DF2_SKIP_TH=0.20`), **`192.2 tok/s` JSON** (`199.1` with `XO_Q4_DF2_CUM_TH=0.35`)
  - Base Stock 35B + DFlash 2: **`229.2 tok/s` (`1.98×`)** on `xo_code`

```bash
./bin/metal serve <MODEL_DIR> 127.0.0.1:8089 exact 1 \
  --dflash2 <DFLASH2_DIR>
```

*(Opt-in: set `XO_Q4_HEAD_Q4=1` to GPU-requantize the 508 MB Q8 `lm_head` to 4-bit on load in `<10 ms`, lifting plain single-stream decode to **`166.7 tok/s`** with `128/128` internal parity. Not compatible with `XO_Q4_MTP` — automatically ignored when native MTP is loaded.)*

### B. Long Context (8K–64K) & Multi-Session Agent Serving
Switches KV cache to **NVFP4** (`22 MB/slot`, `3.6×` smaller than FP16) with elastic `4096`-token initial KV growth and 8-split FlashDecoding in DFlash 2's 2,048-token sliding window.
- Measured (`64/64` bit-exact parity): **`164.4–168.9 tok/s`** at 4K context; **`139.9–201.9 tok/s`** (`1.56×–1.71×`) at 8K context!
- Multi-slot aggregate (`q4batch`, FP16): **`246.2 agg tok/s`** at `B=2`, **`366.7 agg tok/s`** at `B=8` (`68/68` exact parity).

```bash
XO_Q4_KV=nvfp4 XO_QWEN_POS=32768 \
  ./bin/metal serve <MODEL_DIR> 127.0.0.1:8089 exact 4 \
  --dflash2 <DFLASH2_DIR> \
  --slot-init-kv 4096 \
  --slot-swap-dir /tmp/q4-slot-swap
```

### C. Native MTP Without External DFlash 2 Checkpoint
If you only have `qwen4_mtp.safetensors` (`518 MB`) and no DFlash 2 directory, Native MTP (`K=1..2`) + Suffix Speculation reaches **`175.3 tok/s`** (`1.46×`) on English and **`170.2 tok/s`** (`1.36×`) on Xo code:

```bash
XO_Q4_MTP=<MTP_SAFETENSORS> XO_Q4_MTP_K=2 \
  ./bin/metal serve <MODEL_DIR> 127.0.0.1:8089 exact 1
```

### D. Multi-Turn Coding Agents with Prefix Persistence
Pass a `kvdir` positional argument so `Q4Lm.snapshot()` / `load()` persist full `.q4ckpt` (`Q4CKPT02`, model+LoRA-keyed) hybrid DeltaNet + PLE + KV states across restarts, while the in-GPU 8-entry `Q4CkptPool` (`~63.2 MB/entry`) handles `<0.5 ms` rewinds across `cache_control` marks without resetting to token 0:

```bash
XO_Q4_KV=nvfp4 XO_QWEN_POS=32768 \
  ./bin/metal serve <MODEL_DIR> 127.0.0.1:8089 exact 4 4096 ./kvcache \
  --dflash2 <DFLASH2_DIR> \
  --slot-init-kv 4096
```

---

## 2. Architecture of the Speculative & Cache Pipeline

1. **3-Tier Lossless Speculative Hierarchy (`Q4Lm.ahead`):**
   - **Tier 1 (`0 ms` draft):** `engine/chat/serve.xo` runs an `O(1)` LZ77 3-gram hash-chain `SuffixIndex`. Whenever `>= 1` suffix guess token matches prior context or output (`toks.len() >= 2`), `Q4Lm.ahead` verifies up to 8 tokens directly via `step_verify_ex` and returns the full accepted slice so `serve.xo` ramps `want: 1 -> 3 -> 7 -> 15` with zero cooldown stalls.
   - **Tier 2 (RadixArk DFlash 2):** Parallel 8-token block-diffusion drafter (`1` anchor + `7` `<|MASK|>`), tapping target layers `[19, 23, 27, 31, 35]` via layers `[20, 24, 28, 32, 36]` HC-mixed inputs. All dense projections (`fc, attn_proj, q, k, v, o, mlp_proj, gate, up, down, sel_h_proj`) are GPU-quantized on load from BF16 to 4-row/TG Q8 (`gs=64`), with fused QKV (`df2_q8_qkv_f32`), fused SwiGLU (`df2_q8_swiglu_f32`), single-pass top-16 log-softmax (`df2_topk_chunk`), 8-split FlashDecoding for context `>= 64`, early-tap commit overlap immediately after target layer 36 (`XO_Q4_DF2_EARLY_TAP=1`), and fused 2-commit deferred target replay inside `Q4Lm.ahead` (`2.11–2.17 ms` draft latency).
   - **Tier 3 (Native MTP):** 1-layer native Qwen4 MTP sidecar (`qwen4_mtp.safetensors`) with bounded 32K sliding KV window and draft-vocab shortlisting. Not auto-loaded when `--dflash2` is active unless `XO_Q4_MTP` is explicitly set.
2. **Elastic KV Pool & Disk Swap (`Q4Slot`):**
   - Slots allocate `--slot-init-kv` (default `4096`) tokens up front and grow on demand up to `XO_QWEN_POS`, with optional `--slot-swap-dir` SSD offloading via `xg_swap_out`/`xg_swap_in`.
3. **Hybrid Recurrent Checkpoint Pool (`Q4CkptPool`):**
   - Caches up to `XO_Q4_CKPT_POOL` (default `8`) exact DeltaNet + PLE + `hbuf` states keyed by an overflow-free 62-bit dual-lane prefix hash. Rewinding a conversation or forking a slot restores recurrent state in `<0.5 ms` while reusing resident KV prefix.

---

## 3. Complete Flag & Environment Variable Reference

| Flag / Env Var | Default | Recommended | Notes & Empirical Impact |
| :--- | :--- | :--- | :--- |
| `XO_METAL_CONC` | `7` | `7` | Auto-barrier concurrent Metal 4 dispatch; overlaps target replay, early tap commit, and drafter kernels. |
| `XO_METAL_CHUNK` | `64` | `64` (or `96`) | Pipelined command-buffer chunk size. Overlaps CPU dispatch encoding with GPU execution (`+20%` over `0`, `+54%` over legacy `32`+`SPIN=0`). |
| `XO_METAL_SPIN` | `1` | `1` | Busy-wait completion spin instead of OS sleep wakeups; eliminates inter-CB latency stalls. |
| `XO_Q4_KV` | `fp16` | `fp16` (`<= 16K`, 1 slot) / `nvfp4` (`>= 16K` or multi-slot) | FP16 (`80 MB/slot`) maximizes short-context speed; NVFP4 (`22 MB/slot`) cuts KV memory `3.6×` and hits `201.9 tok/s` at 8K context. |
| `XO_QWEN_POS` | `16384` | `16384`–`65536` | Max sequence length per slot. |
| `XO_QWEN_BATCH` | `512` | `512` | Prefill chunk size (rounded to multiple of 64). |
| `--dflash2 DIR` / `XO_Q4_DFLASH2` | off | `<DFLASH2_DIR>` | Enables RadixArk DFlash 2 fused block-diffusion drafter (`205–229 tok/s` single-slot). |
| `XO_Q4_DF2_EARLY_TAP` | `1` | `1` | Overlaps DFlash 2 tap commit right after target layer 36 inside `step_verify_ex`. |
| `XO_Q4_DF2_SHORTLIST` | `65536` | `65536` | Base shortlist size (`+1024` dynamic context ring; `0` = full 248,320 vocab). |
| `XO_Q4_DF2_CUM_TH` | `0.25` | `0.25` (or `0.35` for JSON) | Cumulative path confidence threshold `prod(conf[0..i]) >= cum_th`. |
| `XO_Q4_DF2_SKIP_TH` | `0.0` | `0.0` (or `0.20` opt-in) | If `conf[0] < skip_th`, skips verify and runs plain `step()` (`+1–2 tok/s` on low-confidence rounds). |
| `XO_Q4_DF2_BITS` | `8` | `8` (`4` low-RAM opt-in) | Load-time GPU quantization bit-width for DFlash 2 dense projections (`4` saves `117 MB` RAM at slight acceptance cost). |
| `XO_Q4_HEAD_Q4` | `0` | `0` (`1` opt-in) | Load-time GPU requantization of target `lm_head` Q8 -> Q4 (`508 -> 254 MB`; lifts plain decode to `166.7 tok/s`, `128/128` internal parity; incompatible with `XO_Q4_MTP`). |
| `XO_Q4_MTP` | auto (off with `--dflash2`) | `<MTP_FILE>` or `off` | Path to `qwen4_mtp.safetensors` (`0`/`off`/`none` disables). |
| `XO_Q4_MTP_K` | `2` | `1`–`2` | Draft steps per MTP round. |
| `--mtp-shortlist N` / `XO_Q4_MTP_SHORTLIST` | `16384` | `16384` | Base MTP draft shortlist (`+1024` context ring; `0` = full vocab). |
| `--mtp-window N` / `XO_Q4_MTP_WINDOW` | `32768` | `32768` | Bounded MTP KV sliding window. |
| `XO_Q4_SUFFIX_SPEC` | `1` | `1` | Enables Tier-1 `0 ms` `SuffixIndex` speculation in `Q4Lm.ahead`. |
| `XO_Q4_CKPT_POOL` | `8` | `8` | Max LRU recurrent checkpoints (`~63.2 MB` each) in `Q4CkptPool` (`0` disables). |
| `--slot-init-kv N` / `XO_Q4_SLOT_INIT_KV` | `4096` | `4096` | Initial elastic KV allocation per slot (grows dynamically up to `XO_QWEN_POS`). |
| `--slot-swap-dir DIR` / `XO_Q4_SLOT_SWAP_DIR` | `""` | optional path | Enables SSD swap-out/swap-in for idle slots. |

---

## 4. Settings to Keep OFF on Apple M5 Ultra (Verified Negative Ablations)

Do **not** enable these unless benchmarking on different hardware:

| Flag / Strategy | Default | Measured M5 Ultra Regression | Root Cause |
| :--- | :--- | :--- | :--- |
| `XO_Q4_DEDUP=1` | `0` | Verify `20.52 ms` vs `17.03 ms` (`-20%`) | Variable expert fanout (`cnt = 1..8`) creates severe threadgroup tail stragglers; M5 Ultra's L2 already deduplicates expert reads. |
| `XO_Q4_VERIFY_SHARED_KV=1` | `0` | 4K NVFP4 verify `-24%`; 8K NVFP4 `-42%` | 144 float regs/thread spills to local memory and cuts active threadgroups by `nb×`. |
| `XO_Q4_DF2_CUM_TH=0.0` | `0.25` | `85.9–123.1 tok/s` vs `192–229 tok/s` | Verifying low-confidence tail tokens wastes `~7 ms/round`. |
| `XO_Q4_DF2_SHORTLIST=16384` (contiguous or freq-ranked) | `65536` | Draft `-0.28 ms`, but acceptance drops (`2.59->2.35`, `3.34->3.10`) -> net slower | `df2_head_mm` is only `0.34 ms/rnd` at 65K; smaller shortlist perturbs `log_softmax` denominator `lse` and clips mid-range tokens. |
| `XO_Q4_DF2_BITS=4` | `8` | Draft `-0.05 ms`, but acceptance drops (`178.3` vs `184.4 tok/s`) | 4-bit noise on 5-layer drafter costs +1–2 verify rounds (`~11 ms`) to save `0.05 ms/rnd`. |
| Hybrid `DFlash 2 + Native MTP` simultaneously | off | `153–184 tok/s` vs `192–227 tok/s` pure DFlash 2 (`-19%`) | Feeding MTP's KV cache on every accepted token adds `~1.7 ms/rnd`, outweighing low-confidence fallback gains. |
| `XO_METAL_CHUNK=0` (single CB) | `64` | Plain `131` vs `160 tok/s`; DFlash 2 `194` vs `227 tok/s` | GPU sits idle while CPU encodes all ~350 dispatches before submission. |

---

## 5. Summary of Measured M5 Ultra Throughput (`100%` Greedy Parity)

| Model | KV Mode | Context | Mode / Prompt | Plain | Spec / Agg | Speedup | Parity |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :---: |
| `p6-moe-unified` | FP16 (`80 MB/slot`) | Short | DFlash 2 Q8 (`english`) | 159.7 tok/s | **205.7 tok/s** | 1.29× | 128/128 |
| `p6-moe-unified` | FP16 (`80 MB/slot`) | Short | DFlash 2 Q8 (`xo_code`) | 158.4 tok/s | **227.0 tok/s** | 1.43× | 128/128 |
| `p6-moe-unified` | FP16 (`80 MB/slot`) | Short | DFlash 2 Q8 (`xo_code`, `SKIP_TH=0.20`) | 159.8 tok/s | **228.7 tok/s** | 1.43× | 128/128 |
| `p6-moe-unified` | FP16 (`80 MB/slot`) | Short | DFlash 2 Q8 (`json_tool`, `CUM_TH=0.35`) | 160.3 tok/s | **199.1 tok/s** | 1.24× | 128/128 |
| Base Stock 35B | FP16 (`80 MB/slot`) | Short | DFlash 2 Q8 (`xo_code`, aligned) | 115.5 tok/s | **229.2 tok/s** | **1.98×** | 128/128 |
| `p6-moe-unified` | FP16 (`80 MB/slot`) | Short | Opt-in `XO_Q4_HEAD_Q4=1` (`xo_code`) | **166.7 tok/s** | **217.6 tok/s** | 1.31× | 128/128 |
| `p6-moe-unified` | NVFP4 (`22 MB/slot`) | **~4K** | DFlash 2 Q8 + 8-Split GQA (`json_tool`) | 112.1 tok/s | **168.9 tok/s** | 1.51× | 64/64 |
| `p6-moe-unified` | NVFP4 (`22 MB/slot`) | **~8K** | DFlash 2 Q8 + 8-Split GQA (`json_tool`) | 117.8 tok/s | **201.9 tok/s** | **1.71×** | 64/64 |
| `p6-moe-unified` | FP16 (`80 MB/slot`) | Short | `q4batch` `B=2` (`all slots`) | 152.1 tok/s | **246.2 agg tok/s** | 1.62× | 68/68 |
| `p6-moe-unified` | FP16 (`80 MB/slot`) | Short | `q4batch` `B=8` (`all slots`) | 152.1 tok/s | **366.7 agg tok/s** | **2.41×** | 68/68 |

### Benchmark Commands
```bash
# DFlash 2 paired parity & throughput benchmark (English, Xo code, JSON)
./bin/metal q4-dflash2 <MODEL_DIR> <DFLASH2_DIR>

# Long-context NVFP4 DFlash 2 benchmark (~4K / ~8K prompt)
XO_QWEN_POS=8192  XO_Q4_KV=nvfp4 XO_Q4_DF2_PAD_CTX=4096 XO_Q4_DF2_N=64 ./bin/metal q4-dflash2 <MODEL_DIR> <DFLASH2_DIR>
XO_QWEN_POS=12288 XO_Q4_KV=nvfp4 XO_Q4_DF2_PAD_CTX=8192 XO_Q4_DF2_N=64 ./bin/metal q4-dflash2 <MODEL_DIR> <DFLASH2_DIR>

# Multi-slot all-slots aggregate benchmark (B=1,2,4,8)
./bin/metal q4batch <MODEL_DIR>

# Native MTP paired parity & throughput benchmark (K=1..4)
./bin/metal q4mtp <MODEL_DIR> <MTP_SAFETENSORS>

# Generate frequency-ranked draft vocabulary from a local corpus
./bin/metal q4-vocab-freq <MODEL_DIR> <OUT_TXT> 16384 <FILES...>
```
