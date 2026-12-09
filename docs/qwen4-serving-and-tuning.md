# Qwen4-35B-A3B Metal 4 Serving & Performance Tuning Guide

This reference documents the optimal configuration flags, environment variables, speculative decoding hierarchy, KV-cache tradeoffs, and verified Apple M5 Ultra benchmarks for `bin/metal` serving `Qwen4-35B-A3B` (`Qwen4-35B-A3B-MLX-4bit` and fine-tuned `qwen4-35b-a3b-xo-p6-moe-unified-4bit`).

All throughput figures below come from paired real-GPU runs on Apple M5 Ultra with **100% bit-exact greedy parity (`first_diff = -1`)** against plain sequential `Q4.step()`. Full dated receipts live in [bench/results/qwen4-35b-dflash2-basalt-2026-12-09.md](../bench/results/qwen4-35b-dflash2-basalt-2026-12-09.md).

---

## 1. Quick-Start Optimal Recipes

Most optimal knobs are already enabled by default in `engine/metal/q4lm.xo` and `engine/metal/q4_dflash2.xo`. Pick the launch profile that matches your workload:

### A. Coding / Fine-Tuned Xo (`p6-moe-unified`) / Single-Stream Peak Speed
Uses the **3-tier lossless speculative hierarchy** (`SuffixIndex` 0 ms n-gram hits -> RadixArk DFlash 2 Q8 block-diffusion -> fallback) with FP16 KV (`80 MB/slot`).
- Measured: **181.1 tok/s** (`1.74×`) on `p6-moe-unified` Xo code; **170.3 tok/s** (`1.68×`) on base Xo code.

```bash
./bin/metal serve <MODEL_DIR> 127.0.0.1:8089 exact 1 \
  --dflash2 <DFLASH2_DIR>
```

### B. Long Context (8K–64K) & Multi-Session Agent Serving
Switches KV cache to **NVFP4** (`22 MB/slot`, `3.6×` smaller than FP16) with elastic `4096`-token initial KV growth and 8-split FlashDecoding in DFlash 2's 2,048-token sliding window.
- Measured: **178.9 tok/s** (`1.60×`) at 4K context; **134.1–143.3 tok/s** (`1.32×–1.56×`) at 8K context.

```bash
XO_Q4_KV=nvfp4 XO_QWEN_POS=32768 \
  ./bin/metal serve <MODEL_DIR> 127.0.0.1:8089 exact 4 \
  --dflash2 <DFLASH2_DIR> \
  --slot-init-kv 4096 \
  --slot-swap-dir /tmp/q4-slot-swap
```

### C. Short-Context General English Prose (Base 35B)
Uses **Native MTP (`K=2`) + Suffix Speculation** (lower draft overhead than DFlash 2 on lower-predictability prose).
- Measured: **181.0 tok/s** (`1.55×`) on English; **173.7 tok/s** (`1.35×`) on Xo code.

```bash
XO_Q4_MTP=<MTP_SAFETENSORS> XO_Q4_MTP_K=2 \
  ./bin/metal serve <MODEL_DIR> 127.0.0.1:8089 exact 1
```
*(When pairing MTP with `XO_Q4_KV=nvfp4` on base 35B, `XO_Q4_MTP_K=3` slightly outperformed `K=2` on English at **159.2 tok/s** vs `155.4 tok/s`.)*

### D. Multi-Turn Coding Agents with Prefix Persistence
Pass a `kvdir` positional argument so `Q4Lm.snapshot()` / `load()` persist full `.q4ckpt` hybrid DeltaNet + PLE + KV states across restarts, while the in-GPU 8-entry `Q4CkptPool` (`~63.2 MB/entry`) handles `<0.5 ms` rewinds across `cache_control` marks without resetting to token 0:

```bash
XO_Q4_KV=nvfp4 XO_QWEN_POS=32768 \
  ./bin/metal serve <MODEL_DIR> 127.0.0.1:8089 exact 4 4096 ./kvcache \
  --dflash2 <DFLASH2_DIR> \
  --slot-init-kv 4096
```

---

## 2. Architecture of the Speculative & Cache Pipeline

1. **3-Tier Lossless Speculative Hierarchy (`Q4Lm.ahead`):**
   - **Tier 1 (`0 ms` draft):** `engine/chat/serve.xo` runs an `O(1)` LZ77 3-gram hash-chain `SuffixIndex`. Whenever `>= 2` consecutive suffix tokens match prior context or output, `Q4Lm.ahead` verifies up to 8 tokens directly via `step_verify` with zero drafter cost (ideal for code edits, JSON schemas, and repeated tool boilerplate).
   - **Tier 2 (RadixArk DFlash 2):** Parallel 8-token block-diffusion drafter (`1` anchor + `7` `<|MASK|>`), tapping target layers `[19, 23, 27, 31, 35]` via layers `[20, 24, 28, 32, 36]` HC-mixed inputs. Dense projections (`fc, q, k, v, o, gate, up, down`) are GPU-quantized on load from BF16 to 8-bit affine (`gs=64`) in `<5 ms`, halving weight bandwidth (`429 MB -> 215 MB`). Context windows `>= 256` automatically dispatch 8-split FlashDecoding (`df2_gqa_ring_split` + `merge`), and deferred target DeltaNet/PLE replay + tap commit + draft fuse into a single Metal command buffer (2 commits/round total).
   - **Tier 3 (Native MTP):** 1-layer native Qwen4 MTP sidecar (`qwen4_mtp.safetensors`) with bounded 32K sliding KV window and draft-vocab shortlisting.
2. **Elastic KV Pool & Disk Swap (`Q4Slot`):**
   - Slots allocate `--slot-init-kv` (default `4096`) tokens up front and grow on demand up to `XO_QWEN_POS`, with optional `--slot-swap-dir` SSD offloading via `xg_swap_out`/`xg_swap_in`.
3. **Hybrid Recurrent Checkpoint Pool (`Q4CkptPool`):**
   - Caches up to `XO_Q4_CKPT_POOL` (default `8`) exact DeltaNet + PLE + `hbuf` states keyed by an overflow-free 62-bit dual-lane prefix hash. Rewinding a conversation to an earlier `cache_control` mark or retry point restores recurrent state in `<0.5 ms` while reusing the slot's resident KV prefix.

---

## 3. Complete Flag & Environment Variable Reference

| Flag / Env Var | Default | Recommended | Notes & Empirical Impact |
| :--- | :--- | :--- | :--- |
| `XO_METAL_CONC` | `7` | `7` | Auto-barrier concurrent Metal 4 dispatch; overlaps target replay and drafter kernels inside one command buffer. |
| `XO_Q4_KV` | `fp16` | `fp16` (`<= 16K`, 1 slot) / `nvfp4` (`>= 16K` or multi-slot) | FP16 (`80 MB/slot`) is ~5–15% faster at short context; NVFP4 (`22 MB/slot`) cuts KV memory `3.6×` and scales cleanly to 4K–64K. |
| `XO_QWEN_POS` | `16384` | `16384`–`65536` | Max sequence length per slot. |
| `XO_QWEN_BATCH` | `512` | `512` | Prefill chunk size (rounded to multiple of 64). |
| `--dflash2 DIR` / `XO_Q4_DFLASH2` | off | `<DFLASH2_DIR>` | Enables RadixArk DFlash 2 block-diffusion drafter (best on coding, fine-tuned Xo, and long context). |
| `XO_Q4_DF2_SHORTLIST` | `65536` | `65536` | Base shortlist size (`+1024` dynamic context ring; `0` = full 248,320 vocab). `65536` preserves mid-range BPE code/English tokens (`21473`, `42029`, `45543`) that `16384` drops, while cutting `lm_head` work `3.7×`. |
| `XO_Q4_DF2_CUM_TH` | `0.25` | `0.25` | Cumulative path confidence threshold `prod(conf[0..i]) >= cum_th`. Cuts mean verify latency from `17.2 ms -> 9.5–10.4 ms` (`+35–55%` tok/s vs `0.0`). |
| `XO_Q4_DF2_PMIN` | `0.0` | `0.0` | Optional per-token confidence floor (superseded by `XO_Q4_DF2_CUM_TH=0.25`). |
| `XO_Q4_MTP` | auto-detect | `<MTP_FILE>` or `off` | Path to `qwen4_mtp.safetensors` (`0`/`off`/`none` disables). |
| `XO_Q4_MTP_K` | `2` | `2` (FP16) / `3` (NVFP4 English) | Draft steps per MTP round. |
| `--mtp-shortlist N` / `XO_Q4_MTP_SHORTLIST` | `16384` | `16384` | Base MTP draft shortlist (`+1024` context ring; `0` = full vocab). |
| `--mtp-window N` / `XO_Q4_MTP_WINDOW` | `32768` | `32768` | Bounded MTP KV sliding window (prevents unbounded KV growth at long context). |
| `XO_Q4_SUFFIX_SPEC` | `1` | `1` | Enables Tier-1 `0 ms` `SuffixIndex` speculation in `Q4Lm.ahead`. |
| `XO_Q4_CKPT_POOL` | `8` | `8` | Max LRU recurrent checkpoints (~63.2 MB each) in `Q4CkptPool` (`0` disables). |
| `--slot-init-kv N` / `XO_Q4_SLOT_INIT_KV` | `4096` | `4096` | Initial elastic KV allocation per slot (grows dynamically up to `XO_QWEN_POS`). |
| `--slot-swap-dir DIR` / `XO_Q4_SLOT_SWAP_DIR` | `""` | optional path | Enables SSD swap-out/swap-in for idle slots. |

---

## 4. Settings to Keep OFF on Apple M5 Ultra (Verified Negative Ablations)

Do **not** enable these unless benchmarking on different hardware:

| Flag | Default | Measured M5 Ultra Regression | Root Cause |
| :--- | :--- | :--- | :--- |
| `XO_Q4_DEDUP=1` | `0` (`false`) | Verify `20.52 ms` vs `17.03 ms` (`-20%` slower) | Variable expert fanout (`cnt = 1..8`) creates severe threadgroup tail stragglers; M5 Ultra's L2 cache already deduplicates repeated expert weights in `q4_moe_gu4_mv` / `q4_moe_down5_sh_mv` without routing overhead. |
| `XO_Q4_VERIFY_SHARED_KV=1` | `0` (`false`) | 4K NVFP4 verify `15.26 ms` vs `12.34 ms` (`-24%`); 8K NVFP4 `18.45 ms` vs `13.00 ms` (`-42%`) | Accumulating 8 verify tokens in registers (`144` float regs/thread) spills to local memory and cuts active threadgroups by `nb×`, under-utilizing M5 Ultra's cores. |
| `XO_Q4_DF2_CUM_TH=0.0` | `0.25` | `85.9–123.1 tok/s` vs `127.0–170.3 tok/s` | Always verifying all 8 tokens wastes `~7 ms/round` whenever the drafter itself has low confidence past token 2–3. |
| `XO_Q4_DF2_SHORTLIST=16384` | `65536` | Drops `xo_code` burst acceptance `8/8 -> 1/8` | Qwen4 BPE assigns common code/English tokens above 16,384 (e.g., `42029`, `21473`, `45543`). |

---

## 5. Summary of Measured M5 Ultra Throughput (`100%` Greedy Parity)

| Model | KV Mode | Context | Drafter | Plain | Spec | Speedup | Parity |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :---: |
| Base 35B | FP16 (`80 MB/slot`) | Short | DFlash 2 Q8 (`xo_code`) | 101.3 tok/s | **170.3 tok/s** | **1.68×** | 128/128 |
| Base 35B | FP16 (`96 MB/slot`) | Short | MTP `K=2` (`english`) | 116.6 tok/s | **181.0 tok/s** | **1.55×** | 128/128 |
| Base 35B | NVFP4 (`22 MB/slot`) | Short | DFlash 2 Q8 (`english`) | 103.4 tok/s | **149.7 tok/s** | **1.45×** | 128/128 |
| Fine-Tuned `p6-moe-unified` | FP16 (`80 MB/slot`) | Short | DFlash 2 Q8 (`xo_code`) | 104.1 tok/s | **181.1 tok/s** | **1.74×** | 128/128 |
| Fine-Tuned `p6-moe-unified` | FP16 (`96 MB/slot`) | Short | MTP `K=3` (`xo_code`) | 140.7 tok/s | **163.9 tok/s** | **1.16×** | 128/128 |
| Base 35B | NVFP4 (`22 MB/slot`) | **~4K** | DFlash 2 Q8 + 8-Split GQA (`english`) | 111.8 tok/s | **178.9 tok/s** | **1.60×** | 64/64 |
| Base 35B | NVFP4 (`22 MB/slot`) | **~8K** | DFlash 2 Q8 + 8-Split GQA (`english`) | 86.1 tok/s | **134.1 tok/s** | **1.56×** | 64/64 |

### Benchmark Commands
```bash
# DFlash 2 paired parity & throughput benchmark (English, Xo code, JSON)
./bin/metal q4-dflash2 <MODEL_DIR> <DFLASH2_DIR>

# Long-context NVFP4 DFlash 2 benchmark (~4K prompt)
XO_QWEN_POS=8192 XO_Q4_KV=nvfp4 XO_Q4_DF2_PAD_CTX=4096 XO_Q4_DF2_N=64 \
  ./bin/metal q4-dflash2 <MODEL_DIR> <DFLASH2_DIR>

# Native MTP paired parity & throughput benchmark (K=1..4)
./bin/metal q4mtp <MODEL_DIR> <MTP_SAFETENSORS>
```
