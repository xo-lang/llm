# Qwen4-35B-A3B: RadixArk DFlash 2, Basalt-Inspired Optimizations & Competitor Engine Upgrades

Date: 2026-12-09  
Hardware: Apple M5 Ultra (Metal 4, `XO_METAL_CONC=7`)  
Target models:
- `Qwen4-35B-A3B-MLX-4bit` (`21,443 MB` in-place: Q4/Q5 routed MoE experts, Q8 dense + embed + `lm_head`)
- `qwen4-35b-a3b-xo-p6-moe-unified-4bit` (fine-tuned Xo 0.58 MoE checkpoint)
Drafters:
- RadixArk `Qwen4-35B-A3B-Dflash2` (`753 MB` BF16 safetensors; dense projections GPU-quantized on load to 8-bit affine `gs=64` in `<5 ms`, saving `~230 MB` VRAM)
- Native `qwen4_mtp.safetensors` (`518 MB` Q4/Q5/Q8 MTP sidecar)

---

## 1. Summary of Changes Verified

### Basalt-Inspired Upgrades (All 4 Implemented & Verified)
1. **RadixArk DFlash 2 Block-Diffusion Drafter (`engine/metal/kernels/q4_dflash2.metal`, `engine/metal/q4_dflash2.xo`):**
   - Pure Xo + Metal 4 implementation of `DFlash2DraftModel`: 5 target taps `[19, 23, 27, 31, 35]` (captured at layers `[20, 24, 28, 32, 36]` HC-mixed block inputs) -> `fc` -> `hidden_norm` -> 5-layer FP16 sliding ring KV (`window=2048`, `cap=2112`) -> parallel 8-token block (`1` anchor + `7` `<|MASK|>`) with dynamic 2-tap group-16 causal pre/post convs -> 4-row/TG `lm_head` shortlist + top-16 log-softmax -> rank-256 bilinear Markov `candidate_selector`.
   - **Load-time GPU BF16 -> Q8 quantization (`df2_quantize_bf16_to_q8` + `df2_q8_mm_f32`):** cuts 5-layer + `fc` dense weight reads `2×` (`429 MB -> 215 MB`) and slashes short-context draft latency from `5.22 ms` to `~3.0 ms` (`1.74×`).
   - **8-Split FlashDecoding (`df2_gqa_ring_split` + `df2_gqa_ring_merge`):** splits the 2,048-token sliding window across 8 warps per `(token, head)` when `pos - min_pos >= 256`, slashing 4K–8K long-context draft latency from `7.72–8.18 ms` to `3.46–4.09 ms` (`2.22×`).
   - **Fused 2-Commit Round (`df2_replay_commit_draft`):** collapses deferred partial-accept target DeltaNet/PLE replay + DFlash 2 tap commit + block draft into ONE Metal command buffer so `XO_METAL_CONC=7` overlaps replay and draft.
   - **Cumulative Confidence Pruning (`XO_Q4_DF2_CUM_TH=0.25`):** dynamically trims low-probability suffix tokens before target verification, cutting mean verify latency from `17.2 ms` (`cum_th=0.0`) to `9.5–10.4 ms` while preserving `100%` bit-exact greedy parity.
2. **Draft-Vocabulary Shortlisting + 1,024 Dynamic Context Ring (`engine/metal/q4_mtp.xo`, `engine/metal/q4_dflash2.xo`):**
   - MTP (`--mtp-shortlist`, default `16,384 + 1,024`) and DFlash 2 (`XO_Q4_DF2_SHORTLIST`, default `65,536 + 1,024` after empirical check showed mid-range BPE code/English IDs like `21473`, `42029`, `45543` live above 16K).
3. **Token-ID-Level Qwen4 Protocol Parsing & Incremental Decode (`engine/chat/`):**
   - Segment-by-segment `qwen4_prompt_tokens_with_marks` (literal `<|im_end|>`, `<tool_call>`, `</think>` in user/tool text encoded plain), token-ID-level `qwen4_view_ids`, O(N) incremental decode, and O(1) 3-gram hash-chain `SuffixIndex`.
4. **Elastic KV Pool, Bounded 32K MTP Window & Disk Slot Swap (`engine/metal/qwen4.xo`, `engine/metal/q4lm.xo`, `engine/metal/xometal.m`):**
   - `--slot-init-kv` (default `4096`), `--mtp-window` (default `32768`), `--slot-swap-dir` + `xg_swap_out` / `xg_swap_in`.

### Competitor-Engine Upgrades (SGLang / oMLX / llama.cpp / vLLM / TurboQuant)
- **3-Tier Lossless Speculative Hierarchy in `Q4Lm.ahead`:**
  1. Tier 1 (`0 ms` draft): O(1) `SuffixIndex` n-gram match verification via `step_verify` when `>= 2` suffix guesses exist (`XO_Q4_SUFFIX_SPEC=1`).
  2. Tier 2: RadixArk DFlash 2 block-diffusion (`--dflash2 DIR` / `XO_Q4_DFLASH2`).
  3. Tier 3: Native MTP (`qwen4_mtp.safetensors`).
- **Multi-Checkpoint Hybrid DeltaNet/PLE Prefix Pool + `.q4ckpt` Snapshots (`engine/metal/q4_ckpt_pool.xo`, `engine/metal/q4lm.xo`):**
  - 8-entry LRU recurrent-state pool (`~63.2 MB/entry`) keyed by overflow-free 62-bit dual-lane prefix hash for `<0.5 ms` rewind across multiple `cache_control` marks, plus full `.q4ckpt` `snapshot()` / `load()` / `key()` SSD persistence (elastic-KV-aware).
- **Verify Kernels & TurboQuant Primitives (`engine/metal/kernels/q4_verify_fast.metal`):**
  - `q4_moe_gu4_dedup8`, `q4_moe_down5_dedup8_part`, `q4_flseg_verify_f16`, `q4_flseg_verify_f32_nvfp4`, `q4_fwht256_inplace`, `q4_lin8_argmax_chunk/reduce` (all GPU unit-tested).
  - Empirical M5 Ultra A/B ablation proved default `use_moe_dedup=false` (`17.0 ms` vs `20.5 ms` dedup8, L2 deduplicates without stragglers) and `use_verify_shared_kv=false` (`12.3–13.0 ms` vs `15.3–18.5 ms` at 4K–8K NVFP4 due to register pressure / reduced TG parallelism); both remain available as opt-in flags (`XO_Q4_DEDUP=1`, `XO_Q4_VERIFY_SHARED_KV=1`).

---

## 2. Live M5 Ultra Parity & Throughput Benchmarks

All speculative decode rows below verified **100% bit-exact greedy parity (`first_diff = -1`)** against plain sequential `Q4.step()`.

### A. Base `Qwen4-35B-A3B-MLX-4bit` — Short Context (`128` tokens generated)

| Mode | KV Cache | Prompt | Plain (tok/s) | Spec (tok/s) | Speedup | Parity | Accept / Mean Tok/Rnd | Draft / Verify (ms) |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: | :--- | :--- |
| **DFlash 2 Q8** (`65K+1K`, `cum_th=0.25`) | FP16 (`80 MB/slot`) | `english` | 100.61 | **129.28** | **1.28×** | **128/128** | 51.4% / 2.27 | 3.05 / 9.99 |
| **DFlash 2 Q8** (`65K+1K`, `cum_th=0.25`) | FP16 (`80 MB/slot`) | `xo_code` | 101.31 | **170.31** | **1.68×** | **128/128** | 68.3% / 2.86 | 3.06 / 10.39 |
| **DFlash 2 Q8** (`65K+1K`, `cum_th=0.25`) | FP16 (`80 MB/slot`) | `json_tool` | 102.69 | **126.96** | **1.24×** | **128/128** | 54.0% / 2.12 | 3.05 / 9.48 |
| **DFlash 2 Q8** (`65K+1K`, `cum_th=0.25`) | NVFP4 (`22 MB/slot`) | `english` | 103.36 | **149.74** | **1.45×** | **128/128** | 60.8% / 2.65 | 2.98 / 11.96 |
| **DFlash 2 Q8** (`65K+1K`, `cum_th=0.25`) | NVFP4 (`22 MB/slot`) | `xo_code` | 101.96 | **140.24** | **1.38×** | **128/128** | 55.6% / 2.42 | 3.02 / 11.98 |
| **DFlash 2 Q8** (`65K+1K`, `cum_th=0.25`) | NVFP4 (`22 MB/slot`) | `json_tool` | 106.61 | **131.10** | **1.23×** | **128/128** | 55.4% / 2.31 | 3.06 / 11.96 |
| **MTP** (`K=2`, `16.6K` shortlist) | FP16 (`96 MB/slot`) | `english` | 116.60 | **180.98** | **1.55×** | **128/128** | 71.2% / 2.42 | 2.86 / 9.06 |
| **MTP** (`K=2`, `16.6K` shortlist) | FP16 (`96 MB/slot`) | `xo_code` | 129.05 | **173.71** | **1.35×** | **128/128** | 67.3% / 2.33 | 3.09 / 9.00 |
| **MTP** (`K=3`, `16.6K` shortlist) | NVFP4 (`27 MB/slot`) | `english` | 112.94 | **159.19** | **1.41×** | **128/128** | 47.4% / 2.42 | 1.69 / 12.00 |
| **MTP** (`K=2`, `16.6K` shortlist) | NVFP4 (`27 MB/slot`) | `xo_code` | 134.94 | **153.57** | **1.14×** | **128/128** | 53.3% / 2.07 | 1.23 / 10.79 |

### B. Fine-Tuned `qwen4-35b-a3b-xo-p6-moe-unified-4bit` — FP16 KV (`128` tokens generated)

| Mode | Prompt | Plain (tok/s) | Spec (tok/s) | Speedup | Parity | Accept / Mean Tok/Rnd | Draft / Verify (ms) |
| :--- | :--- | ---: | ---: | ---: | :---: | :--- | :--- |
| **DFlash 2 Q8** (`65K+1K`, `cum_th=0.25`) | `english` | 94.27 | **140.42** | **1.49×** | **128/128** | 53.8% / 2.59 | 3.10 / 10.71 |
| **DFlash 2 Q8** (`65K+1K`, `cum_th=0.25`) | `xo_code` | 104.07 | **181.13** | **1.74×** | **128/128** | 60.1% / 3.34 | 3.10 / 12.26 |
| **DFlash 2 Q8** (`65K+1K`, `cum_th=0.25`) | `json_tool` | 97.61 | **122.06** | **1.25×** | **128/128** | 48.2% / 2.08 | 3.08 / 9.83 |
| **MTP** (`K=1` best on English) | `english` | 114.77 | **163.72** | **1.43×** | **128/128** | 75.0% / 1.75 | 1.54 / 8.07 |
| **MTP** (`K=3` best on Xo code) | `xo_code` | 140.71 | **163.87** | **1.16×** | **128/128** | 53.1% / 2.59 | 4.27 / 10.27 |

### C. Long-Context (`4K` & `8K` Prompts, NVFP4 KV `22 MB/slot`) — Split-K FlashDecoding DFlash 2 Ablation (`64` tokens generated)

| Context | Variant | Prompt | Plain (tok/s) | DFlash 2 (tok/s) | Speedup | Parity | Draft (ms) | Verify (ms) |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| **~4K** (`3,983–4,009`) | Single-pass GQA (before) | `english` | 118.85 | 152.59 | 1.28× | 64/64 | 7.72 | 12.34 |
| **~4K** (`3,983–4,009`) | **8-Split FlashDecoding (after)** | `english` | 111.76 | **178.88** | **1.60×** | **64/64** | **4.09** | 12.49 |
| **~4K** (`3,983–4,009`) | **8-Split FlashDecoding (after)** | `xo_code` | 94.87 | **133.58** | **1.41×** | **64/64** | **3.46** | 11.37 |
| **~4K** (`3,983–4,009`) | **8-Split FlashDecoding (after)** | `json_tool` | 102.22 | **163.60** | **1.60×** | **64/64** | **3.49** | 13.32 |
| **~8K** (`7,916–7,942`) | Single-pass GQA (before) | `english` | 94.20 | 110.31 | 1.17× | 64/64 | 8.17 | 13.00 |
| **~8K** (`7,916–7,942`) | **8-Split FlashDecoding (after)** | `english` | 86.14 | **134.05** | **1.56×** | **64/64** | **3.68** | 12.96 |
| **~8K** (`7,916–7,942`) | **8-Split FlashDecoding (after)** | `xo_code` | 87.34 | **128.33** | **1.47×** | **64/64** | **4.00** | 12.17 |
| **~8K** (`7,916–7,942`) | **8-Split FlashDecoding (after)** | `json_tool` | 108.84 | **143.28** | **1.32×** | **64/64** | **3.78** | 14.20 |

### D. Negative-Result Ablations Documented (Why Kept Opt-In)

| Optimization Tested | Setting | Result on M5 Ultra | Decision |
| :--- | :--- | :--- | :--- |
| `q4_moe_gu4_dedup8` + `q4_moe_down5_dedup8_part` | `XO_Q4_DEDUP=1` vs `0` | Verify `20.52 ms` vs `17.03 ms` (`20%` slower due to threadgroup imbalance; L2 already deduplicates shared experts) | Default `false` (opt-in `XO_Q4_DEDUP=1`) |
| `q4_flseg_verify_f32_nvfp4` | `XO_Q4_VERIFY_SHARED_KV=1` vs `0` at 4K/8K NVFP4 | Verify `15.26 ms` vs `12.34 ms` at 4K (`24%` slower); `18.45 ms` vs `13.00 ms` at 8K (`42%` slower; 144 regs/thread spilled + fewer TGs) | Default `false` (opt-in `XO_Q4_VERIFY_SHARED_KV=1`) |
| `q4_dflash2` `cum_th=0.0` (always verify full 8-tok block) | `XO_Q4_DF2_CUM_TH=0.0` vs `0.25` | `85.9–123.1 tok/s` (`verify=17.2 ms`) vs `127.0–170.3 tok/s` (`verify=9.5–10.4 ms`) | Default `cum_th=0.25` |
| `q4_dflash2` `shortlist=16384` vs `65536` | `XO_Q4_DF2_SHORTLIST` | `16K` dropped mid-range BPE tokens (`42029`, `21473`, `45543`), cutting `xo_code` round acceptance from `8/8` to `1/8`; `65K+1K` recovers full acceptance at `3.7×` less head work | Default `65536 + 1024` |

---

## 3. Verification Gates

- `XO_WARNINGS=all xo check ./engine/metal/... ./engine/chat/... ./agent/... ./train/... ./engine/vulkan/... ./serve/...`: `0` errors, `0` warnings
- `sh engine/metal/kcheck.sh ./bin/metal`: `12/12` Metal 4 kernel sources pass (`-std=metal4.0 -Wall`)
- Metal GPU unit tests (`dflash2`, `verify_fast`, `q4_`, `Q4`, `Basalt`, `GPU`, `xometal`, `fuse-lora`, `nvfp4`, `8-slot`, `spec tree`, `MTP`): `79/79` passed
- `engine/chat`, `agent`, `train`, `engine/vulkan`: all tests pass, `0` tracked `.py` files, `scripts/check_autodiff.sh` clean
