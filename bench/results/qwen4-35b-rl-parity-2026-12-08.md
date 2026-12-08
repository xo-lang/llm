# Qwen4-35B-A3B Rollout-vs-Trainer Logprob Parity (Zero-Mismatch RL Diagnostic)

- **Date:** 2026-12-08
- **Hardware:** Apple M5 Ultra (Metal 4 NAX TensorOps, `XO_METAL_CONC=7`)
- **Model:** `Qwen4-35B-A3B-MLX-4bit` (`21,443 MB` in-place GPU weights, `vocab=248,320`, `40` layers: 30 Gated DeltaNet + 10 QSA Attention + Layer-1 PLE + 4-stream GatedResidual HC + 256-expert Top-8 MoE)
- **Diagnostic CLI:** `bin/metal q4-rl-parity <MODEL_DIR>` (and `XO_Q4_RL_DIAG=1 bin/metal q4-rl-parity <MODEL_DIR>` for per-position & 40-layer sub-block X-ray)

## 1. Root Cause Found & Fixed

Initial layer-by-layer diagnostics (`XO_Q4_RL_DIAG=1`, `T=16`, `pos=0`) comparing `Q4.step()` against `Q4TrainModel` (`encode_body_fwd` + `lm_head`) revealed a major avoidable precision bug in the RL trainer forward pass:

1. **Layer 0 attention/DeltaNet matched to machine epsilon (`d_attn = 9.83e-7`)**, proving embeddings, 4-stream HC, DeltaNet `conv1d`, `qk_l2`, recurrent state updates, `gnorm_sig`, and Q8 linear projections were mathematically exact.
2. **Router logits jumped 3,400× (`d_rsc = 3.39e-3`)** because `fwd_linear_bf16` (`engine/metal/kernels/train_fwd.metal`) set `reduced_precision_allow = true` on `matmul2d(float, bfloat)`, truncating FP32 activations down to 7-bit BF16 before multiplying with the 256-expert router weights.
3. **MoE experts jumped 358× (`d_h = 3.52e-4` at L0, compounding to `1.086` at L39 with a Top-8 expert flip `7/8`)** because `fwd_q4_moe_gu_q4` and `fwd_q4_moe_down_q5` (`engine/metal/kernels/train_q4.metal`) staged both activations and dequantized 4-bit/5-bit expert weights in 7-bit `bfloat` inside threadgroup memory.

### Fix Applied
- **`fwd_linear_bf16` (`engine/metal/kernels/train_fwd.metal`):** Stages BF16 weights to `threadgroup float[64*64]` and executes exact FP32 `matmul2d(64, 64, 64, reduced_precision=false)`.
- **`fwd_q4_moe_gu_q4` & `fwd_q4_moe_down_q5` (`engine/metal/kernels/train_q4.metal`):** Upgraded from `64×64×64` BF16 staging (`16 KB`) to exact FP32 `32×64×32` `matmul2d` staging (`12 KB` shared union — lower shared memory, higher occupancy, less M-tile zero-padding for typical `T=512..1024` per-expert token counts `cnt ≈ 16..32`, and zero 7-bit BF16 truncation).

### Before vs After Impact (T=16 Layer-by-Layer X-Ray)

| Metric (`rollout(step)` vs `trainer`) | Before (BF16 Router + BF16 MoE) | After (Exact FP32 Router + FP32 MoE) | Improvement |
| --- | ---: | ---: | ---: |
| `L0` router `max_abs_diff` (`d_rsc`) | `3.39e-3` | `1.24e-5` | **273× lower** |
| `L0` hidden `max_abs_diff` (`d_h`) | `3.52e-4` | `1.19e-6` | **295× lower** |
| `L39` hidden `max_abs_diff` (`d_h`) | `1.0861` (`exp=7/8`) | `1.69e-3` (`exp=8/8`) | **642× lower** |
| `pos=0` `max_logit_diff` | `0.5679` | `0.00041` | **1,383× lower** |
| `T=16` `max_logit_diff` | `11.6723` | `0.3235` | **36.1× lower** |
| `T=16` `max_abs_logp` | `2.6809` | `0.1235` | **21.7× lower** |
| `T=16` top-1 argmax agreement | `12/16 (75.0%)` | **`16/16 (100.0%)`** | **+25.0 pp** |

## 2. Full 512- and 1024-Token Sequence Parity (Post-Fix)

Evaluated on identical 512- and 1024-token English prose and Xo 0.58 code sequences (`vocab = 248,320`, `max_pos = 2048`, full causal attention `idx_budget = max_pos`). Full-vocab KL `KL(P_rollout || P_trainer)` is computed exactly across all `248,320` vocabulary entries at 16 evenly spaced token positions (8 in the completion half for batched `B=4` decode).

### Trainer `bf16_ckpt=false` vs `bf16_ckpt=true` (Exact Bit-for-Bit Identity)

| Sequence | Tokens | `max_abs_logp` | `mean_abs_logp` | `p99_abs_logp` | Top-1 Agreement | Schulman KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `english_512` | 512 | `0.0` | `0.0` | `0.0` | `512/512 (100.0%)` | `0.0` |
| `xo_code_512` | 512 | `0.0` | `0.0` | `0.0` | `512/512 (100.0%)` | `0.0` |
| `english_1024` | 1024 | `0.0` | `0.0` | `0.0` | `1024/1024 (100.0%)` | `0.0` |
| `xo_code_1024` | 1024 | `0.0` | `0.0` | `0.0` | `1024/1024 (100.0%)` | `0.0` |

> Why `0.0`: `--bf16-ckpt 1` casts stored layer-input checkpoints `h_ckpt[l+1]` to BF16 for backward recomputation while keeping the active forward ping-pong buffers (`s_h_cur` / `s_tmp_hc`) in FP32, so `ref_logp` and `old_logp` forward passes are bit-for-bit identical.

### `rollout(step)` vs `trainer(ref_logp)` (Before vs After Fix)

| Sequence | T | `max_abs_logp` (before -> after) | `mean_abs_logp` (before -> after) | `p99_abs_logp` (before -> after) | Top-1 Agreement (before -> after) | Schulman KL (before -> after) | Exact 248K Vocab KL mean (max) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `english_512` | 512 | `7.32` -> **`3.70`** | `0.248` -> **`0.117`** | `3.31` -> **`2.04`** | `92.58%` -> **`97.07%`** (`497/512`) | `0.670` -> **`0.170`** | `0.0107` (`0.1468`) |
| `xo_code_512` | 512 | `2.46` -> **`1.40`** | `0.171` -> **`0.067`** | `1.45` -> **`0.68`** | `91.21%` -> **`96.68%`** (`495/512`) | `0.070` -> **`0.0121`** | `0.0062` (`0.0691`) |
| `english_1024` | 1024 | `9.10` -> **`7.21`** | `0.301` -> **`0.195`** | `4.80` -> **`3.59`** | `93.36%` -> **`95.90%`** (`982/1024`) | `6.000` -> **`1.634`** | `0.1470` (`1.3043`) |
| `xo_code_1024` | 1024 | `2.46` -> **`1.40`** | `0.125` -> **`0.065`** | `0.98` -> **`0.58`** | `94.34%` -> **`97.17%`** (`995/1024`) | `0.041` -> **`0.0099`** | `0.0065` (`0.0405`) |

### Continuous-Batching Rollout (`B=4` with 4 Distinct Sequence Lengths)

Comparing completion tokens (`p_len..T`) from two `B=4` rollout modes:
- **`rollout(step+B4)`**: FP32-state prompt (`Q4.step`) + continuous-batched `Q4.step_many(B=4)` — isolates pure `B=4` batch invariance.
- **`rollout(pf+B4)`**: FP16 TensorOps prompt prefill (`Q4.run_many`) + continuous-batched `Q4.step_many(B=4)` — mirrors production `bin/metal serve ... fast 4`.

| Sequence | Comparison | T | `max_abs_logp` | `mean_abs_logp` | `p99_abs_logp` | Top-1 Agreement | Schulman KL | Exact 248K Vocab KL mean (max) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `english_512` | `step+B4` vs `step` | 256 | `3.026` | `0.094` | `1.591` | `249/256 (97.27%)` | `0.0425` | — |
| `english_512` | `step+B4` vs `trainer` | 256 | `4.331` | `0.187` | `2.223` | `246/256 (96.09%)` | `0.3288` | `0.0198` (`0.1476`) |
| `english_512` | `pf+B4` vs `step` | 256 | `6.237` | `0.181` | `2.766` | `250/256 (97.66%)` | `2.2734` | — |
| `english_512` | `pf+B4` vs `trainer` | 256 | `8.881` | `0.235` | `2.963` | `245/256 (95.70%)` | `28.488` | `0.0190` (`0.1464`) |
| `xo_code_512` | `step+B4` vs `step` | 256 | `0.615` | `0.020` | `0.213` | `250/256 (97.66%)` | `0.0021` | — |
| `xo_code_512` | `step+B4` vs `trainer` | 256 | `1.110` | `0.102` | `0.795` | `243/256 (94.92%)` | `0.0197` | `0.0109` (`0.0685`) |
| `xo_code_512` | `pf+B4` vs `step` | 256 | `1.378` | `0.145` | `1.233` | `239/256 (93.36%)` | `0.0459` | — |
| `xo_code_512` | `pf+B4` vs `trainer` | 256 | `1.827` | `0.144` | `1.269` | `243/256 (94.92%)` | `0.0410` | `0.0108` (`0.0531`) |
| `english_1024` | `step+B4` vs `step` | 512 | `3.294` | `0.064` | `1.326` | `506/512 (98.83%)` | `0.0560` | — |
| `english_1024` | `step+B4` vs `trainer` | 512 | `8.115` | `0.284` | `4.675` | `487/512 (95.12%)` | `8.1353` | `0.1200` (`0.9024`) |
| `english_1024` | `pf+B4` vs `step` | 512 | `5.561` | `0.271` | `4.391` | `482/512 (94.14%)` | `1.3854` | — |
| `english_1024` | `pf+B4` vs `trainer` | 512 | `6.767` | `0.263` | `4.450` | `487/512 (95.12%)` | `1.7511` | `0.1084` (`0.5417`) |
| `xo_code_1024` | `step+B4` vs `step` | 512 | `0.240` | `0.023` | `0.197` | **`508/512 (99.22%)`** | **`0.0011`** | — |
| `xo_code_1024` | `step+B4` vs `trainer` | 512 | `0.754` | `0.066` | `0.510` | **`500/512 (97.66%)`** | **`0.0086`** | **`0.0039` (`0.0114`)** |
| `xo_code_1024` | `pf+B4` vs `step` | 512 | `1.057` | `0.072` | `0.542` | `502/512 (98.05%)` | `0.0104` | — |
| `xo_code_1024` | `pf+B4` vs `trainer` | 512 | `1.042` | `0.061` | `0.433` | `498/512 (97.27%)` | `0.0083` | `0.0054` (`0.0161`) |

## 3. Attribution of Residual Variance & GRPO Training Guidance

1. **Why residual variance remains (`~1e-5` per attention layer -> rare MoE Top-8 flips over 512–1024 steps):**
   - Layers `L0–L2` (DeltaNet + PLE + MoE) match to **`1.2e-6`–`3.2e-6`**.
   - At `L3` (first QSA full-attention layer), `d_attn` steps from `3.2e-6` to `3.7e-5` due to intentional **FP16 KV cache (`k16`/`v16`) + FP16 `qh` FlashAttention (`q35flseg`)** in inference vs FP32 `fwd_attn` in the trainer.
   - Across 256-expert Top-8 MoE routing and 30 recurrent DeltaNet states over 512–1024 tokens, occasional razor-thin router margin flips occur (more visibly on high-entropy English prose than structured Xo 0.58 code, where `xo_code_1024` holds **`97.2%`–`99.2%` top-1 agreement** and **`0.0039–0.0065` exact 248K-vocab KL**).
2. **RL / GRPO Recommendation:**
   - Recomputing both `old_logp` and `ref_logp` inside `Q4TrainModel` (`cmd_train_q4_grpo`) guarantees **`0.0` trainer-vs-trainer mismatch** (including with `--bf16-ckpt 1`).
   - With the FP32 router + FP32 MoE fix in place, even off-policy rollout-vs-trainer divergence on 1024-token Xo 0.58 trajectories is reduced by **2–6×** (`mean |Δlogp| = 0.065`, `vocab_kl = 0.0065`, `schulman_kl = 0.0099`), keeping importance sampling ratios tightly centered around `1.0`.

## 4. Reproduce

```bash
xo build -o ./bin/metal ./engine/metal
./bin/metal q4-rl-parity <MODEL_DIR>
XO_Q4_RL_DIAG=1 ./bin/metal q4-rl-parity <MODEL_DIR>
```
