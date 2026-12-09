# Qwen4-35B-A3B Pure-Xo Native Metal Fast-SFT (`--fast-sft 1`) Speedup Receipt (2026-12-08)

- **Hardware:** Apple Silicon M5 Ultra (unified memory, Metal 4 NAX)
- **Model:** `Qwen4-35B-A3B-MLX-4bit` (`21,443 MB` in-place mmap, 40 layers = 30 Gated DeltaNet + 10 QSA attention, 256 MoE experts, `r=32`, `alpha=64.0`, 252 LoRA adapters = **504 tensors**, **`38,797,312` trainable params**)
- **Baseline:** `origin/main` (`095e1d7`) and `mlx==0.32.5` (`qwen4-35b-train-vs-mlx-lm-2026-12-08.md`: `~760 ms/step` at `T=512`, `2,982 ms/step` at `T=2048`)
- **Flag Scope:** `--fast-sft 1` is opt-in on `train-q4-lora` ONLY (defaults to `false`). `train-q4-grpo` and `q4-rl-parity` never expose `--fast-sft` and always run exact FP32 forward math.
- **Files Changed (5 source/test files + this receipt):**
  - `engine/metal/kernels/train_q4.metal`
  - `engine/metal/train_q4_ops.xo`
  - `engine/metal/train_q4.xo`
  - `engine/metal/train_q4_ops_test.xo`
  - `engine/metal/train_q4_test.xo`

---

## 1. Headline Warm SFT Speedup vs. Baseline & `mlx==0.32.5`

All runs use `--bf16-ckpt 1 --grad-accum 1 --rank 32 --alpha 64` on `xo058_cpt_clean.jsonl`:

| Metric | `origin/main` (`095e1d7`) | This Branch `--fast-sft 0` (Exact FP32) | This Branch `--fast-sft 1` (Opt-in Fast SFT) | `mlx==0.32.5` BF16 Reference | Speedup (`--fast-sft 1` vs. `095e1d7` / vs. MLX) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`T=512` warm step (`dt`)** | `1,245 ms` *(R3 warm)* | **`1,125 ms`** *(warm step 5)* | **`725–740 ms`** *(`725 ms` prof; `735, 740, 735 ms` unprof)* | `~760 ms` *(R2/R3: `759–763 ms`)* | **`1.69×` vs. `095e1d7` / `1.04×` faster than MLX** |
| **`T=512` GPU kernel sum (`--prof 1`)** | `1,425.3 ms` | **`1,197.6 ms`** | **`795.3 ms`** | — | **`1.79×` (`-630.0 ms`, `-44.2%`)** |
| **`T=2048` warm step (`dt`)** | `3,861 ms` *(R3 warm)* | **`4,117 ms`** *(warm step 6)* | **`2,359–2,394 ms`** *(`2,359 ms` unprof; `2,394 ms` prof)* | `2,982 ms` *(R3 median)* | **`1.64×` vs. `095e1d7` / `1.26×` faster than MLX** |
| **`T=2048` GPU kernel sum (`--prof 1`)** | `4,259.8 ms` | — | **`2,445.5 ms`** | — | **`1.74×` (`-1,814.2 ms`, `-42.6%`)** |
| **Wired GPU RAM (`T=512` / `T=2048`)** | `~22.5–23.4 GB` | `~21.7 GB` | **`21.7 GB` / `25.3 GB`** | `34.1–36.2 GB` MLX peak (`38.8–44.5 GB` footprint) | **`~1.5–1.8×` lower memory than MLX** |

> Note: Because `XO_METAL_CONC=7` overlaps independent Metal kernels across queues, warm uncontended wall step time (`dt = 725–740 ms` at `T=512`, `dt = 2,359–2,394 ms` at `T=2048`) is slightly shorter than the summed per-kernel duration (`all = 795.3 ms` / `2,445.5 ms`).

---

## 2. Per-Kernel GPU Profile Breakdown (`--prof 1`)

### `T=512` (`--bf16-ckpt 1 --grad-accum 1 --rank 32 --alpha 64`)

| Kernel / Family | Baseline `095e1d7` (`ms`) | `--fast-sft 0` (`ms`) | `--fast-sft 1` (`ms`) | Notes |
| --- | ---: | ---: | ---: | --- |
| **Total GPU kernel sum (`all`)** | **`1,425.3`** | **`1,197.6`** | **`795.3`** | **`-630.0 ms` (`-44.2%`)** |
| `fwd_linear_q8*` (Q8 forward) | `348.9` | `310.8` | **`138.6`** | `f16` (`66.7`) + `m128` (`64.4`) + `n32` (`6.7`) + `n1` (`0.8`); M-first L2/SLC tile order |
| `fwd_q4_moe_gu_q4*` (MoE Gate+Up) | `319.4` | `297.8` | **`108.1`** | Stacked `[G_32; U_32]` FP16 NAX + `BM=32` (`_m32`), zero global readback |
| `bwd_gated_deltanet*` (DeltaNet bwd) | `122.6` | **`45.9`** | **`45.9`** | 8-SG (256-thread) SMEM chunk cache + 8-way SMEM atomic reduction (**`2.67×`**) |
| `fwd_gated_deltanet*` (DeltaNet fwd) | `42.5` | **`25.4`** | **`25.8`** | 8-SG (256-thread) 8-step SMEM cache for `kn/qn/v/y/g/beta` (**`1.65×`**, exact FP32) |
| `bwd_q8_dx*` (Q8 backward) | `77.4` | **`72.9`** | **`76.2`** | M-first `m128` (`48.5`) + `64x64` (`26.7`) + `k32` (`0.6`) + `k1` (`0.3`) |
| `fwd_q4_moe_down_q5*` (MoE Down) | `70.3` | `62.8` | **`49.7`** | FP16 NAX + `BM=32` (`_m32`) |
| `bwd_q4_moe_gu_q4` + `down_q5` | `113.6` | `115.0` | **`114.1`** | `BM=64` (avoids Zipfian straggler 2-pass penalty) + `[dg_32\|du_32]` |
| Attention fwd + bwd (`dq` + `dkv`) | `41.4` | `39.1` | **`18.3`** | GQA-shared NAX FlashAttention (`5.9 + 4.8 + 7.6`), `lse_v` cached, `split_t=8` (**`2.26×`**) |
| `vec_zero` + `vec_zero_4` + `vec_add_inplace` | `24.3` | **`0.3`** | **`0.3`** | Eliminated redundant clears/adds via `bwd_q4_grms_add`, `fwd_q4_inject_add`, `fwd_q4_sum_inject`, `fwd_q4_ple_res_add`, in-kernel `dlogits` zeroing, `vec_zero_4` |

### `T=2048` (`--bf16-ckpt 1 --grad-accum 1 --rank 32 --alpha 64`)

| Kernel / Family | Baseline `095e1d7` (`ms`) | `--fast-sft 1` (`ms`) | Speedup |
| --- | ---: | ---: | ---: |
| **Total GPU kernel sum (`all`)** | **`4,259.8`** | **`2,445.5`** | **`1.74×` (`-1,814.2 ms`, `-42.6%`)** |
| `fwd_linear_q8*` (Q8 forward) | `823.9` | **`351.1`** | **`2.35×`** (`m128` `227.9` + `64x64` `111.0` + `n32` `10.7` + `n1` `1.5`) |
| `fwd_q4_moe_gu_q4*` (MoE Gate+Up) | `799.3` | **`363.9`** | **`2.20×`** |
| `bwd_gated_deltanet*` (DeltaNet bwd) | `447.5` | **`170.4`** | **`2.63×`** |
| `fwd_gated_deltanet*` (DeltaNet fwd) | `152.3` | **`98.6`** | **`1.54×`** |
| Attention fwd + bwd (`dq` + `dkv`) | `439.8` | **`161.3`** | **`2.73×`** (`49.3 + 46.7 + 65.2`) |
| `vec_zero` + `vec_zero_4` + `vec_add_inplace` | `298.1` | **`0.8`** | **`367×`** |
| `bwd_q8_dx*` (Q8 backward) | `198.4` | **`201.0`** | `0.99×` (`m128` `165.2` + `64x64` `33.1` + `k32` `1.3` + `k1` `1.4`) |
| `fwd_q4_moe_down_q5_f16` | `157.7` | **`160.6`** | `0.98×` |
| `bwd_q4_moe_gu_q4` + `down_q5` | `289.9` | **`320.3`** | `0.91×` |

---

## 3. 5-Step SFT Loss Convergence (`--fast-sft 1` vs. `--fast-sft 0`, 0 NaN/Inf)

### `T=512` (Steps 1–5)

| Step | `--fast-sft 0` (Exact FP32) | `--fast-sft 1` (Fast SFT) | `|Δloss|` |
| ---: | ---: | ---: | ---: |
| 1 | `0.9167` | `0.9291` | `0.0124` |
| 2 | `1.7581` | `1.7586` | `0.0005` |
| 3 | `2.7513` | `2.7622` | `0.0109` |
| 4 | `2.5585` | `2.5546` | `0.0039` |
| 5 | `0.8186` | `0.8122` | `0.0064` |

### `T=2048` (Steps 1–5)

| Step | `--fast-sft 0` (Exact FP32) | `--fast-sft 1` (Fast SFT) | `|Δloss|` |
| ---: | ---: | ---: | ---: |
| 1 | `0.5589` | `0.5618` | `0.0029` |
| 2 | `1.4806` | `1.4795` | `0.0011` |
| 3 | `1.5290` | `1.5281` | `0.0009` |
| 4 | `1.7084` | `1.7057` | `0.0027` |
| 5 | `0.3749` | `0.3708` | `0.0041` |

Max `|Δloss|` across all steps is `0.0124` (`T=512`) and `0.0041` (`T=2048`), well within `0.02`, with `0` NaN/Inf across all steps and gradients.

---

## 4. Exact FP32 RL Parity (`bin/metal q4-rl-parity`)

Verified on `Qwen4-35B-A3B-MLX-4bit` (`--fast-sft` is never enabled on RL paths; `fwd_gated_deltanet_128` preserves exact FP32 recurrence):

| Sequence | Comparison | Top-1 Agreement | `schulman_kl` | Gate (`>=97.5%`, `<=0.015`) |
| --- | --- | ---: | ---: | --- |
| `xo_code_1024` (`T=1024`) | `rollout(step)` vs. `trainer(ref_logp)` | **`1002/1024 (97.8516%)`** | **`0.012201`** | **PASS** *(baseline `97.754%` / `0.013718`)* |
| `xo_code_1024` (`T=512`) | `rollout(step+B4)` vs. `trainer(ref_logp)` | `503/512 (98.2422%)` | `0.007358` | **PASS** |
| `xo_code_1024` (`T=512`) | `rollout(pf+B4)` vs. `trainer(ref_logp)` | `502/512 (98.0469%)` | `0.009472` | **PASS** |
| All 4 sequences (`english_512`, `xo_code_512`, `english_1024`, `xo_code_1024`) | `trainer(f32_ckpt)` vs. `trainer(bf16_ckpt)` | **`100.0%` (`0.0` diff)** | **`0.0`** | **PASS** |

---

## 5. Verification Gates

All gates executed after the final code edit:

- `XO_WARNINGS=all "$XO" check ./...`: **`12 module(s), 0 error(s), 0 warning(s)`**
- `sh engine/metal/kcheck.sh ./bin/metal`: **`KCHECK.SH PASS: 10 sources`**
- `sh scripts/check_autodiff.sh`: **`ok check_autodiff: 14 Metal + 9 GLSL derived kernels match`**
- `MLX_DIR=/opt/homebrew ./scripts/check.sh "$XO"`: **PASS** (all C libraries, binaries, tests, workspace check, autodiff drift check)
- Real-GPU Metal tests (`engine/metal`):
  - `xo test --real -v -run "train_q4" .`: **`1 passed, 0 failed, 0 skipped`**
  - `xo test --real -v -run "GPU" .`: **`39 passed, 0 failed, 0 skipped`** (includes `<1e-3` FD tests for `bwd_gated_deltanet_128` and NAX GQA FlashAttention `f32`/`f16`, bit-exact `fwd_gated_deltanet_128` parity, Q8 `f16`/`m128`/`n32`/`n1`/`k32`/`k1` parity, MoE FP16/`_m32` & adjoint checks, fused residual/grms/zero checks, and 2-layer `fast_sft` default/parity test)
  - `xo test --real -v -run "AUDIT" .`: **`6 passed, 0 failed, 0 skipped`**
