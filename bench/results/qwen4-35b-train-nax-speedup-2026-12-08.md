# Qwen4-35B-A3B Q4/Q8 Metal 4 NAX Kernel Optimization Receipt (2026-12-08)

- **Branch**: `perf/train-q4-nax-speedup` (base: `origin/main` `a974229`)
- **Modified kernel file**: `engine/metal/kernels/train_q4.metal`
- **Hardware**: Apple M5 Ultra
- **Model**: `../llm/training/work/models/Qwen4-35B-A3B-MLX-4bit` (`40 layers`, `vocab=248320`, `252` 2D LoRA adapters, `rank=32`, `alpha=64`)
- **Dataset**: `../llm/training/work/data/xo058_cpt_clean.jsonl` (`3224 train`, `--max-len 2048 --bf16-ckpt 1 --grad-accum 1 --steps 3 --prof 1`)

## Summary of Kernel Changes

Targeted optimization of the 4 largest Q4/Q8 NAX GEMM kernels in `engine/metal/kernels/train_q4.metal` while preserving exact RL logit parity (`schulman_kl <= 0.015`, `top1 >= 96.5%`, zero NaN/Inf) and MoE router FP32 accuracy (`fwd_linear_bf16` untouched):

1. **`bwd_q8_dx`** (`dy @ W_q8`, backward-only):
   - Switched weight tile staging from FP32 `64x64` (`16 KB`) to FP16 `threadgroup half wt[64 * 64]` (`8 KB`) with `matmul2d_descriptor(64, 64, 64, false, false, true, ...)` (`reduced_precision_allow=true`).
   - Replaced `q = 0..7` scalar word loads with 2-rep coalesced 128-bit `uint4` loads (`packed_half4`), doubling occupancy and cutting register/SMEM pressure.
2. **`fwd_linear_q8`** (`x @ W_q8^T`, forward):
   - Kept exact FP32 `64x64x64` `threadgroup float wt[64 * 64]` (`reduced_precision_allow=false`) after ablations proved both FP16 variants fail Q8 adjoint tests and violate the RL parity gate.
   - Replaced `q = 0..7` scalar word loads with 2-rep coalesced 128-bit `uint4` loads (`packed_float4`) with tail guards.
3. **`fwd_q4_moe_gu_q4`** (Expert-grouped Q4 Gate + Up + SwiGLU forward):
   - Kept exact `32x64x32` (`12 KB` union, `reduced_precision_allow=false`, `g_reg[16]` register caching) after ablations showed FP16 `A`/`B` staging exceeds the `schulman_kl <= 0.015` gate (`0.01565`).
   - Eliminated uncoalesced `lid * 2u + q` striding via 128-thread `packed_uint2` coalesced loads (`tq_load_moe_q4_b32`) and hoisted `bf16` scale/bias decodes across consecutive `k0 += 64` sub-tiles.
4. **`fwd_q4_moe_down_q5`** (Expert-grouped Q5 Down forward):
   - Upgraded from `32x64x32` FP32 to `64x64x64` `half`-staged (`threadgroup half a[64*64], b[64*64]`, `16 KB` union, `float` output accumulation with `reduced_precision_allow=false`) using coalesced thread indexing and `tq_unpack5_8_h` (sharing `tq_unpack5_8_vec` with `tq_unpack5_8_f32`).

## Before vs After: Qwen4-35B `train-q4-lora` Step 3 Profile (`--max-len 2048 --prof 1`)

| Kernel / Metric | Baseline (`a974229`) | After (`perf/train-q4-nax-speedup`) | Delta | Speedup |
|---|---:|---:|---:|---:|
| `fwd_linear_q8` (1030 calls) | 971,054 us | 869,290 us | -101,764 us (-10.5%) | **1.12x** |
| `fwd_q4_moe_gu_q4` (80 calls) | 947,932 us | 865,855 us | -82,077 us (-8.7%) | **1.09x** |
| `bwd_q8_dx` (516 calls) | 501,048 us | 202,485 us | -298,563 us (-59.6%) | **2.47x** |
| `fwd_q4_moe_down_q5` (80 calls) | 246,615 us | 167,781 us | -78,834 us (-32.0%) | **1.47x** |
| **4 target kernels sum** | **2,666,649 us** | **2,105,411 us** | **-561,238 us (-21.0%)** | **1.27x** |
| **All GPU kernels (`all`)** | **5,211,771 us** | **4,615,439 us** | **-596,332 us (-11.4%)** | **1.13x** |
| Step 3 loss / gnorm | 1.5334 / 0.571 | 1.5315 / 0.552 | — | — |

## Before vs After: `bin/metal train-bench 3` (`T=2048` Steady-State GPU Median us)

Shape config: `dense=[T, 2048]<->[T, 4096]`, `moe E=64, K=8, H=2048, I=512`.

| Kernel (`T=2048`) | Baseline (`a974229`) | Final | Speedup |
|---|---:|---:|---:|
| `fwd_linear_q8` | 1756 us | 1579 us *(1527–1529 us pre-refactor/warm)* | **1.11x** *(1.15x)* |
| `bwd_q8_dx` | 1757 us | 610 us | **2.88x** |
| `fwd_q4_moe_gu_q4` | 4526 us | 4157 us *(4129–4153 us warm)* | **1.09x** |
| `fwd_q4_moe_down_q5` | 1957 us | 1227 us | **1.59x** |

*(Note: in isolated `train-bench 3` runs, `T=512` runs before full GPU clock boost; in warmed runs with identical Q8/Q5 kernels, `T=512` improved from `740 / 770 / 668 us` to `414 / 167 / 291 us` for `fwd_linear_q8`, `bwd_q8_dx`, and `fwd_q4_moe_down_q5`, and cold raw `T=512` for `bwd_q8_dx` was `366 us` vs `770 us`.)*

## Precision & Tile Ablations (`q4-rl-parity` + FD Parity)

Hard gates on `xo_code_1024`: **`rollout(step) vs trainer(ref_logp)` top-1 >= 96.5%, `schulman_kl` <= 0.015, zero NaN/Inf**.

| Configuration Tested | FD / Audit Tests | `T=2048` Bench (`gu`/`down`/`q8f`/`q8b`) | `xo_code_1024` `rollout(step)` Top-1 | `xo_code_1024` `schulman_kl` | Verdict |
|---|---|---|---|---|---|
| Baseline (`a974229`, all FP32) | PASS | 4526 / 1957 / 1756 / 1757 us | 995/1024 (97.168%) | 0.009917 | Baseline |
| `bwd_q8_dx` = `bfloat` 64x64x64 `uint4` | **FAIL** `train_audit_test.xo:80` | — / — / — / 615 us | — | — | Rejected (`bfloat` accuracy loss) |
| `fwd_linear_q8` = `half` 64x64x64 (`rp=true`) | **FAIL** `train_q4_ops_test.xo:259` | — / — / 552 / — us | 94.73% | 0.0297 | Rejected |
| `fwd_linear_q8` = `half` 64x64x64 (`rp=false`) | **FAIL** `train_q4_ops_test.xo:259` | — / — / 918 / — us | 96.19% | 0.0234 | Rejected |
| `gu` = `half` 32x64x64, `down` = `half` 32x64x64 | PASS (`AUDIT\|Q8\|MoE`) | 2776 / 1189 / — / — us | 990/1024 (96.680%) | 0.01565 | Rejected (`kl` > 0.015) |
| `gu` = `half` 32x64x64, `down` = `FP32` | PASS (`AUDIT\|Q8\|MoE`) | — | 96.289% | 0.0214 | Rejected |
| `gu` = `half` 64x64x64 (`rp=true`), `down` = `half` 64x64x64 | PASS (`AUDIT\|Q8\|MoE`) | 2293 / 1233 / — / — us | 96.68% | 0.01565 | Rejected (`kl` 0.00065 over gate) |
| `gu` = `half` 64x64x64 (`rp=false`), `down` = `half` 64x64x64 | PASS (`AUDIT\|Q8\|MoE`) | 2265 / 1249 / 1530 / 606 us | 990/1024 (96.680%) | 0.015651 | Rejected (`kl` 0.00065 over gate) |
| `gu` = `FP32` 32x64x64 (`24 KB` smem), `down` = `half` 64x64x64 | PASS (`AUDIT\|Q8\|MoE`) | 4565 / 1239 / 1529 / 604 us | 1001/1024 (97.754%) | 0.013718 | Slower `gu` (`24 KB` occupancy loss) |
| **Final (`gu` = `FP32` 32x64x32 `packed_uint2` + `g_reg`, `down` = `half` 64x64x64, `fwd_q8` = `FP32` `uint4`, `bwd_q8_dx` = `half` `uint4`)** | **ALL 41 TRAIN/AUDIT PASS** | **4157 / 1227 / 1579 / 610 us** | **1001/1024 (97.754%)** | **0.013718** | **PASS (Accepted)** |

### Precision Boundary Lessons (Why Aggressive FP16 Hurt Forward Parity)

Rollout decoding (`Q4.step()` in `engine/metal/kernels/qwen4.metal`) computes exact FP32 dot products (`float` activations × FP32-dequantized weights). Any forward-pass rounding added to training `matmul2d` kernels introduces a rollout-vs-trainer mismatch that compounds across 40 layers, 30 recurrent Gated DeltaNet layers, and 40 discrete Top-8 MoE routers:

1. **`fwd_linear_q8` must stay FP32 (`reduced_precision_allow=false`):**
   - MLX affine Q8 computes `float(u8) * bf16_scale + bf16_bias`, whose near-zero-crossing values and small group scales exceed FP16's 10-bit mantissa and hit FP16's `6.1e-5` subnormal cliff.
   - Setting `reduced_precision_allow=true` also downcasts `device float` activations to 16-bit inside NAX `matmul2d` (`94.73%` top-1, `KL=0.0297`); even with `rp=false`, rounding weights to `half` fails the strict adjoint identity (`train_q4_ops_test.xo:259`) and drops top-1 to `96.19%` (`KL=0.0234`) across 515 Q8 forward projections/step (attention, DeltaNet, 4-stream Hyper-Connections, shared experts, and `lm_head`).
2. **`fwd_q4_moe_gu_q4` (Gate+Up+SwiGLU) must stay FP32, while `fwd_q4_moe_down_q5` is safe in FP16:**
   - `gu` computes the multiplicative nonlinearity `SiLU(x @ W_gate) * (x @ W_up)` on hidden states `x` containing large Hyper-Connection outlier channels; rounding `x` and `W` to FP16 loses precision on both outliers and small channels and quadratically amplifies errors across the product (`KL=0.01565 > 0.015`).
   - `down_proj` is a pure linear contraction (`I=512 -> H=2048`) on already-exact FP32 `m = SiLU(g) * u` with FP32 accumulation (`rp=false`), and its output is averaged across 8 router-weighted experts (`~1/sqrt(8)` noise cancellation), improving `xo_code_1024` top-1 to `97.754%` (`KL=0.013718`).
3. **`bwd_q8_dx` is safe in FP16 (`2.88x` faster), while `bfloat` fails:**
   - Backward-only GEMMs have zero impact on forward RL logprob parity and only need finite-difference gradient accuracy.
   - `bfloat` (7-bit mantissa) truncates the LSB of 8-bit Q8 weights and fails `train_audit_test.xo:80`; `half` (10-bit mantissa) preserves all 8 bits of Q8 while halving SMEM (`16 KB -> 8 KB`) and unlocking 16-bit NAX throughput.

**Rule of thumb:** Keep forward kernels that feed recurrent states, Top-8 routers, or multiplicative SwiGLU gates in FP32 (`fwd_linear_q8`, `fwd_q4_moe_gu_q4`, router `fwd_linear_bf16`); use FP16 NAX (`half`, FP32 accum) on expert-averaged linear contractions (`fwd_q4_moe_down_q5`) and backward-only GEMMs (`bwd_q8_dx`).

### Full Final `q4-rl-parity` Metrics

- `english_512` `rollout(step)`: `top1 = 497/512 (97.070%)`, `schulman_kl = 0.065800`
- `xo_code_512` `rollout(step)`: `top1 = 495/512 (96.680%)`, `schulman_kl = 0.017535`
- `english_1024` `rollout(step)`: `top1 = 984/1024 (96.094%)`, `schulman_kl = 1.750342`
- `xo_code_1024` `rollout(step)`: `top1 = 1001/1024 (97.754%)`, `schulman_kl = 0.013718`, `vocab_kl(n=16) mean = 0.008150 max = 0.065781`
- `xo_code_1024` `rollout(step+B4)`: `top1 = 503/512 (98.242%)`, `schulman_kl = 0.010586`
- `xo_code_1024` `rollout(pf+B4)`: `top1 = 500/512 (97.656%)`, `schulman_kl = 0.009966`
- `trainer(f32_ckpt) vs trainer(bf16_ckpt)`: `100.0%` top-1, `0.0` KL across all 4 sequences; zero NaN/Inf.

## Verification Status

Executed after the final edit to `engine/metal/kernels/train_q4.metal`:
- `sh engine/metal/kcheck.sh ./bin/metal`: `KCHECK.SH PASS: 10 sources`
- `(cd engine/metal && xo test --real -run 'AUDIT|GPU|train_|fuse-lora|soup-lora|CPU parity|wave3' .)`: `41 passed, 0 failed, 0 skipped`
- `./bin/metal train-bench 3` & `train-bench derived`: `ALL PASS`
- `./bin/metal q4-rl-parity ../llm/training/work/models/Qwen4-35B-A3B-MLX-4bit`: PASS (`xo_code_1024` 97.754%, `schulman_kl=0.013718`)
- `./bin/metal train-q4-lora --model ../llm/training/work/models/Qwen4-35B-A3B-MLX-4bit --data ../llm/training/work/data/xo058_cpt_clean.jsonl --out ... --bf16-ckpt 1 --grad-accum 1 --rank 32 --alpha 64 --steps 3 --max-len 2048 --prof 1`: exit 0
- `XO_WARNINGS=all xo check ./...`: `12 module(s), 0 error(s), 0 warning(s)`
- `MLX_DIR=/opt/homebrew ./scripts/check.sh <xo>`: exit 0 (built all libs and binaries; `engine/chat`: 60 passed; `serve`: 0 tests; `agent`: 30 passed, 14 skipped needing `--real`; `train`: 14 passed, 2 skipped needing `--real`; `check all`: 0 errors, 0 warnings)
- `sh scripts/check_autodiff.sh <xo>`: `ok check_autodiff: 14 Metal + 9 GLSL derived kernels match manifest and compiler/autodiff`
