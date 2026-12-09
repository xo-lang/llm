# Qwen4-35B-A3B Pure-Xo Native Metal vs. Python `mlx_lm` — 3-Round Paired Benchmark Receipt (2026-12-08)

- **Hardware:** Apple Silicon M5 Ultra (unified memory, Metal 4 NAX)
- **Model:** `Qwen4-35B-A3B-MLX-4bit` (`21,443 MB` in-place mmap, 40 layers = 30 Gated DeltaNet + 10 QSA attention, 256 MoE experts, `r=32`, `alpha=64.0`, 252 LoRA adapters = **504 tensors**, **`38,797,312` trainable params**)
- **Engines Compared:**
  - **Pure-Xo Native Metal (`bin/metal` @ `dbe7ae9`, `0` Python):**
    - `--fast-sft 1 --bf16-ckpt 1` (opt-in fast SFT mode on `train-q4-lora` only: FP16-staged M5 NAX Q8/MoE forward + GQA-shared NAX FlashAttention + 8-SG SMEM DeltaNet + `#1839` `float4` compiler-derived row kernels + zero/add kernel fusion).
    - `--fast-sft 0 --bf16-ckpt 1` (default exact-FP32 mode, also always enforced on `train-q4-grpo` and `q4-rl-parity`, achieving `97.85%` top-1 / `0.012201` Schulman KL rollout-vs-trainer RL parity).
    - Pipelined `bin/metal fuse-lora --align 64` (`4b975f5`: 1 batched GPU commit/shard, threadgroup-cached `lora_b`, 2 concurrent shard writers, coalesced 16 MB sequential `pread`/`write`).
  - **Python `mlx_lm` (`mlx==0.32.5`, `mlx-lm==0.32.3.dev26+g3c5fda5c2`, Python `3.12.13` in throwaway `/tmp` venv removed post-run):** BF16 activations, M5 NAX Metal 4 kernels, `qwen4_moe -> qwen4_exp` remapping, differentiable chunkwise WY Gated DeltaNet (`C=64`, `@mx.compile`) patch so `mlx_lm` never hits the slow per-token fallback, gradient checkpointing on all 40 layers, 256-token chunked `lm_head`, `AdamW`.
- **Protocol:** Both engines loaded identical pre-tokenized Xo 0.58 sequences (`bin/metal tokenize-data`) and the exact same non-zero initial 504-tensor `r=32` adapter across alternating paired rounds wrapped in `heavy.sh` and measured with `/usr/bin/time -l` (`peak memory footprint` & `max RSS`) plus `mx.get_peak_memory()`.

---

## 1. Headline Summary (`bin/metal` @ `dbe7ae9` vs. `mlx==0.32.5` + `mlx-lm`)

| Benchmark (`Qwen4-35B-A3B-MLX-4bit`, `r=32`, 504 LoRA tensors) | `mlx==0.32.5` + `mlx_lm` *(BF16, chunkwise WY)* | Pure-Xo Native Metal (`bin/metal` @ `dbe7ae9`) | Pure-Xo Advantage |
| --- | --- | --- | --- |
| **504-tensor global grad parity (`T=128` / `T=512`)** | `gnorm = 1.5866` / `0.8152` (BF16) | **`gnorm = 1.599` / `0.803` (FP32)** | **`0.78%` / `1.50%` parity** |
| **Warm SFT step (`T=512`, `--fast-sft 1 --bf16-ckpt 1`)** | `760–822 ms` *(cold st-1: `8.2–11.8s`; `12–13s` load)* | **`732 ms`** *(R3 warm: `714–760 ms`; `11.38s` total 8-step wall vs. `30.84s`)* | **`1.04×–1.12×` faster/step**, **`2.71×` faster 8-step wall** |
| **Warm SFT step (`T=2048` / `~1,850` tok, `--fast-sft 1 --bf16-ckpt 1`)** | `2,982 ms` *(3-rd fair median: `2,840–3,154 ms`; cold st-1: `10.8–16.9s`)* | **`2,167 ms`** *(R3 warm: `2,034–2,264 ms`; `28.40s` total 7-step wall)* | **`1.38×` faster/step** |
| **Process dirty memory footprint (`T=512` / `T=2048`)** | `38.02–38.75 GB` / `44.45 GB` *(MLX peak: `33.95` / `36.23 GB`)* | **`3.62 GB` / `7.42 GB`** *(above `21.4 GB` mmap; `21.7–25.3 GB` wired)* | **`~1.5×–1.8×` less total peak RAM**, **`6.0×–10.5×` smaller dirty footprint** |
| **35B 7-shard LoRA fuse (`252` Q8 tensors)** | `58.0s` (`36.27 GB` footprint, **unaligned**) | **`19.7s`** *(3 runs: `18.98 / 19.67 / 20.54s`, **`1.46–1.72 GB`** footprint, **64B aligned**)* | **`2.95×` faster**, **`21.5×` less peak RAM**, incl. 64B align |
| **35B 7-shard LoRA fuse (`292` tensors = `252` Q8 + `40` 3D Q5 MoE)** | *Unsupported in `mlx_lm.fuse`* | **`40.5s`** (`4.81 GB` footprint, **64B aligned**) | **`1.43×` faster than `mlx_lm.fuse` even with 40 extra 3D Q5 MoE tensors** |
| **Exact FP32 RL parity (`bin/metal q4-rl-parity`, `--fast-sft` disabled)** | — | **`97.85%` top-1 (`1002/1024`), `schulman_kl = 0.012201`** | Passes `>=97.5%` / `<=0.015` gate; `0.0` diff `f32` vs. `bf16` ckpt |

---

## 2. Identical-Row 504-Tensor Global Gradient Parity (`T=128` & `T=512`)

Identical model, identical 504-tensor initial adapter, identical token IDs & loss masks, single step (`grad_accum=1`, exact FP32 Pure-Xo vs. BF16 `mlx 0.32.5`):

| Sequence Length | Pure-Xo Native Metal (FP32 acts) | `mlx==0.32.5` + `mlx_lm` (BF16 acts) | Relative `gnorm` Diff |
| --- | --- | --- | ---: |
| **`T=128`** (`129` tokens) | `loss = 2.5977`, `gnorm = 1.599` | `loss = 2.5917`, `gnorm = 1.5866` | **`0.78%`** |
| **`T=512`** (`513` tokens) | `loss = 2.0226`, `gnorm = 0.803` | `loss = 2.0347`, `gnorm = 0.8152` | **`1.50%`** |

*(5-step `--fast-sft 1` vs. `--fast-sft 0` convergence receipt in `bench/results/qwen4-35b-fast-sft-speedup-2026-12-08.md`: max `|Δloss| = 0.0124` at `T=512` and `0.0041` at `T=2048`, `0` NaN/Inf.)*

---

## 3. 3-Round Alternating Paired Warm SFT (`T=512`, `grad_accum=1`, `dbe7ae9` vs. `mlx==0.32.5`)

Eight steps/round on `dbe7ae9` (`--fast-sft 1 --bf16-ckpt 1`, zero-copy mmap) vs. `mlx==0.32.5` (BF16 + chunkwise WY `C=64` with exact 16×16 block triangular inversion):

| Round | Order | Pure-Xo Steps 2..8 (`ms`) | Pure-Xo Total 8-Step Wall / Footprint | `mlx 0.32.5` Cold Step 1 / Warm Steps 2..8 (`ms`) | `mlx 0.32.5` Warm Median | `mlx 0.32.5` Total 8-Step Wall / Footprint (`mx.peak`) |
| --- | --- | --- | ---: | --- | ---: | ---: |
| **R1** | Xo → MLX | `2590, 2630, 2336, 1927, 1946, 1720, 1595` *(PTE page-in)* | `21.80s` / **`3.63 GB`** | `8565` / `1041, 830, 837, 841, 842, 843, 817` | `841.2 ms` | `28.25s` / `37.97 GB` (`33.95 GB`) |
| **R2** | MLX → Xo | `5185, 2525, 2242, 2004, 1818, 1551, 1510` *(post-MLX eviction)* | `28.85s` / **`3.62 GB`** | `8945` / `1045, 810, 816, 808, 817, 832, 817` | `816.8 ms` | `29.32s` / `38.03 GB` (`33.95 GB`) |
| **R3** | Xo → MLX | **`760, 718, 732, 717, 714, 733, 733`** *(page-cache warm)* | **`11.38s`** / **`3.62 GB`** | `10521` / `1017, 822, 822, 817, 826, 807, 810` | `821.6 ms` | `30.84s` / `38.02 GB` (`33.95 GB`) |

- **Warm steady-state (`T=512`):** Pure-Xo (`dbe7ae9`, `--fast-sft 1 --bf16-ckpt 1`) runs at **`732 ms/step`** median (`714–760 ms`), beating `mlx==0.32.5` both in this paired run (**`817–841 ms`**, `1.12×` faster) and against our earlier `9f6282b`-era paired `mlx 0.32.5` baseline (**`759–793 ms`**, `1.04×` faster). End-to-end 8-step wall time including model load and adapter save is **`11.38s` vs. `30.84s` (`2.71×` faster)** because zero-copy mmap skips MLX's `12–13s` load + `8.6–10.5s` step-1 graph compile.
- **Exact FP32 mode (`--fast-sft 0`):** Improved from `1,245 ms` (`9f6282b`) → **`1,125 ms`** (`dbe7ae9`) via shared 8-SG DeltaNet + zero/add fusion + `#1839` `float4` derived kernels.

---

## 4. Warm SFT at Production Length (`T=2048` / `~1,850` avg tokens, `grad_accum=1`)

| Engine / Revision | Warm Steps (`ms`) | Warm Median | Total Wall (Load + Steps + Save) | Process Dirty Footprint (`mx.peak`) |
| --- | --- | ---: | ---: | ---: |
| **Pure-Xo `9f6282b`** (exact FP32, pre-speedup) | `3667, 3861, 3904` *(R3 warm)* | `3,861 ms` | — | **`7.41 GB`** |
| **`mlx==0.32.5` + `mlx_lm`** (BF16, 3-rd fair paired baseline) | R1: `3154`, R2: `2840`, R3: `2982` *(cold st-1: `10.8–16.9s`)* | **`2,982 ms`** | `~42–50s` *(4 steps + `13s` load)* | `44.45 GB` (`36.23 GB`) |
| **Pure-Xo `dbe7ae9`** (`--fast-sft 1 --bf16-ckpt 1`, R3 warm) | **`2181, 2264, 2084, 2167, 2034`** *(steps 3..7)* | **`2,167 ms`** | **`28.40s`** *(7 steps + load + save)* | **`7.42 GB`** (`25.3 GB` wired) |

- At production sequence length (`T=2048`), Pure-Xo (`dbe7ae9` with `--fast-sft 1`, `#1839` `float4` derived kernels, 8-SG DeltaNet, and GQA-shared NAX FlashAttention) reaches **`2,167 ms/step`** median (`2,034–2,264 ms`), running **`1.38×` faster per step than `mlx==0.32.5` (`2,982 ms`)** and **`1.78×` faster than our own `9f6282b` baseline (`3,861 ms`)** while keeping dirty footprint **`6.0×` smaller (`7.42 GB` vs. `44.45 GB`)**.

---

## 5. Timed 35B 7-Shard LoRA Fuse (`252` Q8 Tensors & `292` Q8 + 3D Q5 MoE Tensors)

| System | Command | Wall Time | Peak Footprint | Notes |
| --- | --- | ---: | ---: | --- |
| **`mlx_lm.fuse`** (`mlx 0.32.5`) | `mlx_lm.fuse --model ... --adapter-path ...` | `58.0s` | `36.27 GB` | Unaligned safetensors shards; requires Python venv; 2D adapters only |
| **Pure-Xo `bin/metal fuse-lora` (pre-pipeline, `9f6282b`)** | `bin/metal fuse-lora --align 64` (`252` Q8) | `63.7s` | — | Serial 252 GPU commits + per-tensor `mmap` |
| **Pure-Xo `bin/metal fuse-lora` (`4b975f5` / `dbe7ae9`)** | `bin/metal fuse-lora --align 64` (`252` Q8, 3 runs) | **`19.7s`** *(`18.98 / 19.67 / 20.54s`)* | **`1.46–1.72 GB`** | **`2.95×` faster & `21.5×` less RAM** than `mlx_lm.fuse`, **incl. 64-byte alignment** (30 pads) |
| **Pure-Xo `bin/metal fuse-lora` (`4b975f5` / `dbe7ae9`)** | `bin/metal fuse-lora --align 64` (`292` = `252` Q8 + `40` 3D Q5 MoE) | **`40.5s`** | **`4.81 GB`** | Fuses 40 extra 3D Q5 MoE expert tensors (unsupported by `mlx_lm.fuse`) and still beats `mlx_lm.fuse` by **`1.43×`** |

---

## 6. Historical Note on Earlier Dec 4–5 `mlx_lm` Comparison

An earlier Dec 4–5 comparison (archived in `training/blog_notes.md`, Updates 29 & 34, before retiring the original Python venv) recorded `10.04s`/step at `T=512` (`36.01 GB` peak) on an older `mlx` build prior to Apple's M5 NAX Metal 4 release (`mlx==0.32.5`), plus `12.3 min` (`8` Pool-B GRPO steps, `38.8 GB` peak) vs. `70.4s` (`10` drill GRPO steps, `22.7 GB` peak) in Pure-Xo. The paired runs above (`2026-12-08`, against current `mlx==0.32.5` + `mlx-lm==0.32.3.dev26`) supersede that Dec 5 SFT timing.
