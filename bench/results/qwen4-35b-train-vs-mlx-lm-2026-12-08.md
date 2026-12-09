# Qwen4-35B-A3B Pure-Xo Native Metal vs. Python `mlx_lm` — 3-Round Paired Benchmark Receipt (2026-12-08)

- **Hardware:** Apple Silicon M5 Ultra (unified memory)
- **Model:** `Qwen4-35B-A3B-MLX-4bit` (`21,443 MB` in-place mmap, 40 layers = 30 Gated DeltaNet + 10 QSA attention, 256 MoE experts, `r=32`, `alpha=64.0`, 252 LoRA adapters = **504 tensors**, **`38,797,312` trainable params**)
- **Engines Compared:**
  - **Pure-Xo Native Metal (`bin/metal` @ `9f6282b`, `0` Python):** Exact FP32 activations (`--bf16-ckpt 1` for SFT steps, `--bf16-ckpt 0` for Step-1 parity), zero-copy mmap 4-bit/8-bit weights, `AdamW`, explicit Metal 4 NAX kernels.
  - **Python `mlx_lm` (`mlx==0.32.5`, `mlx-lm==0.32.3.dev26+g3c5fda5c2`, Python `3.12.13` in throwaway `/tmp` venv removed post-run):** BF16 activations, M5 NAX Metal 4 kernels, `qwen4_moe -> qwen4_exp` remapping, our differentiable chunkwise WY Gated DeltaNet (`C=64`, `@mx.compile`) patch so `mlx_lm` never hits the slow per-token fallback, gradient checkpointing on all 40 layers, 256-token chunked `lm_head`, `AdamW`.
- **Protocol:** Both engines loaded identical pre-tokenized Xo 0.58 sequences (`bin/metal tokenize-data`) and the exact same non-zero initial 504-tensor `r=32` adapter. Three alternating rounds (`R1: Xo -> MLX`, `R2: MLX -> Xo`, `R3: Xo -> MLX`) were run at both `T=512` (5 steps/round) and `T=2048` (4 steps/round), wrapped in `heavy.sh` and measured with `/usr/bin/time -l` (`peak memory footprint` & `max RSS`) plus `mx.get_peak_memory()`.

---

## 1. Identical-Row 504-Tensor Global Gradient Parity

Identical model, identical 504-tensor initial adapter, identical token IDs & loss masks, single step (`grad_accum=1`):

| Sequence Length | Pure-Xo Native Metal (FP32 acts) | `mlx==0.32.5` + `mlx_lm` (BF16 acts) | Relative `gnorm` Diff |
| --- | --- | --- | ---: |
| **`T=128`** (`129` tokens) | `loss = 2.5977`, `gnorm = 1.599` | `loss = 2.5917`, `gnorm = 1.5866` | **`0.78%`** |
| **`T=512`** (`513` tokens) | `loss = 2.0226`, `gnorm = 0.803` | `loss = 2.0347`, `gnorm = 0.8152` | **`1.50%`** |

---

## 2. 3-Round Alternating Paired Warm SFT (`T=512`, `grad_accum=1`, 5 steps/round)

| Round | Order | Pure-Xo Warm Steps 2..5 (`ms`) | Pure-Xo Process Footprint (`max RSS`) | `mlx 0.32.5` Cold Step 1 / Warm Steps 2..5 (`ms`) | `mlx 0.32.5` Warm Median | `mlx 0.32.5` Process Footprint (`mx.peak`) |
| --- | --- | --- | ---: | --- | ---: | ---: |
| **R1** | Xo → MLX | `1243, 2671, 2370, 2231` *(mmap page-in)* | **`3.10 GB`** (`3.13 GB`) | `10724` / `1879, 793, 740, 761` | **`793.4 ms`** | `38.75 GB` (`34.11 GB`) |
| **R2** | MLX → Xo | `1242, 2286, 2092, 1914` *(partial page-in)* | **`3.10 GB`** (`3.11 GB`) | `11819` / `968, 741, 733, 759` | **`759.2 ms`** | `38.74 GB` (`34.11 GB`) |
| **R3** | Xo → MLX | **`1242, 1228, 1262, 1247`** *(page-cache warm)* | **`3.10 GB`** (`3.84 GB`) | `8162` / `991, 763, 753, 754` | **`763.3 ms`** | `38.75 GB` (`34.11 GB`) |

- **Warm steady-state (`T=512`, R3 page-cache warm):** `mlx==0.32.5` (BF16 activations) runs at **`~760 ms/step`** vs. Pure-Xo (exact FP32 activations + FP32 `fwd_linear_q8` / `fwd_q4_moe_gu_q4`) at **`1,245 ms/step`** (`1.64×` faster in MLX BF16; MLX also incurs `13–15s` model load + `8.2–11.8s` step-1 graph compile).
- **Memory (`T=512`):** Pure-Xo process dirty footprint is **`3.10 GB`** above the `21.4 GB` zero-copy mmap model (**`~24.5 GB` total**, **`~22.5–23.4 GB` wired** in `heavy.sh`) vs. **`38.75 GB` process footprint** (`34.11 GB` MLX Metal peak) for `mlx 0.32.5` (**`~1.58×` less total peak RAM** and **`12.5×` smaller dirty footprint**).

---

## 3. 3-Round Alternating Paired Warm SFT (`T=2048` / `~1,850` avg tokens, `grad_accum=1`, 4 steps/round)

| Round | Order | Pure-Xo Warm Steps 2..4 (`ms`) | Pure-Xo Process Footprint (`max RSS`) | `mlx 0.32.5` Cold Step 1 / Warm Steps 2..4 (`ms`) | `mlx 0.32.5` Warm Median | `mlx 0.32.5` Process Footprint (`mx.peak`) |
| --- | --- | --- | ---: | --- | ---: | ---: |
| **R1** | Xo → MLX | `4469, 17566, 6469` *(mmap page-in)* | **`7.42 GB`** (`7.76 GB`) | `16928` / `3447, 2960, 3154` | **`3,153.5 ms`** | `44.44 GB` (`36.23 GB`) |
| **R2** | MLX → Xo | `3563, 8097, 7050` *(partial page-in)* | **`7.41 GB`** (`7.76 GB`) | `13391` / `3010, 2774, 2840` | **`2,839.8 ms`** | `44.46 GB` (`36.23 GB`) |
| **R3** | Xo → MLX | **`3667, 3861, 3904`** *(page-cache warm)* | **`7.41 GB`** (`8.19 GB`) | `10755` / `3679, 2982, 2936` | **`2,981.6 ms`** | `44.45 GB` (`36.23 GB`) |

- **Warm steady-state (`T=2048`, R3 page-cache warm):** Pure-Xo Native Metal (`3,861 ms` median, exact FP32 activations) runs within **`1.29×`** of Apple's `mlx==0.32.5` (`2,982 ms` median, BF16 activations), while keeping process dirty footprint **`6.0×` smaller (`7.41 GB` vs. `44.45 GB` footprint)** and total peak RAM **`~1.5×–1.6×` lower** (`~28.8 GB` vs. `44.45 GB` footprint; `22.5–23.4 GB` wired GPU memory during full CPT runs).

---

## 4. Timed 35B 7-Shard LoRA Fuse (`252` Q8 Tensors, In-Place 4-Bit/8-Bit)

| System | Command | Wall Time | Peak Footprint | Notes |
| --- | --- | ---: | ---: | --- |
| **`mlx_lm.fuse`** (`mlx 0.32.5`) | `mlx_lm.fuse --model ... --adapter-path ...` | **`58.0s`** | `36.27 GB` | Unaligned safetensors shards; requires Python venv |
| **Pure-Xo `bin/metal fuse-lora`** | `bin/metal fuse-lora --model ... --adapter ... --align 64` | **`63.7s`** | — | Single pass **including 64-byte zero-copy Metal alignment** (30 pads); also supports 3D Q5 MoE-Sieve fusion |

---

## 5. Historical Note on Earlier Dec 4–5 `mlx_lm` Comparison

An earlier Dec 4–5 comparison (archived in `training/blog_notes.md`, Updates 29 & 34, before retiring the original Python venv) recorded `10.04s`/step at `T=512` (`36.01 GB` peak) on an older `mlx` build prior to Apple's M5 NAX Metal 4 release (`mlx==0.32.5`), plus `12.3 min` (`8` Pool-B GRPO steps, `38.8 GB` peak) vs. `70.4s` (`10` drill GRPO steps, `22.7 GB` peak) in Pure-Xo. The fresh 3-round paired runs above (`2026-12-08`) supersede that Dec 5 SFT timing against current `mlx==0.32.5`.
