# Qwen4-35B-A3B Pure-Xo Native Metal vs. Python `mlx_lm` Training Comparison (Archived Dec 4–5, 2026)

> **Provenance Note:** These head-to-head measurements were captured on Apple Silicon M5 Ultra (`Qwen4-35B-A3B-MLX-4bit`, `r=32`, 40 layers, 256 MoE experts, 252 LoRA adapters = 504 tensors) on Dec 4–5, 2026 immediately before retiring the Python `mlx_lm` training scripts and local Python venv (`training/blog_notes.md`, Updates 29–34). The `mlx_lm` baseline used our custom differentiable chunkwise WY Gated DeltaNet (`C=64`) patch (`@mx.compile` + 256-token chunked `lm_head` + gradient checkpointing) so it did **not** hit `mlx_lm`'s slow per-token fallback. These are single-run archived measurements; a fresh 3-round re-benchmark against current `mlx_lm` in an isolated throwaway environment is recommended prior to external publication.

## 1. 504-Tensor Global Gradient Parity (`T=128`, Identical Model / Adapter / Row)

- **Model & Init:** `Qwen4-35B-A3B-MLX-4bit` + `SFT-p2b` `r=32` adapter (`504` LoRA tensors across all 40 layers and 12 projection families).
- **Pure-Xo Native Metal (`bin/metal train-q4-lora`, FP32 activations):**
  - Step 1: `loss = 0.6370`, `gnorm = 5.801`
  - 3-step trajectory: `0.6370 -> 0.4312 -> 0.3106` (`-51%`), `14.3–20.3 GB` peak GPU memory, saved 504 MLX-compatible tensors in `27.6s`.
- **Python `mlx_lm` Oracle (BF16 activations, chunkwise WY):**
  - Step 1: `loss = 0.6548`, `gnorm = 5.7765`
- **Parity:** **`0.42%`** relative global gradient-norm difference (`|5.801 - 5.7765| / 5.7765 = 0.00424`), attributable to FP32 vs. BF16 activation precision.

## 2. Warm SFT Step Latency & Memory (`T=512`, `r=32`, 504 LoRA Tensors)

| System | Warm Step (`T=512`) | Step-1 Loss | Memory | Notes |
|---|---:|---:|---:|---|
| Python `mlx_lm` *(chunkwise WY, BF16 acts)* | `10,043 ms` (`10.04s`) | `0.3789` | `36.01 GB` peak GPU RAM | Single run (Dec 5, 2026) |
| Pure-Xo Native Metal (`bin/metal train-q4-lora`, FP32 acts) | **`2,188 ms` (`2.19s`)** | `0.3844` | `~4.7 GB` dirty overhead above resident 4-bit weights | **`4.6×` faster** warm step (`skipped=0`) |

*(See `bench/results/train_q4_m5_nax.txt` and `bench/results/qwen4-35b-train-nax-speedup-2026-12-08.md` for current `T=1024` and `T=2048` pure-Xo profiles: `3,668 ms` at `T=1024`, `4,615 ms` GPU at `T=2048`, `22.5–23.4 GB` total peak GPU RAM under `--bf16-ckpt 1`.)*

## 3. Comparable 2-Epoch 35B GRPO Runs (Peak-vs-Peak GPU Memory)

| System | Run Configuration | Wall Time | Peak GPU RAM | Notes |
|---|---|---:|---:|---|
| Python `mlx_lm` *(chunkwise WY, Dec 4 GRPO R2)* | `8` opt steps (`32` Pool-B turns, 2 epochs, `kl_beta=0.08`) | `12.3 min` (`738s`) | `38.8 GB` peak | Single run (consistent `38.8 GB` peak across GRPO R1, R1v2, R2) |
| Pure-Xo Native Metal (`bin/metal train-q4-grpo`, Dec 5 R5) | `10` opt steps (`20` drill rows, 2 epochs, `max_len=1024`, `kl_beta=0.08`) | **`70.4s`** (`1.17 min`) | **`22.7 GB` peak** | **`10.5×` shorter wall time**, **`1.71×` less peak GPU RAM** (`skipped=0`) |

*(Note: the two GRPO runs had different rollout datasets — 32 Pool-B multi-turn traces vs. 20 single-turn drill rows at `max_len=1024`, 8 vs. 10 optimizer steps — so wall-time comparison is an order-of-magnitude systems comparison rather than identical-batch parity; identical-row parity is anchored in Sections 1 and 2 above.)*
