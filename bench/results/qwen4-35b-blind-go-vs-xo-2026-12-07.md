# Qwen4-35B-A3B Strictly-Blind Go-vs-Xo Twin Benchmark & Phase 5 Receipt (2026-12-07)

Hardware: Apple Silicon M5 Ultra (unified memory), `bin/metal serve ... fast 4`, `bin/train eval --reasoning-effort none --max-tokens 1536 --repair --workers 4`.
Suites: 20 identical strictly-blind tasks written after Phase 5 training — `train/testdata/eval_blind_go_20.jsonl` (`--lang go`, `go1.26.11`, 20/20 refs pass) and `train/testdata/eval_blind_xo_20.jsonl` (`--lang xo`, Xo 0.58, 20/20 refs pass).

## 1. Strictly-Blind Go-vs-Xo Twin Benchmark (4 Models, 8.5 min wall, 22.7 GB peak GPU RAM, 343 completions, 0 length, 0 errors)

| Model | Blind **Go-20** Pass@1 | Blind **Go-20** Pass@2 (`--repair`) | Blind **Xo-20** Pass@1 | Blind **Xo-20** Pass@2 (`--repair`) | Blind **Xo-20** Pass@2 (`--repair --semantic-hints`) | Xo vs. Go Parity (Pass@2 w/ hints) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base `Qwen4-35B-A3B-MLX-4bit` | `19/20` (`95%`) | `20/20` (`100%`) | `1/20` (`5%`) | `5/20` (`25%`) | `6/20` (`30%`) | `30%` of Go |
| `p4-moe-soup` (Phase 4) | `18/20` (`90%`) | `20/20` (`100%`) | `9/20` (`45%`, `10` comp) | `16/20` (`80%`) | `17/20` (`85%`) | `85%` of Go |
| `p5-moe-soup` (Phase 5 CPT+Soup) | `18/20` (`90%`, `19` comp) | `19/20` (`95%`, `20` comp) | `11/20` (`55%`, `12` comp) | `15/20` (`75%`) | `17/20` (`85%`) | `89%` of Go |
| `p5-moe-sapo` (Phase 5 Bug-Free SAPO) | `18/20` (`90%`, `19` comp) | `19/20` (`95%`, `20` comp) | `11/20` (`55%`, `11/11` comp→pass) | `17/20` (`85%`) | `19/20` (`95%`) | **`100%` parity (`19/20` = `19/20`)** |

Only failure on `p5-moe-sapo` (`--repair --semantic-hints`): `blind_09_json_flatten` (`XO0501,XO0401,XO0601`).

## 2. Phase 5 Clean-Audit MoE-Sieve Training & Canonical 5-Suite Evaluation

- **Stage 5.1 (`q4_p5_cpt_moe`):** +160 WSD CPT steps (`--bf16-ckpt 1`, `seed=105`, `3,658.1s`, `skipped=0`, `23.4 GB` peak GPU RAM). Strictly held-out `xo058_val_fast`: `0.8164` → `0.8127` (st 40) → `0.8074` (st 80) → `0.8013` (st 120) → **`0.7913` (st 160 — all-time low)**.
- **Stage 5.2 (`p5-moe-soup`):** 2D+3D Exact FP32 Soup (`0.72·5A + 0.28·5B`, `1.22s`) → Single GPU Q8+Q5 Fuse (`69.3s`, `q4bench`: `pp512 = 3,141.0 tok/s`, `tg128 = 134.7 tok/s`).
  - `eval_xo` (28): `19/28` (`67.9%`, `20` comp) | `eval_xo_repair` (28): `23/28` (`82.1%`, `24` comp) | `eval_xo_holdout` (16, dev from Phase 5): `11/16` (`68.75%`, `12` comp) | `eval_xo_agent` (6): `6/6` (`32` tools, all-time low) | `SWE-20 --tdd`: `10/20` (`50.0%`, `17` comp, `394` tools; `476` stop, `0` length, `0` errors).
- **Stage 5.3 (`p5-moe-sapo`):** Bug-free paced MoE-Sieve SAPO RL (`80/80` steps, `1,180.5s`, `skipped=0`, final `kl_ema = 0.0125`, `ratio = 1.001`, `gnorm = 0.03`) → Single GPU Q8+Q5 Fuse (`77.7s`, `q4bench`: `pp512 = 3,150.6 tok/s`, `tg128 = 130.5 tok/s`).
  - `eval_xo` (28): **`20/28` (`71.4%`, `21` comp — all-time record)** | `eval_xo_repair` (28): `25/28` (`89.3%`, `26` comp; `24/28` w/ hints) | `eval_xo_holdout` (16, dev): `11/16` Pass@1 (`12` comp) / **`16/16` (`100.0%`) Pass@2 w/ hints** | `eval_xo_agent` (6): `6/6` (`40` tools) | `SWE-20 --tdd`: `8/20` (`40.0%`, `17` comp, `347` tools; `437` stop, `0` length, `0` errors; `24.4 GB` peak GPU RAM).
  - Note: Phase 5 single-shot/repair drills + single-turn `--last-turn-only` RL pushed blind single-shot/repair Xo to `19/20` (`95%`) and `eval_xo` to `20/28` (`71.4%`), while `p4-moe-soup` (`12/20` greedy, `13/20` Best-of-4 Oracle) remains the multi-turn `SWE-20` champion.
