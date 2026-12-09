# Zero-Python ML: Training a 35B MoE LLM 4.6× Faster Than `mlx_lm` in a Language Built for AI

> **Companion Post (v1.1 — Draft for Launch)** — Designed for **Hacker News (`Show HN`)**, **Lobsters**, and an engineering blog post linking to the full technical white paper ([zero-python-ml-xo.md](zero-python-ml-xo.md)). All code and receipts live in `xo-lang/llm` (standalone release archive `xo-lang/research-zero-python-ml` planned at launch). Updated with Phase 6 (`p6-moe-unified`, public `xo-lang/x` monorepo, `SWE-20` thinking-effort A/B + Bo4) and Metal 4 engine receipts.

---

## Suggested Titles (Pick One — Plain, Factual, Verifiable)

- **Show HN (Best):** `Show HN: Training a 35B MoE LLM 4.6× faster than mlx_lm with zero Python`
- **Blog / Lobsters:** `One Language, Zero Python: What Happens When You Build an Entire LLM Stack in an AI-Native Compiled Language`
- **X / Twitter Thread Hook:** `We deleted Python from our entire 35B MoE LLM stack (inference, autograd, LoRA, RL, fusion, coding agent). Result on Apple Silicon: 4.6× faster SFT, 1.71× less peak GPU RAM on 35B GRPO (22.7 vs 38.8 GB), 0.42% gradient parity across 504 tensors, and 0 .py files.`

---

## Draft Post

Most ML engineering still lives in a two-language split: Python on top for training loops, data pipelines, tokenizers, HTTP servers, and agent harnesses; C++/CUDA/Metal hidden underneath.

Anyone who has run multi-hour training jobs knows the tax this creates: a typo inside a checkpoint saver, an unhandled `None`, or a silent framework dispatch fallback that blows up four hours into a GPU run. During our early Apple Silicon runs with Python `mlx_lm`, a single line inside `qwen3_5.py` (`use_kernel=not self.training`) silently fell back to a per-token loop during `model.train()` and exhausted macOS Metal's 499,000-buffer limit mid-training.

Historically, building a single-language compiled ML stack was unrealistic for a small team—and building it in a *new* programming language was doubly unrealistic because LLMs couldn't write a language they hadn't seen in pretraining.

**Both of those assumptions broke in 2026.**

Over the last few months, we built [xo-lang/llm](https://github.com/xo-lang/llm)—an end-to-end LLM stack with **zero Python (`0` `.py` files, no PyTorch, no MLX Python runtime, no venvs)**—written in **[Xo](https://github.com/xo-lang/xo)**, a statically typed, effect-tracked compiled systems language co-built with frontier AI.

### The Numbers (Apple Silicon M5 Ultra, `Qwen4-35B-A3B-MLX-4bit`, `r=32`, 40 layers, 256 experts)

| Benchmark | Python `mlx_lm` *(chunkwise WY)* | Pure-Xo Native Metal (`bin/metal`) | Delta |
| --- | --- | --- | --- |
| Warm SFT step (`T=512`) | `10.04s` | **`2.19s`** | **`4.6×` faster** |
| Peak GPU memory (35B GRPO / `T=2048` CPT) | `38.8 GB` (GRPO) / `36.01 GB` (`T=512` SFT) | **`22.7 GB`** (GRPO) / **`23.4 GB`** (`T=2048` `--bf16-ckpt 1`) | **`1.71×` less peak RAM** (GRPO) |
| Gradient parity (504 LoRA tensors) | `gnorm=5.7765` (BF16) | **`gnorm=5.801` (F32)** | **`0.42%` parity** |
| 35B GRPO run (`8–10` steps, 2 epochs) | `12.3 min` (`8` st, `38.8 GB`) | **`70.4s` (`10` st, `22.7 GB`)** | **`~10×` shorter wall time** *(archived Dec 4–5)* |

*(Archived single-run head-to-head `mlx_lm` receipt recorded before retiring the Python venv: `bench/results/qwen4-35b-train-vs-mlx-lm-2026-12-05.md`; single-pass 64B-aligned GPU LoRA fuse in `bin/metal` takes `65–94s` across 7 shards.)*

And for our pure-Xo Metal 4 serving & training engine (`bin/metal`, Apple Silicon M5 Ultra):
- **Prefill & continuous batching:** M5 NAX `matmul2d` prefill hits **`3,141–3,229 tok/s`** (`pp512`); continuous batched decode scales **`136.3 → 355.6 → 418.5 agg tok/s`** (`B=1 → 4 → 8`, **`3.07×`**), cutting the full 98-task eval + SWE-20 from `34.3 min` (`S=1`) to **`11.8 min`** (`S=4`, **`2.90×`**).
- **Native MTP speculative decode + NVFP4 4-bit KV cache + FP8 QSA indexer:** `518 MB` sidecar (`pack-q4-mtp`) hits **`1.76×` English (`162.8 tok/s`) / `1.67×` Xo code (`140.5 tok/s`)** at **`100%` exact greedy parity (`0` mismatches)** under FP16 KV; enabling `XO_Q4_KV=nvfp4` cuts KV RAM **`3.56×` dense** (`64K`: `1,408 → 396 MB/slot`, saving **`7.36 GB`** at `B=8` while running **`+7.7%` faster**) and **`3.05×` QSA** (`128K`: `3,520 → 1,155 MB/slot`) while preserving **`128/128` exact greedy parity** with MTP (`1.34×` En, `1.23×` Xo, `1.94×` sparse QSA).
- **Parallel 2-stage Metal vocab sampler (`248,320` vocab):** **`6.32×`** faster at `B=1` (`159 us`) and **`42.93×`** faster at `B=8` (`163 vs 6,997 us`) with `100%` CPU parity.
- **RL rollout-vs-trainer logprob parity (`1,383×` fix) & NAX training speedup:** Diagnosing BF16 router/MoE drift (`bin/metal q4-rl-parity`) tightened `pos=0` logit parity **`1,383×`** (`0.568 → 0.00041`); optimizing Q4/Q8 NAX kernels (`bwd_q8_dx 2.47×`, `fwd_q4_moe_down_q5 1.47×`) then shaved **`-596 ms/step` (`1.13×`)** at `T=2048` while *improving* 1,024-token Xo rollout-vs-trainer top-1 parity to **`97.75%` (`schulman_kl = 0.0137`)**.

### Why It’s Fast—and Why It Stops Failing Mid-Run

1. **No framework graph, one Metal command buffer:** Forward, masked loss, and reverse activation-checkpointed backward across all 40 layers compile down to explicit Metal kernels reusing a single layer scratchpad. Chunked masked `lm_head` gathers only supervised tokens (`mask > 0`) before projecting through the 248K vocabulary, saving `>3 GB` GPU RAM at `max_len=2048`.
2. **Real compile-time bug catching before touching the GPU:** Xo separates `Option` (`T?`) from `Result` (`T ! E`), tracks side effects (`uses (fs, net, ffi)`), flags lock-then-act `Mutex` hazards (`XO0804`), and compiles + runs unit tests in milliseconds. Every Metal backward and RL kernel (`CE`, `GRPO`, `SAPO`, `DeltaNet`, `MoE`, `fuse-lora`, `soup-lora`) has a real-GPU finite-difference parity test (`< 1e-3`) run via `xo test --real`.
3. **One language across inference, training, and the agent harness:** Because `bin/metal serve` natively serves both OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages` + `/v1/messages/count_tokens`), you can point **Claude Code** directly at the local Metal server (`ANTHROPIC_BASE_URL=http://127.0.0.1:8089 claude --model local`), or run our built-in pure-Xo coding agent (`bin/agent`).

### Closing the Loop: Teaching a 35B Model a Language It Never Saw

Can a brand-new language bootstrap its own local coding models? Using **only** our zero-Python stack (`bin/metal` + `bin/train` + `bin/agent`)—plus 30 verified Go→Xo open-source ports we published in **[github.com/xo-lang/x](https://github.com/xo-lang/x)** (`112,531` lines, `893` passing tests)—we adapted `Qwen4-35B-A3B` to Xo 0.58 across two key checkpoints (all rows single greedy runs):

- **Strictly-Blind SWE Champion (`p4-moe-soup`, `xo/std/` held out from CPT):** Lifts real `xo/std/` **`SWE-20 --tdd`** **6×** from **`2/20` (`10%`) → `12/20` (`60.0%`, `19/20` compile, `322` tools, `0` errors)**, alongside `18/28` `eval_xo`, **`26/28` (`92.9%`)** `eval_xo_repair`, `6/6` `eval_xo_agent`, and `9/20 → 17/20` on strictly-blind Xo-20 (`18/20 → 20/20` in Go).
- **Phase 6 Unified Checkpoint (`p6-moe-unified` = `0.50·p6-moe-soup + 0.50·p6-moe-sapo`, full `xo/std/` + `xo-lang/x` CPT):**
  - **Strictly-Blind Go-vs-Xo Twin Benchmark (20 unseen tasks, verified zero overlap with Phase 6 data):** Lifts blind Xo Pass@1 from **`1/20` (`5%`) → `14/20` (`70.0%`, `+65 pp`, `14/14` compile→pass)** and **`17/20` (`85%`)** with `xo explain` + `xo query api` (`p6-moe-soup`: `14/20 → 18/20` Xo and `19/20 → 20/20` Go = no measurable Go forgetting; `p6-moe-unified`: `18/20 → 19/20` Go with `20/20` compile, `-1` on `n=20`).
  - **Core suites (`p6-moe-unified`):** `17/28 → 23/28` `eval_xo`, **`12/16` (`75%`) → `16/16` (`100%`)** dev `eval_holdout`, **`6/6` (`100%`, `43` tools)** `eval_xo_agent`, and `14/20` (`70.0%`, non-blind full-stdlib CPT, `0` length truncs, `0` errors) on `SWE-20 --tdd` (`13/20` Selected = `13/20` Oracle with **`100%` blind TDD selector precision** under NVFP4 `fast 8` Bo4).
- **Surprising thinking-mode lesson:** On single-shot blind Xo, **`effort=none` (`14/20 → 18/20`, `4.1s`)** beats `high`/`xhigh` (`10–11/20`). On 28-turn `SWE-20`, the exact opposite holds: **`effort=high` (`14/20`) crushes `effort=none` (`6/20`, `-8` tasks)** and out-of-distribution `effort=xhigh` (`7/20`).

### What Actually Makes a Language "AI-Optimized"

It isn't quirky syntax—it's **compiler-as-oracle tooling**, **MoE-aware post-training**, and **co-designing the language with the ML stack**:
- **Sub-second `xo check` + `xo test`** fast enough to run automatically inside every `Edit` tool call (saving 6–12 wasted turns per SWE task), plus default-on OS-level workspace write-confined + network-denied sandboxing (`sandbox-exec` Seatbelt on macOS, fail-closed `unshare -r --net` on Linux) across `exec_bash`, test verification, and eval harnesses.
- **`xo explain XO####` + `xo query api --text std/<mod>`** printing the exact rule, minimal fix, and compact stdlib signatures straight from the compiler on disk—zero staleness, lifting unseen holdout repair **`13/16 → 16/16` (`100.0%`)** on identical weights.
- **MoE-Sieve Top-64 Routed-Expert LoRA (`bin/metal profile-moe` + 3D Q5 GPU fusion):** Profiling `171,962` Xo tokens showed **just 25% of routed experts (64 / 256 per layer) capture `72.3%` of all routing mass**. Adapting only those Top-64 `switch_mlp.down_proj` experts (`r=8`) matched 300-step dense-spine CPT (`0.8256`) within `0.0004` at step 180 (`0.8260`), beat it decisively by step 240 (`val_loss = 0.8164`, **`≥1.25×` sample efficiency**), and drove strictly held-out `val_loss` down to **`0.7754`** in Phase 6 (`22.5 GB` peak GPU RAM, `--bf16-ckpt 1`), with zero inference overhead after single-GPU 2D Q8 + 3D Q5 fusion (`65–76s`, `3,173–3,229 tok/s` NAX prefill, `135–137 tok/s` decode).
- **Exact FP32 Dual-Branch LoRA Souping (`bin/metal soup-lora`) & New Xo Native Primitives:** Co-evolving Xo itself added `std/ndarray` + static `@shape` checking, `std/simd` + `Float16`/`BFloat16` arithmetic (**`19.6×`** faster `soup-lora`, **`8.4×`** faster BPE ASCII scan, **`3.3×`** faster Q4 PLE dequant, **`20.6×`** faster CPU `matmul_nt`), ADR 0770 compile-time GLSL/SPIR-V shader verification, and **compiler-derived GPU forward+backward kernels (`compiler/autodiff` → MSL & SPIR-V)** verified side-by-side against hand-written kernels (`32/32` PASS at `max_abs_diff <= 3e-7`, 19/32 within 5% or faster including `fwd/bwd_matmul` `1.00×`/`0.98×` and `bwd_rmsnorm` `0.66×`, with `fwd_rmsnorm` `2.97×` slower as an open codegen item in `bench/results/derived_vs_handwritten_m5.txt`, plus automated drift checking in `scripts/check_autodiff.sh`).

### Try It in 60 Seconds (macOS Apple Silicon)

```sh
sh engine/chat/build.sh && sh engine/metal/build.sh
(cd engine/metal && xo build -o ../../bin/metal .)
./bin/metal kcheck
./bin/metal serve /path/to/model 127.0.0.1:8089

# Connect Claude Code directly to your local Metal server:
ANTHROPIC_BASE_URL=http://127.0.0.1:8089 ANTHROPIC_AUTH_TOKEN=local claude --model local
```

Full technical report & methodology: [docs/whitepaper/zero-python-ml-xo.md](zero-python-ml-xo.md)

---

## Pre-Launch & Distribution Checklist (Planned Repo: `xo-lang/research-zero-python-ml`)

1. **Numbers & receipts audited:** All Phases 2–6 (`p4-moe-soup` `12/20` strictly-blind SWE-20, `p6-moe-unified` `14/20` blind Xo Pass@1 with zero Phase 6 blind leakage, `14/20` non-blind full-stdlib SWE-20, `none`/`high`/`xhigh` effort A/B, Bo4 `100%` TDD selector precision) and all 6 Metal 4 engine upgrades are backed by committed receipts in `bench/results/` (including archived `bench/results/qwen4-35b-train-vs-mlx-lm-2026-12-05.md`; optional pre-launch item: 3-round re-benchmark against current `mlx_lm` in a throwaway env).
2. **Create & package reproducibility repo (`xo-lang/research-zero-python-ml`, owner's call):**
   - Structure: `README.md`, `paper/` (Markdown + Typst/LaTeX + `zero-python-ml-xo.pdf`), `blog/` (`hn-blog-post.md`), `figures/` (SVG/PNG charts), `results/` (frozen raw eval JSONs + `mlx_lm` parity logs), `suites/` (frozen eval suites), `scripts/reproduce.sh` (pinned to exact `xo-lang/xo` and `xo-lang/llm` tags/SHAs), and `CITATION.bib`.
   - Generate 2–3 crisp SVG/PNG charts (1: `mlx_lm` vs Pure-Xo speed/RAM bar chart; 2: Base → R8 → Phase 2 → Phase 3 SWE-20/repair/holdout progression; 3: `XoLookup` A/B lift).
   - Compile `zero-python-ml-xo.md` into an arXiv-ready PDF (Typst or LaTeX) and submit to **arXiv (`cs.SE`, cross-list `cs.LG`, `cs.PL`)** so it lands on **Hugging Face Daily Papers** and **AlphaXiv**.
   - Ensure the linked GitHub repo has a public release / prebuilt macOS binary or 3-command build so readers can verify `bin/metal kcheck` and `q4bench` immediately.
3. **Posting order (Tue–Thu, 9:00 AM ET):**
   1. **arXiv** live + **Web blog post** published with interactive tables & PDF link.
   2. **Hacker News (`Show HN`)** linking directly to the blog post; stay active answering technical questions on Metal kernels, gradient parity, and compiler design.
   3. **Lobsters (`lobste.rs`)** tagged `compilers`, `ml`, `performance`.
   4. **X / Twitter** 5-post technical thread leading with the `4.6× SFT / 1.71× peak RAM / 0 Python` chart + real `xo explain` / `q4_dot8_mv` snippets.
   5. **r/LocalLLaMA** *only* framed around the reproducible Apple Silicon Metal benchmark + Claude Code local server (never as a "try my language" pitch).
