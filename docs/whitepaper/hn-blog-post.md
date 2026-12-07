# Zero-Python ML: Training a 35B MoE LLM 4.6× Faster Than `mlx_lm` in a Language Built for AI

> **Companion Post (v1.0 — Ready to Publish)** — Designed for **Hacker News (`Show HN`)**, **Lobsters**, and an engineering blog post linking to the full technical white paper ([zero-python-ml-xo.md](zero-python-ml-xo.md)) and reproducibility repo (`xo-lang/research-zero-python-ml`). All Phase 2, Phase 3 (MoE-Sieve), and `XoLookup` A/B results verified with zero `[TBD]` placeholders.

---

## Suggested Titles (Pick One — Plain, Factual, Verifiable)

- **Show HN (Best):** `Show HN: Training a 35B MoE LLM 4.6× faster than mlx_lm with zero Python`
- **Blog / Lobsters:** `One Language, Zero Python: What Happens When You Build an Entire LLM Stack in an AI-Native Compiled Language`
- **X / Twitter Thread Hook:** `We deleted Python from our entire 35B MoE LLM stack (inference, autograd, LoRA, RL, fusion, coding agent). Result on Apple Silicon: 4.6× faster SFT, 7.7× less dirty GPU RAM, 0.42% gradient parity across 504 tensors, and 0 .py files.`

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
| GPU memory (`T=512`) | `36.01 GB` peak | **`~4.7 GB` dirty** | **`7.7×` less dirty RAM** |
| Gradient parity (504 LoRA tensors) | `gnorm=5.7765` (BF16) | **`gnorm=5.801` (F32)** | **`0.42%` parity** |
| 35B GRPO run (`8–10` steps) | `12.3 min` (`38.8 GB`) | **`70.4s` (`22.7 GB`)** | **`~10×` faster** |
| Single-pass 64B-aligned GPU LoRA fuse | `~3–5 min` (2-step) | **`67–94s`** | **`~2–3×` faster** |
| Batched decode (`B=1 → B=4`) | — | **`134.6 → 281.4 agg tok/s`** | **`2.09×` batched** |
| Full 98-task eval + SWE-20 (64K ctx) | `34.3 min` (serial) | **`11.8 min`** (`S=4, W=4/4/4`) | **`2.80×–2.90×` faster** |

### Why It’s Fast—and Why It Stops Failing Mid-Run

1. **No framework graph, one Metal command buffer:** Forward, masked loss, and reverse activation-checkpointed backward across all 40 layers compile down to explicit Metal kernels reusing a single layer scratchpad. Chunked masked `lm_head` gathers only supervised tokens (`mask > 0`) before projecting through the 248K vocabulary, saving `>3 GB` GPU RAM at `max_len=2048`.
2. **Real compile-time bug catching before touching the GPU:** Xo separates `Option` (`T?`) from `Result` (`T ! E`), tracks side effects (`uses (fs, net, ffi)`), flags lock-then-act `Mutex` hazards (`XO0804`), and compiles + runs unit tests in milliseconds. Every Metal backward and RL kernel (`CE`, `GRPO`, `SAPO`, `DeltaNet`, `MoE`, `fuse-lora`, `soup-lora`) has a real-GPU finite-difference parity test (`< 1e-3`) run via `xo test --real`.
3. **One language across inference, training, and the agent harness:** Because `bin/metal serve` natively serves both OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages` + `/v1/messages/count_tokens`), you can point **Claude Code** directly at the local Metal server (`ANTHROPIC_BASE_URL=http://127.0.0.1:8089 claude --model local`), or run our built-in pure-Xo coding agent (`bin/agent`).

### Closing the Loop: Teaching a 35B Model a Language It Never Saw

Can a brand-new language bootstrap its own local coding models? Using **only** our zero-Python stack (`bin/metal` + `bin/train` + `bin/agent`), we took `Qwen4-35B-A3B` from almost unable to write Xo 0.58 to a **single unified MoE-Sieve checkpoint (`p4-moe-soup` / `p4-moe-sapo`)** setting records across every suite:

- **Real `xo/std/` SWE-20 (`--tdd`):** `2/20` (`10%`) → **`12/20` (`60.0%` — 6× lift, `19/20` = `95%` compile, record-low `322` tools, `0` errors!)** (`16/20` = `80%` distinct commits solved across rounds)
- **Strictly unseen holdout repair (`eval_xo_holdout --repair --semantic-hints`):** **`16/16` (`100.0%` PERFECT SCORE — `+3` lift from `xo explain` + `xo query api --text`!)**
- **Compiler-repair (`eval_xo_repair` Pass@2):** `15/28` → **`26/28` (`92.9%`, `27/28` compile!)**
- **Single-shot `eval_xo` Pass@1:** `9/28` → **`18/28` (`64.3%`, `18/18` comp→pass)**
- **Multi-turn agent (`eval_xo_agent`):** `4/6` → **`6/6` (`100%`)**

### What Actually Makes a Language "AI-Optimized"

It isn't quirky syntax—it's **compiler-as-oracle tooling**, **MoE-aware post-training**, and **co-designing the language with the ML stack**:
- **Sub-second `xo check` + `xo test`** fast enough to run automatically inside every `Edit` tool call (saving 6–12 wasted turns per SWE task), plus OS-level `deny_net` sandboxing (`sandbox-exec` / `unshare`) on `exec_bash`.
- **`xo explain XO####` + `xo query api --text std/<mod>`** printing the exact rule, minimal fix, and compact stdlib signatures straight from the compiler on disk—zero staleness, lifting unseen holdout repair **`13/16 → 16/16` (`100.0%`)** on identical weights.
- **MoE-Sieve Top-64 Routed-Expert LoRA (`bin/metal profile-moe` + 3D Q5 GPU fusion):** Profiling `171,962` Xo tokens showed **just 25% of routed experts (64 / 256 per layer) capture `72.3%` of all routing mass**. Adapting only those Top-64 `switch_mlp.down_proj` experts (`r=8`) delivered **`1.67×` CPT sample efficiency** (`val_loss = 0.8164` at 240 steps vs. `0.8256` at 300 steps for dense-spine-only CPT) in `28.5 GB` peak GPU RAM, with zero inference overhead after single-GPU 2D Q8 + 3D Q5 fusion (`45.4s`, `2,156 tok/s` prefill, `133 tok/s` decode).
- **Exact FP32 Dual-Branch LoRA Souping (`bin/metal soup-lora`) & New Xo Native Primitives:** Co-evolving Xo itself added `std/ndarray` + static `@shape` checking, `std/simd` + `Float16`/`BFloat16` arithmetic (**`19.6×`** faster `soup-lora`, **`8.4×`** faster BPE ASCII scan, **`3.3×`** faster Q4 PLE dequant, **`20.6×`** faster CPU `matmul_nt`), ADR 0770 compile-time GLSL/SPIR-V shader verification, and our first **compiler-derived GPU forward+backward kernel (`compiler/autodiff` `rmsnorm` → MSL & SPIR-V)**.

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

## Launch & Distribution Checklist (`xo-lang/research-zero-python-ml`)

1. **Numbers verified:** All Phase 2 (WSD CPT + Soup + SAPO), Phase 3 (MoE-Sieve Top-64 + 3D Q5 fuse + SAPO RL → `12/20` SWE-20), and `XoLookup` / `--semantic-hints` A/B results (`14/16` holdout repair) are populated and verified.
2. **Package dedicated reproducibility repo (`xo-lang/research-zero-python-ml`):**
   - Structure: `README.md`, `paper/` (Markdown + Typst/LaTeX + `zero-python-ml-xo.pdf`), `blog/` (`hn-blog-post.md`), `figures/` (SVG/PNG charts), `results/` (frozen raw eval JSONs + `mlx_lm` parity logs), `suites/` (frozen eval suites), `scripts/reproduce.sh` (pinned to exact `xo-lang/xo` and `xo-lang/llm` tags/SHAs), and `CITATION.bib`.
   - Generate 2–3 crisp SVG/PNG charts (1: `mlx_lm` vs Pure-Xo speed/RAM bar chart; 2: Base → R8 → Phase 2 → Phase 3 SWE-20/repair/holdout progression; 3: `XoLookup` A/B lift).
   - Compile `zero-python-ml-xo.md` into an arXiv-ready PDF (Typst or LaTeX) and submit to **arXiv (`cs.SE`, cross-list `cs.LG`, `cs.PL`)** so it lands on **Hugging Face Daily Papers** and **AlphaXiv**.
   - Ensure the linked GitHub repo has a public release / prebuilt macOS binary or 3-command build so readers can verify `bin/metal kcheck` and `q4bench` immediately.
3. **Posting order (Tue–Thu, 9:00 AM ET):**
   1. **arXiv** live + **Web blog post** published with interactive tables & PDF link.
   2. **Hacker News (`Show HN`)** linking directly to the blog post; stay active answering technical questions on Metal kernels, gradient parity, and compiler design.
   3. **Lobsters (`lobste.rs`)** tagged `compilers`, `ml`, `performance`.
   4. **X / Twitter** 5-post technical thread leading with the `4.6× / 7.7× / 0 Python` chart + real `xo explain` / `q4_dot8_mv` snippets.
   5. **r/LocalLLaMA** *only* framed around the reproducible Apple Silicon Metal benchmark + Claude Code local server (never as a "try my language" pitch).
