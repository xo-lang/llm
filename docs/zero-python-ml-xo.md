# One Language, Zero Python: Co-Designing an AI-Built Compiled Language and Native GPU Stack to Train and Serve a 35B MoE LLM

> **Research Report (v1.3)** — Technical write-up of our zero-Python ML stack (`xo-lang/llm`), covering paired 3-round benchmarks against `mlx==0.32.5` + `mlx-lm==0.32.3.dev26`, Metal 4 engine upgrades (opt-in `--fast-sft 1` beating `mlx 0.32.5` at both `T=512` and `T=2048`, pipelined `fuse-lora` at `19.7s`, `#1839` `float4` compiler-derived kernels `32/32 PASS`, `--kl-beta` full-vocabulary Forward-KL SFT anchoring, native MTP speculative decoding, `1,383×` RL rollout-vs-trainer logprob parity fix, `42.9×` parallel GPU vocab sampler, and NVFP4 4-bit KV cache + FP8 QSA indexer + MTP integration), Phases 2–6 (through full-stdlib + `xo-lang/x` `18.98M`-token CPT, `p6-moe-unified`, strictly-blind Go-vs-Xo twin benchmarks, and `reasoning_effort` + Best-of-4 ablations), and controlled Compiler-as-Oracle (`XoLookup` + `xo explain` + `xo query api --text`) ablations. All code and receipts live in this repository (`bench/results/`).

---

## Abstract

Modern machine learning suffers from a deeply entrenched *two-language problem*: orchestration, data pipelines, tokenizers, HTTP servers, evaluation harnesses, and training loops are written in dynamic Python, while performance-critical compute is delegated to opaque C++/CUDA/Metal frameworks. This split imposes a heavy reliability and efficiency tax—type mismatches, silent `None` coercions, framework graph-tracing traps, and serialization bugs routinely surface hours into a GPU run, while runtime abstraction layers bloat memory and cap throughput.

Historically, replacing the two-language ML stack with a single compiled systems language faced two insurmountable barriers: (1) the engineering cost of building a compiler, standard library, GPU runtime, API server, and agent harness from scratch, and (2) the *cold-start problem*—frontier and open-weight LLMs cannot write a brand-new programming language absent from their pretraining corpora.

We demonstrate that both barriers have fallen. Using **Xo**—a statically typed, effect-tracked, deterministically tested compiled systems language co-built with frontier AI—we construct an end-to-end, **zero-Python (`0` `.py` files)** LLM stack (`xo-lang/llm`) spanning Apple Silicon Metal and cross-platform Vulkan inference, continuous batched decoding, native Metal autograd/LoRA/RL training, single-pass 64-byte-aligned 2D+3D GPU LoRA fusion, Anthropic/OpenAI API serving, and a standalone coding-agent harness.

On Apple Silicon (`Qwen4-35B-A3B-MLX-4bit`, `r=32`, 40 layers, 256 MoE experts, 504 dense LoRA tensors), our pure-Xo native Metal trainer (`bin/metal`) achieves **`0.78%` (`T=128`) / `1.50%` (`T=512`) global gradient-norm parity** across all 504 adapter tensors against Apple's latest M5 NAX **`mlx==0.32.5` + `mlx-lm==0.32.3.dev26`** (paired benchmark with custom chunkwise WY DeltaNet in `mlx_lm`), **beats `mlx 0.32.5` warm SFT latency at both `T=512` (`732 ms` vs. `760–822 ms`; `11.38s` vs. `30.84s` total 8-step wall = `2.71×` faster end-to-end) and production length `T=2048` (`2,167 ms` vs. `2,982 ms` = `1.38×` faster)** via opt-in `--fast-sft 1` (`max |Δloss| <= 0.0124`) while keeping total peak memory **`~1.5×–1.8×` lower (`3.62 GB` / `7.42 GB` process dirty footprint above `21.4 GB` zero-copy mmap weights vs. `38.0–38.8 GB` / `44.45 GB` footprint in `mlx 0.32.5`; `21.7–25.3 GB` wired GPU memory)**, beats `mlx_lm.fuse` by **`2.95×` in wall time and `21.5×` in peak memory** on 7-shard 35B LoRA fusion (**`19.7s` / `1.46–1.72 GB`** single-pass with 64-byte alignment vs. `58.0s` / `36.27 GB` unaligned; **`40.5s`** even with 40 extra 3D Q5 MoE tensors), achieves **`97.85%` rollout-vs-trainer RL top-1 parity (`schulman_kl = 0.0122`, `--fast-sft` disabled on RL)**, supports **`--kl-beta` full-vocabulary Forward-KL anchoring** on `train-q4-lora` at zero extra `[lm_chunk, V]` VRAM for anti-forgetting frontier distillation, and speeds up 98-task end-to-end evaluation **`2.80×–2.90×`** when moving `bin/metal serve` from serial (`34.3 min`) to continuous-batched decoding (`11.8 min`). On the inference side, we land native Qwen4 **MTP speculative decoding** (**`1.76×`** English / **`1.67×`** Xo decode at `100%` exact greedy parity), a **2-stage parallel Metal vocab sampler** (**`42.9×`** faster at `B=8` on `248,320` vocab), and an opt-in **NVFP4 4-bit KV cache + FP8 QSA indexer** integrated directly with MTP (**`3.56×`** smaller dense KV, **`3.05×`** smaller QSA KV, **`-7.36 GB`** at 64K `B=8`, `128/128` exact greedy parity across `K=1..4`). Extending native Metal training to **MoE-Sieve Top-64 Routed-Expert LoRA** (`switch_mlp.down_proj`, `r=8`), we find that just **25% of routed experts (64 / 256 per layer) capture `72.3%` of all routing mass on Xo 0.58**, matching 300-step dense-spine CPT (`0.8256`) within `0.0004` at step 180 (`0.8260`), beating it decisively by step 240 (`val_loss = 0.8164`, **`≥1.25×` sample efficiency**), and driving strictly held-out `val_loss` down to **`0.7754`** in Phase 6 (`18.98M` `0`-error tokens including the public 30-repo `xo-lang/x` monorepo) with zero inference overhead after 2D Q8 + 3D Q5 GPU fusion. Finally, we close the bootstrapping loop: entirely within this zero-Python stack, we adapt `Qwen4-35B-A3B` to Xo 0.58—a language unseen during pretraining. Our strictly-blind SWE champion **`p4-moe-soup`** lifts real `xo/std/` SWE-bench **6×** from **`2/20` (`10%`) → `12/20` (`60.0%`, `19/20` compile, `322` tools)** alongside `18/28` `eval_xo`, `26/28` (`92.9%`) `eval_xo_repair`, `6/6` `eval_xo_agent`, and `9/20 → 17/20` on a strictly-blind Go-vs-Xo twin suite (`18/20 → 20/20` in Go). Expanding CPT to full `xo/std/` plus `xo-lang/x`, our Phase 6 unified checkpoint **`p6-moe-unified`** reaches **`14/20` (`70.0%`, `14/14` compile→pass, up `+65 pp` from `1/20` Base) → `17/20`** on strictly-blind Xo-20 (with `18/20 → 19/20` on blind Go-20; `p6-moe-soup` holds `19/20 → 20/20`, no measurable Go forgetting), `17/28 → 23/28` `eval_xo`, `12/16 → 16/16` dev `eval_holdout`, `6/6` `eval_agent`, and `14/20` (`70.0%`, non-blind full-stdlib CPT) on `SWE-20 --tdd`. Co-evolving Xo itself alongside the stack, we further land `std/ndarray` + static `@shape` checking (ADR 0794), `std/simd` + exact `Float16`/`BFloat16` arithmetic (ADR 0795, `3.3×–20.6×` CPU speedups), compile-time GLSL/SPIR-V shader verification (ADR 0770), compiler-derived `float4` GPU training kernels (`compiler/autodiff` → MSL & SPIR-V, `32/32` parity `<= 5e-7`, 16/32 faster than hand-written MSL, 0 rows >12% slower), and default-on OS-level workspace write-confined + network-denied agent and eval sandboxing.

---

## 1. Introduction: The Two-Language Tax and the End of the Cold-Start Barrier

Every practitioner who has run multi-hour post-training loops in Python recognizes the failure mode: a run trains cleanly for 300 steps, enters validation or checkpoint saving, and crashes with `AttributeError: 'NoneType' object has no attribute ...`, an unchecked dictionary key, a silently broadcast shape mismatch, or a framework-specific graph fallback that exhausts GPU command buffers. Even when the script finishes, subtle bugs—such as supervising prompt tokens, mis-transposing LoRA tensors on save, or failing to flush/normalize an API field—go undetected until expensive downstream evaluations regress.

Attempts to unify ML under one compiled language have historically stalled for two reasons:
1. **Ecosystem build cost:** Building a compiler, package manager, standard library, safetensors/GGUF loader, BPE tokenizer, HTTP/SSE server, GPU compute kernels, autograd engine, and agent harness normally requires large engineering teams over years.
2. **LLM cold-start penalty:** Because modern software engineering increasingly relies on coding models, any language absent from pretraining corpora starts at a massive productivity disadvantage.

Our work tests a different hypothesis: **frontier models are now strong enough to co-design and build a compiled systems language optimized specifically for both human clarity and AI-assisted correctness—and that language can in turn train open-weight local models to write it natively, with zero Python anywhere in the loop.**

### Contributions
1. **An AI-native compiled language blueprint (Xo 0.58):** We identify the concrete compiler properties that catch ML-pipeline bugs *before* GPU execution and accelerate agentic coding—explicit effect tracking (`uses`), strict separation of `Option` (`T?`) and `Result` (`T ! E`), deterministic concurrency/testing, sub-second `xo check`/`xo test`, and built-in semantic query primitives (`xo doc`, `xo explain`, `xo def`, `xo refs`, `xo query`, `xo mcp`).
2. **A complete zero-Python LLM stack (`xo-lang/llm`):** Native Metal (Apple Silicon) and zero-SDK Vulkan (Windows/Linux) inference, continuous batched decoding (`Q4Slot` + `Q4.step_many`), native Metal autograd + LoRA+ + WSD Model Souping + SAPO/GRPO RL + MoE-Sieve routed LoRA + GPU fusion, and a standalone coding-agent harness.
3. **Head-to-head systems benchmarks & numerical parity:** Measured speed, memory, and 504-tensor gradient parity against optimized Python `mlx_lm` on a 35B hybrid Gated-DeltaNet + 256-expert MoE model.
4. **Empirical study of bootstrapping an unseen language:** Full progression across SFT, Continued Pretraining (CPT), Dual-Branch WSD Model Souping, MoE-stable RL (KL-GRPO / SAPO), Routed-MoE LoRA, harness design, and compiler-as-oracle (`XoLookup`) ablations—including honest negative results.

---

## 2. Why Python Fails Mid-Run (and What an AI-Optimized Language Fixes)

### 2.1 Real Failure Modes Eliminated at Compile Time

During our transition from an early Python `mlx_lm` pipeline to a 100%-pure-Xo stack, we documented recurring classes of failures that Python either catches only at runtime or masks silently:

| Failure Class | What Happens in Python ML Stacks | How Xo Catches It Before GPU Launch |
| --- | --- | --- |
| **Hidden framework dispatch fallbacks** | In `mlx_lm`, `qwen3_5.py` silently invoked `gated_delta_update(..., use_kernel=not self.training)`, falling back to a per-token loop during `model.train()` and exhausting macOS Metal's 499,000-buffer limit mid-run. | Metal kernels are explicitly compiled, contract-checked against every kernel name in `*_test.xo`, and dispatched directly—no hidden autograd graph fallback exists. |
| **Late-run `None` / I/O crashes** | A missing dict key or `None` path inside checkpoint export or eval aggregation crashes after hours of training. | Strict static `Option` (`T?`) vs. `Result` (`T ! E`) with distinct operators (`??` vs. `?? e =>`); unchecked error paths fail `xo check` in `<1s`. |
| **Unintended side effects / non-determinism** | Evaluation runners or data builders accidentally touch network/disk/wall-clock or race across worker threads. | Explicit effect system (`uses (fs.read, fs.write, net.dial, ffi)`) and deterministic test scheduler; `xo test` flags data races and unchecked `Mutex` lock-then-act patterns (`XO0804`). |
| **Dependency & environment rot** | Broken venvs, mismatched `mlx`/`torch`/`transformers`/`numpy` wheels, Python GIL bottlenecks during rollout collection. | Single static native binaries (`bin/metal`, `bin/vulkan`, `bin/train`, `bin/agent`) built directly with `xo build`; true parallel threads via structured `scope` + `Chan`. |
| **Silent kernel gradient bugs** | Custom backward passes fail silently or diverge only after 100 training steps. | Built-in real-GPU finite-difference gradient parity tests (`train_ops_test.xo`, `train_q4_ops_test.xo`) run via `xo test --real` verifying every Metal backward kernel to `< 1e-3`. |

### 2.2 Compiler-as-Oracle: Designing Language Tooling for AI Agents

A key finding of our project is that **optimizing a language for AI is less about minimalist syntax and more about high-signal, low-latency compiler feedback**. Xo 0.58 provides five primitives that directly amplify both frontier and 35B local coding agents:
1. **Sub-second `xo check` + `xo test` (~150–300 ms warm):** Fast enough to run *automatically inside every `Edit`/`Write` tool call* (`agent/tools.xo`), eliminating 6–12 wasted `Edit → Bash("xo test")` turns per SWE task.
2. **Diagnostic explanations with concrete fixes (`xo explain XO####`):** Every error code carries a concise rule, minimal failing example, and minimal fix—allowing automatic enrichment of `xo check FAILED` output in ~15 ms.
3. **Live API signatures from the exact compiler on disk (`xo doc std/NAME`, `xo doc Type`):** Eliminates API drift and hallucinated method names without relying on stale RAG indices.
4. **Line-oriented semantic queries (`xo def`, `xo refs`, `xo query callers/effects/type/api`, `xo symbols`):** Compact, grep-friendly answers resolved by the type-checker across stdlib and local modules.
5. **Native MCP & warm daemon (`xo mcp`, `xo serve`):** First-class JSON-RPC 2.0 semantic tools callable by any harness (Claude Code, Codex, `bin/agent`).

---

## 3. Architecture of the Zero-Python Stack (`xo-lang/llm`)

```mermaid
flowchart LR
  subgraph Data["1. Data & Rollouts (train/, pure Xo)"]
    CPT["Clean Xo 0.58 CPT Corpus\n(spec + stdlib + llm)"]
    Drills["Verified Unhinted Drills\n& Compiler-Repair Pairs"]
    SWE["Git-Mined FAIL-TO-PASS\nSWE Commits + G=4 Rollouts"]
  end

  subgraph Engine["2. Native GPU Engine (engine/metal & engine/vulkan)"]
    Train["train-q4-lora / train-q4-grpo\n(LoRA+, WSD, SAPO, MoE-Sieve)"]
    Soup["soup-lora (Exact FP32 ΔW)\n& fuse-lora (64B-Aligned Q4/Q5/Q8)"]
    Serve["Continuous-Batched Serve\n(Q4Slot + Q4.step_many)\nOpenAI + Anthropic APIs"]
  end

  subgraph Harness["3. Coding Agent & Eval (agent/, train/)"]
    Agent["bin/agent (9-Tool Coding Profile:\nAuto-Test Edit, XoLookup, Meter)"]
    Eval["Canonical 5-Suite Executable Eval\n(98 Tasks: Pass@1, Repair, Holdout, Agent, SWE-20)"]
  end

  CPT --> Train
  Drills --> Train
  SWE --> Train
  Train --> Soup --> Serve
  Serve --> Agent --> Eval
  Eval -->|"Audit Failures +\nHarvest Verified Traces"| SWE
```

Key systems design choices in `engine/metal/`:
- **Single-command-buffer 40-layer forward + activation-checkpointed backward:** Reuses one shared layer scratchpad across all 40 layers, keeping process dirty memory footprint at **`3.10 GB` (`T=512`) / `7.41 GB` (`T=2048`)** above the `21.4 GB` zero-copy mmap model (total wired GPU RAM **`22.5–23.4 GB`** during full CPT/GRPO runs, vs. **`38.75 GB` / `44.45 GB`** process footprint in `mlx 0.32.5`).
- **Chunked masked `lm_head`:** Gathers only supervised positions (`mask > 0`) before projecting through `[T, 248,320]`, skipping `70–85%` of wasted prompt-token `lm_head` compute in SFT/GRPO and saving `>3 GB` of GPU RAM at `max_len=2048`.
- **Expert-grouped Q4/Q5 MoE kernels:** Groups active `(token, k)` slots by expert via `q4_moe_group`, reading each active expert weight **once** per batch instead of `8×–16×`.
- **Scalar-register unrolled multi-vector decode (`Q4.step_many`):** Explicitly unrolls `B = 2, 3, 4` into scalar SIMD registers inside `q4_dot8_mv` to prevent Metal thread-private stack spills (`195 → 281.4 agg tok/s` at `B=4`, `2.09×` over `B=1`), paired with per-conversation `Q4Slot` GPU KV/DeltaNet state swapping (`~1.05 GB/slot` at 64K context).
- **Single-pass 64-byte-aligned GPU LoRA fusion (`fuse-lora`) & Exact FP32 LoRA Model Souping (`soup-lora`):** Eliminates external fusion/alignment scripts and enables zero-cross-term convex `ΔW` merging (`α·ΔW₁ + (1−α)·ΔW₂`) in `<1s` before a single final Q8/Q5/Q4 fuse.
- **Native Qwen4 MTP speculative decoding (`q4_mtp.xo`), NVFP4 4-bit KV cache + FP8 QSA indexer (`XO_Q4_KV=nvfp4`), and parallel 2-stage Metal vocab sampling (`gpu_sample.xo`):** Packs only the 31 `mtp.*` tensors into a reusable `518 MB` sidecar (`bin/metal pack-q4-mtp`), unifies single-token and batched verification reduction order (`k_hc_down_mv`, `k_bflin_mv`) so speculative verification maintains **`100%` exact greedy parity (`0` mismatches)** under both FP16 and NVFP4 KV caches, and parallelizes `top_k`/`top_p` sampling across 64 threadgroups on the `248,320` vocabulary.

---

## 4. Systems Performance & Numerical Parity vs. Python `mlx_lm`

All measurements on Apple Silicon (M5 Ultra) with identical `Qwen4-35B-A3B-MLX-4bit` weights (`r=32`, 40 layers, 256 MoE experts, 504 LoRA tensors = `38.80M` params), identical pre-tokenized Xo 0.58 rows, and identical initial adapters across **3 alternating rounds** against Apple's latest M5 NAX **`mlx==0.32.5` + `mlx-lm==0.32.3.dev26`** (with our differentiable chunkwise WY DeltaNet patch so `mlx_lm` runs at peak speed; full receipt in `bench/results/qwen4-35b-train-vs-mlx-lm-2026-12-08.md`):

| Benchmark (`Qwen4-35B-A3B-MLX-4bit`, `r=32`, 504 tensors) | `mlx==0.32.5` + `mlx_lm` *(BF16 acts, chunkwise WY)* | Pure-Xo Native Metal (`bin/metal`, `--bf16-ckpt 1 --fast-sft 1`) | Comparison |
| --- | --- | --- | --- |
| **504-tensor global grad parity (`T=128` / `T=512`)** | `gnorm = 1.5866` / `0.8152` (BF16) | **`gnorm = 1.599` / `0.803` (FP32)** | **`0.78%` / `1.50%` parity** |
| **Warm SFT step (`T=512`, paired)** | `760–822 ms` *(cold st-1: `8.2–11.8s`; `12–13s` load)* | **`732 ms`** *(R3 warm: `714–760 ms`; `11.38s` vs `30.84s` 8-step wall)* | **`1.04×–1.12×` faster/step**, **`2.71×` faster 8-step wall** |
| **Warm SFT step (`T=2048` / `~1,850` tok)** | `2,982 ms` *(3-rd fair median: `2.84–3.15s`; cold st-1: `10.8–16.9s`)* | **`2,167 ms`** *(R3 warm: `2,034–2,264 ms`; `28.40s` 7-step wall)* | **`1.38×` faster/step** |
| **Process dirty memory footprint (`/usr/bin/time -l`, `T=512` / `T=2048`)** | `38.0–38.8 GB` / `44.45 GB` *(MLX GPU peak: `34.0` / `36.23 GB`)* | **`3.62 GB` / `7.42 GB`** *(above `21.4 GB` mmap weights; `21.7–25.3 GB` wired)* | **`~1.5×–1.8×` less total peak RAM**, **`6.0×–10.5×` smaller dirty footprint** |
| **35B 7-shard LoRA fuse (`252` Q8 tensors)** | `58.0s` (`36.27 GB` footprint, unaligned) | **`19.7s`** (`1.46–1.72 GB` footprint, **64-byte aligned**) | **`2.95×` faster**, **`21.5×` less RAM**, incl. 64B alignment + 3D Q5 MoE (`40.5s`) |

*(Note on precision boundary & `mlx` evolution: Apple's M5 NAX Metal 4 release in `mlx==0.32.5` dramatically accelerated BF16 `mlx_lm` steps compared to earlier pre-NAX builds (`10.04s → 0.76s` at `T=512`). By combining opt-in `--fast-sft 1` FP16-staged M5 NAX Q8/MoE forward + GQA-shared NAX FlashAttention with shared exact-FP32 8-SG SMEM DeltaNet (`2.67×`), zero/add kernel fusion (`367×`), and `#1839` `float4` compiler-derived row kernels, Pure-Xo `bin/metal` beats `mlx==0.32.5` at both `T=512` and `T=2048` with `max |Δloss| <= 0.0124` (5-step receipt in `bench/results/qwen4-35b-fast-sft-speedup-2026-12-08.md`), while keeping exact FP32 forward math enforced on `train-q4-grpo` / `q4-rl-parity` (`97.85%` top-1 / `0.0122` KL parity) and exposing `--kl-beta` full-vocabulary Forward-KL anchoring on `train-q4-lora`.)*

#### Pure-Xo Serving, Speculative Decode, KV Compression & Training Kernel Receipts (`bin/metal`, M5 Ultra)

| Pure-Xo Engine Benchmark | Baseline (`bin/metal`) | Upgraded (`bin/metal`) | Gain / Parity |
| --- | --- | --- | --- |
| **Inference prefill (`pp512`, 35B Q4)** | `2,083.6 tok/s` (pre-NAX) | **`3,141–3,229 tok/s`** (M5 NAX `matmul2d`) | **`1.51×–1.55×`** |
| **Continuous batched decode (`B=1 → B=4 → B=8`)** | `136.3 tok/s` (`B=1`) | **`355.6 tok/s`** (`B=4`) / **`418.5 tok/s`** (`B=8`) | **`2.61×` / `3.07×`** |
| **Native MTP speculative decode (FP16 KV, `K=2`/`K=3`)** | `92.6` (En) / `84.2` (Xo) `tok/s` | **`162.8`** (En) / **`140.5`** (Xo) `tok/s` | **`1.76×` / `1.67×`** (`100%` greedy parity) |
| **Opt-in NVFP4 4-bit KV + FP8 QSA + MTP (`XO_Q4_KV=nvfp4`)** | `1,408 MB/slot` (64K dense) / `3,520 MB` (128K QSA) | **`396 MB/slot`** (64K) / **`1,155 MB/slot`** (128K); `133.3 tok/s` En (`K=3`) | **`3.56×` / `3.05×` less KV RAM**, **`1.34×`** decode (`128/128` parity) |
| **64K 8-slot continuous batch (`B=8`, FP16 → NVFP4 KV)** | `10,240 MB` KV / `324.1 agg tok/s` | **`2,880 MB` KV / `349.0 agg tok/s`** | **`-7.36 GB` KV RAM, `+7.7%` faster** (`68/68` parity) |
| **Parallel 2-stage Metal vocab sampling (`248,320` vocab)** | `1,004 us` (`B=1`) / `6,997 us` (`B=8`) | **`159 us` (`B=1`) / `163 us` (`B=8`)** | **`6.32×` / `42.93×` faster** (`100%` CPU parity) |
| **RL rollout-vs-trainer parity (`bin/metal q4-rl-parity`)** | `pos=0 max_logit_diff = 0.568` (BF16 MoE/router) | **`0.00041`** (`pos=0`); **`97.75%`** top-1 (`KL=0.0137`, `T=1024`) | **`1,383×` tighter logits** (`642×` at L39) |
| **35B `T=2048` Q4/Q8 NAX training step (`train-q4-lora`)** | `5,211.8 ms` GPU (`bwd_q8_dx`: `501 ms`, `down_q5`: `247 ms`) | **`4,615.4 ms` GPU** (`bwd_q8_dx`: `202 ms`, `down_q5`: `168 ms`) | **`-596 ms/step` (`1.13×`; `2.47×` / `1.47×` target)** |
| **Full 98-task 5-suite + SWE-20 eval (64K ctx)** | `34.3 min` (`bin/metal serve`, `S=1, W=1`) | **`11.8–12.25 min`** (`bin/metal serve`, `S=4, W=4/4/4`, `24–26 GB`) | **`2.80×–2.90×`** |

Every backward and RL kernel (`bwd_ce_loss`, `bwd_grpo_loss`, `SAPO`, `bwd_rmsnorm`, `bwd_swiglu`, `bwd_gated_deltanet`, `bwd_q4_moe_*`, `fuse_affine_q`, `soup-lora`) is gated by real-GPU finite-difference numerical parity tests (`< 1e-3` max abs error) executed via `xo test --real`. All receipts live under `bench/results/qwen4-35b-*-2026-12-08.md`.

---

## 5. Bootstrapping an Unseen Language: Model & Harness Progression

We evaluate every checkpoint on a frozen, zero-leakage **98-task executable benchmark** (`training/run_q4_5suite.sh`):
1. **`eval_xo` (28 tasks):** Single-shot Pass@1 Xo 0.58 code generation verified by `xo check && xo test`.
2. **`eval_xo_repair` (28 tasks):** Pass@2 single-turn repair given real `xo check` / `xo test` diagnostics.
3. **`eval_xo_holdout` (16 tasks):** Strictly unseen Xo 0.58 tasks covering stdlib modules and error/effect combinations.
4. **`eval_xo_agent` (6 tasks):** Multi-turn agentic coding inside real Xo modules.
5. **`SWE-20 --tdd` (20 tasks):** Real historical FAIL-TO-PASS bug-fix commits mined from `xo/std/` (strictly excluded from all CPT, SFT, and RL training data by `id`, `sha[:10]`, and `module+subject`).

### 5.1 End-to-End Progression (`Qwen4-35B-A3B-MLX-4bit`, Canonical Eval)

| Milestone | `eval_xo` (28) | `eval_xo_repair` (28) | `eval_xo_holdout` (16) | `eval_xo_agent` (6) | `SWE-20 --tdd` (20) | Key Lever |
| --- | --- | --- | --- | --- | --- | --- |
| Base `Qwen4-35B-A3B-MLX-4bit` | `9/28` | `15/28` | `6/16` | `4/6` | `2/20` (`10%`) | Unadapted baseline |
| `R3` (Pure-Xo Balanced GRPO) | `14/28` | `21/28` (`24` comp) | `8/16` | `6/6` | `5/20` (`19` comp) | Chunked `lm_head`, `max_len=2048` |
| `R4` (Drill Polish) | **`16/28`** | `22/28` (`24` comp) | `8/16` | `6/6` | `6/20` (`16` comp) | Verified drills + SWE anchors |
| `R7b` (Unhinted Diverse SFT) | `13/28` | `23/28` (`26` comp) | **`11/16`** | `6/6` (`35t`) | `7/20` (`18` comp) | Stripped API hints (`lr=8e-5`) |
| `R8` + Upgraded Harness | `14/28` | **`24/28`** (`26` comp) | `10/16` | **`6/6` (`34t`)** | `9/20` (`45%`, `18` comp) | KL-GRPO + auto-test `Edit` + 5 guards |
| `Phase 2` (`p2-soup`: WSD CPT + Dual-Branch Soup) | `5/28` | `14/28` | `6/16` | `6/6` (`35t`) | `10/20` (`50%`, `383` tools) | Base → CPT (`LoRA+ 8×`) → Exact Soup + `XoLookup` |
| `Phase 2 + SAPO RL` (`p2-sapo`, RLOO + Compact) | `7/28` | `16/28` | `7/16` | `6/6` | `8/20` (`17` comp, **`329` tools**) | SAPO + Dr. GRPO + DeepSWE filter; 1st `std/mime` |
| `Phase 3` (`p3-moe-soup`: MoE-Sieve Top-64 `r=8`) | `8/28` | `18/28` | `8/16` | `6/6` (`37t`) | `10/20` (`50%`, **`18` comp**, `344t`) | Top-64 routed `down_proj` (`72.3%` mass) + 3D Q5 fuse |
| `Phase 3 + SAPO RL` (`p3-moe-sapo`) | `9/28` | `20/28` *(`21/28` w/ hints)* | `9/16` *(`14/16` repair+hints)* | `4/6` | `12/20` (`60.0%`, `353t`) | 2D+3D MoE-Sieve SAPO RL + EMA `kl_stop` (`404s`) |
| **`Phase 4` (`p4-moe-soup`: SWE Champion)** | **`18/28` (`64.3%`)** | **`26/28` (`92.9%`, `27` comp)** | `8/16` | **`6/6` (`37t`)** | **`12/20` (`60.0%`, `19` comp, `322t`!)** | MoE-Sieve CPT + anti-habit drills + 2× repair + Exact Soup |
| **`Phase 4 + Paced SAPO` (`p4-moe-sapo`)** | `18/28` (`64.3%`) | `25/28` *(**`26/28`** w/ hints)* | `9/16` *(**`16/16` = `100%`** repair+hints!)* | **`6/6` (`37t`)** | `10/20` (`18` comp, `0` len) | 54-st paced SAPO (`lr=4e-6`, `kl=0.005–0.011`) |
| **`Phase 5` (`p5-moe-soup`: +160 CPT + Clean Audit)** | `19/28` (`67.9%`) | `23/28` (`82.1%`, `24` comp) | `11/16` *(dev)* | **`6/6` (`32t`!)** | `10/20` (`50.0%`, `17` comp) | 400-st MoE-Sieve CPT (`0.7913` val, `23.4 GB`) + clean audit |
| **`Phase 5 + Bug-Free SAPO` (`p5-moe-sapo`)** | **`20/28` (`71.4%`!)** | `25/28` (`89.3%`, `26` comp) | `11/16` *(dev; **`16/16`** w/ hints)* | **`6/6` (`40t`)** | `8/20` (`40.0%`, `17` comp) | 80-st bug-free paced SAPO (`kl_ema=0.0125`); **`19/20` blind Xo** |
| **`Phase 6` (`p6-moe-soup`: Full Stdlib + `xo-lang/x`)** | `18/28` (`64.3%`) | `23/28` *(`25/28` hints)* | **`12/16` (`75%`!)** *(`16/16` hints)* | `4/6` | `13/20` (`65.0%`, `19` comp) *(full-stdlib)* | `18.98M`-tok CPT (`0.7754` val, `22.5 GB`) + 40 `xo-lang/x` SWE tasks |
| **`Phase 6 + FP32-Parity SAPO` (`p6-moe-sapo`)** | `16/28` (`57.1%`) | `22/28` *(`24/28` hints)* | `11/16` *(`16/16` hints)* | `5/6` | **`14/20` (`70.0%`, `19` comp)** *(full-stdlib)* | 48-st FP32-parity SAPO (`321.5s`, NVFP4 `fast 8`, fresh Pool B) |
| **`Phase 6 Unified` (`p6-moe-unified`: `0.50·soup + 0.50·sapo`)** | `17/28` (`60.7%`) | `23/28` *(`23/28` hints)* | **`12/16` (`75%`!)** *(`16/16` hints)* | **`6/6` (`43t`!)** | **`14/20` (`70.0%`, `19` comp, `0` len)** *(full-stdlib)* | Exact half-scale fuse (`--scale 1.0` on `p6-moe-soup`); best all-around |

*(All checkpoints evaluated with `0` server errors. Note on scientific hygiene: from Phase 5 onward, `eval_xo_holdout` is treated as a dev suite because Phase 5 drills targeted its error classes; in Phase 6, full `xo/std/` was intentionally added to CPT to match Go's full-stdlib pretraining parity—plus 30 verified Go→Xo repos in `github.com/xo-lang/x` (`112,531` lines, `893` tests)—so Phase 6 `SWE-20` is labeled full-stdlib/non-blind, while `p4-moe-soup` (`12/20`) anchors strictly-blind `SWE-20` and `eval_blind_xo_20`, `eval_blind_go_20`, and `xo058_val_fast` remain 100% strictly blind throughout. Across rounds, **18 of 20 distinct real `xo/std/` SWE commits (`90.0%`)** have been solved end-to-end; on `p6-moe-unified` alone, greedy FP16 (`14/20`) + NVFP4 Best-of-4 (`13/20` Selected = `13/20` Oracle, `100%` blind TDD selector precision) solve **`16/20` (`80.0%`)** distinct commits.)*

### 5.1b Strictly-Blind Go-vs-Xo Twin Benchmark (Pretraining Ceiling & Zero-Forgetting Proof)

To rule out test-suite overfitting and measure both `Qwen4-35B-A3B`'s pretraining ceiling on a well-represented language (**Go**) and catastrophic forgetting after 400 steps of CPT + SFT + 80 steps of MoE-Sieve SAPO RL, we authored 20 brand-new strictly-blind unseen tasks in identical Go (`train/testdata/eval_blind_go_20.jsonl`) and Xo 0.58 (`train/testdata/eval_blind_xo_20.jsonl`) specifications **after Phase 5 training** (both verified `20/20` via `--verify-refs`; full receipt in `bench/results/qwen4-35b-blind-go-vs-xo-2026-12-07.md`):

| Model | Blind **Go-20** Pass@1 | Blind **Go-20** Pass@2 (`--repair`) | Blind **Xo-20** Pass@1 | Blind **Xo-20** Pass@2 (`--repair`) | Blind **Xo-20** Pass@2 (`--repair --semantic-hints`) | Xo vs. Go Parity (Pass@2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base `Qwen4-35B-A3B-MLX-4bit` | **`19/20` (`95%`)** | **`20/20` (`100%`)** | `1/20` (`5%`) | `5/20` (`25%`) | `6/20` (`30%`) | `30%` of Go |
| `p4-moe-soup` *(Phase 4)* | `18/20` (`90%`) | **`20/20` (`100%`)** | `9/20` (`45%`, `10` comp) | `16/20` (`80%`) | `17/20` (`85%`) | `85%` of Go |
| `p5-moe-soup` *(Phase 5)* | `18/20` (`90%`, `19` comp) | `19/20` (`95%`, `20` comp) | **`11/20` (`55%`, `12` comp)** | `15/20` (`75%`) | `17/20` (`85%`) | `89%` of Go |
| **`p5-moe-sapo`** *(Phase 5 Bug-Free SAPO)* | `18/20` (`90%`, `19` comp) | `19/20` (`95%`, `20` comp) | `11/20` (`55%`, `11/11` comp→pass) | **`17/20` (`85%`)** | **`19/20` (`95%`!)** | **`100%` parity (`19/20` = `19/20`)** |
| **`p6-moe-soup`** *(Phase 6 CPT+Soup, no RL)* | **`19/20` (`95%`)** | **`20/20` (`100%`)** | **`14/20` (`70%`, `14/14` comp)** | **`17/20` (`85%`)** | **`18/20` (`90%`)** | **`90%` of Go** (`+65 pp` vs Base) |
| `p6-moe-sapo` *(Phase 6 FP32-Parity SAPO)* | `18/20` (`90%`) | `19/20` (`95%`, `20` comp) | `13/20` (`65%`) | `16/20` (`80%`) | `16/20` (`80%`) | `84%` of Go |
| **`p6-moe-unified`** *(`0.50·soup + 0.50·sapo`)* | `18/20` (`90%`) | `19/20` (`95%`, `20` comp) | **`14/20` (`70%`, `14/14` comp)** | `16/20` (`80%`) | `17/20` (`85%`) | `89%` of Go (`+6/6` agent, `14/20` non-blind SWE) |

Leaving 192/256 routed experts per layer bit-exact untouched produces no measurable Go forgetting on `p6-moe-soup` (`19/20 → 20/20`, identical to base; `p6-moe-unified` is `18/20 → 19/20` with `20/20` compile, `-1` on `n=20`) while lifting strictly-blind unseen Xo from **`1/20` (`5%`) → `14/20` (`70.0%`, `+65 pp`, `14/14` compile→pass)** on Pass@1 and to **`17–19/20` (`85%–95%`)** on compiler-assisted Pass@2. **Blind-set provenance check:** Phase 6 CPT ingested only `.xo` source files (never `train/testdata/*.jsonl`), and automated substring checks confirm **zero matches** for any `eval_blind_*` task ID across all Phase 6 CPT, SFT, and SAPO training data files (`training/work/data/*p6*`). Receipts: `bench/results/qwen4-35b-blind-go-vs-xo-2026-12-07.md`, `bench/results/qwen4-35b-p6-2026-12-08.md`.

### 5.2 MoE-Sieve Top-64 Routed-Expert Efficiency (`Qwen4-35B-A3B`, Strictly Held-Out `xo058_val_fast.jsonl`)

Profiling `171,962` tokens of clean Xo 0.58 code (`bin/metal profile-moe --top-m 64`) revealed extreme routing concentration: **only 64 / 256 routed experts per layer (`25%`) capture `72.3%` of all token-expert routing mass across all 40 layers**. Attaching deterministic zero-atomic 3D LoRA (`r=8`) exclusively to those Top-64 `switch_mlp.down_proj` experts (while keeping `mlp.gate` frozen) beat dense-spine-only CPT at every held-out validation checkpoint (`32` strictly unseen `xo/std/` chunks)—matching step-300 dense (`0.8256`) within `0.0004` at step 180 (`0.8260`) and beating it decisively by step 240 (`0.8164`, **`≥1.25×` sample efficiency**), before extending to **`0.7913`** at step 400 in **`23.4 GB`** peak GPU memory with `--bf16-ckpt 1`:

| CPT Step | Phase 2 (Dense Spine Only, 252 Q8 LoRAs) | Phase 3/5 (+ MoE-Sieve Top-64 `r=8`, 252 2D + 40 3D) | Improvement |
| ---: | ---: | ---: | ---: |
| 60 | `0.8873` | **`0.8744`** | `-0.0129` |
| 120 | `0.8558` | **`0.8403`** | `-0.0155` |
| 180 | `0.8415` | **`0.8260`** *(within `0.0004` of step-300 dense)* | `-0.0155` |
| 240 | `0.8319` | **`0.8164`** *(beats step-300 dense by `-0.0092`)* | **`-0.0155`** |
| 300 | `0.8256` | — | **`≥1.25×` sample efficiency** |
| 400 *(Phase 5)* | — | **`0.7913`** (`23.4 GB` peak, `--bf16-ckpt 1`) | **`-0.0343` vs step-300 dense** |
| 480 *(Phase 6, `18.98M` tok)* | — | **`0.7754`** (`22.5 GB` peak, `--bf16-ckpt 1`) | **`-0.0502` vs step-300 dense** |

Single-GPU fusion (`bin/metal fuse-lora`, `q8=252, q5=40` across 7 shards in `62–74s`) keeps cold experts bit-exact untouched and introduces **zero inference latency overhead** (`q4bench`: `2,142 tok/s` prefill, `135.9 tok/s` decode, `21,443 MB` in-place).

### 5.3 Compiler-as-Oracle A/B (`XoLookup` + Auto `xo explain` + `xo query api --text` + Turn Meter)

Controlled ablations holding model weights constant isolate the value of Xo's built-in compiler semantic tooling:

| Experiment (Identical Weights) | Baseline (No Semantic Hints / Prior Harness) | + Compiler-as-Oracle (`XoLookup` / `--semantic-hints`) | Delta |
| --- | ---: | ---: | ---: |
| `R8` — `eval_xo_holdout --repair` (16 unseen) | `12/16` (`75.0%`) | **`13/16` (`81.25%`)** | **`+1` (`+6.25 pp`)** |
| `p3-moe-sapo` — `eval_xo_holdout --repair` (16 unseen) | `13/16` (`81.25%`) | **`14/16` (`87.5%`)** | **`+1` (`+6.25 pp`)** |
| **`p4-moe-sapo` — `eval_xo_holdout --repair` (16 unseen)** | `13/16` (`81.25%`) | **`16/16` (`100.0%` PERFECT SCORE!)** | **`+3` (`+18.75 pp`!)** |
| `p3-moe-sapo` — `eval_xo --repair` (28) | `20/28` (`71.4%`, `21` comp) | **`21/28` (`75.0%`, `22` comp)** | **`+1` (`+3.6 pp`)** |
| **`p4-moe-sapo` — `eval_xo --repair` (28)** | `25/28` (`89.3%`, `26` comp) | **`26/28` (`92.9%`, `27` comp)** | **`+1` (`+3.6 pp`)** |
| Head-to-Head `SWE-20` on Identical `XoLookup` Harness | `R8`: `7/20` (`35%`) | `p2-soup`: `10/20` → **`p4-moe-soup`: `12/20` (`60.0%`, `322` tools)** | **`+5` (`+25 pp`)** |

**Key tooling insight:** Whole-module lookups must invoke `xo query api --text std/<mod>` (compact exact signatures) rather than `xo doc std/<mod>` (whose ~40-line Markdown `## Index` TOC crowds out definitions when truncated, which initially caused `-2` on `R8` `eval_xo_repair` before switching to `xo query api --text`). Keeping `xo doc <sym>` for single-symbol lookups and `xo query api --text` for modules produced monotonic gains across every model and pushed unseen holdout repair to a **perfect `16/16` (`100.0%`)** on `p4-moe-sapo`.

### 5.4 Co-Evolving the Language Itself: Native AI/ML Primitives Landed in Xo

Running this stack end-to-end surfaced four concrete language-level gaps, which we immediately closed directly inside `xo-lang/xo` (`1febba59c1`) and integrated into `xo-lang/llm` (`e9b3896` for `std/ndarray`/`std/simd`/`BF16`, `3bf9b1a` & `82d0551` for compiler-derived kernels, and `8a5535a` for agent sandboxing):

1. **`std/ndarray` + Compile-Time `@shape` Checking (ADR 0794):** Copy-on-write `NdArray[T: Packed]` & `QTensor` with zero-copy `.transpose()`/`.permute([0,2,1])`, static/symbolic shape diagnostics (`XO1530`–`XO1532`), replacing manual 2D/3D transpose loops in `fuse_lora.xo` and `train_q4.xo`.
2. **`std/simd` (NEON / SSE2 / LLVM) + Exact `Float16`/`BFloat16` Arithmetic (ADR 0795):** Measured Apple Silicon CPU speedups inside `xo-lang/llm`:
   - Dense CPU `matmul_nt`: **`20.58×`** (`391 us → 19 us`, `max_diff=2.07e-7`)
   - LoRA `soup-lora` blend: **`19.64×`** (`5,087 us → 259 us`, `diff=0.0`)
   - BPE tokenizer ASCII scan (`simd.find_non_ascii`): **`8.37×`** (`971 us → 116 us`)
   - Q4 PLE n-gram dequant (`BF16` scales/biases): **`3.33×`** (`802 us → 241 us`, `diff=0.0`)
3. **ADR 0770 GLSL `.comp` & Binary SPIR-V `.spv` Kernel Checking + `compiler/autodiff` (Verified Side-by-Side, `xo #1839` `float4` rows):** Extended compile-time GPU binding/push-constant checks to all `engine/vulkan/` shaders, wired a zero-Python autodiff drift check (`scripts/check_autodiff.sh` + `scripts/autodiff_derived.sha256` verifying 14 Metal + 9 GLSL compiler-derived kernels inside `scripts/check.sh`), and benchmarked all 32 compiler-derived Metal kernels (`16` at `T=512`, `16` at `T=2048`) side-by-side against their hand-written counterparts on M5 Ultra (`bench/results/derived_vs_handwritten_m5.txt`): **`32/32` PASS (`<= 2e-7` forward, `<= 5e-7` backward)**, with **`16/32` faster than hand-written MSL** (`bwd_softmax` `0.37×`, `bwd_rmsnorm` `0.42×`, `fwd_softmax` `0.52×`, `fwd_matmul` `0.65×`, `bwd_q4_grms` `0.75×`), **`12/32` within ±5%**, and **0 rows >12% slower** (worst row `1.12×` = `3 µs` on `fwd_rmsnorm` `25 vs 28 µs`, down from `2.97×` before `float4` row vectorization; full 35B `train-q4-lora --bf16-ckpt 1` receipts in `bench/results/train_q4_m5_nax.txt` and `qwen4-35b-fast-sft-speedup-2026-12-08.md`).
4. **Default-On OS-Level Subprocess Sandboxing & Policy Isolation (`agent/tools.xo`, `agent/policy.xo`, `train/eval_suite.xo`):** `bin/agent` sandboxes both `exec_bash` and verification/test runs (`xo check`/`xo test`, plus generated-code execution in `train/eval_suite.xo`) **by default** (`sandbox_bash: true`, opt-out via `--no-sandbox`), enforcing `(deny network*)` and workspace-confined `(deny file-write*)` via macOS Seatbelt `sandbox-exec` (fail-closed `unshare -r --net` on Linux), canonicalizing deepest existing ancestor directories against symlink write escapes, and ignoring security-sensitive fields (`allow_net`, `allow_external_writes`, `post_edit_cmd` sandbox bypasses) from untrusted repo `.xo-agent/policy.json` files.

---

## 6. High-Signal Engineering & Negative Results

Honest negative results were as valuable as positive wins:

1. **Hinted drills fail to generalize (`R7-SFT` vs. `R7b`):** Drill prompts that named exact stdlib functions kept SFT loss flat (`0.15 → 0.15`) and holdout stuck at `8/16`. Stripping API hints forced genuine recall and jumped unseen holdout `8/16 → 11/16` in one 11.5-minute run.
2. **Stacked sequential SFT fuse hops cause repair regression (`R9`, `R11`):** Chaining 8+ sequential Q8/Q4 LoRA fuse hops with unanchored SFT drove train loss to `0.0188` while dropping `eval_xo_repair` `24/28 → 18/28`. Staying in FP32 LoRA space across `Base → CPT → SFT → Exact Soup` and fusing **once** avoids cumulative quantization drift.
3. **Inference config must match training distribution (Phase 1 ablation):** Switching `R8` from canonical greedy (`effort=none, temp=0.0` on single-shot drills; `temp=0.0` on SWE-20) to `effort=high, temp=0.6, top_p=0.95` dropped `eval_xo` (`14→8/28`), `holdout` (`10→5/16`), `repair` (`24→22/28`), and `SWE-20` (`9→7/20`, `0 → 19` length truncations) because single-shot drills were trained in non-thinking mode.
4. **Harness scaffolding is a *crutch* (not a cage) at 3B active parameters:** Consistent with *Freehand* (`arXiv:2612.02442`, Microsoft Research, Dec 2026), which showed minimalist shell-only harnesses outperform prescriptive harnesses by `+5.1` pts on *frontier* models while prescriptive scaffolding still helps *weaker/smaller* models, adding auto-test `Edit`, in-memory `Checkpoint`, `LoopGuard`, `API Guard`, and wider mismatch snippets lifted identical `R8` weights from `7/20 → 9/20` SWE-20 while cutting tool calls `485 → 361`.
5. **Version-pure data beats larger stale-version mixtures (`p2v2` ablation):** Mixing `1,114` older `0.56`-era SFT rows into Phase 2 SFT lifted single-shot `eval_xo` (`5→12/28`) but halved `SWE-20` (`10/20 → 5/20`) due to outdated syntax and pre-`XoLookup` tool traces. Keeping 100% pure Xo 0.58 data across Phase 3 CPT → Dual-Branch Soup → MoE-Sieve SAPO RL achieved both monotonic single-shot gains (`9/28`, `20/28` repair, `9/16` holdout) and **`12/20` (`60.0%`) SWE-20**.
6. **EMA `kl_stop` prevents premature RL halts from single noisy micro-batches:** In Phase 2 SAPO RL, a single batch outlier (`kl=0.2416` after 38 smooth steps at `0.004–0.028`) tripped single-step `kl_stop=0.08`; switching `train-q4-grpo` to an EMA (`0.8·ema + 0.2·batch`, `opt_step >= 5`) preserved outlier immunity while still halting cleanly at the optimal `8`-step sweet spot in Phase 3 (`404s`, `+2` SWE-20).
7. **Template verification beats generic rules:** Inspecting `Qwen4-35B-A3B-MLX-4bit/chat_template.jinja` revealed `preserve_thinking=true` by default—avoiding an erroneous Qwen3-style `<think>`-stripping change that would have broken interleaved multi-turn reasoning.
8. **Never reuse prefill `simdgroup_half8x8` tiles for small-batch decode:** Padding `B=4` to 16 rows ran slower than `B=1` (`104` vs. `134 tok/s`); explicit scalar-register unrolled multi-vector kernels were required to hit `281.4–355.6 agg tok/s`.
9. **Forward FP16 precision boundary in MoE RL training (`bench/results/qwen4-35b-train-nax-speedup-2026-12-08.md`):** Optimizing our 4 slowest Q4/Q8 NAX kernels revealed a sharp architectural split: forward kernels feeding recurrent Gated-DeltaNet states, Top-8 routers, or multiplicative SwiGLU gates (`fwd_linear_q8`, `fwd_q4_moe_gu_q4`, router `fwd_linear_bf16`) must stay FP32 (`reduced_precision_allow=false`) to avoid Q8 affine/subnormal rounding and quadratic SwiGLU error amplification (`KL` degraded to `0.0156–0.0297` in FP16), whereas expert-averaged linear contractions (`fwd_q4_moe_down_q5`, **`1.47×`**) and backward-only GEMMs (`bwd_q8_dx`, **`2.47×`** in FP16 where 7-bit `bfloat` failed FD audit) unlock 16-bit NAX throughput cleanly (`-596 ms/step`, `97.75%` RL top-1 parity).
10. **Opposite optimal thinking regime for single-shot vs. multi-turn SWE (`bench/results/qwen4-35b-p6-2026-12-08.md`):** On single-shot `eval_blind_xo_20`, `effort=none` (`temp=0.0`, `4.1s` avg) beat `high` (`10/20`), `xhigh` (`11/20`), and `xhigh temp=1.0` (`7/20`, `40.3s`, `5` length truncs) with **`14/20 → 18/20`**. On 28-turn `SWE-20 --tdd` (`p6-moe-unified`), the exact opposite held: **`effort=high` (`14/20`, `70%`) crushed `effort=none` (`6/20`, `30%`, `-8` tasks)** and beat out-of-distribution `effort=xhigh` (`7/20`, `35%`, which stopped early at `turns=2..5` on 9/20 tasks). Under NVFP4 `fast 8` Best-of-4 (`24.7–26.2 GB` peak vs. `29.1 GB` FP16 `fast 4`), the blind red-green TDD selector hit **`13/13` (`100%`) precision** (`13/20` Selected = `13/20` Oracle, `16/20` union with FP16 greedy), while FP16 KV kept a `+1` edge on fragile 25K+ token multi-turn trajectories.

---

## 7. Limitations & Threats to Validity

- **Hardware scope & `mlx_lm` comparison:** Head-to-head training benchmarks are measured on Apple Silicon unified memory (Metal); while `engine/vulkan/` includes cross-platform inference and a tested LoRA backward/AdamW trainer (`engine/vulkan/train_lora.xo`), cross-platform Vulkan vs. PyTorch+PEFT throughput benchmarks remain future work. Against Apple's latest M5 NAX `mlx==0.32.5` (BF16 activations + custom chunkwise WY patch, `bench/results/qwen4-35b-train-vs-mlx-lm-2026-12-08.md`), Pure-Xo (`--fast-sft 1`) now leads at both `T=512` (`732 ms` vs. `760–822 ms`) and `T=2048` (`2,167 ms` vs. `2,982 ms`, `1.38×`), while exact-FP32 RL mode (`--fast-sft 0`, `1,125 ms` at `T=512`) trades modest forward latency for `97.85%` top-1 / `0.0122` KL rollout-vs-trainer parity at `~1.5×–1.8×` lower total peak RAM (`6×–10.5×` smaller dirty footprint).
- **Sample size, single-run variance, and union upper bounds:** All evaluation rows in §5 are single greedy (`temp=0.0`) runs (except Best-of-4, where `c0` is greedy and `c1..c3` sample at `temp=0.45`). On `n=16–28` suites, `±1`-task deltas (such as single-task compiler-hint lifts or Go `19/20 → 18/20`) lie within single-run variance, and multi-run union counts (`16/20` across `p6-moe-unified` runs, `18/20` across all rounds) are best-of-runs upper bounds rather than single-checkpoint scores.
- **Pretraining prior bias:** Even with CPT + SFT + RL, open-weight models carry trillions of tokens of Rust/Go/Python priors; compiler-as-oracle tools (`XoLookup`, `xo explain`) remain crucial for long-tail stdlib coverage.
- **Ecosystem maturity:** Python remains unmatched for breadth of third-party scientific libraries; our claim is not that Python disappears overnight, but that **self-contained compiled ML stacks are now practically buildable by small teams with frontier AI—and deliver order-of-magnitude systems wins when built.**

---

## 8. Reproducibility

All code, kernels, tests, and evaluation scripts live in `xo-lang/llm` (`0` tracked `.py` files):

```sh
# 1. Build Metal engine, trainer, and coding agent
sh engine/chat/build.sh
sh engine/metal/build.sh
(cd engine/metal && xo build -o ../../bin/metal .)
(cd train        && xo build -o ../bin/train .)
(cd agent        && xo build -o ../bin/agent .)

# 2. Verify all Metal kernels & finite-difference GPU gradient parity
./bin/metal kcheck
(cd engine/metal && DYLD_LIBRARY_PATH="$PWD" xo test --real --run="bwd_ce_loss|fuse-lora|soup-lora" .)

# 3. Benchmark standalone & continuous-batched 35B decode
./bin/metal q4bench MODEL_DIR
./bin/metal q4batch MODEL_DIR

# 4. Run full 98-task canonical 5-suite + SWE-20 evaluation
SESSIONS=4 WORKERS_EVAL=4 WORKERS_AGENT=4 WORKERS_SWE=4 \
  ./training/run_q4_5suite.sh MODEL_DIR run_tag
```
