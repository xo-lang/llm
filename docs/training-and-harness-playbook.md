# Pure-Xo LLM Training, Metal Engine & Coding-Agent Playbook

A distilled reference of proven practices, measured tradeoffs, and failure modes discovered while building and training the 100%-pure-Xo LLM stack (`engine/metal`, `engine/chat`, `train/`, `agent/`) on Apple Silicon with **zero Python**.

For chronological per-round experiment logs, exact command lines, and raw numbers, see [training/blog_notes.md](../training/blog_notes.md).

---

## 1. Benchmark Progression (`Qwen4-35B-A3B-MLX-4bit`, Canonical 5-Suite Eval)

All canonical evaluations run with `XO_QWEN_POS=65536`, `SESSIONS=4`, `WORKERS_EVAL=4`, `WORKERS_AGENT=4`, `WORKERS_SWE=4` via [training/run_q4_5suite.sh](../training/run_q4_5suite.sh).

| Checkpoint / Milestone | `eval_xo` (28) | `eval_xo_repair` (28) | `eval_xo_holdout` (16) | `eval_xo_agent` (6) | `SWE-20 --tdd` (20) | Key Lever |
| --- | --- | --- | --- | --- | --- | --- |
| Base `Qwen4-35B-A3B-MLX-4bit` | `9/28` | `15/28` | `6/16` | `4/6` | `2/20` | Unadapted baseline |
| `R3` (Pure-Xo Balanced GRPO) | `14/28` | `24/28` comp / `21/28` | `8/16` | `6/6` | `19/20` comp / `5/20` | Chunked masked `lm_head`, `max_len=2048` head+tail |
| `R4` (Drill Polish) | **`16/28`** *(record)* | `24/28` comp / `22/28` | `8/16` | `6/6` | `16/20` comp / `6/20` | Compiler-verified drills + balanced SWE anchors |
| `R7b` (Unhinted Diverse SFT) | `13/28` | `26/28` comp / `23/28` | **`11/16`** *(record)* | `6/6` (`35t`) | `18/20` comp / `7/20` | Stripped API hints from 120 drills (`lr=8e-5`, `120` st) |
| **`R8` + Final Harness *(Champion)*** | **`14/28`** | **`26/28` comp / `24/28`** *(record)* | **`10/16`** | **`6/6` (`34t`)** *(low)* | **`18/20` comp / `9/20`** *(record, `361t`)* | KL-GRPO (`kl_beta=0.06`) + auto-test `Edit` + 5 harness fixes |

Across `R8`–`R12` + the upgraded harness, **13 of 20 distinct SWE-20 stdlib commits (`65%`)** have been solved (`amqp`, `jwt`, `gguf`, `htmlent`, `cron`, `amqptest`, `multipart`, `mail`, `metrics`, `jpeg`, `timego`, `base32`, `htmltok`).

---

## 2. Post-Training Lessons (SFT vs. GRPO)

### What Works
- **Unhinted prompts are essential for generalization.** When drill prompts leak exact stdlib function names (e.g., *"via `time.parse(s, time.RFC3339, time.utc())`"*), SFT loss stays flat (`0.15 → 0.15`) and unseen holdout does not move (`8/16`). Stripping API hints so the model must recall Xo 0.58 APIs from the problem specification jumped unseen `holdout` from `8/16 → 11/16` (`+3`) in a single 11.5-minute run (`R7b`).
- **Alternate unhinted SFT (to teach missing idioms) with KL-anchored on-policy GRPO (to sharpen precision).**
  - Use **unhinted SFT** (`train-q4-lora`) when introducing genuinely missing stdlib knowledge, keeping runs ~1 epoch so loss stays healthy (`~0.08–0.15`).
  - Use **KL-anchored on-policy GRPO** (`train-q4-grpo`, `kl_beta=0.04–0.06`, `kl_stop=0.15`, `clip_eps=0.2`, `lr=1.0e-5→2e-6`) to reinforce passing rollouts and apply negative advantage to the model's exact 1-line slips without breaking repair or tool-calling ability.
- **Always balance Pool C (single-shot drills) with Pool B (multi-turn SWE-TDD trajectories).** Mixing ~20–30% Pool-B SWE-TDD rows (`--max-rows-per-rollout 4`) prevents single-shot coding updates from crowding out multi-turn tool use.
- **Reference-anchored GRPO (`--inject-ref`) unlocks `0/G` groups.** Replacing 1 failed rollout with the `xo test`-verified reference solution gives negative advantage to deep wrong habits while anchoring the group to a verified idiom.
- **Use `max_len=2048` with head+tail windowing (`train_cli.xo`) for multi-turn trajectories.** At `max_len=1536`, long SWE prompts get truncated before the first assistant turn (silently skipping rows); `max_len=2048` with chunked masked `lm_head` keeps peak GRPO RAM at `~24 GB`.
- **Keep broken code out of supervised `assistant` turns in SFT.** Because `train-q4-lora` supervises all `role: "assistant"` turns (`last_turn_only == false`), compiler-repair SFT examples must place the broken attempt + real `xo check` error in the `user` turn so `mask = 1.0` applies only to the verified fix.

### Anti-Patterns & Failure Modes to Avoid
- **Do not stack repeated unanchored SFT rounds on top of an already-tuned fused checkpoint.** Stacking aggressive SFT (`R9`: `140` steps, `lr=7e-5`, `loss=0.0188`) or even gentle SFT (`R11`: `75` steps, `lr=3.5e-5`) onto `R8` (an 8th sequential Q8→Q4 fused LoRA hop) degraded `eval_xo_repair` from `24/28 → 18/28`. Prefer KL-anchored GRPO for iterative polish, or train a clean single-hop SFT from an earlier anchor checkpoint when testing large new corpora.
- **Never promote checkpoints on train/val loss alone.** Low SFT loss (`0.0188`) coincided with a `-6` drop on `eval_xo_repair`, while low-KL GRPO (`kl=0.0004–0.0023`) produced new all-time records on `repair` (`24/28`) and `SWE-20` (`9/20`). Always gate on the full 5-suite executable eval.
- **Watch CLI effort flags carefully.** `/v1/messages` expects `"xo_effort": "none"` (not `"off"`) to disable thinking mode, while training JSONLs store `"effort": "off"`. `train/grpo_collect.xo` now normalizes `"off"` → `"none"` automatically.
- **Verify zero contamination before every dataset build.** Always filter SWE train commits against `xo_swebench_eval.jsonl` by `id`, `sha[:10]`, and `module + subject`, and verify `0` shared IDs/prompts between new drills and `eval_xo_28.jsonl` / `eval_holdout_16.jsonl`.
- **Check disk headroom before `fuse-lora`.** Each fused 35B checkpoint requires ~`32 GB`; prune superseded intermediate fused directories (preserving their `296 MB` LoRA adapters) to keep `>60 GB` free.

---

## 3. Native Metal Engine & Throughput Lessons (`engine/metal/`)

- **Unroll multi-vector decode kernels into explicit scalar SIMD registers.** Dynamically indexing a thread-local array (`float out[8]`) inside `q4_dot8_mv` caused Metal to spill to thread-private stack memory (`195 agg tok/s` at `B=4`). Unrolling `n = 2, 3, 4` into explicit scalar registers (`a0..a3`) jumped `B=4` continuous batched decode (`Q4.step_many`) to **`281.4 agg tok/s` (`2.09×` over `B=1`)** with `50/51` exact greedy parity.
- **Do not reuse prefill `simdgroup_half8x8` tiles for small-batch (`B=2..4`) decode.** Padding `B=4` to 16 rows + threadgroup barriers made `B=4` slower than `B=1` (`104` vs `134 tok/s`); dedicated fused multi-vector dot kernels are required.
- **Per-conversation `Q4Slot` GPU buffer swapping (`~1.05 GB/slot` at 64K ctx) + `B=4` batched decode cuts 5-suite eval time by `2.8×–2.9×`.** Full 98-task eval dropped from `34.3 min` serial → `27.3 min` (`Q4Slot` only) → **`11.8–12.25 min`** (`Q4Slot` + `Q4.step_many`), and `collect-grpo --workers 4` rides the exact same batched server.
- **Chunked masked `lm_head` saves `>3 GB` GPU RAM in training.** Gathering only supervised positions (`mask > 0`) before the `[T, 248,320]` projection and softmax skips `70–85%` of prompt-token compute and keeps `T=2048` 35B GRPO at `~24 GB` peak tree RAM.
- **Always check 64-byte alignment on fused safetensors (`--align 64`)** so in-place mmap loading works without extra copies, and never rebuild `libxometal.dylib` while a live `bin/metal serve` process is running.

---

## 4. Coding-Agent Harness Lessons (`agent/`)

Every single harness upgrade below came directly from auditing failing SWE-20 transcripts—and together they lifted identical `R8` weights from `7/20` → **`9/20` (`45.0%`) SWE-20** while cutting tool calls from `485` → `361`:

1. **Auto-run `xo test` right inside `Edit`/`Write` when `xo check` passes (`agent/tools.xo:quick_xo_check_and_test`).**
   - *Failure mode:* Agents burned 6–12 of their 28 turns alternating `Edit` → `Bash("xo test .")`, timing out on turn 28 right after seeing a failing test.
   - *Fix:* Because `xo 0.58` compiles and tests warm stdlib modules in ~`150–300 ms`, running bounded `xo test --count=1 --timeout=8s .` automatically inside `Edit`/`Write` returns pass/fail assertions on the same turn.
2. **Always provide an in-memory fallback for `Checkpoint` (`agent/store.xo`, `agent/checkpoints.xo`).**
   - *Failure mode:* `4/20` SWE-20 tasks called `Checkpoint restore` and hit `"error: checkpoints require SQLite store"` because `bench-swe` uses an in-memory `Store`.
   - *Fix:* Added a 64-entry per-session `mem_checkpoints` ring buffer when `db == None`.
3. **Catch varied no-op `xo test`/`xo check` loops without blocking `xo check` → `xo test` (`agent/memory.xo`, `agent/loop.xo`).**
   - *Failure mode:* Exact-string duplicate detection missed flag variations (`xo test .` → `xo test --count=1 .`) with zero intervening edits, and verbose test stdout buried warnings at the bottom.
   - *Fix:* Track `verify_test_runs` and `verify_check_runs` separately since the last workspace mutation, escalate thinking on repeat #1, and replace redundant Bash output with `[HARNESS INTERVENTION]` on repeat #2+.
4. **Guard against masking public API breaks by editing existing tests (`agent/tools.xo`, `agent/loop.xo`).**
   - *Failure mode:* When an implementation edit broke an existing `*_test.xo` file, the model edited the existing test to make it compile—causing hidden evaluation tests to fail compilation.
   - *Fix:* Explicit rule in `CODING_SYSTEM_PROMPT` + dynamic `[HARNESS API GUARD]` warning when editing `*_test.xo` right after an implementation edit triggers `xo check FAILED` on `*_test.xo`.
5. **Show full mismatch context on failed `Edit` and allow an immediate fresh `Read` (`agent/tools.xo`, `agent/memory.xo`).**
   - *Failure mode:* A 7-line mismatch snippet truncated multi-line `old_string` blocks, and `LoopGuard` then blocked `Read` when the agent tried to re-read the lines verbatim—causing 5-duplicate `Edit` aborts.
   - *Fix:* Expand mismatch context to `-4 / +max(16, old_lines+6)` lines and set `allow_next_read = true` on failed `Edit` (directly flipped `std/htmltok` to `9/9` in `6` turns / `4` tools).
6. **Tune workspace symbol-map size vs. client HTTP timeout (`agent/tools.xo`, `agent/llm.xo`).**
   - *Failure mode:* A `3.2 KB` symbol map silently cut off everything past line ~900 on 1,500–2,650 line modules, while `9.6 KB` bloated prompts enough to trigger a `180s` HTTP timeout during 4-way batched thinking turns.
   - *Fix:* Balanced `4.8 KB` symbol-map budget + `300s` HTTP client timeout (`0` timeouts, `0` length truncations).
7. **Keep shell-wrapper polling tight (`agent/tools.xo`).** Tightening `BOUNDED_SH_WRAPPER` from `sleep 0.5` → `sleep 0.05` (with RSS checked every `0.5s`) removed `~0.5s` of dead latency from every fast `xo check`/`xo test` command.
8. **First-class Xo semantic tools (`XoLookup` + auto `xo explain`) & lightweight turn meter (`agent/tools.xo`, `agent/loop.xo`, `train/eval_suite.xo`).**
   - Expose Xo's built-in semantic engine (`xo doc`, `xo explain`, `xo def`, `xo refs`, `xo query callers/effects/type/api`, `xo symbols`) as a dedicated read-only `XoLookup` tool alongside automatic `[auto xo explain XO####]` enrichment on `xo check FAILED` — authoritative compiler ground truth with zero staleness or API hallucination.
   - **Important formatting detail:** Use `xo query api --text std/<mod>` (compact exact signatures) for whole-module lookups rather than `xo doc std/<mod>` (whose ~40-line Markdown `## Index` TOC crowds out signatures when clipped); keep `xo doc <sym>` for individual symbols. In controlled repair A/Bs, `--semantic-hints` (`xo explain` + `xo query api --text`) lifted unseen `eval_xo_holdout --repair` from `12/16 → 13/16` (`81.25%`) on `R8`, `13/16 → 14/16` (`87.5%`) on `p3-moe-sapo`, and **`13/16 → 16/16` (`100.0%` perfect score, `+3` / `+18.75 pp`!) on `p4-moe-sapo`**, plus consistent `+1` lifts on `eval_xo --repair` (`20→21/28` on `p3-moe-sapo`, `25→26/28` = `92.9%` on `p4-moe-sapo`).
   - **OS-level subprocess sandboxing (`agent/tools.xo:exec_bash`, `deny_net`):** Because `uses proc` runs a shell outside Xo's intra-process effect checker, `run_bounded_shell` / `exec_bash` supports OS-level `deny_net` sandboxing (`sandbox-exec` Seatbelt on macOS, `unshare --net` on Linux) verified by real-OS tests proving `curl` fails while local builds/tests succeed.
   - Per *Freehand* (`arXiv:2612.02442`), full bash-only minimalism hurts local/lower-tier models (`-5.1` to `-6.7 pp` on DeepSeek V4.1 Flash / Sonnet 5.5 / GPT-6 Sol), so keep our structured `coding` harness (`10` tools including `Todo`) for 35B-A3B while adopting Freehand's lightweight 1-line turn/budget meter (`[METER] turn X/Y | ctx ~Nk tok | edits E`, appended only to the latest user turn to preserve 100% KV-cache prefix stability).
9. **Controlled Harness v4 Verification Ablation (`verify_red_green_tests`, `Todo`, `Adversarial Diff Audit` on `p4-moe-soup`, `SWE-20 --tdd`):**
   - **Automatic `Red→Green` test check (`verify_red_green_tests`):** Temporarily restores pre-edit impl `.xo` files while keeping new `*_test.xo` edits, runs `xo test --count=1 --timeout=8s .`, always restores patched files verbatim, and bounces once if tests still pass unpatched. **High signal, zero overhead on good tests:** fired on `4/20` tasks with `0` false positives, catching real rubber-stamp tests (`std/cron`, `std/metrics`, `std/mail`, `std/timego`).
   - **Prompt-only tools vs. SFT coverage (`Todo`):** Exposing `Todo` in `"coding"` without SFT trajectory coverage yielded only `4/20` calls (all post-hoc summaries, `0` Turn-1 decompositions) — new workflow tools must be included in SFT/RL trajectories to reliably fire on Turn 1.
   - **1-shot Adversarial Diff Audit (`build_workspace_diff_summary`):** Fired `15/20` times (`+99` tool calls: `322 → 421`), flipping `std/mime` (`12/13 → 13/13` in 18t) and `std/multipart` (`8/9 → 9/9` in 19t) while keeping aggregate `Pass@1` flat at **`19/20` comp / `12/20` (`60.0%`) PASS** (`p4-moe-soup` H3+H4 union = **`14/20 = 70%`**). Tightened to trigger only on premature exits (`turn_i < 8 && turns_left >= 6`) so thorough runs avoid extra audit overhead.
10. **Parallel Best-of-`K` Test-Time Scaling with Red→Green Cross-Test Validation Matrix (`agent/main.xo` `--candidates K --cand-temp T` + `bin/metal serve ... fast 8`):**
    - Run `K` parallel candidates (`c=0` greedy + `c=1..K-1` sampled at `temp=0.45`) sharing the identical Turn-0 prompt prefix (`<1ms` GPU-copy `fork` + `409.6 tok/s` `B=8` batched decode), verify each candidate's `*_test.xo` suite is genuinely Red→Green against unpatched `pre_files`, cross-test every compiling patch against every Red→Green-verified candidate test suite (zero hidden-test leakage), and rank by `(local_ok && edited, cross_score, rg_ok, cluster_size, own_passed, clean_exit)`.
    - **Proven on `SWE-20 --tdd` (`p4-moe-soup`, `K=4`):** Achieved **`12/13` (`92.3%`) zero-leakage selector accuracy** vs Oracle Pass@4 (`+7.5 pp` over `52.5%` average single-candidate pass rate), selecting non-greedy winners on `5/6` partial-oracle tasks including **`std/migrate` (`54/54` — first-ever pass, lifting cumulative pure-Xo 35B distinct solved commits to `18/20` = `90.0%`)**.
    - **Flat worker pool over `(task, cand)` pairs:** Never put a per-task straggler barrier around `K` candidates (which dropped `avg_batch` to `3.72` on `fast 8`); enqueue all `n_tasks × K` pairs grouped by task into one flat worker pool and grade each task the instant its `K`-th candidate completes.

---

## 5. Recurring Xo 0.58 Idioms Worth Reinforcing in Future Drills

Across all single-shot `eval_xo` and `holdout` audits, remaining compiler errors cluster into a small set of recurring Xo 0.58 rules:
- **`Option` (`T?`) vs. `Result` (`T ! E`) with `??`:** `Option` takes `x ?? default` or `x ?? return v` (never `?? e =>`); `Result` takes `r ?? e => default` or `r ?? _ => ...` (never bare `??`, and use `_` when the error binding is unused).
- **`std/http` handlers:** Read body via `req.body.to_str_lossy()` (not `req.text()`), declare `var r = http.router()`, dispatch tests with `r.call(...)`, and keep state inside a local `Mutex` captured by handlers.
- **`Str` & `Rune`:** Type is `Rune` (not `Char`); iterate `.runes()`/`.bytes()` or slice `s[a..b]` (never `s[i]`), and write runes to `StrBuilder` via `sb.write("${r}")`.
- **`List.sort()` returns a new list:** Assign it back (`xs = xs.sort()`), and pass `Ordering` comparators to `sort_with`.
- **`std/time` argument order:** `time.parse(s, layout, zone)` returns `Result[Time, time.ParseErr]`, while `time.format(t, zone, layout)` takes `(Time, Zone, Layout)`.
- **`std/binary` & `BytesBuilder`:** Use `binary.u32_be` / `binary.get_u32_be` (not `Bytes.read_be_u32`) and `bb.write(...)` / `bb.write_byte(UInt8(...))`.
- **Conversions, effects, and `()`:** Use `Float(x)`/`Int(x)` (not `x as T`), declare `uses (fs.read, fs.write)` (`fs.remove` uses `fs.write`), never attach `?` to `()`, and never give a struct a field and method with the same name.

---

## 6. Literature-Backed Training & MoE RL Playbook (2025–2026 Research Integration)

Synthesized from PreTrainBench (`ApexLM-5.4B-A1B`, `1123-192759-70e0`), *LoRA Without Regret* (Thinking Machines Lab, 2025), *MoE-Sieve* (`arXiv:2603.24044`), *LoRA+* (`arXiv:2402.12354`), *rsLoRA* (`arXiv:2312.03732`), *SAPO* (Qwen Team, `arXiv:2511.20347`), *GSPO* (`arXiv:2507.18071`), *DAPO* (`arXiv:2503.14476`), *Dr. GRPO* (`arXiv:2503.20783`), *DeepSWE* (2025), *Syntax Without Semantics* (2026), and *The Complexity Trap* (`arXiv:2508.21433`):

### Sparse MoE LoRA & Optimization (`engine/metal/train_q4.xo`)
- **WSD (Warmup–Stable–Decay) + Dual-Branch FP32 LoRA Model Souping (`bin/metal soup-lora`):** Run Stage-1 CPT at constant LR (`--min-lr == --lr`), track a strictly held-out fast validation set (`--val-data`), fork two complementary cosine-cooldown SFT branches from the *exact same* Stage-1 FP32 adapter (Branch 2A task-focused, Branch 2B broad Xo 0.58 + replay), and linearly combine them in FP32 via `bin/metal soup-lora --mode exact` (exact convex `α·ΔW₁ + (1−α)·ΔW₂` with zero cross-term error) *before* a single final `fuse-lora`.
- **LoRA+ (`--lora-plus 8.0`) + small effective batch size (`grad_accum=4`):** Scaling `B`'s learning rate `8×` higher than `A` fixes the `B=0` feature-learning asymmetry at zero extra RAM/compute cost (`1.5–2×` faster convergence on small token budgets). Keep effective batch size `<= 16–32` sequences.
- **MoE-Sieve top-25% routed experts + frozen router (`mlp.gate`, empirically verified on Qwen4-35B-A3B):** On `E=256, k=8` MoEs, uniform LoRA across all 256 experts wastes `70%+` VRAM and injects cold-expert gradient noise. Profiling `171,962` Xo 0.58 tokens via `bin/metal profile-moe --top-m 64` revealed that **Top-64 / 256 experts (`25%`) capture `72.3%` of all routing mass**. Attaching `r_exp = 8` 3D LoRA (`--moe-rank 8 --moe-sieve moe_sieve_top64.json`) to `switch_mlp.down_proj` (while freezing `mlp.gate`) achieved **`1.67×` CPT sample efficiency** (`val_loss = 0.8164` at 240 steps vs. `0.8256` at 300 steps for dense-spine-only CPT, `28.5 GB` peak GPU memory) and pushed `SWE-20 --tdd` to an all-time record **`12/20` (`60.0%`)** after MoE-Sieve SAPO RL, with zero inference overhead after single-GPU 2D Q8 + 3D Q5 fusion (`q8=252, q5=40`).
- **Pre-tokenization & large `lm_head` chunks (`bin/metal tokenize-data`, `--lm-chunk 1024`):** Pre-tokenize multi-thousand-row CPT/SFT JSONLs once (`5.79M` tokens in `1.3s`) to cut startup from minutes to `<2s`, use `--lm-chunk 1024` to halve `lm_head` chunk dispatches, and keep step/val/RL logs on unbuffered `stderr`.
- **100% version-pure data beats larger stale-version mixtures:** Mixing `1,114` older `0.56`-era rows (`sft_p2b`) into Phase 2 SFT lifted single-shot `eval_xo` (`5→12/28`) but halved `SWE-20` (`10/20 → 5/20`); keeping 100% pure Xo 0.58 data across CPT → Dual-Branch SFT Soup → SAPO RL delivered both monotonic single-shot gains and `12/20` (`60.0%`) SWE-20.
- **Zero-drift / fuse-once discipline:** Never chain multiple sequential Q8/Q4 fuse hops across CPT→SFT→GRPO. Stay in FP32 LoRA space across CPT→SFT via `--init-adapter`, merge branches in FP32 via `soup-lora --mode exact`, and fuse once (`Qwen4-35B-A3B` dense spine is already Q8 = `16×` finer than Q4; hot routed experts Q5 fused once while cold experts stay bit-exact untouched).
- **Skip low-ROI LoRA variants:** Skip DoRA (expensive 4-bit dequant column norms every step), PiSSA/MiLoRA (breaks on pre-quantized 4-bit base weights), and naive un-preconditioned factor-wise Muon on raw `A`/`B` (suffers `B=0` gauge imbalance; if testing Muon on LoRA, use preconditioned LoRA-Muon `arXiv:2606.12921`).
- **KL-Anchored SFT (`--kl-beta`, e.g. `0.06`) & Multi-Teacher Frontier Distillation (e.g. DeepSeek-1017):**
  - Community multi-teacher BF16 distillation results on `Qwen4-35B-A3B` (*Cyber-Frost-35B v3*, Dec 2026) independently validate our surgical attention + shared-MLP targeting (keeping routed experts, PLE tables, vision tensors, and MTP heads untouched so base knowledge and MTP acceptance stay intact) and add **KL-anchored SFT (`λ_KL = 0.06`)** to prevent general-capability drift during heavy SFT.
  - `bin/metal train-q4-lora --kl-beta <float>` (default `0.0`) implements exact **full-vocabulary Forward-KL anchoring** `L = CE(p_θ, y) + β · KL(p_ref || p_θ)` against the frozen base model (`use_lora = false`) via fused `bwd_ce_fkl_loss` aliasing `ref_logits` in-place inside `s_dlogits` (`+16 MB` VRAM at `T=2048`, zero extra `[lm_chunk, V]` allocation). Forward KL is mode-covering and bounded in `[-(1+β), 1+β]`, so it stays numerically rock-solid on off-policy frontier teacher traces (unlike token-level Schulman KL, which assumes on-policy samples).
  - **Recommended frontier distillation recipe for Xo (using DeepSeek-1017):** Generate compiler-verified (`xo check` + `xo test` pass) reasoning and multi-turn SWE trajectories from **DeepSeek-1017** on Xo 0.58/0.60 problems and stdlib/port tasks (keeping `eval_blind_xo_20`, `eval_blind_go_20`, and `xo_swebench_eval` strictly excluded), then run low-drift KL-anchored SFT (`--kl-beta 0.06 --bf16-ckpt 1 --fast-sft 1`, keeping MTP heads untouched) before on-policy SAPO RL to lift reasoning depth without sacrificing Go (`19/20 → 18/20` drift) or general coding.

### MoE-Stable Verifiable Coding RL (`train-q4-grpo` & `collect-grpo`)
- **SAPO (`--rl-mode sapo --tau-pos 1.0 --tau-neg 1.05`):** Qwen's smooth asymmetric sigmoid policy gate smoothly down-weights MoE router-flip outlier tokens without cliff-dropping whole sequences or requiring Rollout Routing Replay.
- **Dr. GRPO / RLOO advantages + constant-length normalization (`--len-norm const`):** Drop per-group `std_r` division (`RLOO = (G/(G-1))*(r - mean)`) so weak partial-credit groups `[0, 0, 0, 0.28]` are not amplified to match `[0, 0, 0, 1.0]`, and divide token gradients by constant `max_len` rather than per-sequence length `sup` to eliminate length bias.
- **DeepSWE Compact Filtering:** Keep truncated/max-turn/aborted rollouts in the group reward mean baseline, but mask them out of training updates so noisy cut-off trajectories never inject bad negative gradients.
- **Phase 4 Unified Recipe (Best Across All 5 Suites in ONE Model):** Reuse the FP32 MoE-Sieve Top-64 CPT adapter (`val_loss = 0.8164`), train Branch A (`2.5` epochs, `lr=4.0e-5 → 3.0e-6`, `LoRA+ 8×`) on 100% pure Xo 0.58 unhinted drills + anti-habit drills (`drills_diverse4_058.jsonl`) + `2×` real compiler-repair pairs + disjoint `XoLookup` SWE-TDD turns, train Branch B (`1.23` epochs, `lr=2.5e-5 → 2.0e-6`, seed `137`) with `240` clean CPT replay chunks, merge via exact FP32 2D+3D `soup-lora --alpha 0.72`, and fuse once (`45.4s`). Result (`qwen4-35b-a3b-xo-p4-moe-soup-4bit`): **`18/28` (`64.3%`) `eval_xo`**, **`26/28` (`92.9%`) `eval_xo_repair`**, **`6/6` agent**, and **`19/20` (`95%`) comp / `12/20` (`60.0%`) `SWE-20` in `322` tools** (all-time lowest tool count + first-ever `std/protoparse` pass).
- **Gentle KL (`--kl-beta 0.01–0.025`) + Paced MoE-Sieve RL LR (`lr=4e-6`, `lora_plus=4.0`) + EMA `kl_stop` (`--kl-stop 0.08`) + Qwen4 template fidelity:** When adapting BOTH dense spine (`r=32`) and Top-64 MoE experts (`r=8`) during SAPO RL, use `lr=4.0e-6` + `lora_plus=4.0` + `kl_beta=0.025` (running `54` smooth steps at `kl=0.005–0.011` vs. stopping at step 8 at `lr=1.2e-5`/`lora_plus=8.0`), lifting `p4-moe-soup`'s unseen holdout Pass@1 `8→9/16` and holdout repair with `--semantic-hints` to **`16/16` (`100.0%`)** while holding `18/28` `eval_xo`, `26/28` repair+hints, and `6/6` agent. Always verify the model's `chat_template.jinja` before modifying multi-turn thinking history — `Qwen4-35B-A3B` defaults to `preserve_thinking=true` (interleaved tool-use thinking), unlike Qwen3.

### From-Scratch Small-Model Pretraining Blueprint (Future Reference)
- If pretraining a small Xo-native model from scratch in `engine/metal/`, ApexLM's Iso-Time ablations establish the winning stack: **Muon NS-5** (`-0.021 BPB`), **Value Residual Learning (`V-Res`)** (`-0.032 BPB`), **iso-param `ReLU²` MLP** (`-0.022 BPB` & `+4–11%` throughput over SwiGLU), **Headwise Gated Attention** (`-0.010 BPB`), **`E=32, k=4` Aux-Loss-Free MoE** (avoiding over-sparse `E=64` under-training), **single-digit ByteLevel BPE 65K**, and **WSD + dual-branch Model Soup** (skip MTP at `<=1B` active scale: `-21%` throughput).
