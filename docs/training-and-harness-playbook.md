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
