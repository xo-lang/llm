# Engineering & Training Guidelines (`xo-lang/llm`)

## 1. Post-Eval Failing Transcript & Server Log Audit (Required)
After **every** benchmark or evaluation run with failures (`eval_xo`, `eval_xo_repair`, `eval_xo_holdout`, `eval_xo_agent`, SWE-bench):
1. **Inspect failing transcripts and raw generated code first** before attributing failures to model weights or launching the next training round:
   - Check raw outputs for dropped tokens, mangled identifiers (e.g., `_` / `.` splits, unexpected digits, truncated names), malformed tool XML/JSON, or missing `</think>` delimiters.
   - Compare suspicious failures against a reference backend (e.g., Python `mlx_lm` / `AutoTokenizer`) to separate engine/tokenizer/harness bugs from model knowledge gaps.
2. **Inspect server logs** for every eval run:
   - Flag any slow prefill spikes (`>5s`), HTTP 500s / context-cap refusals, client timeouts, zero-token replies, or high rejected-guess counts (`0 of N guesses held`).
   - Check tool-loop aborts (`aborted after N consecutive duplicate ... calls`) to distinguish parser/tool-execution issues from policy loops.
3. **Use failure diagnostics to guide the next training or harness iteration** (e.g., `XO0601` missing stdlib APIs vs `XO0401`/`XO0403` type/signature mismatches vs multi-turn `Edit` loops vs KL drift).

## 2. Regression Tests for Every Bug Fixed (Required)
Whenever a bug is fixed in the inference engine, tokenizer, chat template, sampler plugins, or agent harness, **add a targeted regression test** before committing:
- **Tokenizer (`engine/chat/tok_test.xo`):** verify both `split_kind()` detection on representative `tokenizer.json` snippets and pre-tokenization edge cases (`words_qwen`, `words_glm`, `words_ds`, `words_ink`).
- **Chat templates & tool parsers (`engine/chat/chat_test.xo`, `api_test.xo`):** verify prompt formatting (`effort=high`/`off`, XML/JSON tool schemas, multi-turn `tool` results) and reply parsing (`</think>`, `<tool_call>`).
- **Metal / Vulkan engines (`engine/metal/kernels_test.xo`, `engine/vulkan/`):** verify kernel declarations/bindings (e.g., 256-dim `q35flash` vs 128-dim `qwflash`), batching contracts (`feed()` uses batched `read()`, `ahead()` returns one prediction per stepped token), and deterministic math helpers (`q4_ngram_mults`).
- **Model parity:** before trusting any new engine or prefill path on benchmarks, verify exact greedy token parity against `mlx_lm` on both short prompts and long prompts (`>256` tokens, base + dynamic LoRA).

## 3. Verification & Git Hygiene
- Run `./scripts/check.sh <path-to-xo>` (with `MLX_DIR` set on macOS) before every push. Never rebuild `libxometal.dylib` while a live `bin/metal serve` process is running.
- Keep `main` history linear; never force-push or rewrite `main`.
- Keep machine-specific paths, home-directory paths, credentials, and secrets out of tracked files and commit messages.
- Log every benchmark, engine optimization, and training round (with exact commands/hyperparameters, metrics, and takeaways) in `training/blog_notes.md`.
- Keep temporary model downloads, adapters, datasets, and eval outputs inside gitignored `training/work/`.
