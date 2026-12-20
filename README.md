# xo-lang/llm

The end-to-end pure-[Xo](https://github.com/xo-lang/xo) LLM stack (**zero Python — `0` `.py` files, no ML framework, no venvs**). This repository covers three layers that work together (the native Xo coding-agent harness lives in its own repository at [xo-lang/hxo](https://github.com/xo-lang/hxo), powered by [xo-lang/ambient](https://github.com/xo-lang/ambient)):

## What’s in this repository

1. **Inference, Training & Fusion Engines (`engine/`)**
   - **macOS (Apple Silicon) via Metal (`engine/metal/`):** Metal Shading Language kernels built in Xo and compiled on startup; reads 4-bit/8-bit/MXFP4 MLX safetensors in place with continuous batched decode (`Q4Slot` + `Q4.step_many`, `418.5 agg tok/s` at `B=8`), **Mistral 5 Nano (`95B-A7B`) native DSA sparse attention (`index_topk=2048`, flat `268–277 tok/s` prefill from 4K to 512K in `55.3 GiB`) + native 3-token MTP (`89.35 tok/s` code / `89.01 tok/s` at 4K — `2.00×` MLX 0.33.0, bit-exact) + M5 DFlash 2 drafter/trainer + `0.5s` load-time spine LoRA folding + pure-Xo `train-m5-lora`**, **Qwen 4 (`35B-A3B`) RadixArk DFlash 2 & native MTP (`170–181 tok/s`)**, opt-in NVFP4 4-bit KV cache (`3.56×` less KV RAM), **Gemma 4 vision tower** (`vision-bench`, `vision-ask`, `vision-serve`) + Visor `vm-drive` computer-use loop, dynamic LoRA hot-loading, **native LoRA/GRPO/SAPO training (beating Apple's M5 NAX `mlx==0.32.5` by `1.38×` at `T=2048` and `1.04×–1.12×` at `T=512` with `6×–10.5×` smaller dirty RAM footprint)**, and pipelined single-pass 64-byte-aligned GPU LoRA fusion (`bin/metal fuse-lora`: **`19.7s` vs. `58.0s`** for `mlx_lm.fuse`).
   - **Windows & Linux via Vulkan (`engine/vulkan/`):** zero-SDK Vulkan 1.1+ compute backend (loads `vulkan-1.dll` / `libvulkan.so.1` dynamically) with embedded SPIR-V shaders, DP4A `Q8_1` quantized kernels, FP16 KV cache / Flash Attention 2, GGUF (`Q4_0`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`) and safetensors loading, and dynamic LoRA hot-loading.
   - **Shared API Server, Tokenizers & Constrained Decoding (`engine/chat/`, `serve/`):** OpenAI (`/v1/chat/completions`, stateful `/v1/responses`) and Anthropic (`/v1/messages`) HTTP server, pure-Xo BPE & Tekken v15 tokenizers, chat templates, tool-call parsers, sampler plugins, optional LLGuidance grammar constraining, and `serve/proxy/` for `llama.cpp`.
2. **Evaluation, Rollout Collection & SWE Mining (`train/`)**
   - Pure-Xo benchmark runners (`eval`, `eval-agent`), parallel `G=4` GRPO rollout collector (`collect-grpo`), FAIL-TO-PASS SWE commit miner (`mine-swe`), and verified Xo drill/eval suites (`train/testdata/`).
3. **Benchmarks & Playbook (`bench/`, `docs/`)**
   - Throughput/precision benchmarks and dated results (`bench/`), our distilled training, Metal, and agent-harness learnings ([docs/training-and-harness-playbook.md](docs/training-and-harness-playbook.md)), and the Qwen4-35B-A3B Metal 4 serving & tuning guide ([docs/qwen4-serving-and-tuning.md](docs/qwen4-serving-and-tuning.md)).

## Requirements

- **macOS (Metal):** Apple silicon Mac, Xcode command line tools (`clang`), and
  Xo (`xo version`, from
  [xo-lang/xo releases](https://github.com/xo-lang/xo/releases)).
- **Windows / Linux (Vulkan):** Vulkan 1.1+ GPU driver (NVIDIA, AMD, or Intel),
  `clang` + `llvm-ar` (or `ar`), and Xo. No Vulkan SDK required.
- **Optional (LLGuidance):** Rust (`cargo`) only if you want to build the
  optional `libllguidance` shared library for grammar/JSON-schema constrained
  decoding.

## Models

### Metal (`engine/metal/`) — 4-bit / MXFP4 MLX safetensors

| Family | Source file |
|---|---|
| Mistral 5 Nano (`95B-A7B`, GDP + NoPE DSA `index_topk=2048` + MXFP4 Latent MoE + 3-token MTP + DFlash 2 + spine LoRA + pure-Xo trainer) | `engine/metal/mistral5.xo`, `m5_mtp.xo`, `m5_dflash2.xo`, `m5_lora.xo`, `train_m5.xo`, `train_m5_dflash2.xo` |
| Qwen4-35B-A3B (Gated DeltaNet + QSA + MoE + PLE + MTP + DFlash 2) | `engine/metal/qwen4.xo`, `q4_mtp.xo`, `q4_dflash2.xo` |
| Gemma 4 E2B, E4B (text + vision tower + `vm-drive`) | `engine/metal/gemma.xo`, `gemma_vision.xo`, `vm_drive.xo` |
| Gemma 4 26B (mixture of experts) | `engine/metal/moe.xo` |
| Qwen3.5 / Qwen3.8 (dense & MoE) | `engine/metal/qwen35.xo` |
| Qwen3 mixture of experts | `engine/metal/qwen.xo` |
| GLM-5.3-Flash | `engine/metal/glm5.xo` |
| DeepSeek-V4.1-Flash | `engine/metal/ds41.xo` |
| Inkling 2 Mini | `engine/metal/ink.xo` |
| SmolLM2 | `engine/metal/llama.xo` |

[engine/README.md](engine/README.md) has each family's checkpoint,
settings and measured speed.

### Vulkan (`engine/vulkan/`) — GGUF & safetensors (Windows / Linux)

| Family | Format | Source file |
|---|---|---|
| SmolLM2 | safetensors (BF16) | `engine/vulkan/llama.xo` |
| Qwen 3.5 | GGUF (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`) | `engine/vulkan/qwen35.xo` |
| Gemma 4 | GGUF (`Q4_K`, `Q6_K`) | `engine/vulkan/gemma4.xo` |

## Quick start

### macOS (Metal)

Build the chat shim and Metal engine, then verify every kernel compiles:

```sh
sh engine/chat/build.sh
sh engine/metal/build.sh
(cd engine/metal && xo build -o ../../bin/metal .)
./bin/metal kcheck
```

Generate from a prompt, or serve a model (including Mistral 5 Nano with native 3-token MTP and load-time spine LoRA):

```sh
./bin/metal gen MODEL_DIR "Write a haiku about Metal." 64
./bin/metal serve MODEL_DIR 127.0.0.1:8089

# Mistral 5 Nano (95B-A7B) with native 3-token MTP + optional load-time LoRA fold:
XO_M5_POS=65536 ./bin/metal serve MODEL_DIR 127.0.0.1:8089 fast 1 \
  --mtp mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --lora adapter.safetensors
```

#### Mistral 5 Nano (`95B-A7B`) Pure-Xo Metal vs. MLX 0.33.0 (Apple M5 Ultra, 100% bit-exact greedy parity)

| Benchmark | MLX 0.33.0 | Pure-Xo `bin/metal` | Speedup |
|---|---:|---:|---:|
| **Short-37 prefill** | `2.14 s` | **`0.176 s`** | **`12.2×`** |
| **4K / 39K / 65K / 512K prefill (native DSA `topk=2048`)** | `194.9 tok/s` *(4K)* | **`277.4` / `271.9` / `268.4` / `276.0 tok/s`** | **`1.42×` (flat to 512K!)** |
| **Plain B=1 decode (short / 4K / 512K)** | `45.4` / `44.6` / — `tok/s` | **`54.5` / `51.5` / `49.3 tok/s`** | **`1.19×` / `1.15×`** |
| **Native 3-token MTP decode (code / 4K)** | — | **`89.35` / `89.01 tok/s`** | **`1.97×` / `2.00×` vs MLX** |
| **Load-time spine LoRA (`312` Q8 tensors) + MTP** | — | **`83.1 tok/s`** (`0.37–0.72 s` fold, `0` extra disk) | **`1.83×` vs MLX** |
| **Peak memory (4K / 65K / 512K)** | `51.92 GB` *(4K)* | **`50.29` / `50.9` / `55.3 GiB`** | Fits 512K in `<60 GiB` |
| **Pure-Xo LoRA training (`train-m5-lora`, 312 spine)** | `30–285 s/step` *(MLX)* | **`2.3–26.8 s/step`** (`53.4 GiB` peak RSS) | **`~3×–10.5×` faster** |
| **Pure-Xo DFlash 2 drafter (`train-m5-dflash2`)** | — | **`1.69–1.92 s/step`** (`120 MB` Q8 load in `167 ms`, bit-exact) | 3-tier lossless serve |

### Windows (PowerShell, Vulkan)

Build the zero-SDK C shims and Vulkan engine:

```powershell
clang -O2 -Wall -Wextra -Wno-unused-parameter -c engine\chat\xollg.c -o engine\chat\xollg.o
llvm-ar rcs engine\chat\libxollg.a engine\chat\xollg.o
del engine\chat\xollg.o

clang -O2 -Wall -Wextra -Wno-unused-parameter -c engine\vulkan\xovulkan.c -o engine\vulkan\xovulkan.o
llvm-ar rcs engine\vulkan\libxovulkan.a engine\vulkan\xovulkan.o
del engine\vulkan\xovulkan.o

mkdir -Force bin | Out-Null
Push-Location engine\vulkan; xo build -o ..\..\bin\xo-vulkan.exe .; Pop-Location
```

Verify the GPU, run a quick generation or benchmark, and start the server:

```powershell
.\bin\xo-vulkan.exe info
.\bin\xo-vulkan.exe kcheck
.\bin\xo-vulkan.exe gen C:\path\to\model.gguf "What is 2+2?" 32

$env:XO_VULKAN_CTX = "8192"
.\bin\xo-vulkan.exe abbench C:\path\to\model.gguf
.\bin\xo-vulkan.exe serve   C:\path\to\model.gguf 127.0.0.1:8089 1
```

On Linux, use `sh engine/chat/build.sh && sh engine/vulkan/build.sh && (cd engine/vulkan && xo build -o ../../bin/vulkan .)`.

Set `XO_VULKAN_DEVICE` to pick a specific GPU index on multi-GPU systems (discrete GPUs are preferred automatically). Passing `1` for `sessions` keeps Gemma 4 12B (`Q4_K_M`, `ctx=8192`) at ~7.35 GB peak VRAM so it fits on 8 GB GPUs.

## API server, Dynamic LoRA & LLGuidance

Both `metal serve` and `vulkan serve` expose the same HTTP server (`engine/chat/`):

- **OpenAI:** `POST /v1/chat/completions` and stateful `POST /v1/responses` (streaming, tool calling, `reasoning_content`), `GET /v1/models`
- **Anthropic:** `POST /v1/messages` and `POST /v1/messages/count_tokens` (streaming, tool use, thinking blocks, prompt KV-cache reuse)
- **Dynamic LoRA hot-loading:** `POST /v1/lora` with `{"dir": "/path/to/adapter"}` (or `{"dir": ""}` to unload)
- **Diagnostics:** `GET /stats`

```sh
curl -s http://127.0.0.1:8089/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

### Structured Outputs with LLGuidance (Optional)

Constrained decoding (JSON Schema, Lark CFG, regex) works identically on Metal
and Vulkan via an optional runtime-loaded `libllguidance` shared library (zero
build dependency when unused):

```sh
# macOS / Linux (builds bin/libllguidance.{dylib,so} from guidance-ai/llguidance v1.0.1):
./scripts/build-llguidance.sh

# Windows PowerShell:
# git clone --depth 1 --branch v1.0.1 https://github.com/guidance-ai/llguidance.git $env:TEMP\llguidance
# Push-Location $env:TEMP\llguidance; cargo build --release --package llguidance; Pop-Location
# Copy-Item $env:TEMP\llguidance\target\release\llguidance.dll bin\llguidance.dll
```

The server auto-discovers `bin/libllguidance.{dylib,so}` / `bin\llguidance.dll`,
or you can point `XO_LLGUIDANCE_LIB` at the shared library directly. Supported
request fields on `/v1/chat/completions` and `/v1/messages`:

- `response_format`: `{"type": "json_object"}` or `{"type": "json_schema", "json_schema": {"schema": {...}}}`
- `grammar` (Lark / `%llguidance`, compatible with `llama.cpp`), `lark_grammar`, `json_schema`, `regex`

On thinking models, LLGuidance stays inactive during `<think>...</think>` and
engages automatically on the first post-thinking token (pass
`"grammar_in_thinking": true` to constrain inside thinking as well).

When `libllguidance` is loaded, requests with `tools` also automatically get
zero-overhead scoped tool-call schema constraining on Qwen 3/3.5/3.8/4 (JSON),
Qwen3-Coder (XML), and Gemma 4 (`call:NAME{...}`), activating only inside
`<tool_call>` / `<|tool_call>` spans (disable with `XO_LLG_TOOLS=0` or
`"strict_tools": false`, or require strictly with `"strict_tools": true`).

## Using with Claude Code and other harnesses

Start the local server once (Metal on macOS or Vulkan on Windows/Linux). For multi-turn coding agents, give the model enough context (`XO_QWEN_POS=65536` on Metal or `XO_VULKAN_CTX=32768` on Vulkan):

```sh
# macOS (Metal):
XO_QWEN_POS=65536 ./bin/metal serve MODEL_DIR 127.0.0.1:8089

# Linux (Vulkan):
XO_VULKAN_CTX=32768 ./bin/vulkan serve /path/to/model.gguf 127.0.0.1:8089 1
```

Optional server-side guards for thinking models in long agent loops: `XO_THINKING_BUDGET=3072` (caps `<think>` tokens per turn) and `XO_REPEAT_BREAKER=1` (breaks repetition loops).

### Claude Code (Anthropic Messages API)

Because `metal serve` and `vulkan serve` natively implement `POST /v1/messages` and `POST /v1/messages/count_tokens` (including SSE streaming, tool use, thinking blocks, and prompt KV-cache reuse), Claude Code connects directly with no proxy:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8089 \
ANTHROPIC_AUTH_TOKEN=local \
ANTHROPIC_API_KEY=local \
  claude --model local
```

Or run a single non-interactive prompt:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8089 ANTHROPIC_AUTH_TOKEN=local \
  claude --model local -p "Summarize the architecture of this repo."
```

The server ignores the auth token value and serves the loaded local model regardless of the `--model` string (you can also set `ANTHROPIC_MODEL=local` or `ANTHROPIC_DEFAULT_SONNET_MODEL=local` in your shell).

### OpenAI-compatible harnesses (Codex, Aider, OpenCode, Cline, Continue, Cursor)

Point any OpenAI-compatible coding harness or editor extension at `http://127.0.0.1:8089/v1` with any dummy API key and the model ID returned by `GET /v1/models`:

```sh
# OpenAI env-based CLIs (generic):
OPENAI_BASE_URL=http://127.0.0.1:8089/v1 OPENAI_API_KEY=local ...

# Aider:
OPENAI_API_BASE=http://127.0.0.1:8089/v1 OPENAI_API_KEY=local \
  aider --model openai/local

# OpenAI Codex CLI (using a custom provider pointing to 127.0.0.1:8089/v1):
codex -c model_provider=local \
  -c model_providers.local.name=local \
  -c model_providers.local.base_url=http://127.0.0.1:8089/v1 \
  -c model_providers.local.env_key=OPENAI_API_KEY \
  -m local
```

For GUI harnesses (**Cline**, **Roo Code**, **Continue**, **OpenCode**, **Cursor**), select **OpenAI Compatible** as the provider, set **Base URL** to `http://127.0.0.1:8089/v1`, **API Key** to `local`, and **Model** to `local` (or the model ID from `curl http://127.0.0.1:8089/v1/models`).

### Coding Agent ([xo-lang/hxo](https://github.com/xo-lang/hxo))

The native pure-Xo coding agent harness (`hxo`, built on [xo-lang/ambient](https://github.com/xo-lang/ambient)) lives in its own repository at [github.com/xo-lang/hxo](https://github.com/xo-lang/hxo). This repo includes a `.hxo.json` that automatically mounts `xo mcp` when you run `hxo` here:

```sh
# Against bin/metal serve or bin/vulkan serve (Anthropic /v1/messages):
hxo run --workspace /path/to/project --llm http://127.0.0.1:8089/v1 --model local \
  "Fix the failing test and run xo test ./..."

# Using the OpenAI /v1/chat/completions endpoint instead:
hxo run --workspace /path/to/project --api openai --llm http://127.0.0.1:8089/v1 --model local \
  "Fix the failing test and run xo test ./..."
```

## Native Metal Training & Fusion vs. Python / MLX

`bin/metal` includes a pure-Xo native Metal autograd, LoRA, GRPO (clipped ratio +
exact Schulman K3 KL), and GPU LoRA fusion engine — zero Python, zero PyTorch,
and zero `mlx_lm` required.

### Head-to-Head on Apple Silicon (`Qwen4-35B-A3B-MLX-4bit`, `r=32`, 40 layers, 256 experts, 504 LoRA tensors, Apple M5 Ultra)

| Benchmark | Python `mlx==0.32.5` + `mlx_lm` *(M5 NAX BF16, chunkwise WY)* | Pure-Xo Native Metal (`bin/metal`, `--bf16-ckpt 1 --fast-sft 1`) | Advantage |
| --- | --- | --- | --- |
| **Warm SFT step (`T=512`)** | `760–822 ms` *(cold st-1: `8.2–11.8s`)* | **`732 ms`** *(`11.38s` total 8-step wall vs. `30.84s`)* | **`1.04×–1.12×` faster/step** (`2.71×` end-to-end) |
| **Warm SFT step (`T=2048` / `~1,850` tok)** | `2,982 ms` *(3-rd median; cold st-1: `10.8–16.9s`)* | **`2,167 ms`** *(`2,034–2,264 ms`)* | **`1.38×` faster/step** |
| **Process dirty footprint (`T=512` / `T=2048`)** | `38.0–38.8 GB` / `44.5 GB` *(MLX peak: `34.0` / `36.2 GB`)* | **`3.62 GB` / `7.42 GB`** *(above `21.4 GB` mmap; `21.7–25.3 GB` wired)* | **`~1.5×–1.8×` less total peak RAM** (`6×–10.5×` smaller dirty footprint) |
| **Gradient parity (504 LoRA tensors, `T=128` / `T=512`)** | `gnorm=1.5866` / `0.8152` (BF16) | **`gnorm=1.599` / `0.803` (FP32)** | **`0.78%` / `1.50%` parity** |
| **35B LoRA fuse + 64-byte align (`252` Q8 tensors, 7 shards)** | `58.0s` (`36.27 GB` footprint, unaligned) | **`19.7s`** (`1.46–1.72 GB` footprint, **64-byte aligned**) | **`2.95×` faster**, **`21.5×` less peak RAM** |
| **Standalone fused speed (`q4bench` / `q4batch`)** | — | **`3,141–3,229 tok/s` `pp512` \| `136 tok/s` `B=1` \| `418.5 agg tok/s` `B=8`** | **`3.07×` batched decode** (+ `1.76×` MTP) |
| **Full 98-task 5-suite + SWE-20 eval (`64K` ctx)** | — | **`11.8–12.25 min`** (`Q4Slot` + `B=4` batched decode, `24–26 GB` peak) | **`2.80×–2.90×` vs serial (`34.3 min`)** |

**Why pure Xo + Metal outperforms Python `mlx_lm` on Apple Silicon:**

1. **Fused custom Metal kernels + single shared scratchpad:** Encodes an entire 40-layer forward, loss, and reverse activation-checkpointed backward pass into one Metal command buffer with SIMD-register Gated DeltaNet, `32×32×32` `simdgroup_float8x8` Q8/LoRA GEMMs, and expert-grouped Q4/Q5 MoE (reading each active expert **1×** per batch instead of `8×–16×`), reusing one layer scratchpad across all 40 layers.
2. **Chunked masked `lm_head`:** Gathers only supervised tokens (`mask > 0`) before the `[T, 248,320]` output projection and softmax, skipping `70–85%` of wasted prompt-token `lm_head` compute and saving `>3 GB` of GPU RAM at `max_len=2048` (`24.2 GB` peak tree RAM for 35B `T=2048` GRPO).
3. **Zero-copy single-binary workflow:** Serving (`metal serve`), rollout collection (`train collect-grpo` + [hxo](https://github.com/xo-lang/hxo)), training (`metal train-q4-lora` / `train-q4-grpo`), and GPU LoRA fusion (`metal fuse-lora` supporting Q8/Q5/Q4 affine and BF16/F16/F32 dense weights) share the exact same in-place mmap safetensors layout with no Python glue or venvs.

### Training & Fusion Commands

```sh
# Universal dense Transformer LoRA / GRPO (Llama, Gemma, Qwen, BF16/F32/Q4):
./bin/metal train-lora --model MODEL_DIR --data train.jsonl --out out-lora --rank 16 --alpha 32 --steps 50
./bin/metal train-grpo --model MODEL_DIR --data rollouts.jsonl --out out-grpo --kl-beta 0.08

# Mistral 5 Nano (95B-A7B) pure-Xo Metal spine LoRA & DFlash 2 drafter training:
./bin/metal train-m5-lora --model MODEL_DIR --data train.jsonl --out out-m5-lora --rank 16 --alpha 32 --max-len 512 --steps 60
./bin/metal train-m5-dflash2 --model MODEL_DIR --data train.jsonl --out out-m5-dflash2 --steps 100

# Qwen4-35B-A3B zero-copy hybrid LoRA / raw-chat GRPO (with NaN guards, val-data, kl-stop):
./bin/metal train-q4-lora --model MODEL_DIR --data train.jsonl --out out-lora --rank 32 --alpha 64 --max-len 1536 --steps 40
./bin/metal train-q4-grpo --model MODEL_DIR --data rollouts.jsonl --out out-grpo --rank 32 --alpha 64 --kl-beta 0.08 --max-len 2048

# GPU LoRA fusion + automatic 64-byte alignment (Q8/Q5/Q4 affine & BF16/F16/F32 dense):
./bin/metal fuse-lora --model MODEL_DIR --adapter out-grpo/final --out fused-model-4bit --align 64

# Pure-Xo eval, rollout collection, and SWE mining (`train/`):
(cd train && xo build -o ../bin/train .)
./bin/train eval --base-url http://127.0.0.1:8089/v1 --model qwen4 --xo xo --suite train/testdata/eval_xo_28.jsonl
./bin/train collect-grpo --base-url http://127.0.0.1:8089/v1 --model qwen4 --xo xo --out rollouts.jsonl
```

## Layout

| Directory | What | Module |
|---|---|---|
| `engine/` | Metal inference, LoRA/GRPO training & GPU fusion (`metal/`), Vulkan compute engine (`vulkan/`), MLX comparison backend (`mlx/`), Inkling CPU reference (`inkref/`), tokenizer, chat templates, sampler plugins & LLGuidance shim (`chat/`) | `github.com/xo-lang/llm/engine` |
| `train/` | pure-Xo evaluation suites (`eval`, `eval-agent`), G=4 GRPO rollout collector (`collect-grpo`), FAIL-TO-PASS SWE miner (`mine-swe`), SFT data builder, and benchmark scorers (`bin/train`) | `github.com/xo-lang/llm/train` |
| `serve/` | `proxy/`: the Anthropic endpoint in front of llama.cpp's server | `github.com/xo-lang/llm/serve` |
| `bench/` | benchmark scripts and dated results files | |
| `docs/` | distilled training, Metal & harness playbook ([training-and-harness-playbook.md](docs/training-and-harness-playbook.md)), Qwen4 serving & tuning guide ([qwen4-serving-and-tuning.md](docs/qwen4-serving-and-tuning.md)), and engine notes | |

`serve` imports `engine`'s chat package (never the reverse), and `train` imports
`engine/chat` for native tokenization. The committed `xo.work` builds all modules
together from the repository root (`0` Python files). The Ambient coding agent
harness (`hxo`) lives in [xo-lang/hxo](https://github.com/xo-lang/hxo).

## License

MIT, see [LICENSE](LICENSE). Parts ported or copied from other projects
keep their own headers and licenses; [NOTICE](NOTICE) lists them.
