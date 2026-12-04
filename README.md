# xo-lang/llm

Language model inference, an API server and a coding agent, written in
[Xo](https://github.com/xo-lang/xo), with no ML framework:

- **macOS (Apple Silicon) via Metal** (`engine/metal/`): Metal Shading Language
  kernels built in Xo and compiled on startup; reads 4-bit MLX safetensors in
  place, with MTP speculative decoding and dynamic LoRA hot-loading.
- **Windows & Linux via Vulkan** (`engine/vulkan/`): zero-SDK Vulkan 1.1+
  compute backend (loads `vulkan-1.dll` / `libvulkan.so.1` dynamically) with
  embedded SPIR-V shaders, DP4A `Q8_1` quantized kernels, FP16 KV cache / Flash
  Attention 2, GGUF (`Q4_0`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`) and safetensors
  loading, and dynamic LoRA hot-loading.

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

### Metal (`engine/metal/`) — 4-bit MLX safetensors

| Family | Source file |
|---|---|
| SmolLM2 | `engine/metal/llama.xo` |
| Gemma 4 E2B, E4B | `engine/metal/gemma.xo` |
| Gemma 4 26B (mixture of experts) | `engine/metal/moe.xo` |
| Qwen3 mixture of experts | `engine/metal/qwen.xo` |
| Qwen3.5 / Qwen3.8 (dense & MoE) | `engine/metal/qwen35.xo` |
| GLM-5.3-Flash | `engine/metal/glm5.xo` |
| DeepSeek-V4.1-Flash | `engine/metal/ds41.xo` |
| Inkling 2 Mini | `engine/metal/ink.xo` |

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

Generate from a prompt, or serve a model:

```sh
./bin/metal gen MODEL_DIR "Write a haiku about Metal." 64
./bin/metal serve MODEL_DIR 127.0.0.1:8089
```

### Windows (PowerShell, Vulkan)

Build the zero-SDK C shims, Vulkan engine, and coding agent:

```powershell
clang -O2 -Wall -Wextra -Wno-unused-parameter -c engine\chat\xollg.c -o engine\chat\xollg.o
llvm-ar rcs engine\chat\libxollg.a engine\chat\xollg.o
del engine\chat\xollg.o

clang -O2 -Wall -Wextra -Wno-unused-parameter -c engine\vulkan\xovulkan.c -o engine\vulkan\xovulkan.o
llvm-ar rcs engine\vulkan\libxovulkan.a engine\vulkan\xovulkan.o
del engine\vulkan\xovulkan.o

mkdir -Force bin | Out-Null
Push-Location engine\vulkan; xo build -o ..\..\bin\xo-vulkan.exe .; Pop-Location
Push-Location agent;         xo build -o ..\bin\xo-agent.exe .;     Pop-Location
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

- **OpenAI:** `POST /v1/chat/completions` (streaming, tool calling, `reasoning_content`), `GET /v1/models`
- **Anthropic:** `POST /v1/messages` (streaming, tool use, thinking blocks)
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
zero-overhead scoped tool-call schema constraining on Qwen 3/3.5/3.8 (JSON),
Qwen3-Coder (XML), and Gemma 4 (`call:NAME{...}`), activating only inside
`<tool_call>` / `<|tool_call>` spans (disable with `XO_LLG_TOOLS=0` or
`"strict_tools": false`, or require strictly with `"strict_tools": true` /
`xo-agent --strict-tools`).

### Coding Agent (`agent/`)

Run the native Xo agent against either `metal serve`, `vulkan serve`, or any
OpenAI/Anthropic-compatible server:

```sh
./bin/agent run --workspace /path/to/project --api openai --llm http://127.0.0.1:8089/v1 --model qwen3 --xo xo "Fix the failing test and run xo test ./..."
```

## Layout

| Directory | What | Module |
|---|---|---|
| `engine/` | Metal kernels and models (`metal/`), Vulkan compute engine (`vulkan/`), MLX comparison backend (`mlx/`), Inkling CPU reference (`inkref/`), tokenizer, chat templates, sampler plugins & LLGuidance shim (`chat/`), LoRA training pieces (`train/`) | `github.com/xo-lang/llm/engine` |
| `serve/` | `proxy/`: the Anthropic endpoint in front of llama.cpp's server | `github.com/xo-lang/llm/serve` |
| `agent/` | native coding agent daemon & CLI supporting Anthropic and OpenAI APIs on macOS, Linux, and Windows ([agent/README.md](agent/README.md)) | `github.com/xo-lang/llm/agent` |
| `bench/` | benchmark scripts and dated results files | |
| `docs/` | engine notes | |

`serve` imports `engine`'s chat package (never the reverse), and `agent`
needs neither. The committed `xo.work` builds the three modules together
from the repository root.

## License

MIT, see [LICENSE](LICENSE). Parts ported or copied from other projects
keep their own headers and licenses; [NOTICE](NOTICE) lists them.
