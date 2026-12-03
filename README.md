# xo-lang/llm

Language model inference, an API server and a coding agent, written in
[Xo](https://github.com/xo-lang/xo). The engine runs models on the GPU of
an Apple silicon Mac through Metal, with no ML framework: the kernels are
Metal Shading Language text built in Xo and compiled when the engine
starts, and the model's safetensors files are read in place, so a model
of any size opens at the cost of its header.

## Requirements

- macOS on Apple silicon, with enough memory for the model's weights.
- Xo 0.58.0 or later (`xo version`), from
  [xo-lang/xo releases](https://github.com/xo-lang/xo/releases).
- The Xcode command line tools (clang), for the engine's small
  Objective-C bridge to Metal (`engine/metal/build.sh`).

## Models

The engine reads 4 bit MLX safetensors checkpoints as downloaded from
Hugging Face (`config.json`, `tokenizer.json`, the safetensors files).

| Family | Source file |
|---|---|
| SmolLM2 | `engine/metal/llama.xo` |
| Gemma 4 E2B, E4B | `engine/metal/gemma.xo` |
| Gemma 4 26B (mixture of experts) | `engine/metal/moe.xo` |
| Qwen3 mixture of experts | `engine/metal/qwen.xo` |
| Qwen3.5 mixture of experts | `engine/metal/qwen35.xo` |
| GLM-5.3-Flash | `engine/metal/glm5.xo` |
| DeepSeek-V4.1-Flash | `engine/metal/ds41.xo` |
| Inkling 2 Mini | `engine/metal/ink.xo` |

[engine/README.md](engine/README.md) has each family's checkpoint,
settings and measured speed.

## Quick start

Build the Metal engine and check that every kernel compiles:

    cd engine/metal && ./build.sh && xo build -o metalgen .
    ./metalgen kcheck

Generate from a prompt, or serve a model:

    ./metalgen gen MODEL_DIR "Write a haiku about Metal." 64
    ./metalgen serve MODEL_DIR 127.0.0.1:8089

The server speaks the OpenAI (`/v1/chat/completions`, `/v1/models`) and
Anthropic (`/v1/messages`) APIs:

    curl -s http://127.0.0.1:8089/v1/chat/completions -H 'content-type: application/json' -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'

## Layout

| Directory | What | Module |
|---|---|---|
| `engine/` | Metal kernels and model code (`metal/`), the MLX form kept for comparison (`mlx/`), a CPU reference for Inkling's math (`inkref/`), the tokenizer and chat templates (`chat/`), LoRA training pieces (`train/`) | `github.com/xo-lang/llm/engine` |
| `serve/` | `proxy/`: the Anthropic endpoint in front of llama.cpp's server | `github.com/xo-lang/llm/serve` |
| `agent/` | a coding agent daemon that talks to any Anthropic style server over HTTP ([agent/README.md](agent/README.md)) | `github.com/xo-lang/llm/agent` |
| `bench/` | benchmark scripts and dated results files | |
| `docs/` | engine notes | |

`serve` imports `engine`'s chat package (never the reverse), and `agent`
needs neither. The committed `xo.work` builds the three modules together
from the repository root.

## License

MIT, see [LICENSE](LICENSE). Parts ported or copied from other projects
keep their own headers and licenses; [NOTICE](NOTICE) lists them.
