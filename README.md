# xollm (`xo-lang/llm`)

**`xollm`** (`xollm` on macOS/Linux, `xollm.exe` on Windows) is a standalone, zero-Python LLM inference, multi-model co-reasoning (**`Xo-Pantheon`**), serving, training, and quantization engine written in pure **[Xo](https://github.com/xo-lang/xo)** (`0` `.py` files, no PyTorch, no CUDA toolkit, no virtual environments).

- **Prebuilt Binaries (macOS Apple Silicon Metal 4 & Windows `x86_64` Vulkan 1.2+):** [**GitHub Releases (`v0.2.5`)**](https://github.com/xo-lang/llm/releases/latest)
- **Models on Hugging Face (`Xo-Atlas 95B`, `Xo-Athena 27B` & `16 GB` VRAM Editions):** [**`huggingface.co/xolang`**](https://huggingface.co/xolang)
- **Native Coding Agent Harness:** [**`xo-lang/hxo`**](https://github.com/xo-lang/hxo)

---

## Why `xollm`

- **`Xo-Pantheon` Live Multi-Model Co-Reasoning:** Instead of treating models as isolated black boxes, `xollm` monitors internal decode telemetry (`ThinkingBudget` pressure, `[THINK]` loop detection, `< 2 ms` KV-cache `fork()`, and `Xo-Pulse` hidden-state probes) to route and splice an open chain-of-thought mid-turn between **`Xo-Atlas` (`95B` sparse MoE at `140–154 tok/s`)** and **`Xo-Athena` (`27B` dense `3:1` Gated-DeltaNet + GQA)** — scoring **`77.3%` (`174/225`)** on the full Aider Polyglot benchmark (`100%` C++, `50.2%` Pass@1) locally.
- **Two-Tier Live Cartridge Stack (`LoRA` + `0 MB`-RAM NVMe SSD `Engrams`):** Hot-swap GPU LoRA adapters (`POST /v1/lora`) alongside `< 1 ms`, `0 MB`-RAM NVMe SSD Engram cartridges (`POST /v1/engram`, `--engram-pack`, or per-request `"engram": "base+xo"`). A single shared SSD Engram table can be mounted simultaneously by different model architectures (`Xo-Atlas` and `Xo-Athena`) via compact `~24–32 MiB` projection sockets.
- **Faster Than `llama.cpp` on `16 GB` Windows GPUs (`4-Bit` Hybrid + Native `K=2` MTP):** Keeps native `K=2` Multi-Token Prediction (`MTP`) speculative rollback, dynamic LoRAs, `32K` `Q8` KV caching (`0 MiB` PCIe spill), and multimodal image/video vision active together — delivering **`40.5 tok/s` CLI / `38.3 tok/s` `32K` server** (`1.30×` `llama.cpp`'s `31 tok/s`) on a `16 GB` RTX 3080 Ti Laptop GPU via Windows' built-in `vulkan-1.dll`.

---

## 30-Second Quick Start (Prebuilt `xollm` Binary)

### macOS (Apple Silicon `M1–M5`, Metal)
```sh
curl -LO https://github.com/xo-lang/llm/releases/latest/download/xollm-darwin-arm64.tar.gz
tar -xzf xollm-darwin-arm64.tar.gz

# Download & serve Xo-Atlas 95B (35.4 GiB — fits 48 GB Macs with 0 swap, 81–85 tok/s):
hf download xolang/xo-atlas-95b-a3b-mxfp4-mx2 --local-dir ./xo-atlas-95b-a3b-mxfp4-mx2
./darwin-arm64/xollm serve ./xo-atlas-95b-a3b-mxfp4-mx2 127.0.0.1:8080
```

### Windows (`x86_64`, NVIDIA / AMD / Intel Vulkan 1.2+)
1. Download and unzip [**`xollm-windows-amd64.zip`**](https://github.com/xo-lang/llm/releases/latest/download/xollm-windows-amd64.zip) (uses Windows' built-in `vulkan-1.dll` — no CUDA install needed).
2. Download a model alongside `xollm.exe` and run:
```powershell
# 16 GB VRAM GPUs (Xo-Athena / Qwen 3.8 27B + MTP K=2 — 32K context in VRAM, 0 MiB spill, 38–40.5 tok/s):
hf download xolang/qwen3.8-27b-q4-q3-16gb --local-dir .\qwen3.8-27b-q4-q3-16gb
.\xollm.exe serve .\qwen3.8-27b-q4-q3-16gb 0.0.0.0:8080 --vram-budget 14.5 --ctx 32768

# 16 GB VRAM + 32 GB RAM PCs (35.4 GiB 95B MoE — auto-splits hot MXFP4 in VRAM + cold MX2 in pinned RAM):
hf download xolang/xo-atlas-95b-a3b-mxfp4-mx2 --local-dir .\xo-atlas-95b-a3b-mxfp4-mx2
.\xollm.exe serve .\xo-atlas-95b-a3b-mxfp4-mx2 0.0.0.0:8080
```

---

## `Xo-Pantheon`: Zero-Flag Multi-Model Co-Reasoning

Drop a `pantheon.json` manifest into a directory and pass that directory straight to `xollm serve` (works co-resident in unified memory on a single `96 GB+` Mac, or across two machines over HTTP across macOS Metal and Windows Vulkan):

```json
{
  "fast_model": "../xo-atlas-95b-a3b-mxfp4",
  "deep_model": "../xo-athena-27b-flagship",
  "engram": "../xo-atlas-engram-mx2",
  "engram_packs": {
    "xo": "../xo-atlas-engram-xo"
  },
  "mode": "auto_coplan",
  "relay_think_tokens": 768,
  "ctx": 32768
}
```
*(To host **`Xo-Athena`** on a second machine or GPU instead of co-resident in one process, replace `"deep_model"` with `"deep_url": "http://192.168.0.112:18810"`.)*

```sh
xollm serve ./xo-pantheon 127.0.0.1:8080
```

### Routing & Co-Reasoning Modes (`"mode"` or per-request `"model"`)
- **`xo-pantheon` (`"auto"`):** Fast **`Xo-Atlas` (`95B`)** handles confident turns at `140+ tok/s`; automatically escalates to **`Xo-Athena` (`27B` dense)** for **Draft-Review** whenever internal `[THINK]`-uncertainty (`ThinkingBudget` / `RepeatBreaker`) or structural validation triggers.
- **`xo-auto-coplan` (`"auto_coplan"`):** Runs `Xo-Atlas` unanchored on confident turns; when uncertainty or a retry error triggers, `Xo-Athena` writes a compact `768`-token invariant checklist / root-cause diagnosis directly into `Xo-Atlas`'s **open `[THINK]` stream** (`close_think=false`) so `Xo-Atlas` synthesizes the final code at `145 tok/s`.
- **`xo-co-plan` (`"co_plan"`):** Always-on Turn-1 `Xo-Athena` `768`-token architectural checklist spliced into `Xo-Atlas` Open-Think synthesis (`61.1%` first-try Pass@1 on `Mini-18`).
- **`xo-atlas` / `xo-athena`:** Pin individual requests directly to the Fast (`Xo-Atlas`) or Deep (`Xo-Athena`) engine on the same port.

---

## Featured Models on [`huggingface.co/xolang`](https://huggingface.co/xolang)

| Repository | Footprint | Target Hardware | Highlights |
| :--- | :---: | :--- | :--- |
| [**`xolang/xo-atlas-95b-a3b-mxfp4`**](https://huggingface.co/xolang/xo-atlas-95b-a3b-mxfp4) | `~50–55 GiB` | `64–96 GB` Macs / Workstations | Fine-tuned `95B` sparse MoE (`Q8` spine + `512/512` `MXFP4` + `MTP K=2` + Pixtral vision), **`76.9%` (`173/225`)** Aider Polyglot solo at **`146 tok/s`** on M5 Ultra |
| [**`xolang/xo-atlas-95b-a3b-mxfp4-mx2`**](https://huggingface.co/xolang/xo-atlas-95b-a3b-mxfp4-mx2) | `35.4 GiB` | `48 GB` Laptops / `16 GB` GPU + `32 GB` RAM | Sensitivity-tiered `160` `4-bit MXFP4` + `352` `2-bit MX2` experts (**`81–85 tok/s`** on M5 Pro with `0 MB` swap) |
| [**`xolang/qwen3.8-27b-q4-q3-16gb`**](https://huggingface.co/xolang/qwen3.8-27b-q4-q3-16gb) *(**`Xo-Athena` 16GB**)* | `12.52 GiB` | `16 GB` VRAM GPUs / `24–48 GB` Macs | `3:1` Gated-DeltaNet + GQA + bundled `mtp.safetensors` (`K=2`) + lazy `BF16` 3D-patch image/video vision; **`40.5 tok/s`** (`32K` ctx, `0 MiB` spill) on `16 GB` RTX 3080 Ti |
| [**`xolang/xo-atlas-engram-mx2`**](https://huggingface.co/xolang/xo-atlas-engram-mx2) | `51.5 GiB` *(SSD)* | NVMe SSD (`--engram`) | Shared `2-bit MX2` NVMe-streamed conditional memory (`0 MB` table RAM; mountable on both `Xo-Atlas` and `Xo-Athena` via `~24–32 MiB` sockets) |

### Supported Model Families

| Family | Metal (`engine/metal/`) | Vulkan (`engine/vulkan/`) | Key Capabilities |
| :--- | :---: | :---: | :--- |
| **Mistral 5 / `Xo-Atlas` (`95B`)** | MLX (`Q8` + `MXFP4` / `MX2`) | MLX (`MXFP4` / `MX2`) | Phase-split MoE, `DSA` sparse attention, `MTP K=2`, Pixtral image vision, `SSD Engram` hot-swap, native Metal trainer |
| **Qwen 3.5 / 3.8 / `Xo-Athena` (`27B`–`397B`)** | MLX (`3/4/8-bit`) | GGUF & MLX (`3/4/8-bit`) | `3:1` Gated-DeltaNet + GQA, `MTP K=2`, `32K` `Q8` KV, multi-slot `< 2 ms` `fork()`, 3D-patch image & video vision, `SSD Engram` + dynamic LoRA, `train-q35-*` |
| **Qwen 4 (`35B-A3B`)** | MLX (`4-bit`) | — | Metal 4, `MTP` & `DFlash 2` (`239 tok/s` on M5 Ultra), native LoRA / GRPO trainer |
| **Muse Glimmer 1.5 (`30B`)** | MLX (`4/8-bit`) | — | `DFlash 2` speculative decoding, `imatrix` `Q4` (`13 GB`) |
| **Gemma 4 (`E2B` / `E4B` / `26B`)** | MLX | GGUF (`Q4_K` / `Q6_K`) | Text + multimodal vision tower across Metal & Vulkan |
| **4-Stream Hyper-Connection MoEs** | MLX | — | 4-stream hyper-connections, NVMe Engram conditional memory, expert streaming |
| **Llama / SmolLM2** | Safetensors / GGUF | Safetensors / GGUF | Dense baseline, universal `train-lora` & `train-grpo` |

*(See [engine/README.md](engine/README.md) and [`docs/`](docs/) for per-model kernel notes and pure-Xo Metal training benchmarks.)*

---

## Drop-In HTTP Server, Multimodal Vision & Live Cartridges

`xollm serve` exposes OpenAI, Anthropic, and `llama-server`-compatible endpoints on macOS, Linux, and Windows:

- **OpenAI:** `POST /v1/chat/completions` (streaming SSE `delta.reasoning_content`, `delta.tool_calls`, `stream_options.include_usage`, and base64/URL image & video inputs), stateful `POST /v1/responses`, `POST /v1/embeddings`, `GET /v1/models`
- **Anthropic (Claude Code):** `POST /v1/messages` (text, tools, thinking, and vision blocks), `POST /v1/messages/count_tokens`
- **Live Two-Tier Cartridges & Telemetry:**
  - `POST /v1/lora` — hot-load or unload dynamic GPU LoRA adapters with zero server restart
  - `GET /v1/engram` & `POST /v1/engram` — mount, stack, hot-swap, or unmount `0 MB`-RAM NVMe SSD Engram cartridges (`{"active": ["base", "xo"]}`), or select per request via `"engram": "base+xo"`
  - `GET /health` (`200 {"status":"ok"}`) & `GET /stats` (KV cache hits, MTP acceptance, `Xo-Pantheon` fast/deep/relay turns, VRAM/host bytes)
- **Built-In Reasoning Guardrails & Grammar:** Adaptive `ThinkingBudget` (`3,072 -> 5,120` tokens on error turns), `[THINK]`-only `RepeatBreaker`, and optional `libllguidance` (`json_schema` / Lark `grammar`).

### Connect Coding Agents (`Claude Code`, `Codex`, `Aider`, `Cline`, `hxo`)

```sh
# Claude Code (direct Anthropic /v1/messages — no proxy required):
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=local claude --model xo-pantheon

# Aider / OpenAI-compatible CLIs & IDE extensions (Cline, Roo, Continue, Cursor):
OPENAI_API_BASE=http://127.0.0.1:8080/v1 OPENAI_API_KEY=local aider --model openai/xo-pantheon

# Native Xo Coding Agent (github.com/xo-lang/hxo):
hxo run --workspace /path/to/project --llm http://127.0.0.1:8080/v1 --model xo-pantheon "Run tests and fix failures"
```

---

## Building `xollm` from Source

Requires **[Xo](https://github.com/xo-lang/xo/releases)** (`0.70+`) and `clang` (`llvm-ar` or `ar`). Zero Vulkan or Python SDKs needed.

### macOS & Linux
```sh
sh scripts/build.sh
sh scripts/install.sh   # installs relocatable xollm to ~/.local/bin (override with PREFIX=...)
xollm info && xollm kcheck
```

### Windows (`PowerShell`)
```powershell
clang -O2 -c engine\chat\xollg.c -o engine\chat\xollg.o; llvm-ar rcs engine\chat\libxollg.a engine\chat\xollg.o
clang -O2 -c engine\vulkan\xovulkan.c -o engine\vulkan\xovulkan.o; llvm-ar rcs engine\vulkan\libxovulkan.a engine\vulkan\xovulkan.o
del engine\chat\xollg.o, engine\vulkan\xovulkan.o
Push-Location engine\vulkan; xo build -o ..\..\bin\xollm.exe .; Pop-Location
.\bin\xollm.exe info; .\bin\xollm.exe kcheck
```

---

## Native Metal Training, Engram Cartridges & Checkpoint Packing

On Apple Silicon, `xollm` includes a zero-Python Metal autograd, LoRA, GRPO, SSD Engram socket, and checkpoint-packing engine ([full benchmarks vs. `mlx_lm`](docs/training-and-harness-playbook.md)):

```sh
# Train LoRA adapters & Shared SSD Engram sockets (dense, Qwen 3.8 / Xo-Athena, Qwen 4, Xo-Atlas):
xollm train-q35-engram --model ATHENA_DIR --engram ENGRAM_DIR --data train.jsonl --eval val.jsonl --out engram_socket.safetensors
xollm train-q35-lora   --model ATHENA_DIR --engram ENGRAM_DIR --engram-adapter engram_socket.safetensors --data train.jsonl --out out-lora --rank 32 --alpha 64
xollm train-lora       --model MODEL_DIR  --data train.jsonl    --out out-lora --rank 16 --alpha 32 --steps 50
xollm train-q4-grpo    --model MODEL_DIR  --data rollouts.jsonl --out out-grpo --rank 32 --alpha 64 --kl-beta 0.08
xollm fuse-lora        --model MODEL_DIR  --adapter out-lora    --out fused-4bit --align 64

# Build domain SSD Engram cartridges, calibrate Xo-Pulse probes & pack checkpoints:
xollm build-engram-pack     --model BASE_DIR --data domain.jsonl --out ./xo-engram-domain
xollm m5-pack-togo          --src BASE_DIR   --out OUT_DIR --k-hot 160
xollm q35-pack-16gb         --model QWEN_DIR --out OUT_DIR --flagship
xollm m5-extract-engram-fp8 --shards SHARDS_DIR --out ENGRAM_DIR
```

---

## Repository Layout

| Directory | Contents |
| :--- | :--- |
| `engine/metal/` | Apple Silicon Metal 4 inference, `MTP` / `DFlash 2` speculative decoding, multimodal vision, SSD Engram runtime, packers, and native LoRA / GRPO / Engram trainers |
| `engine/vulkan/` | Cross-platform Windows & Linux Vulkan 1.2+ compute engine (`DP4A` + `coop_matrix`, vision, `Q8` KV, SSD Engrams — zero SDK) |
| `engine/chat/` | `Xo-Pantheon` multi-model router & co-reasoning engine, OpenAI/Anthropic HTTP server, tokenizers, chat templates, and LLGuidance bridge |
| `train/` | Pure-Xo evaluation runners (`eval`, `eval-agent`), `G=4` GRPO rollout collector, and SWE commit miner |
| `bench/` | Programmatically graded benchmarks (including `bench/polyglot`, [`bench/atlus-h2h`](bench/atlus-h2h/main.xo), and [`bench/xo-multistep`](bench/xo-multistep/README.md)) |
| `docs/` | Architecture notes, Metal 4 tuning guides, and pure-Xo vs. MLX training playbooks |

## License

MIT — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
