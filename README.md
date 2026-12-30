# xollm (`xo-lang/llm`)

**`xollm`** (`xollm` on macOS/Linux, `xollm.exe` on Windows) is a standalone, zero-Python LLM inference, serving, training, and quantization engine written in pure **[Xo](https://github.com/xo-lang/xo)** (`0` `.py` files, no PyTorch, no CUDA toolkit, no virtual environments).

- **Prebuilt Binaries (macOS Apple Silicon Metal & Windows `x86_64` Vulkan):** [**GitHub Releases (`v0.1.0`)**](https://github.com/xo-lang/llm/releases/latest)
- **Models on Hugging Face (`Xo-Atlas 95B` & `16 GB` VRAM Editions):** [**`huggingface.co/xolang`**](https://huggingface.co/xolang)
- **Native Coding Agent Harness:** [**`xo-lang/hxo`**](https://github.com/xo-lang/hxo)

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
# 16 GB VRAM GPUs (12.52 GiB + bundled MTP K=2 — fits 100% in physical VRAM, 0 MiB host spill):
hf download xolang/qwen3.8-27b-q4-q3-16gb --local-dir .\qwen3.8-27b-q4-q3-16gb
.\xollm.exe serve .\qwen3.8-27b-q4-q3-16gb 0.0.0.0:8080 --vram-budget 13.5

# 16 GB VRAM + 32 GB RAM PCs (35.4 GiB 95B MoE — auto-splits hot MXFP4 in VRAM + cold MX2 in pinned RAM):
hf download xolang/xo-atlas-95b-a3b-mxfp4-mx2 --local-dir .\xo-atlas-95b-a3b-mxfp4-mx2
.\xollm.exe serve .\xo-atlas-95b-a3b-mxfp4-mx2 0.0.0.0:8080
```

---

## Featured Models on [`huggingface.co/xolang`](https://huggingface.co/xolang)

| Repository | Footprint | Target Hardware | Highlights |
| :--- | :---: | :--- | :--- |
| [**`xolang/xo-atlas-95b-a3b-mxfp4`**](https://huggingface.co/xolang/xo-atlas-95b-a3b-mxfp4) | `~50 GiB` | `64–96 GB` Macs / Workstations | Flagship `4-bit OCP MXFP4` + `DTop-p` (`A3B`) + `MTP K=2` (**`15/15`** on [`bench/atlus-h2h`](bench/atlus-h2h/main.xo), **`149–154 tok/s`** on M5 Ultra) |
| [**`xolang/xo-atlas-95b-a3b-mxfp4-mx2`**](https://huggingface.co/xolang/xo-atlas-95b-a3b-mxfp4-mx2) | `35.4 GiB` | `48 GB` Laptops / `16 GB` GPU + `32 GB` RAM | Sensitivity-tiered `160` `4-bit MXFP4` + `352` `2-bit MX2` experts (**`6/6`** coding, **`81–85 tok/s`** on M5 Pro with `0 MB` swap) |
| [**`xolang/xo-atlas-engram-mx2`**](https://huggingface.co/xolang/xo-atlas-engram-mx2) | `51.5 GiB` *(SSD)* | NVMe SSD (`--engram`) | Optional `2-bit MX2` NVMe-streamed conditional memory (`< 100 MB` RAM overhead; boosts `11/15 -> 13/15`) |
| [**`xolang/qwen3.8-27b-q4-q3-16gb`**](https://huggingface.co/xolang/qwen3.8-27b-q4-q3-16gb) | `12.52 GiB` | `16 GB` VRAM GPUs / `24 GB` Macs | Mixed `4-bit / 3-bit` MLX + bundled `mtp.safetensors` (`K=2`), **`14/15`** accuracy, `0 MiB` Windows WDDM spill |

### Supported Model Families

| Family | Metal (`engine/metal/`) | Vulkan (`engine/vulkan/`) | Key Capabilities |
| :--- | :---: | :---: | :--- |
| **Mistral 5 / Xo-Atlas (`95B`)** | MLX (`MXFP4` / `MX2`) | MLX (`MXFP4` / `MX2`) | `DTop-p` indirect MoE, `DSA` sparse attention, `1-layer MTP`, `SSD Engram`, Metal LoRA trainer |
| **Qwen 3.5 / 3.8 (`27B`–`397B`)** | MLX (`3/4/8-bit`) | GGUF & MLX (`3/4/8-bit`) | Gated DeltaNet + GQA, native `mtp.safetensors` (`K=2`), `q35-pack-16gb` |
| **Qwen 4 (`35B-A3B`)** | MLX (`4-bit`) | — | Metal 4, `MTP` & `DFlash 2` (`239 tok/s` on M5 Ultra), native LoRA / GRPO trainer |
| **Muse Glimmer 1.5 (`30B`)** | MLX (`4/8-bit`) | — | `DFlash 2` speculative decoding, `imatrix` `Q4` (`13 GB`) |
| **Gemma 4 (`E2B` / `E4B` / `26B`)** | MLX | GGUF (`Q4_K` / `Q6_K`) | Text + multimodal vision tower (`vision-serve`, `vm-drive`) |
| **DeepSeek-V4.1-Flash & GLM-5.3** | MLX | — | 4-stream hyper-connections, NVMe Engram, expert streaming |
| **Llama / SmolLM2** | Safetensors / GGUF | Safetensors / GGUF | Dense baseline, universal `train-lora` & `train-grpo` |

*(See [engine/README.md](engine/README.md) and [`docs/`](docs/) for per-model kernel notes and MLX vs. pure-Xo training benchmarks.)*

---

## Drop-In HTTP Server & Coding Agents

`xollm serve` exposes OpenAI, Anthropic, and `llama-server`-compatible endpoints on macOS, Linux, and Windows:

- **OpenAI:** `POST /v1/chat/completions`, stateful `POST /v1/responses`, `GET /v1/models`
- **Anthropic (Claude Code):** `POST /v1/messages`, `POST /v1/messages/count_tokens`
- **Runtime & Health:** `GET /health` (`200 {"status":"ok"}`), `POST /v1/lora` (hot-swap LoRA), `GET /stats`
- **Optional Grammar Constraining:** Drop `libllguidance.{dylib,so}` / `llguidance.dll` into `bin/` (or run `./scripts/build-llguidance.sh`) for zero-overhead `json_schema`, Lark `grammar`, and strict tool-call schema enforcement.

### Connect Coding Agents (`Claude Code`, `Codex`, `Aider`, `Cline`, `hxo`)

```sh
# Claude Code (direct Anthropic /v1/messages — no proxy required):
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=local claude --model local

# Aider / OpenAI-compatible CLIs & IDE extensions (Cline, Roo, Continue, Cursor):
OPENAI_API_BASE=http://127.0.0.1:8080/v1 OPENAI_API_KEY=local aider --model openai/local

# Native Xo Coding Agent (github.com/xo-lang/hxo):
hxo run --workspace /path/to/project --llm http://127.0.0.1:8080/v1 --model local "Run tests and fix failures"
```

---

## Building `xollm` from Source

Requires **[Xo](https://github.com/xo-lang/xo/releases)** (`0.68+`) and `clang` (`llvm-ar` or `ar`). Zero Vulkan or Python SDKs needed.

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

## Native Metal Training, Packing & LoRA Fusion

On Apple Silicon, `xollm` includes a zero-Python autograd, LoRA, GRPO, and checkpoint-packing engine ([full benchmarks vs. `mlx_lm`](docs/training-and-harness-playbook.md)):

```sh
xollm train-lora    --model MODEL_DIR --data train.jsonl    --out out-lora --rank 16 --alpha 32 --steps 50
xollm train-q4-grpo --model MODEL_DIR --data rollouts.jsonl --out out-grpo --rank 32 --alpha 64 --kl-beta 0.08
xollm fuse-lora     --model MODEL_DIR --adapter out-lora    --out fused-4bit --align 64

# Pack sensitivity-tiered checkpoints & extract FP8 SSD Engrams:
xollm m5-pack-togo          --model BASE_DIR --out OUT_DIR --k-hot 160
xollm q35-pack-16gb         --model QWEN_DIR --out OUT_DIR
xollm m5-extract-engram-fp8 --shards SHARDS_DIR --out ENGRAM_DIR
```

---

## Repository Layout

| Directory | Contents |
| :--- | :--- |
| `engine/metal/` | Apple Silicon Metal inference, `MTP` / `DFlash 2` speculative decoding, checkpoint packers, and native LoRA/GRPO trainer |
| `engine/vulkan/` | Cross-platform Windows & Linux Vulkan 1.2+ compute engine (`vulkan-1.dll` / `libvulkan.so.1`, zero SDK) |
| `engine/chat/` | Shared OpenAI & Anthropic HTTP server, BPE & Tekken tokenizers, chat templates, SSD Engram tools, and LLGuidance bridge |
| `train/` | Pure-Xo evaluation runners (`eval`, `eval-agent`), `G=4` GRPO rollout collector, and SWE commit miner |
| `bench/` | Programmatically graded benchmarks (including [`bench/atlus-h2h`](bench/atlus-h2h/main.xo) and [`bench/xo-multistep`](bench/xo-multistep/README.md)) |
| `docs/` | Architecture notes, Metal 4 tuning guides, and pure-Xo vs. MLX training playbooks |

## License

MIT — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
