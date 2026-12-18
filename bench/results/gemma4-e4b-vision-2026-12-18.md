# Gemma 4 E4B Vision Tower on Metal: Receipt (2026-12-18)

Hardware: Apple M5 Ultra. Model: `mlx-community/gemma-4-e4b-it-4bit` (vision tower BF16, projector
Q4). Reference: `mlx-vlm 0.8.5` on `mlx 0.33.0` (Python 3.12 venv made with `uv`, outside the repo).
Image: a 1440x900 Windows 11 desktop screenshot (a Visor VM frame), resized by mlx-vlm's processor.

Code: `engine/metal/gemma_vision.xo`, `engine/metal/kernels/gemma_vision.metal`, tests in
`engine/metal/gemma_vision_test.xo`; image soft tokens into the text model in `gemma.xo`
(`Gemma.img*`, `gemma_run`).

## 1. What runs

`pixels -> 16x16x3 patches (2p - 1) -> input_proj + 2D position table -> 16 x [norm, clipped q/k/v,
q/k norms + v plain norm, 2D RoPE (theta 100, x on channels 0..31, y on 32..63), bidirectional
attention (scale 1), clipped o, norm + residual, norm, clipped gate/up, gelu_tanh(gate) * up,
clipped down, norm + residual] -> 3x3 average pool by position x sqrt(768) -> plain RMS norm ->
Q4 projection to 2560`. FP32 activations; rows padded to a multiple of 64 so every tile is whole.

- Linears: `gv_linear`, a `matmul2d` 64x64 tile reading the BF16 weights straight from the
  device (no threadgroup staging), relaxed precision. `--strict` swaps in the training engine's
  exact `fwd_linear_bf16`.
- Attention: `gv_flash`, register-resident flash attention after MLX's steel NAX attention:
  each SIMD group owns 16 queries of one head, 16x16 cooperative fragments, 16x32x16
  `execution_simdgroup` products, an online softmax with two shuffles a row, keys 32 at a time.
  No threadgroup memory, no barriers, the Tp x Tp scores never written. Q, K, V half (from
  `gv_heads_h`), sums FP32. `--unfused` runs the materialized path (`gv_qk`, `gv_softmax`,
  `gv_pv`, `gv_merge`) as a reference.

## 2. Parity against mlx-vlm (cosine over all values; mlx-vlm runs BF16 activations)

| stage | cosine |
| --- | ---: |
| patch embedding | 0.9999982 |
| after layer 0 | 0.9999913 |
| after 16 layers | 0.9996898 |
| pooled (tower output) | 0.9999063 |
| projected soft tokens, 273 / 522 / 1092 tokens | 0.99976 / 0.99975 / 0.99978 |

`vision-bench` fails below 0.99 on the projected tokens.

## 3. Speed (vision tower + projector, median, `bin/metal vision-bench MODEL REF 10`)

| soft tokens (image) | mlx-vlm | Xo, materialized scores | Xo, threadgroup flash | Xo, register flash |
| --- | ---: | ---: | ---: | ---: |
| 273 (1008x624, 2457 patches) | 47 ms | 37 ms | 28 ms | **20 ms** |
| 522 (1392x864, 4698 patches) | 61 ms | 106 ms | 70 ms | **44 ms** |
| 1092 (2016x1248, 9828 patches) | 181 ms | 396 ms | 221 ms | **120 ms** |

Steps that got there (273 / 1092 tokens): exact FP32-staged BF16 linears 76 / - ms; BF16 read
directly with relaxed tiles 38 ms; threadgroup-memory flash attention 30 / 238 ms; half Q/K/V/P
28 / 221 ms; register fragments 33 / 301 ms **before** `#pragma clang loop unroll(full)` on the
fragment loops (the indexed `vec` arrays spilled), 20 / 120 ms after. A 64-query threadgroup
variant (32 KB of threadgroup memory) was slower (31 / 276 ms): occupancy.

Without attention (`--skip-attn`, a profiling switch) the tower takes 16 ms at 273 tokens and
67 ms at 1092, so the linears run at about 47 TFLOPS and attention is the rest.

## 4. End to end: image question on the Xo engine (`bin/metal vision-ask MODEL REF 80`)

Prompt: mlx-vlm's processor ids (310 tokens: 273 image tokens between `<boi>`/`<eoi>`), greedy.
Needs the checkpoint with 64-byte aligned tensors (the text model maps them in place); the
aligned copy fills each alignment gap with a `U8` padding tensor because Xo's
`std/safetensors` rejects gaps between tensors.

| | mlx-vlm `generate` | Xo (`vision-ask`, warm) |
| --- | ---: | ---: |
| vision | (in prefill) | 25 ms |
| prefill, 310 tokens | 97 ms (3,202 tok/s) | 99 ms (3,126 tok/s) |
| time to first token | ~144 ms | ~124 ms |
| decode | 154 tok/s | 167 tok/s |

- With mlx-vlm's own soft tokens (`--ref-feats`, REF/proj.f32), the Xo text model reproduces
  mlx-vlm's greedy answer exactly. So the image path is right: image rows replace the
  embeddings before the per-layer projection reads them, with token 0 for their per-layer
  inputs (E4B has no bidirectional vision attention in the text model).
- With the Xo tower's soft tokens the greedy answer opens the same and diverges after about 10
  tokens: the 0.99975-cosine numerics of FP32 accumulation against mlx-vlm's BF16.
- Model finding: at the default 280-token budget (1008x624), E4B says it cannot see the
  Windows 11 Start button on a 1440x900 desktop. For computer use, send crops of the changed
  region (Visor's `vm_watch`) or a larger budget.

## 5. Reproduce

```
# reference (scratch venv, not in the repo): pixels, stage dumps, prompt ids, greedy answer
uv venv --python 3.12 venv && VIRTUAL_ENV=venv uv pip install mlx-vlm
#   dump_ref.py: processor(max_soft_tokens=B) -> pixels.f32 [3,H,W]; patch_embedder -> embed.f32;
#   layers[0] -> layer0.f32; all layers -> encoded.f32; vision_tower -> tower.f32;
#   embed_vision -> proj.f32; shape.txt "H W patches tokens"
#   dump_ids.py: processor input_ids -> ids.txt; generate(temperature=0) -> answer.txt
bin/metal vision-bench training/work/models/gemma-4-e4b-it-4bit REF 10 [--strict] [--unfused]
bin/metal vision-ask training/work/models/gemma-4-e4b-it-4bit-aligned REF 80 [--ref-feats]
```
