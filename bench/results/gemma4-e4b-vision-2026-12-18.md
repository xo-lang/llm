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

## 5. Image input in Xo, and grounding

- `gv_image_pixels`: PNG/JPEG decode (`std/png`, `std/jpeg`), the processor's size
  (`gv_target_size`), and a port of PIL's `BICUBIC` resample (two separable passes, 22-bit
  fixed-point weights, 8-bit rounding between passes). On the 1440x900 frame the Xo pixels
  equal mlx-vlm's **byte for byte** at budgets 280, 560 and 1120 (`vision-bench ... --image`),
  in 60 to 87 ms on the CPU. `bin/metal vision-ask MODEL --image F --ask Q` then gives the
  same answer as the REF_DIR path: the prompt (`gv_prompt_ids`) matches the processor's ids.
- Trap: `std/image`'s `to_nrgba()` can leave `stride` 0 (packed rows); reading rows at
  `y * stride` read row 0 every time (cosine 0.888 against the reference) until the code
  fell back to `w * 4`.
- `mlx-vlm generate` ignores `max_soft_tokens` (its prompt was 315 tokens at both 280 and
  1120), so mlx-vlm references exist at the default budget only; at 280 Xo and mlx-vlm give
  the same Start-button box.
- Grounding the Windows 11 Start button (true center 476, 876; `box_2d` answers):
  - full frame, 280 tokens: (52, 860) or (63, 39), the model's "Start is bottom-left" prior;
    full frame, 1120 tokens: x about 80 px left of the truth.
  - a 720x180 crop around the taskbar center, 280 tokens: **(478, 874)**; the full-width
    taskbar strip still gets the bottom-left prior.
  - four 720x450 tiles ("or [] if not visible"): the true box plus one false positive (the
    wallpaper's info icon); a yes/no question on a 64x64 crop around each candidate (budget
    70) rejects it.

## 6. A closed computer-use loop on a Visor VM, all local

`bin/metal vision-serve MODEL` keeps both models loaded and answers JSON lines
(`{"image", "ask", "budget", "max", "crop", "stop", "prefix"}` -> `{"answer", "centers"` in file
pixels`, ...}`; the last decoded file is cached). A scratch driver (not in the repo) ran, per
trial on a Windows 11 ARM64 VM (Visor `--headless`): `Screenshot` (JPEG) -> 4 tile detections
-> yes/no verification -> `MouseClick` in pixels -> `WaitScreen` (`settle_ms` 150) -> "is the
Start menu open?".

| step | ms |
| --- | ---: |
| screenshot (JPEG) | 33-49 |
| detect, 4 tiles | 982-1113 |
| verify, 64x64 crop | 133-136 |
| click | 18-21 |
| settle (Windows' menu animation) | 788-815 |
| check | 170-232 |
| **total** | **2181-2302** |

5/5 trials opened the Start menu, each confirmed by the model, and the check said "no" on the
before-frame. An earlier run with a 96x96 verify crop clicked the Search icon once (the crop
still held part of the Start logo); the final check caught that miss. Per tile: prep 15 ms
(cached decode), vision 21 ms, prefill 109 ms, decode ~120-195 ms (a `box_2d` is ~19-32 tokens:
digits are single tokens). `stop` ("]") ends at the first box; a full `prefix` saves 13
decoded tokens but forces a box in every tile, and the short prefix "```json\n[" made every
tile answer with a box.

## 7. Making the loop faster and general (`bin/metal vm-drive`, in Xo)

The scratch driver is now `engine/metal/vm_drive.xo`: the models in-process, Visor through
`visor vm ctl` (std `Cmd`), every step timed. Findings, in the order tried:

- **Batched tile decoding (negative).** `gv_answer_batch` prefills each tile into its own KV
  slot and decodes them together with `gemma_multi` (`vision-serve` `{"batch": [...]}`). Same
  answers, but slower: two live sequences decode at ~10 ms a step vs ~6 ms alone, so 330 ms
  together vs 360 ms one after the other, and prefill (4 x 109 ms) is not batched. 970 ms vs
  880 ms for the 4 tiles. Kept as an API; the driver does not use it.
- **Smaller budget per tile.** 140 soft tokens: 515 ms per screenshot but Start found 3/5;
  70: 0/5. 280 stays.
- **Point answers.** `"point": [y, x]` instead of `box_2d`: 40 vs 62 decoded tokens per
  screenshot, 803 vs 940 ms, Start found 5/5 (within 7 px). Terse "answer with only [...]"
  prompts made every tile answer `[]` (0/5).
- **The cursor hides what it clicked.** After a click the guest-drawn arrow and the hover
  state sit on the button; the model then missed it (0/5). Parking the cursor (`MouseMove`
  abs 32000, 11000) before reading the screen fixed it; parking right after the post-click
  frame hides the hover fade behind the model's check.
- **Settle sweep** (6 trials each, Start menu, cursor parked):

  | `settle_ms` | trials ok | settle returned after | notes |
  | ---: | ---: | --- | --- |
  | 150 | 6/6 | 743-814 ms | |
  | 80 | 6/6 | 670-710 ms | the safe minimum |
  | 40 | 6/6 | 172-646 ms | 3 checks said yes on a half-drawn menu |
  | 20 | 6/6 with a recheck | 71-98 ms | the first check always no; recheck after 300 ms quiet: yes |

- **A second target.** "the File Explorer icon (a yellow folder) in the taskbar": no 2x2 tile
  finds it; 4x4 tiles (360x225) give (839, 872), 7 px off. The verify question "is X in this
  image?" said no to it at 64, 96 and 128 px crops; "is the icon at the center of this image
  X?" on a 128 px crop at budget 140 said yes to both targets and no to both decoys, 85 ms.
  The driver now escalates 2x2 -> 4x4 when nothing verifies. Explorer opened in 5.8 s (the
  first check came while the window was drawing; the recheck said yes).
- **A busy screen.** With Explorer open over the bottom-left tile, the 2x2 pass returned the
  weather widget and the Explorer icon (both rejected) and the 4x4 pass found Start: 6/6 but
  ~6 s a trial.

Per trial on the clean desktop (`settle_ms` 80): screenshot 50-60 ms, "already open?" (the
negative control) 200-300 ms, detect 2x2 ~785 ms, verify ~65 ms, click ~15 ms, settle ~700
ms, check ~210 ms: **2.1-2.2 s**.

## 8. Under 500 ms: a remembered position, `settle_area`, animations off

Target: a response under 500 ms. Measured pieces:

- **One lookup on a known strip** (720x225 around the target, budget 280, the answer's start
  prefilled so only the numbers decode): 184 ms warm (prep 10, vision 20, prefill 108, decode
  48), 8 px off. Budget 140: 122 ms but 230 px off.
- **A remembered position** (`vm-drive --cache FILE`): the last clicked point is verified
  first (128 px crop, ~85-220 ms; the spread looks like the GPU clocking down during the
  settle wait); if that fails, one detection on the strip around it, then the 2x2/4x4 search.
  Screenshot to click with a cache hit: **179-337 ms**.
- **The wait after the click was the Windows UI, then Visor.** With animations off
  (`SystemParametersInfo(SPI_SETCLIENTAREAANIMATION, 0)` through `visor vm exec`) the menu is
  drawn 125 ms after the click, but the settle still ended at ~700 ms: the 24x24 Start icon's
  press animation and the search caret kept restarting the settle clock. Visor's `WaitScreen`
  now takes `settle_area` (Visor ADR 0027 revision): only frame-to-frame changes of that many
  pixels count. Counting pixels matters: a bounding-box test saw the pointer leaving its
  parked corner plus the icon press as one big change and settled before the menu (1 trial).
- **Skipping the "already open?" check is unsafe when the state is unknown:** a run that
  started with the menu open clicked it shut. The check now runs on the first trial and on
  every retry (or always with `--precheck`).

Start menu, cached position, `settle_ms` 80, trials after the first:

| animations | `settle_area` | screenshot to click | wait after click | whole loop |
| --- | --- | ---: | ---: | ---: |
| on | none | 179-337 ms | 689-851 ms | 1141-1270 ms |
| off | none | 171-235 ms | 705-721 ms | 1081-1191 ms |
| on | 4096 | 230-327 ms | 343-408 ms | 809-907 ms |
| off | 4096 | **181-291 ms** | **178-226 ms** | **589-678 ms** |

The last row went 10/10 with the first check saying yes every time. Under 500 ms holds for
screenshot to click; the whole loop including Windows drawing the menu and the model
confirming it is ~600-680 ms. The cold first action (no cache, 2x2 search) is ~1.3 s.

## 9. Reproduce

```
# reference (scratch venv, not in the repo): pixels, stage dumps, prompt ids, greedy answer
uv venv --python 3.12 venv && VIRTUAL_ENV=venv uv pip install mlx-vlm
#   dump_ref.py: processor(max_soft_tokens=B) -> pixels.f32 [3,H,W]; patch_embedder -> embed.f32;
#   layers[0] -> layer0.f32; all layers -> encoded.f32; vision_tower -> tower.f32;
#   embed_vision -> proj.f32; shape.txt "H W patches tokens"
#   dump_ids.py: processor input_ids -> ids.txt; generate(temperature=0) -> answer.txt
bin/metal vision-bench training/work/models/gemma-4-e4b-it-4bit REF 10 [--strict] [--unfused]
bin/metal vision-ask training/work/models/gemma-4-e4b-it-4bit-aligned REF --max 80 [--ref-feats]
bin/metal vision-ask training/work/models/gemma-4-e4b-it-4bit-aligned --image F.png --ask Q [--budget N] [--crop x,y,w,h]
bin/metal vision-bench training/work/models/gemma-4-e4b-it-4bit REF 1 --image F.png --budget 280   # pixel parity
bin/metal vision-serve training/work/models/gemma-4-e4b-it-4bit-aligned   # JSON lines on stdin
bin/metal vm-drive training/work/models/gemma-4-e4b-it-4bit-aligned VM --visor PATH/visor --out DIR \
  --target "the Windows Start button (the blue four-square logo)" \
  --expect "the open Windows Start menu (a panel with pinned apps and a search box)" --settle 80 --trials 6 \
  [--cache DIR/start.json] [--settle-area 4096]
```
