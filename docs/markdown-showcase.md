# Markdown Showcase

A reference page exercising every Markdown feature used across `xo-lang/llm` docs
(`README.md`, `agent/README.md`, `training/README.md`,
[docs/training-and-harness-playbook.md](./training-and-harness-playbook.md)).

Copy from here when writing a new doc so formatting stays consistent.

> [!NOTE]
> This is a formatting reference, not an experiment log. Benchmark figures appear
> only to demonstrate table layouts; the authoritative numbers live in
> [training/blog_notes.md](../training/blog_notes.md) and the playbook.

---

# Heading 1 — Document Title

## Heading 2 — Section

### Heading 3 — Subsection

#### Heading 4 — Detail

##### Heading 5 — Minor

###### Heading 6 — Deepest level

---

## 1. Text formatting

Plain text with **bold**, *italic*, ***bold italic***, ~~strikethrough~~,
`inline code`, and a [link to the repo](https://github.com/xo-lang/llm "xo-lang/llm on GitHub").

Nested emphasis works too: **bold with *italic* inside**.

Soft break via backslash\
...and a hard break via two trailing spaces  
...like this.

A horizontal rule separates major blocks:

---

## 2. Lists

### Unordered, nested

- Engine
  - `engine/metal/` — kernels, parity tests
  - `engine/vulkan/` — cross-platform path
    - batching contracts (`feed()`, `ahead()`)
- Agent harness
  - tool parser
  - chat template
- Training (`train/`)

### Ordered

1. Inspect failing transcripts and raw generated code.
2. Check server logs for the same run.
3. Categorize the failure mode:
   1. `XO0601` — missing stdlib API
   2. `XO0401` — type mismatch
   3. `XO0403` — signature mismatch

### Task list

- [x] Read `AGENTS.md`
- [x] Skim workspace layout
- [ ] Reproduce the failing eval
- [ ] Add the regression test
- [ ] Run `./scripts/check.sh`

### Definition-style list

**`q35flash`**
: 256-dim fused attention kernel.

**`qwflash`**
: 128-dim variant; do not confuse the two.

---

## 3. Blockquotes

> **Guideline §4 — Verification & Git Hygiene**
> Run `./scripts/check.sh <path-to-xo>` before every push.
>
> Nested quote:
> > Never rebuild `libxometal.dylib` while a live `bin/metal serve` process is running.

---

## 4. Code

Inline: `xo test --real`, `XO_WARNINGS=all xo check`.

Fenced, with language highlighting:

```xo
fn split_kind(tok: Tokenizer) -> Kind {
    match tok.kind {
        Kind::Qwen => words_qwen(tok),
        Kind::Glm  => words_glm(tok),
        Kind::Ds   => words_ds(tok),
        Kind::Ink  => words_ink(tok),
    }
}
```

```bash
# full verification pass
export MLX_DIR=/opt/mlx
./scripts/check.sh ./bin/xo
xo test --real
```

```json
{
  "tool_call": {
    "name": "Edit",
    "arguments": { "file_path": "engine/chat/tok_test.xo" }
  }
}
```

```diff
- let n = 128;
+ let n: usize = 128;
```

```
unlabeled block — preserves monospace, no highlighting
```

---

## 5. Tables

Left-aligned by default; alignment controlled with colons in the delimiter row.

| Suite | Command | Baseline | Champion | Delta |
| --- | --- | ---: | ---: | ---: |
| `eval_xo` (28) | `training/eval_xo` | 9 | **16** | +7 |
| `eval_xo_repair` (28) | `training/eval_xo_repair` | 15 | **26** | +11 |
| `eval_xo_holdout` (16) | `training/eval_xo_holdout` | 6 | **11** | +5 |
| `eval_xo_agent` (6) | `training/eval_xo_agent` | 4 | **6** | +2 |
| `SWE-20 --tdd` (20) | `training/swe20` | 2 | **9** | +7 |

Explicit alignment:

| Left | Center | Right |
|:-----|:------:|------:|
| `a` | b | 1 |
| `longer cell` | `mid` | 1,024 |

---

## 6. Footnotes

Per the audit rules, inspect transcripts before blaming weights.[^1]
Tokenizer and harness bugs frequently masquerade as knowledge gaps.[^2]

[^1]: Check for dropped tokens, mangled identifiers, malformed tool XML/JSON, or a missing `</think>` delimiter.
[^2]: Compare against a reference backend (`mlx_lm` / `AutoTokenizer`) to separate engine bugs from model gaps.

---

## 7. Math

Inline: $E = mc^2$, $\mathcal{L}_{\text{KL}}$, $\theta \leftarrow \theta - \eta \nabla \mathcal{L}$.

Block:

$$
\text{perplexity} = \exp\left(-\frac{1}{N}\sum_{i=1}^{N} \log p(x_i \mid x_{<i})\right)
$$

$$
\text{LoRA: } W' = W + \frac{\alpha}{r} BA, \qquad A \in \mathbb{R}^{r \times d},\ B \in \mathbb{R}^{d \times r}
$$

---

## 8. Diagrams

```mermaid
flowchart LR
    A[prompt] --> B[tokenizer]
    B --> C[prefill]
    C --> D{decode loop}
    D -->|token| E[tool parser]
    E -->|tool_call| F[execute tool]
    F --> D
    E -->|reply| G[done]
```

```mermaid
sequenceDiagram
    participant C as Client
    participant S as bin/metal serve
    participant E as Engine
    C->>S: POST /generate
    S->>E: prefill(prompt)
    E-->>S: logits
    S-->>C: token stream
```

---

## 9. Callouts

> [!NOTE]
> Informational aside — no action required.

> [!TIP]
> Set `MLX_DIR` before running `check.sh` on macOS.

> [!IMPORTANT]
> Add a targeted regression test for every bug fixed.

> [!WARNING]
> Rebuilding `libxometal.dylib` under a live server will crash it.

> [!CAUTION]
> Do not force-push or rewrite `main`.

---

## 10. Collapsible details

<details>
<summary><strong>Click to expand — server-log audit checklist</strong></summary>

- Slow prefill spikes (`> 5s`)
- HTTP 500s / context-cap refusals
- Client timeouts and zero-token replies
- High rejected-guess counts (`0 of N guesses held`)
- Tool-loop aborts (`aborted after N consecutive duplicate ... calls`)

</details>

---

## 11. Escaping & literal syntax

Write `\*not italic\*` to render \*not italic\*, and use double backticks for
backticks inside inline code: `` `nested` ``.

Literal Markdown inside a fenced block is inert:

```markdown
# Not a real heading
**not bold** — see? it stays literal.
```

---

## 12. Inline HTML

<kbd>Ctrl</kbd> + <kbd>C</kbd> to abort. <mark>Highlighted</mark> text,
<sup>superscript</sup>, <sub>subscript</sub>, <ins>inserted</ins> / <del>deleted</del>.

Badge placeholder: ![status: passing](https://img.shields.io/badge/status-passing-brightgreen)

---

## 13. Realistic document skeleton

```markdown
# Feature: <name>

## Summary
One paragraph, plain language, no jargon.

## Motivation
Why now? What breaks without it?

## Design

### Constraints
- bullet

### Alternatives considered
| Option | Verdict |
|:--|:--|
| A | rejected — too slow |
| B | **chosen** |

## Test plan
- [ ] unit test
- [ ] parity vs reference backend (`mlx_lm`)
- [ ] regression test for the original bug

## Rollout
> [!WARNING]
> Breaking change for `serve` clients.

## Changelog
- `Added` ...
- `Fixed` ...
```

---

## 14. Feature checklist

| Feature | Syntax | Used in |
|:--|:--|:--|
| Headings | `#` … `######` | all docs |
| Emphasis | `**`, `*`, `~~` | all docs |
| Links | `[text](url "title")` | `README.md` |
| Lists | `-`, `1.`, `- [ ]` | `AGENTS.md` |
| Tables | `\|` + alignment row | playbook §1 |
| Code fences | ` ```lang ` | all docs |
| Footnotes | `[^1]` | this page |
| Math | `$…$`, `$$…$$` | playbook, notes |
| Mermaid | ` ```mermaid ` | architecture docs |
| Callouts | `> [!NOTE]` | `AGENTS.md` |
| Details | `<details><summary>` | long checklists |
| Inline HTML | `<kbd>`, `<sub>`, `<mark>` | this page |
