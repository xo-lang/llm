# Hxo (`agentx`) — Ambient-Powered Coding Agent Harness

`hxo` is a general-purpose, zero-Python coding agent harness written in native Xo and built on the [Ambient Framework](https://github.com/xo-lang/ambient). Tools, policies, guardrails, compaction, subagents, MCP servers, and both the CLI TUI and Web UI are all composed as live Ambient plugins.

## Quickstart

Build or install `hxo` globally onto `PATH` (`~/xo/bin/hxo` by default):

```sh
# Build locally into ./bin/hxo
cd agentx && xo build -o ../bin/hxo .

# Or build and install globally onto PATH
./scripts/install-hxo.sh
```

### Interactive CLI (`chat`)

```sh
# Local inference server (Anthropic Messages / OpenAI Chat)
./bin/hxo --profile agentx/profiles/local-qwen4.json

# Subconscious Responses API (set SUBCONSCIOUS_API_KEY in your shell)
./bin/hxo --profile agentx/profiles/claude-subconscious.json

# Resume a previous session
./bin/hxo --resume <session-id>

# List recent saved sessions
./bin/hxo sessions
```

### Single-Shot Run (`run`)

```sh
./bin/hxo run --profile agentx/profiles/local-qwen4.json "Run xo test and summarize any failures"

# Machine-readable JSON summary (turns, tool_calls, tokens, elapsed_ms, stopped_by)
./bin/hxo run --json --profile agentx/profiles/local-qwen4.json "Fix the bug in foo.xo"
```

### Web UI Daemon (`daemon`)

```sh
./bin/hxo daemon --addr 127.0.0.1:7781 --profile agentx/profiles/claude-subconscious.json
```

Open `http://127.0.0.1:7781` for live SSE streaming, Markdown + Mermaid SVG rendering, drag-and-drop / clipboard image attachments, `/` slash commands, live token counter, theme switching, Ambient plugin toggles, and Markdown export (`Export .md`).

### Markdown & Mermaid CLI Preview (`render`)

```sh
./bin/hxo render docs/markdown-showcase.md
```

Renders full CommonMark/GFM (box-drawing tables, GitHub callouts, colored diffs, task lists, nested quotes) plus 12 pure-Xo Unicode Mermaid diagram types (`flowchart`, `sequenceDiagram`, `stateDiagram-v2`, `classDiagram`, `erDiagram`, `gantt`, `gitGraph`, `pie`, `quadrantChart`, `mindmap`, `timeline`, `sankey-beta`).

## CLI Keyboard Shortcuts & Slash Commands

| Input | Action |
|---|---|
| `Enter` | Send prompt (or steer active run if agent is busy) |
| `Shift+Enter` / `Alt+Enter` / `Ctrl+J` / `\`+`Enter` | Insert newline |
| `↑` / `↓` | Move across wrapped & multiline textarea rows; recall persistent history at top/bottom |
| `Ctrl+V` / drag image path | Attach clipboard or local image (`[Image #1]`) |
| `Shift+Tab` | Cycle `edit` ↔ `plan` mode (reactively unmounts `Write`/`Edit`/`Bash`) |
| `Esc` / `Ctrl+C` | Hard-cancel active LLM stream / Bash process group; press `Ctrl+C` twice when empty to exit |
| `/` | Open interactive slash-command menu (`/plan`, `/edit`, `/resume`, `/rewind`, `/clear`, `/plugins`, `/profile`, `/status`, `/help`, `/quit`) |

## Project Configuration (`.hxo.json`, `.hxo/skills/`, & `AGENTS.md`)

- **`.hxo.json`** (auto-discovered in workspace root): declaratively configures model defaults, plugins, MCP servers, and shell `hooks`. For example, this repo's `.hxo.json` mounts `xo mcp` (`check`, `query`, `edit`, `explain`, `fmt`, `test`, `build`) automatically with zero Xo-specific code in the harness.
- **`.hxo/skills/`**: drop Markdown prompts in `.hxo/skills/<name>.md` or `.hxo/skills/<name>/SKILL.md` (with optional YAML frontmatter `name:` / `description:`). They are auto-discovered by the Ambient `skills` plugin and immediately become `/<name> [args]` slash commands in CLI autocomplete, `hxo run`, and the Web UI.
- **Declarative Shell `hooks`** (in `.hxo.json` or `--profile`):
  ```json
  "hooks": [
    { "event": "before_tool", "tool": "Bash", "command": "...", "timeout_s": 10 },
    { "event": "after_tool",  "tool": "Edit", "command": "xo fmt \"$HXO_TOOL_PATH\"", "timeout_s": 15 },
    { "event": "on_finish",   "command": "echo done" }
  ]
  ```
  - `before_tool`: exit `0` = allow, exit `2` = soft redirect (`◆ Tool Hint:`), other non-zero = hard deny (`Policy denied:`).
  - `after_tool`: appends non-empty stdout/stderr to the tool result as `[hook] ...`.
  - `on_finish`: fires when an agent turn completes.
  - Environment variables passed to hooks: `HXO_EVENT`, `HXO_TOOL_NAME`, `HXO_TOOL_ARGS`, `HXO_TOOL_PATH`, `HXO_TOOL_COMMAND`, `HXO_WORKSPACE`, `HXO_TURN`, and `HXO_STOPPED_BY`.
- **`AGENTS.md` / `CLAUDE.md`**: automatically loaded from workspace root into the system prompt alongside any MCP server `instructions`.

## Built-in Ambient Plugins & Tools

- **Tools**: `Read`, `Grep` (literal + `regex`, `case_insensitive`, `glob`, `files_only`, skips `.git`/`bin/`/binaries), `Glob`, `Write`, `Edit`, `Bash` (30s default timeout with `set -m` process-group kill), `WebFetch` (native `std/http` GET with HTML-to-text cleanup and head/tail truncation), `Agent` (isolated child subagent: read-only `researcher` or `worker`), plus external stdio/HTTP MCP bridges (`--mcp name=cmd`).
- **Guardrails & Extensibility**: `policy` (`Policy denied:` hard blocks vs yellow `◆ Tool Hint:` redirects), `skills` (project-local `.hxo/skills/`), `hooks` (declarative shell hooks), `loop_guard`, `compactor` (image-aware token budget), `auto_continue`, `verify_nudge`, `turn_meter`, `rewind` (file snapshots).
- **Standalone TUI library**: `agentx/tui/` has zero dependency on `agentx` or `ambient` (depends only on `std/json`).

## Testing & Benchmarking

```sh
cd agentx
XO_WARNINGS=all xo check ./...
xo test --real ./...

# A/B benchmark `hxo` vs legacy `agent` on identical isolated Xo tasks
./scripts/bench-harness-ab.sh --llm http://127.0.0.1:18789/v1 --model qwen4
```
