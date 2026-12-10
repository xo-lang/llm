# Hxo (`agentx`) — Ambient-Powered Coding Agent Harness

`hxo` is a general-purpose, zero-Python coding agent harness written in native Xo and built on the [Ambient Framework](https://github.com/xo-lang/ambient). Tools, policies, guardrails, compaction, subagents, MCP servers, and both the CLI TUI and Web UI are all composed as live Ambient plugins.

## Quickstart

Build or install `hxo` globally onto `PATH` (`~/xo/bin/hxo` by default):

```sh
# Build locally into ./bin/hxo
cd agentx && xo build -o ../bin/hxo .

# Or build and install globally onto PATH
./scripts/install-hxo.sh

# Generate ~/.hxo/config.json (or pass --project for ./.hxo.json)
hxo init --provider subconscious   # or anthropic | openai | local
```

### Interactive CLI (`chat`)

```sh
# Start directly using ~/.hxo/config.json + workspace .hxo.json
hxo

# Or pass an explicit profile / name / autonomous peer watch mode
hxo --profile agentx/profiles/local-qwen4.json --name backend --watch

# Resume a previous session by ID or human name
hxo --resume backend

# List recent saved sessions
hxo sessions
```

### Structured Traces & Eval Export (`trace`)

```sh
# List recent session traces (turns, tools, errors, tokens, latency)
hxo trace

# Inspect a colored per-turn / per-tool timeline by session ID or name
hxo trace backend

# Dump raw structured JSONL or export a combined eval/RL trajectory bundle
hxo trace backend --jsonl
hxo trace backend --export /tmp/backend-trajectory.jsonl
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
| `Enter` | Send prompt (or soft-interrupt & steer active run if agent is busy) |
| `Shift+Enter` / `Alt+Enter` / `Ctrl+J` / `\`+`Enter` | Insert newline |
| `↑` / `↓` | Move across wrapped & multiline textarea rows; recall persistent history at top/bottom |
| `Ctrl+V` / drag image path | Attach clipboard or local image (`[Image #1]`) |
| `Shift+Tab` | Cycle `ask` → `edit` → `plan` mode (`ask` prompts before writes/shell, `plan` unmounts mutating tools) |
| `Esc` / `Ctrl+C` | Hard-cancel active LLM stream / Bash process group; press `Ctrl+C` twice when empty to exit |
| `/` | Interactive slash menu: `/ask`, `/edit`, `/plan`, `/rename`, `/msg`, `/watch`, `/compact`, `/context`, `/diff`, `/model`, `/resume`, `/rewind`, `/clear`, `/plugins`, `/profile`, `/status`, `/help`, `/quit` |

## Project & Global Configuration (`~/.hxo/config.json`, `.hxo.json`, `.hxo/skills/`, & `AGENTS.md`)

- **User-Global Config (`~/.hxo/config.json`) & `~/.hxo/skills/`**: configure default `model`, `llm_url`, `api`, `mode`, `permissions`, and global skills once so running bare `hxo` in any directory works out of the box. Project `.hxo.json` and `.hxo/skills/` override global settings.
- **`.hxo.json`** (auto-discovered in workspace root): declaratively configures model defaults, plugins, MCP servers, `permissions`, and shell `hooks`. For example, this repo's `.hxo.json` mounts `xo mcp` (`check`, `query`, `edit`, `explain`, `fmt`, `test`, `build`) automatically with zero Xo-specific code in the harness.
- **Declarative Permission Rules** (in `~/.hxo/config.json` or `.hxo.json`):
  ```json
  "permissions": {
    "allow": ["Bash(xo test*)", "Bash(git status*)"],
    "deny":  ["Edit(secret/*)", "Bash(rm -rf*)"],
    "ask":   ["WebFetch(*)"]
  }
  ```
  Supports wildcard `*` globs over tool arguments; in `ask` mode, mutating tools (`Bash`, `Write`, `Edit`, `TaskStop`, `Agent(worker)`, mutating MCP calls) prompt `[y]es / [n]o / [a]lways` unless matched by `allow`.
- **`.hxo/skills/`**: drop Markdown prompts in `.hxo/skills/<name>.md` or `.hxo/skills/<name>/SKILL.md` (with optional YAML frontmatter `name:` / `description:`). They are auto-discovered by the Ambient `skills` plugin and immediately become `/<name> [args]` slash commands in CLI autocomplete, `hxo run`, and the Web UI.
- **Declarative Shell `hooks`** (in `.hxo.json` or `--profile`):
  ```json
  "hooks": [
    { "event": "before_tool", "tool": "Bash", "command": "...", "timeout_s": 10 },
    { "event": "after_tool",  "tool": "Edit", "command": "xo fmt \"$HXO_FILE_PATH\"", "timeout_s": 15 },
    { "event": "on_finish",   "command": "echo done" }
  ]
  ```
  - `before_tool`: exit `0` = allow, exit `2` = soft redirect (`◆ Tool Hint:`), other non-zero = hard deny (`Policy denied:`).
  - `after_tool`: appends non-empty stdout/stderr to the tool result as `[hook] ...`.
  - `on_finish`: fires when an agent turn completes.
- **Session Rename & Peer Agent Messaging (`agent_bus`)**:
  - Name any session at launch (`hxo --name backend`), mid-session (`/rename backend`), or in the Web sidebar (`✎`), and resume by name (`hxo --resume backend` or `/resume backend`).
  - Any agent session (even independent non-subagent sessions in `hxo daemon` or separate `hxo` CLI terminals sharing the workspace) can discover peers with `ListAgents`, send direct or broadcast (`"*"`) messages with `SendMessage`, and receive messages via `ReadMessages` or automatic delivery (humans can also send via `/msg <name|id|*> <text>` or the Web UI **Team** sidebar panel).
  - In CLI TUI, an idle inbox watcher prints incoming peer messages live above the composer; enable `/watch on` (or `--watch`) for autonomous cross-terminal replies.
- **`AGENTS.md` / `CLAUDE.md`**: automatically loaded from workspace root into the system prompt alongside any MCP server `instructions`.

## Built-in Ambient Plugins & Tools

- **Tools**: `Read`, `Grep` (literal + `regex`, `case_insensitive`, `glob`, `files_only`, skips `.git`/`bin/`/binaries), `Glob`, `Write` & `Edit` (with inline colored unified diffs), `Bash` (30s default timeout, `set -m` process-group kill, plus `background: true` async tasks with `TaskOutput` / `TaskStop`), `WebFetch` (native `std/http` HTML-to-text), `WebSearch` (`HXO_SEARCH_URL`, `BRAVE_API_KEY`, `TAVILY_API_KEY`, or built-in DuckDuckGo fallback), `Agent` (isolated child subagent with parallel `researcher` fan-out), `ListAgents` / `SendMessage` / `ReadMessages` (`agent_bus` peer messaging), plus external stdio/HTTP MCP bridges (`--mcp name=cmd`).
- **Guardrails & Extensibility**: `policy` (`Policy denied:` hard blocks, yellow `◆ Tool Hint:` redirects, `ask` mode, declarative glob rules, and mid-run soft-interrupt latch), `skills`, `hooks`, `loop_guard`, `compactor` (auto + manual `/compact` + `/context`), `auto_continue`, `verify_nudge`, `turn_meter`, `rewind` (file snapshots).
- **Standalone TUI library**: `agentx/tui/` has zero dependency on `agentx` or `ambient` (depends only on `std/json`).

## Testing & Benchmarking

```sh
cd agentx
XO_WARNINGS=all xo check ./...
xo test --real ./...

# A/B benchmark `hxo` vs legacy `agent` on identical isolated Xo tasks
./scripts/bench-harness-ab.sh --llm http://127.0.0.1:18789/v1 --model qwen4
```
