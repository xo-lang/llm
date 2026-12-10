#!/bin/sh
# A/B benchmark runner comparing legacy `bin/agent` vs Ambient-powered `bin/hxo`
# on identical self-contained Xo coding/debugging tasks in isolated temp workspaces.
#
# Usage:
#   ./scripts/bench-harness-ab.sh --llm http://127.0.0.1:18789/v1 --model qwen4 [--api anthropic|openai|responses] [--max-turns 16] [--xo-mcp] [--out FILE]
#   ./scripts/bench-harness-ab.sh --selfcheck
set -eu

LLM_ROOT=$(cd "$(dirname "$0")/.." && pwd)
LLM_URL="http://127.0.0.1:18789/v1"
API="anthropic"
MODEL="qwen4"
EFFORT="high"
MAX_TURNS=16
USE_XO_MCP=0
OUT_FILE=""
SELFCHECK=0
XO_BIN="${XO:-xo}"

while [ $# -gt 0 ]; do
  case "$1" in
    --llm) LLM_URL="$2"; shift 2 ;;
    --api) API="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --effort) EFFORT="$2"; shift 2 ;;
    --max-turns) MAX_TURNS="$2"; shift 2 ;;
    --xo) XO_BIN="$2"; shift 2 ;;
    --xo-mcp) USE_XO_MCP=1; shift ;;
    --out) OUT_FILE="$2"; shift 2 ;;
    --selfcheck) SELFCHECK=1; shift ;;
    -h|--help)
      sed -n '2,9p' "$0"
      exit 0
      ;;
    *) echo "unknown flag: $1" >&2; exit 2 ;;
  esac
done

setup_task() {
  task_name="$1"
  ws="$2"
  mkdir -p "$ws"
  cat > "$ws/xo.mod" <<'EOF'
module example.com/abtask
edition preview
EOF
  case "$task_name" in
    fix-max-neg)
      cat > "$ws/math.xo" <<'EOF'
pub fn max_val(xs: List[Int]) -> Int {
  var best = 0
  for x in xs {
    if x > best { best = x }
  }
  best
}

test "max_val handles positive and all-negative lists" {
  expect(max_val([1, 9, 3])) == 9
  expect(max_val([-10, -2, -5])) == -2
  expect(max_val([])) == 0
}
EOF
      ;;
    fix-opt-get)
      cat > "$ws/counts.xo" <<'EOF'
pub fn lookup_or_zero(m: Map[Str, Int], key: Str) -> Int {
  m.get(key)
}

test "lookup_or_zero returns value or 0" {
  let m: Map[Str, Int] = {"a": 4, "b": 7}
  expect(lookup_or_zero(m, "a")) == 4
  expect(lookup_or_zero(m, "missing")) == 0
}
EOF
      ;;
    add-trim-tests)
      cat > "$ws/slug.xo" <<'EOF'
pub fn make_slug(s: Str) -> Str {
  s.trim().to_lower().replace(" ", "-")
}

test "make_slug basic" {
  expect(make_slug("Hello World")) == "hello-world"
}
EOF
      ;;
  esac
}

task_prompt() {
  case "$1" in
    fix-max-neg)
      echo "Fix max_val in math.xo so xo test . passes without modifying the test expectations."
      ;;
    fix-opt-get)
      echo "Fix the compile error in counts.xo so xo check . and xo test . both pass with 0 errors."
      ;;
    add-trim-tests)
      echo "Add a second test block in slug.xo verifying make_slug trims leading/trailing whitespace and handles already-lowercase input, then verify xo test . passes."
      ;;
  esac
}

TASKS="fix-max-neg fix-opt-get add-trim-tests"

if [ "$SELFCHECK" -eq 1 ]; then
  TMPD=$(mktemp -d /tmp/hxo_ab_selfcheck.XXXXXX)
  trap 'rm -rf "$TMPD"' EXIT
  echo "== bench-harness-ab.sh selfcheck =="
  # Task 1 fails before fix
  setup_task fix-max-neg "$TMPD/t1"
  if (cd "$TMPD/t1" && "$XO_BIN" test . >/dev/null 2>&1); then
    echo "FAIL: fix-max-neg unexpectedly passed before fix" >&2; exit 1
  fi
  echo "ok   fix-max-neg fails before fix"
  # Task 2 fails xo check before fix
  setup_task fix-opt-get "$TMPD/t2"
  if (cd "$TMPD/t2" && "$XO_BIN" check . >/dev/null 2>&1); then
    echo "FAIL: fix-opt-get unexpectedly checked clean before fix" >&2; exit 1
  fi
  echo "ok   fix-opt-get fails xo check before fix"
  # Task 3 starts green with 1 test
  setup_task add-trim-tests "$TMPD/t3"
  (cd "$TMPD/t3" && "$XO_BIN" test . >/dev/null 2>&1)
  echo "ok   add-trim-tests baseline passes (1 test)"
  # Confirm both binaries exist or build cleanly
  [ -x "$LLM_ROOT/bin/hxo" ] || (cd "$LLM_ROOT/agentx" && "$XO_BIN" build -o "$LLM_ROOT/bin/hxo" .)
  "$LLM_ROOT/bin/hxo" --help >/dev/null
  echo "ok   bin/hxo ready"
  exit 0
fi

# Ensure both binaries are built
[ -x "$LLM_ROOT/bin/agent" ] || (cd "$LLM_ROOT/agent" && "$XO_BIN" build -o "$LLM_ROOT/bin/agent" .)
[ -x "$LLM_ROOT/bin/hxo" ] || (cd "$LLM_ROOT/agentx" && "$XO_BIN" build -o "$LLM_ROOT/bin/hxo" .)

TMPD=$(mktemp -d /tmp/hxo_ab_bench.XXXXXX)
trap 'rm -rf "$TMPD"' EXIT

printf '| Task | Harness | Pass | Time (s) | Turns | Tools | Tokens (in/out) |\n'
printf '|---|---|---|---:|---:|---:|---:|\n'

run_one() {
  harness="$1"
  task="$2"
  ws="$TMPD/${harness}_${task}"
  setup_task "$task" "$ws"
  prompt=$(task_prompt "$task")
  t0=$(date +%s)
  turns="-"
  tools="-"
  toks="-"
  if [ "$harness" = "agent" ]; then
    agent_api="$API"
    [ "$agent_api" = "responses" ] && agent_api="openai"
    "$LLM_ROOT/bin/agent" run --workspace "$ws" --llm "$LLM_URL" --api "$agent_api" --model "$MODEL" --effort "$EFFORT" --max-turns "$MAX_TURNS" "$prompt" >"$TMPD/${harness}_${task}.log" 2>&1 || true
    sum_ln=$(grep "turns=" "$TMPD/${harness}_${task}.log" | tail -n 1 || true)
    if [ -n "$sum_ln" ]; then
      turns=$(printf '%s' "$sum_ln" | sed -n 's/.*turns=\([0-9]*\).*/\1/p')
      tools=$(printf '%s' "$sum_ln" | sed -n 's/.*tools=\([0-9]*\).*/\1/p')
      in_t=$(printf '%s' "$sum_ln" | sed -n 's/.*in=\([0-9]*\)t.*/\1/p')
      out_t=$(printf '%s' "$sum_ln" | sed -n 's/.*out=\([0-9]*\)t.*/\1/p')
      [ -z "$turns" ] && turns="-"
      [ -z "$tools" ] && tools="-"
      [ -n "$in_t" ] && [ -n "$out_t" ] && toks="${in_t}/${out_t}"
    fi
  else
    if [ "$USE_XO_MCP" -eq 1 ]; then
      "$LLM_ROOT/bin/hxo" run --json --workspace "$ws" --llm "$LLM_URL" --api "$API" --model "$MODEL" --effort "$EFFORT" --max-turns "$MAX_TURNS" --mcp "xo=xo mcp" "$prompt" >"$TMPD/${harness}_${task}.json" 2>"$TMPD/${harness}_${task}.err" || true
    else
      "$LLM_ROOT/bin/hxo" run --json --workspace "$ws" --llm "$LLM_URL" --api "$API" --model "$MODEL" --effort "$EFFORT" --max-turns "$MAX_TURNS" "$prompt" >"$TMPD/${harness}_${task}.json" 2>"$TMPD/${harness}_${task}.err" || true
    fi
    if command -v jq >/dev/null 2>&1 && [ -s "$TMPD/${harness}_${task}.json" ]; then
      turns=$(jq -r '.turns // "-"' "$TMPD/${harness}_${task}.json" 2>/dev/null || echo "-")
      tools=$(jq -r '.tool_calls // "-"' "$TMPD/${harness}_${task}.json" 2>/dev/null || echo "-")
      in_t=$(jq -r '.input_tokens // 0' "$TMPD/${harness}_${task}.json" 2>/dev/null || echo "0")
      out_t=$(jq -r '.output_tokens // 0' "$TMPD/${harness}_${task}.json" 2>/dev/null || echo "0")
      toks="${in_t}/${out_t}"
    fi
  fi
  t1=$(date +%s)
  dt=$((t1 - t0))
  pass="FAIL"
  if (cd "$ws" && "$XO_BIN" check . >/dev/null 2>&1 && "$XO_BIN" test . >/dev/null 2>&1); then
    if [ "$task" = "add-trim-tests" ]; then
      nt=$(grep -c '^test ' "$ws/slug.xo" || echo 0)
      [ "$nt" -ge 2 ] && pass="PASS"
    else
      pass="PASS"
    fi
  fi
  line=$(printf '| %s | %s | %s | %s | %s | %s | %s |' "$task" "$harness" "$pass" "$dt" "$turns" "$tools" "$toks")
  echo "$line"
  if [ -n "$OUT_FILE" ]; then
    echo "$line" >> "$OUT_FILE"
  fi
}

if [ -n "$OUT_FILE" ]; then
  printf '| Task | Harness | Pass | Time (s) | Turns | Tools | Tokens (in/out) |\n' > "$OUT_FILE"
  printf '|---|---|---|---:|---:|---:|---:|\n' >> "$OUT_FILE"
fi

for task in $TASKS; do
  run_one agent "$task"
  run_one hxo "$task"
done
