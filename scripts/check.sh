#!/bin/bash
# Builds every module of this repository with the given xo (xo task #1055):
# the Metal and MLX C libraries (MLX_DIR names an MLX install), each
# binary into bin/, then xo check of the whole workspace.
# Usage: scripts/check.sh XO   (from anywhere)
set -uo pipefail
LLM="$(cd "$(dirname "$0")/.." && pwd)"
XO="${1:?usage: scripts/check.sh XO}"
rc=0
step() {
  local name="$1"; shift
  echo "== $name: $*"
  if "$@"; then echo "ok $name"; else echo "FAIL $name"; rc=1; fi
}
step chat-lib sh "$LLM/engine/chat/build.sh"
step metal-lib sh "$LLM/engine/metal/build.sh"
step mlx-lib sh "$LLM/engine/mlx/build.sh"
step vulkan-lib sh "$LLM/engine/vulkan/build.sh"
for d in engine/metal engine/mlx engine/vulkan engine/inkref engine/tokcheck serve/proxy agent train; do
  step "build $d" bash -c "cd '$LLM/$d' && '$XO' build -o '$LLM/bin/$(basename "$d")' ."
done
step "build agentx" bash -c "cd '$LLM/agentx' && '$XO' build -o '$LLM/bin/hxo' ."
for d in engine/chat serve agent agentx train; do
  step "test $d" bash -c "cd '$LLM/$d' && '$XO' test ./..."
done
step "check all" bash -c "cd '$LLM' && '$XO' check ./..."
step "autodiff drift" sh "$LLM/scripts/check_autodiff.sh" "$XO"
echo "== git status (untracked build outputs?)"
git -C "$LLM" status --short
exit $rc
