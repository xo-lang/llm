#!/bin/sh
# Optional helper: builds guidance-ai/llguidance v1.0.1 shared library into bin/
# for runtime constrained decoding (JSON Schema, Lark CFG, regex) across both
# Metal and Vulkan engines. Requires Rust (cargo) and git.
# Usage: ./scripts/build-llguidance.sh [out_dir]
set -eu
LLM="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$LLM/bin}"
SRC="${TMPDIR:-/tmp}/xo-llguidance-v1.0.1"
mkdir -p "$OUT"
if [ ! -d "$SRC/.git" ]; then
  git clone --depth 1 --branch v1.0.1 https://github.com/guidance-ai/llguidance.git "$SRC"
fi
(cd "$SRC" && cargo build --release --package llguidance)
for name in libllguidance.dylib libllguidance.so llguidance.dll; do
  if [ -f "$SRC/target/release/$name" ]; then
    cp "$SRC/target/release/$name" "$OUT/$name"
    echo "built $OUT/$name"
    echo "enable with: XO_LLGUIDANCE_LIB=$OUT/$name"
    exit 0
  fi
done
echo "error: built shared library not found in $SRC/target/release" >&2
exit 1
