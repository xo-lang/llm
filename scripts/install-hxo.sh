#!/bin/sh
# Build and install the `hxo` binary onto PATH (default: ~/xo/bin/hxo).
# Usage: ./scripts/install-hxo.sh [INSTALL_DIR]
set -eu

LLM_ROOT=$(cd "$(dirname "$0")/.." && pwd)
XO_BIN="${XO:-$(command -v xo 2>/dev/null || true)}"
if [ -z "$XO_BIN" ]; then
  echo "error: 'xo' not found on PATH (set XO=/path/to/xo)" >&2
  exit 1
fi

INSTALL_DIR="${1:-$HOME/xo/bin}"
mkdir -p "$INSTALL_DIR"

echo "Building hxo with $XO_BIN ($("$XO_BIN" version))..."
(cd "$LLM_ROOT/agentx" && "$XO_BIN" build -o "$LLM_ROOT/bin/hxo" .)
cp -f "$LLM_ROOT/bin/hxo" "$INSTALL_DIR/hxo"
chmod +x "$INSTALL_DIR/hxo"

echo "Installed: $INSTALL_DIR/hxo"
case ":$PATH:" in
  *":$INSTALL_DIR:"*) echo "Ready: $(command -v hxo)" ;;
  *) echo "Add to your shell PATH: export PATH=\"$INSTALL_DIR:\$PATH\"" ;;
esac
