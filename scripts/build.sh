#!/bin/sh
# Builds the relocatable `bin/xollm` CLI binary (macOS Metal or Linux Vulkan)
# plus a compatibility symlink (`bin/metal` on macOS, `bin/vulkan` on Linux).
# Usage: sh scripts/build.sh [XO_BIN]
set -eu

REPO="$(cd "$(dirname "$0")/.." && pwd)"
XO="${1:-${XO:-xo}}"
OS="$(uname -s)"

mkdir -p "$REPO/bin"

sh "$REPO/engine/chat/build.sh"

if [ "$OS" = "Darwin" ]; then
  sh "$REPO/engine/metal/build.sh"
  (cd "$REPO/engine/metal" && "$XO" build -o "$REPO/bin/xollm" .)
  cp -f "$REPO/engine/metal/libxometal.dylib" "$REPO/bin/libxometal.dylib"
  install_name_tool -id "@loader_path/libxometal.dylib" "$REPO/bin/libxometal.dylib"
  install_name_tool -change "$REPO/engine/metal/libxometal.dylib" "@loader_path/libxometal.dylib" "$REPO/bin/xollm"
  codesign --force --sign - "$REPO/bin/libxometal.dylib" >/dev/null 2>&1
  codesign --force --sign - "$REPO/bin/xollm" >/dev/null 2>&1
  ln -sf xollm "$REPO/bin/metal"
  echo "built $REPO/bin/xollm (relocatable @loader_path/libxometal.dylib) + bin/metal -> xollm"
else
  sh "$REPO/engine/vulkan/build.sh"
  (cd "$REPO/engine/vulkan" && "$XO" build -o "$REPO/bin/xollm" .)
  ln -sf xollm "$REPO/bin/vulkan"
  echo "built $REPO/bin/xollm (Vulkan) + bin/vulkan -> xollm"
fi
