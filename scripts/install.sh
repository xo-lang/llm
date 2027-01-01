#!/bin/sh
# Builds (unless --no-build) and installs the relocatable `xollm` CLI binary
# (plus sibling libxometal.dylib on macOS and optional libllguidance) into PREFIX
# (default: ~/.local/bin).
# Usage: sh scripts/install.sh [--no-build] [PREFIX]
set -eu

REPO="$(cd "$(dirname "$0")/.." && pwd)"
NO_BUILD=0
PREFIX="${PREFIX:-$HOME/.local/bin}"

for arg in "$@"; do
  if [ "$arg" = "--no-build" ]; then
    NO_BUILD=1
  else
    PREFIX="$arg"
  fi
done

if [ "$NO_BUILD" -eq 0 ]; then
  sh "$REPO/scripts/build.sh"
fi

mkdir -p "$PREFIX"
OS="$(uname -s)"

# Stage to temp files and atomically mv into place so any live running xollm
# process keeps its existing inode without SIGBUS.
tmp_bin="$PREFIX/.xollm.tmp.$$"
cp "$REPO/bin/xollm" "$tmp_bin"
chmod 755 "$tmp_bin"

if [ "$OS" = "Darwin" ]; then
  tmp_lib="$PREFIX/.libxometal.dylib.tmp.$$"
  cp "$REPO/bin/libxometal.dylib" "$tmp_lib"
  chmod 755 "$tmp_lib"
  install_name_tool -id "@loader_path/libxometal.dylib" "$tmp_lib"
  codesign --force --sign - "$tmp_lib" >/dev/null 2>&1
  codesign --force --sign - "$tmp_bin" >/dev/null 2>&1
  mv -f "$tmp_lib" "$PREFIX/libxometal.dylib"
  mv -f "$tmp_bin" "$PREFIX/xollm"
  if [ -f "$REPO/bin/libllguidance.dylib" ]; then
    tmp_llg="$PREFIX/.libllguidance.dylib.tmp.$$"
    cp "$REPO/bin/libllguidance.dylib" "$tmp_llg"
    chmod 755 "$tmp_llg"
    mv -f "$tmp_llg" "$PREFIX/libllguidance.dylib"
  fi
else
  mv -f "$tmp_bin" "$PREFIX/xollm"
  if [ -f "$REPO/bin/libllguidance.so" ]; then
    tmp_llg="$PREFIX/.libllguidance.so.tmp.$$"
    cp "$REPO/bin/libllguidance.so" "$tmp_llg"
    chmod 755 "$tmp_llg"
    mv -f "$tmp_llg" "$PREFIX/libllguidance.so"
  fi
fi

echo "installed $PREFIX/xollm"
