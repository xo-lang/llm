#!/bin/sh
# Builds libxollg.a static archive beside this script (macOS / Linux / Windows).
# Requires clang + llvm-ar (or ar). No Rust or LLGuidance SDK needed at build time;
# libllguidance.{dylib,so} / llguidance.dll is loaded dynamically at runtime when used.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
clang -O2 -Wall -Wextra -Wno-unused-parameter -c "$here/xollg.c" -o "$here/xollg.o"
if command -v llvm-ar >/dev/null 2>&1; then
  llvm-ar rcs "$here/libxollg.a" "$here/xollg.o"
else
  ar rcs "$here/libxollg.a" "$here/xollg.o"
fi
rm -f "$here/xollg.o"
echo "built $here/libxollg.a"
