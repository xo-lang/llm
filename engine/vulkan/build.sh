#!/bin/sh
# Builds libxovulkan.a static archive beside this script (Windows / Linux).
# Requires clang + llvm-ar (or ar). No Vulkan SDK needed.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
clang -O2 -Wall -Wextra -Wno-unused-parameter -c "$here/xovulkan.c" -o "$here/xovulkan.o"
if command -v llvm-ar >/dev/null 2>&1; then
  llvm-ar rcs "$here/libxovulkan.a" "$here/xovulkan.o"
else
  ar rcs "$here/libxovulkan.a" "$here/xovulkan.o"
fi
rm -f "$here/xovulkan.o"
echo "built $here/libxovulkan.a"
