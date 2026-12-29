#!/bin/sh
# Builds libxometal.dylib beside this script (macOS, the Metal framework).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
RDMA_FLAGS=""
SDK=$(xcrun --show-sdk-path 2>/dev/null || true)
if [ -n "$SDK" ] && [ -f "$SDK/usr/include/infiniband/verbs.h" ]; then
  RDMA_FLAGS="-DXO_HAS_IBVERBS_HDR=1"
elif [ -f "/usr/include/infiniband/verbs.h" ]; then
  RDMA_FLAGS="-DXO_HAS_IBVERBS_HDR=1"
fi
clang -O2 -fobjc-arc -fPIC -shared $RDMA_FLAGS -framework Foundation -framework Metal \
  -install_name "$here/libxometal.dylib" -o "$here/libxometal.dylib" "$here/xometal.m"
echo "built $here/libxometal.dylib"

# Optional: --portable-bin <binary> rewrites <binary> to load @loader_path/libxometal.dylib
# and installs a portable libxometal.dylib beside it (for deploying xollm across Macs).
if [ "${1:-}" = "--portable-bin" ] && [ -n "${2:-}" ]; then
  bin="$2"
  dst_dir=$(cd "$(dirname "$bin")" && pwd)
  cp "$here/libxometal.dylib" "$dst_dir/libxometal.dylib"
  install_name_tool -id "@loader_path/libxometal.dylib" "$dst_dir/libxometal.dylib"
  install_name_tool -change "$here/libxometal.dylib" "@loader_path/libxometal.dylib" "$bin"
  codesign -f -s - "$dst_dir/libxometal.dylib" "$bin" 2>/dev/null || true
  echo "portable binary ready: $bin (+ $dst_dir/libxometal.dylib)"
fi
