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
