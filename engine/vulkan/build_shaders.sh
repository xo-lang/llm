#!/bin/sh
# Compiles all GLSL compute shaders in shaders/*.comp offline to SPIR-V
# shaders/*.spv (Vulkan 1.2 target) and validates each with spirv-val if present.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
sdir="$here/shaders"

compiler=""
if command -v glslc >/dev/null 2>&1; then
  compiler="glslc"
elif command -v glslangValidator >/dev/null 2>&1; then
  compiler="glslangValidator"
else
  echo "error: neither glslc nor glslangValidator found in PATH" >&2
  exit 1
fi

count=0
for src in "$sdir"/*.comp; do
  [ -f "$src" ] || continue
  out="${src%.comp}.spv"
  if [ "$compiler" = "glslc" ]; then
    glslc --target-env=vulkan1.2 -O "$src" -o "$out"
  else
    glslangValidator -V --target-env vulkan1.2 "$src" -o "$out"
  fi
  if command -v spirv-val >/dev/null 2>&1; then
    spirv-val --target-env vulkan1.2 "$out"
  fi
  count=$((count + 1))
done
echo "compiled $count shader(s) with $compiler"
