#!/bin/sh
# Verifies committed Metal & Vulkan compiler-derived kernels have not drifted from:
#   1) scripts/autodiff_derived.sha256 (always-on manifest check across 14 Metal + 9 GLSL kernels)
#   2) compiler/autodiff/cmd (when the xo compiler repo is available via XO or XO_AUTODIFF_DIR)
#
# Usage:
#   scripts/check_autodiff.sh [XO]
#   scripts/check_autodiff.sh --update [XO]
#
# Note on future external `.xo` @kernel_fn files: a minimal compiler/autodiff change
# can accept `--sources <dir>` or external `.xo` inputs so llm can hold canonical
# pure-Xo kernel sources directly instead of embedding them inside compiler/autodiff/cmd.
set -eu

LLM="$(cd "$(dirname "$0")/.." && pwd)"
MANIFEST="$LLM/scripts/autodiff_derived.sha256"

UPDATE=0
if [ "${1:-}" = "--update" ]; then
  UPDATE=1
  shift
fi
XO="${1:-}"

extract_metal_kernel() {
  file="$1"
  kname="$2"
  awk -v kname="$kname" '
    BEGIN { in_k = 0; depth = 0 }
    !in_k && index($0, "kernel void " kname "(") == 1 { in_k = 1 }
    in_k {
      line = $0
      gsub(/wg_sum_[A-Za-z0-9_]+/, "wg_sum_AD", line)
      gsub(/wg_max_[A-Za-z0-9_]+/, "wg_max_AD", line)
      print line
      n = length($0)
      for (i = 1; i <= n; i++) {
        ch = substr($0, i, 1)
        if (ch == "{") depth++
        else if (ch == "}") depth--
      }
      if (depth == 0 && index($0, "}") > 0) exit
    }
  ' "$file"
}

METAL_SPECS="
fwd_rmsnorm:engine/metal/kernels/train_fwd.metal:rms_derived.metal
bwd_rmsnorm:engine/metal/kernels/train_bwd.metal:rms_derived.metal
fwd_swiglu:engine/metal/kernels/train_fwd.metal:swiglu_derived.metal
bwd_swiglu:engine/metal/kernels/train_bwd.metal:swiglu_derived.metal
fwd_q4_sig_mul:engine/metal/kernels/train_q4.metal:sig_mul_derived.metal
bwd_q4_sig_mul:engine/metal/kernels/train_q4.metal:sig_mul_derived.metal
fwd_q4_grms:engine/metal/kernels/train_q4.metal:grms_derived.metal
bwd_q4_grms:engine/metal/kernels/train_q4.metal:grms_derived.metal
fwd_gnorm_gated:engine/metal/kernels/train_q4.metal:gnorm_gated_derived.metal
bwd_gnorm_gated:engine/metal/kernels/train_q4.metal:gnorm_gated_derived.metal
fwd_softmax:engine/metal/kernels/train_derived.metal:softmax_derived.metal
bwd_softmax:engine/metal/kernels/train_derived.metal:softmax_derived.metal
fwd_matmul:engine/metal/kernels/train_derived.metal:matmul_derived.metal
bwd_matmul_a:engine/metal/kernels/train_derived.metal:matmul_derived.metal
"

COMP_FILES="
bwd_gnorm_gated.comp
bwd_matmul_a.comp
bwd_q4_grms.comp
bwd_q4_sig_mul.comp
bwd_rmsnorm.comp
bwd_softmax.comp
bwd_swiglu.comp
fwd_matmul.comp
fwd_softmax.comp
"

compute_manifest() {
  for spec in $METAL_SPECS; do
    kname=$(printf '%s' "$spec" | cut -d: -f1)
    rel_file=$(printf '%s' "$spec" | cut -d: -f2)
    h=$(extract_metal_kernel "$LLM/$rel_file" "$kname" | shasum -a 256 | awk '{print $1}')
    printf '%s  metal:%s:%s\n' "$h" "$rel_file" "$kname"
  done
  for b in $COMP_FILES; do
    rel_file="engine/vulkan/shaders/$b"
    h=$(shasum -a 256 "$LLM/$rel_file" | awk '{print $1}')
    printf '%s  glsl:%s\n' "$h" "$rel_file"
  done
}

resolve_xo_abs() {
  cand="${1:-}"
  [ -n "$cand" ] || return 1
  case "$cand" in
    */*) [ -x "$cand" ] || return 1 ;;
    *)
      cand=$(command -v "$cand" 2>/dev/null || true)
      [ -n "$cand" ] && [ -x "$cand" ] || return 1
      ;;
  esac
  cand_dir=$(cd "$(dirname "$cand")" && pwd)
  printf '%s/%s\n' "$cand_dir" "$(basename "$cand")"
}

XO_ABS=$(resolve_xo_abs "$XO" || true)

find_autodiff_repo() {
  if [ -n "${XO_AUTODIFF_DIR:-}" ] && [ -f "$XO_AUTODIFF_DIR/cmd/main.xo" ]; then
    dirname "$(dirname "$XO_AUTODIFF_DIR")"
    return 0
  fi
  if [ -n "$XO_ABS" ] && [ -x "$XO_ABS" ]; then
    xo_dir=$(cd "$(dirname "$XO_ABS")" && pwd)
    if [ -f "$xo_dir/../compiler/autodiff/cmd/main.xo" ]; then
      (cd "$xo_dir/.." && pwd)
      return 0
    fi
    if [ -f "$xo_dir/compiler/autodiff/cmd/main.xo" ]; then
      printf '%s\n' "$xo_dir"
      return 0
    fi
  fi
  if [ -f "$LLM/../xo/compiler/autodiff/cmd/main.xo" ]; then
    (cd "$LLM/../xo" && pwd)
    return 0
  fi
  return 1
}

tmp_cur=$(mktemp "${TMPDIR:-/tmp}/autodiff_cur.XXXXXX")
tmp_gen=""
cleanup() {
  rm -f "$tmp_cur"
  if [ -n "$tmp_gen" ] && [ -d "$tmp_gen" ]; then
    rm -rf "$tmp_gen"
  fi
}
trap cleanup EXIT

if [ "$UPDATE" -eq 1 ]; then
  compute_manifest > "$MANIFEST"
  echo "updated $MANIFEST ($(wc -l < "$MANIFEST" | tr -d ' ') entries)"
fi

if [ ! -f "$MANIFEST" ]; then
  echo "check_autodiff: missing manifest $MANIFEST" >&2
  exit 1
fi

compute_manifest > "$tmp_cur"
if ! diff -u "$MANIFEST" "$tmp_cur"; then
  echo "FAIL: derived kernel manifest drift detected against $MANIFEST" >&2
  exit 1
fi

if xo_repo=$(find_autodiff_repo); then
  xo_bin="${XO_ABS:-$xo_repo/bin/xo}"
  if [ -x "$xo_bin" ]; then
    tmp_gen=$(mktemp -d "${TMPDIR:-/tmp}/autodiff_gen.XXXXXX")
    (cd "$xo_repo" && "$xo_bin" run ./compiler/autodiff/cmd "$tmp_gen" >/dev/null)
    bad=0
    for spec in $METAL_SPECS; do
      kname=$(printf '%s' "$spec" | cut -d: -f1)
      rel_file=$(printf '%s' "$spec" | cut -d: -f2)
      gen_file=$(printf '%s' "$spec" | cut -d: -f3)
      body_llm=$(extract_metal_kernel "$LLM/$rel_file" "$kname")
      body_gen=$(extract_metal_kernel "$tmp_gen/$gen_file" "$kname")
      if [ -z "$body_llm" ] || [ "$body_llm" != "$body_gen" ]; then
        echo "FAIL: Metal kernel drift vs compiler/autodiff: $kname ($rel_file vs $gen_file)" >&2
        bad=1
      fi
    done
    for b in $COMP_FILES; do
      if ! diff -u "$tmp_gen/$b" "$LLM/engine/vulkan/shaders/$b"; then
        echo "FAIL: GLSL shader drift vs compiler/autodiff: engine/vulkan/shaders/$b" >&2
        bad=1
      fi
    done
    if [ "$bad" -ne 0 ]; then
      exit 1
    fi
    echo "ok check_autodiff: 14 Metal + 9 GLSL derived kernels match manifest and compiler/autodiff"
    exit 0
  fi
fi

echo "ok check_autodiff: 14 Metal + 9 GLSL derived kernels match $MANIFEST"
