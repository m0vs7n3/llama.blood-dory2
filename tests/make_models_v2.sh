#!/usr/bin/env bash
# Builds the PR 2 test models from the Q4_0 files: bash tests/make_models_v2.sh
# Requantizing loses quality, so these files are for parity checks only. Finished files are kept.
# models/ is gitignored. There is no 3B F16 file: it needs about 6.4 GB, too much for a 16 GB machine.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
Q=${Q:-bench/baseline/llama-b13707/llama-quantize}

TMP=""
LOGTMP=""
cleanup() {
  if [ -n "${TMP:-}" ]; then rm -f -- "$TMP" || true; fi
  if [ -n "${LOGTMP:-}" ]; then rm -f -- "$LOGTMP" || true; fi
}
trap cleanup EXIT HUP INT TERM

make_model() { # IN OUT TYPE
  local in="$1" out="$2" type="$3" tmp log dir base
  if [ -L "$out" ]; then
    echo "refusing symlink: $out" >&2
    exit 1
  fi
  if [ -e "$out" ] && [ ! -f "$out" ]; then
    echo "refusing non-regular file: $out" >&2
    exit 1
  fi
  if [ -s "$out" ]; then echo "keep $out"; return; fi
  if [ -L "$in" ]; then
    echo "refusing symlink input: $in" >&2
    exit 1
  fi
  if [ ! -f "$in" ] || [ ! -s "$in" ]; then echo "missing $in"; exit 1; fi
  dir=$(dirname -- "$out")
  base=$(basename -- "$out")
  if [ -L "$dir" ] || [ ! -d "$dir" ]; then
    echo "refusing missing or symlink output directory: $dir" >&2
    exit 1
  fi
  tmp=$(mktemp "$dir/.$base.part.XXXXXX") || { echo "cannot create temp file for $out" >&2; exit 1; }
  TMP="$tmp"
  log=$(mktemp "$dir/.$base.log.XXXXXX") || { echo "cannot create log temp file for $out" >&2; exit 1; }
  LOGTMP="$log"
  # Only a finished, verified temp file gets the final name, so an interrupted run cannot leave a broken model.
  "$Q" --allow-requantize "$in" "$tmp" "$type" 8 >"$log" 2>&1 || { tail -20 "$log"; echo "llama-quantize failed for $out"; exit 1; }
  if [ -L "$tmp" ] || [ ! -f "$tmp" ] || [ ! -s "$tmp" ]; then
    echo "llama-quantize produced no regular output for $out" >&2
    exit 1
  fi
  if [ -L "$out" ] || { [ -e "$out" ] && [ ! -f "$out" ]; }; then
    echo "refusing unsafe destination: $out" >&2
    exit 1
  fi
  mv -f -- "$tmp" "$out"
  TMP=""
  rm -f -- "$log" || true
  LOGTMP=""
  echo "made $out"
}

make_model models/l32-1b-q4_0.gguf models/l32-1b-q4_k_m.gguf Q4_K_M
make_model models/l32-1b-q4_0.gguf models/l32-1b-q8_0.gguf Q8_0
make_model models/l32-1b-q4_0.gguf models/l32-1b-f16.gguf F16
make_model models/l32-1b-q4_0.gguf models/l32-1b-bf16.gguf BF16
make_model models/l32-3b-q4_0.gguf models/l32-3b-q4_k_m.gguf Q4_K_M
