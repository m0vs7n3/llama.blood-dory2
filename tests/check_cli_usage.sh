#!/usr/bin/env bash
# CLI/server usage and exit-code checks. No GPU, weights, or Vulkan device needed.
# Run from the repo root after building:
#   BCPP=./bcpp SERVER_BIN=./llama-blood-server bash tests/check_cli_usage.sh
set -u
cd "$(dirname "$0")/.." || exit 1
BCPP=${BCPP:-./bcpp}
SERVER_BIN=${SERVER_BIN:-./llama-blood-server}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
fail=0
ok() { echo "ok   $1"; }
bad() { echo "BAD  $1" >&2; fail=1; }

if [ ! -x "$BCPP" ]; then
  echo "SKIP CLI usage: $BCPP not built"
  exit 0
fi

check_zero_stdout() {
  name=$1; shift
  "$@" >"$tmp/out" 2>"$tmp/err"
  rc=$?
  if [ "$rc" -ne 0 ]; then bad "$name: exit $rc"; return; fi
  if [ ! -s "$tmp/out" ]; then bad "$name: empty stdout"; return; fi
  if [ -s "$tmp/err" ]; then bad "$name: unexpected stderr: $(head -c 120 "$tmp/err")"; return; fi
  ok "$name"
}

check_err_exit() {
  name=$1; want=$2; shift 2
  "$@" >"$tmp/out" 2>"$tmp/err"
  rc=$?
  if [ "$rc" -ne "$want" ]; then bad "$name: exit $rc (want $want)"; return; fi
  if [ -s "$tmp/out" ]; then bad "$name: unexpected stdout"; return; fi
  if [ ! -s "$tmp/err" ]; then bad "$name: empty stderr"; return; fi
  if ! grep -q "error:" "$tmp/err"; then bad "$name: stderr lacks error:"; return; fi
  ok "$name"
}

check_zero_stdout "bcpp --help" "$BCPP" --help
grep -q "usage: bcpp" "$tmp/out" || bad "bcpp --help: usage missing bcpp"
for cmd in selfcheck info tokenize generate agents lfm3 lfm3-agents dory2 dory2-agents d1; do
  grep -q "$cmd" "$tmp/out" || bad "bcpp --help: missing command $cmd"
done
for flag in --loops --kv-mode --kv-quant --kv-box-prune --no-persist --cache-limit --json; do
  grep -q -- "$flag" "$tmp/out" || bad "bcpp --help: missing flag $flag"
done
if grep -q "blood_cpp" "$tmp/out"; then bad "bcpp --help: legacy name blood_cpp"; fi
check_zero_stdout "bcpp help" "$BCPP" help
check_zero_stdout "bcpp (no args)" "$BCPP"
check_zero_stdout "bcpp --version" "$BCPP" --version
grep -Eq '^bcpp [0-9]+\.[0-9]+\.[0-9]+$' "$tmp/out" || bad "bcpp --version: unexpected line"
for cmd in selfcheck info tokenize generate agents lfm3 lfm3-agents dory2 dory2-agents d1; do
  check_zero_stdout "bcpp $cmd --help" "$BCPP" "$cmd" --help
  grep -q "usage: bcpp $cmd" "$tmp/out" || bad "bcpp $cmd --help: usage line"
done
check_zero_stdout "bcpp dory2 --help" "$BCPP" dory2 --help
grep -q -- "--no-persist" "$tmp/out" || bad "bcpp dory2 --help: missing --no-persist"
check_zero_stdout "bcpp dory2 MODEL --help" "$BCPP" dory2 MODEL --help
check_zero_stdout "bcpp help dory2" "$BCPP" help dory2

check_err_exit "bcpp nope" 2 "$BCPP" nope
check_err_exit "bcpp dory2 (missing MODEL)" 2 "$BCPP" dory2
check_err_exit "bcpp dory2 (missing prompt)" 2 "$BCPP" dory2 MODEL -n 8
check_err_exit "bcpp dory2 bad kv-mode" 2 "$BCPP" dory2 MODEL --prompt x -n 8 --kv-mode bogus
check_err_exit "bcpp dory2 bad kv-quant" 2 "$BCPP" dory2 MODEL --prompt x -n 8 --kv-quant bogus
check_err_exit "bcpp dory2 bad loops" 2 "$BCPP" dory2 MODEL --prompt x -n 8 --loops 9
check_err_exit "bcpp dory2 unknown flag" 2 "$BCPP" dory2 MODEL --prompt x -n 8 --nope 1
check_err_exit "bcpp dory2-agents missing args" 2 "$BCPP" dory2-agents MODEL
check_err_exit "bcpp dory2-agents bad loops" 2 "$BCPP" dory2-agents MODEL --prefix a --suffixes b -n 1 --loops 9
check_err_exit "bcpp lfm3 missing args" 2 "$BCPP" lfm3
check_err_exit "bcpp d1 missing request" 2 "$BCPP" d1

if [ -x "$SERVER_BIN" ]; then
  check_zero_stdout "server --help" "$SERVER_BIN" --help
  grep -q "usage: llama-blood-server" "$tmp/out" || bad "server --help: usage line"
  for flag in --loops --kv-mode --kv-quant --kv-box-prune --kv-cache-dir --kv-cache-size --tail --agents --chat-template; do
    grep -q -- "$flag" "$tmp/out" || bad "server --help: missing flag $flag"
  done
  grep -q "18091" "$tmp/out" || bad "server --help: missing default port 18091"
  grep -q "dory2" "$tmp/out" || bad "server --help: missing Dory2 section"
  check_zero_stdout "server help" "$SERVER_BIN" help
  check_zero_stdout "server (no args)" "$SERVER_BIN"
  check_zero_stdout "server --version" "$SERVER_BIN" --version
  check_err_exit "server unknown option" 2 "$SERVER_BIN" --bogus
  check_err_exit "server unknown model flag" 2 "$SERVER_BIN" model.gguf --bogus 1
  check_err_exit "server missing model value" 2 "$SERVER_BIN" model.gguf --port
  check_err_exit "server bad loops" 2 "$SERVER_BIN" model.gguf --loops 9
else
  echo "skip server usage checks: $SERVER_BIN not built"
fi

if [ "$fail" -ne 0 ]; then
  echo "CLI USAGE CHECKS FAILED" >&2
  exit 1
fi
echo "CLI USAGE CHECKS PASSED"
