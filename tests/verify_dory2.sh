#!/usr/bin/env bash
# Dory2 verification runner. Run from the repo root:
#   bash tests/verify_dory2.sh [stage]
# Stages:
#   check       blood check + Dory2 KV cache unit tests
#   inspect     tools/inspect_dory2_gguf.py MODEL
#   tokenizer   tests/check_dory2_tokenizer.py (needs llama-tokenize + model)
#   c-parity    tests/run_dory2_c_parity.sh (CPU vs Vulkan kernel/KV parity)
#   parity      bench/verify_dory2_parity.py (oracle token parity; --quick optional)
#   server      bench/verify_dory2_server.py (live server E2E, port 18091)
#   kv          bench/eval_dory2_kv.py (KV quant/NIAH/cache benchmark)
#   m4          bench/eval_dory2_m4.py (A/B, speculative, agents benchmark)
#   oracle      bench/record_dory2_oracle.py (records reference oracle; needs llama-server)
#   baseline    bench/bench_baseline.py (llama.cpp baseline; needs llama-server)
#   lfm3-smoke  tests/check_lfm3_smoke.sh (LFM3 selfcheck; token model check needs model+binary)
#   lfm3-bench  bench/bench_lfm3.py --help (LFM3 benchmark CLI; no weights/GPU)
#   all         check + c-parity + tokenizer + parity + server
# Offline stages (no GPU/weights): check, lfm3-bench; c-parity with CPU_ONLY=1;
# lfm3-smoke without a MODEL argument. GPU/weights needed: c-parity (default),
# inspect, tokenizer (model+llama-tokenize), parity, server, kv, m4, oracle, baseline, all.
# Env: DORY2_MODEL, BCPP, SERVER_BIN, LLAMA_SERVER, LLAMA_TOKENIZE, CPU_ONLY.
# Model weights are not bundled: place the GGUF at
#   models/Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf
# or set DORY2_MODEL. Wrap GPU/model runs in the shared flock when other jobs run.
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1

MODEL=${DORY2_MODEL:-models/Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf}
BCPP=${BCPP:-./bcpp}
SERVER_BIN=${SERVER_BIN:-./llama-blood-server}
stage=${1:-all}

need_file() {
  if [ ! -e "$1" ]; then
    echo "error: missing $2 at $1" >&2
    exit 2
  fi
}

require_model() { need_file "$MODEL" "Dory2 GGUF model"; }
require_bcpp() { need_file "$BCPP" "bcpp binary (build with: blood build bcpp.main --release -o bcpp)"; }
require_server() { need_file "$SERVER_BIN" "llama-blood-server (build with: blood build llama_blood_server.main --release -o llama-blood-server)"; }

case "$stage" in
  check)
    blood check
    blood test src -k dory2_kv --release ;;
  inspect)
    require_model
    python3 tools/inspect_dory2_gguf.py "$MODEL" | head -40 ;;
  tokenizer)
    require_model; require_bcpp
    need_file "${LLAMA_TOKENIZE:-baseline/llama.cpp-dory/build/bin/llama-tokenize}" "llama-tokenize"
    python3 tests/check_dory2_tokenizer.py ;;
  c-parity)
    bash tests/run_dory2_c_parity.sh ;;
  parity)
    require_model; require_bcpp
    shift || true
    python3 bench/verify_dory2_parity.py "$@" ;;
  server)
    require_model; require_server
    python3 bench/verify_dory2_server.py ;;
  kv)
    require_model; require_bcpp
    python3 bench/eval_dory2_kv.py ;;
  m4)
    require_model; require_bcpp
    python3 bench/eval_dory2_m4.py ;;
  oracle)
    require_model
    python3 bench/record_dory2_oracle.py ;;
  baseline)
    require_model
    python3 bench/bench_baseline.py ;;
  lfm3-smoke)
    BCPP="$BCPP" bash tests/check_lfm3_smoke.sh ;;
  lfm3-bench)
    python3 bench/bench_lfm3.py --help ;;
  all)
    blood check
    bash tests/run_dory2_c_parity.sh
    require_model; require_bcpp; require_server
    python3 tests/check_dory2_tokenizer.py
    python3 bench/verify_dory2_parity.py
    python3 bench/verify_dory2_server.py ;;
  *)
    echo "usage: bash tests/verify_dory2.sh [check|inspect|tokenizer|c-parity|parity|server|kv|m4|oracle|baseline|lfm3-smoke|lfm3-bench|all]" >&2
    exit 2 ;;
esac
