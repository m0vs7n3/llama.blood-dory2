#!/usr/bin/env python3
"""Deprecated inherited Llama/Qwen benchmark harness.

This script used to compare an old Blood binary against a local llama.cpp b13707
checkout and defaulted to an uncommitted 3B model. Those binaries and model paths
are not part of this repository, so the harness is kept only as a clear stub.

Use the current repository tools instead:
  - Dory2 parity / KV / M4 benchmarks: bench/verify_dory2_parity.py,
    bench/eval_dory2_kv.py, bench/eval_dory2_m4.py, bench/verify_dory2_server.py
  - LFM3 benchmark: bench/bench_lfm3.py --help
  - Shared helpers: bench/dory2_common.py
See bench/README.md for the full list and required model/GPU inputs.
"""
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("-h", "--help"):
        print("usage: python3 bench/run_bench.py --help\n"
              "Deprecated inherited Llama/Qwen harness; use bench/bench_lfm3.py or "
              "bench/eval_dory2_*.py instead.")
        return 0
    print("error: bench/run_bench.py is a deprecated inherited Llama/Qwen harness; "
          "use bench/bench_lfm3.py (LFM3) or bench/eval_dory2_kv.py, "
          "bench/eval_dory2_m4.py, bench/verify_dory2_parity.py, "
          "bench/verify_dory2_server.py (Dory2). See bench/README.md.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
