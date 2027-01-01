# Benchmarks

Current Dory2 benchmark and verification scripts (repo-relative, require the Dory2
Q4_K_M GGUF and a Vulkan GPU unless noted):

- `bench/verify_dory2_parity.py` — greedy oracle parity against `bench/results/dory2_oracle.json`.
- `bench/verify_dory2_server.py` — live server E2E on port 18091.
- `bench/eval_dory2_kv.py` — KV quantization cosine/retrieval and SSD prefix-cache checks.
- `bench/eval_dory2_m4.py` — decode A/B, self-speculation, and shared-prefix agents.
- `bench/bench_baseline.py` — llama.cpp baseline timings on Dory2.
- `bench/record_dory2_oracle.py` — records the llama.cpp oracle manifest (needs `LLAMA_SERVER`).
- `bench/dory2_common.py` — shared helpers for the Dory2 scripts.
- `bench/prompts/dory2_oracle_prompts.json` — oracle prompt fixture.

LFM3 benchmark (needs an LFM3 GGUF):

- `bench/bench_lfm3.py --help` — usage examples use `tests/prompts/shared_3072.txt`; the
  long-context prompt is generated deterministically by `tests/check_lfm3_longctx.py`
  rather than committed.

Legacy inherited artifacts (not used for current Dory2 claims):

- `bench/run_bench.py` — deprecated stub; the old Llama/Qwen comparison harness is gone.
- `bench/modal_cuda.py` — inherited macOS/Linux Modal CUDA check script for older
  Llama/Qwen binary names and model fixtures; kept for history only.
- `bench/results/m4_3b_full.json` — stale inherited result for an old 3B model/fixture.
- `bench/results/baseline_*.json` — inherited LFM3 baseline records retained as input
  context for the retained LFM3 path; they are not Dory2 evidence.

Current Dory2 evidence lives in `bench/results/dory2_*.json`; see
`docs/VERIFICATION.md` and `docs/KNOWN_LIMITS.md`.
