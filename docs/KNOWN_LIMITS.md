# Known limits

This page records the gaps between the project's original targets and the committed
measurements. It is intentionally narrower than the feature summary in [README](../README.md);
see [VERIFICATION](VERIFICATION.md) for the run log and [PONYTAIL_REPORT](archive/PONYTAIL_REPORT.md)
plus [stats/ponytail_metrics.json](stats/ponytail_metrics.json) for code-size accounting.

## 1. Oracle parity gate: NOT exact everywhere

The original "oracle exact" target was exact greedy token parity on every prompt and every
Dory2 loop/KV configuration. **That gate is not met.** The committed measured truth is:

- Overall: **56/60 prompts exact**, **2,540/2,613 tokens (97.21%)**.
- k1 last-loop: 523/530 tokens (11/12 prompts exact).
- k2 per-loop: 521/521 tokens (12/12 prompts exact).
- k2 last-loop: 518/522 tokens (11/12 prompts exact).
- k4 per-loop: 492/520 tokens (11/12 prompts exact).
- k4 last-loop: 486/520 tokens (11/12 prompts exact).

The mismatches are retained as measured; outputs, weights, prompts, and tie rules were not
adjusted to hide them. Exact details of the 4 misses in `bench/results/dory2_m2_parity.json`:

- `k1_last_loop` / `niah_2k`: prefix **8 of 15**, tok **8 of 15** (`bcpp_len=8`; first diff at index 8: oracle token `13`, `bcpp` stopped early).
- `k2_last_loop` / `fact_1`: prefix **27 of 32**, tok **28 of 32** (`bcpp_len=32`; first diff at index 27: oracle `9269` vs `bcpp` `16507`).
- `k4_per_loop` / `logic_1`: prefix **35 of 64**, tok **36 of 64** (`bcpp_len=64`; first diff at index 35: oracle `1584` vs `bcpp` `1319`).
- `k4_last_loop` / `logic_2`: prefix **29 of 64**, tok **30 of 64** (`bcpp_len=64`; first diff at index 29: oracle `2100` vs `bcpp` `2460`).

Do not claim bit-exact or universal parity. Per-config details are in the committed manifests
`bench/results/dory2_oracle.json` (reference oracle) and `bench/results/dory2_m2_parity.json`
(comparison results). `bench/verify_dory2_parity.py` now returns non-zero on regression or
when `exact_prompts < total_prompts`.

Reproduction (from the repo root, with the built `bcpp` binary and model present):

```sh
DORY2_MODEL=models/Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf BCPP=./bcpp bash tests/verify_dory2.sh parity
```

That command runs `bench/verify_dory2_parity.py` against `bench/results/dory2_oracle.json`
and rewrites `bench/results/dory2_m2_parity.json` in place; compare the fresh counts with the
committed manifest. For the separate CPU-vs-Vulkan kernel/KV parity gate, run
`bash tests/verify_dory2.sh c-parity`; it builds both C harnesses and invokes
`python3 tests/compare_dory2_parity.py kernel CPU.bin VK.bin` and
`python3 tests/compare_dory2_parity.py kv CPU.bin VK.bin` with the documented tolerances.

## 2. LOC target: missed after the server API and security extensions

- **Scope/definition:** git-tracked hand-written source files in `.blood`, `.c`, `.h`,
  `.cpp`, `.hpp`, `.m`, `.mm`, `.metal`, `.cu`, `.cuh`, `.comp`, `.inc`, `.glsl`, `.py`,
  `.sh`, plus `Makefile`/`CMakeLists.txt`, excluding generated/vendored/asset/result/model
  trees (`src/unicode_tables.blood`, `src/vulkan/vulkan.h`, `docs/blood-ref/`,
  `docs/upstream/`, `bench/results/`, `tests/expected/`, `tests/prompts/`, `models/`, `build/`,
  `.blood/`). The exact counting command is in the provenance section of
  [PONYTAIL_REPORT](archive/PONYTAIL_REPORT.md).
- **Product-source scope (excluding the mandated scanner):** W0 commit `4415d66` was
  47,560 LOC; the current tree (`3a02b8c`) is **41,872 LOC** (233 files). That saves
  **5,688 LOC (11.96%)**, which is **1,446 LOC above** the -15% target of 40,426 LOC. The
  `/v1/completions` and `/v1/responses` extension added 623 source LOC (moving this scope
  from below target to above it), the cache/script security hardening plus checked
  server loader and Vulkan fixes added 618 LOC, the UX/DX CLI/server/API changes plus
  new tests and the removed legacy bench harness added a net 517 LOC, and the request
  structural-limits validation plus boundary tests added 290 net LOC.
- **Full tree including the mandated scanner:** `tools/bullshit_scan.py` is 593 LOC;
  the complete source count is **42,465 LOC** (234 files). That saves **5,095 LOC (10.71%)**,
  which is **2,039 LOC above** the 40,426 LOC target. Neither scope meets the -15% target now;
  the code was kept rather than trimming tests or features to hide the gap. The earlier
  pre-extension tree also missed the scanner-inclusive target; these changes make the gap
  larger, not smaller.
## 3. Other honest limits

- **Weights/model license:** Dory2 4B GGUF weights are not bundled. Users must obtain them
  from the upstream publisher and follow the NVIDIA Nemotron-Labs model license/terms; see
  [THIRD_PARTY.md](../THIRD_PARTY.md). Only the Q4_K_M GGUF was validated; other quantizations
  are untested.
- **Tokenizer parity is bounded by its cases:** the committed check is 12/12 exact cases
  against `llama-tokenize` (see [VERIFICATION](VERIFICATION.md)); this is not an exhaustive
  proof over all languages, special-token combinations, or malformed input.
- **Hardware/backend scope:** Dory2 validation is on Linux Vulkan plus the CPU golden parity
  bridge. Metal and CUDA Dory2 kernels are ABI-wired but lack hardware verification in the
  committed evidence. Timing and RSS figures are hardware/load dependent; the JSON records
  are the source of truth, not universal performance guarantees.
- **KV quantization:** Turbo3 KV is lossy (committed cosine similarity 0.992788 vs FP16) and
  opt-in; use FP16 or Q8_0 when accuracy matters. Self-speculative decoding is experimental and
  measured slower than the reference in the committed evidence.
- **Server/API scope:** the exact supported API subset, per-backend sampling defaults,
  accepted/rejected fields, error envelopes/codes, health schema, and flags by architecture
  are documented in [`docs/API.md`](API.md). The server binds localhost only on default port
  18091 (changed from the reserved 8080), has no TLS or authentication layer, and rejects
  flags/fields it would otherwise ignore instead of silently accepting them. `/v1/completions`
  accepts only a string prompt (array prompts return HTTP 400), tokenizes it as raw text
  without a chat template, and rejects `echo`/`logprobs`/`response_format`/`best_of` with 400
  `unsupported_parameter`; reasoning is not surfaced in its `text`. `/v1/responses` is a
  stateless subset documented in `docs/API.md`; stored responses/`previous_response_id`,
  built-in tool types, vision/audio parts, and reasoning output items are not supported and
  their known fields are rejected. Streaming `/v1/responses` emits the documented text events
  plus function-call argument events when tools produce calls; it is covered by CPU unit tests
  in `server/api_compat_tests.blood` and `server/ux_tests.blood`, not by the committed GPU
  server E2E record. Long prompts are limited by `--ctx`/`--tail` and shared-prefix scheduling;
  load, multi-client stress, and non-local deployment are not validated by the committed
  server E2E record. The general server test suite covers the inherited LFM3 path and new
  CPU-only consistency tests, including the documented structural request limits
  (messages, tools, content parts, tool calls, stop-string length, tool metadata/argument
  JSON sizes) covered at their boundaries in `server/ux_tests.blood`; Dory2 live E2E has
  its own script (`bench/verify_dory2_server.py`).
- **GPU test execution:** weight- and GPU-dependent Dory2 checks are evidence scripts, not
  runnable in a weightless CPU-only environment. Serialize GPU runs with `flock` as described
  in the README.
- **Legacy paths retained:** the inherited LFM3/d1 code, tests, and server scaffolding remain
  to avoid feature/test loss; they are not removed just to lower LOC.
