# Verification summary (Dory2 Vulkan + independent W3 run)

Dory2 4B on Linux/aarch64 Vulkan (Blood `0.0.22`), with the inherited llama.blood paths
retained. W3 independent verification of `polish/B` commit `5f0d6e5` was run on a clean
clone on 2026-12-28 UTC; timings depend on hardware/load. Model weights are not bundled.
The committed JSON artifacts under `bench/results/` remain the durable baseline records.

## Static / build / scanner (W3 clean clone)

- `bash tools/build_vulkan.sh` (69 kernels), `blood check`, CLI (`bcpp`) and server builds: PASS.
- `python3 tools/bullshit_scan.py --self-test`: `self-test OK (22 fixture findings)`.
- `python3 tools/bullshit_scan.py . --check`: `findings=0 suppressed=16` (11 allowlist sections,
  each with reason/owner/expiry; reviewed: Modal container path, CUDA comment table, justified
  LOC budgets, cross-backend ABI helpers, GLSL/CPU structural repetition).
- `blood test src -k lfm3 -k d1 --release`: 15/15 PASS.
- `blood test server -k "LFM3" --release`: 7/7 PASS.
- Clean clone stayed tracked-clean after all runs; no generated SPIR-V, binaries or weights tracked.

## C kernel / KV parity (`tests/verify_dory2.sh c-parity`)

CPU golden bridge vs Vulkan bridge, deterministic inputs; comparator wired in
`tests/run_dory2_c_parity.sh` + `tests/compare_dory2_parity.py` (W3 measured):

- Kernel float segments worst max abs **4.768e-07** (limit 1e-4); FP16 KV `kv_store_k/v`
  max abs **9.766e-04** (limit 1e-3) -> `DORY2 KERNEL PARITY PASS (worst=9.766e-04)`.
- KV parity: Q8 attention **1.937e-07** (limit 1e-5); Turbo3 attention **3.820e-04**,
  sequential/chunked/prefill **3.839e-04** (limit 5e-4) -> `DORY2 KV PARITY PASS (worst=3.839e-04)`.
- Overall `DORY2 C PARITY PASS`.

## Tokenizer / oracle / server (W3 measured)

- Tokenizer parity vs `llama-tokenize`: **12/12 exact matches** (`Tokenizer parity: 12/12 exact matches`).
- Oracle parity vs `bench/results/dory2_oracle.json` (full 5 loop/KV configs):
  **56/60 prompts exact**, **2,540/2,613 tokens (97.21%)** — matches the committed manifest:
  k1 last-loop 523/530 (11/12); k2 per-loop 521/521 (12/12); k2 last-loop 518/522 (11/12);
  k4 per-loop 492/520 (11/12); k4 last-loop 486/520 (11/12). Near-tie single-token differences are
  retained and not hidden.
- Server E2E on port 18091: startup **1.26 s**; `/health` = `status=ok, architecture=dory2,
  loops=4, kv_mode=last_loop, kv_quant=turbo3, kv_bytes=52,002,816`; Anthropic answer `323`;
  reasoning contains `40`; generated Python passes all 6/6 assertions; repeat prompt
  `prefix_cache_hits=1` -> `ALL LIVE SERVER E2E CHECKS PASSED`.

## Benchmarks / memory (W3 measured 2026-12-28 UTC; committed JSON under `bench/results/`)

- `m4_ab`: loops=1 FP16 persistent decode **45.77 tok/s** (gate >=43.6); loops=4 FP16 persistent
  decode **20.41 tok/s** (gate >=19.2); all A/B rows exact token equality; peak RSS
  **2,783–2,860 MiB** (one cached Turbo3 k4 variant was an outlier 13.99 tok/s; the gate row is
  FP16 persistent). Committed `dory2_m4_ab.json` records 44.65/19.85 and 2,923–2,964 MiB.
- `m4_agents`: 8-agent aggregate **98.84 tok/s at loops=1** (gate >=40; committed record 41.44)
  and **32.35 tok/s at loops=4** (committed record 17.50); 1-agent/4-agent parity vs single
  `dory2` **32/32 tokens exact**; 8-agent RSS 3,077 MiB (loops 1) / 3,351 MiB (loops 4).
- `m3_kv_ablation`: FP16 cosine 1.000000, Q8 **0.999950**, Turbo3 / Turbo3+box **0.992789**;
  top-1 and token match 7/7 for all modes; SSD prefix cache cold 22,009.441 ms -> warm 90.183 ms
  exact, healed after corruption exact, modes 0700/0600, size 63.19 MiB; NIAH found at 8K (all
  4 modes), 32K Turbo3 (KV 185.30 MiB, RSS 2,954 MiB), 64K Turbo3 (KV 365.30 MiB, RSS 3,134 MiB);
  capacity proofs found at 131,072 (KV 724.59 MiB, RSS 3,535 MiB) and 262,144 (KV 1,444.59 MiB,
  RSS 4,255 MiB). Committed JSON records the same KV/capacity/cosine figures.
- `m4_speculative`: 55/60 exact; self-speculation measured slower than reference (not a speed
  feature; committed `dory2_m4_speculative.json`).

## Server API extension (improve/server-api commit 831f645, 2027-01-01)

CPU/build checks only (no GPU/model runs) on the new OpenAI-compatible routes:

- `blood check`: PASS (`ok: check`).
- `blood test src -k lfm3 -k d1 --release`: 15/15 PASS.
- `blood test server -k "LFM3" --release`: 12/12 PASS (7 existing LFM3 tests plus 5
  new `server/api_compat_tests.blood` tests covering `/v1/completions` and
  `/v1/responses` validation, non-stream/stream shapes, middleware/error shapes, and
  Dory2/reasoning flags).
- `blood test server --release` with the ignored local `models/l32-1b-q4_0.gguf`
  tokenizer fixture: 38/38 PASS.
- `blood build bcpp.main --release -o bcpp` and
  `blood build llama_blood_server.main --release -o llama-blood-server`: PASS.
- `bash tools/build_vulkan.sh`: PASS (69 kernels -> `src/kernels/vulkan/vulkan_spirv.h`).
- `python3 -m py_compile` on tracked Python files: PASS.
- `python3 tools/bullshit_scan.py --self-test`: PASS.
- `python3 tools/bullshit_scan.py . --check`: `findings=0 suppressed=49` (exit 0).
- `/v1/completions` is documented as string prompt only (array prompts return HTTP 400),
  raw tokenizer prompt without chat template; `/v1/responses` is a stateless text/tools
  subset. Streaming event names and request validation are unit-tested; no new GPU E2E
  recording was made for these routes. Existing Dory2 loop/KV/thinking and model
  outputs/weights/parity data are unchanged.
