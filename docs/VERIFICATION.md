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

## Integration and security hardening (improve/integration commits ca85085 + 9d43840, 2027-01-01)

CPU/build checks only (no GPU/model runs) after merging `improve/server-api` (33ee674)
and `improve/security-hardening` (ec4456f) and switching the Dory2 server to the checked
cache loader:

- `blood check`: PASS (`ok: check`).
- `bash tools/build_vulkan.sh`: PASS (69 kernels -> `src/kernels/vulkan/vulkan_spirv.h`).
- `blood test src -k lfm3 -k d1 --release`: 15/15 PASS.
- `blood test src -k dory2_kv --release`: 5/5 PASS (cache path, permissions, symlink,
  header, config, position, length and digest rejection tests in `src/dory2_kv_tests.blood`).
- `blood test server -k "LFM3" --release`: 12/12 PASS (7 existing LFM3 tests plus 5
  `server/api_compat_tests.blood` tests for `/v1/completions` and `/v1/responses`).
- `blood test server --release`: not rerun in this integration pass because the ignored
  local `models/l32-1b-q4_0.gguf` tokenizer fixture is absent; the prior fixture-backed
  run on `improve/server-api` passed 38/38.
- `blood build bcpp.main --release` and `blood build llama_blood_server.main --release`: PASS.
- `python3 -m py_compile` on tracked Python files: PASS.
- `bash -n` on every tracked shell script (including the hardened
  `tests/fetch_models_v2.sh`, `tests/make_models_v2.sh`, and `tests/verify_dory2.sh`): PASS.
  The v2 model helper scripts were not executed here (they download ~8.5 GB or require the
  external `llama-quantize` binary); their temp-file/symlink guards are covered by review
  and syntax checks only.
- `python3 tools/bullshit_scan.py --self-test`: PASS (`self-test OK (22 fixture findings)`).
- `python3 tools/bullshit_scan.py . --check`: `findings=0 suppressed=49` (exit 0).
- Server cache change: `server/dory2.blood` now calls
  `dory2_cache_load_checked(en.cache_dir, key, en.gr.cache_spec(), (plen - 1).to_u32())`
  instead of the legacy shape-unaware loader; `src/dory2.blood` and `src/dory2_agents.blood`
  already use the checked loader. Existing Dory2 loop/KV/model results are unchanged.
- Vulkan regression fix (9d43840): restored descriptor-range clamping to
  `min(avail, maxStorageBufferRange)` and relaxed the host-mmap import `map_len` check so
  2.776 GB Dory2 GGUF files load on devices with 2 GiB `maxStorageBufferRange` (Apple M5);
  alignment, size-overflow, and memory-requirement checks remain. No shader changes.
  Documented GPU regression check (run when a GPU and >=4 GiB free memory are available,
  serialized with `flock`):
  `flock "$GPU_LOCK" ./bcpp dory2 "$DORY2_MODEL" --prompt "Compute 347 * 28 step by step." -n 16 --loops 1 --kv-mode last-loop --kv-quant fp16 --ctx 2048 --json`
  (with `DORY2_MODEL` pointing at the Q4_K_M GGUF).
  The real model load was not run in this pass because `free -m` available memory was
  below the 4 GiB threshold; the Blood build and unit tests above passed.

## UX/DX improvements (improve/ux commits 6177255, cfe7ba2, 1e9e380, 2027-01-01)

CPU/build checks only (no GPU/model runs; existing Dory2 outputs, parity, weights, prompts
and benchmark evidence were not modified):

- `blood check`: PASS (`ok: check`).
- `bash tools/build_vulkan.sh`: PASS (69 kernels -> `src/kernels/vulkan/vulkan_spirv.h`).
- `blood test src -k lfm3 -k d1 --release`: 15/15 PASS.
- `blood test src -k CLI --release`: 5/5 PASS (new `src/cli_tests.blood`: usage text,
  argv-aware help detection, pre-GPU dory2 flag/model validation, dory2-agents validation).
- `blood test src -k dory2_kv --release`: 5/5 PASS.
- `blood test server -k "LFM3" --release`: 24/24 PASS (12 existing LFM3/compat tests plus
  12 new tests in `server/ux_tests.blood`: server flag parsing/defaults, architecture flag
  rejection, superset health schema, model objects and path-selected error envelopes,
  unsupported OpenAI/Anthropic fields and tool choices, invalid-JSON/context error codes,
  usage text, help/version detection, and count_tokens error shape).
- `blood test server --release` without model weights: 44/50 pass; the 6 failures are the
  fixture-dependent tests that need the ignored local `models/l32-1b-q4_0.gguf` tokenizer
  fixture (not rerun with a fixture in this pass).
- `blood build bcpp.main --release -o bcpp` and
  `blood build llama_blood_server.main --release -o llama-blood-server`: PASS.
- `bash tests/check_cli_usage.sh`: PASS (see below).
- `python3 -m py_compile` on tracked Python files: PASS; `bash -n` on tracked shell scripts:
  PASS.
- `python3 tools/bullshit_scan.py --self-test`: PASS (22 fixture findings).
- `python3 tools/bullshit_scan.py . --check`: `findings=0 suppressed=47` (exit 0).

Observed CLI/server behavior (offline, no GPU):

- `./bcpp --help`, `./bcpp help`, `./bcpp` (no args), and every `bcpp COMMAND --help`
  print usage to stdout with exit 0 and empty stderr; usage names the invoked `bcpp`
  program and lists `selfcheck`, `info`, `tokenize`, `generate`, `agents`, `lfm3`,
  `lfm3-agents`, `dory2`, `dory2-agents`, `d1`, and their flags (including `--no-persist`).
- `./bcpp --version` prints `bcpp 0.1.0` to stdout exit 0; `./llama-blood-server --version`
  prints `llama-blood-server 0.1.0` exit 0.
- Invalid usage exits 2 on stderr with no stdout and no GPU/model work: for example
  `bcpp dory2 MODEL --prompt x -n 8 --kv-mode bogus` reports the kv-mode error before
  opening the model; missing prompt/file, `--loops 9`, invalid kv-quant, unknown flags,
  and `bcpp nope` are similarly rejected. `bcpp dory2 --help` and
  `bcpp dory2 MODEL --help` print Dory2 usage on stdout exit 0.
- `llama-blood-server --help`/`help`/no-arg print server usage to stdout exit 0 with
  default port 18091 and all common/generic/LFM3/Dory2 flags; unknown/mismatched options
  exit 2 before GPU work.
- `bash tests/check_lfm3_smoke.sh ./bcpp` now exits 2 with a clear MODEL-is-a-GGUF error
  instead of treating the binary as a model; correct form is
  `BCPP=./bcpp bash tests/check_lfm3_smoke.sh [MODEL]`.

Metrics after these changes (`c950623`, scanner excluded unless noted): product source
**41,582 LOC** (233 files), 5,978 LOC saved (12.57 percent), **1,156 LOC above** the
40,426 target; including the 593-LOC scanner: **42,175 LOC** (234 files), 5,385 saved
(11.32 percent), **1,749 LOC above** the target. README is 146 lines; Markdown total
3,328 lines. No outputs, parity data, prompts, weights, or result JSONs were altered.

## Request structural limits (improve/request-limits commit 3a02b8c, 2027-01-01)

CPU-only, offline verification (no GPU/model runs; shaders, Vulkan, model outputs,
weights, parity data, prompts, and benchmark JSON were not modified):

- `blood check`: PASS (`ok: check`).
- `bash tools/build_vulkan.sh`: PASS (69 kernels -> `src/kernels/vulkan/vulkan_spirv.h`).
- `blood test src -k lfm3 -k d1 --release`: 15/15 PASS.
- `blood test src -k CLI --release`: 5/5 PASS.
- `blood test src -k dory2_kv --release`: 5/5 PASS.
- `blood test server -k "LFM3" --release`: 30/30 PASS (24 baseline plus 6 new
  `server/ux_tests.blood` tests covering stop-string length/count, message/input counts
  and instructions, content part counts, tool counts/names/descriptions, per-tool and
  total tool JSON size, tool call counts, and argument JSON boundaries on chat,
  completions, responses, and messages parsers; `count_tokens` shares `anthropic_ask`).
- `blood test server --release` without model weights: 50/56 pass; the 6 failures are the
  same fixture-dependent tests that need the ignored local `models/l32-1b-q4_0.gguf`
  tokenizer fixture and were not rerun with a fixture.
- `blood build bcpp.main --release -o bcpp` and
  `blood build llama_blood_server.main --release -o llama-blood-server`: PASS.
- `BCPP=./bcpp SERVER_BIN=./llama-blood-server bash tests/check_cli_usage.sh`: PASS.
- `python3 -m py_compile` on tracked Python files (44 files): PASS; `bash -n` on tracked
  shell scripts (12 files): PASS.
- `python3 tools/bullshit_scan.py --self-test`: PASS (`self-test OK (22 fixture findings)`).
- `python3 tools/bullshit_scan.py . --check`: `findings=0 suppressed=47` (exit 0).
- Limits documented in `docs/API.md` and `README.md`; violations return 400 validation
  errors with stable messages and the existing OpenAI/Anthropic envelopes (`code:null`
  on OpenAI routes). The implementation added 290 net product source LOC (now 41,872 LOC
  in 233 files, 5,688 saved / 11.96 percent, 1,446 above the 40,426 target; scanner
  inclusive 42,465 LOC in 234 files, 5,095 saved / 10.71 percent, 2,039 above target);
  README is 146 lines; Markdown total 3,394 lines.
