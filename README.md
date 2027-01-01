# llama.blood-dory2

Native LLM inference in [Blood 0.0.22](https://github.com/anomalyco/blood) with Vulkan compute (plus CPU, experimental Metal/CUDA bridges), focused on **NVIDIA Nemotron-Labs Dory 2.0 4B**. The repo also retains the inherited llama.blood LFM3-1.7B/Cyber and d1-2B paths.

- Model: `Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf` (Dory2 hybrid stack: Gated DeltaProduct batch layers, NoPE GQA full-attention layers, squared-ReLU MLPs, elastic recurrent loops).
- GGUF weights are **not bundled**. Obtain the Q4_K_M file from `netprojects/Nemotron-Labs-Dory2.0-4B-GGUF` (see `docs/DORY2_SPEC.md` and `THIRD_PARTY.md` for provenance, SHA-256, and model license terms).
- Architecture and exact tensor equations: [`docs/DORY2_SPEC.md`](docs/DORY2_SPEC.md). Code map, data flow, and large-file rationale: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Dory2 features

- Elastic loops `1..4` (`--loops`), with `per-loop` or `last-loop` recurrent KV cache mode (`--kv-mode`). Only the full-attention KV of recurrent layers is shared in `last-loop`; GDP states and conv histories stay per virtual layer.
- KV cache quantization: `fp16`, `q8_0`, and TurboQuant `turbo3` (`--kv-quant`), plus opt-in `--kv-box-prune` for Turbo3.
- Shared-prefix multi-agent decode: `bcpp dory2-agents` serves up to 8 agents with the shared prefix read once per decode step and private FP16 tail KV per agent.
- BLAKE3-addressed SSD prefix cache (`DORY0001`) via `--kv-cache-dir`, with corruption detection and self-healing (`src/dory2_kv.blood`).
- HTTP server on `127.0.0.1` with OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) routes, streaming, tools, ChatML prompt template, and an SSD prefix cache.
- GPT-2 tokenizer with `pixtral` pre-tokenization (Dory2), sampling/chat inherited from the shared engine.

## Verified results

These numbers come from the committed JSON files under `bench/results/`; they are not universal guarantees. See the JSON for the exact commands, prompts, context sizes, and hardware. They were recorded on the Linux Vulkan machine; a different GPU, driver, or thermal state can change timings.

| Metric | Result | Evidence |
|---|---|---|
| Decode, loops=1, FP16 KV, persistent command buffer | **44.65 tok/s** | `bench/results/dory2_m4_ab.json` |
| Decode, loops=4, FP16 KV, persistent command buffer | **19.85 tok/s** | `bench/results/dory2_m4_ab.json` |
| Peak RSS across the A/B runs | **2,923–2,964 MiB** | `bench/results/dory2_m4_ab.json` |
| 8 agents, shared 1,745-token prefix, loops=1, last-loop | **41.44 tok/s aggregate** | `bench/results/dory2_m4_agents.json` |
| 1-agent / 4-agent agent parity vs single `dory2` | **32/32 tokens exact** | `bench/results/dory2_m4_agents.json` |
| Oracle greedy parity across 5 loop/KV-mode configs | **56/60 prompts exact**; 97.21% token match | `bench/results/dory2_m2_parity.json`, `docs/VERIFICATION.md` |
| Per-config oracle parity | k1 last-loop 11/12; k2 per-loop 12/12 (100.0% token match); k2 last-loop 11/12; k4 per-loop 11/12; k4 last-loop 11/12 (93.46% token match) | `bench/results/dory2_m2_parity.json`, `docs/VERIFICATION.md` |
| Turbo3 KV vs FP16 logits (niah_2k, loops=4) | cosine similarity **0.992788**; top-1 and token match 7/7 | `bench/results/dory2_m3_kv_ablation.json` |
| Q8_0 KV vs FP16 logits | cosine similarity **0.99995** | `bench/results/dory2_m3_kv_ablation.json` |
| Long-context retrieval | needles found at 131,072 and 262,144 context capacity proofs; Turbo3 KV 724.59 MiB at 131,072 and 1,444.59 MiB at 262,144 | `bench/results/dory2_m3_kv_ablation.json` |
| SSD cache | cold prefill 22,512.156 ms vs warm 64.621 ms, exact; corrupted cache heals exact; modes `0700`/`0600` | `bench/results/dory2_m3_kv_ablation.json` |
| Server E2E | OpenAI/Anthropic responses, executable Python output, repeat-prompt prefix cache hit | `bench/results/dory2_server_e2e.json` |

Notes on parity: mismatches are short-prefix single-token differences near ties; they are retained in the JSON rather than hidden. k4 modes are not bit-exact. The experimental self-speculative flags (`--spec-*`) measured slower than baseline in `bench/results/dory2_m4_speculative.json` and should not be treated as a speed feature.

## Build

Requirements: Linux, Blood `0.0.22` on `PATH`, a C compiler, Python 3 for tests, Vulkan loader/headers, and `glslangValidator` or `glslc` (with optional `spirv-val`). Metal requires macOS; CUDA kernels are ABI-wired but hardware verification was only done on Vulkan plus the CPU golden bridge (see `docs/ARCHITECTURE.md`).

```sh
export PATH="$HOME/.blood/bin:$PATH"   # or point at your Blood 0.0.22 toolchain
blood pkg fetch                        # fresh clone only
bash tools/build_vulkan.sh             # compiles src/kernels/vulkan/*.comp -> generated header (ignored)
blood check
blood build bcpp.main --release -o bcpp
blood build llama_blood_server.main --release -o llama-blood-server
```

Put the Dory2 GGUF at `models/Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf` (or pass its path). The CLI and server binaries are ignored build outputs.

## CLI usage

```sh
# Inspect the GGUF header/tensors (read-only, no GPU needed)
python3 tools/inspect_dory2_gguf.py models/Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf | head -40

# Single-user greedy generation (JSON output for scripts)
./bcpp dory2 models/Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf \
  --prompt "Compute 347 * 28 step by step." -n 64 \
  --loops 4 --kv-mode last-loop --kv-quant fp16 --ctx 2048 --json

# Chat template, SSD prefix cache, and Turbo3 KV
./bcpp dory2 models/Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf \
  --chat --no-think --prompt "Name three rivers." -n 128 \
  --loops 4 --kv-mode last-loop --kv-quant turbo3 \
  --cache-dir .tmp/dory2-cache --ctx 8192 --json

# Up to 8 agents sharing one prefix
./bcpp dory2-agents models/Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf \
  --prefix tests/prompts/shared_3072.txt \
  --suffixes tests/prompts/suffixes.json \
  -n 64 --loops 4 --kv-mode last-loop --ctx 4096 --tail 512 --json
```

`bcpp dory2` flags: `--loops 1..4`, `--kv-mode per-loop|last-loop`, `--kv-quant fp16|q8_0|turbo3`, `--kv-box-prune`, `--ctx N`, `--cache-dir`, `--cache-limit`, `--cache-reserve`, `--dump-logits`, `--chat`, `--system`, `--no-think`, `--ignore-eos`, `--json`. `dory2-agents` currently uses FP16 shared KV and 1..8 agents.

## Server usage

```sh
./llama-blood-server models/Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf \
  --port 18091 --ctx 8192 --loops 4 --kv-mode last-loop \
  --kv-quant turbo3 --kv-cache-dir .tmp/dory2-cache
```

The server listens on `127.0.0.1` and dispatches by GGUF architecture (`dory2` uses `server/dory2.blood`; LFM3 uses the inherited path). Routes are `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/completions`, and `/v1/responses` (POST routes also have OPTIONS preflight). All generation routes use the same scheduler, KV/prefix cache, SSE streaming, and Dory2/LFM3 engines; the Dory2 loop/KV flags are unchanged. Use `--kv-box-prune` to enable Turbo3 box pruning, `--kv-cache-dir`/`--kv-cache-size` for the SSD prefix cache, and `--allow-origin` for browser clients.

### OpenAI compatibility subset

- `POST /v1/completions` accepts `{model, prompt (string), max_tokens, temperature, top_p, stop, seed, stream, stream_options}`. `prompt` is tokenized as raw text with the model tokenizer (no chat template; use `/v1/chat/completions` for chat). Array prompts are rejected with HTTP 400 `prompt must be a string; array prompts are not supported`. Non-stream replies use `object: "text_completion"` with `choices[0].text`, `finish_reason`, and `usage`; streams send `text_completion` chunks, an optional `usage` chunk when `stream_options.include_usage` is true, then `[DONE]`. Only visible text is returned in `text`; reasoning is not exposed there.
- `POST /v1/responses` accepts the subset `{model, input (string or list of message objects), instructions, max_output_tokens/max_tokens, temperature, top_p, stream, tools}`. Input message roles are `system`/`developer`/`user`/`assistant` with string or text-part content (`text`, `input_text`, `output_text`); `instructions` becomes a system message. Function tools are converted to the chat tool prompt; other tool types are rejected with HTTP 400. Non-stream replies use `object: "response"` with an assistant message output item (`output[0].content[0].type == "output_text"`) and usage; tool calls appear as `function_call` output items. Streaming emits `response.created`, `response.in_progress`, `response.output_item.added`, `response.content_part.added`, `response.output_text.delta`, `response.output_text.done`, `response.content_part.done`, `response.output_item.done`, and `response.completed` (plus `response.function_call_arguments.delta`/`done` for tool calls). Reasoning/thinking content is not included in Responses output text.
- Both routes return the existing OpenAI error shape `{"error":{"message","type","param","code"}}` with HTTP 400 for bad requests, and share Host/Origin/Content-Type checks with the existing routes. They are covered by CPU unit tests (`server/api_compat_tests.blood`), not by a new GPU E2E recording.

## Tests and benchmarks

Fast checks:

```sh
blood check
blood test src -k lfm3 -k d1 -k dory2_kv --release
blood test server -k "LFM3" --release
bash tests/check_lfm3_smoke.sh ./bcpp [MODEL]
bash tests/run_dory2_c_parity.sh     # CPU golden vs Vulkan dumps; needs bash tools/build_vulkan.sh
```

Dory2 runner (stages: `check`, `inspect`, `tokenizer`, `c-parity`, `parity`, `server`, `kv`, `m4`, `oracle`, `baseline`, `lfm3-smoke`, `lfm3-bench`, `all`):

```sh
bash tests/verify_dory2.sh check
bash tests/verify_dory2.sh c-parity
bash tests/verify_dory2.sh tokenizer   # needs llama-tokenize + Dory2 model
bash tests/verify_dory2.sh parity      # oracle token parity vs bench/results/dory2_oracle.json
bash tests/verify_dory2.sh server      # live server E2E on port 18091
```

Standalone scripts are repo-relative and accept environment overrides (`DORY2_MODEL`, `BCPP`, `SERVER_BIN`, `LLAMA_SERVER`, `LLAMA_TOKENIZE`, `GPU_LOCK`):
- `tests/check_dory2_tokenizer.py` (tokenizer parity, 12 of 12 cases must match `llama-tokenize`).
- `tests/dory2_kernel_parity.c` + `tests/dory2_kv_parity.c` + `tests/compare_dory2_parity.py` (C parity harness; built/run by `tests/run_dory2_c_parity.sh`, thresholds float 1e-4, FP16 KV 1e-3, Q8 1e-5, Turbo3 5e-4).
- `bench/verify_dory2_parity.py`, `bench/eval_dory2_kv.py`, `bench/eval_dory2_m4.py`, `bench/verify_dory2_server.py`, `bench/bench_baseline.py`, `bench/record_dory2_oracle.py` (Dory2 parity/benchmarks; they rewrite their result JSONs in place).
- `bench/bench_lfm3.py` (inherited LFM3 benchmark), `tests/verify.sh`/`tests/verify_v2.sh` (inherited Llama/Qwen stages; these need external weights and llama.cpp binaries not bundled here), `bench/modal_cuda.py` (optional Modal CUDA checks).
- `tools/inspect_dory2_gguf.py` (GGUF header/tensor inventory), `src/cpu_bridge.c` (CPU golden bridge used by the parity harness).

GPU runs must be serialized: wrap model/GPU commands in `flock` against a shared lock file (`GPU_LOCK` defaults to `/tmp/lfm3-gpu.lock`; set it to your shared lock path). Never run two GPU processes at once.

## Limits and caveats

- Only the Dory2 Q4_K_M GGUF is validated; other quantizations are untested. Weights and upstream llama.cpp binaries are not included.
- The `dory2` path is validated on Vulkan; CPU bridge is for kernel parity. Metal/CUDA Dory2 kernels are wired in the bridges but lack hardware verification in the committed evidence.
- Greedy oracle parity is high but not universal (see table above); do not assume bit-exact output for all prompts.
- Turbo3 KV is lossy (cosine similarity 0.992788 vs FP16 in the committed test) and opt-in; use FP16 or `q8_0` when accuracy matters.
- Self-speculative decoding is present for experiments but measured slower than the baseline in `bench/results/dory2_m4_speculative.json`.
- Server and CLI run one model per process; the server has no TLS/auth layer and binds localhost only. `/v1/completions` does not support array prompts, echo/logprobs, or chat-template formatting; `/v1/responses` is a stateless text/tools subset (no stored responses, `previous_response_id`, built-in tools, vision/audio, or surfaced reasoning items).

## Docs, license, credits

- Documentation index: [`docs/README.md`](docs/README.md) ([`ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`DORY2_SPEC.md`](docs/DORY2_SPEC.md), [`KNOWN_LIMITS.md`](docs/KNOWN_LIMITS.md), [`VERIFICATION.md`](docs/VERIFICATION.md), [`BULLSHIT_ALLOW.md`](docs/BULLSHIT_ALLOW.md), [`upstream/`](docs/upstream/), [`archive/`](docs/archive/)).
- Code license: MIT (`LICENSE`), copyright Hemant, extending upstream `llama.blood`. Third-party notices, the NVIDIA Nemotron-Labs Dory 2.0 model attribution/weights-not-included notice, and the LiquidAI LFM Open License for retained LFM3/d1 code: [`THIRD_PARTY.md`](THIRD_PARTY.md) and [`LFM_OPEN_LICENSE.txt`](LFM_OPEN_LICENSE.txt).
- Credit: NVIDIA Nemotron-Labs Dory 2.0 model and specification; neon for the Dory2 implementation/kernels; the blood-metal bridge design (MIT); LiquidAI for LFM3/d1 model definitions; `shan18/llama.cpp` PR #32766 Dory2 reference baseline used for oracle recordings.
