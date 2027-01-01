# Architecture

This document maps the repository layout, data flow, and the rationale for files that exceed
the scanner's 1,500-line budget. The exact Dory2 equations and GGUF tensor map are in
[`DORY2_SPEC.md`](DORY2_SPEC.md).

## File map

| Area | Files | Role |
|---|---|---|
| Model/loader/CLI | `src/dory2.blood` (1,833), `src/dory2_kv.blood`, `src/dory2_agents.blood` | Dory2 GGUF metadata/tensor loading, host-side loop conditioning, virtual layer expansion, graph encode/prefill/step, KV cache modes/quantization, checkpoint export/import (`DORY0001` BLAKE3 cache), shared-prefix 1..8-agent decode (`dory2-agents`) |
| Dory2 kernels | `src/kernels/vulkan/dory2_*.comp` (12), `src/kernels/dory2.metal` (11), `src/kernels/cuda/dory2.cu` (11) | AdaLN/RMSNorm, elementwise/seam update, GDP conv/recur, grouped RMSNorm, FP16/Q8_0/Turbo3 KV store/attention, tiled Turbo3 prefill, shared-prefix multi-agent attention |
| Shared engine | `src/gguf_loader.blood`, `src/tokenizer.blood`, `src/unicode_tables.blood`, `src/enc_*.blood`, `src/graph.blood`, `src/chat*.blood`, `src/sampler.blood`, `src/demo.blood`, `src/main.blood` | GGUF + GGML tensor access, GPT-2/pixtral tokenizer, shared matmul/attention encoders, inherited Llama/LFM3/d1 paths, CLI dispatch |
| Bridges | `src/vulkan_bridge.c` (2,032), `src/cpu_bridge.c` (2,729), `src/metal_bridge.m`, `src/cuda_bridge.c`, `src/metal_bridge.h` | FFI contract (`bc_*`), Vulkan dispatch/pipeline specializations, CPU golden implementation used by parity tests, Metal/CUDA ABI-wired copies |
| Server | `server/main.blood`, `server/dory2.blood`, `server/lfm3.blood`, `server/api_*.blood`, `server/routes.blood`, `server/request.blood`, `server/reply.blood`, `server/tools.blood`, `server/kvstore.blood` | Architecture dispatch by GGUF metadata; OpenAI/Anthropic HTTP, streaming/tools, Dory2Engine requests, shared-prefix scheduling, LFM3/legacy KV store |
| Tests/bench/tools | `tests/verify_dory2.sh`, `tests/run_dory2_c_parity.sh`, `tests/compare_dory2_parity.py`, `tests/check_dory2_tokenizer.py`, `tests/dory2_{kernel,kv}_parity.c`, `bench/*dory2*.py`, `bench/results/*.json`, `tools/inspect_dory2_gguf.py` | Dory2 C parity (CPU vs Vulkan), tokenizer/oracle/server checks, committed benchmark evidence, GGUF inventory |

## Data flow

1. **Load** (`Dory2Model.open`, `src/dory2.blood`): mmap the GGUF, parse `dory2.*` metadata, resolve tensor refs, build the 52-layer physical map and `n_input`/`n_recurrent`/`n_output` segments.
2. **Conditioning** (`Dory2Graph.open_shared`): loop conditioning vectors `c[k]` depend only on `(k, n_loops)`, so all `loop_*` Q8_0 projections run once on CPU at graph open and are uploaded as a small `cond_buf`.
3. **Virtual expansion**: `n_virtual = n_input + n_recurrent * n_loops + n_output`. GDP state and conv history stay per virtual layer; in `last-loop` mode only recurrent full-attention KV slots are shared across loops.
4. **Graph encode/prefill/step** (`Dory2Graph`): embed -> input layers -> macro loop (entry norm/scale/beta/input mix, recurrent layers with conditioning, state update gate, exit gate) -> output layers -> final norm -> LM head. Prefill uses chunked tiled attention (`dory2_attn_t3_pre` for Turbo3); decode uses persistent/replayed command buffers where supported.
5. **KV formats** (`src/dory2.blood`, `src/dory2_kv.blood`): FP16 `[G, cap, D]`; Q8_0 packed int8 with per-head scale; Turbo3 `turbo3` with pinned FP16 window, sink/rolling window, FWHT-rotated cold blocks, and optional box pruning. SSD checkpoint header/digest validation uses BLAKE3 and atomic 0600 files under 0700 directories.
6. **Multi-agent** (`src/dory2_agents.blood`): prefill shared prefix once into FP16 shared KV, clone GDP/conv states into up to 8 contiguous slots, allocate private tail KV per agent, and decode all agents in one batched `r8` matmul pass with a dedicated shared-prefix/private-tail attention kernel.
7. **Server** (`server/dory2.blood`): `Dory2Engine` owns one `Dory2Graph`, schedules requests into shared-prefix generations, runs prefill chunks of 128 tokens, exposes `/health` (and `/v1/health`), `/v1/models` (and `/v1/models/{id}`), and streams OpenAI/Anthropic responses; see `docs/API.md` for the exact subset.

## Why four source files exceed the scanner LOC budget

The scanner's LOC budget is a review heuristic, not a hard correctness limit. These files are
kept as single translation units for ABI/ownership reasons and are itemized here instead of being
split across a mechanical refactor:

- **`src/cpu_bridge.c`** – Implements the complete `bc_*` device/buffer/pipeline/encoder API and CPU golden kernels for every shared and Dory2 kernel, plus argument/bounds contract checks. It mirrors the Vulkan/Metal/CUDA FFI contract as one C unit so the parity harness can compile it standalone (`tests/run_dory2_c_parity.sh`); splitting it would duplicate the internal buffer/encoder state across translation units. It is not linked into the Linux `bcpp` binary (which uses `src/vulkan_bridge.c`).
- **`src/d1.blood`** – Inherited d1-2B decision-model parser, prompt formatting, and readout code. Kept intact to avoid feature/test loss; only the dead private helper was removed.
- **`src/vulkan_bridge.c`** – Vulkan FFI plus pipeline creation/dispatch bindings for the shared and Dory2 kernels; it includes the generated `vulkan_spirv.h` and centralizes all Vulkan state in one C translation unit. Splitting would require exposing Vulkan device/queue state across files.
- **`src/dory2.blood`** – Dory2 model metadata, host conditioning, graph encoder, KV modes/quantization, state export/import, and CLI in one Blood module. Blood has no imports; keeping the Dory2 types and graph together avoids cross-module type churn and matches the single-model module pattern of `src/lfm3.blood`/`src/d1.blood`.

Other large files are inherited (`src/lfm3.blood`, `server/lfm3.blood`, shared matmul shaders) or
data/evidence (upstream metadata, `bench/results/*.json`).

## Related docs

- [`DORY2_SPEC.md`](DORY2_SPEC.md): architecture equations, layer map, KV byte math, GGUF inventory.
- [`upstream/`](upstream/): upstream Dory2 config, chat template, generation config, tokenizer config, GGUF inventory.
- [`BULLSHIT_ALLOW.md`](BULLSHIT_ALLOW.md): scanner allowlist for real false positives only.
- `docs/archive/PLAN.md`, `docs/archive/GATE0.md`, `docs/FROZEN.sha256`, `docs/blood-ref/`: inherited llama.blood v1 process notes and Blood references retained for test provenance/CI smoke tooling.
