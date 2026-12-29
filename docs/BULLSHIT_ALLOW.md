# Scanner allowlist

Only real false positives, justified large-file budgets, cross-backend ABI duplicates, and
structural template boilerplate are listed here. Each entry records a reason, owner, and
expiry. LOC justifications live in `docs/ARCHITECTURE.md` ("Why four source files exceed the
scanner LOC budget"). Fixable code duplicates are not allowlisted.

## bench/modal_cuda.py
- reason: The `opt/blood` path is an ephemeral tool location inside the remote Modal container image, not a host-local path or secret.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: absolute_path

## src/kernels/cuda/common.cuh
- reason: The flagged block is a header documentation comment describing shared CUDA kernel conventions, not commented-out executable code.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: commented_code

## src/cpu_bridge.c LOC budget
- path: src/cpu_bridge.c
- reason: Over LOC budget; single-translation-unit CPU golden bridge for shared/Dory2 kernels and `bc_*` contract checks, justified in docs/ARCHITECTURE.md.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: over_loc_budget

## src/d1.blood LOC budget
- path: src/d1.blood
- reason: Over LOC budget; inherited d1-2B decision-model parser/readout file kept intact to avoid feature/test loss, justified in docs/ARCHITECTURE.md.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: over_loc_budget

## src/dory2.blood LOC budget
- path: src/dory2.blood
- reason: Over LOC budget; single Blood module holds Dory2 loader/conditioning/graph/KV/state/CLI because Blood has no imports, justified in docs/ARCHITECTURE.md.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: over_loc_budget

## src/vulkan_bridge.c LOC budget
- path: src/vulkan_bridge.c
- reason: Over LOC budget; one C translation unit centralizes Vulkan FFI/pipeline/dispatch state and generated SPIR-V inclusion, justified in docs/ARCHITECTURE.md.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: over_loc_budget

## Cross-backend bridge ABI helpers
- path: src/metal_bridge.m
- reason: Cross-backend ABI parity: tiny `bc_*` helpers such as `bc_disk_free` are intentionally repeated in separately compiled Metal/CUDA/Vulkan bridge translation units.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: duplicate_function

## Cross-backend bridge ABI helpers (Vulkan)
- path: src/vulkan_bridge.c
- reason: Cross-backend ABI parity: tiny `bc_*` helpers such as `bc_enc_threadgroup_mem` are intentionally repeated in separately compiled Metal/CUDA/Vulkan bridge translation units.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: duplicate_function

## src/cpu_bridge.c dispatch boilerplate
- path: src/cpu_bridge.c
- reason: CPU golden bridge kernel-dispatch functions repeat short closing-brace/next-function structural blocks across the single C translation unit justified in docs/ARCHITECTURE.md.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/vulkan/add.comp
- reason: Structural 5-line block is per-unit GLSL preamble/layout/template boilerplate after include dedupe; quant/shape bodies genuinely differ.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/vulkan/attn_prefill_d64.comp
- reason: Structural 5-line block is per-unit GLSL preamble/layout/template boilerplate after include dedupe; quant/shape bodies genuinely differ.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/vulkan/mul_mm_dec_bf16_r1.comp
- reason: Structural 5-line block is per-unit GLSL preamble/layout/template boilerplate after include dedupe; quant/shape bodies genuinely differ.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/vulkan/mul_mm_dec_bf16_r16.comp
- reason: Structural 5-line block is per-unit GLSL preamble/layout/template boilerplate after include dedupe; quant/shape bodies genuinely differ.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/vulkan/d1_logits.comp
- reason: Structural 5-line block is per-unit GLSL preamble/layout/template boilerplate shared across 6 Vulkan compute shaders.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## gate1/main.blood
- reason: Short 5-line Blood test/CLI fixture setup block repeated across frozen gate1/main.blood, src/main.blood, and src/lfm3_chat_tests.blood.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## server/lfm3.blood
- reason: Short 5-line event-match/drain boilerplate repeated across server/lfm3.blood and server/lfm3_tests.blood.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## server/dory2.blood
- reason: Short 5-line Blood engine/route/config boilerplate mirroring server/engine.blood and server/lfm3.blood (separate module handlers).
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## server/kvstore.blood
- reason: Chunked BLAKE3 streaming digest loop intentionally mirrored in bcpp.dory2_buf_digest and bcpp.lfm3_kv to avoid cross-package coupling.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## server/kvstore_tests.blood
- reason: Repeated 5-line test fixture assertion setup across KV cache unit tests.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/chat_lfm3.blood
- reason: Repeated 5-line JSON object-property rendering loop across LFM3 and Dory2 XML tool-call encoders.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/d1.blood
- reason: Inherited d1-2B parser/readout module boilerplate kept intact to avoid feature/test loss.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/dory2.blood
- reason: Single-module Dory2 GGUF lookup, checkpoint load/save, and CLI boilerplate (Blood has no imports).
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/dory2_agents.blood
- reason: Short 5-line CLI flag/setup boilerplate mirroring src/lfm3.blood and src/lfm3_agents.blood.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/matmul_dec.metal
- reason: Structural 5-line Metal decode kernel threadgroup/loop preamble across quant variants.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/matmul_pre.metal
- reason: Structural 5-line Metal prefill kernel threadgroup/loop preamble across quant variants.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/vulkan/d1_attn.comp
- reason: Structural 5-line GLSL preamble/reduction boilerplate across attention and norm shaders.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/vulkan/dory2_attn_agents.comp
- reason: Structural 5-line GLSL attention buffer/index setup shared with q8/t3 attention kernels.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/vulkan/dory2_attn_q8.comp
- reason: Structural 5-line GLSL head/warp reduction boilerplate shared with turbo3 attention kernels.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/vulkan/dory2_attn_t3.comp
- reason: Structural 5-line GLSL FWHT/centroid helper declaration shared by turbo3 KV/attention kernels.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/vulkan/dory2_attn_t3_pre.comp
- reason: Structural 5-line GLSL turbo3 prefill reduction boilerplate repeated across loop stages.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/vulkan/mul_mm_dec_q4_K_r1.comp
- reason: Structural 5-line GLSL quant decode accumulator epilogue across q4_K/q6_K/q8_0 r1 kernels.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/kernels/vulkan/mul_mm_dec_q4_K_r8.comp
- reason: Structural 5-line GLSL quant decode preamble across q4_K/q6_K/q8_0 r8 kernels.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## src/vulkan_bridge.c
- reason: Command-buffer descriptor-pool/fence/command-pool teardown sequence shared by bc_cb_wait, bc_cb_drop, and bc_release.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## tests/check_chat.py
- reason: Short 5-line CLI subprocess/JSON harness boilerplate across inherited check_*.py scripts.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block

## tests/check_lfm3_chat_oracle.py
- reason: Short 5-line LFM3 oracle runner boilerplate across check_lfm3_*.py scripts.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block
