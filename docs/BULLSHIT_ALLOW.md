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

## Repeated block summary bucket
- path: (summary)
- reason: Remaining repeated 5-line structural blocks across Blood/C/Vulkan shaders beyond the top-5 groups (34 groups, 42 distinct blocks); cannot be hidden under a single source file allowlist entry.
- owner: m0vs7n3
- expiry: 2027-06-30
- rule: repeated_block
