# Contributing to llama.blood-dory2

Thanks for helping improve this Dory2/LFM3 Vulkan runtime! By participating,
you agree to the security policy in [`SECURITY.md`](SECURITY.md) and to keeping
the repository free of model weights, secrets and personal paths.

## Requirements

- Linux with the pinned [Blood `0.0.22`](https://github.com/anomalyco/blood)
  compiler (`blood`), a Vulkan 1.1 loader (`libvulkan.so.1`), and
  `glslangValidator` or `glslc` (optional `spirv-val`). Optional CUDA builds
  additionally need `nvcc` and `xxd`.
- Python 3 (`stdlib` only for the core checks/unit tests). Real-model checks
  use a Dory2 GGUF (see `docs/DORY2_SPEC.md`: `Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf`,
  SHA-256 `8213078d65d599a17607644bca1a70f336d62f21f4a09152c0ccb309f787229c`)
  or LFM3/d1 GGUFs from LiquidAI. Weights are never committed.

## Build

```sh
blood pkg fetch
bash tools/build_vulkan.sh                     # .comp -> generated src/kernels/vulkan/vulkan_spirv.h
blood build bcpp.main --release -o bcpp
blood build llama_blood_server.main --release -o llama-blood-server
```

`vulkan_spirv.h`, `*.spv`, `kernels.fatbin`, `kernels_fatbin.h`, binaries,
`.blood/`, `.toolchain/`, `.tmp/`, `baseline/` and `models/` are generated/local
and must never be committed.

## Tests

Fast checks (no weights, no GPU — also run in CI on `ubuntu-24.04` x86_64):

```sh
blood check
blood test src --release                   # pure Blood unit tests (model checks skip if absent)
blood test server --release                # shared server/reply/tool tests
python3 -m py_compile $(git ls-files '*.py')
python3 tools/bullshit_scan.py --self-test
python3 tools/bullshit_scan.py . --check    # truth/hygiene/claim gate
```

Weight/GPU verification (one GPU process at a time; requires local GGUF paths):

```sh
python3 tests/check_dory2_tokenizer.py MODEL ./bcpp
python3 bench/verify_dory2_parity.py ...
python3 bench/verify_dory2_server.py
```

The C kernel/KV parity helpers (`tests/dory2_kernel_parity.c`,
`tests/dory2_kv_parity.c`) and bench scripts in `bench/` document their own
usage; they need a model/GPU and are not part of the fast CI job. Never change
parity outputs, tolerances, prompts or benchmark results to make a check pass.

## Style and conventions

- Inference code is pure Blood with thin C bridges (Vulkan primary; CPU golden
  reference; Metal/CUDA ABI-wired). Keep new code in the same style and
  namespace; no new dependencies without updating `package.lock`.
- Dory2 architecture/equations live in `docs/DORY2_SPEC.md`; keep code and spec
  in sync. Keep `README.md` concise (<=220 lines) and focused.
- Do not commit weights, binaries, generated SPIR-V/headers, logs or personal
  absolute paths. Use repo-relative paths and `LLAMA_SERVER`/`LFM3_CHAT_MODEL`
  env overrides for local tools.
- Keep docs honest: state known limits (e.g. Metal/CUDA untested, speculative
  decoding regression) and cite evidence in `bench/results/` for numeric claims.

## Pull requests

1. Branch from `main` and keep changes focused.
2. Run the fast checks above; run relevant weight/GPU checks if you touched
   Dory2/LFM3 inference, kernels, tokenizer or server behavior.
3. Make sure `git status --porcelain` is clean after builds and the scanner
   reports zero non-allowlisted findings.
4. Describe tests/evidence and limitations in the PR body. Report security
   issues privately via `SECURITY.md`, not in a public PR/issue.
