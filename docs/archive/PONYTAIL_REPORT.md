# Code-size and duplication report — llama.blood-dory2

## Provenance and method

- Scope: git-tracked hand-written source and documentation in this repository.
  W0 reference commit `4415d66`; final source commit `9d43840` on branch
  `improve/integration` (includes the `/v1/completions` and `/v1/responses` routes, cache
  path/permission/symlink/state validation with tests, hardened model helper scripts, the
  server's switch to the checked cache loader, and the Vulkan descriptor-range/host-mmap
  regression fix; this docs commit does not change source counts).
- LOC definition: physical lines in git-tracked `.blood`, `.c`, `.h`, `.cpp`,
  `.hpp`, `.m`, `.mm`, `.metal`, `.cu`, `.cuh`, `.comp`, `.inc`, `.glsl`, `.py`,
  `.sh` files plus `Makefile` and `CMakeLists.txt`, excluding generated,
  vendored, asset, result and model trees/files (`src/unicode_tables.blood`,
  `src/vulkan/vulkan.h`, `docs/blood-ref/`, `docs/upstream/`, `bench/results/`,
  `tests/expected/`, `tests/prompts/`, `models/`, `build/`, `.blood/`).
- Scanner scope: the mandated truth/hygiene gate `tools/bullshit_scan.py`
  (593 LOC, 1 file) is counted separately. The primary table below is
  product/tooling source excluding that audit tool; the scanner-inclusive row
  shows the complete final tree for transparency.
- Duplicate/dead/documentation scan: git-tracked files at the same commits. Its
  code LOC metric excludes `.inc` templates while the canonical count includes
  them (this repository has 1,323 `.inc` LOC); duplicate block counts cover the
  same hand-written blocks.
- W0 baseline and reduction target: 47,560 LOC; a 15 percent reduction target
  is 40,426 LOC.
- Numeric metrics are recorded in `docs/stats/ponytail_metrics.json`.
- Exact counting command (run from the repo root; it prints `(files, LOC)` for product source
  excluding the scanner and for the full tree including it):

```python
python3 - <<'PY'
import os, subprocess
files = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
exts = {".blood", ".c", ".h", ".cpp", ".hpp", ".m", ".mm", ".metal", ".cu", ".cuh",
        ".comp", ".inc", ".glsl", ".py", ".sh"}
exclude_prefixes = ("docs/blood-ref/", "docs/upstream/", "bench/results/", "tests/expected/",
                    "tests/prompts/", "models/", "build/", ".blood/")
exclude_files = {"src/unicode_tables.blood", "src/vulkan/vulkan.h"}
scanner = "tools/bullshit_scan.py"
def total(skip_scanner):
    keep = [f for f in files if not f.startswith(exclude_prefixes) and f not in exclude_files
            and not (skip_scanner and f == scanner)
            and (os.path.splitext(f)[1] in exts or f in ("Makefile", "CMakeLists.txt"))]
    return len(keep), sum(sum(1 for _ in open(f, encoding="utf-8", errors="ignore")) for f in keep)
print("product", total(True), "including_scanner", total(False))
PY
```

## Result (W0 -> final)

| Metric | W0 | Final |
|---|---:|---:|
| Hand-written LOC | 47,560 LOC | 41,065 LOC |
| Hand-written LOC incl. scanner (231 files, final tree) | 47,560 LOC | 41,658 LOC (12.41% saved — 1,232 LOC above -15% target) |
| Source files | 199 | 230 |
| README lines | 220 lines | 140 lines |
| All Markdown lines | 2,225 lines | 2,982 lines |
| Duplicate function groups / raw repeated-body lines | 70 / 3,124 | 32 / 164 |
| Repeated 5-line windows / upper duplicate lines | 877 / 37,260 | 202 / 4,085 |
| Dead private symbols | 2 | 0 |
| Documentation duplicate lines / paragraphs | 1 / 0 | 2 / 0 |
| Comment/LOC ratio | 3.4 percent | 4.1 percent |

Saved 6,495 LOC (13.66% of baseline), 639 LOC above the target. Status:
**MISS** under the product-source scope (623 LOC added by the server API extension and
618 LOC by the cache/script security hardening, checked server loader, and Vulkan fixes
moved it from below target to 639 LOC above it). Including the mandated 593-LOC audit
scanner, the final tree is 41,658 LOC (12.41% saved), 1,232 LOC above the target —
**misses -15% in both scopes**; no tests or features were trimmed to hide the gap.

Verification evidence retained: 2/2 Dory2 chat/sampling unit tests, 15/15 LFM3/d1
Blood unit tests from the fast filter, 5/5 Dory2 KV cache unit tests, 12/12 filtered
server tests (including the new OpenAI compatibility tests), 38/38 full server tests
when the test fixture model is present (not rerun in the final weightless integration
pass because the fixture is absent), 56/60 oracle prompts exact, 32/32 agent parity
tokens exact, 6/6 generated-code assertions, and 12/12 tokenizer cases (see
`docs/VERIFICATION.md` and `README.md`).

## Largest final files (W0 -> final)

- `src/cpu_bridge.c`: 2,729 -> 2,729 LOC — complete `bc_*` CPU golden bridge for
  shared and Dory2 kernels, kept as one standalone translation unit for the C
  parity harness.
- `src/d1.blood`: 2,356 -> 2,347 LOC — inherited d1-2B parser/readouts, kept
  intact to avoid feature or fixture loss.
- `src/vulkan_bridge.c`: 2,013 -> 2,032 LOC — Vulkan FFI/pipeline/dispatch state
  and generated SPIR-V inclusion in one translation unit.
- `src/dory2.blood`: 1,755 -> 1,796 LOC — single Blood module for Dory2 loader,
  conditioning, graph, KV, checkpoint cache and CLI (Blood has no imports).
- `src/lfm3.blood`: 1,323 -> 1,313 LOC — retained LFM3 graph/template path.

The four files over the 1,500-line review threshold are justified in
`docs/ARCHITECTURE.md`; the scanner allowlist records structural exceptions.

## Accepted changes and rejected cuts

- Accepted: added the OpenAI `/v1/completions` and `/v1/responses` compatibility
  routes with honest subset limits and CPU tests (623 net product LOC), plus Dory2 cache
  path/permission/symlink/state validation with CPU tests and hardened model helper scripts
  plus the Vulkan descriptor-range/host-mmap fix (618 net product LOC); both extensions move
  further above the -15% LOC target; removed
  the tracked upstream demo GIF and non-source upstream API
  dumps; scrubbed local paths from scripts/results; rewrote README for Dory2;
  added architecture/verification/allowlist/known-limits docs and Dory2 parity
  runner/tests; shared Python helpers (including HTTP/env/report helpers via
  `tests/lfm3_common.py`), Vulkan include/helper templates and Dory2 helper code;
  removed dead helpers.
- Rejected: deleting Dory2 or retained LFM3/d1 modules or tests; merging
  `dory2_attn_t3` with `dory2_attn_t3_pre` (different algorithms, ABI only);
  deleting frozen legacy verify/gate tests; publishing snapshot history or
  assets; excluding `.inc` templates from canonical LOC; trimming parity runners
  or tests just to widen the margin.
- No test or feature loss was accepted for line-count savings.
