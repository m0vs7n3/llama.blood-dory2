# Code-size and duplication report — llama.blood-dory2

## Provenance and method

- Scope: git-tracked hand-written source and documentation in this repository.
  W0 reference commit `4415d66`; final source-polish commit `5034db6` (later
  docs/CI-only commits do not change source counts).
- LOC definition: physical lines in git-tracked `.blood`, `.c`, `.h`, `.cpp`,
  `.hpp`, `.m`, `.mm`, `.metal`, `.cu`, `.cuh`, `.comp`, `.inc`, `.glsl`, `.py`,
  `.sh` files plus `Makefile` and `CMakeLists.txt`, excluding generated,
  vendored, asset, result and model trees/files (`src/unicode_tables.blood`,
  `src/vulkan/vulkan.h`, `docs/blood-ref/`, `docs/upstream/`, `bench/results/`,
  `tests/expected/`, `tests/prompts/`, `models/`, `build/`, `.blood/`).
- Scanner scope: the mandated truth/hygiene gate `tools/bullshit_scan.py`
  (601 LOC, 1 file) is counted separately. The primary table below is
  product/tooling source at the source-polish commit excluding that audit tool;
  the scanner-inclusive row shows the complete final tree for transparency.
- Duplicate/dead/documentation scan: git-tracked files at the same commits. Its
  code LOC metric excludes `.inc` templates while the canonical count includes
  them (this repository has 905 `.inc` LOC); duplicate block counts cover the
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

- Kernel-slimmer shader LOC reductions are pending in a separate worktree; they are not
  included in these counts and no pending numbers are claimed here.

## Result (W0 -> final)

| Metric | W0 | Final |
|---|---:|---:|
| Hand-written LOC | 47,560 LOC | 40,354 LOC |
| Hand-written LOC incl. scanner (223 files, final tree) | 47,560 LOC | 40,955 LOC (13.89% saved — misses -15% target by 529 LOC) |
| Source files | 199 | 222 |
| README lines | 220 lines | 135 lines |
| All Markdown lines | 2,225 lines | 2,726 lines |
| Duplicate function groups / raw repeated-body lines | 70 / 3,124 | 32 / 164 |
| Repeated 5-line windows / upper duplicate lines | 877 / 37,260 | 202 / 4,085 |
| Dead private symbols | 2 | 0 |
| Documentation duplicate lines / paragraphs | 1 / 0 | 2 / 0 |
| Comment/LOC ratio | 3.4 percent | 4.1 percent |

Saved 7,206 LOC (15.15% of baseline), 72 LOC below the target. Status:
**PASS** under the product-source scope (narrow 72-LOC margin). Including the
mandated 601-LOC audit scanner, the final tree is 40,955 LOC (13.89% saved),
529 LOC above the target — **the 15 percent target is missed when the scanner
is counted**.

Verification evidence retained: 15/15 Blood unit tests (`lfm3`/`d1`), 7/7 LFM3
server tests, 56/60 oracle prompts exact, 32/32 agent parity tokens exact, 6/6
generated-code assertions, and 12/12 tokenizer cases (see `docs/VERIFICATION.md`
and `README.md`).

## Largest final files (W0 -> final)

- `src/cpu_bridge.c`: 2,729 -> 2,729 LOC — complete `bc_*` CPU golden bridge for
  shared and Dory2 kernels, kept as one standalone translation unit for the C
  parity harness.
- `src/d1.blood`: 2,356 -> 2,347 LOC — inherited d1-2B parser/readouts, kept
  intact to avoid feature or fixture loss.
- `src/vulkan_bridge.c`: 2,013 -> 2,013 LOC — Vulkan FFI/pipeline/dispatch state
  and generated SPIR-V inclusion in one translation unit.
- `src/dory2.blood`: 1,755 -> 1,755 LOC — single Blood module for Dory2 loader,
  conditioning, graph, KV, checkpoint cache and CLI (Blood has no imports).
- `src/lfm3.blood`: 1,323 -> 1,313 LOC — retained LFM3 graph/template path.

The four files over the 1,500-line review threshold are justified in
`docs/ARCHITECTURE.md`; the scanner allowlist records structural exceptions.

## Accepted changes and rejected cuts

- Accepted: removed the tracked upstream demo GIF and non-source upstream API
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
