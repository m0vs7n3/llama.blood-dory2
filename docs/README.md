# Documentation

Core documentation for `llama.blood-dory2`:

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — code map, data flow, backend bridges, and large-file rationale.
- [`API.md`](API.md) — exact HTTP API subset: routes, accepted/rejected fields, sampling defaults, error codes, health schema, and flags by architecture.
- [`DORY2_SPEC.md`](DORY2_SPEC.md) — NVIDIA Nemotron-Labs Dory 2.0 4B architecture, tensor layout, and equations.
- [`KNOWN_LIMITS.md`](KNOWN_LIMITS.md) — honest gap report: oracle parity misses, LOC accounting, and backend/API limits.
- [`VERIFICATION.md`](VERIFICATION.md) — verification run log and reproduction commands.
- [`BULLSHIT_ALLOW.md`](BULLSHIT_ALLOW.md) — allowlist for `tools/bullshit_scan.py` (justified false positives and structural boilerplate only).
- [`FROZEN.sha256`](FROZEN.sha256) — SHA-256 manifest of frozen legacy test/gate inputs.

Reference data and metrics:

- [`stats/ponytail_metrics.json`](stats/ponytail_metrics.json) — machine-readable LOC, docs, and duplication metrics.
- [`upstream/`](upstream/) — upstream Dory 2.0 tokenizer, chat template, and generation config references.
- [`blood-ref/`](blood-ref/) — Blood compiler/stdlib references retained for provenance.

Archived process docs:

- [`archive/PONYTAIL_REPORT.md`](archive/PONYTAIL_REPORT.md) — code-size and duplication report.
- [`archive/PLAN.md`](archive/PLAN.md) — inherited `llama.blood` v1 implementation plan.
- [`archive/GATE0.md`](archive/GATE0.md) — inherited `llama.blood` v1 Gate 0 notes.
