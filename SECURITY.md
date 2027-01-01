# Security policy

## Supported versions

| Version | Supported |
|---|:---:|
| `main` (latest commit) | yes |
| latest release tag, if any | yes |

Please reproduce findings on the latest `main` before reporting.

## Reporting a vulnerability

**Do not open a public issue for security problems.** Use GitHub's private
vulnerability reporting:

1. Open the repository's **Security** tab.
2. Click **Report a vulnerability** (GitHub Security Advisories).
3. Include affected commit/version, reproduction steps, impact and any
   suggested fix.

Reports are acknowledged on a best-effort basis; this is a volunteer project
with no bug-bounty program.

## Scope

In scope:

- Dory2 and LFM3 inference code (`src/dory2*.blood`, `src/lfm3*.blood`,
  `src/d1*.blood`), C bridges and Vulkan compute shaders
  (`src/kernels/vulkan/*.comp`);
- GGUF model header/tensor parsing and memory-mapped weight handling;
- the HTTP server (`server/`): request parsing, Host/Origin/Content-Type
  checks, SSE streaming, tool-call parsing, path handling and the optional
  on-disk KV cache (`DORY0001`/KV store);
- build/test scripts and docs that could cause unsafe default behavior.

Usually out of scope:

- model output quality, hallucinations, refusals or prompt content;
- model weights and upstream model licenses (weights are not bundled; NVIDIA
  Nemotron-Labs Dory2 and LiquidAI LFM3 terms apply to the models);
- Metal/CUDA Dory2 backends that are not hardware-verified here (see README
  limits); CPU golden bridge is a reference, not a hardened production backend;
- local denial of service from running multiple model/GPU processes or loading
  untrusted model files on a machine you do not trust.

## Security model (defaults)

- `llama-blood-server` listens on `127.0.0.1` only (default port 18091; `8080` is reserved for the local static server).
- `Host` must be `127.0.0.1:<port>` or `localhost:<port>`; other `Host` headers
  and non-allowed `Origin` headers are rejected (403). `--allow-origin` adds an
  explicit browser origin.
- `POST` requests must use `Content-Type: application/json` (415 otherwise);
  request bodies are capped at 16 MiB.
- There is no built-in authentication or TLS. Do not expose the server to an
  untrusted network; use a local reverse proxy if remote access is required.
- `--kv-cache-dir` creates cache directories mode 0700 and files mode 0600.
  Pre-existing cache directories or files with broader permissions are refused
  (fail-closed, not silently chmodded), as are symlinks and non-regular entries.
  Eviction only considers canonical lowercase-hex cache paths, and checked
  loads reject files whose size, payload header, section lengths, configuration,
  prefix position, key or BLAKE3 digest do not match the requested graph and
  prefix. Cached KV values can reveal prompts, so delete the directory to forget
  them.
- `tests/fetch_models_v2.sh` and `tests/make_models_v2.sh` run with `umask 077`,
  create temp files with `mktemp` in the destination directory and clean them on
  exit, refuse symlinked or non-regular inputs/outputs, and verify checksums
  before atomically renaming finished downloads.
- CLI inference (`bcpp`) declares no network capability; only the separate
  server binary links the HTTP/TLS packages.
