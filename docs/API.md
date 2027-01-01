# HTTP API reference (llama-blood-server)

`llama-blood-server MODEL [OPTIONS]` serves one GGUF model on `127.0.0.1` with an
OpenAI-compatible chat/completions/responses subset and an Anthropic-compatible
messages subset. This document is the exact surface implemented and covered by `server/ux_tests.blood` / `docs/VERIFICATION.md`; anything not listed
as accepted is either rejected with HTTP 400 or ignored as an unknown field (the
known-but-unsupported fields are rejected). Run `llama-blood-server --help` for all
flags and `docs/VERIFICATION.md` for the test evidence.

## Startup, scope, and security

- Default port: `18091` (`--port N`; `0` picks a free port). The old `8080` default
  was changed because `8080` is reserved for the local static server; `--port 8080`
  still works if explicitly passed and free. The bind address is always `127.0.0.1`.
- No TLS and no authentication layer. Do not expose the port to untrusted networks.
- Request gates (`server/routes.blood`): the `Host` header must be
  `127.0.0.1:<port>` or `localhost:<port>` (case-insensitive) or the reply is 403;
  an `Origin` header must match an `--allow-origin URL` value (repeatable) or the
  reply is 403; `POST` requires `Content-Type: application/json` (parameters
  allowed) or the reply is 415. Request bodies larger than 16,777,216 bytes are
  refused by the HTTP layer.
- CORS headers (`Access-Control-Allow-Origin`, `Vary: Origin`) are echoed only for
  an allowed origin. `OPTIONS` preflight is registered for `/v1/models`,
  `/v1/chat/completions`, `/v1/messages`, `/v1/messages/count_tokens`,
  `/v1/completions`, and `/v1/responses`.
- The server dispatches by GGUF `general.architecture`: `lfm3` uses the LFM3
  backend (one request at a time), `dory2` uses the Dory2 backend, and all other
  architectures use the generic Llama/Qwen backend. Mismatched flags are rejected
  at startup with exit 2 (see Flags below).
- Environment: `LLAMA_BLOOD_KV_RESERVE_GB` sets the free-disk reserve for SSD cache
  saves (default 10 for generic/LFM3, 1 for Dory2).
- SSD prompt caches are created mode `0700`; cached KV files are mode `0600`.
  Dory2 cache format is `DORY0001` BLAKE3-keyed; generic cache keys are model-digest
  chain blocks.

## Routes

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Superset health/status object (all backends) |
| GET | `/v1/health` | Alias of `GET /health` |
| GET | `/v1/models` | One served model in OpenAI list shape |
| GET | `/v1/models/{id}` | The served model object, or 404 `model_not_found` |
| POST | `/v1/chat/completions` | OpenAI chat completions (stream or JSON) |
| POST | `/v1/completions` | OpenAI legacy raw text completions (stream or JSON) |
| POST | `/v1/responses` | Stateless OpenAI Responses text/tools subset (stream or JSON) |
| POST | `/v1/messages` | Anthropic Messages API subset (stream or JSON) |
| POST | `/v1/messages/count_tokens` | Anthropic token count subset (`input_tokens`) |

Unknown routes return 404 (`{"error":...}` OpenAI shape, or Anthropic shape when the
path starts with `/v1/messages`, including `/v1/messages/count_tokens` and
`/v1/messages/...`). A wrong method on a known path returns 405 in the same shape.
Every generated reply uses the scheduler and the selected model backend.

## Health schema

All three backends emit the same superset fields via `health_json`:

```json
{"status":"ok","architecture":"dory2","model":"<GGUF basename without .gguf>",
 "ctx":8192,"kv_bytes":0,"active":0,"queued":0,"steps":1,
 "prefix_cache_hits":0,"prefix_cache_tokens":0,"version":"0.1.0"}
```

- `architecture` is the GGUF architecture string (`dory2`, `lfm3`, `llama`, `qwen2`, ...).
- `ctx` is the effective context limit (`min(--ctx, model context_length)`).
- `kv_bytes` is the allocated KV bytes: Dory2 reports its active graph KV bytes;
  LFM3 reports full-attention plus sliding-window KV bytes; generic reports shared
  plus tail KV allocations.
- `active` and `queued` count running/waiting requests; `steps` is total engine steps.
- `prefix_cache_hits` and `prefix_cache_tokens` are LFM3's exact prefix cache and
  Dory2's SSD prefix cache counters; the generic backend reports 0/0 (its SSD cache
  does not track hit counters).
- Dory2 adds `loops`, `kv_mode`, `kv_quant`, and `kv_box_prune`. JSON output and
  health spell `kv_mode` as `last_loop`/`per_loop`; CLI/server flags accept both
  `last-loop`/`per-loop` and the underscore aliases.
- LFM3 health intentionally has no Dory2 loop/KV-quant fields.

## Error envelopes and status codes

- OpenAI-family routes (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
  `/v1/models`, `/v1/models/{id}`, `/v1/health`) use
  `{"error":{"message":"...","type":"invalid_request_error","param":null,"code":...}}`
  (server-side failures use `type:"server_error"`).
- Anthropic routes (`/v1/messages`, `/v1/messages/count_tokens`) use
  `{"type":"error","error":{"type":"invalid_request_error|not_found_error|permission_error|overloaded_error|api_error","message":"..."}}`.
- Stable OpenAI `code` values set by this server: `invalid_json` (unparsable body),
  `context_length_exceeded` (prompt exceeds `ctx` or context pre-check),
  `unsupported_parameter` (known but unsupported field or tool choice),
  `model_not_found` (`GET /v1/models/{id}` with another id), `overloaded` (503 when
  256 requests are held). Other validation errors keep `code:null`.
- Statuses: 400 validation, 403 Host/Origin, 404 unknown route/model, 405 wrong
  method, 415 bad Content-Type, 503 too many live requests (256 held).

## Shared request rules

- `model` is informational on POST routes: any string is accepted and the single
  loaded model answers. The `/v1/models` id is the GGUF file basename without `.gguf`.
- Request bodies must be JSON objects. `messages` / `input` shapes are described per
  route. Sampling fields: `temperature` 0..100, `top_p`/`min_p` 0..1, `top_k` whole
  number >= 0, `repeat_penalty` > 0, `seed` integer (absent/negative uses the
  request clock; the clock also seeds sampling when omitted). `stop` accepts a
  string or list of up to 16 strings (empty strings ignored; each string at most
  1024 bytes). `max_tokens`/limits must be whole numbers >= 1 when present; omitted
  means "as many as fit". Structural limits apply to every POST route (below).
- Sampling defaults by backend: generic Llama/Qwen = temperature 0.8, top-k 40,
  top-p 0.95, min-p 0.05, repeat penalty 1.0; LFM3 chat = temperature 0.1, top-k 50,
  top-p 0.95, min-p 0.0, repeat penalty 1.1; Dory2 = temperature 1.0, top-k 0
  (whole vocabulary), top-p 0.95, min-p 0.0, repeat penalty 1.0. Repeat window 64.
- Fast pre-checks: prompts larger than `ctx` (or too many bytes without spaces) are
  rejected before tokenization where possible, and again after tokenization.
- Known unsupported fields are rejected with 400 `unsupported_parameter` instead of
  being ignored silently; truly unknown fields are ignored for client compatibility.

## Structural request limits

The parsers validate list counts and per-item metadata on `/v1/chat/completions`,
`/v1/completions`, `/v1/responses`, `/v1/messages`, and `/v1/messages/count_tokens`
before tokenization or generation. Violations return HTTP 400 with the route's normal
validation envelope (OpenAI: `type:"invalid_request_error"`, `code:null`, `param:null`;
Anthropic: `type:"invalid_request_error"`), and the message names the limit. They are
defense-in-depth bounds on parser/prompt-builder work; free-form text is still bounded
by the 16,777,216-byte body cap and the context-length checks.

| Limit | Value |
|---|---|
| Messages / Responses items / rendered messages per request (includes `system`, `instructions`, and expanded Anthropic `tool_result` messages) | 2048 |
| Tool definitions (`tools`) per request | 128 |
| Content parts or blocks per `content`/`system` array (OpenAI parts, Responses parts, Anthropic blocks and `tool_result` content) | 256 |
| Tool calls per request and per assistant `tool_calls` array (OpenAI `tool_calls` entries, Anthropic `tool_use` blocks) | 128 |
| Stop strings/sequences (`stop` / `stop_sequences`) | 16 items, each at most 1024 bytes |
| Tool/function name (`name`) | 64 bytes |
| Tool description (`description`, must be a string when present) | 4096 bytes |
| Tool call arguments / Anthropic `tool_use.input` serialized JSON | 65536 bytes |
| Each serialized tool definition JSON | 65536 bytes |
| All serialized tool definitions JSON per request | 262144 bytes |

`tool_choice:"none"` / `{"type":"none"}` still validates provided tools (count, names,
descriptions, and JSON size) even though they are not rendered into the prompt. Limit
violations, like other field validation errors, keep `code:null` on OpenAI routes.

## `POST /v1/chat/completions`

Accepted fields: `model`, `messages`, `tools`, `tool_choice` (`"auto"` or `"none"`
only), `max_tokens`/`max_completion_tokens` (first non-zero wins),
`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `seed`, `stop`,
`stream`, `stream_options.include_usage`, `chat_template_kwargs.enable_thinking`.

- `messages` roles: `system`/`developer`, `user`, `assistant`, `tool`. `content`
  may be a string, null, or a list of `{"type":"text","text":...}` parts. Only text
  parts are accepted; `image_url` and other parts fail with 400. Assistant
  `tool_calls` entries require `function.name` and JSON-text `function.arguments`;
  `tool` messages carry the result text.
- `tools` must be function tools (`{"type":"function","function":{"name",...}}`).
  `tool_choice:"none"` suppresses tool definitions; `"auto"` keeps them; named or
  required tool choices are rejected with 400 `unsupported_parameter`.
- Non-stream replies use `object:"chat.completion"` with `choices[0].message`
  (`content`, optional `reasoning_content`, optional `tool_calls`) and `usage`.
  Streams emit `chat.completion.chunk` data lines (role delta, content deltas,
  optional `reasoning_content` deltas, tool-call deltas), a finish chunk, an
  optional `usage` chunk when `stream_options.include_usage` is true, then
  `data: [DONE]`. Thinking is streamed in `reasoning_content`, never mixed into
  `content`. `finish_reason` is `stop`, `length`, or `tool_calls`.
- `n` above 1 is rejected (`n above 1 is not supported`, `unsupported_parameter`; covered by `server/ux_tests.blood`).
  Rejected known unsupported fields: `logprobs`, `top_logprobs`, `response_format`,
  `presence_penalty`, `frequency_penalty`, `logit_bias`, `parallel_tool_calls`,
  `user`, `functions`, `function_call`, `best_of`, `modalities`, `audio`,
  `prediction`, `reasoning_effort`, `service_tier`, `metadata`, `store`,
  `web_search_options`.

## `POST /v1/completions`

Accepted fields: `model`, `prompt` (string only), `max_tokens`, `temperature`,
`top_p`, `top_k`, `min_p`, `repeat_penalty`, `seed`, `stop`, `stream`,
`stream_options.include_usage`, `chat_template_kwargs.enable_thinking`.

- `prompt` is tokenized as raw text with the model tokenizer (no chat template and
  no BOS override beyond the tokenizer's own policy). Array prompts are rejected
  with 400 `prompt must be a string; array prompts are not supported` (verified by
  `server/api_compat_tests.blood`). Empty prompts are rejected. `max_tokens:0` is rejected when explicitly provided; omit
  it for "as many as fit".
- Non-stream replies use `object:"text_completion"` with `choices[0].text`,
  `finish_reason`, and `usage`. Streams send `text_completion` chunks, an optional
  usage chunk when requested, then `data: [DONE]`. Visible text only; thinking is
  not exposed on this route.
- `n` above 1 is rejected. Rejected known unsupported fields: `logprobs`,
  `top_logprobs`, `response_format`, `best_of`, `echo`, `presence_penalty`,
  `frequency_penalty`, `logit_bias`, `suffix`, `user`, `tools`, `tool_choice`,
  `functions`, `function_call`.

## `POST /v1/responses`

Accepted fields: `model`, `input` (string or list of message objects),
`instructions`, `max_output_tokens`/`max_tokens` (first non-zero wins),
`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `seed`, `stop`,
`stream`, `tools`, `tool_choice` (`"auto"` or `"none"` only),
`chat_template_kwargs.enable_thinking`.

- String `input` becomes one user message; a list requires objects with `role`
  (`system`/`developer`/`user`/`assistant`) and `content` string or text-part list
  (`text`, `input_text`, `output_text` only); item `type` if present must be
  `"message"`. `instructions` becomes a system message when non-empty.
- `tools` accepts function tools in either OpenAI chat shape or flattened
  `{type:"function",name,description,parameters}` shape; non-function types are
  rejected. Function tools are converted to the chat tool prompt.
- Non-stream replies use `object:"response"`, status `completed` or `incomplete`
  (`incomplete_details.reason:"max_output_tokens"`), `output` message item with
  `output[0].content[0].type=="output_text"`, optional `function_call` items, and
  usage. Reasoning/thinking is not included in response output text. Streams emit
  `response.created`, `response.in_progress`, `response.output_item.added`,
  `response.content_part.added`, `response.output_text.delta`,
  `response.output_text.done`, `response.content_part.done`,
  `response.output_item.done`, `response.completed` (plus
  `response.function_call_arguments.delta`/`done` for tool calls), each with
  `sequence_number`.
- Rejected known unsupported fields: `logprobs`, `top_logprobs`, `response_format`,
  `best_of`, `previous_response_id`, `store`, `reasoning`, `conversation`,
  `background`, `max_tool_calls`, `parallel_tool_calls`, `metadata`,
  `presence_penalty`, `frequency_penalty`, `logit_bias`, `user`, `text`, and `n`
  above 1. Stored responses, built-in tools, vision/audio inputs, and reasoning
  output items are non-goals.

## `POST /v1/messages` and `POST /v1/messages/count_tokens`

Accepted fields: `model`, `max_tokens` (required for `/v1/messages`, optional for
`count_tokens`), `system` (string or text parts), `messages`, `tools`,
`tool_choice` (`{"type":"auto"}` or `{"type":"none"}` only), `temperature`,
`top_p`, `top_k`, `stop_sequences`, `stream`.

- Messages have `role` `user`/`assistant` (or `system`) and `content` as a string
  or a list of blocks: `text`, `tool_use` (requires `input`), `tool_result`
  (optional `content` string/text parts), and `thinking`/`redacted_thinking`
  (accepted in history and ignored). Other block types such as `image` are rejected.
- Anthropic `tools` require `name` and `input_schema`; server tools without an
  input schema are rejected. Tool choices `any`/`tool` (named) are rejected with
  400 `unsupported_parameter`; `auto` keeps tools, `none` hides them.
- `count_tokens` returns `{"input_tokens":N}` after validating and rendering the
  same prompt without running generation. `max_tokens` is not required there.
- Non-stream `/v1/messages` returns `{"id":"msg_...","type":"message","role":"assistant",
  "content":[...],"stop_reason":...,"stop_sequence":...,"usage":{...}}` with text,
  thinking, and tool_use blocks as produced. Streams emit `message_start`,
  `content_block_start`/`delta`/`stop`, `message_delta`, `message_stop`, and
  `event: error` on generation failure. Visible text, thinking, and tool calls are
  separate blocks; `stop_reason` is `end_turn`, `max_tokens`, `stop_sequence`, or
  `tool_use`.
- Rejected known unsupported fields: `thinking`, `metadata`, `service_tier`,
  `mcp_servers`, `container`, `context_management`, `output_config`.

## Flags by architecture

Common: `--port` (default 18091), `--ctx` (default 8192), `--no-think`,
`--allow-origin URL` (repeatable).

- Generic Llama/Qwen: `--tail` (default 1024), `--agents` (1..16, default 16),
  `--chat-template` (`llama3|chatml|gemma`), `--kv-cache-dir`, `--kv-cache-size`
  (GB, default 20).
- LFM3: single-request backend; `--tail`, `--agents`, `--chat-template`,
  `--kv-cache-dir`, `--kv-cache-size`, and all Dory2 flags are rejected if passed.
- Dory2: `--loops` (1..metadata `max_loops`, 1..4 for Dory2 4B; default metadata
  `num_loops`), `--kv-mode` (`per-loop|last-loop` plus underscore aliases; default
  metadata), `--kv-quant` (`fp16|q8_0|turbo3` plus `f16|q8|t3` aliases; default
  fp16), `--kv-box-prune`, `--kv-cache-dir`, `--kv-cache-size` (GB, default 20).
  `--tail`, `--agents`, and `--chat-template` are rejected for Dory2.

## Non-goals

`POST /v1/responses` persistence/tools beyond functions, `/v1/embeddings`,
`/v1/audio/*`, vision inputs, `/metrics`, Bearer API-key auth, TLS, multi-model
serving, and queue timeouts are out of scope. See `docs/KNOWN_LIMITS.md` for
the honest scope statement.
