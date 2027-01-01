# NVIDIA Nemotron-Labs Dory 2.0 4B (`dory2`) — Exact Architecture & GGUF Specification

Verified line-for-line against:
- Upstream HF config: [`docs/upstream/config.json`](upstream/config.json) (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`)
- Upstream chat template: [`docs/upstream/chat_template.jinja`](upstream/chat_template.jinja)
- Upstream `llama.cpp` PR `#32766` baseline: `shan18/llama.cpp` branch `nemotron-academia`, commit `c7a2009584dce855eb7dece379010e89f1ceb521`
  - `src/models/dory2.cpp`
  - `src/models/delta-net-base.cpp`
  - `src/models/models.h`
  - `ggml/src/ggml-cpu/ops.cpp` (`ggml_compute_forward_gated_delta_net_one_chunk`)
  - `conversion/dory2.py`
  - `src/llama-arch.cpp` & `src/llama-hparams.cpp`
- Model weights: `netprojects/Nemotron-Labs-Dory2.0-4B-GGUF` (`Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf`, 2,776,273,856 bytes, SHA-256 `8213078d65d599a17607644bca1a70f336d62f21f4a09152c0ccb309f787229c`, imatrix-quantized from official `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`).

---

## 1. Core Hyperparameters & GGUF Metadata Keys

| Config Field (`config.json`) | GGUF Key (`dory2.*`) | Value |
|---|---|---|
| `model_type` | `general.architecture` | `"dory2"` |
| `vocab_size` | `token_embd.weight` dim 1 | `131072` |
| `hidden_size` | `dory2.embedding_length` | `3072` |
| `intermediate_size` | `dory2.feed_forward_length` | `12288` |
| `hidden_act` | (fixed) | `"relu2"` (`max(0, x)^2`, ungated) |
| `rms_norm_eps` | `dory2.attention.layer_norm_rms_epsilon` | `1e-5` |
| `max_position_embeddings` | `dory2.context_length` | `262144` (256K) |
| `tie_word_embeddings` | (untied `output.weight`) | `false` |
| `bos_token_id` | `tokenizer.ggml.bos_token_id` | `1` (`<s>`) |
| `eos_token_id` | `tokenizer.ggml.eos_token_id` | `11` (`<|im_end|>`; `generation_config.json` lists `[2, 11]`) |
| `num_hidden_layers` | `dory2.block_count` | `52` (physical) |
| `n_input_layers` | `dory2.input_layer_count` | `14` (`0..13`) |
| `n_recurrent_layers` | `dory2.recurrent_layer_count` | `24` (`14..37`) |
| `n_output_layers` | `dory2.output_layer_count` | `14` (`38..51`) |
| `n_recurrent_loops` | `dory2.num_loops` | `4` (elastic override: `1..4`) |
| `recurrent_kv_cache_mode` | `dory2.recurrent_kv_cache_mode` | `"per_loop"` or `"last_loop"` |
| `loop_conditioning_hidden_size` | `dory2.loop_conditioning.hidden_size` | `256` |
| `loop_conditioning_max_loops` | `dory2.loop_conditioning.max_loops` | `4` |
| `loop_adapter_rank` | `dory2.loop_adapter_rank` | `256` |
| `loop_input_mixing` | `dory2.loop_input_mixing` | `true` |
| `num_attention_heads` | `dory2.attention.head_count` | `24` |
| `num_key_value_heads` | `dory2.attention.head_count_kv` | `8` |
| `head_dim` | `dory2.attention.key_length` / `value_length` | `128` (**NoPE** — no RoPE) |
| `linear_num_value_heads` (`hv`) | `dory2.ssm.time_step_rank` | `96` |
| `linear_value_head_dim` (`sv`) | `dory2.ssm.inner_size / hv` | `32` (`ssm_d_inner = 96 * 32 = 3072`) |
| `linear_num_key_heads` (`hk`) | `dory2.ssm.group_count` | `8` |
| `linear_key_head_dim` (`sk`) | `dory2.ssm.state_size` | `64` (`key_dim = 8 * 64 = 512`) |
| `linear_conv_kernel_dim` (`d_conv`) | `dory2.ssm.conv_kernel` | `4` |
| `linear_num_householder` (`m`) | `dory2.ssm.householder_count` | `3` |
| `layer_types` | `dory2.layer_pattern` | 52-char string of `M` (GDP), `*` (NoPE GQA), `-` (MLP) |

Derived GDP constants:
- `kd = sk * hk = 64 * 8 = 512`
- `vd = sv * hv = 32 * 96 = 3072`
- `conv_dim = m * vd + (m + 1) * kd = 3 * 3072 + 4 * 512 = 9216 + 2048 = 11264`
- `n_embd_r = (d_conv - 1) * conv_dim = 3 * 11264 = 33792` floats (132 KiB FP32 per virtual GDP layer)
- `n_embd_s = sk * vd = 64 * 3072 = 196608` floats (768 KiB FP32 per virtual GDP layer; `96` heads × `64 × 32` matrix)
- `n_virtual = n_input + n_recurrent * n_loops + n_output = 14 + 24 * k + 14`:
  - `k = 1`: `52` virtual layers
  - `k = 2`: `76` virtual layers
  - `k = 3`: `100` virtual layers
  - `k = 4`: `124` virtual layers

---

## 2. Exact 52-Layer Physical Map (`dory2.layer_pattern`)

Pattern mapping (`conversion/dory2.py`):
- `M` = `linear_attention` (Gated DeltaProduct)
- `*` = `full_attention` (NoPE GQA)
- `-` = `mlp` (ungated squared-ReLU)

| Segment | Physical IDs | Pattern | Counts |
|---|---|---|---|
| **Input** (`p < 14`, NO per-layer conditioning) | `0..13` | `M-M-M*-M-M-M*-` | `6 M`, `2 *` (`5, 12`), `6 -` |
| **Recurrent** (`14 <= p < 38`, looped `k` times, conditioned) | `14..37` | `M-M-M*-M-M-M*-M-M-M*-M-M` | `11 M`, `3 *` (`19, 26, 33`), `10 -` |
| **Output** (`38 <= p < 52`, conditioned with `conditions[k-1]`) | `38..51` | `-M-M*-M-M-M-M-` | `6 M`, `1 *` (`42`), `7 -` |
| **Total (physical)** | `0..51` | (52 chars) | `23 M`, `6 *`, `23 -` |

*Exact 52-char string:*
`M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-`
- Full attention (`*`): `[5, 12, 19, 26, 33, 42]`
- Gated DeltaProduct (`M`): `[0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50]`
- MLP (`-`): `[1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]`

---

## 3. Exact Virtual Layer Expansion & Cache Mapping (`per_loop` vs `last_loop`)

```
for i in 0..n_input:        physical[il++] = i
for loop in 0..n_loops:
    for i in 0..n_recurrent: physical[il++] = n_input + i
for i in 0..n_output:       physical[il++] = n_input + n_recurrent + i
```

**CRITICAL**: Only **full-attention (`*`) KV caches** in the recurrent block are shared in `last_loop` mode. **ALL GDP recurrent states (`state_all`) and conv1d histories (`conv_all`) remain per virtual layer (per-loop)!**

```cpp
bool recurrent_attn = (kind == '*') && (p >= n_input) && (p < n_input + n_recurrent);
cache_layer[il] = (recurrent_attn && cache_mode == "last_loop") ? p : il;
```

Active attention KV cache slots:
- **`last_loop` (any `k`)**: `2` (input) + `3` (shared recurrent) + `1` (output) = **6 KV layers**
  - FP16 KV bytes/token = `6 * 2 (K+V) * 8 (kv_heads) * 128 (head_dim) * 2 B` = **24,576 B/tok (24 KiB/tok)**
- **`per_loop`**: `2 + 3*k + 1` KV layers
  - `k=1`: `6` KV layers (`24 KiB/tok`)
  - `k=2`: `9` KV layers (`36 KiB/tok`)
  - `k=4`: `15` KV layers (`60 KiB/tok`)

Active GDP state + conv1d buffers (fixed size, independent of context length, always FP32):
- `k=1`: `23` virtual GDP layers → `23 * (768 + 132) KiB` = **20.2 MiB**
- `k=2`: `34` virtual GDP layers → **29.9 MiB**
- `k=4`: `56` virtual GDP layers → **49.2 MiB**

---

## 4. Exact Forward Pass Equations

All `linear(w, b, x)` compute `x @ w^T + b` (in GGUF `[in, out]` layout, `w` has `n_in = in, n_out = out`).
All `rms_norm(x, w, eps)` compute `(x / sqrt(mean(x^2) + eps)) * w` with `eps = 1e-5` (unless noted `1e-6` in GDP L2 norm).

### 4.1 Global Loop Conditioning (`build_condition(progress, budget)`)
- `half = n_cond / 2 = 128`
- `freq[i] = exp(i * (-ln(100.0) / half))` for `i = 0..half-1`
- `embed(v) = concat(cos(100.0 * v * freq), sin(100.0 * v * freq))` (length `n_cond = 256`)
- `budget = min(n_loops, max_loops) / max_loops`
- For loop `k = 0..n_loops-1`:
  - `progress = (k + 1) / n_loops`
  - `raw = concat(embed(progress), embed(budget))` (length `2 * n_cond = 512`)
  - `c[k] = linear(loop_cond_down, silu(linear(loop_cond_up, raw)))` (length `n_cond = 256`)

Note: `c[k]` depends only on `(k, n_loops)` — it can be precomputed once on CPU or GPU at graph open!

### 4.2 Macro Loop Execution & Seams
```
h = tok_embd[token_id]
alpha = softplus(state_alpha)                    // [3072]

// Input block (no conditioning)
for i in 0..n_input-1:
    h = build_layer(h, condition=null, il++)

input_h = h
state = h

for k in 0..n_loops-1:
    c = c[k]
    loop_input = state + input_h
    cur = loop_input
    if k > 0:
        scale = 1.0 + linear(loop_entry_gamma, c)
        cur = rms_norm(cur, loop_entry_norm, 1e-5) * scale + linear(loop_entry_beta, c)
        if input_mixing:
            cur = cur + input_h * linear(loop_input_mix, c)
    for i in 0..n_recurrent-1:
        cur = build_layer(cur, condition=c, il++)
    beta = sigmoid(linear(state_update, loop_input)) * alpha
    new_state = state + beta * (cur - state)
    gate_bias = (k == 0) ? 1.0 : 0.0
    gate = gate_bias + linear(loop_exit_gate, c)
    state = state + (new_state - state) * gate

cur = state
for i in 0..n_output-1:
    cur = build_layer(cur, condition=c[n_loops - 1], il++)

cur = rms_norm(cur, output_norm, 1e-5)
logits = cur @ output.weight^T                   // [131072]
```

### 4.3 Per-Layer Conditioning (`build_layer`)
```
residual = cur
cur = rms_norm(cur, attn_norm, 1e-5)
gate = null
if condition != null:                            // physical p >= n_input (recurrent + output!)
    scale = 1.0 + linear(loop_gamma, condition)
    cur = cur * scale + linear(loop_beta, condition)
    gate = 1.0 + linear(loop_gate, condition)
    if adapter_rank > 0:
        a = (cur @ loop_adapter_down^T) * linear(loop_adapter_gate, condition)
        cur = cur + (a @ loop_adapter_up^T)

cur = mixer(cur)                                 // '-', '*', or 'M'
if gate != null:
    cur = cur * gate
out = residual + cur
```

### 4.4 Squared-ReLU MLP (`pattern == '-'`)
```
u = cur @ ffn_up^T                               // [12288]
a = max(0, u)
a = a * a                                        // relu2
out = a @ ffn_down^T                             // [3072]
```

### 4.5 NoPE GQA Attention (`pattern == '*'`)
- `Q = cur @ attn_q^T` → reshape `[24, 128]`
- `K = cur @ attn_k^T` → reshape `[8, 128]`
- `V = cur @ attn_v^T` → reshape `[8, 128]`
- **No QK-norm, NO RoPE.**
- KV stored into `cache_layer[il]`.
- Causal grouped-query attention (`24 / 8 = 3` query heads per KV head), softmax scale `1 / sqrt(128) = 0.08838834764831845`.
- `out = attn_out @ attn_output^T` → `[3072]`.

### 4.6 Gated DeltaProduct (`pattern == 'M'`)
Tensors (physical layer `p`):
- `attn_q`: `[3072, kd=512]`
- `attn_k`: `[3072, m*kd=1536]`
- `attn_v`: `[3072, m*vd=9216]`
- `attn_gate` (`wqkv_gate`): `[3072, vd=3072]`
- `ssm_alpha`: `[3072, hv=96]`
- `ssm_beta`: `[3072, m*hv=288]`
- `ssm_a` (already `-exp(A_log)` by converter!): `[hv=96]`
- `ssm_dt.bias`: `[hv=96]`
- `ssm_conv1d.weight`: `[d_conv=4, cd=11264]`
- `ssm_norm.weight`: `[vd=3072]`
- `ssm_out`: `[vd=3072, 3072]`

Forward equations for token `t` (virtual layer `il`):
1. **Linear projections**:
   - `q0 = x @ attn_q^T` (`[kd=512]`)
   - `k0 = x @ attn_k^T` (`[m*kd=1536]`)
   - `v0 = x @ attn_v^T` (`[m*vd=9216]`)
   - `z  = x @ attn_gate^T` (`[vd=3072]`)
2. **Causal depthwise Conv1d + SiLU**:
   - `mixed = concat(v0, k0, q0)` (length `cd = 11264`)
   - Concatenate `[conv_state (3 cols), mixed (1 col)]` along time axis; store last 3 cols back to `conv_state`.
   - `c[i] = silu(sum_{j=0}^{3} conv_buf[j, i] * ssm_conv1d[j, i])` for `i = 0..cd-1`.
   - Slice `c`:
     - `v_sub[s]` (`s=0..m-1`): `c[s*vd .. (s+1)*vd]` reshaped `[hv=96, sv=32]`
     - `k_sub[s]` (`s=0..m-1`): `c[m*vd + s*kd .. m*vd + (s+1)*kd]` reshaped `[hk=8, sk=64]`
     - `q_raw`: `c[m*(vd+kd) .. cd]` reshaped `[hk=8, sk=64]`
3. **L2 normalization** (exact `build_gdn_l2_norm(x, 1e-6)`):
   - For each head `h in 0..hk-1`: `q_norm[h] = q_raw[h] / sqrt(sum(q_raw[h]^2) + 1e-6)`
   - Same for each `k_sub[s][h]`.
   - Repeat key heads `hv / hk = 12` times: in `dory2.cpp`, `q` and `k` have `ne = [sk, hk]` repeated to `[sk, hv]` with layout:
     - `q_rep[iv1] = q_norm[iv1 / (hv/hk)]` (**wait**: double-check `ggml_repeat_4d` axis! In `dory2.cpp:303`: `x = reshape_4d(x, sk, 1, hk, m*nt*ns); x = repeat_4d(x, sk, hv/hk, hk, m*nt*ns); x = reshape_4d(x, sk, hv, m*nt, ns)` → yes! Element `(i, r, h_k)` maps to value head `iv1 = h_k * (hv/hk) + r`, i.e., `h_k = iv1 / 12`!)
4. **Decay `g` and write gate `beta`**:
   - `g_tok[h] = softplus((x @ ssm_alpha^T)[h] + ssm_dt.bias[h]) * ssm_a[h]` (`h = 0..hv-1`, negative because `ssm_a = -exp(A_log)`)
   - `b_all[s, h] = sigmoid((x @ ssm_beta^T)[s*hv + h])` (`s = 0..m-1`, `h = 0..hv-1`)
   - Decay is applied **only on sub-step `s = 0`**: `g_sub[0, h] = g_tok[h]`, `g_sub[1, h] = 0`, `g_sub[2, h] = 0`.
5. **Rank-`m` (`m=3`) Gated DeltaNet state recurrence** (per value head `h = 0..95`, FP32 state `S[j, i]` of shape `[sv=32, sk=64]`):
   ```
   scale = 1.0 / sqrt(64.0) = 0.125
   kh = h / 12
   for s in 0..2:
       if s == 0:
           decay = exp(g_tok[h])
           for j, i: S[j, i] *= decay
       beta = b_all[s, h]
       k_vec = k_sub[s][kh]         // [64]
       v_vec = v_sub[s][h]          // [32]
       for j in 0..31:
           dot = sum_{i=0..63} S[j, i] * k_vec[i]
           delta = (v_vec[j] - dot) * beta
           for i in 0..63:
               S[j, i] += delta * k_vec[i]
       if s == 2:
           for j in 0..31:
               out_h[j] = scale * sum_{i=0..63} S[j, i] * q_norm[kh][i]
   ```
6. **Gated grouped RMSNorm & output projection**:
   - `o = flatten(out_h)` (`[vd=3072]`)
   - `o = o * silu(z)`
   - Reshape to `[hk=8, vd/hk=384]`; apply RMSNorm (`eps = 1e-5`, **no weight**) independently per group of 384 elements!
   - Flatten back to `[3072]`, multiply elementwise by `ssm_norm.weight` (`[3072]`).
   - `result = o @ ssm_out^T` (`[3072]`).

---

## 5. Chat Template & Special Tokens

From [`docs/upstream/chat_template.jinja`](upstream/chat_template.jinja):
- Format: ChatML (`<|im_start|>role\ncontent<|im_end|>\n`)
- Note: `system` block is emitted at top even when empty (`<|im_start|>system\n<|im_end|>\n`) unless overridden.
- Thinking tags: `<think>\n ... </think>` (when `enable_thinking=True`) or `<think></think>` (when `enable_thinking=False`).
- Tool calls: `<tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>`.
- BOS: `1` (`<s>`), EOS/EOG: `11` (`<|im_end|>`), also `2` in `generation_config.json`.

---

## 6. Exact `Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf` Inventory & Dtypes

Full dump: [`docs/upstream/gguf_inventory.txt`](upstream/gguf_inventory.txt) (`GGUF v3`, `774` tensors, `53` KV metadata keys, `2,776,273,856` bytes, SHA-256 `8213078d65d599a17607644bca1a70f336d62f21f4a09152c0ccb309f787229c`).

- **Layer pattern** (`dory2.layer_pattern`): `M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-` (exact match to `config.json`)
- **Tokenizer**: `tokenizer.ggml.model = "gpt2"`, **`tokenizer.ggml.pre = "pixtral"`**, `131072` tokens, `269443` merges, `bos_token_id = 1`, `eos_token_id = 11` (note: check `src/tokenizer.blood` for `pixtral` pre-tokenizer regex support in Milestone 2!).
- **GGML dtypes used (ALL already supported by `llama.blood`!)**:

| GGML Dtype | Tensor Count | Bytes | Size (MB) | Typical Usage |
|---|---:|---:|---:|---|
| `F32` | 306 | 6,624,512 | 6.62 | norms, biases, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d.weight`, `state_alpha` |
| `Q8_0` | 235 | 174,985,216 | 174.99 | loop conditioning & adapter weights (`loop_*`, `state_update`, etc.) |
| `Q4_K` | 201 | 1,425,530,880 | 1,425.53 | main attention/GDP/FFN projection weights |
| `Q6_K` | 32 | 1,161,216,000 | 1,161.22 | `token_embd.weight`, `output.weight`, select projections |
| **TOTAL** | **774** | **2,768,356,608** | **2,768.36** | Zero new dequant dtypes required |

- **No `Q5_K`, `Q4_0`, `Q4_1`, `IQ*`, `F16`, or `BF16` tensors** appear in this `Q4_K_M` file.
- Notice `dory2.recurrent_kv_cache_mode` defaults to `"per_loop"` in the GGUF metadata; override via `--override-kv dory2.recurrent_kv_cache_mode=str:last_loop` and `--override-kv dory2.num_loops=int:K`.
- In `bcpp dory2`, `bcpp dory2-agents`, and `llama-blood-server`, `--loops`/`--kv-mode` default to the GGUF values; CLI/server validate `--loops` against `dory2.loop_conditioning.max_loops` (`1..4` for this model) and reject out-of-range values before GPU work.
