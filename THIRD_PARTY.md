# Third-party code, models and credits

This repository extends [`llama.blood`](https://github.com/Heman10x-NGU/llama.blood)
(MIT, Copyright (c) 2026 Hemant). The fork additions — the Dory2 Vulkan/CPU/Metal/CUDA
implementation by neon (llama.blood family), LFM3/d1 support retained from the base
line, server extensions, benchmarks and QA scripts — are released under the same
MIT License (see `LICENSE`).

## blood-metal Objective-C shim

`src/metal_bridge.m` follows the design of blood-metal's Objective-C shim (error text kept per
thread, retained handles passed as `uint64_t`). Its license:

MIT License

Copyright (c) 2026 blood-metal contributors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Base engine and reference checks

- **llama.blood** (https://github.com/Heman10x-NGU/llama.blood, MIT): upstream base
  engine (Blood + Vulkan/Metal/CUDA/CPU bridges, tokenizer, chat/server framework).
- **BloodLFM** (https://github.com/shanmukh05/BloodLFM, MIT): reference used for LFM3
  chat-template token cross-checks (`tests/check_lfm3_template_crosscheck.py`); no code copied.
- **Vulkan headers** (`src/vulkan/vulkan.h`): Khronos Vulkan API headers, Apache-2.0;
  see the header for the upstream notice. `package.lock` pins Blood packages (`gguf`,
  `http`, `schedule`, `tls`, `tls.io`) from `anomalyco/blood` v0.0.22.

## NVIDIA Nemotron-Labs Dory 2.0 4B (`dory2`)

The Dory2 architecture, GGUF metadata layout, chat template and equations are
documented in [`docs/DORY2_SPEC.md`](docs/DORY2_SPEC.md), verified line-for-line against
the upstream NVIDIA model config/chat template (`docs/upstream/`):

- Upstream model: `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (Hugging Face:
  https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16).
- Quantized GGUF used for testing/oracle: `netprojects/Nemotron-Labs-Dory2.0-4B-GGUF`
  (`Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf`), SHA-256
  `8213078d65d599a17607644bca1a70f336d62f21f4a09152c0ccb309f787229c`.
- Baseline/oracle reference: `shan18/llama.cpp` branch `nemotron-academia`, PR `#32766`
  (`c7a2009584dce855eb7dece379010e89f1ceb521`), used only to compare/record outputs;
  the Blood implementation here is independent.

No model weights are bundled in this repository. The Dory2 model weights are
distributed by NVIDIA under their own model license (see the upstream Hugging Face
model card for the license terms). Any bundled upstream configuration/chat-template/
tokenizer metadata under `docs/upstream/` remains subject to the upstream model
license; it is included for specification reproducibility only. See `NOTICE.md`.

## LiquidAI LFM3 / d1 model compatibility

The LFM3, LFM3-Cyber, and d1-2B inference code and the d1-2B decision prompt/readout
implementation follow the publicly released LiquidAI model definitions and specification.
LiquidAI's model weights and the d1-2B reference implementation are distributed under the
LFM Open License v1.0; a copy of that license is in `LFM_OPEN_LICENSE.txt`. No model weights
are bundled in this repository; users download the GGUF files from LiquidAI directly.
